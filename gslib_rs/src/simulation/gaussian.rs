//! Sequential Gaussian simulation (GSLIB `sgsim`; `docs/spec/sgsim.md`,
//! D-083 to D-095) on a [`Grid`], in normal-score units.
//!
//! # Algorithm (per realization)
//!
//! 1. **Path** (D-084, SG2): one uniform per node, nodes visited in
//!    increasing order of their draws ([`gslib_path_with`], with the multiple
//!    grid), as GSLIB's `sgsim` and the indicator kernel.
//! 2. **Data at nodes** (D-085):
//!    - with the data search (GSLIB `sstrat = 0`), a datum within L1
//!      [`GSLIB_AT_NODE`] of its nearest node *fixes* that node: the node is
//!      not simulated, draws no uniform, and is **not** an informed node for
//!      later node searches; the datum stays in the data search, and the
//!      node takes its value in the output. This differs from `sisim`, whose
//!      held datum is an informed node (D-070);
//!    - with the two-part search (`sstrat = 1`), every datum is moved to its
//!      nearest node ([`assign_to_nodes`]), which then holds its value and is
//!      informed; the data are not searched.
//! 3. **Each simulated node** is first *planned* from where things are, not
//!    their values: the data search's nearest `ndmax` data, then the informed
//!    nodes of the node search, and the simple-kriging weights and standard
//!    deviation, node–node and node–target covariances read from the
//!    [`CovarianceTable`] and any involving a datum evaluated directly (as
//!    GSLIB's `krige`). The pass then draws the node's uniform `u` (in path
//!    order, one per simulated node) and sets `value = Σ wᵢ yᵢ + σ·Φ⁻¹(u)`
//!    (SG3, SG4). With nothing found the node is drawn from N(0, C(0)): simple
//!    kriging with no data (D-086, D-096; GSLIB draws N(0, 1), `SGSIM.FOR`
//!    l. 941–943, the same at the unit sill `sgsim` expects).
//!
//! Simple kriging is around 0, the normal-score mean (GSLIB's `gmean` for
//! `ktype = 0`). Ordinary kriging ([`GaussianKriging::Ordinary`]) is
//! GSLIB's rule: simple kriging below [`GSLIB_ORDINARY_MIN_NEIGHBOURS`]
//! neighbours, counted in each realization's [`GaussianReport`] (D-087).
//!
//! A plan depends on the values of nothing: whether a node is informed
//! depends only on the path and on the data's geometry. So positions are
//! planned in fixed chunks of [`PLAN_CHUNK`], possibly in parallel, and the
//! pass is sequential (D-069); results are bit for bit those of the fused
//! loop and independent of the thread count (SG38).
//!
//! **Failures** (D-086) name the node ([`Error::AtNode`]) and are found while
//! planning, before any value is drawn; the first in path order is reported:
//! a singular system ([`Error::SingularSystem`], by D-055's rank test), a
//! variance below D-063's bound ([`Error::NegativeVariance`]), fewer than
//! `ndmin` data ([`Error::TooFewData`]). GSLIB's behaviour for each is a
//! legacy policy ([`GaussianPolicies::gslib`]).
//!
//! # Uniforms
//!
//! Every function drawing a realization takes a source of uniforms. In this
//! (the default) mode each must lie strictly between 0 and 1, so draw them
//! with `rand::distr::Open01` from the realization's own stream (D-037,
//! D-084). The stream is consumed in a fixed order: one uniform per node for
//! the path, then one per simulated node in path order.

use std::num::NonZeroUsize;
use std::ops::Range;

use nalgebra::DVector;

use crate::error::{Error, Result, check_lengths};
use crate::geometry::Point3;
use crate::kriging::{VarianceReport, checked_variance};
use crate::linalg::{Rank, gslib_ksol_singular, solve_general, solve_spd, symmetric_matrix};
use crate::model::CovarianceModel;
use crate::random::gslib_path_with;
use crate::sample::Sample;
use crate::search::{
    DataSearch, NodeSearch, OnSharedNode, OnTooFewData, OutsideGrid, SearchEllipsoid, SuperBlock,
    TableExtent, assign_to_nodes,
};
use crate::simulation::sis::l1;
use crate::simulation::{CovarianceTable, GSLIB_AT_NODE, Grid, PLAN_CHUNK};
use crate::transform::standard_normal_quantile;

/// How the conditioning data enter (GSLIB `sstrat`).
#[derive(Debug, Clone, Copy)]
pub enum GaussianConditioning {
    /// Search the data at every node (`sstrat = 0`), with its `ndmin`,
    /// `ndmax` and octants.
    Search(DataSearch),
    /// Move every datum to its nearest node and search only nodes
    /// (`sstrat = 1`), with D-028's policies.
    AssignToNodes {
        /// Two data on one node.
        shared: OnSharedNode,
        /// A datum outside the grid.
        outside: OutsideGrid,
    },
}

/// The searches and path of Gaussian simulation.
#[derive(Debug, Clone)]
pub struct GaussianSearch {
    /// The conditioning data.
    pub conditioning: GaussianConditioning,
    /// The node search's ellipsoid (GSLIB uses the data search's).
    pub nodes: SearchEllipsoid,
    /// At most this many previously simulated nodes (`nodmax`).
    pub max_nodes: usize,
    /// At most this many nodes per octant (`noct`), or `None`.
    pub node_octants: Option<NonZeroUsize>,
    /// The node search's extent (S10; GSLIB's cap is the legacy option).
    pub extent: TableExtent,
    /// The multiple-grid levels (`mults = 1`, `nmult`), or `None`.
    pub multiple_grid: Option<usize>,
}

/// The kriging that gives each node's conditional distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GaussianKriging {
    /// Simple kriging around 0, the normal-score mean (GSLIB `ktype = 0`).
    Simple,
    /// Ordinary kriging (GSLIB `ktype = 1`): the weights sum to 1 and the
    /// variance includes the Lagrange multiplier,
    /// `C(0) − Σ wᵢ Cᵢ₀ − μ` (`SGSIM.FOR` l. 1424–1432, 1517–1526).
    ///
    /// **GSLIB's rule, kept by default (D-087):** a node with fewer than
    /// [`GSLIB_ORDINARY_MIN_NEIGHBOURS`] data and nodes in its system is
    /// solved by simple kriging around 0 instead (l. 948–951), and one with
    /// none is drawn from N(0, C(0)), so that sparse neighbourhoods do not
    /// inflate the variance. Each realization counts these nodes
    /// ([`GaussianReport::ordinary_as_simple`]).
    Ordinary,
}

/// Under [`GaussianKriging::Ordinary`], a node's system needs at least this
/// many data and nodes, or it is solved by simple kriging (GSLIB's 4,
/// `SGSIM.FOR` l. 951; D-087).
pub const GSLIB_ORDINARY_MIN_NEIGHBOURS: usize = 4;

/// Two data within L1 [`GSLIB_AT_NODE`] of one node under the data search
/// (D-085).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnTwoDataAtNode {
    /// Fail, naming both data and the node.
    #[default]
    Error,
    /// GSLIB's behaviour: the node takes the later datum's value (data
    /// order; `SGSIM.FOR` l. 982–994). Both data stay in the data search.
    KeepLast,
}

/// A singular kriging system (D-086).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GaussianSingular {
    /// Fail with [`Error::SingularSystem`] (D-055's rank test).
    #[default]
    Error,
    /// GSLIB's behaviour: `ksol`'s pivot test (none for one equation), and
    /// a singular node drawn from N(0, 1) (`SGSIM.FOR` l. 1491–1507).
    GslibPrior,
}

/// The policies for GSLIB's silent coercions in `sgsim`. The defaults fail
/// explicitly; [`GaussianPolicies::gslib`] selects GSLIB's behaviour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GaussianPolicies {
    /// Two data at one node under the data search (D-085).
    pub two_data_at_node: OnTwoDataAtNode,
    /// A singular system (D-086).
    pub singular: GaussianSingular,
    /// A negative variance (D-086, D-063): [`VarianceReport::Raw`] takes any
    /// negative variance as 0, as GSLIB.
    pub variance: VarianceReport,
    /// Fewer than `ndmin` data (D-086): [`OnTooFewData::Unestimated`]
    /// leaves the node unestimated, uninformed and without a uniform, as
    /// GSLIB.
    pub too_few_data: OnTooFewData,
}

impl GaussianPolicies {
    /// GSLIB's behaviour for every policy.
    #[must_use]
    pub const fn gslib() -> Self {
        Self {
            two_data_at_node: OnTwoDataAtNode::KeepLast,
            singular: GaussianSingular::GslibPrior,
            variance: VarianceReport::Raw,
            too_few_data: OnTooFewData::Unestimated,
        }
    }
}

/// What a Gaussian simulation computes: the normal-score covariance, the
/// kriging, and the policies.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianConfig {
    model: CovarianceModel,
    kriging: GaussianKriging,
    policies: GaussianPolicies,
}

impl GaussianConfig {
    /// A configuration. The model should have a sill of 1, as the data are
    /// normal scores; another sill is allowed, as GSLIB allows it. A power
    /// structure cannot be given: it has no covariance (GSLIB stops,
    /// D-095).
    #[must_use]
    pub const fn new(
        model: CovarianceModel,
        kriging: GaussianKriging,
        policies: GaussianPolicies,
    ) -> Self {
        Self {
            model,
            kriging,
            policies,
        }
    }

    /// The normal-score covariance model.
    #[must_use]
    pub const fn model(&self) -> &CovarianceModel {
        &self.model
    }

    /// The kriging.
    #[must_use]
    pub const fn kriging(&self) -> GaussianKriging {
        self.kriging
    }

    /// The policies.
    #[must_use]
    pub const fn policies(&self) -> GaussianPolicies {
        self.policies
    }
}

/// A realization's random path ([`GaussianSimulation::path`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaussianPath {
    /// Node indices in visiting order.
    order: Vec<usize>,
    /// Each node's position in `order`.
    rank: Vec<usize>,
}

impl GaussianPath {
    /// The nodes in visiting order.
    #[must_use]
    pub fn order(&self) -> &[usize] {
        &self.order
    }
}

/// The plan of one path position ([`GaussianSimulation::plan_at`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianPlan(Planned);

#[derive(Debug, Clone, PartialEq)]
enum Planned {
    /// The node holds a datum's value.
    Fixed,
    /// Too few data, under [`OnTooFewData::Unestimated`].
    Unestimated,
    Node(NodePlan),
}

/// A neighbour in a kriging system: a datum (its row) or a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Neighbour {
    Datum(usize),
    Node(usize),
}

/// What a simulated node is drawn from, fixed before any value is known:
/// N(`mean + Σ wᵢ yᵢ`, `sd²`).
#[derive(Debug, Clone, PartialEq)]
struct NodePlan {
    neighbours: Vec<Neighbour>,
    weights: Vec<f64>,
    mean: f64,
    sd: f64,
    /// Under ordinary kriging, solved by simple kriging (D-087).
    ordinary_as_simple: bool,
}

/// One realization: a value per node, x fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianRealization {
    /// The simulated value or the datum held, in normal-score units; `None`
    /// for a node left unestimated under [`OnTooFewData::Unestimated`].
    pub values: Vec<Option<f64>>,
    /// What GSLIB's rules for sparse neighbourhoods did (SG39).
    pub report: GaussianReport,
}

/// The counts of one realization's nodes that GSLIB's rules for sparse
/// neighbourhoods solved another way (D-087; SG39). They depend on the
/// realization's path, so differ between realizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct GaussianReport {
    /// Under [`GaussianKriging::Ordinary`], the simulated nodes with fewer
    /// than [`GSLIB_ORDINARY_MIN_NEIGHBOURS`] data and nodes, none
    /// included, which were solved by simple kriging; 0 under simple
    /// kriging.
    pub ordinary_as_simple: usize,
}

impl GaussianReport {
    const fn count(&mut self, plan: &NodePlan) {
        if plan.ordinary_as_simple {
            self.ordinary_as_simple += 1;
        }
    }
}

/// A datum's value at a node.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FixedNode {
    value: f64,
    /// Whether later node searches find it (two-part search only).
    informed: bool,
}

/// A configured Gaussian simulation of one grid and data set (normal
/// scores); realizations are drawn from it, each from its own uniforms, and
/// it can be shared between threads.
#[derive(Debug)]
pub struct GaussianSimulation<'a> {
    config: &'a GaussianConfig,
    data: &'a [Sample],
    grid: &'a Grid,
    search: Option<(DataSearch, SuperBlock)>,
    node_search: NodeSearch,
    table: CovarianceTable,
    multiple_grid: Option<usize>,
    /// The datum's value each node holds, if any.
    fixed: Vec<Option<FixedNode>>,
    /// Nodes left unestimated under [`OnTooFewData::Unestimated`]: a fact
    /// of the data's geometry, the same in every realization.
    skipped: Vec<bool>,
}

fn at_node(node: usize, location: Point3) -> impl FnOnce(Error) -> Error {
    move |e| Error::AtNode {
        node,
        location,
        threshold: None,
        source: Box::new(e),
    }
}

impl<'a> GaussianSimulation<'a> {
    /// Prepare a simulation of `grid` conditioned on `data` (normal scores):
    /// fix data at nodes (D-085), and build the node search and the
    /// covariance table.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for two data at one node under
    /// [`OnTwoDataAtNode::Error`], or data breaking the two-part search's
    /// policies; the node search's and the table's errors.
    pub fn new(
        config: &'a GaussianConfig,
        data: &'a [Sample],
        grid: &'a Grid,
        search: &GaussianSearch,
    ) -> Result<Self> {
        let model = config.model();
        let node_search = NodeSearch::new(
            grid,
            &search.nodes,
            model,
            search.max_nodes,
            search.node_octants,
            search.extent,
        )?;
        let table = CovarianceTable::covering(grid, std::slice::from_ref(model), &node_search)?;
        let (fixed, data_search) = match search.conditioning {
            GaussianConditioning::Search(data_search) => (
                fix_near_nodes(data, grid, config.policies().two_data_at_node)?,
                Some((data_search, SuperBlock::new(data))),
            ),
            GaussianConditioning::AssignToNodes { shared, outside } => (
                assign_to_nodes(data, grid, shared, outside)?
                    .into_iter()
                    .map(|row| {
                        row.and_then(|r| data.get(r)).map(|d| FixedNode {
                            value: d.value(),
                            informed: true,
                        })
                    })
                    .collect(),
                None,
            ),
        };
        let skipped = match &data_search {
            Some((s, block)) if config.policies().too_few_data == OnTooFewData::Unestimated => {
                fixed
                    .iter()
                    .enumerate()
                    .map(|(node, f)| {
                        f.is_none()
                            && matches!(
                                s.select(block, grid.node(node)),
                                Err(Error::TooFewData { .. })
                            )
                    })
                    .collect()
            }
            Some(_) | None => vec![false; grid.len()],
        };
        Ok(Self {
            config,
            data,
            grid,
            search: data_search,
            node_search,
            table,
            multiple_grid: search.multiple_grid,
            fixed,
            skipped,
        })
    }

    /// The realization's random path, from the first uniforms of `uniform`
    /// (one per node, SG2).
    pub fn path(&self, uniform: &mut impl FnMut() -> f64) -> GaussianPath {
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid);
        let mut rank = vec![0; order.len()];
        for (position, &node) in order.iter().enumerate() {
            if let Some(r) = rank.get_mut(node) {
                *r = position;
            }
        }
        GaussianPath { order, rank }
    }

    /// The plan of path position `position` (D-069): which data and nodes
    /// its system holds, its weights and its standard deviation. It depends
    /// on the path and the locations only, never on a value, so positions
    /// may be planned in any order, on any thread.
    ///
    /// # Errors
    /// As [`GaussianSimulation::realization`], for this position;
    /// [`Error::InvalidInput`] if `position` is outside the path.
    pub fn plan_at(&self, path: &GaussianPath, position: usize) -> Result<GaussianPlan> {
        let node = *path.order.get(position).ok_or_else(|| {
            Error::invalid("path position", format!("{position} is outside the path"))
        })?;
        let earlier = |i: usize| path.rank.get(i).is_some_and(|&r| r < position);
        let informed = |i: usize| {
            self.fixed_at(i).map_or_else(
                || earlier(i) && !self.skipped.get(i).copied().unwrap_or(true),
                |f| f.informed,
            )
        };
        self.plan(node, informed).map(GaussianPlan)
    }

    /// One realization, drawing its uniforms from `uniform`
    /// ([`GaussianSimulation::path`], then one per simulated node in path
    /// order), planned in chunks of [`PLAN_CHUNK`] and passed in path order.
    ///
    /// # Errors
    /// [`Error::AtNode`] around the first failure in path order: a singular
    /// system, a negative variance or too few data under the default
    /// policies (D-086), a data search's other errors, or a uniform not
    /// strictly between 0 and 1.
    pub fn realization(&self, uniform: &mut impl FnMut() -> f64) -> Result<GaussianRealization> {
        self.realization_with(uniform, |path, positions| {
            positions.map(|p| self.plan_at(path, p)).collect()
        })
    }

    /// [`GaussianSimulation::realization`] with the planning of each chunk
    /// done by `plan_chunk`, which must return the plan of every position of
    /// the range it is given, in order: e.g. computed in parallel
    /// ([`crate::parallel::gaussian_realization`]). The chunks are fixed by
    /// the algorithm ([`PLAN_CHUNK`]), so the result does not depend on how
    /// `plan_chunk` computes them.
    ///
    /// # Errors
    /// As [`GaussianSimulation::realization`]; [`Error::LengthMismatch`] if
    /// `plan_chunk` returns the wrong number of plans.
    pub fn realization_with<P>(
        &self,
        uniform: &mut impl FnMut() -> f64,
        mut plan_chunk: P,
    ) -> Result<GaussianRealization>
    where
        P: FnMut(&GaussianPath, Range<usize>) -> Vec<Result<GaussianPlan>>,
    {
        let path = self.path(uniform);
        let mut values = self.start();
        let mut report = GaussianReport::default();
        let len = path.order.len();
        let mut start = 0;
        while start < len {
            let positions = start..len.min(start.saturating_add(PLAN_CHUNK));
            let plans = plan_chunk(&path, positions.clone());
            check_lengths("plans of a chunk", positions.len(), plans.len())?;
            for (position, plan) in positions.clone().zip(plans) {
                let Planned::Node(plan) = plan?.0 else {
                    continue;
                };
                let Some(&node) = path.order.get(position) else {
                    continue;
                };
                let value = self.value(node, &plan, &values, uniform())?;
                if let Some(slot) = values.get_mut(node) {
                    *slot = Some(value);
                }
                report.count(&plan);
            }
            start = positions.end;
        }
        Ok(GaussianRealization { values, report })
    }

    /// The fused loop: each node planned from the current state and drawn
    /// at once. The reference the planned realization is checked against
    /// (SG38).
    #[cfg(test)]
    fn fused(&self, uniform: &mut impl FnMut() -> f64) -> Result<GaussianRealization> {
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid);
        let mut values = self.start();
        let mut report = GaussianReport::default();
        let mut informed: Vec<bool> = self
            .fixed
            .iter()
            .map(|f| f.is_some_and(|f| f.informed))
            .collect();
        for &node in &order {
            let Planned::Node(plan) =
                self.plan(node, |i| informed.get(i).copied().unwrap_or(false))?
            else {
                continue;
            };
            let value = self.value(node, &plan, &values, uniform())?;
            if let Some(slot) = values.get_mut(node) {
                *slot = Some(value);
            }
            if let Some(flag) = informed.get_mut(node) {
                *flag = true;
            }
            report.count(&plan);
        }
        Ok(GaussianRealization { values, report })
    }

    /// The data's values at the nodes they fix.
    fn start(&self) -> Vec<Option<f64>> {
        self.fixed.iter().map(|f| f.map(|f| f.value)).collect()
    }

    fn fixed_at(&self, node: usize) -> Option<FixedNode> {
        self.fixed.get(node).copied().flatten()
    }

    /// The plan of `node`, given which nodes are informed (D-069):
    /// value-free.
    fn plan(&self, node: usize, informed: impl Fn(usize) -> bool) -> Result<Planned> {
        if self.fixed_at(node).is_some() {
            return Ok(Planned::Fixed);
        }
        let target = self.grid.node(node);
        let mut neighbours = Vec::new();
        if let Some((search, block)) = &self.search {
            let found = self
                .config
                .policies()
                .too_few_data
                .resolve(search.select(block, target))
                .map_err(at_node(node, target))?;
            let Some(rows) = found else {
                return Ok(Planned::Unestimated);
            };
            neighbours.extend(rows.into_iter().map(Neighbour::Datum));
        }
        let nodes = self
            .node_search
            .select(self.grid, node, informed)
            .map_err(at_node(node, target))?;
        neighbours.extend(nodes.into_iter().map(Neighbour::Node));
        if neighbours.is_empty() {
            // Simple kriging with no data (D-086), under OK too (D-087).
            let c0 = self.config.model().sill();
            return Ok(Planned::Node(NodePlan {
                neighbours,
                weights: Vec::new(),
                mean: 0.0,
                sd: c0.max(0.0).sqrt(),
                ordinary_as_simple: self.config.kriging() == GaussianKriging::Ordinary,
            }));
        }
        self.krige(node, target, neighbours)
            .map(Planned::Node)
            .map_err(at_node(node, target))
    }

    /// The cell offset from node `b` to node `a`.
    fn offset(&self, a: usize, b: usize) -> [i64; 3] {
        let cell = |i: usize| {
            self.grid
                .cell_of(i)
                .map(|c| i64::try_from(c).unwrap_or(i64::MAX))
        };
        let (ca, cb) = (cell(a), cell(b));
        [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]]
    }

    /// The kriging plan of `node` from its neighbours: data first, nearest
    /// first, then nodes in the node search's order (`krige`).
    fn krige(&self, node: usize, target: Point3, neighbours: Vec<Neighbour>) -> Result<NodePlan> {
        let model = self.config.model();
        let location = |nb: Neighbour| match nb {
            Neighbour::Datum(d) => self.data.get(d).map_or(target, Sample::location),
            Neighbour::Node(i) => self.grid.node(i),
        };
        let between = |a: &Neighbour, b: &Neighbour| match (*a, *b) {
            (Neighbour::Node(i), Neighbour::Node(j)) => self
                .table
                .get(0, self.offset(i, j))
                .unwrap_or_else(|| model.covariance(location(*a), location(*b))),
            (x, y) => model.covariance(location(x), location(y)),
        };
        let to_target = |a: &Neighbour| match *a {
            Neighbour::Node(i) => self
                .table
                .get(0, self.offset(node, i))
                .unwrap_or_else(|| model.covariance(target, location(*a))),
            Neighbour::Datum(_) => model.covariance(target, location(*a)),
        };
        let mut matrix = symmetric_matrix(&neighbours, between);
        let mut rhs: Vec<f64> = neighbours.iter().map(to_target).collect();
        let policies = self.config.policies();
        let legacy = policies.singular == GaussianSingular::GslibPrior;
        let c0 = model.sill();
        // D-087: OK only with enough neighbours, else SK.
        let kriging = self.config.kriging();
        let ordinary = kriging == GaussianKriging::Ordinary
            && neighbours.len() >= GSLIB_ORDINARY_MIN_NEIGHBOURS;
        let ordinary_as_simple = kriging == GaussianKriging::Ordinary && !ordinary;
        let system = if ordinary {
            "ordinary Gaussian"
        } else {
            "simple Gaussian"
        };
        if ordinary {
            // GSLIB's unbias row and column of 1s (l. 1424–1432). Scaled to
            // the sill here, as `kt3d`'s, which keeps the rank test unit-free
            // and changes no weight; the legacy policy keeps GSLIB's 1s, for
            // its pivot test. The variance below is the same either way: the
            // multiplier's term is `x[n]·rhs[n]`.
            let border = if legacy || !(c0.is_finite() && c0 > 0.0) {
                1.0
            } else {
                c0
            };
            let n = neighbours.len();
            matrix = matrix.resize(n + 1, n + 1, border);
            if let Some(corner) = matrix.get_mut((n, n)) {
                *corner = 0.0;
            }
            rhs.push(border);
        }
        // GSLIB solves one equation as `r/a`, untested (l. 1491).
        if legacy && matrix.nrows() > 1 && gslib_ksol_singular(matrix.clone()) {
            return Ok(NodePlan {
                neighbours: Vec::new(),
                weights: Vec::new(),
                mean: 0.0,
                sd: 1.0,
                ordinary_as_simple,
            });
        }
        let rank = if legacy { Rank::Report } else { Rank::Enforce };
        let b = DVector::from_column_slice(&rhs);
        let solved = if ordinary {
            solve_general(matrix, &b, system, rank)?
        } else {
            solve_spd(matrix, &b, system, rank)?
        };
        // GSLIB's `cstdev = cbb − Σ s(i)·rr(i)`, in neighbour order, then
        // `− s(na+1)` under OK (l. 1517–1527).
        let variance = solved
            .x
            .iter()
            .zip(&rhs)
            .fold(c0, |v, (w, r)| (-w).mul_add(*r, v));
        let weights: Vec<f64> = solved.x.iter().take(neighbours.len()).copied().collect();
        Ok(NodePlan {
            neighbours,
            weights,
            mean: 0.0,
            sd: standard_deviation(variance, solved.cond, c0, target, system, policies.variance)?,
            ordinary_as_simple,
        })
    }

    /// The value of a simulated node from its plan, the current values and
    /// its uniform `u`: `mean + Σ wᵢ yᵢ + σ·Φ⁻¹(u)`.
    fn value(&self, node: usize, plan: &NodePlan, values: &[Option<f64>], u: f64) -> Result<f64> {
        let wrap = at_node(node, self.grid.node(node));
        let deviate = standard_normal_quantile(u).map_err(wrap)?;
        let mut mean = plan.mean;
        for (&nb, &w) in plan.neighbours.iter().zip(&plan.weights) {
            let y = match nb {
                Neighbour::Datum(d) => self.data.get(d).map(Sample::value),
                Neighbour::Node(i) => values.get(i).copied().flatten(),
            }
            .ok_or_else(|| {
                Error::invalid("neighbour", format!("{nb:?} of node {node} has no value"))
            })?;
            mean = w.mul_add(y, mean);
        }
        Ok(plan.sd.mul_add(deviate, mean))
    }
}

/// The standard deviation of a kriging variance (D-086): a variance below
/// D-063's bound is [`Error::NegativeVariance`] unless `report` is
/// [`VarianceReport::Raw`]; any negative variance left is taken as 0, as
/// GSLIB does (`SGSIM.FOR` l. 1538–1542).
fn standard_deviation(
    variance: f64,
    cond: f64,
    c0: f64,
    target: Point3,
    system: &'static str,
    report: VarianceReport,
) -> Result<f64> {
    checked_variance(variance, cond, c0, target, system, report).map(|v| v.max(0.0).sqrt())
}

/// GSLIB's data at nodes under the data search (`SGSIM.FOR` l. 856–883,
/// 982–994): each datum within L1 [`GSLIB_AT_NODE`] of its nearest node
/// (clamped to the grid, `getindx`) fixes that node, which is then not
/// informed (D-085).
fn fix_near_nodes(
    data: &[Sample],
    grid: &Grid,
    two: OnTwoDataAtNode,
) -> Result<Vec<Option<FixedNode>>> {
    let mut rows: Vec<Option<usize>> = vec![None; grid.len()];
    for (row, d) in data.iter().enumerate() {
        let (cell, _) = grid.clamped_cell(d.location());
        let Some(index) = grid.index_of(cell) else {
            continue;
        };
        if l1(grid.node(index), d.location()) > GSLIB_AT_NODE {
            continue;
        }
        let Some(slot) = rows.get_mut(index) else {
            continue;
        };
        if let (Some(earlier), OnTwoDataAtNode::Error) = (*slot, two) {
            return Err(Error::invalid(
                "data at nodes",
                format!(
                    "data {} and {} are both within L1 {GSLIB_AT_NODE} of node {} at {:?}",
                    earlier + 1,
                    row + 1,
                    index + 1,
                    grid.node(index)
                ),
            ));
        }
        *slot = Some(row);
    }
    Ok(rows
        .into_iter()
        .map(|row| {
            row.and_then(|r| data.get(r)).map(|d| FixedNode {
                value: d.value(),
                informed: false,
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kriging::{ordinary_kriging_solution, simple_kriging_solution};
    use crate::model::{Kind, Structure, VariogramModel};
    use crate::simulation::Axis;
    use rand::distr::Open01;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn square(n: usize) -> Grid {
        let axis = |count| Axis {
            count,
            first_center: 0.5,
            spacing: 1.0,
        };
        Grid::new(axis(n), axis(n), axis(1)).unwrap()
    }

    fn model(nugget: f64, sill: f64, range: f64) -> CovarianceModel {
        CovarianceModel::try_from(
            VariogramModel::new(
                nugget,
                vec![Structure::isotropic(Kind::Spherical, sill, range).unwrap()],
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn config(model: CovarianceModel, policies: GaussianPolicies) -> GaussianConfig {
        GaussianConfig::new(model, GaussianKriging::Simple, policies)
    }

    fn data_search(radius: f64, min: usize, max: usize) -> GaussianConditioning {
        GaussianConditioning::Search(
            DataSearch::new(SearchEllipsoid::isotropic(radius).unwrap(), min, max).unwrap(),
        )
    }

    fn search(conditioning: GaussianConditioning, node_radius: f64) -> GaussianSearch {
        GaussianSearch {
            conditioning,
            nodes: SearchEllipsoid::isotropic(node_radius).unwrap(),
            max_nodes: 8,
            node_octants: None,
            extent: TableExtent::Ellipsoid,
            multiple_grid: None,
        }
    }

    fn sample(x: f64, y: f64, value: f64) -> Sample {
        Sample::new(Point3::new(x, y, 0.5), value).unwrap()
    }

    /// `n` uniforms in (0, 1) from a fixed stream.
    fn uniforms(seed: u64, n: usize) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..n).map(|_| rng.sample(Open01)).collect()
    }

    /// A source handing out `values` in order and counting the draws.
    fn replay<'v>(values: &'v [f64], count: &'v mut usize) -> impl FnMut() -> f64 + 'v {
        move || {
            let next = values[*count];
            *count += 1;
            next
        }
    }

    /// The path drawn from `values`.
    fn path_of(sim: &GaussianSimulation<'_>, values: &[f64]) -> GaussianPath {
        let mut drawn = 0;
        sim.path(&mut replay(values, &mut drawn))
    }

    /// A realization from `values`, and the number of uniforms it drew.
    fn run(sim: &GaussianSimulation<'_>, values: &[f64]) -> (Result<GaussianRealization>, usize) {
        let mut drawn = 0;
        let result = sim.realization(&mut replay(values, &mut drawn));
        (result, drawn)
    }

    fn bits(realization: &GaussianRealization) -> Vec<Option<u64>> {
        realization
            .values
            .iter()
            .map(|v| v.map(f64::to_bits))
            .collect()
    }

    fn source(err: &Error) -> &Error {
        if let Error::AtNode { source, .. } = err {
            source
        } else {
            err
        }
    }

    /// Every position's plan, in path order.
    fn plans(sim: &GaussianSimulation<'_>, path: &GaussianPath) -> Vec<Planned> {
        (0..path.order().len())
            .map(|position| sim.plan_at(path, position).unwrap().0)
            .collect()
    }

    fn node_plan(planned: Planned) -> NodePlan {
        match planned {
            Planned::Node(plan) => plan,
            other @ (Planned::Fixed | Planned::Unestimated) => {
                panic!("a simulated node, not {other:?}")
            }
        }
    }

    fn scattered(n: u32) -> Vec<Sample> {
        (0..n)
            .map(|i| {
                let f = f64::from(i);
                let (x, y) = ((f * 0.618_034).fract() * 9.0, (f * 0.414_214).fract() * 9.0);
                sample(x + 0.21, y + 0.37, (f * 0.7).sin())
            })
            .collect()
    }

    #[test]
    fn path_is_gslib_path_of_the_first_uniforms() {
        // SG2, with and without a multiple grid.
        let grid = square(24);
        let cfg = config(model(0.0, 1.0, 6.0), GaussianPolicies::default());
        let us = uniforms(1, grid.len());
        for levels in [None, Some(2)] {
            let mut searches = search(data_search(5.0, 0, 8), 3.0);
            searches.multiple_grid = levels;
            let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
            let (mut drawn, mut reference) = (0, 0);
            let path = sim.path(&mut replay(&us, &mut drawn));
            assert_eq!(
                path.order(),
                gslib_path_with(&mut replay(&us, &mut reference), &grid, levels),
                "{levels:?}"
            );
            assert_eq!(drawn, grid.len(), "one uniform per node");
        }
    }

    #[test]
    fn nothing_found_is_the_quantile_of_the_uniform() {
        // SG4 and SG12 (D-096): a node radius below the spacing finds
        // nothing, so each node is σ·Φ⁻¹(u) with σ² = C(0), bit for bit.
        let grid = square(6);
        for sill in [1.0, 2.0] {
            let cfg = config(model(0.0, sill, 4.0), GaussianPolicies::default());
            let searches = search(data_search(5.0, 0, 8), 0.5);
            let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
            let us = uniforms(2, 2 * grid.len());
            let (realization, drawn) = run(&sim, &us);
            let realization = realization.unwrap();
            assert_eq!(drawn, 2 * grid.len(), "path, then one per node");
            let path = path_of(&sim, &us);
            for (position, &node) in path.order().iter().enumerate() {
                let u = us[grid.len() + position];
                let expected = sill.sqrt() * standard_normal_quantile(u).unwrap();
                assert_eq!(
                    realization.values[node].map(f64::to_bits),
                    Some(expected.to_bits()),
                    "node {node}, sill {sill}"
                );
            }
        }
    }

    #[test]
    fn a_uniform_outside_the_open_interval_is_an_error() {
        // SG4: 0 and 1 have no normal quantile.
        let grid = square(3);
        let cfg = config(model(0.0, 1.0, 4.0), GaussianPolicies::default());
        let searches = search(data_search(5.0, 0, 8), 2.0);
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
        for bad in [0.0, 1.0, f64::NAN] {
            let mut us = uniforms(3, 2 * grid.len());
            us[grid.len() + 4] = bad;
            let err = run(&sim, &us).0.unwrap_err();
            assert!(matches!(err, Error::AtNode { .. }), "{err}");
            assert!(matches!(source(&err), Error::InvalidInput { .. }), "{err}");
        }
    }

    #[test]
    fn draws_one_uniform_per_simulated_node() {
        // SG3: fixed and unestimated nodes draw none; changing simulated node
        // j's uniform changes nothing visited before it.
        let grid = square(8);
        let policies = GaussianPolicies {
            too_few_data: OnTooFewData::Unestimated,
            ..GaussianPolicies::default()
        };
        let cfg = config(model(0.0, 1.0, 4.0), policies);
        let data = [sample(2.5, 2.5, 1.2), sample(5.5, 5.5, -0.4)];
        let radius = 2.0;
        let searches = search(data_search(radius, 1, 4), 3.0);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        // Independently: a node is fixed if a datum is at it, skipped if no
        // datum is within the radius.
        let distance = |node: usize, datum: &Sample| grid.node(node).distance(datum.location());
        let fixed = |node: usize| data.iter().any(|d| distance(node, d) < 1e-12);
        let skipped =
            |node: usize| !fixed(node) && !data.iter().any(|d| distance(node, d) <= radius);
        let simulated: Vec<usize> = (0..grid.len())
            .filter(|&node| !fixed(node) && !skipped(node))
            .collect();
        assert!(
            !simulated.is_empty() && simulated.len() < grid.len() - 2,
            "a mix: {}",
            simulated.len()
        );

        let us = uniforms(4, 2 * grid.len());
        let (first, drawn) = run(&sim, &us);
        let first = first.unwrap();
        assert_eq!(drawn, grid.len() + simulated.len());
        for node in 0..grid.len() {
            assert_eq!(first.values[node].is_none(), skipped(node), "node {node}");
        }

        let path = path_of(&sim, &us);
        let order: Vec<usize> = path
            .order()
            .iter()
            .copied()
            .filter(|node| simulated.contains(node))
            .collect();
        let j = order.len().div_euclid(2);
        let mut changed = us;
        changed[grid.len() + j] = 1.0 - changed[grid.len() + j];
        let second = run(&sim, &changed).0.unwrap();
        let at = path.order().iter().position(|&n| n == order[j]).unwrap();
        for &node in &path.order()[..at] {
            assert_eq!(
                first.values[node], second.values[node],
                "node {node} before"
            );
        }
        assert_ne!(
            first.values[order[j]], second.values[order[j]],
            "node j itself"
        );
    }

    #[test]
    fn planned_realizations_equal_the_fused_loop() {
        // SG38 (sequential half): both strategies, a multiple grid, and
        // GSLIB's policies with unestimated nodes.
        let grid = square(12);
        let data = scattered(15);
        let cases = [
            (GaussianPolicies::default(), data_search(4.0, 0, 6), None),
            (GaussianPolicies::gslib(), data_search(2.0, 2, 6), Some(2)),
            (
                GaussianPolicies::default(),
                GaussianConditioning::AssignToNodes {
                    shared: OnSharedNode::KeepClosest,
                    outside: OutsideGrid::Error,
                },
                Some(1),
            ),
        ];
        let krigings = [GaussianKriging::Simple, GaussianKriging::Ordinary];
        for (case, ((policies, conditioning, levels), kriging)) in cases
            .into_iter()
            .flat_map(|c| krigings.map(|k| (c, k)))
            .enumerate()
        {
            let cfg = GaussianConfig::new(model(0.1, 0.9, 5.0), kriging, policies);
            let mut searches = search(conditioning, 4.0);
            searches.multiple_grid = levels;
            let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
            for seed in 0..3 {
                let us = uniforms(10 + seed, 2 * grid.len());
                let (planned, drawn) = run(&sim, &us);
                let planned = planned.unwrap();
                let mut fused_drawn = 0;
                let fused = sim.fused(&mut replay(&us, &mut fused_drawn)).unwrap();
                assert_eq!(bits(&planned), bits(&fused), "case {case}, seed {seed}");
                assert_eq!(planned.report, fused.report, "case {case}, seed {seed}");
                assert_eq!(drawn, fused_drawn, "case {case}: the same draws");
            }
        }
    }

    #[test]
    fn a_datum_within_tiny_fixes_its_node() {
        // SG6: L1 0.00009 fixes the node, L1 0.00011 does not.
        let grid = square(6);
        let cfg = config(model(0.0, 1.0, 5.0), GaussianPolicies::default());
        let data = [
            sample(2.5 + 0.000_05, 2.5 + 0.000_04, 1.7),
            sample(4.5 + 0.000_11, 1.5, -0.8),
        ];
        let searches = search(data_search(10.0, 0, 8), 3.0);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        let near = grid.node_index(Point3::new(2.5, 2.5, 0.5)).unwrap();
        let far = grid.node_index(Point3::new(4.5, 1.5, 0.5)).unwrap();
        for seed in 0..3 {
            let us = uniforms(20 + seed, 2 * grid.len());
            let (realization, drawn) = run(&sim, &us);
            let realization = realization.unwrap();
            assert_eq!(
                realization.values[near].map(f64::to_bits),
                Some(1.7_f64.to_bits()),
                "the datum's value"
            );
            assert!(realization.values[far].is_some_and(|v| v.to_bits() != (-0.8_f64).to_bits()));
            assert_eq!(drawn, 2 * grid.len() - 1, "the fixed node draws none");
            for planned in plans(&sim, &path_of(&sim, &us)) {
                if let Planned::Node(plan) = planned {
                    assert!(
                        !plan.neighbours.contains(&Neighbour::Node(near)),
                        "uninformed"
                    );
                    assert!(plan.neighbours.contains(&Neighbour::Datum(0)), "searched");
                }
            }
        }
    }

    #[test]
    fn two_data_at_one_node() {
        // SG7: an error by default; GSLIB keeps the later, both searched.
        let grid = square(6);
        let data = [
            sample(2.5 + 0.000_03, 2.5, 0.4),
            sample(2.5 - 0.000_02, 2.5 + 0.000_01, 0.9),
        ];
        let searches = search(data_search(10.0, 0, 8), 3.0);
        let strict = config(model(0.2, 0.8, 5.0), GaussianPolicies::default());
        let err = GaussianSimulation::new(&strict, &data, &grid, &searches).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("data 1 and 2"), "{err}");

        let keep = GaussianPolicies {
            two_data_at_node: OnTwoDataAtNode::KeepLast,
            ..GaussianPolicies::default()
        };
        let cfg = config(model(0.2, 0.8, 5.0), keep);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        let node = grid.node_index(Point3::new(2.5, 2.5, 0.5)).unwrap();
        let us = uniforms(30, 2 * grid.len());
        let realization = run(&sim, &us).0.unwrap();
        assert_eq!(
            realization.values[node].map(f64::to_bits),
            Some(0.9_f64.to_bits()),
            "the later datum"
        );
        let plan = node_plan(sim.plan_at(&path_of(&sim, &us), 0).unwrap().0);
        assert!(
            plan.neighbours.contains(&Neighbour::Datum(0))
                && plan.neighbours.contains(&Neighbour::Datum(1)),
            "both data searched"
        );
    }

    #[test]
    fn the_two_part_search_holds_informed_data() {
        // SG8: a held datum is a node neighbour; no datum is searched.
        let grid = square(6);
        let cfg = config(model(0.0, 1.0, 5.0), GaussianPolicies::default());
        let data = [sample(2.3, 2.6, 0.7)];
        let searches = search(
            GaussianConditioning::AssignToNodes {
                shared: OnSharedNode::Error,
                outside: OutsideGrid::Error,
            },
            3.0,
        );
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        let held = grid.node_index(Point3::new(2.5, 2.5, 0.5)).unwrap();
        let us = uniforms(40, 2 * grid.len());
        let (realization, drawn) = run(&sim, &us);
        assert_eq!(
            realization.unwrap().values[held].map(f64::to_bits),
            Some(0.7_f64.to_bits())
        );
        assert_eq!(drawn, 2 * grid.len() - 1);
        let path = path_of(&sim, &us);
        let first = path.order().iter().position(|&n| n != held).unwrap();
        let plan = node_plan(sim.plan_at(&path, first).unwrap().0);
        assert!(plan.neighbours.contains(&Neighbour::Node(held)), "informed");
        assert!(
            plan.neighbours
                .iter()
                .all(|n| matches!(n, Neighbour::Node(_))),
            "no data search"
        );
    }

    #[test]
    fn a_singular_system_is_an_error_or_gslibs_prior() {
        // SG9: two data at one location, no nugget.
        let grid = square(5);
        let data = [sample(2.3, 2.7, 0.5), sample(2.3, 2.7, 0.6)];
        let searches = search(data_search(10.0, 0, 8), 3.0);
        let us = uniforms(50, 2 * grid.len());

        let strict = config(model(0.0, 1.0, 5.0), GaussianPolicies::default());
        let strict_sim = GaussianSimulation::new(&strict, &data, &grid, &searches).unwrap();
        let err = run(&strict_sim, &us).0.unwrap_err();
        let path = path_of(&strict_sim, &us);
        let Error::AtNode { node, .. } = err else {
            panic!("names the node: {err}");
        };
        assert_eq!(node, path.order()[0], "the first in path order");
        assert!(
            matches!(source(&err), Error::SingularSystem { .. }),
            "{err}"
        );

        let legacy = config(model(0.0, 1.0, 5.0), GaussianPolicies::gslib());
        let legacy_sim = GaussianSimulation::new(&legacy, &data, &grid, &searches).unwrap();
        let plan = node_plan(legacy_sim.plan_at(&path, 0).unwrap().0);
        assert!(plan.neighbours.is_empty(), "N(0, 1): {plan:?}");
        assert_eq!(plan.sd.to_bits(), 1.0_f64.to_bits(), "N(0, 1)");
        assert!(run(&legacy_sim, &us).0.is_ok());
    }

    #[test]
    fn gslib_solves_one_equation_untested() {
        // SG9: GSLIB's `ksol` test is not applied to one equation
        // (`SGSIM.FOR` l. 1491), so a lone datum is kriged, not N(0, 1).
        let grid = square(5);
        let data = [sample(2.3, 2.7, 0.5)];
        let searches = search(data_search(10.0, 0, 8), 0.5);
        let legacy = config(model(0.0, 1.0, 5.0), GaussianPolicies::gslib());
        let sim = GaussianSimulation::new(&legacy, &data, &grid, &searches).unwrap();
        let us = uniforms(51, 2 * grid.len());
        for planned in plans(&sim, &path_of(&sim, &us)) {
            let plan = node_plan(planned);
            assert_eq!(plan.neighbours, [Neighbour::Datum(0)]);
            assert!(plan.weights[0] > 0.0 && plan.sd < 1.0, "kriged: {plan:?}");
        }
    }

    #[test]
    fn negative_variances() {
        // SG10.
        let target = Point3::new(0.0, 0.0, 0.0);
        let sd = |variance: f64, report: VarianceReport| {
            standard_deviation(variance, 10.0, 1.0, target, "simple Gaussian", report)
        };
        let sd_bits =
            |variance: f64, report: VarianceReport| sd(variance, report).unwrap().to_bits();
        assert_eq!(sd_bits(0.25, VarianceReport::Checked), 0.5_f64.to_bits());
        assert_eq!(
            sd_bits(-1e-15, VarianceReport::Checked),
            0.0_f64.to_bits(),
            "rounding"
        );
        let err = sd(-0.1, VarianceReport::Checked).unwrap_err();
        assert!(matches!(err, Error::NegativeVariance { .. }), "{err}");
        assert_eq!(
            sd_bits(-0.1, VarianceReport::Raw),
            0.0_f64.to_bits(),
            "GSLIB's 0"
        );
    }

    #[test]
    fn too_few_data() {
        // SG11: an error by default; GSLIB's unestimated nodes are never
        // neighbours.
        let grid = square(8);
        let data = [sample(2.3, 2.3, 0.5), sample(6.2, 6.2, -0.5)];
        let narrow = search(data_search(2.0, 2, 4), 3.0);
        let us = uniforms(60, 2 * grid.len());

        let strict = config(model(0.0, 1.0, 5.0), GaussianPolicies::default());
        let strict_sim = GaussianSimulation::new(&strict, &data, &grid, &narrow).unwrap();
        let err = run(&strict_sim, &us).0.unwrap_err();
        let Error::AtNode { node: failed, .. } = err else {
            panic!("names the node: {err}");
        };
        assert_eq!(failed, path_of(&strict_sim, &us).order()[0]);
        assert!(matches!(source(&err), Error::TooFewData { .. }), "{err}");

        let legacy = GaussianPolicies {
            too_few_data: OnTooFewData::Unestimated,
            ..GaussianPolicies::default()
        };
        let cfg = config(model(0.0, 1.0, 5.0), legacy);
        // No node has both data within 2.
        let none = GaussianSimulation::new(&cfg, &data, &grid, &narrow).unwrap();
        let (all_missing, drawn) = run(&none, &us);
        assert!(all_missing.unwrap().values.iter().all(Option::is_none));
        assert_eq!(drawn, grid.len(), "only the path");

        let wider = search(data_search(3.5, 2, 4), 3.0);
        let mixed = GaussianSimulation::new(&cfg, &data, &grid, &wider).unwrap();
        let realization = run(&mixed, &us).0.unwrap();
        let unestimated: Vec<usize> = (0..grid.len())
            .filter(|&i| realization.values[i].is_none())
            .collect();
        assert!(
            !unestimated.is_empty() && unestimated.len() < grid.len(),
            "a mix"
        );
        for planned in plans(&mixed, &path_of(&mixed, &us)) {
            if let Planned::Node(plan) = planned {
                assert!(
                    unestimated
                        .iter()
                        .all(|&i| !plan.neighbours.contains(&Neighbour::Node(i))),
                    "never informed"
                );
            }
        }
    }

    #[test]
    fn table_weights_match_direct_kriging() {
        // The table holds the model's covariances within rounding (SI7), so
        // the weights match direct evaluation within cond·(a few ε).
        let grid = square(10);
        let cfg = config(model(0.1, 0.9, 6.0), GaussianPolicies::default());
        let data = scattered(6);
        let searches = search(data_search(4.0, 0, 4), 3.0);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        let path = path_of(&sim, &uniforms(70, grid.len()));
        let mut checked = 0;
        for (position, planned) in plans(&sim, &path).into_iter().enumerate() {
            let Planned::Node(plan) = planned else {
                continue;
            };
            if plan.neighbours.len() < 3 {
                continue;
            }
            let node = path.order()[position];
            let samples: Vec<Sample> = plan
                .neighbours
                .iter()
                .map(|neighbour| match *neighbour {
                    Neighbour::Datum(row) => data[row],
                    Neighbour::Node(other) => Sample::new(grid.node(other), 0.0).unwrap(),
                })
                .collect();
            let direct =
                simple_kriging_solution(&samples, grid.node(node), cfg.model(), 0.0).unwrap();
            assert!(
                direct.condition < 1e3,
                "well conditioned: {}",
                direct.condition
            );
            let tol = 1e3 * 16.0 * f64::EPSILON;
            for (table, evaluated) in plan.weights.iter().zip(&direct.weights) {
                assert!(
                    (table - evaluated).abs() <= tol,
                    "node {node}: {table} vs {evaluated}"
                );
            }
            let sd = direct.estimate.variance.max(0.0).sqrt();
            assert!(
                (plan.sd - sd).abs() <= tol,
                "node {node}: {} vs {sd}",
                plan.sd
            );
            checked += 1;
        }
        assert!(checked > 10, "{checked} systems compared");
    }

    /// A line of `count` nodes along x from `first`, `spacing` apart, at
    /// y = z = 0.5 (where [`sample`] puts data with y = 0.5).
    fn line(count: usize, first: f64, spacing: f64) -> Grid {
        let one = Axis {
            count: 1,
            first_center: 0.5,
            spacing: 1.0,
        };
        let x = Axis {
            count,
            first_center: first,
            spacing,
        };
        Grid::new(x, one, one).unwrap()
    }

    #[test]
    fn unconditional_moments_are_standard_normal() {
        // Nodes 1000 apart with a range of 1: every node is found but
        // uncorrelated, so the field is 400 independent N(0, 1) draws. The
        // bounds are 5 standard errors: 5/√400 for the mean, 5·√(2/399)
        // for the variance.
        let grid = line(400, 0.0, 1000.0);
        let cfg = config(model(0.0, 1.0, 1.0), GaussianPolicies::default());
        let searches = search(data_search(10.0, 0, 8), 2500.0);
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
        let realization = run(&sim, &uniforms(3, 2 * grid.len())).0.unwrap();
        let values: Vec<f64> = realization.values.into_iter().map(Option::unwrap).collect();
        let n = crate::num::to_f64(values.len());
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        assert!(mean.abs() < 5.0 / n.sqrt(), "mean {mean}");
        let se = (2.0 / (n - 1.0)).sqrt();
        assert!((variance - 1.0).abs() < 5.0 * se, "variance {variance}");
    }

    #[test]
    fn bounded_searches_match_unlimited_when_they_cover_everything() {
        // 7 nodes and 2 data: 12 data and 12 nodes already cover everything,
        // so the systems, and the realizations, are the same bit for bit.
        let grid = line(7, 0.5, 0.5);
        let data = [sample(0.0, 0.5, 1.0), sample(4.0, 0.5, -1.0)];
        let cfg = config(model(0.0, 1.0, 3.0), GaussianPolicies::default());
        let us = uniforms(5, 2 * grid.len());
        let realization = |conditioning: GaussianConditioning, max_nodes: usize| {
            let searches = GaussianSearch {
                conditioning,
                nodes: SearchEllipsoid::unlimited(),
                max_nodes,
                node_octants: None,
                extent: TableExtent::Ellipsoid,
                multiple_grid: None,
            };
            let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
            bits(&run(&sim, &us).0.unwrap())
        };
        let everything = realization(GaussianConditioning::Search(DataSearch::unlimited()), 100);
        let bounded = realization(
            GaussianConditioning::Search(
                DataSearch::new(SearchEllipsoid::unlimited(), 0, 12).unwrap(),
            ),
            12,
        );
        assert_eq!(everything, bounded);
    }

    #[test]
    fn two_part_search_enforces_its_policies() {
        // SG8 (D-028): two data in node 2's cell; one datum off the grid.
        let grid = line(5, 0.0, 1.0);
        let cfg = config(model(0.0, 1.0, 5.0), GaussianPolicies::default());
        let us = uniforms(6, 2 * grid.len());
        let two_part =
            |shared, outside| search(GaussianConditioning::AssignToNodes { shared, outside }, 3.0);
        let simulate = |data: &[Sample], shared, outside| {
            GaussianSimulation::new(&cfg, data, &grid, &two_part(shared, outside))
                .and_then(|sim| run(&sim, &us).0)
        };
        let shared = [sample(1.8, 0.5, 1.0), sample(2.1, 0.5, 2.0)];
        assert!(
            simulate(&shared, OnSharedNode::Error, OutsideGrid::Error).is_err(),
            "shared node"
        );
        let kept = simulate(&shared, OnSharedNode::KeepClosest, OutsideGrid::Error).unwrap();
        assert_eq!(
            kept.values[2].map(f64::to_bits),
            Some(2.0_f64.to_bits()),
            "the closer"
        );
        let outside = [sample(9.0, 0.5, 1.0)];
        assert!(
            simulate(&outside, OnSharedNode::Error, OutsideGrid::Error).is_err(),
            "off the grid"
        );
        let clamped = simulate(&outside, OnSharedNode::Error, OutsideGrid::ClampToEdge).unwrap();
        assert_eq!(
            clamped.values[4].map(f64::to_bits),
            Some(1.0_f64.to_bits()),
            "edge node"
        );
    }

    // --- ordinary kriging (D-087; SG13, SG39) ---------------------------

    /// Six data around the one node of `square(1)`, at (0.5, 0.5); none
    /// within L1 `GSLIB_AT_NODE` of it.
    fn around_one_node() -> Vec<Sample> {
        vec![
            sample(0.0, 1.2, 0.4),
            sample(1.3, 0.1, -1.1),
            sample(-0.8, -0.4, 0.9),
            sample(2.0, 1.9, 0.2),
            sample(-1.5, 1.0, -0.6),
            sample(0.9, -1.7, 1.4),
        ]
    }

    /// The plan of the one node of `square(1)` with the nearest `max` data.
    fn one_node_plan(kriging: GaussianKriging, policies: GaussianPolicies, max: usize) -> NodePlan {
        let grid = square(1);
        let data = around_one_node();
        let cfg = GaussianConfig::new(model(0.2, 1.3, 4.0), kriging, policies);
        let searches = search(data_search(10.0, 0, max), 0.5);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        let path = path_of(&sim, &[0.5]);
        node_plan(sim.plan_at(&path, 0).unwrap().0)
    }

    #[test]
    fn ordinary_kriging_below_four_neighbours_is_simple() {
        // SG13: with 1-3 data, OK's plan is SK's, bit for bit, and counted.
        for policies in [GaussianPolicies::default(), GaussianPolicies::gslib()] {
            for max in 1..GSLIB_ORDINARY_MIN_NEIGHBOURS {
                let ok = one_node_plan(GaussianKriging::Ordinary, policies, max);
                let sk = one_node_plan(GaussianKriging::Simple, policies, max);
                assert_eq!(ok.neighbours.len(), max);
                let weight_bits =
                    |p: &NodePlan| p.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
                assert_eq!(weight_bits(&ok), weight_bits(&sk), "{max} data");
                assert_eq!(ok.sd.to_bits(), sk.sd.to_bits(), "{max} data");
                assert!(
                    ok.ordinary_as_simple && !sk.ordinary_as_simple,
                    "{max} data"
                );
            }
        }
    }

    #[test]
    fn ordinary_kriging_from_four_neighbours() {
        // SG13: with 4 or more data, the weights sum to 1 and the weights and
        // variance are those of an independent OK solve (in variograms, with
        // its own scaling), at a sill of 1.5 with a nugget; under GSLIB's
        // policies too, whose border is GSLIB's 1s.
        let data = around_one_node();
        let target = square(1).node(0);
        let cov = model(0.2, 1.3, 4.0);
        for policies in [GaussianPolicies::default(), GaussianPolicies::gslib()] {
            for max in GSLIB_ORDINARY_MIN_NEIGHBOURS..=data.len() {
                let plan = one_node_plan(GaussianKriging::Ordinary, policies, max);
                assert!(!plan.ordinary_as_simple, "{max} data");
                let rows: Vec<Sample> = plan
                    .neighbours
                    .iter()
                    .map(|nb| match nb {
                        Neighbour::Datum(row) => data[*row],
                        Neighbour::Node(i) => panic!("node {i} in a one-node grid"),
                    })
                    .collect();
                assert_eq!(rows.len(), max);
                let sum: f64 = plan.weights.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-12,
                    "{max} data: weights sum to {sum}"
                );
                let reference = ordinary_kriging_solution(&rows, target, cov.variogram()).unwrap();
                for (w, r) in plan.weights.iter().zip(&reference.weights) {
                    assert!((w - r).abs() < 1e-12, "{max} data: weight {w} vs {r}");
                }
                let variance = plan.sd * plan.sd;
                let expected = reference.estimate.variance;
                assert!(
                    (variance - expected).abs() < 1e-12,
                    "{max} data: {variance} vs {expected}"
                );
                // OK's variance exceeds SK's: the multiplier's term.
                let sk = one_node_plan(GaussianKriging::Simple, policies, max);
                assert!(variance > sk.sd * sk.sd, "{max} data");
            }
        }
    }

    #[test]
    fn realizations_count_the_nodes_solved_by_simple_kriging() {
        // SG13, SG39: on a line of 6 nodes whose node search finds every
        // earlier node, position p has p neighbours (plus the data), so OK
        // solves exactly the positions with 4 or more, whatever the path; a
        // node search of at most 3 never reaches 4; SK counts nothing.
        let grid = line(6, 0.5, 1.0);
        let two = [sample(1.2, 0.3, 0.8), sample(4.1, 0.6, -0.5)];
        let cases: [(&[Sample], usize, usize); 4] =
            [(&[], 8, 4), (&[], 3, 6), (&two, 8, 2), (&two, 1, 6)];
        for (data, max_nodes, expected) in cases {
            for kriging in [GaussianKriging::Simple, GaussianKriging::Ordinary] {
                let cfg = GaussianConfig::new(
                    model(0.0, 1.0, 20.0),
                    kriging,
                    GaussianPolicies::default(),
                );
                let mut searches = search(data_search(30.0, 0, 8), 30.0);
                searches.max_nodes = max_nodes;
                let sim = GaussianSimulation::new(&cfg, data, &grid, &searches).unwrap();
                for seed in 0..3 {
                    let us = uniforms(40 + seed, 2 * grid.len());
                    let realization = run(&sim, &us).0.unwrap();
                    let counted = realization.report.ordinary_as_simple;
                    let want = if kriging == GaussianKriging::Ordinary {
                        expected
                    } else {
                        0
                    };
                    assert_eq!(
                        counted,
                        want,
                        "{} data, {max_nodes} nodes, {kriging:?}",
                        data.len()
                    );
                    // Each plan agrees: OK's weights sum to 1.
                    let path = path_of(&sim, &us);
                    for (position, planned) in plans(&sim, &path).into_iter().enumerate() {
                        let plan = node_plan(planned);
                        let found = data.len() + position.min(max_nodes);
                        assert_eq!(plan.neighbours.len(), found, "position {position}");
                        let ordinary = kriging == GaussianKriging::Ordinary
                            && found >= GSLIB_ORDINARY_MIN_NEIGHBOURS;
                        assert_eq!(
                            plan.ordinary_as_simple,
                            kriging == GaussianKriging::Ordinary && !ordinary
                        );
                        if ordinary {
                            let sum: f64 = plan.weights.iter().sum();
                            assert!((sum - 1.0).abs() < 1e-12, "position {position}: {sum}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ordinary_with_nothing_found_is_the_prior() {
        // SG13: a node with no neighbours under OK is N(0, C(0)), counted.
        let grid = square(4);
        let cfg = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            GaussianKriging::Ordinary,
            GaussianPolicies::default(),
        );
        let searches = search(data_search(5.0, 0, 8), 0.5);
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
        let us = uniforms(5, 2 * grid.len());
        let realization = run(&sim, &us).0.unwrap();
        assert_eq!(realization.report.ordinary_as_simple, grid.len());
        let path = path_of(&sim, &us);
        for (position, &node) in path.order().iter().enumerate() {
            let expected = standard_normal_quantile(us[grid.len() + position]).unwrap();
            assert_eq!(
                realization.values[node].map(f64::to_bits),
                Some(expected.to_bits())
            );
        }
    }

    #[test]
    fn a_singular_ordinary_system() {
        // D-086 under OK: two data at one location give a singular system,
        // an error by default and GSLIB's prior N(0, 1) under its policy.
        let grid = square(1);
        let data = [
            sample(0.0, 1.2, 0.4),
            sample(0.0, 1.2, -0.3),
            sample(1.3, 0.1, -1.1),
            sample(-0.8, -0.4, 0.9),
        ];
        let searches = search(data_search(10.0, 0, 8), 0.5);
        let default = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            GaussianKriging::Ordinary,
            GaussianPolicies::default(),
        );
        let strict = GaussianSimulation::new(&default, &data, &grid, &searches).unwrap();
        let err = run(&strict, &[0.5, 0.5]).0.unwrap_err();
        assert!(
            matches!(source(&err), Error::SingularSystem { .. }),
            "{err}"
        );
        let legacy = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            GaussianKriging::Ordinary,
            GaussianPolicies::gslib(),
        );
        let gslib = GaussianSimulation::new(&legacy, &data, &grid, &searches).unwrap();
        let path = path_of(&gslib, &[0.5]);
        let plan = node_plan(gslib.plan_at(&path, 0).unwrap().0);
        assert!(
            plan.weights.is_empty() && plan.sd.to_bits() == 1.0_f64.to_bits(),
            "{plan:?}"
        );
        assert!(!plan.ordinary_as_simple, "solved by OK's rule, singular");
    }
}
