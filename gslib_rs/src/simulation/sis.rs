//! Sequential indicator simulation of many thresholds or categories (GSLIB
//! `sisim`; `docs/spec/sisim.md`, D-068 to D-079), hard data only so far
//! (plan step 4). Soft and gridded secondary data and prior means follow in
//! steps 8 and 9.
//!
//! # Algorithm (per realization)
//!
//! 1. **Path** (SI2a): one uniform per node, nodes visited in increasing
//!    order of their draws ([`crate::random::gslib_path_with`], with the
//!    multiple grid), then one uniform per simulated node in path order.
//! 2. **Data at nodes** (D-070): with the data search, a datum within L1
//!    `0.0001` of its nearest node is held by it (the closer of two, the
//!    later on a tie) and is never searched as a datum; with the two-part
//!    search every datum is held ([`assign_to_nodes`]). Held nodes keep the
//!    datum's value and are informed nodes for the node search.
//! 3. **Each simulated node** is first *planned*, from where things are, not
//!    their values: the data search's nearest `ndmax` rows **before** held
//!    data are removed (D-070), the informed nodes of the node search
//!    (ranked by GSLIB's threshold, D-075), and the kriging weights of each
//!    threshold (or of one system under median IK). Then the probabilities
//!    `p_k = Σ wᵢ Iᵢ(z_k) + (1 − Σ wᵢ)·m_k` (SK) or `Σ wᵢ Iᵢ(z_k)` (OK) are
//!    formed from the neighbours' indicators, corrected
//!    ([`correct_cdf`], [`correct_pdf`]) and drawn from with the node's
//!    uniform ([`Tails::quantile`], [`draw_category`]). Where neither search
//!    finds anything, the global distribution is drawn from.
//!
//! Covariances between two nodes, and between the target and a node, come
//! from the [`CovarianceTable`]; any involving a datum are evaluated
//! directly, as GSLIB uses `cova3` for them.
//!
//! The plan of a node depends on the values of nothing, so step 5 can plan
//! nodes in parallel and leave only step 3's second half sequential (D-069);
//! here the two halves run interleaved, which is the fused reference loop.
//!
//! **Failures** (D-072, D-073) name the node and, where one is concerned, the
//! threshold ([`Error::AtNode`]).

use nalgebra::{DMatrix, DVector};

use crate::ccdf::{Ccdf, OrderViolations, correct_cdf, correct_pdf, draw_category};
use std::ops::Range;

use crate::error::{Error, Result, check_lengths};
use crate::geometry::Point3;
use crate::linalg::{Rank, gslib_ksol_singular, solve_general, solve_spd, symmetric_matrix};
use crate::model::CovarianceModel;
use crate::random::gslib_path_with;
use crate::sample::Sample;
use crate::search::{
    DataSearch, NodeSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, SuperBlock, TableExtent,
    assign_to_nodes,
};
use crate::simulation::{
    CovarianceTable, Grid, IndicatorConfig, IndicatorKriging, IndicatorModels, IndicatorSingular,
    OnEmptyPdf, Secondary, Variable,
};

/// GSLIB's L1 distance within which `sisim` holds a datum at its node
/// under the data search (`TINY = 0.0001`, `SISIM.FOR` l. 679, 689): an
/// absolute length (D-070).
pub const GSLIB_AT_NODE: f64 = 0.0001;

/// How the conditioning data enter (GSLIB `sstrat`).
#[derive(Debug, Clone, Copy)]
pub enum IndicatorConditioning {
    /// Search the data at every node (`sstrat = 0`). The search has no
    /// minimum in GSLIB `sisim`; its maximum is `ndmax`.
    Search(DataSearch),
    /// Hold every datum at its nearest node and search only nodes
    /// (`sstrat = 1`), with D-028's policies.
    AssignToNodes {
        /// Two data on one node.
        shared: OnSharedNode,
        /// A datum outside the grid.
        outside: OutsideGrid,
    },
}

/// The searches and path of indicator simulation.
#[derive(Debug, Clone)]
pub struct IndicatorSearch {
    /// The conditioning data.
    pub conditioning: IndicatorConditioning,
    /// The node search's ellipsoid (GSLIB uses the data search's).
    pub nodes: SearchEllipsoid,
    /// At most this many previously simulated nodes (`nodmax`).
    pub max_nodes: usize,
    /// The node search's extent (S10; GSLIB's cap is the legacy option).
    pub extent: TableExtent,
    /// The multiple-grid levels (`mults = 1`, `nmult`), or `None`.
    pub multiple_grid: Option<usize>,
}

/// Path positions planned at a time (D-069).
///
/// Fixed by the algorithm, not the thread count, so a planned realization
/// does not depend on how a chunk is computed. It bounds the memory the plans
/// of one chunk take.
pub const PLAN_CHUNK: usize = 4096;

/// A realization's random path and its simulated nodes' uniforms
/// ([`IndicatorSimulation::path`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RealizationPath {
    /// Node indices in visiting order.
    order: Vec<usize>,
    /// Each node's position in `order`.
    rank: Vec<usize>,
    /// The uniform of each position; NaN for a node holding a datum.
    uniforms: Vec<f64>,
}

impl RealizationPath {
    /// The nodes in visiting order.
    #[must_use]
    pub fn order(&self) -> &[usize] {
        &self.order
    }
}

/// The plan of one path position ([`IndicatorSimulation::plan_at`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedNode(Planned);

#[derive(Debug, Clone, PartialEq)]
enum Planned {
    /// The node holds a datum.
    Held,
    Node(NodePlan),
}

/// One realization: a value per node (x fastest), and the order-relation
/// corrections it needed.
#[derive(Debug, Clone, PartialEq)]
pub struct IndicatorRealization {
    /// The simulated value, the datum held, or `None` for a node left
    /// unestimated under [`OnEmptyPdf::GslibUnest`].
    pub values: Vec<Option<f64>>,
    /// Order-relation violations over the realization's kriged nodes.
    pub violations: OrderViolations,
}

/// A neighbour in a kriging system: a data row or a node index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Neighbour {
    Datum(usize),
    Node(usize),
}

/// What a simulated node is drawn from, fixed before any value is known.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NodePlan {
    /// Nothing found: the global distribution.
    Global,
    /// Kriged: `weights` holds one set per system (`K` under full IK, one
    /// under median IK), `neighbours.len()` each, and `offsets` the
    /// constant term of each threshold's probability.
    Kriged {
        neighbours: Vec<Neighbour>,
        weights: Vec<f64>,
        offsets: Vec<f64>,
    },
}

/// A configured indicator simulation of one grid and data set; realizations
/// are drawn from it, each from its own uniforms, and it can be shared
/// between threads.
#[derive(Debug)]
pub struct IndicatorSimulation<'a> {
    config: &'a IndicatorConfig,
    data: &'a [Sample],
    grid: &'a Grid,
    search: Option<(DataSearch, SuperBlock)>,
    node_search: NodeSearch,
    table: CovarianceTable,
    multiple_grid: Option<usize>,
    /// The hard data's indicators, `K` per row.
    hard: Vec<f64>,
    /// The row held by each node.
    held: Vec<Option<usize>>,
    /// Rows that are never searched as data (held, or dropped for another
    /// datum on the same node: GSLIB's `atnode`).
    at_node: Vec<bool>,
    /// The global cdf, or the global pdf normalised to sum to 1 (it was
    /// typed to within `1e-6`, D-071).
    global: Vec<f64>,
}

fn at_node(node: usize, location: Point3, threshold: Option<usize>) -> impl FnOnce(Error) -> Error {
    move |e| Error::AtNode {
        node,
        location,
        threshold,
        source: Box::new(e),
    }
}

fn l1(a: Point3, b: Point3) -> f64 {
    (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs()
}

impl<'a> IndicatorSimulation<'a> {
    /// Prepare a simulation: validate the inputs against each other, code the
    /// hard data, hold data at nodes, and build the node search and the
    /// covariance table.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for secondary data or prior means (not yet
    /// supported: plan steps 8 and 9), a categorical datum that is no
    /// category (D-071), or a two-part search whose policies the data break;
    /// [`Error::LengthMismatch`] for gridded inputs of the wrong size; the
    /// node search's errors.
    pub fn new(
        config: &'a IndicatorConfig,
        data: &'a [Sample],
        grid: &'a Grid,
        search: &IndicatorSearch,
    ) -> Result<Self> {
        if !matches!(config.secondary(), Secondary::None) {
            return Err(Error::invalid(
                "secondary information",
                "soft and gridded secondary data are not supported yet (sisim plan steps 8, 9)",
            ));
        }
        if matches!(config.kriging(), IndicatorKriging::SimpleWithPrior(_)) {
            return Err(Error::invalid(
                "kriging",
                "prior means are not supported yet (sisim plan step 9)",
            ));
        }
        config.check_grid(grid)?;
        let hard = config.hard_indicators(data)?;
        let ranking = config
            .models()
            .ranking()
            .ok_or_else(|| Error::invalid("indicator models", "no ranking model"))?;
        let node_search = NodeSearch::new(
            grid,
            &search.nodes,
            ranking,
            search.max_nodes,
            None,
            search.extent,
        )?;
        let table = CovarianceTable::covering(grid, config.models().kriging(), &node_search)?;
        let (held, at_node, data_search) = match &search.conditioning {
            IndicatorConditioning::Search(data_search) => {
                let (held, at_node) = hold_near_nodes(data, grid);
                (held, at_node, Some((*data_search, SuperBlock::new(data))))
            }
            &IndicatorConditioning::AssignToNodes { shared, outside } => (
                assign_to_nodes(data, grid, shared, outside)?,
                vec![true; data.len()],
                None,
            ),
        };
        let global = match config.variable() {
            Variable::Continuous { cdf, .. } => cdf.clone(),
            Variable::Categorical { pdf, .. } => {
                let mut normalised = vec![0.0; pdf.len()];
                correct_pdf(pdf, &mut normalised)?;
                normalised
            }
        };
        Ok(Self {
            config,
            data,
            grid,
            search: data_search,
            node_search,
            table,
            multiple_grid: search.multiple_grid,
            hard,
            held,
            at_node,
            global,
        })
    }

    /// The realization's random path and the uniform of every simulated
    /// node, drawn from `uniform` before anything else, in the order the
    /// fused loop consumes them (`SI2a`): one per node for the path, then
    /// one per simulated node in path order.
    pub fn path(&self, uniform: &mut impl FnMut() -> f64) -> RealizationPath {
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid);
        let mut rank = vec![0; order.len()];
        for (position, &node) in order.iter().enumerate() {
            if let Some(r) = rank.get_mut(node) {
                *r = position;
            }
        }
        let uniforms = order
            .iter()
            .map(|&node| {
                if self.is_held(node) {
                    f64::NAN
                } else {
                    uniform()
                }
            })
            .collect();
        RealizationPath {
            order,
            rank,
            uniforms,
        }
    }

    /// The plan of path position `position` (D-069): which data and nodes
    /// its systems hold and their weights. It depends on the path and the
    /// locations only, never on a value, so any positions may be planned in
    /// any order, on any thread.
    ///
    /// # Errors
    /// As [`IndicatorSimulation::realization`], for this position's systems;
    /// [`Error::InvalidInput`] if `position` is outside the path.
    pub fn plan_at(&self, path: &RealizationPath, position: usize) -> Result<PlannedNode> {
        let node = *path.order.get(position).ok_or_else(|| {
            Error::invalid("path position", format!("{position} is outside the path"))
        })?;
        if self.is_held(node) {
            return Ok(PlannedNode(Planned::Held));
        }
        // Informed: held, or earlier in the path (every earlier node is
        // simulated, since only `OnEmptyPdf::GslibUnest` can leave one
        // empty, and that policy runs the fused loop).
        let informed =
            |i: usize| self.is_held(i) || path.rank.get(i).is_some_and(|&r| r < position);
        self.plan(node, informed)
            .map(|p| PlannedNode(Planned::Node(p)))
    }

    /// One realization, drawing its uniforms in [0, 1] from `uniform`
    /// ([`IndicatorSimulation::path`]), planned position by position in
    /// chunks of [`PLAN_CHUNK`] and passed in path order. Bit for bit the
    /// fused loop's result (SI3).
    ///
    /// # Errors
    /// [`Error::AtNode`] around a singular system, a too-small OK system, an
    /// all-zero pdf (D-072, D-073), or a uniform outside [0, 1]: the first in
    /// path order.
    pub fn realization(&self, uniform: &mut impl FnMut() -> f64) -> Result<IndicatorRealization> {
        self.realization_with(uniform, |path, positions| {
            positions.map(|p| self.plan_at(path, p)).collect()
        })
    }

    /// [`IndicatorSimulation::realization`] with the planning of each chunk
    /// done by `plan_chunk`, which must return the plan of every position of
    /// the range it is given, in order: e.g. computed in parallel
    /// ([`crate::parallel::indicator_realization`]). The chunks are fixed by
    /// the algorithm ([`PLAN_CHUNK`]), so the result does not depend on how
    /// `plan_chunk` computes them.
    ///
    /// Under [`OnEmptyPdf::GslibUnest`] a node can stay uninformed, which
    /// depends on values, so the fused loop runs instead and `plan_chunk`
    /// is not called (D-069).
    ///
    /// # Errors
    /// As [`IndicatorSimulation::realization`]; [`Error::LengthMismatch`] if
    /// `plan_chunk` returns the wrong number of plans.
    pub fn realization_with<P>(
        &self,
        uniform: &mut impl FnMut() -> f64,
        mut plan_chunk: P,
    ) -> Result<IndicatorRealization>
    where
        P: FnMut(&RealizationPath, Range<usize>) -> Vec<Result<PlannedNode>>,
    {
        if self.config.policies().empty_pdf == OnEmptyPdf::GslibUnest {
            return self.fused(uniform);
        }
        let path = self.path(uniform);
        let (mut values, mut violations) = self.start();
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
                let (Some(&node), Some(&u)) =
                    (path.order.get(position), path.uniforms.get(position))
                else {
                    continue;
                };
                let value = self.draw(node, &plan, &values, u, &mut violations)?;
                if let Some(slot) = values.get_mut(node) {
                    *slot = value;
                }
            }
            start = positions.end;
        }
        Ok(IndicatorRealization { values, violations })
    }

    /// The fused loop (step 4): each node planned from the current values
    /// and drawn at once. The reference the planned realization is checked
    /// against, and the loop [`OnEmptyPdf::GslibUnest`] needs.
    pub(crate) fn fused(&self, uniform: &mut impl FnMut() -> f64) -> Result<IndicatorRealization> {
        let path = gslib_path_with(uniform, self.grid, self.multiple_grid);
        let (mut values, mut violations) = self.start();
        for &node in &path {
            if self.is_held(node) {
                continue;
            }
            let plan = self.plan(node, |i| values.get(i).copied().flatten().is_some())?;
            let u = uniform();
            let value = self.draw(node, &plan, &values, u, &mut violations)?;
            if let Some(slot) = values.get_mut(node) {
                *slot = value;
            }
        }
        Ok(IndicatorRealization { values, violations })
    }

    /// The held data's values, and no violations yet.
    fn start(&self) -> (Vec<Option<f64>>, OrderViolations) {
        let values = self
            .held
            .iter()
            .map(|row| row.and_then(|r| self.data.get(r)).map(Sample::value))
            .collect();
        (values, OrderViolations::new(self.config.variable().len()))
    }

    fn is_held(&self, node: usize) -> bool {
        self.held.get(node).copied().flatten().is_some()
    }

    /// The plan of `node`, given which nodes are informed (D-069): value-free.
    pub(crate) fn plan(&self, node: usize, informed: impl Fn(usize) -> bool) -> Result<NodePlan> {
        let target = self.grid.node(node);
        let mut found = 0;
        let mut neighbours = Vec::new();
        if let Some((search, block)) = &self.search {
            let rows = search
                .select(block, target)
                .map_err(at_node(node, target, None))?;
            found = rows.len();
            // Truncated to ndmax first, then held data removed (D-070).
            neighbours.extend(
                rows.into_iter()
                    .filter(|&r| !self.at_node.get(r).copied().unwrap_or(true))
                    .map(Neighbour::Datum),
            );
        }
        let nodes = self
            .node_search
            .select(self.grid, node, informed)
            .map_err(at_node(node, target, None))?;
        found += nodes.len();
        if found == 0 {
            return Ok(NodePlan::Global);
        }
        neighbours.extend(nodes.into_iter().map(Neighbour::Node));
        let models = self.config.models().kriging();
        let mut weights = Vec::with_capacity(neighbours.len() * models.len());
        let mut system_weights = Vec::with_capacity(models.len());
        for (b, model) in models.iter().enumerate() {
            let threshold = match self.config.models() {
                IndicatorModels::Full(_) => Some(b),
                IndicatorModels::Median { .. } => None,
            };
            let w = self
                .solve(node, target, &neighbours, b, model)
                .map_err(at_node(node, target, threshold))?;
            // An empty SK system, or one GSLIB's policy zeroes, weighs nothing.
            match w.as_slice() {
                [] | [None] => weights.extend(std::iter::repeat_n(0.0, neighbours.len())),
                _ => weights.extend(w.iter().copied().flatten()),
            }
            system_weights.push(w);
        }
        let means = self.config.variable().global();
        let offsets = means
            .iter()
            .enumerate()
            .map(|(k, &m)| {
                let system = match self.config.models() {
                    IndicatorModels::Full(_) => system_weights.get(k),
                    IndicatorModels::Median { .. } => system_weights.first(),
                };
                match (system.map(Vec::as_slice), self.config.kriging()) {
                    // A singular system under GSLIB's policy: probability 0.
                    (Some([None]), _) => 0.0,
                    (Some(w), IndicatorKriging::Simple) => {
                        let sum = w.iter().flatten().fold(0.0, |s, v| s + v);
                        (1.0 - sum) * m
                    }
                    (Some(_) | None, _) => 0.0,
                }
            })
            .collect();
        Ok(NodePlan::Kriged {
            neighbours,
            weights,
            offsets,
        })
    }

    /// The weights of one system, one per neighbour, or `[None]` for a
    /// system GSLIB's policy turns into probability 0.
    fn solve(
        &self,
        node: usize,
        target: Point3,
        neighbours: &[Neighbour],
        block: usize,
        model: &CovarianceModel,
    ) -> Result<Vec<Option<f64>>> {
        let n = neighbours.len();
        let legacy = self.config.policies().singular == IndicatorSingular::GslibZero;
        let ordinary = matches!(self.config.kriging(), IndicatorKriging::Ordinary);
        if n == 0 {
            // Every neighbour was a held datum (D-072).
            return match (legacy, ordinary) {
                (true, _) => Ok(vec![None]),
                (false, false) => Ok(Vec::new()),
                (false, true) => Err(Error::TooFewData {
                    target,
                    found: 0,
                    required: 1,
                }),
            };
        }
        let cell = |i: usize| {
            self.grid
                .cell_of(i)
                .map(|c| i64::try_from(c).unwrap_or(i64::MAX))
        };
        let location = |nb: &Neighbour| match *nb {
            Neighbour::Datum(r) => self.data.get(r).map_or(target, Sample::location),
            Neighbour::Node(i) => self.grid.node(i),
        };
        let between = |a: &Neighbour, b: &Neighbour| match (*a, *b) {
            (Neighbour::Node(i), Neighbour::Node(j)) => {
                let (ci, cj) = (cell(i), cell(j));
                self.table
                    .get(block, [ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2]])
                    .unwrap_or_else(|| model.covariance(location(a), location(b)))
            }
            _ => model.covariance(location(a), location(b)),
        };
        let to_target = |a: &Neighbour| match *a {
            Neighbour::Node(i) => {
                let (ct, ci) = (cell(node), cell(i));
                self.table
                    .get(block, [ct[0] - ci[0], ct[1] - ci[1], ct[2] - ci[2]])
                    .unwrap_or_else(|| model.covariance(target, location(a)))
            }
            Neighbour::Datum(_) => model.covariance(target, location(a)),
        };
        let c = symmetric_matrix(neighbours, between);
        let r: Vec<f64> = neighbours.iter().map(to_target).collect();
        if legacy {
            // GSLIB's matrix: OK bordered by 1 and 0 (`SISIM.FOR`
            // l. 1340–1349); SK with one equation is not tested (l. 1370).
            let gslib = if ordinary {
                bordered(&c, 1.0)
            } else {
                c.clone()
            };
            let skip = !ordinary && n == 1;
            if !skip && gslib_ksol_singular(gslib) {
                return Ok(vec![None]);
            }
        }
        let rank = if legacy { Rank::Report } else { Rank::Enforce };
        let x = if ordinary {
            let border = model.sill();
            let mut rhs = r;
            rhs.push(border);
            solve_general(
                bordered(&c, border),
                &DVector::from_vec(rhs),
                "ordinary indicator",
                rank,
            )?
            .x
        } else {
            solve_spd(c, &DVector::from_vec(r), "simple indicator", rank)?.x
        };
        Ok(x.iter().take(n).copied().map(Some).collect())
    }

    /// The raw probabilities `p_k` of a kriged node from its plan and the
    /// current values: `Σ wᵢ Iᵢ(z_k)` in neighbour order, plus the offset.
    #[expect(
        clippy::suboptimal_flops,
        reason = "GSLIB's unfused sum (`cmean = cmean + s(i)*vra(i)`)"
    )]
    pub(crate) fn probabilities(
        &self,
        plan: &NodePlan,
        values: &[Option<f64>],
    ) -> Result<Vec<f64>> {
        let NodePlan::Kriged {
            neighbours,
            weights,
            offsets,
        } = plan
        else {
            return Ok(self.global.clone());
        };
        let variable = self.config.variable();
        let k = variable.len();
        let n = neighbours.len();
        let matching = self.config.policies().category_match;
        // Indicators of every neighbour, neighbour-major.
        let mut indicators = vec![0.0; n * k];
        for (nb, slots) in neighbours.iter().zip(indicators.chunks_exact_mut(k.max(1))) {
            match *nb {
                Neighbour::Datum(r) => {
                    let start = r * k;
                    let row = self
                        .hard
                        .get(start..start + k)
                        .ok_or_else(|| Error::invalid("hard datum", format!("no row {r}")))?;
                    slots.copy_from_slice(row);
                }
                Neighbour::Node(i) => {
                    let v = values.get(i).copied().flatten().ok_or_else(|| {
                        Error::invalid("node", format!("node {i} is not informed"))
                    })?;
                    variable.indicators(v, matching, slots)?;
                }
            }
        }
        let median = matches!(self.config.models(), IndicatorModels::Median { .. });
        let mut p = Vec::with_capacity(k);
        for (t, &offset) in offsets.iter().enumerate() {
            let system = if median { 0 } else { t };
            let w = weights.get(system * n..(system + 1) * n).unwrap_or(&[]);
            let mut sum = 0.0;
            for (i, &wi) in w.iter().enumerate() {
                sum += wi * indicators.get(i * k + t).copied().unwrap_or(0.0);
            }
            p.push(sum + offset);
        }
        Ok(p)
    }

    /// Correct the probabilities and draw the node's value with `u`.
    fn draw(
        &self,
        node: usize,
        plan: &NodePlan,
        values: &[Option<f64>],
        u: f64,
        violations: &mut OrderViolations,
    ) -> Result<Option<f64>> {
        let target = self.grid.node(node);
        let wrap = at_node(node, target, None);
        let raw = self
            .probabilities(plan, values)
            .map_err(at_node(node, target, None))?;
        let kriged = matches!(plan, NodePlan::Kriged { .. });
        let mut corrected = vec![0.0; raw.len()];
        match self.config.variable() {
            Variable::Continuous {
                thresholds, tails, ..
            } => {
                if kriged {
                    correct_cdf(&raw, &mut corrected).map_err(at_node(node, target, None))?;
                    violations.record(&raw, &corrected)?;
                } else {
                    corrected.copy_from_slice(&raw);
                }
                let ccdf =
                    Ccdf::new(thresholds, &corrected).map_err(at_node(node, target, None))?;
                tails.quantile(ccdf, u).map(Some).map_err(wrap)
            }
            Variable::Categorical { categories, .. } => {
                if kriged {
                    correct_pdf(&raw, &mut corrected).map_err(at_node(node, target, None))?;
                    violations.record(&raw, &corrected)?;
                } else {
                    corrected.copy_from_slice(&raw);
                }
                if corrected.iter().all(|&p| p <= 0.0) {
                    return match self.config.policies().empty_pdf {
                        OnEmptyPdf::GslibUnest => Ok(None),
                        OnEmptyPdf::Error => Err(wrap(Error::invalid(
                            "conditional pdf",
                            "every probability is 0 after correction",
                        ))),
                    };
                }
                let c = draw_category(&corrected, u).map_err(wrap)?;
                categories
                    .get(c)
                    .copied()
                    .map(Some)
                    .ok_or_else(|| Error::invalid("category", format!("no category {c}")))
            }
        }
    }
}

/// `[c, s·1; s·1ᵀ, 0]`: ordinary kriging's matrix bordered by `s`.
fn bordered(c: &DMatrix<f64>, s: f64) -> DMatrix<f64> {
    let n = c.nrows();
    let mut a = c.clone().resize(n + 1, n + 1, s);
    if let Some(corner) = a.get_mut((n, n)) {
        *corner = 0.0;
    }
    a
}

/// GSLIB's `atnode` under the data search: each datum within L1
/// [`GSLIB_AT_NODE`] of its nearest node (clamped to the grid, `getindx`)
/// is held by it, the closer of two, the later on a tie; every such datum is
/// out of the data search, kept or not (`SISIM.FOR` l. 679–701).
fn hold_near_nodes(data: &[Sample], grid: &Grid) -> (Vec<Option<usize>>, Vec<bool>) {
    let mut held: Vec<Option<usize>> = vec![None; grid.len()];
    let mut at_node = vec![false; data.len()];
    for (row, d) in data.iter().enumerate() {
        let (cell, _) = grid.clamped_cell(d.location());
        let Some(index) = grid.index_of(cell) else {
            continue;
        };
        let node = grid.node(index);
        let test = l1(node, d.location());
        if test > GSLIB_AT_NODE {
            continue;
        }
        if let Some(flag) = at_node.get_mut(row) {
            *flag = true;
        }
        if let Some(slot) = held.get_mut(index) {
            let keep = slot
                .and_then(|other| data.get(other))
                .is_none_or(|other| test <= l1(node, other.location()));
            if keep {
                *slot = Some(row);
            }
        }
    }
    (held, at_node)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccdf::{LowerTail, Middle, Tails, UpperTail};
    use crate::model::{Kind, Structure, VariogramModel};
    use crate::simulation::{Axis, SisimPolicies};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn line(count: usize) -> Grid {
        let one = Axis {
            count: 1,
            first_center: 0.0,
            spacing: 1.0,
        };
        let x = Axis {
            count,
            first_center: 0.0,
            spacing: 1.0,
        };
        Grid::new(x, one, one).unwrap()
    }

    fn cov(kind: Kind, range: f64) -> CovarianceModel {
        CovarianceModel::try_from(
            VariogramModel::new(0.0, vec![Structure::isotropic(kind, 0.25, range).unwrap()])
                .unwrap(),
        )
        .unwrap()
    }

    fn at(x: f64, v: f64) -> Sample {
        Sample::new(Point3::new(x, 0.0, 0.0), v).unwrap()
    }

    const THRESHOLDS: [f64; 2] = [1.0, 2.5];
    const CDF: [f64; 2] = [0.3, 0.7];

    fn continuous() -> Variable {
        let tails = Tails::new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Linear,
            0.0,
            5.0,
            None,
        )
        .unwrap();
        Variable::continuous(THRESHOLDS.to_vec(), CDF.to_vec(), tails).unwrap()
    }

    fn config(
        variable: Variable,
        models: IndicatorModels,
        kriging: IndicatorKriging,
        policies: SisimPolicies,
    ) -> IndicatorConfig {
        IndicatorConfig::new(variable, models, kriging, Secondary::None, policies).unwrap()
    }

    fn full(k: usize) -> IndicatorModels {
        IndicatorModels::Full(vec![cov(Kind::Exponential, 4.0); k])
    }

    /// The data search finds up to `ndmax` data anywhere; the node search
    /// reaches `node_radius`.
    fn search(ndmax: usize, node_radius: f64) -> IndicatorSearch {
        IndicatorSearch {
            conditioning: IndicatorConditioning::Search(
                DataSearch::new(SearchEllipsoid::unlimited(), 0, ndmax).unwrap(),
            ),
            nodes: SearchEllipsoid::isotropic(node_radius).unwrap(),
            max_nodes: 4,
            extent: TableExtent::Ellipsoid,
            multiple_grid: None,
        }
    }

    fn uniforms(seed: u64) -> impl FnMut() -> f64 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        move || rng.random::<f64>()
    }

    fn source(e: &Error) -> &Error {
        if let Error::AtNode { source, .. } = e {
            source
        } else {
            e
        }
    }

    #[test]
    fn data_at_nodes_follow_sisim() {
        // SI6: a datum 0.00009 from node 2 is held; 0.00011 from node 5 is
        // not; one exactly on node 6 is held.
        let data = [at(2.000_09, 0.5), at(5.000_11, 2.0), at(6.0, 3.0)];
        let g = line(10);
        let (held, at_node) = hold_near_nodes(&data, &g);
        assert_eq!(held[2], Some(0));
        assert_eq!(held[5], None);
        assert_eq!(held[6], Some(2));
        assert_eq!(at_node, [true, false, true]);
        // ndmax = 2 at node 4: the nearest two rows are 1 (1.00011 away) and
        // 2 (2.0 away); row 2 is held, so one datum remains (truncation
        // before removal, D-070). Held nodes 2 and 6 enter as nodes.
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(2, 3.0)).unwrap();
        let informed = |i: usize| held[i].is_some();
        let NodePlan::Kriged { neighbours, .. } = sim.plan(4, informed).unwrap() else {
            panic!("kriged expected");
        };
        assert_eq!(neighbours[0], Neighbour::Datum(1));
        assert_eq!(neighbours.len(), 3, "{neighbours:?}");
        assert!(neighbours.contains(&Neighbour::Node(2)));
        assert!(neighbours.contains(&Neighbour::Node(6)));
        assert!(!neighbours.contains(&Neighbour::Datum(0)));
        assert!(!neighbours.contains(&Neighbour::Datum(2)));
    }

    #[test]
    fn hard_data_are_reproduced_at_their_nodes() {
        // SI10.
        let data = [at(1.0, 0.5), at(4.0, 3.0), at(7.0, 2.0)];
        let g = line(9);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Ordinary,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 3.0)).unwrap();
        for seed in 0..10 {
            let r = sim.realization(&mut uniforms(seed)).unwrap();
            assert_eq!(r.values[1], Some(0.5));
            assert_eq!(r.values[4], Some(3.0));
            assert_eq!(r.values[7], Some(2.0));
            assert!(
                r.values
                    .iter()
                    .all(|v| v.is_some_and(|z| (0.0..=5.0).contains(&z)))
            );
        }
    }

    /// Two data off the nodes at 1.3 and 3.6, target node 2, no nodes found
    /// (node radius below the spacing).
    fn two_data() -> [Sample; 2] {
        [at(1.3, 0.7), at(3.6, 2.0)]
    }

    #[expect(
        clippy::suboptimal_flops,
        clippy::suspicious_operation_groupings,
        reason = "a hand-written reference formula: Cramer's rule for 2 × 2"
    )]
    fn hand_weights(model: &CovarianceModel) -> [f64; 2] {
        let p = |x: f64| Point3::new(x, 0.0, 0.0);
        let (c00, c01, c11) = (
            model.covariance(p(1.3), p(1.3)),
            model.covariance(p(1.3), p(3.6)),
            model.covariance(p(3.6), p(3.6)),
        );
        let (r0, r1) = (
            model.covariance(p(2.0), p(1.3)),
            model.covariance(p(2.0), p(3.6)),
        );
        let det = c00 * c11 - c01 * c01;
        [(c11 * r0 - c01 * r1) / det, (c00 * r1 - c01 * r0) / det]
    }

    #[test]
    #[expect(clippy::suboptimal_flops, reason = "a hand-written reference formula")]
    fn simple_kriging_probabilities_by_hand() {
        // SI9: p_k = w₀I₀ + w₁I₁ + (1 − w₀ − w₁)·m_k; I(0.7) = [1, 1],
        // I(2.0) = [0, 1].
        let data = two_data();
        let g = line(5);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let plan = sim.plan(2, |_| false).unwrap();
        let [w0, w1] = hand_weights(&cov(Kind::Exponential, 4.0));
        let values = vec![None; 5];
        let p = sim.probabilities(&plan, &values).unwrap();
        let expected = [
            w0 + (1.0 - w0 - w1) * CDF[0],
            w0 + w1 + (1.0 - w0 - w1) * CDF[1],
        ];
        for (a, b) in p.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "{p:?} vs {expected:?}");
        }
    }

    #[test]
    fn full_ik_krigs_each_threshold_with_its_own_model() {
        let data = two_data();
        let g = line(5);
        let (short, long) = (cov(Kind::Exponential, 1.5), cov(Kind::Spherical, 6.0));
        let models = IndicatorModels::Full(vec![short.clone(), long.clone()]);
        let c = config(
            continuous(),
            models,
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let NodePlan::Kriged { weights, .. } = sim.plan(2, |_| false).unwrap() else {
            panic!("kriged expected");
        };
        for (got, model) in weights.chunks(2).zip([&short, &long]) {
            let want = hand_weights(model);
            assert!(
                (got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12,
                "{got:?} vs {want:?}"
            );
        }
    }

    #[test]
    fn the_later_of_two_equidistant_data_holds_the_node() {
        // GSLIB: `if(test.le.test2) sim(ind) = id` (SISIM.FOR l. 694).
        // ±2⁻¹⁵ from node 2: exactly the same L1 distance in binary.
        let d = 2.0_f64.powi(-15);
        let data = [at(2.0 + d, 0.5), at(2.0 - d, 0.9)];
        let (held, at_node) = hold_near_nodes(&data, &line(4));
        assert_eq!(held[2], Some(1));
        assert_eq!(at_node, [true, true], "both are out of the data search");
    }

    #[test]
    fn ordinary_kriging_weights_sum_to_one() {
        // SI9: OK's weights sum to 1 within n·ε; p_k = Σ wᵢIᵢ.
        let data = two_data();
        let g = line(5);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Ordinary,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let plan = sim.plan(2, |_| false).unwrap();
        let NodePlan::Kriged {
            weights, offsets, ..
        } = &plan
        else {
            panic!("kriged expected");
        };
        for system in weights.chunks(2) {
            assert!((system.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);
        }
        assert!(offsets.iter().all(|&o| o == 0.0));
        let p = sim.probabilities(&plan, &[None; 5]).unwrap();
        assert!((p[1] - 1.0).abs() < 1e-12, "both data ≤ 2.5: {p:?}");
        assert!(
            (p[0] - weights[0]).abs() < 1e-15,
            "only the first datum ≤ 1: {p:?}"
        );
    }

    #[test]
    #[expect(clippy::suboptimal_flops, reason = "a hand-written reference formula")]
    fn median_ik_solves_once_and_reuses_its_weights() {
        // SI8.
        let data = two_data();
        let g = line(5);
        let model = cov(Kind::Exponential, 4.0);
        let median = IndicatorModels::Median {
            model: model.clone(),
            ranking: model.clone(),
        };
        let c = config(
            continuous(),
            median,
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let plan = sim.plan(2, |_| false).unwrap();
        let NodePlan::Kriged { weights, .. } = &plan else {
            panic!("kriged expected");
        };
        assert_eq!(weights.len(), 2, "one set of weights");
        let [w0, w1] = hand_weights(&model);
        let p = sim.probabilities(&plan, &[None; 5]).unwrap();
        for (k, &m) in CDF.iter().enumerate() {
            let i = [[1.0, 0.0], [1.0, 1.0]][k];
            let expected = w0 * i[0] + w1 * i[1] + (1.0 - w0 - w1) * m;
            assert!((p[k] - expected).abs() < 1e-12, "threshold {k}: {p:?}");
        }
    }

    #[test]
    fn singular_systems_are_errors_or_gslib_zero() {
        // SI11: two data at one location.
        let data = [at(1.3, 0.7), at(1.3, 2.0)];
        let g = line(5);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let e = sim.plan(2, |_| false).unwrap_err();
        assert!(
            matches!(
                &e,
                Error::AtNode {
                    node: 2,
                    threshold: Some(0),
                    ..
                }
            ),
            "{e}"
        );
        assert!(matches!(source(&e), Error::SingularSystem { .. }), "{e}");
        let legacy = SisimPolicies {
            singular: IndicatorSingular::GslibZero,
            ..SisimPolicies::default()
        };
        let gslib = config(continuous(), full(2), IndicatorKriging::Simple, legacy);
        let zeroed = IndicatorSimulation::new(&gslib, &data, &g, &search(4, 0.5)).unwrap();
        let plan = zeroed.plan(2, |_| false).unwrap();
        assert_eq!(zeroed.probabilities(&plan, &[None; 5]).unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn ksol_pivot_threshold() {
        let m = |p: f64| DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, p]);
        assert!(gslib_ksol_singular(m(5e-8)), "below 1e-7");
        assert!(!gslib_ksol_singular(m(2e-7)), "above 1e-7");
        assert!(
            gslib_ksol_singular(DMatrix::from_row_slice(1, 1, &[1.0])),
            "n = 1"
        );
    }

    #[test]
    fn an_empty_system_gives_the_prior_mean_or_fails() {
        // SI11: the only datum found is held at node 3, and the node search
        // (radius 0.5) finds no node: SK gives m_k, OK fails, GSLIB gives 0.
        let data = [at(3.0, 0.7)];
        let g = line(5);
        let simple = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&simple, &data, &g, &search(4, 0.5)).unwrap();
        let plan = sim.plan(1, |_| false).unwrap();
        assert_eq!(sim.probabilities(&plan, &[None; 5]).unwrap(), CDF);
        let ordinary = config(
            continuous(),
            full(2),
            IndicatorKriging::Ordinary,
            SisimPolicies::default(),
        );
        let failing = IndicatorSimulation::new(&ordinary, &data, &g, &search(4, 0.5)).unwrap();
        let e = failing.plan(1, |_| false).unwrap_err();
        assert!(matches!(source(&e), Error::TooFewData { .. }), "{e}");
        let legacy = SisimPolicies {
            singular: IndicatorSingular::GslibZero,
            ..SisimPolicies::default()
        };
        for kriging in [IndicatorKriging::Simple, IndicatorKriging::Ordinary] {
            let gslib = config(continuous(), full(2), kriging, legacy);
            let zeroed = IndicatorSimulation::new(&gslib, &data, &g, &search(4, 0.5)).unwrap();
            let zero_plan = zeroed.plan(1, |_| false).unwrap();
            assert_eq!(
                zeroed.probabilities(&zero_plan, &[None; 5]).unwrap(),
                [0.0, 0.0]
            );
        }
    }

    #[test]
    fn an_all_zero_pdf_is_an_error_or_unestimated() {
        // SI14: coincident data under GSLIB's singular policy give an
        // all-zero pdf at every node.
        let categorical = || Variable::categorical(vec![0.0, 1.0], vec![0.4, 0.6]).unwrap();
        let data = [at(1.3, 0.0), at(1.3, 1.0)];
        let g = line(4);
        let zero = SisimPolicies {
            singular: IndicatorSingular::GslibZero,
            ..SisimPolicies::default()
        };
        let c = config(categorical(), full(2), IndicatorKriging::Simple, zero);
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let e = sim.realization(&mut uniforms(1)).unwrap_err();
        assert!(matches!(source(&e), Error::InvalidInput { .. }), "{e}");
        let unest = SisimPolicies {
            empty_pdf: OnEmptyPdf::GslibUnest,
            ..zero
        };
        let lenient = config(categorical(), full(2), IndicatorKriging::Simple, unest);
        let unestimated = IndicatorSimulation::new(&lenient, &data, &g, &search(4, 0.5)).unwrap();
        let r = unestimated.realization(&mut uniforms(1)).unwrap();
        assert!(r.values.iter().all(Option::is_none), "{:?}", r.values);
    }

    #[test]
    fn nothing_found_draws_the_global_distribution() {
        // No data and no nodes in reach: each node's value is the global
        // quantile of its uniform, so the proportion at or below each
        // threshold is the global cdf (2 000 nodes, within 5σ).
        let g = line(2000);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &[], &g, &search(4, 0.5)).unwrap();
        let r = sim.realization(&mut uniforms(7)).unwrap();
        for (&t, &f) in THRESHOLDS.iter().zip(&CDF) {
            let below = r
                .values
                .iter()
                .filter(|v| v.is_some_and(|z| z <= t))
                .count();
            let p = f64::from(u32::try_from(below).unwrap()) / 2000.0;
            let sd = (f * (1.0 - f) / 2000.0).sqrt();
            assert!((p - f).abs() < 5.0 * sd, "threshold {t}: {p} vs {f}");
        }
        assert_eq!(r.violations.count(0), Some(0), "no kriged nodes");
    }

    #[test]
    fn ordinary_kriging_with_nothing_found_draws_the_global_distribution() {
        // The global branch, not an empty OK system (which would fail).
        let g = line(50);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Ordinary,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &[], &g, &search(4, 0.5)).unwrap();
        assert_eq!(sim.plan(3, |_| false).unwrap(), NodePlan::Global);
        let r = sim.realization(&mut uniforms(2)).unwrap();
        assert!(r.values.iter().all(Option::is_some));
    }

    #[test]
    fn order_relations_are_corrected_and_counted() {
        // One node, one datum 0.3 away with z = 0.7 (I = [1, 1]). Threshold
        // 0 krigs with a long-range model (weight ≈ 0.99), threshold 1 with
        // a mostly-nugget one (weight ≈ 0.08), so p₀ ≈ 0.99 > p₁ ≈ 0.72.
        let long = cov(Kind::Exponential, 100.0);
        let nuggety = CovarianceModel::try_from(
            VariogramModel::new(
                0.2,
                vec![Structure::isotropic(Kind::Exponential, 0.05, 1.0).unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
        let models = IndicatorModels::Full(vec![long, nuggety]);
        let c = config(
            continuous(),
            models,
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let data = [at(0.3, 0.7)];
        let g = line(1);
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let plan = sim.plan(0, |_| false).unwrap();
        let raw = sim.probabilities(&plan, &[None]).unwrap();
        assert!(raw[0] > raw[1], "a violation to correct: {raw:?}");
        let r = sim.realization(&mut uniforms(4)).unwrap();
        assert_eq!(r.violations.count(0), Some(1));
        assert_eq!(r.violations.count(1), Some(1));
        let half = (raw[0] - raw[1]) / 2.0;
        assert!((r.violations.max(0).unwrap() - half).abs() < 1e-12);
    }

    #[test]
    fn categorical_simulation_reproduces_its_categories() {
        let variable = Variable::categorical(vec![3.0, 7.0], vec![0.25, 0.75]).unwrap();
        let data = [at(1.0, 3.0), at(6.0, 7.0)];
        let g = line(12);
        let c = config(
            variable,
            full(2),
            IndicatorKriging::Ordinary,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 3.0)).unwrap();
        let r = sim.realization(&mut uniforms(3)).unwrap();
        assert_eq!(r.values[1], Some(3.0));
        assert_eq!(r.values[6], Some(7.0));
        assert!(
            r.values.iter().all(|v| matches!(v, Some(3.0 | 7.0))),
            "{:?}",
            r.values
        );
    }

    #[test]
    fn same_uniforms_same_realization() {
        let data = [at(1.0, 0.5), at(4.0, 3.0)];
        let g = line(9);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 3.0)).unwrap();
        let a = sim.realization(&mut uniforms(5)).unwrap();
        assert_eq!(a, sim.realization(&mut uniforms(5)).unwrap());
        assert_ne!(a.values, sim.realization(&mut uniforms(6)).unwrap().values);
        let mut bad = || 1.5;
        assert!(
            sim.realization(&mut bad).is_err(),
            "a uniform outside [0, 1]"
        );
    }

    #[test]
    fn secondary_data_and_priors_are_not_yet_supported() {
        use crate::simulation::{PriorMeans, SoftData};
        let soft = SoftData::new(
            vec![Point3::new(0.5, 0.0, 0.0)],
            2,
            vec![Some(0.5); 2],
            None,
        )
        .unwrap();
        let c = IndicatorConfig::new(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            Secondary::Soft(soft),
            SisimPolicies::default(),
        )
        .unwrap();
        let g = line(3);
        assert!(IndicatorSimulation::new(&c, &[], &g, &search(4, 1.0)).is_err());
        let prior = PriorMeans::new(2, &[Some(0.5); 6]).unwrap();
        let with_prior = config(
            continuous(),
            full(2),
            IndicatorKriging::SimpleWithPrior(prior),
            SisimPolicies::default(),
        );
        assert!(IndicatorSimulation::new(&with_prior, &[], &g, &search(4, 1.0)).is_err());
    }

    // --- Step 5: plan and pass -------------------------------------------

    fn plane(n: usize) -> Grid {
        let axis = Axis {
            count: n,
            first_center: 0.5,
            spacing: 1.0,
        };
        let one = Axis {
            count: 1,
            first_center: 0.5,
            spacing: 1.0,
        };
        Grid::new(axis, axis, one).unwrap()
    }

    fn scattered_data(n: usize, side: f64, categorical: bool) -> Vec<Sample> {
        (0..n)
            .map(|i| {
                let step = f64::from(u32::try_from(i).unwrap());
                let east = (step * 7.31).rem_euclid(side);
                let north = (step * 3.17).rem_euclid(side);
                let value = if categorical {
                    f64::from(u8::from((step * 0.61).sin() > 0.0)) * 7.0
                } else {
                    2.4_f64.mul_add((step * 0.37).sin(), 2.5)
                };
                Sample::new(Point3::new(east, north, 0.0), value).unwrap()
            })
            .collect()
    }

    /// Every configuration the planned realization is checked on.
    fn configurations() -> Vec<(String, IndicatorConfig, Vec<Sample>, IndicatorSearch)> {
        let categorical = || Variable::categorical(vec![0.0, 7.0], vec![0.45, 0.55]).unwrap();
        let model = cov(Kind::Spherical, 6.0);
        let median = IndicatorModels::Median {
            model: model.clone(),
            ranking: model,
        };
        let plane_search = |two_part: bool, multiple_grid: Option<usize>| IndicatorSearch {
            conditioning: if two_part {
                IndicatorConditioning::AssignToNodes {
                    shared: OnSharedNode::KeepClosest,
                    outside: OutsideGrid::Error,
                }
            } else {
                IndicatorConditioning::Search(
                    DataSearch::new(SearchEllipsoid::isotropic(8.0).unwrap(), 0, 8).unwrap(),
                )
            },
            nodes: SearchEllipsoid::isotropic(6.0).unwrap(),
            max_nodes: 8,
            extent: TableExtent::Ellipsoid,
            multiple_grid,
        };
        let defaults = SisimPolicies::default();
        vec![
            (
                "continuous SK full".into(),
                config(continuous(), full(2), IndicatorKriging::Simple, defaults),
                scattered_data(15, 24.0, false),
                plane_search(false, None),
            ),
            (
                "continuous OK median, multiple grid".into(),
                config(continuous(), median, IndicatorKriging::Ordinary, defaults),
                scattered_data(15, 24.0, false),
                plane_search(false, Some(2)),
            ),
            (
                "categorical SK, two-part search".into(),
                config(categorical(), full(2), IndicatorKriging::Simple, defaults),
                scattered_data(20, 24.0, true),
                plane_search(true, None),
            ),
            (
                "categorical OK, legacy policies".into(),
                config(
                    categorical(),
                    full(2),
                    IndicatorKriging::Ordinary,
                    SisimPolicies {
                        empty_pdf: OnEmptyPdf::Error,
                        ..SisimPolicies::gslib()
                    },
                ),
                scattered_data(20, 24.0, true),
                plane_search(false, None),
            ),
        ]
    }

    #[test]
    fn planned_realizations_equal_the_fused_loop() {
        // SI3, on a 24 × 24 grid (one chunk) and a 70 × 70 grid (two chunks).
        for side in [24, 70] {
            let g = plane(side);
            for (name, c, data, search) in configurations() {
                let sim = IndicatorSimulation::new(&c, &data, &g, &search).unwrap();
                // Three seeds in one chunk; one across two chunks.
                for seed in 0..if side == 24 { 3 } else { 1 } {
                    let planned = sim.realization(&mut uniforms(seed)).unwrap();
                    let fused = sim.fused(&mut uniforms(seed)).unwrap();
                    assert!(planned == fused, "{name}, side {side}, seed {seed}");
                }
            }
        }
    }

    #[test]
    fn planned_and_fused_report_the_same_first_error() {
        // Two coincident data: every node in their reach fails; the first
        // in path order is reported by both.
        let data = [at(1.3, 0.7), at(1.3, 2.0)];
        let g = line(30);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 3.0)).unwrap();
        for seed in 0..5 {
            let planned = sim.realization(&mut uniforms(seed)).unwrap_err();
            let fused = sim.fused(&mut uniforms(seed)).unwrap_err();
            assert_eq!(planned.to_string(), fused.to_string());
        }
    }

    #[test]
    fn plans_read_no_values() {
        // SI5: plans made with one set of values, passed with another at
        // the same locations, give the second set's fused realization.
        let g = plane(24);
        for (name, c, data, search) in configurations() {
            let shuffled: Vec<Sample> = data
                .iter()
                .zip(data.iter().rev())
                .map(|(at_here, value_from)| {
                    Sample::new(at_here.location(), value_from.value()).unwrap()
                })
                .collect();
            let first = IndicatorSimulation::new(&c, &data, &g, &search).unwrap();
            let second = IndicatorSimulation::new(&c, &shuffled, &g, &search).unwrap();
            let borrowed = second
                .realization_with(&mut uniforms(9), |path, positions| {
                    positions.map(|p| first.plan_at(path, p)).collect()
                })
                .unwrap();
            assert!(
                borrowed == second.fused(&mut uniforms(9)).unwrap(),
                "{name}"
            );
        }
    }

    #[test]
    fn a_planner_returning_too_few_plans_is_an_error() {
        let g = line(5);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &[], &g, &search(4, 3.0)).unwrap();
        let short = sim.realization_with(&mut uniforms(1), |_, _| Vec::new());
        assert!(matches!(short, Err(Error::LengthMismatch { .. })));
        assert!(
            sim.plan_at(&sim.path(&mut uniforms(1)), 5).is_err(),
            "outside the path"
        );
    }

    #[test]
    fn unestimated_nodes_use_the_fused_loop() {
        // Under OnEmptyPdf::GslibUnest the planner is never called.
        let categorical = Variable::categorical(vec![0.0, 1.0], vec![0.4, 0.6]).unwrap();
        let policies = SisimPolicies {
            empty_pdf: OnEmptyPdf::GslibUnest,
            ..SisimPolicies::default()
        };
        let c = config(categorical, full(2), IndicatorKriging::Simple, policies);
        let g = line(6);
        let sim = IndicatorSimulation::new(&c, &[], &g, &search(4, 3.0)).unwrap();
        let r = sim
            .realization_with(&mut uniforms(2), |_, _| panic!("planner called"))
            .unwrap();
        assert_eq!(r, sim.fused(&mut uniforms(2)).unwrap());
    }
}
