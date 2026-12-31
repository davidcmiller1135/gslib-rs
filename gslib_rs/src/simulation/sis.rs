//! Sequential indicator simulation of many thresholds or categories (GSLIB
//! `sisim`; `docs/spec/sisim.md`, D-068 to D-082), with hard data, point
//! soft data with or without Markov–Bayes, gridded secondary data through a
//! calibration (`sisim_gs`) and prior means per node (`sisim_lm`).
//!
//! # Algorithm (per realization)
//!
//! 1. **Path** (SI2a): one uniform per node, nodes visited in increasing
//!    order of their draws ([`crate::random::gslib_path_with`], with the
//!    multiple grid), then one uniform per drawn node in path order.
//! 2. **Data at nodes** (D-070): the hard data, then the soft data, form one
//!    list, as in GSLIB. With the data search, a datum within L1 `0.0001` of
//!    its nearest node is held by it (the closer of two, the later on a tie)
//!    and is never searched as a datum; with the two-part search every datum
//!    is held ([`assign_to_nodes`]). A node holding a hard datum keeps its
//!    value. A node holding a soft datum is a *soft node* until its turn:
//!    without Markov–Bayes it is then drawn from its own soft distribution
//!    (D-074); with Markov–Bayes it is simulated, its own soft datum first in
//!    its system, as GSLIB's spiral search finds it at offset 0 (F-044).
//! 3. **Each simulated node** is first *planned*, from where things are, not
//!    their values: the data search's nearest `ndmax` rows **before** held
//!    data are removed (D-070), the informed nodes of the node search
//!    (ranked by GSLIB's threshold, D-075; at most `max_soft_nodes` soft
//!    nodes), and the kriging weights of each threshold (or of one system
//!    under median IK). A neighbour whose soft indicator is missing at a
//!    threshold is left out of that threshold's system only (SI18). With
//!    Markov–Bayes, soft–hard covariances are multiplied by `B(z_k)`,
//!    soft–soft ones by `B²` (the soft diagonal by `B`), and soft right-hand
//!    sides by `B` (SI19). Then the probabilities
//!    `p_k = Σ wᵢ Iᵢ(z_k) + (1 − Σ wᵢ)·m_k` (SK) or `Σ wᵢ Iᵢ(z_k)` (OK) are
//!    formed from the neighbours' indicators (a soft neighbour's are its
//!    prior probabilities), corrected ([`correct_cdf`], [`correct_pdf`]) and
//!    drawn from with the node's uniform ([`Tails::quantile`],
//!    [`draw_category`]). Where neither search finds anything, the global
//!    distribution is drawn from (under prior means, the node's priors).
//!
//! **Gridded secondary data** (`sisim_gs`, F-038, SI20): every node holding
//! no hard datum and with a secondary value is a soft node until its turn,
//! its indicators the calibration's priors of its secondary class, with no
//! limit on soft nodes (no `maxsec`) and Markov–Bayes always on, with the
//! calibration's `B`. The node being simulated is its own soft datum first,
//! so the collocated secondary is in every node's system. A node with a
//! missing secondary holds no soft datum (D-074; GSLIB puts −99 in class 1).
//!
//! **Prior means** (`sisim_lm`, F-038, SI21): simple kriging around the
//! **target's** prior at every threshold, `p_k = Σ wᵢ Iᵢ(z_k) + (1 − Σ wᵢ)
//! m_k(target)`, applied to every neighbour's residual as GSLIB. Where nothing
//! is found the node's priors are drawn from; they are required to be a valid
//! cdf, or a pdf summing to 1 (D-082), and a categorical prior is normalised
//! as the global pdf is.
//!
//! Covariances between two nodes, and between the target and a node, come
//! from the [`CovarianceTable`]; any involving a datum are evaluated
//! directly, as GSLIB uses `cova3` for them.
//!
//! The plan of a node depends on the values of nothing (a soft node's
//! status depends only on the path), so nodes can be planned in parallel,
//! leaving step 3's second half sequential (D-069); the fused loop runs the
//! two halves interleaved and is the reference.
//!
//! **Divergences** (F-044, `docs/ROADMAP.md` §2): GSLIB uses a soft node's
//! missing (negative) indicator as is; here the soft node leaves that
//! threshold's system, as a soft datum found by the data search does in
//! GSLIB. A soft datum held without Markov–Bayes is drawn per realization
//! (D-074; GSLIB's single draw is [`SoftDraw::OncePerRun`], given by
//! [`IndicatorSimulation::with_soft_uniforms`]); with some thresholds
//! missing, its distribution is the corrected cdf at the present thresholds,
//! where GSLIB clamps the missing codes to 0.
//!
//! **Failures** (D-072, D-073) name the node and, where one is concerned, the
//! threshold ([`Error::AtNode`]).

use std::cell::Cell;
use std::ops::Range;

use nalgebra::{DMatrix, DVector};

use crate::ccdf::{Ccdf, OrderViolations, correct_cdf, correct_pdf, draw_category};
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
use crate::simulation::indicator::GriddedSecondary;
use crate::simulation::{
    CovarianceTable, Grid, IndicatorConfig, IndicatorKriging, IndicatorModels, IndicatorSingular,
    OnEmptyPdf, PriorMeans, Secondary, SoftData, SoftDraw, Variable,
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
    /// Of those, at most this many soft nodes (`maxsec`); used only with
    /// point soft data.
    pub max_soft_nodes: usize,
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

/// A realization's random path and its drawn nodes' uniforms
/// ([`IndicatorSimulation::path`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RealizationPath {
    /// Node indices in visiting order.
    order: Vec<usize>,
    /// Each node's position in `order`.
    rank: Vec<usize>,
    /// The uniform of each position; NaN where nothing is drawn.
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
    /// The node holds a hard datum.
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

/// A neighbour in a kriging system: a datum (an index into the combined
/// hard-then-soft list) or a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Neighbour {
    Datum(usize),
    Node(usize),
}

/// What a node is drawn from, fixed before any value is known.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NodePlan {
    /// Nothing found: the global distribution.
    Global,
    /// A node holding soft datum `s` (an index into the kept soft data),
    /// without Markov–Bayes: its own soft distribution (D-074).
    SoftHeld(usize),
    /// Kriged: `weights` holds one set per system (`K` under full IK, one
    /// under median IK), `neighbours.len()` each (0 for a neighbour left
    /// out of that system), and `offsets` the constant term of each
    /// threshold's probability. `soft` marks the neighbours that are soft
    /// at this node's turn.
    Kriged {
        neighbours: Vec<Neighbour>,
        soft: Vec<bool>,
        weights: Vec<f64>,
        offsets: Vec<f64>,
    },
}

/// A neighbour's indicator at one threshold, as far as it is known before
/// the realization.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fixed {
    /// A datum's indicator, or a soft node's prior probability.
    Value(f64),
    /// A soft value missing at this threshold: out of its system (SI18).
    Missing,
    /// A node's value, known only when the pass reaches it.
    Later,
}

/// What a node holds before the realization starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Holding {
    Hard(usize),
    /// An index into the kept soft data.
    Soft(usize),
    /// The node's own gridded secondary value (`sisim_gs`).
    Secondary,
}

impl Holding {
    /// A soft datum, until the node's turn.
    const fn is_soft(self) -> bool {
        matches!(self, Self::Soft(_) | Self::Secondary)
    }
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
    max_soft_nodes: usize,
    table: CovarianceTable,
    multiple_grid: Option<usize>,
    /// The hard data's indicators, `K` per row.
    hard: Vec<f64>,
    /// The point soft data, if any.
    soft: Option<&'a SoftData>,
    /// The gridded secondary data, if any.
    gridded: Option<&'a GriddedSecondary>,
    /// The prior means, if any (`sisim_lm`).
    priors: Option<&'a PriorMeans>,
    /// The soft rows kept (D-074: none at a hard datum's location).
    soft_rows: Vec<usize>,
    /// Every datum's location: the hard rows, then the kept soft rows.
    locations: Vec<Point3>,
    /// What each node holds.
    held: Vec<Option<Holding>>,
    /// Data (combined indices) never searched as data: held, or dropped for
    /// another datum on the same node (GSLIB's `atnode`).
    at_node: Vec<bool>,
    /// The global cdf, or the global pdf normalised to sum to 1 (it was
    /// typed to within `1e-6`, D-071).
    global: Vec<f64>,
    /// Under [`SoftDraw::OncePerRun`]: each kept soft datum's value, drawn
    /// once ([`IndicatorSimulation::with_soft_uniforms`]).
    soft_values: Option<Vec<f64>>,
}

fn at_node(node: usize, location: Point3, threshold: Option<usize>) -> impl FnOnce(Error) -> Error {
    move |e| Error::AtNode {
        node,
        location,
        threshold,
        source: Box::new(e),
    }
}

/// The L1 distance GSLIB uses to hold data at nodes.
pub(crate) fn l1(a: Point3, b: Point3) -> f64 {
    (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs()
}

impl<'a> IndicatorSimulation<'a> {
    /// Prepare a simulation: validate the inputs against each other, code the
    /// hard data, keep the soft data not at a hard datum (D-074), hold data
    /// at nodes, and build the node search and the covariance table.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a categorical datum that is no category
    /// (D-071), a soft datum at a hard datum under [`SoftAtHard::Error`]
    /// (D-074), a soft datum held by a node without Markov–Bayes whose
    /// distribution cannot be drawn from (categorical with a missing
    /// probability, or every threshold missing), or a two-part search whose
    /// policies the data break; [`Error::LengthMismatch`] for gridded inputs
    /// of the wrong size; the node search's errors.
    ///
    /// [`SoftAtHard::Error`]: crate::simulation::SoftAtHard::Error
    pub fn new(
        config: &'a IndicatorConfig,
        data: &'a [Sample],
        grid: &'a Grid,
        search: &IndicatorSearch,
    ) -> Result<Self> {
        let (soft, gridded) = match config.secondary() {
            Secondary::None => (None, None),
            Secondary::Soft(soft) => (Some(soft), None),
            Secondary::Gridded(gridded) => (None, Some(gridded)),
        };
        let priors = match config.kriging() {
            IndicatorKriging::SimpleWithPrior(p) => Some(p),
            IndicatorKriging::Simple | IndicatorKriging::Ordinary => None,
        };
        config.check_grid(grid)?;
        let hard = config.hard_indicators(data)?;
        let soft_rows = config.soft_rows(data)?;
        let mut locations: Vec<Point3> = data.iter().map(Sample::location).collect();
        if let Some(s) = soft {
            locations.extend(
                soft_rows
                    .iter()
                    .filter_map(|&r| s.locations().get(r).copied()),
            );
        }
        // Samples for the search primitives, which take samples: only their
        // locations matter.
        let points = locations
            .iter()
            .map(|&p| Sample::new(p, 0.0))
            .collect::<Result<Vec<_>>>()?;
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
        let (held_rows, at_node, data_search) = match &search.conditioning {
            IndicatorConditioning::Search(data_search) => {
                let (held, at_node) = hold_near_nodes(&points, grid);
                (
                    held,
                    at_node,
                    Some((*data_search, SuperBlock::new(&points))),
                )
            }
            &IndicatorConditioning::AssignToNodes { shared, outside } => (
                assign_to_nodes(&points, grid, shared, outside)?,
                vec![true; points.len()],
                None,
            ),
        };
        let held = holdings(held_rows, data.len(), gridded);
        let global = match config.variable() {
            Variable::Continuous { cdf, .. } => cdf.clone(),
            Variable::Categorical { pdf, .. } => {
                let mut normalised = vec![0.0; pdf.len()];
                correct_pdf(pdf, &mut normalised)?;
                normalised
            }
        };
        let simulation = Self {
            config,
            data,
            grid,
            search: data_search,
            node_search,
            // `sisim_gs` has no `maxsec` (l. 1081).
            max_soft_nodes: if gridded.is_some() {
                usize::MAX
            } else {
                search.max_soft_nodes
            },
            table,
            multiple_grid: search.multiple_grid,
            hard,
            soft,
            gridded,
            priors,
            soft_rows,
            locations,
            held,
            at_node,
            global,
            soft_values: None,
        };
        simulation.check_soft_draws()?;
        Ok(simulation)
    }

    /// Draw, once for the whole run, the value of every kept soft datum, in
    /// file order, with `uniform`: GSLIB's draws for the soft data that a
    /// node holds without Markov–Bayes ([`SoftDraw::OncePerRun`], D-074).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] unless the policy is
    /// [`SoftDraw::OncePerRun`] and there are point soft data, or if a soft
    /// distribution cannot be drawn from.
    pub fn with_soft_uniforms(mut self, uniform: &mut impl FnMut() -> f64) -> Result<Self> {
        if self.config.policies().soft_draw != SoftDraw::OncePerRun || self.soft.is_none() {
            return Err(Error::invalid(
                "soft draws",
                "drawn once only under SoftDraw::OncePerRun, with point soft data",
            ));
        }
        let values = (0..self.soft_rows.len())
            .map(|s| self.soft_value(s, uniform()))
            .collect::<Result<Vec<_>>>()?;
        self.soft_values = Some(values);
        Ok(self)
    }

    /// Every soft datum held by a node without Markov–Bayes must have a
    /// distribution to draw from.
    fn check_soft_draws(&self) -> Result<()> {
        if self.markov_bayes().is_some() {
            return Ok(());
        }
        for (node, holding) in self.held.iter().enumerate() {
            if let Some(Holding::Soft(s)) = *holding {
                let probabilities = self.soft_indicators(s)?;
                let present = probabilities.iter().flatten().count();
                let categorical = matches!(self.config.variable(), Variable::Categorical { .. });
                if present == 0 || (categorical && present < probabilities.len()) {
                    return Err(at_node(node, self.grid.node(node), None)(Error::invalid(
                        "soft datum",
                        "a node holds it without Markov-Bayes, but its distribution is \
                         incomplete (a categorical probability, or every threshold, missing)",
                    )));
                }
            }
        }
        Ok(())
    }

    /// `B(z_k)`, if Markov–Bayes is used: always with gridded secondary
    /// data (`SISIM_GS.FOR` l. 1314).
    fn markov_bayes(&self) -> Option<&'a [f64]> {
        self.gridded.map_or_else(
            || self.soft.and_then(SoftData::markov_bayes),
            |g| Some(g.calibration().b()),
        )
    }

    /// The calibration's priors of `node`'s secondary class (`sisim_gs`).
    fn secondary_priors(&self, node: usize) -> Result<&'a [f64]> {
        self.gridded
            .and_then(|g| {
                let v = g.values().get(node).copied().flatten()?;
                g.calibration().priors(v)
            })
            .ok_or_else(|| Error::invalid("node", format!("node {node} has no secondary value")))
    }

    /// What is drawn from where nothing is found: the global distribution,
    /// or the node's priors (`sisim_lm`, D-082; a pdf normalised as the
    /// global one).
    fn global_at(&self, node: usize) -> Result<Vec<f64>> {
        let Some(priors) = self.priors else {
            return Ok(self.global.clone());
        };
        let at = priors
            .at(node)
            .ok_or_else(|| Error::invalid("prior means", format!("no node {node}")))?;
        match self.config.variable() {
            Variable::Continuous { .. } => Ok(at.to_vec()),
            Variable::Categorical { .. } => {
                let mut normalised = vec![0.0; at.len()];
                correct_pdf(at, &mut normalised)?;
                Ok(normalised)
            }
        }
    }

    /// Soft datum `s`'s prior probabilities, one per threshold.
    fn soft_indicators(&self, s: usize) -> Result<&'a [Option<f64>]> {
        let soft = self
            .soft
            .ok_or_else(|| Error::invalid("soft data", "none were given"))?;
        let row = self
            .soft_rows
            .get(s)
            .ok_or_else(|| Error::invalid("soft data", format!("no kept soft datum {s}")))?;
        soft.indicators(*row)
            .ok_or_else(|| Error::invalid("soft data", format!("no row {row}")))
    }

    /// The value drawn from soft datum `s`'s distribution with `u`: its
    /// corrected cdf at the present thresholds (or its corrected pdf).
    fn soft_value(&self, s: usize, u: f64) -> Result<f64> {
        let probabilities = self.soft_indicators(s)?;
        match self.config.variable() {
            Variable::Continuous {
                thresholds, tails, ..
            } => {
                let (present_thresholds, present): (Vec<f64>, Vec<f64>) = thresholds
                    .iter()
                    .zip(probabilities)
                    .filter_map(|(&t, p)| p.map(|p| (t, p)))
                    .unzip();
                let mut corrected = vec![0.0; present.len()];
                correct_cdf(&present, &mut corrected)?;
                tails.quantile(Ccdf::new(&present_thresholds, &corrected)?, u)
            }
            Variable::Categorical { categories, .. } => {
                let raw: Vec<f64> = probabilities.iter().map(|p| p.unwrap_or(0.0)).collect();
                let mut corrected = vec![0.0; raw.len()];
                correct_pdf(&raw, &mut corrected)?;
                let c = draw_category(&corrected, u)?;
                categories
                    .get(c)
                    .copied()
                    .ok_or_else(|| Error::invalid("category", format!("no category {c}")))
            }
        }
    }

    /// The realization's random path and the uniform of every node that
    /// draws one, drawn from `uniform` before anything else, in the order
    /// the fused loop consumes them (`SI2a`): one per node for the path, then
    /// one per drawn node in path order. A node holding a hard datum draws
    /// none, nor does one holding a soft datum under
    /// [`SoftDraw::OncePerRun`] without Markov–Bayes.
    ///
    /// # Errors
    /// As [`gslib_path_with`]: a NaN draw.
    pub fn path(&self, uniform: &mut impl FnMut() -> f64) -> Result<RealizationPath> {
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid)?;
        let mut rank = vec![0; order.len()];
        for (position, &node) in order.iter().enumerate() {
            if let Some(r) = rank.get_mut(node) {
                *r = position;
            }
        }
        let uniforms = order
            .iter()
            .map(|&node| {
                if self.draws(node) {
                    uniform()
                } else {
                    f64::NAN
                }
            })
            .collect();
        Ok(RealizationPath {
            order,
            rank,
            uniforms,
        })
    }

    /// Whether `node` draws a uniform at its turn.
    fn draws(&self, node: usize) -> bool {
        match self.holding(node) {
            Some(Holding::Hard(_)) => false,
            Some(Holding::Soft(_)) => {
                self.markov_bayes().is_some()
                    || self.config.policies().soft_draw == SoftDraw::PerRealization
            }
            Some(Holding::Secondary) | None => true,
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
        // Before this position: every earlier node is simulated, since only
        // `OnEmptyPdf::GslibUnest` can leave one empty, and that policy runs
        // the fused loop.
        let earlier = |i: usize| path.rank.get(i).is_some_and(|&r| r < position);
        let informed = |i: usize| self.holding(i).is_some() || earlier(i);
        let soft = |i: usize| self.holding(i).is_some_and(Holding::is_soft) && !earlier(i);
        self.plan(node, informed, soft).map(PlannedNode)
    }

    /// One realization, drawing its uniforms in [0, 1] from `uniform`
    /// ([`IndicatorSimulation::path`]), planned position by position in
    /// chunks of [`PLAN_CHUNK`] and passed in path order. Bit for bit the
    /// fused loop's result (SI3).
    ///
    /// # Errors
    /// [`Error::AtNode`] around a singular system, a too-small OK system, an
    /// all-zero pdf (D-072, D-073), or a uniform outside [0, 1]: the first in
    /// path order; [`Error::InvalidInput`] under [`SoftDraw::OncePerRun`]
    /// with soft data held without Markov–Bayes but no
    /// [`IndicatorSimulation::with_soft_uniforms`].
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
        self.check_once_per_run()?;
        let path = self.path(uniform)?;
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

    /// The fused loop (step 4): each node planned from the current state and
    /// drawn at once. The reference the planned realization is checked
    /// against, and the loop [`OnEmptyPdf::GslibUnest`] needs.
    pub(crate) fn fused(&self, uniform: &mut impl FnMut() -> f64) -> Result<IndicatorRealization> {
        self.check_once_per_run()?;
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid)?;
        let (mut values, mut violations) = self.start();
        // GSLIB resets a soft node's flag at its turn, whatever is drawn
        // (`tmp(index) = 0`, l. 822).
        let mut done = vec![false; self.grid.len()];
        for &node in &order {
            let soft = |i: usize| {
                self.holding(i).is_some_and(Holding::is_soft)
                    && !done.get(i).copied().unwrap_or(true)
            };
            let informed = |i: usize| values.get(i).copied().flatten().is_some() || soft(i);
            let Planned::Node(plan) = self.plan(node, informed, soft)? else {
                continue;
            };
            let u = if self.draws(node) {
                uniform()
            } else {
                f64::NAN
            };
            let value = self.draw(node, &plan, &values, u, &mut violations)?;
            if let Some(slot) = values.get_mut(node) {
                *slot = value;
            }
            if let Some(flag) = done.get_mut(node) {
                *flag = true;
            }
        }
        Ok(IndicatorRealization { values, violations })
    }

    fn check_once_per_run(&self) -> Result<()> {
        let needed = self.config.policies().soft_draw == SoftDraw::OncePerRun
            && self.markov_bayes().is_none()
            && self
                .held
                .iter()
                .any(|h| matches!(h, Some(Holding::Soft(_))));
        if needed && self.soft_values.is_none() {
            return Err(Error::invalid(
                "soft draws",
                "SoftDraw::OncePerRun needs the soft values drawn first \
                 (IndicatorSimulation::with_soft_uniforms)",
            ));
        }
        Ok(())
    }

    /// The hard data's values at their nodes, and no violations yet.
    fn start(&self) -> (Vec<Option<f64>>, OrderViolations) {
        let values = self
            .held
            .iter()
            .map(|h| match *h {
                Some(Holding::Hard(r)) => self.data.get(r).map(Sample::value),
                Some(Holding::Soft(_) | Holding::Secondary) | None => None,
            })
            .collect();
        (values, OrderViolations::new(self.config.variable().len()))
    }

    fn holding(&self, node: usize) -> Option<Holding> {
        self.held.get(node).copied().flatten()
    }

    /// The soft datum's index among the kept ones, for a combined index.
    const fn soft_index(&self, d: usize) -> Option<usize> {
        d.checked_sub(self.data.len())
    }

    /// The plan of `node`, given which nodes are informed and which of
    /// those are soft (D-069): value-free.
    fn plan(
        &self,
        node: usize,
        informed: impl Fn(usize) -> bool,
        soft: impl Fn(usize) -> bool,
    ) -> Result<Planned> {
        let mb = self.markov_bayes().is_some();
        match self.holding(node) {
            Some(Holding::Hard(_)) => return Ok(Planned::Held),
            Some(Holding::Soft(s)) if !mb => return Ok(Planned::Node(NodePlan::SoftHeld(s))),
            Some(Holding::Soft(_) | Holding::Secondary) | None => {}
        }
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
        // Soft nodes count against `max_soft_nodes` as the search accepts
        // them; a soft node's own datum (Markov–Bayes) comes first, as
        // GSLIB's spiral search finds it at offset 0 (F-044).
        let own = soft(node) && self.max_soft_nodes > 0;
        let soft_taken = Cell::new(usize::from(own));
        let mut nodes = self
            .node_search
            .select(self.grid, node, |i| {
                if !informed(i) {
                    return false;
                }
                if soft(i) {
                    if soft_taken.get() >= self.max_soft_nodes {
                        return false;
                    }
                    soft_taken.set(soft_taken.get() + 1);
                }
                true
            })
            .map_err(at_node(node, target, None))?;
        if own {
            nodes.insert(0, node);
            nodes.truncate(self.node_search_max());
        }
        found += nodes.len();
        if found == 0 {
            return Ok(Planned::Node(NodePlan::Global));
        }
        neighbours.extend(nodes.into_iter().map(Neighbour::Node));
        let soft_flags: Vec<bool> = neighbours
            .iter()
            .map(|nb| match *nb {
                Neighbour::Datum(d) => self.soft_index(d).is_some(),
                Neighbour::Node(i) => soft(i),
            })
            .collect();
        let models = self.config.models().kriging();
        let n = neighbours.len();
        let mut weights = Vec::with_capacity(n * models.len());
        let mut offsets = Vec::with_capacity(self.config.variable().len());
        // SK's mean: the global cdf, or the target's priors (`sisim_lm`).
        let means = match self.priors {
            Some(p) => p
                .at(node)
                .ok_or_else(|| Error::invalid("prior means", format!("no node {node}")))?,
            None => self.config.variable().global(),
        };
        let median = matches!(self.config.models(), IndicatorModels::Median { .. });
        for (b, model) in models.iter().enumerate() {
            let threshold = (!median).then_some(b);
            // Under median IK GSLIB builds the one system at threshold 1
            // (`krige` with `icut = 1`), with that threshold's B (F-044).
            let k = threshold.unwrap_or(0);
            let w = self
                .solve(node, target, &neighbours, &soft_flags, k, b, model)
                .map_err(at_node(node, target, threshold))?;
            let zeroed = w.is_none();
            weights.extend(w.unwrap_or_else(|| vec![0.0; n]));
            let thresholds: Vec<usize> = if median {
                (0..means.len()).collect()
            } else {
                vec![b]
            };
            let sum = weights
                .get(weights.len() - n..)
                .unwrap_or(&[])
                .iter()
                .fold(0.0, |s, v| s + v);
            for t in thresholds {
                let m = means.get(t).copied().unwrap_or(0.0);
                // A system GSLIB's policy zeroes has probability 0; OK has
                // no constant term.
                let simple = !matches!(self.config.kriging(), IndicatorKriging::Ordinary);
                offsets.push(if simple && !zeroed {
                    (1.0 - sum) * m
                } else {
                    0.0
                });
            }
        }
        Ok(Planned::Node(NodePlan::Kriged {
            neighbours,
            soft: soft_flags,
            weights,
            offsets,
        }))
    }

    /// The plan of `node` as a [`NodePlan`], for the tests of hard data.
    #[cfg(test)]
    pub(crate) fn plan_hard(
        &self,
        node: usize,
        informed: impl Fn(usize) -> bool,
    ) -> Result<NodePlan> {
        match self.plan(node, informed, |_| false)? {
            Planned::Node(p) => Ok(p),
            Planned::Held => Err(Error::invalid("node", "holds a hard datum")),
        }
    }

    const fn node_search_max(&self) -> usize {
        self.node_search.max_nodes()
    }

    /// The indicator of neighbour `nb` at threshold `k`, as far as it is
    /// fixed before the realization.
    fn fixed_indicator(&self, nb: Neighbour, soft: bool, k: usize) -> Result<Fixed> {
        let prior = |s: usize| -> Result<Fixed> {
            Ok(self
                .soft_indicators(s)?
                .get(k)
                .copied()
                .flatten()
                .map_or(Fixed::Missing, Fixed::Value))
        };
        match nb {
            Neighbour::Datum(d) => self.soft_index(d).map_or_else(
                || {
                    let thresholds = self.config.variable().len();
                    Ok(self
                        .hard
                        .get(d * thresholds + k)
                        .copied()
                        .map_or(Fixed::Missing, Fixed::Value))
                },
                prior,
            ),
            Neighbour::Node(i) if soft => match self.holding(i) {
                Some(Holding::Soft(s)) => prior(s),
                Some(Holding::Secondary) => Ok(self
                    .secondary_priors(i)?
                    .get(k)
                    .copied()
                    .map_or(Fixed::Missing, Fixed::Value)),
                Some(Holding::Hard(_)) | None => Err(Error::invalid(
                    "node",
                    format!("node {i} holds no soft datum"),
                )),
            },
            Neighbour::Node(_) => Ok(Fixed::Later),
        }
    }

    /// The weights of one system (threshold `k`'s, with model block `block`),
    /// one per neighbour (0 for one missing at `k`), or `None` for a system
    /// GSLIB's policy turns into probability 0.
    #[expect(clippy::too_many_arguments, reason = "one system's inputs")]
    fn solve(
        &self,
        node: usize,
        target: Point3,
        neighbours: &[Neighbour],
        soft: &[bool],
        k: usize,
        block: usize,
        model: &CovarianceModel,
    ) -> Result<Option<Vec<f64>>> {
        // The neighbours in this threshold's system: those present at `k`.
        let mut members = Vec::with_capacity(neighbours.len());
        for (i, (&nb, &s)) in neighbours.iter().zip(soft).enumerate() {
            if self.fixed_indicator(nb, s, k)? != Fixed::Missing {
                members.push(i);
            }
        }
        let n = members.len();
        let legacy = self.config.policies().singular == IndicatorSingular::GslibZero;
        let ordinary = matches!(self.config.kriging(), IndicatorKriging::Ordinary);
        if n == 0 {
            // Every neighbour was held or missing here (D-072).
            return match (legacy, ordinary) {
                (true, _) => Ok(None),
                (false, false) => Ok(Some(vec![0.0; neighbours.len()])),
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
        let location = |nb: Neighbour| match nb {
            Neighbour::Datum(d) => self.locations.get(d).copied().unwrap_or(target),
            Neighbour::Node(i) => self.grid.node(i),
        };
        let neighbour = |m: &usize| neighbours.get(*m).copied().unwrap_or(Neighbour::Node(node));
        let is_soft = |m: &usize| soft.get(*m).copied().unwrap_or(false);
        let between = |a: &usize, b: &usize| match (neighbour(a), neighbour(b)) {
            (Neighbour::Node(i), Neighbour::Node(j)) => {
                let (ci, cj) = (cell(i), cell(j));
                self.table
                    .get(block, [ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2]])
                    .unwrap_or_else(|| {
                        model.covariance(location(neighbour(a)), location(neighbour(b)))
                    })
            }
            (x, y) => model.covariance(location(x), location(y)),
        };
        let to_target = |a: &usize| match neighbour(a) {
            Neighbour::Node(i) => {
                let (ct, ci) = (cell(node), cell(i));
                self.table
                    .get(block, [ct[0] - ci[0], ct[1] - ci[1], ct[2] - ci[2]])
                    .unwrap_or_else(|| model.covariance(target, location(neighbour(a))))
            }
            Neighbour::Datum(_) => model.covariance(target, location(neighbour(a))),
        };
        let mut matrix = symmetric_matrix(&members, between);
        let mut rhs: Vec<f64> = members.iter().map(to_target).collect();
        if let Some(bayes) = self.markov_bayes().and_then(|bs| bs.get(k).copied()) {
            let flags: Vec<bool> = members.iter().map(is_soft).collect();
            markov_bayes(&mut matrix, &mut rhs, &flags, bayes);
        }
        if legacy {
            // GSLIB's matrix: OK bordered by 1 and 0 (`SISIM.FOR`
            // l. 1340-1349); SK with one equation is not tested (l. 1370).
            let gslib = if ordinary {
                bordered(&matrix, 1.0)
            } else {
                matrix.clone()
            };
            let skip = !ordinary && n == 1;
            if !skip && gslib_ksol_singular(gslib) {
                return Ok(None);
            }
        }
        let rank = if legacy { Rank::Report } else { Rank::Enforce };
        let solution = if ordinary {
            let border = model.sill();
            rhs.push(border);
            solve_general(
                bordered(&matrix, border),
                &DVector::from_vec(rhs),
                "ordinary indicator",
                rank,
            )?
            .x
        } else {
            solve_spd(matrix, &DVector::from_vec(rhs), "simple indicator", rank)?.x
        };
        let mut weights = vec![0.0; neighbours.len()];
        for (&m, &w) in members.iter().zip(solution.iter()) {
            if let Some(slot) = weights.get_mut(m) {
                *slot = w;
            }
        }
        Ok(Some(weights))
    }

    /// The raw probabilities `p_k` of a kriged node from its plan and the
    /// current values: `Σ wᵢ Iᵢ(z_k)` in neighbour order, plus the offset.
    #[expect(
        clippy::suboptimal_flops,
        reason = "GSLIB's unfused sum (`cmean = cmean + s(i)*vra(i)`)"
    )]
    pub(crate) fn probabilities(
        &self,
        node: usize,
        plan: &NodePlan,
        values: &[Option<f64>],
    ) -> Result<Vec<f64>> {
        let NodePlan::Kriged {
            neighbours,
            soft,
            weights,
            offsets,
        } = plan
        else {
            return self.global_at(node);
        };
        let variable = self.config.variable();
        let k = variable.len();
        let n = neighbours.len();
        let matching = self.config.policies().category_match;
        // Indicators of every neighbour, neighbour-major; 0 where missing (the
        // weight is 0 there too).
        let mut indicators = vec![0.0; n * k];
        for ((&nb, &s), slots) in neighbours
            .iter()
            .zip(soft)
            .zip(indicators.chunks_exact_mut(k.max(1)))
        {
            match (nb, s) {
                (Neighbour::Node(i), false) => {
                    let v = values.get(i).copied().flatten().ok_or_else(|| {
                        Error::invalid("node", format!("node {i} is not informed"))
                    })?;
                    variable.indicators(v, matching, slots)?;
                }
                _ => {
                    for (t, slot) in slots.iter_mut().enumerate() {
                        *slot = match self.fixed_indicator(nb, s, t)? {
                            Fixed::Value(v) => v,
                            Fixed::Missing | Fixed::Later => 0.0,
                        };
                    }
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
        if let NodePlan::SoftHeld(s) = *plan {
            return match &self.soft_values {
                Some(once) => once.get(s).copied().map(Some).ok_or_else(|| {
                    wrap(Error::invalid(
                        "soft draws",
                        format!("no value for soft datum {s}"),
                    ))
                }),
                None => self.soft_value(s, u).map(Some).map_err(wrap),
            };
        }
        let raw = self
            .probabilities(node, plan, values)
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

/// GSLIB's Markov–Bayes corrections (`SISIM.FOR` l. 1314–1336): a
/// covariance between a soft and a hard datum times `B`, between two soft
/// data times `B²` (on the diagonal, `B`), and a soft right-hand side times
/// `B`.
fn markov_bayes(matrix: &mut DMatrix<f64>, rhs: &mut [f64], soft: &[bool], bayes: f64) {
    for (j, &sj) in soft.iter().enumerate() {
        for (i, &si) in soft.iter().enumerate() {
            let factor = match (si, sj) {
                (true, true) if i == j => bayes,
                (true, true) => bayes * bayes,
                (true, false) | (false, true) => bayes,
                (false, false) => 1.0,
            };
            if let Some(e) = matrix.get_mut((i, j)) {
                *e *= factor;
            }
        }
        if sj && let Some(e) = rhs.get_mut(j) {
            *e *= bayes;
        }
    }
}

/// What each node holds, from the datum (combined index) each holds: hard
/// rows first, then soft. Under `sisim_gs` every other node with a secondary
/// value is soft (`SISIM_GS.FOR` l. 706–716); one with a missing value holds
/// nothing (D-074).
fn holdings(
    held_rows: Vec<Option<usize>>,
    hard: usize,
    gridded: Option<&GriddedSecondary>,
) -> Vec<Option<Holding>> {
    held_rows
        .into_iter()
        .enumerate()
        .map(|(node, row)| {
            let secondary = || {
                gridded
                    .and_then(|g| g.values().get(node).copied().flatten())
                    .map(|_| Holding::Secondary)
            };
            let datum =
                |d: usize| Some(d.checked_sub(hard).map_or(Holding::Hard(d), Holding::Soft));
            row.map_or_else(secondary, datum)
        })
        .collect()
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
    use crate::simulation::{
        Axis, Calibration, GriddedSecondary, PriorMeans, SisimPolicies, SoftAtHard, SoftData,
    };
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
            max_soft_nodes: 4,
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
        let NodePlan::Kriged { neighbours, .. } = sim.plan_hard(4, informed).unwrap() else {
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
        let plan = sim.plan_hard(2, |_| false).unwrap();
        let [w0, w1] = hand_weights(&cov(Kind::Exponential, 4.0));
        let values = vec![None; 5];
        let p = sim.probabilities(2, &plan, &values).unwrap();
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
        let NodePlan::Kriged { weights, .. } = sim.plan_hard(2, |_| false).unwrap() else {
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
        let plan = sim.plan_hard(2, |_| false).unwrap();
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
        let p = sim.probabilities(2, &plan, &[None; 5]).unwrap();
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
        let plan = sim.plan_hard(2, |_| false).unwrap();
        let NodePlan::Kriged { weights, .. } = &plan else {
            panic!("kriged expected");
        };
        assert_eq!(weights.len(), 2, "one set of weights");
        let [w0, w1] = hand_weights(&model);
        let p = sim.probabilities(2, &plan, &[None; 5]).unwrap();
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
        let e = sim.plan_hard(2, |_| false).unwrap_err();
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
        let plan = zeroed.plan_hard(2, |_| false).unwrap();
        assert_eq!(
            zeroed.probabilities(2, &plan, &[None; 5]).unwrap(),
            [0.0, 0.0]
        );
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
        let plan = sim.plan_hard(1, |_| false).unwrap();
        assert_eq!(sim.probabilities(1, &plan, &[None; 5]).unwrap(), CDF);
        let ordinary = config(
            continuous(),
            full(2),
            IndicatorKriging::Ordinary,
            SisimPolicies::default(),
        );
        let failing = IndicatorSimulation::new(&ordinary, &data, &g, &search(4, 0.5)).unwrap();
        let e = failing.plan_hard(1, |_| false).unwrap_err();
        assert!(matches!(source(&e), Error::TooFewData { .. }), "{e}");
        let legacy = SisimPolicies {
            singular: IndicatorSingular::GslibZero,
            ..SisimPolicies::default()
        };
        for kriging in [IndicatorKriging::Simple, IndicatorKriging::Ordinary] {
            let gslib = config(continuous(), full(2), kriging, legacy);
            let zeroed = IndicatorSimulation::new(&gslib, &data, &g, &search(4, 0.5)).unwrap();
            let zero_plan = zeroed.plan_hard(1, |_| false).unwrap();
            assert_eq!(
                zeroed.probabilities(1, &zero_plan, &[None; 5]).unwrap(),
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
        assert_eq!(sim.plan_hard(3, |_| false).unwrap(), NodePlan::Global);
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
        let plan = sim.plan_hard(0, |_| false).unwrap();
        let raw = sim.probabilities(0, &plan, &[None]).unwrap();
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

    // --- Step 9: gridded secondary data and prior means -------------------

    /// Classes `≤ 1` and `> 1`, `B` 0.7 and 0.6.
    fn calibration() -> Calibration {
        Calibration::new(vec![1.0], vec![0.2, 0.6, 0.5, 0.9], vec![0.7, 0.6]).unwrap()
    }

    fn gridded_config(values: Vec<Option<f64>>, kriging: IndicatorKriging) -> IndicatorConfig {
        IndicatorConfig::new(
            continuous(),
            full(2),
            kriging,
            Secondary::Gridded(GriddedSecondary::new(values, calibration()).unwrap()),
            SisimPolicies::default(),
        )
        .unwrap()
    }

    #[test]
    fn gridded_nodes_are_soft_with_their_classes_priors() {
        // SI20: node 0 holds a hard datum; nodes 1-3 hold their secondary
        // (2 on the class boundary, `≤ v₁`); node 4's is missing (D-074).
        let c = gridded_config(
            vec![Some(0.5), Some(0.5), Some(1.0), Some(1.5), None],
            IndicatorKriging::Simple,
        );
        let g = line(5);
        let data = [at(0.0, 0.7)];
        let mut s = search(4, 2.0);
        // No `maxsec` in `sisim_gs`: a limit of 0 is ignored.
        s.max_soft_nodes = 0;
        let sim = IndicatorSimulation::new(&c, &data, &g, &s).unwrap();
        assert_eq!(sim.holding(0), Some(Holding::Hard(0)));
        for node in 1..=3 {
            assert_eq!(sim.holding(node), Some(Holding::Secondary), "node {node}");
            assert!(sim.draws(node));
        }
        assert_eq!(sim.holding(4), None, "a missing secondary is no soft datum");
        let soft = |i: usize| (1..=3).contains(&i);
        let informed = |i: usize| i <= 3;
        let Planned::Node(NodePlan::Kriged {
            neighbours,
            soft: flags,
            ..
        }) = sim.plan(2, informed, soft).unwrap()
        else {
            panic!("kriged expected");
        };
        assert_eq!(
            neighbours[0],
            Neighbour::Node(2),
            "the collocated secondary first"
        );
        let soft_nodes: Vec<Neighbour> = neighbours
            .iter()
            .zip(&flags)
            .filter_map(|(&nb, &f)| f.then_some(nb))
            .collect();
        assert_eq!(
            soft_nodes,
            [Neighbour::Node(2), Neighbour::Node(1), Neighbour::Node(3)],
            "every soft node in reach, no maxsec"
        );
        let indicator = |i: usize, k: usize| sim.fixed_indicator(Neighbour::Node(i), true, k);
        assert_eq!(indicator(2, 0).unwrap(), Fixed::Value(0.2), "class 1 at v₁");
        assert_eq!(indicator(3, 1).unwrap(), Fixed::Value(0.9), "class 2");
        assert!(indicator(4, 0).is_err());
        // Node 4 is never soft: its own turn finds no datum of its own.
        let Planned::Node(NodePlan::Kriged {
            neighbours: at_4, ..
        }) = sim.plan(4, informed, soft).unwrap()
        else {
            panic!("kriged expected");
        };
        assert!(!at_4.contains(&Neighbour::Node(4)), "{at_4:?}");
    }

    #[test]
    #[expect(
        clippy::suboptimal_flops,
        clippy::suspicious_operation_groupings,
        reason = "a hand-written reference formula: Cramer's rule for 2 × 2"
    )]
    fn gridded_secondary_uses_the_calibrations_b() {
        // SI19/SI20 by hand: a hard datum at 1.3 (not held), target node 2
        // with its collocated secondary (class 2), a node search reaching
        // no other node. Markov-Bayes with the calibration's B at each
        // threshold: [C₀, B·C(t,h); B·C(t,h), B·C₀] w = [C(t,h), B·C₀].
        let c = gridded_config(vec![Some(3.0); 5], IndicatorKriging::Simple);
        let g = line(5);
        let data = [at(1.3, 0.7)];
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let none_earlier = |i: usize| sim.holding(i).is_some_and(Holding::is_soft);
        let Planned::Node(plan) = sim.plan(2, none_earlier, none_earlier).unwrap() else {
            panic!("a simulated node expected");
        };
        let NodePlan::Kriged {
            neighbours,
            weights,
            ..
        } = &plan
        else {
            panic!("kriged expected");
        };
        assert_eq!(neighbours, &[Neighbour::Datum(0), Neighbour::Node(2)]);
        let model = cov(Kind::Exponential, 4.0);
        let c0 = model.sill();
        let cth = model.covariance(Point3::new(2.0, 0.0, 0.0), Point3::new(1.3, 0.0, 0.0));
        let mut expected = Vec::new();
        for b in [0.7, 0.6] {
            let (a11, a12, a22) = (c0, b * cth, b * c0);
            let (r1, r2) = (cth, b * c0);
            let det = a11 * a22 - a12 * a12;
            expected.extend([(a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det]);
        }
        for (w, e) in weights.iter().zip(&expected) {
            assert!((w - e).abs() < 1e-12, "{weights:?} vs {expected:?}");
        }
        // The datum's indicators are (1, 1) (0.7 ≤ 1); class 2's priors are
        // (0.5, 0.9), around the global cdf.
        let p = sim.probabilities(2, &plan, &[None; 5]).unwrap();
        for (k, (&m, prior)) in CDF.iter().zip([0.5, 0.9]).enumerate() {
            let (wh, ws) = (expected[2 * k], expected[2 * k + 1]);
            let want = wh + ws * prior + (1.0 - wh - ws) * m;
            assert!(
                (p[k] - want).abs() < 1e-12,
                "threshold {k}: {} vs {want}",
                p[k]
            );
        }
    }

    #[test]
    fn gridded_realizations_reproduce_data_and_plan_like_the_fused_loop() {
        // SI3 and SI10 with gridded secondary data, some missing, under both
        // search strategies.
        let g = plane(24);
        let hard = scattered_data(10, 24.0, false);
        let values: Vec<Option<f64>> = (0..g.len())
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                (i % 7 != 3).then(|| 2.0 * (t * 0.37).sin().abs())
            })
            .collect();
        let c = gridded_config(values, IndicatorKriging::Simple);
        let mut two_part = search(8, 6.0);
        two_part.conditioning = IndicatorConditioning::AssignToNodes {
            shared: OnSharedNode::KeepClosest,
            outside: OutsideGrid::Error,
        };
        for (name, s) in [("search", search(8, 6.0)), ("two-part", two_part)] {
            let sim = IndicatorSimulation::new(&c, &hard, &g, &s).unwrap();
            for seed in 0..2 {
                let planned = sim.realization(&mut uniforms(seed)).unwrap();
                assert!(
                    planned == sim.fused(&mut uniforms(seed)).unwrap(),
                    "{name}, seed {seed}"
                );
                for (node, h) in sim.held.iter().enumerate() {
                    if let Some(Holding::Hard(r)) = *h {
                        assert_eq!(planned.values[node], Some(hard[r].value()), "{name}");
                    }
                }
                assert!(planned.values.iter().all(Option::is_some), "{name}");
            }
        }
    }

    fn priors(nodes: usize) -> PriorMeans {
        // Node i's priors: (0.1 + 0.1 i, 0.6 + 0.05 i).
        let values: Vec<Option<f64>> = (0..nodes)
            .flat_map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                [Some(0.1f64.mul_add(t, 0.1)), Some(0.05f64.mul_add(t, 0.6))]
            })
            .collect();
        PriorMeans::new(2, &values).unwrap()
    }

    /// A valid cdf at every node, varying along the path of node indices.
    fn smooth_priors(nodes: usize) -> PriorMeans {
        let values: Vec<Option<f64>> = (0..nodes)
            .flat_map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                let a = 0.3f64.mul_add((t * 0.11).sin(), 0.4);
                [Some(a), Some(a + 0.25)]
            })
            .collect();
        PriorMeans::new(2, &values).unwrap()
    }

    #[test]
    fn prior_means_krige_around_the_targets_prior() {
        // SI9 under `sisim_lm`: p_k = w·I + (1 − w)·m_k(target), the
        // datum's residual taken from the target's prior (F-038).
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::SimpleWithPrior(priors(5)),
            SisimPolicies::default(),
        );
        let g = line(5);
        let data = [at(1.3, 2.0)];
        let sim = IndicatorSimulation::new(&c, &data, &g, &search(4, 0.5)).unwrap();
        let plan = sim.plan_hard(3, |_| false).unwrap();
        let NodePlan::Kriged { weights, .. } = &plan else {
            panic!("kriged expected");
        };
        let model = cov(Kind::Exponential, 4.0);
        let w =
            model.covariance(Point3::new(3.0, 0.0, 0.0), Point3::new(1.3, 0.0, 0.0)) / model.sill();
        assert!((weights[0] - w).abs() < 1e-12 && (weights[1] - w).abs() < 1e-12);
        let p = sim.probabilities(3, &plan, &[None; 5]).unwrap();
        // The datum 2.0: indicators (0, 1); node 3's priors (0.4, 0.75).
        let expected = [(1.0 - w) * 0.4, (1.0 - w).mul_add(0.75, w)];
        for (got, want) in p.iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{p:?} vs {want}");
        }
    }

    #[test]
    fn prior_means_are_drawn_from_where_nothing_is_found() {
        // SI21 and D-082: nothing found draws the node's priors, not the
        // global cdf; an empty SK system gives them too; a categorical
        // prior is normalised.
        let g = line(5);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::SimpleWithPrior(priors(5)),
            SisimPolicies::default(),
        );
        let sim = IndicatorSimulation::new(&c, &[], &g, &search(4, 0.5)).unwrap();
        // Node 3's priors (0.4, 0.75) differ from the global cdf (0.3, 0.7);
        // node 2's equal it, so they would not tell the two apart.
        let plan = sim.plan_hard(3, |_| false).unwrap();
        assert_eq!(plan, NodePlan::Global);
        let p = sim.probabilities(3, &plan, &[None; 5]).unwrap();
        assert!(
            (p[0] - 0.4).abs() < 1e-15 && (p[1] - 0.75).abs() < 1e-15,
            "{p:?}"
        );
        let held = [at(1.0, 2.0)];
        let one = IndicatorSimulation::new(&c, &held, &g, &search(1, 0.5)).unwrap();
        let empty = one.plan_hard(4, |_| false).unwrap();
        assert_eq!(
            one.probabilities(4, &empty, &[None; 5]).unwrap(),
            priors(5).at(4).unwrap(),
            "the held datum leaves an empty SK system: the target's priors"
        );
        let pdf = Variable::categorical(vec![0.0, 1.0], vec![0.4, 0.6]).unwrap();
        let values = [Some(0.3), Some(0.700_000_5)];
        let cat = config(
            pdf,
            full(2),
            IndicatorKriging::SimpleWithPrior(PriorMeans::new(2, &values).unwrap()),
            SisimPolicies::default(),
        );
        let single = line(1);
        let one_node = IndicatorSimulation::new(&cat, &[], &single, &search(4, 0.5)).unwrap();
        let pdf_drawn = one_node
            .probabilities(0, &NodePlan::Global, &[None])
            .unwrap();
        assert!(
            (pdf_drawn.iter().sum::<f64>() - 1.0).abs() < 1e-15,
            "{pdf_drawn:?}"
        );
    }

    #[test]
    fn prior_mean_realizations_plan_like_the_fused_loop() {
        // SI3 and SI10 under `sisim_lm`, both search strategies.
        let g = plane(24);
        let hard = scattered_data(10, 24.0, false);
        let c = config(
            continuous(),
            full(2),
            IndicatorKriging::SimpleWithPrior(smooth_priors(g.len())),
            SisimPolicies::default(),
        );
        let mut two_part = search(8, 6.0);
        two_part.conditioning = IndicatorConditioning::AssignToNodes {
            shared: OnSharedNode::KeepClosest,
            outside: OutsideGrid::Error,
        };
        for (name, s) in [("search", search(8, 6.0)), ("two-part", two_part)] {
            let sim = IndicatorSimulation::new(&c, &hard, &g, &s).unwrap();
            for seed in 0..2 {
                let planned = sim.realization(&mut uniforms(seed)).unwrap();
                assert!(
                    planned == sim.fused(&mut uniforms(seed)).unwrap(),
                    "{name}, seed {seed}"
                );
                for (node, h) in sim.held.iter().enumerate() {
                    if let Some(Holding::Hard(r)) = *h {
                        assert_eq!(planned.values[node], Some(hard[r].value()), "{name}");
                    }
                }
            }
        }
    }

    // --- Step 8: point soft data and Markov–Bayes --------------------------

    fn soft_config(
        soft: SoftData,
        kriging: IndicatorKriging,
        policies: SisimPolicies,
    ) -> IndicatorConfig {
        IndicatorConfig::new(
            continuous(),
            full(2),
            kriging,
            Secondary::Soft(soft),
            policies,
        )
        .unwrap()
    }

    fn soft_at(xs: &[f64], probabilities: &[[Option<f64>; 2]], b: Option<Vec<f64>>) -> SoftData {
        SoftData::new(
            xs.iter().map(|&x| Point3::new(x, 0.0, 0.0)).collect(),
            2,
            probabilities.iter().flatten().copied().collect(),
            b,
        )
        .unwrap()
    }

    #[test]
    fn soft_nodes_without_markov_bayes_are_drawn_per_realization() {
        // SI16: a soft datum held by node 2, nothing else in reach. Over 400
        // realizations its value is at or below each threshold with the
        // soft cdf's probability (0.4, 0.9), within 5σ.
        let soft = soft_at(&[2.0], &[[Some(0.4), Some(0.9)]], None);
        let c = soft_config(
            soft.clone(),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let g = line(5);
        let sim = IndicatorSimulation::new(&c, &[], &g, &search(4, 0.5)).unwrap();
        assert_eq!(
            sim.plan(2, |_| false, |_| true).unwrap(),
            Planned::Node(NodePlan::SoftHeld(0))
        );
        let n = 400;
        let values: Vec<f64> = (0..n)
            .map(|seed| sim.realization(&mut uniforms(seed)).unwrap().values[2].unwrap())
            .collect();
        for (&t, f) in THRESHOLDS.iter().zip([0.4, 0.9]) {
            let below = values.iter().filter(|&&v| v <= t).count();
            let p = f64::from(u32::try_from(below).unwrap()) / 400.0;
            let sd = (f * (1.0 - f) / 400.0_f64).sqrt();
            assert!((p - f).abs() < 5.0 * sd, "threshold {t}: {p} vs {f}");
        }
        // Once per run (GSLIB): the same value in every realization, and it
        // must be drawn first.
        let once = SisimPolicies {
            soft_draw: SoftDraw::OncePerRun,
            ..SisimPolicies::default()
        };
        let once_config = soft_config(soft, IndicatorKriging::Simple, once);
        let undrawn = IndicatorSimulation::new(&once_config, &[], &g, &search(4, 0.5)).unwrap();
        assert!(
            undrawn.realization(&mut uniforms(1)).is_err(),
            "not drawn yet"
        );
        let drawn = undrawn.with_soft_uniforms(&mut uniforms(99)).unwrap();
        let first = drawn.realization(&mut uniforms(1)).unwrap().values[2];
        for seed in 2..10 {
            assert_eq!(
                drawn.realization(&mut uniforms(seed)).unwrap().values[2],
                first
            );
        }
        assert_eq!(
            drawn.realization(&mut uniforms(3)).unwrap(),
            drawn.fused(&mut uniforms(3)).unwrap()
        );
        let per_config = soft_config(
            soft_at(&[2.0], &[[Some(0.4), Some(0.9)]], None),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        let per = IndicatorSimulation::new(&per_config, &[], &g, &search(4, 0.5)).unwrap();
        assert!(
            per.with_soft_uniforms(&mut uniforms(1)).is_err(),
            "only under OncePerRun"
        );
    }

    #[test]
    fn soft_data_at_hard_data_are_errors_or_dropped() {
        // SI17.
        let soft = soft_at(
            &[1.3, 2.6],
            &[[Some(0.3), Some(0.8)], [Some(0.2), Some(0.7)]],
            None,
        );
        let hard = [at(1.3, 0.7)];
        let g = line(5);
        let c = soft_config(
            soft.clone(),
            IndicatorKriging::Simple,
            SisimPolicies::default(),
        );
        assert!(IndicatorSimulation::new(&c, &hard, &g, &search(4, 0.5)).is_err());
        let drop = SisimPolicies {
            soft_at_hard: SoftAtHard::Drop,
            ..SisimPolicies::default()
        };
        let dropping = soft_config(soft, IndicatorKriging::Simple, drop);
        let sim = IndicatorSimulation::new(&dropping, &hard, &g, &search(4, 0.5)).unwrap();
        // The kept soft datum (the second) is the combined index 1.
        let NodePlan::Kriged {
            neighbours,
            soft: flags,
            ..
        } = sim.plan_hard(2, |_| false).unwrap()
        else {
            panic!("kriged expected");
        };
        // Nearest first: the soft datum (0.6 away), then the hard one (0.7).
        assert_eq!(neighbours, [Neighbour::Datum(1), Neighbour::Datum(0)]);
        assert_eq!(flags, [true, false]);
    }

    #[test]
    fn a_missing_soft_value_leaves_only_its_thresholds_system() {
        // SI18: a hard datum and a soft datum missing at threshold 0, both
        // searched as data. Threshold 0's system holds the hard datum only.
        let soft = soft_at(&[2.6], &[[None, Some(0.7)]], None);
        let hard = [at(1.3, 0.7)];
        let c = soft_config(soft, IndicatorKriging::Simple, SisimPolicies::default());
        let g = line(5);
        let sim = IndicatorSimulation::new(&c, &hard, &g, &search(4, 0.5)).unwrap();
        let NodePlan::Kriged {
            neighbours,
            weights,
            ..
        } = sim.plan_hard(2, |_| false).unwrap()
        else {
            panic!("kriged expected");
        };
        // Nearest first: the soft datum (combined index 1), then the hard.
        assert_eq!(neighbours, [Neighbour::Datum(1), Neighbour::Datum(0)]);
        let model = cov(Kind::Exponential, 4.0);
        let p = |x: f64| Point3::new(x, 0.0, 0.0);
        let alone = model.covariance(p(2.0), p(1.3)) / model.sill();
        assert!(weights[0].abs() <= 0.0, "missing at threshold 0");
        assert!((weights[1] - alone).abs() < 1e-14, "{weights:?}");
        assert!(weights[2] > 0.0, "present at threshold 1: {weights:?}");
    }

    #[test]
    #[expect(
        clippy::suboptimal_flops,
        clippy::suspicious_operation_groupings,
        reason = "a hand-written reference formula: Cramer's rule for 2 × 2"
    )]
    fn markov_bayes_scales_the_soft_covariances() {
        // SI19: one hard datum at 1.3 and one soft datum at 2.6, target node
        // 2, B = 0.6 at both thresholds. SK system:
        // [C₀, B·C(h,s); B·C(h,s), B·C₀] w = [C(t,h), B·C(t,s)].
        let b = 0.6;
        let soft = soft_at(&[2.6], &[[Some(0.3), Some(0.8)]], Some(vec![b, b]));
        let hard = [at(1.3, 0.7)];
        let c = soft_config(soft, IndicatorKriging::Simple, SisimPolicies::default());
        let g = line(5);
        let sim = IndicatorSimulation::new(&c, &hard, &g, &search(4, 0.5)).unwrap();
        let NodePlan::Kriged { weights, .. } = sim.plan_hard(2, |_| false).unwrap() else {
            panic!("kriged expected");
        };
        let model = cov(Kind::Exponential, 4.0);
        let p = |x: f64| Point3::new(x, 0.0, 0.0);
        let c0 = model.sill();
        let chs = model.covariance(p(1.3), p(2.6));
        let (a11, a12, a22) = (c0, b * chs, b * c0);
        let (r1, r2) = (
            model.covariance(p(2.0), p(1.3)),
            b * model.covariance(p(2.0), p(2.6)),
        );
        let det = a11 * a22 - a12 * a12;
        let (w1, w2) = ((a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det);
        // Neighbours nearest first: the soft datum, then the hard one.
        assert!(
            (weights[1] - w1).abs() < 1e-12 && (weights[0] - w2).abs() < 1e-12,
            "{weights:?} vs hard {w1}, soft {w2}"
        );
        assert!((weights[3] - w1).abs() < 1e-12 && (weights[2] - w2).abs() < 1e-12);
    }

    #[test]
    fn a_soft_node_with_markov_bayes_uses_its_own_datum_first() {
        // F-044: node 2 holds a soft datum; under Markov-Bayes it is
        // simulated, its own soft datum first, counted as a soft node.
        let soft = soft_at(
            &[2.0, 3.0, 4.0],
            &[[Some(0.3), Some(0.8)]; 3],
            Some(vec![0.5, 0.5]),
        );
        let c = soft_config(soft, IndicatorKriging::Simple, SisimPolicies::default());
        let g = line(6);
        let mut limited = search(4, 3.0);
        limited.max_soft_nodes = 2;
        let sim = IndicatorSimulation::new(&c, &[], &g, &limited).unwrap();
        let held = |i: usize| (2..=4).contains(&i);
        let Planned::Node(NodePlan::Kriged {
            neighbours,
            soft: flags,
            ..
        }) = sim.plan(2, held, held).unwrap()
        else {
            panic!("kriged expected");
        };
        assert_eq!(neighbours[0], Neighbour::Node(2), "its own datum first");
        // max_soft_nodes = 2: itself and one other soft node.
        assert_eq!(flags.iter().filter(|&&s| s).count(), 2, "{neighbours:?}");
        // Without a soft node allowed, not even its own: the data search
        // still found the three held data before they were removed, so the
        // system is empty (SK: the prior mean), not "nothing found", as
        // GSLIB's `nclose` counts them.
        limited.max_soft_nodes = 0;
        let none_allowed = IndicatorSimulation::new(&c, &[], &g, &limited).unwrap();
        let Planned::Node(NodePlan::Kriged {
            neighbours: empty,
            offsets,
            ..
        }) = none_allowed.plan(2, held, held).unwrap()
        else {
            panic!("kriged expected");
        };
        assert!(empty.is_empty());
        assert_eq!(offsets, CDF);
    }

    #[test]
    fn soft_realizations_plan_like_the_fused_loop() {
        // SI3 with soft data: Markov-Bayes, and drawn soft nodes (per
        // realization and once per run), with both search strategies.
        let g = plane(24);
        let hard = scattered_data(10, 24.0, false);
        let probabilities: Vec<[Option<f64>; 2]> = (0..20)
            .map(|i| {
                let t = f64::from(i);
                let a = 0.2_f64.mul_add((t * 0.7).sin().abs(), 0.2);
                [
                    if i % 5 == 0 { None } else { Some(a) },
                    Some((a + 0.4).min(1.0)),
                ]
            })
            .collect();
        let locations: Vec<Point3> = (0..20)
            .map(|i| {
                let t = f64::from(i);
                Point3::new(
                    (t * 5.17).rem_euclid(23.0) + 0.5,
                    (t * 2.31).rem_euclid(23.0) + 0.5,
                    0.5,
                )
            })
            .collect();
        let soft = |b: Option<Vec<f64>>| {
            SoftData::new(
                locations.clone(),
                2,
                probabilities.iter().flatten().copied().collect(),
                b,
            )
            .unwrap()
        };
        let mut two_part = search(8, 6.0);
        two_part.conditioning = IndicatorConditioning::AssignToNodes {
            shared: OnSharedNode::KeepClosest,
            outside: OutsideGrid::Error,
        };
        let mut searching = search(8, 6.0);
        searching.max_soft_nodes = 2;
        let drop = SisimPolicies {
            soft_at_hard: SoftAtHard::Drop,
            ..SisimPolicies::default()
        };
        for (name, b, s) in [
            ("MB, search", Some(vec![0.6, 0.5]), &searching),
            ("MB, two-part", Some(vec![0.6, 0.5]), &two_part),
            ("drawn, two-part", None, &two_part),
        ] {
            let c = soft_config(soft(b), IndicatorKriging::Simple, drop);
            let sim = IndicatorSimulation::new(&c, &hard, &g, s).unwrap();
            for seed in 0..2 {
                let planned = sim.realization(&mut uniforms(seed)).unwrap();
                assert!(
                    planned == sim.fused(&mut uniforms(seed)).unwrap(),
                    "{name}, seed {seed}"
                );
            }
        }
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
            max_soft_nodes: 4,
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
            sim.plan_at(&sim.path(&mut uniforms(1)).unwrap(), 5)
                .is_err(),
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
