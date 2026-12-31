//! Sequential Gaussian simulation (GSLIB `sgsim`; `docs/spec/sgsim.md`,
//! D-083 to D-100) on a [`Grid`], in normal-score units.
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
//!    l. 941–943, the same at the unit sill `sgsim` expects, and selected by
//!    [`NothingFoundVariance::GslibUnit`]).
//!
//! Simple kriging is around 0, the normal-score mean (GSLIB's `gmean` for
//! `ktype = 0`). Ordinary kriging ([`GaussianKriging::Ordinary`]) is
//! GSLIB's rule: simple kriging below [`GSLIB_ORDINARY_MIN_NEIGHBOURS`]
//! neighbours, counted in each realization's [`GaussianReport`] (D-087).
//! With a locally varying mean ([`GaussianKriging::LocalMean`], D-088) the
//! residuals from each cell's mean are kriged. External drift
//! ([`GaussianKriging::ExternalDrift`], D-089, D-090) adds GSLIB's drift
//! row, dropped where the neighbours' drift is flat, which is counted too.
//! Collocated cokriging ([`GaussianKriging::Collocated`], D-091) adds the
//! node's secondary value, ranked into normal scores, under the Markov
//! model; realization k takes grid k when there is one per realization.
//!
//! With a transform ([`GaussianConfig::with_transform`], D-092) the data
//! and a local mean in the data's units are scored by it, the kernel works
//! in normal scores, and every node of a realization is back-transformed;
//! without one, the data are normal scores and so is the output (SG28).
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
//!
//! # The exact-stream mode (D-093, D-100)
//!
//! GSLIB's own realizations come from one ACORN stream across realizations
//! ([`GaussianSimulation::gslib_stream`]), GSLIB's arithmetic
//! ([`NormalArithmetic::Gslib`] for the configuration and its transform:
//! `gauinv` for the deviates and the table, `gcum` and `backtr` for the
//! back-transform) and GSLIB's policies ([`GaussianPolicies::gslib`]).
//! Where nothing is searched, the result equals GSLIB's bit for bit (SG34,
//! F-047). GSLIB's search orders, needed with neighbours, are steps 11–12
//! of the plan.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::num::NonZeroUsize;
use std::ops::Range;

use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result, check_lengths};
use crate::geometry::Point3;
use crate::kriging::{VarianceReport, checked_variance};
use crate::linalg::{Rank, gslib_ksol_singular, solve_general, solve_spd, symmetric_matrix};
use crate::model::CovarianceModel;
use crate::num::to_f64;
use crate::random::{Acorn, gslib_path_with};
use crate::sample::Sample;
use crate::search::{
    DataSearch, GslibSuperBlock, NodeSearch, OnSharedNode, OnTooFewData, OutsideGrid,
    SearchEllipsoid, SearchOrder, SuperBlock, TableExtent, assign_to_nodes,
};
use crate::simulation::sis::l1;
use crate::simulation::{CovarianceTable, GSLIB_AT_NODE, Grid, PLAN_CHUNK};
use crate::sort::gslib_sortem;
use crate::transform::{
    BackTransform, NormalArithmetic, ScoreTransform, Tail, standard_normal_quantile,
};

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
    /// How both searches rank equal and nearly equal candidates: GSLIB's
    /// order is the exact-stream mode's (D-102).
    pub order: SearchOrder,
}

/// The data search's blocks: exact ([`SuperBlock`]) or GSLIB's own.
#[derive(Debug)]
enum DataBlocks {
    Exact(SuperBlock),
    Gslib(GslibSuperBlock),
}

impl DataBlocks {
    /// The blocks `order` searches `data` with.
    fn new(
        order: SearchOrder,
        grid: &Grid,
        data: &[Sample],
        ellipsoid: &SearchEllipsoid,
    ) -> Result<Self> {
        Ok(match order {
            SearchOrder::Total => Self::Exact(SuperBlock::new(data)),
            SearchOrder::Gslib { super_blocks } => {
                Self::Gslib(GslibSuperBlock::new(grid, data, ellipsoid, super_blocks)?)
            }
        })
    }

    fn select(&self, search: &DataSearch, target: Point3) -> Result<Vec<usize>> {
        match self {
            Self::Exact(block) => search.select(block, target),
            Self::Gslib(block) => search.select_gslib(block, target),
        }
    }
}

/// The kriging that gives each node's conditional distribution.
#[derive(Debug, Clone, PartialEq)]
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
    /// Simple kriging of the residuals from a locally varying mean (GSLIB
    /// `ktype = 2`, D-088): a node's mean is
    /// `m(x₀) + Σ wᵢ (yᵢ − m(xᵢ))` with simple kriging's weights and
    /// variance, each `m` the mean of the cell holding the target, datum or
    /// node (`SGSIM.FOR` l. 1325–1343, 1529). With nothing found, or a
    /// singular system under [`GaussianSingular::GslibPrior`], the node is
    /// drawn around `m(x₀)`.
    LocalMean(LocalMean),
    /// Kriging with an external drift (GSLIB `ktype = 3`): OK's system plus
    /// a row of the neighbours' drift values, right-hand side the target's
    /// (`SGSIM.FOR` l. 1424–1454), so the weights sum to 1 and reproduce
    /// the target's drift. The drift is not transformed.
    ///
    /// The variance is the kriging variance of the system solved,
    /// `C(0) − Σ wᵢ Cᵢ₀ − μ₀ − μ₁·m(x₀)` (D-089); GSLIB omits both
    /// multipliers ([`DriftVariance::GslibOmitsMultipliers`]).
    ///
    /// **GSLIB's rules, kept by default (D-090):** where the neighbours'
    /// drift values span less than [`GSLIB_FLAT_DRIFT_SPAN`] (always so with
    /// one neighbour) the drift row is dropped and the node is solved by
    /// OK, and a node with no neighbours is drawn from N(0, C(0)); each
    /// realization counts these nodes ([`GaussianReport::without_drift`]).
    /// D-087's simple kriging below 4 neighbours does not apply, as GSLIB.
    ExternalDrift(ExternalDrift),
    /// Collocated cokriging with a secondary variable (GSLIB `ktype = 4`):
    /// SK with the neighbours plus the node's secondary score `s(x₀)` under
    /// the Markov model, cross-covariance `ρ·C(h)`, secondary variance 1,
    /// right-hand side `ρ` (`SGSIM.FOR` l. 1458–1472); the mean adds the
    /// secondary's weight times `s(x₀)` and the variance subtracts it times
    /// `ρ` (l. 1530–1534).
    ///
    /// With no neighbours the node is drawn from the one-equation system,
    /// N(ρ·s(x₀), C(0) − ρ²) (D-091); GSLIB ignores the secondary there
    /// ([`CollocatedNothingFound::GslibIgnoresSecondary`]).
    Collocated(Collocated),
}

/// Under [`GaussianKriging::ExternalDrift`], neighbours whose drift values
/// span less than this have their drift row dropped (D-090).
///
/// GSLIB's `EPSLON` (`SGSIM.FOR` l. 1453). GSLIB starts the drift's
/// minimum and maximum at ±999999 (l. 1438–1439), so it would keep the row
/// for equal drifts beyond them; the span here is the drift's own (D-097).
pub const GSLIB_FLAT_DRIFT_SPAN: f64 = 1e-20;

/// An external drift (GSLIB `ktype = 3`, D-090): one value per node, and
/// optionally one per datum.
///
/// The data's are GSLIB's secondary column; without them, each searched
/// datum takes its cell's. Under the two-part search the data are nodes,
/// with their node's drift.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalDrift {
    grid: Vec<f64>,
    data: Option<Vec<f64>>,
}

impl ExternalDrift {
    /// The drift at each node (x fastest) and, optionally, at each datum
    /// (in data order), `None` where a file had none.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] naming the node or row if a value is missing
    /// or not finite (D-060, D-090; GSLIB would read a missing code as a
    /// drift, and a datum's `−99` as "take the grid's").
    pub fn new(grid: &[Option<f64>], data: Option<&[Option<f64>]>) -> Result<Self> {
        let present = |what: &'static str, unit: &'static str, values: &[Option<f64>]| {
            values
                .iter()
                .enumerate()
                .map(|(i, v)| match v {
                    Some(d) if d.is_finite() => Ok(*d),
                    Some(d) => Err(Error::invalid(
                        what,
                        format!("{unit} {} has the value {d}", i + 1),
                    )),
                    None => Err(Error::invalid(
                        what,
                        format!("{unit} {} has no value", i + 1),
                    )),
                })
                .collect::<Result<Vec<f64>>>()
        };
        Ok(Self {
            grid: present("external drift", "node", grid)?,
            data: data.map(|d| present("data drift", "row", d)).transpose()?,
        })
    }

    /// The drift at each node.
    #[must_use]
    pub fn grid(&self) -> &[f64] {
        &self.grid
    }

    /// The drift at each datum, if given.
    #[must_use]
    pub fn data(&self) -> Option<&[f64]> {
        self.data.as_deref()
    }
}

/// External drift's variance (D-089).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DriftVariance {
    /// The kriging variance of the system solved:
    /// `C(0) − Σ wᵢ Cᵢ₀ − μ₀ − μ₁·m(x₀)`, or `− μ₀` alone where the drift
    /// row was dropped.
    #[default]
    Kriging,
    /// GSLIB's: `C(0) − Σ wᵢ Cᵢ₀`, no multiplier subtracted, with the drift
    /// row or without (`SGSIM.FOR` l. 1518–1526).
    GslibOmitsMultipliers,
}

/// A collocated secondary variable (GSLIB `ktype = 4`, D-091): one or more
/// grids, each turned into normal scores by rank, and the correlation `ρ`.
///
/// Each grid's scores are `Φ⁻¹` of the midpoint of its rank's interval with
/// equal weights, `Φ⁻¹((r − ½)/N)` at rank `r`, times `varred` (GSLIB's
/// variance reduction factor, `SGSIM.FOR` l. 609–627); a run of tied values
/// shares the midpoint of its combined interval (D-092). GSLIB's own
/// scores, distinct ones in `sortem`'s order, are the exact-stream mode's
/// ([`Collocated::with_arithmetic`]). One grid serves every realization;
/// with several, realization k takes grid k ([`Collocated::grid_for`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Collocated {
    /// Each grid's normal scores, times `varred`.
    scores: Vec<Vec<f64>>,
    correlation: f64,
    arithmetic: NormalArithmetic,
}

impl Collocated {
    /// The secondary grids (each one value per node, x fastest), the
    /// correlation `ρ` and `varred`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if there is no grid, a value is missing or not
    /// finite (naming the grid and node; D-060), `ρ` is not in `[−1, 1]`, or
    /// `varred` is not finite and positive (GSLIB checks neither).
    pub fn new(grids: &[Vec<Option<f64>>], correlation: f64, varred: f64) -> Result<Self> {
        Self::with_arithmetic(grids, correlation, varred, NormalArithmetic::Exact)
    }

    /// [`Collocated::new`] in `arithmetic`. Under [`NormalArithmetic::Gslib`]
    /// the scores are GSLIB's (`SGSIM.FOR` l. 609–627, D-102): the values
    /// sorted by GSLIB's `sortem`, the cumulative probability summed as
    /// `cp += 1/N`, and the score `gauinv((cp + old)/2)·varred`, so tied
    /// values get distinct scores in `sortem`'s order, as the exact-stream
    /// mode needs (D-093).
    ///
    /// # Errors
    /// As [`Collocated::new`].
    pub fn with_arithmetic(
        grids: &[Vec<Option<f64>>],
        correlation: f64,
        varred: f64,
        arithmetic: NormalArithmetic,
    ) -> Result<Self> {
        if grids.is_empty() {
            return Err(Error::invalid("secondary grids", "none given"));
        }
        if !(-1.0..=1.0).contains(&correlation) {
            return Err(Error::invalid(
                "correlation",
                format!("{correlation} is not in [-1, 1]"),
            ));
        }
        if !(varred.is_finite() && varred > 0.0) {
            return Err(Error::invalid(
                "variance reduction factor",
                format!("{varred} is not finite and positive"),
            ));
        }
        let scores = grids
            .iter()
            .enumerate()
            .map(|(g, grid)| {
                let values = grid
                    .iter()
                    .enumerate()
                    .map(|(i, v)| match v {
                        Some(x) if x.is_finite() => Ok(*x),
                        Some(x) => Err(Error::invalid(
                            "secondary grid",
                            format!("grid {}, node {} has the value {x}", g + 1, i + 1),
                        )),
                        None => Err(Error::invalid(
                            "secondary grid",
                            format!("grid {}, node {} has no value", g + 1, i + 1),
                        )),
                    })
                    .collect::<Result<Vec<f64>>>()?;
                match arithmetic {
                    NormalArithmetic::Exact => rank_scores(&values, varred),
                    NormalArithmetic::Gslib => gslib_rank_scores(&values, varred),
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            scores,
            correlation,
            arithmetic,
        })
    }

    /// The arithmetic of its scores.
    #[must_use]
    pub const fn arithmetic(&self) -> NormalArithmetic {
        self.arithmetic
    }

    /// The correlation `ρ`.
    #[must_use]
    pub const fn correlation(&self) -> f64 {
        self.correlation
    }

    /// Grid `grid`'s normal scores (times `varred`), if there is one.
    #[must_use]
    pub fn scores(&self, grid: usize) -> Option<&[f64]> {
        self.scores.get(grid).map(Vec::as_slice)
    }

    /// The grid realization `realization` (from 0) takes: the only one, or
    /// grid `realization`. A caller running `n` realizations can check them
    /// all at once with `n − 1`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if there are several grids but fewer than
    /// `realization + 1`, unless `policy` is [`OnTooFewGrids::ReuseLast`]
    /// (D-091).
    pub fn grid_for(&self, realization: usize, policy: OnTooFewGrids) -> Result<usize> {
        let count = self.scores.len();
        match (count, policy) {
            (1, _) => Ok(0),
            (_, _) if realization < count => Ok(realization),
            (_, OnTooFewGrids::ReuseLast) => Ok(count.saturating_sub(1)),
            (_, OnTooFewGrids::Error) => Err(Error::invalid(
                "secondary grids",
                format!(
                    "realization {} has no grid: {count} grids serve one realization each \
                     (one grid would serve every realization)",
                    realization + 1
                ),
            )),
        }
    }
}

/// Normal scores by rank with equal weights, times `varred` (D-091,
/// D-092): `Φ⁻¹` of the midpoint of each value's interval, a run of tied
/// values sharing the midpoint of its combined interval.
fn rank_scores(values: &[f64], varred: f64) -> Result<Vec<f64>> {
    let n = to_f64(values.len());
    let mut sorted: Vec<(f64, usize)> = values.iter().copied().zip(0..).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut scores = vec![0.0; values.len()];
    let mut below = 0;
    // Equal values, −0 and +0 included, form one run.
    for run in sorted.chunk_by(|a, b| a.0.partial_cmp(&b.0).is_some_and(Ordering::is_eq)) {
        let p = (to_f64(below) + to_f64(run.len()) / 2.0) / n;
        let score = standard_normal_quantile(p)? * varred;
        for &(_, i) in run {
            if let Some(slot) = scores.get_mut(i) {
                *slot = score;
            }
        }
        below += run.len();
    }
    Ok(scores)
}

/// GSLIB's scores by rank (`SGSIM.FOR` l. 615–625): sorted by `sortem`,
/// `cp += 1/N`, `gauinv((cp + old)/2)·varred`, distinct even for ties.
#[expect(
    clippy::manual_midpoint,
    reason = "reproduce GSLIB's arithmetic bit for bit"
)]
fn gslib_rank_scores(values: &[f64], varred: f64) -> Result<Vec<f64>> {
    let step = 1.0 / to_f64(values.len());
    let mut scores = vec![0.0; values.len()];
    let (mut cp, mut old) = (0.0, 0.0);
    for i in gslib_sortem(values)? {
        cp += step;
        let score = NormalArithmetic::Gslib.quantile((cp + old) / 2.0)? * varred;
        if let Some(slot) = scores.get_mut(i) {
            *slot = score;
        }
        old = cp;
    }
    Ok(scores)
}

/// Fewer secondary grids than realizations, but more than one (D-091).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnTooFewGrids {
    /// [`Error::InvalidInput`] naming the first realization without a grid.
    #[default]
    Error,
    /// The last grid serves every later realization. GSLIB keeps the last
    /// grid when its read finds no more (`SGSIM.FOR` l. 782–811), but under
    /// the reference build (gfortran 13.3.0) only for one realization: the
    /// next read stops the run at l. 790 (F-046). This policy goes on
    /// reusing the grid where GSLIB would stop.
    ReuseLast,
}

/// A node with no neighbours under collocated cokriging (D-091).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CollocatedNothingFound {
    /// The one-equation collocated system: N(ρ·s(x₀), C(0) − ρ²).
    #[default]
    Secondary,
    /// GSLIB's: simple kriging with no data, the secondary ignored
    /// (`SGSIM.FOR` l. 939–943): N(0, C(0)), GSLIB's N(0, 1) at the unit
    /// sill (D-096), or N(0, 1) under [`NothingFoundVariance::GslibUnit`].
    GslibIgnoresSecondary,
}

/// The variance a node with no neighbours is drawn with, under every
/// kriging type, where it is simple kriging with no data (D-096).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NothingFoundVariance {
    /// The model's sill C(0): simple kriging's variance with no data.
    #[default]
    Sill,
    /// GSLIB's 1, whatever the sill (`SGSIM.FOR` l. 941–943): the same at
    /// the unit sill `sgsim` expects.
    GslibUnit,
}

/// The units of a local-mean grid (D-088).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LocalMeanUnits {
    /// The data's units, as GSLIB (`SGSIM.FOR` l. 553–563): with a
    /// transform, each value is scored exactly as a datum is
    /// ([`ScoreTransform::score`], with its tie and outside policies);
    /// without one, it is used as is.
    #[default]
    Data,
    /// Normal scores, used as is whatever the transform. (A normal-score
    /// map of a mean is not the mean of the scores.)
    NormalScores,
}

/// A locally varying mean: one value per node, x fastest (GSLIB `ktype =
/// 2`, D-088).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalMean {
    values: Vec<f64>,
    units: LocalMeanUnits,
}

impl LocalMean {
    /// One value per node, x fastest, `None` where the file had none.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] naming the node if a value is missing or not
    /// finite: GSLIB has no rule for a missing mean and would use the
    /// missing code as one (D-060, D-088).
    pub fn new(values: &[Option<f64>], units: LocalMeanUnits) -> Result<Self> {
        let values = values
            .iter()
            .enumerate()
            .map(|(node, v)| match v {
                Some(m) if m.is_finite() => Ok(*m),
                Some(m) => Err(Error::invalid(
                    "local mean",
                    format!("node {} has the value {m}", node + 1),
                )),
                None => Err(Error::invalid(
                    "local mean",
                    format!("node {} has no value", node + 1),
                )),
            })
            .collect::<Result<_>>()?;
        Ok(Self { values, units })
    }

    /// The value at each node.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The units.
    #[must_use]
    pub const fn units(&self) -> LocalMeanUnits {
        self.units
    }
}

/// `sgsim`'s normal-score transform, both ways (D-092).
///
/// The data, and a local mean in the data's units, are scored by its
/// [`ScoreTransform`]; every node of a realization is back-transformed by
/// the same table with the given tails, which clamp to their bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianTransform {
    scores: ScoreTransform,
    back: BackTransform,
}

impl GaussianTransform {
    /// The transform `scores`, back-transformed with these tails.
    ///
    /// # Errors
    /// As [`BackTransform::new`] for the tails.
    pub fn new(scores: ScoreTransform, lower: Tail, upper: Tail) -> Result<Self> {
        let back = BackTransform::new(scores.table().clone(), lower, upper)?;
        Ok(Self { scores, back })
    }

    /// The forward transform.
    #[must_use]
    pub const fn scores(&self) -> &ScoreTransform {
        &self.scores
    }

    /// The back-transform.
    #[must_use]
    pub const fn back(&self) -> &BackTransform {
        &self.back
    }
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
    /// Under [`SearchOrder::Gslib`] "later" is in `setsupr`'s order, as
    /// GSLIB has sorted its data by super block by then (D-102).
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
    /// A searched datum outside the grid, whose local mean is its cell's
    /// (D-088): [`OutsideGrid::ClampToEdge`] takes the nearest edge cell's,
    /// as GSLIB's `getindx` (`SGSIM.FOR` l. 581–586). The same for a datum
    /// taking its cell's external drift (l. 594–604).
    pub outside_grid: OutsideGrid,
    /// External drift's variance (D-089).
    pub drift_variance: DriftVariance,
    /// Fewer collocated secondary grids than realizations, but more than
    /// one (D-091).
    pub too_few_grids: OnTooFewGrids,
    /// A node with no neighbours under collocated cokriging (D-091).
    pub collocated_nothing_found: CollocatedNothingFound,
    /// The variance of a node with no neighbours (D-096).
    pub nothing_found_variance: NothingFoundVariance,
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
            outside_grid: OutsideGrid::ClampToEdge,
            drift_variance: DriftVariance::GslibOmitsMultipliers,
            too_few_grids: OnTooFewGrids::ReuseLast,
            collocated_nothing_found: CollocatedNothingFound::GslibIgnoresSecondary,
            nothing_found_variance: NothingFoundVariance::GslibUnit,
        }
    }
}

/// What a Gaussian simulation computes: the normal-score covariance, the
/// kriging, the policies, and the transform if any.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianConfig {
    model: CovarianceModel,
    kriging: GaussianKriging,
    policies: GaussianPolicies,
    transform: Option<GaussianTransform>,
    arithmetic: NormalArithmetic,
}

impl GaussianConfig {
    /// A configuration without a transform: the data are normal scores and
    /// so is the output (SG28). The model should have a sill of 1, as the
    /// data are normal scores; another sill is allowed, as GSLIB allows it.
    /// A power structure cannot be given: it has no covariance (GSLIB
    /// stops, D-095).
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
            transform: None,
            arithmetic: NormalArithmetic::Exact,
        }
    }

    /// The same configuration with a transform: the data are in their own
    /// units, scored by it, and realizations are back-transformed (D-092).
    #[must_use]
    pub fn with_transform(mut self, transform: GaussianTransform) -> Self {
        self.transform = Some(transform);
        self
    }

    /// The same configuration with the deviates drawn in `arithmetic`
    /// (D-093): [`NormalArithmetic::Gslib`]'s `gauinv` takes uniforms in
    /// [0, 1), as GSLIB's `acorni` gives them. A transform must be built in
    /// the same arithmetic ([`ScoreTransform::with_arithmetic`]).
    #[must_use]
    pub const fn with_arithmetic(mut self, arithmetic: NormalArithmetic) -> Self {
        self.arithmetic = arithmetic;
        self
    }

    /// The normal-score covariance model.
    #[must_use]
    pub const fn model(&self) -> &CovarianceModel {
        &self.model
    }

    /// The kriging.
    #[must_use]
    pub const fn kriging(&self) -> &GaussianKriging {
        &self.kriging
    }

    /// The policies.
    #[must_use]
    pub const fn policies(&self) -> GaussianPolicies {
        self.policies
    }

    /// The transform, if any.
    #[must_use]
    pub const fn transform(&self) -> Option<&GaussianTransform> {
        self.transform.as_ref()
    }

    /// The arithmetic of the deviates (and of the transform).
    #[must_use]
    pub const fn arithmetic(&self) -> NormalArithmetic {
        self.arithmetic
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
/// N(`mean + Σ wᵢ (yᵢ − meansᵢ)`, `sd²`).
#[derive(Debug, Clone, PartialEq)]
struct NodePlan {
    neighbours: Vec<Neighbour>,
    weights: Vec<f64>,
    /// Each neighbour's local mean; empty without one.
    means: Vec<f64>,
    /// The target's mean: its local mean, else 0.
    mean: f64,
    sd: f64,
    /// Under ordinary kriging, solved by simple kriging (D-087).
    ordinary_as_simple: bool,
    /// Under external drift, solved without the drift row (D-090).
    without_drift: bool,
    /// Under collocated cokriging, the secondary's weight; 0 otherwise.
    secondary: f64,
}

/// One realization: a value per node, x fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianRealization {
    /// The simulated value or the datum held: back-transformed to the
    /// data's units with a transform, else in normal-score units; `None`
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
    /// included, which were solved by simple kriging; 0 otherwise.
    pub ordinary_as_simple: usize,
    /// Under [`GaussianKriging::ExternalDrift`], the simulated nodes solved
    /// without the drift row: those whose neighbours' drift is flat (by
    /// OK) and those with no neighbours; 0 otherwise.
    pub without_drift: usize,
}

impl GaussianReport {
    const fn count(&mut self, plan: &NodePlan) {
        if plan.ordinary_as_simple {
            self.ordinary_as_simple += 1;
        }
        if plan.without_drift {
            self.without_drift += 1;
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
    /// The data in normal scores: scored by the transform, if any.
    data: Cow<'a, [Sample]>,
    /// The local means in normal scores, if any.
    means: Option<Gridded>,
    /// The external drift, if any.
    drift: Option<Gridded>,
    grid: &'a Grid,
    search: Option<(DataSearch, DataBlocks)>,
    node_search: NodeSearch,
    table: CovarianceTable,
    multiple_grid: Option<usize>,
    /// The datum's value each node holds, if any.
    fixed: Vec<Option<FixedNode>>,
    /// Nodes left unestimated under [`OnTooFewData::Unestimated`]: a fact
    /// of the data's geometry, the same in every realization.
    skipped: Vec<bool>,
}

/// The rows bordering a node's covariance matrix.
struct Rows<'d> {
    /// OK's unbias row (D-087; under external drift too).
    unbiased: bool,
    /// The external-drift row, with the neighbours' drift (D-090).
    drift: Option<&'d [f64]>,
    /// The collocated secondary, with `ρ` (D-091).
    collocated: Option<f64>,
}

/// A gridded variable at the nodes and the searched data: a local mean in
/// normal scores (D-088) or an external drift (D-090).
#[derive(Debug)]
struct Gridded {
    /// Each node's.
    nodes: Vec<f64>,
    /// Each searched datum's (empty without the data search).
    data: Vec<f64>,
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
    /// Prepare a simulation of `grid` conditioned on `data` (in their own
    /// units, scored by the configuration's transform; normal scores
    /// without one): score the data and the local mean, fix data at nodes
    /// (D-085), and build the node search and the covariance table.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for a datum or a local mean (data units) the
    /// transform cannot score (D-092), naming its row or node; a searched
    /// datum outside the grid with a local mean under
    /// [`OutsideGrid::Error`] (D-088); two data at one node under
    /// [`OnTwoDataAtNode::Error`], or data breaking the two-part search's
    /// policies; [`Error::LengthMismatch`] for a local mean, a drift or a
    /// secondary grid without one value per node, or a data drift without
    /// one per datum;
    /// a searched datum outside the grid taking its cell's drift under
    /// [`OutsideGrid::Error`]; the node search's and the table's errors;
    /// under [`SearchOrder::Gslib`], a search ellipsoid without a finite
    /// radius or a super-block grid with no block along an axis;
    /// [`Error::InvalidInput`] for a transform or collocated secondary
    /// scored in another [`NormalArithmetic`] than the configuration's.
    pub fn new(
        config: &'a GaussianConfig,
        data: &'a [Sample],
        grid: &'a Grid,
        search: &GaussianSearch,
    ) -> Result<Self> {
        check_arithmetic(config)?;
        let data: Cow<'a, [Sample]> = match config.transform() {
            None => Cow::Borrowed(data),
            Some(t) => Cow::Owned(score_data(data, t.scores())?),
        };
        let searched = matches!(search.conditioning, GaussianConditioning::Search(_));
        let means = match config.kriging() {
            GaussianKriging::LocalMean(local) => Some(local_means(
                local,
                config.transform(),
                grid,
                if searched { &data } else { &[] },
                config.policies().outside_grid,
            )?),
            GaussianKriging::Simple
            | GaussianKriging::Ordinary
            | GaussianKriging::ExternalDrift(_)
            | GaussianKriging::Collocated(_) => None,
        };
        let drift = match config.kriging() {
            GaussianKriging::ExternalDrift(drift) => Some(external_drift(
                drift,
                grid,
                &data,
                searched,
                config.policies().outside_grid,
            )?),
            GaussianKriging::Simple
            | GaussianKriging::Ordinary
            | GaussianKriging::LocalMean(_)
            | GaussianKriging::Collocated(_) => None,
        };
        if let GaussianKriging::Collocated(secondary) = config.kriging() {
            for scores in &secondary.scores {
                check_lengths("secondary grid and grid nodes", grid.len(), scores.len())?;
            }
        }
        let model = config.model();
        let node_search = match search.order {
            SearchOrder::Total => NodeSearch::new,
            SearchOrder::Gslib { .. } => NodeSearch::gslib,
        }(
            grid,
            &search.nodes,
            model,
            search.max_nodes,
            search.node_octants,
            search.extent,
        )?;
        let table = CovarianceTable::covering(grid, std::slice::from_ref(model), &node_search)?;
        let (fixed, data_search) =
            conditioning(search, &data, grid, config.policies().two_data_at_node)?;
        let skipped = match &data_search {
            Some((s, block)) if config.policies().too_few_data == OnTooFewData::Unestimated => {
                fixed
                    .iter()
                    .enumerate()
                    .map(|(node, f)| {
                        f.is_none()
                            && matches!(
                                block.select(s, grid.node(node)),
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
            means,
            drift,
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
    ///
    /// # Errors
    /// As [`gslib_path_with`]: a NaN draw.
    pub fn path(&self, uniform: &mut impl FnMut() -> f64) -> Result<GaussianPath> {
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid)?;
        let mut rank = vec![0; order.len()];
        for (position, &node) in order.iter().enumerate() {
            if let Some(r) = rank.get_mut(node) {
                *r = position;
            }
        }
        Ok(GaussianPath { order, rank })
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
    /// strictly between 0 and 1; [`Error::InvalidInput`] if realization
    /// `realization` has no secondary grid ([`Collocated::grid_for`]).
    pub fn realization(
        &self,
        realization: usize,
        uniform: &mut impl FnMut() -> f64,
    ) -> Result<GaussianRealization> {
        self.realization_with(realization, uniform, |path, positions| {
            positions.map(|p| self.plan_at(path, p)).collect()
        })
    }

    /// GSLIB's run of realizations 0, 1, … in order, from one ACORN stream
    /// seeded as GSLIB seeds it ([`Acorn::gslib`]): each realization
    /// continues the stream where the previous one ended (D-093, SG30), so
    /// realization k depends on every earlier one and they cannot run in
    /// parallel. Take as many as needed: the iterator does not end by itself.
    ///
    /// The stream alone does not make GSLIB's run: the exact-stream mode
    /// also takes [`NormalArithmetic::Gslib`] for the configuration and its
    /// transform ([`GaussianConfig::with_arithmetic`],
    /// [`ScoreTransform::with_arithmetic`]) and GSLIB's policies
    /// ([`GaussianPolicies::gslib`], [`crate::transform::ScorePolicies::gslib`]).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] unless `0 < seed < 2³⁰` ([`Acorn::new`]).
    /// Each item is [`GaussianSimulation::realization`]'s result; after an
    /// error the iterator yields nothing more, as the stream's position is
    /// then no longer GSLIB's.
    pub fn gslib_stream(&self, seed: u64) -> Result<GslibRealizations<'_, 'a>> {
        Ok(GslibRealizations {
            simulation: self,
            acorn: Acorn::gslib(seed)?,
            next: 0,
            failed: false,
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
        realization: usize,
        uniform: &mut impl FnMut() -> f64,
        mut plan_chunk: P,
    ) -> Result<GaussianRealization>
    where
        P: FnMut(&GaussianPath, Range<usize>) -> Vec<Result<GaussianPlan>>,
    {
        let secondary = self.secondary(realization)?;
        let path = self.path(uniform)?;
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
                let value = self.value(node, &plan, &values, secondary, uniform())?;
                if let Some(slot) = values.get_mut(node) {
                    *slot = Some(value);
                }
                report.count(&plan);
            }
            start = positions.end;
        }
        Ok(self.finish(values, report))
    }

    /// The fused loop: each node planned from the current state and drawn
    /// at once. The reference the planned realization is checked against
    /// (SG38).
    #[cfg(test)]
    fn fused(
        &self,
        realization: usize,
        uniform: &mut impl FnMut() -> f64,
    ) -> Result<GaussianRealization> {
        let secondary = self.secondary(realization)?;
        let order = gslib_path_with(uniform, self.grid, self.multiple_grid)?;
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
            let value = self.value(node, &plan, &values, secondary, uniform())?;
            if let Some(slot) = values.get_mut(node) {
                *slot = Some(value);
            }
            if let Some(flag) = informed.get_mut(node) {
                *flag = true;
            }
            report.count(&plan);
        }
        Ok(self.finish(values, report))
    }

    /// The realization: back-transformed with a transform (D-092; GSLIB
    /// back-transforms every node, data included, `SGSIM.FOR`
    /// l. 1007–1012).
    fn finish(&self, values: Vec<Option<f64>>, report: GaussianReport) -> GaussianRealization {
        let values = match self.config.transform() {
            None => values,
            Some(t) => values
                .into_iter()
                .map(|v| v.map(|y| t.back().apply(y)))
                .collect(),
        };
        GaussianRealization { values, report }
    }

    /// Realization `realization`'s secondary scores under collocated
    /// cokriging; `None` otherwise.
    fn secondary(&self, realization: usize) -> Result<Option<&[f64]>> {
        let GaussianKriging::Collocated(secondary) = self.config.kriging() else {
            return Ok(None);
        };
        let grid = secondary.grid_for(realization, self.config.policies().too_few_grids)?;
        Ok(secondary.scores(grid))
    }

    /// The local mean of `node`, in normal scores; 0 without one.
    fn mean_at(&self, node: usize) -> f64 {
        self.means
            .as_ref()
            .and_then(|m| m.nodes.get(node))
            .copied()
            .unwrap_or(0.0)
    }

    /// Each neighbour's value of a gridded variable; empty without one.
    fn at_neighbours(gridded: Option<&Gridded>, neighbours: &[Neighbour]) -> Vec<f64> {
        let Some(values) = gridded else {
            return Vec::new();
        };
        neighbours
            .iter()
            .map(|nb| {
                match *nb {
                    Neighbour::Datum(d) => values.data.get(d),
                    Neighbour::Node(i) => values.nodes.get(i),
                }
                .copied()
                .unwrap_or(0.0)
            })
            .collect()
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
                .resolve(block.select(search, target))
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
        let collocated = matches!(self.config.kriging(), GaussianKriging::Collocated(_));
        if neighbours.is_empty()
            && !(collocated
                && self.config.policies().collocated_nothing_found
                    == CollocatedNothingFound::Secondary)
        {
            // Simple kriging with no data (D-086), under OK (D-087),
            // external drift (D-090) and GSLIB's collocated cokriging
            // (D-091) too, around the local mean if any (D-088). Collocated
            // cokriging's own is its one-equation system, below.
            let sd = match self.config.policies().nothing_found_variance {
                NothingFoundVariance::Sill => self.config.model().sill().max(0.0).sqrt(),
                NothingFoundVariance::GslibUnit => 1.0,
            };
            return Ok(Planned::Node(NodePlan {
                neighbours,
                weights: Vec::new(),
                means: Vec::new(),
                mean: self.mean_at(node),
                sd,
                ordinary_as_simple: matches!(self.config.kriging(), GaussianKriging::Ordinary),
                without_drift: matches!(self.config.kriging(), GaussianKriging::ExternalDrift(_)),
                secondary: 0.0,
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
    /// Borders a node's covariance matrix and right-hand side with the rows
    /// `rows` asks for: OK's unbias row, the external-drift row, the
    /// collocated secondary, in that order.
    ///
    /// GSLIB's constraint rows are scaled here, as `kt3d`'s, which keeps the
    /// rank test unit-free and changes no weight: the unbias row to the sill,
    /// the drift row to the sill over its largest |value|. The legacy policy
    /// keeps GSLIB's unscaled rows, for its pivot test. The variance is the
    /// same either way: each multiplier's term is `x[k]·rhs[k]`.
    fn border(
        &self,
        node: usize,
        mut matrix: DMatrix<f64>,
        rhs: &mut Vec<f64>,
        rows: &Rows<'_>,
        legacy: bool,
    ) -> DMatrix<f64> {
        let c0 = self.config.model().sill();
        let border = if legacy || !(c0.is_finite() && c0 > 0.0) {
            1.0
        } else {
            c0
        };
        if rows.unbiased {
            // GSLIB's unbias row and column of 1s (l. 1424–1432).
            let n = matrix.nrows();
            matrix = matrix.resize(n + 1, n + 1, border);
            if let Some(corner) = matrix.get_mut((n, n)) {
                *corner = 0.0;
            }
            rhs.push(border);
        }
        if let Some(drifts) = rows.drift {
            let target_drift = self
                .drift
                .as_ref()
                .and_then(|g| g.nodes.get(node))
                .copied()
                .unwrap_or(0.0);
            let scale = if legacy { None } else { Some(border) };
            matrix = add_drift_row(matrix, rhs, drifts, target_drift, scale);
        }
        if let Some(rho) = rows.collocated {
            matrix = add_secondary_row(matrix, rhs, rho);
        }
        matrix
    }

    /// Which constraint rows a node's system has, given its number of
    /// neighbours and their drift values: the unbias row under OK with at
    /// least [`GSLIB_ORDINARY_MIN_NEIGHBOURS`] (D-087) and always under
    /// external drift; the drift row under external drift where the drift
    /// values span at least [`GSLIB_FLAT_DRIFT_SPAN`] (D-090).
    fn constraints(&self, n: usize, drifts: &[f64]) -> (bool, bool) {
        // The values are finite (`ExternalDrift::new`), so the span is not
        // NaN; with one value it is 0, so one neighbour is always flat.
        let span = drifts.iter().fold(f64::NEG_INFINITY, |m, &d| m.max(d))
            - drifts.iter().fold(f64::INFINITY, |m, &d| m.min(d));
        match self.config.kriging() {
            GaussianKriging::Ordinary => (n >= GSLIB_ORDINARY_MIN_NEIGHBOURS, false),
            GaussianKriging::ExternalDrift(_) => (true, span >= GSLIB_FLAT_DRIFT_SPAN),
            GaussianKriging::Simple
            | GaussianKriging::LocalMean(_)
            | GaussianKriging::Collocated(_) => (false, false),
        }
    }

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
        let n = neighbours.len();
        let kriging = self.config.kriging();
        let drifts = Self::at_neighbours(self.drift.as_ref(), &neighbours);
        let (unbiased, with_drift) = self.constraints(n, &drifts);
        let ordinary_as_simple = matches!(kriging, GaussianKriging::Ordinary) && !unbiased;
        let is_drift = matches!(kriging, GaussianKriging::ExternalDrift(_));
        let without_drift = is_drift && !with_drift;
        // D-088: the residuals from the local means, if any.
        let mean = self.mean_at(node);
        let collocated = match kriging {
            GaussianKriging::Collocated(c) => Some(c.correlation),
            GaussianKriging::Simple
            | GaussianKriging::Ordinary
            | GaussianKriging::LocalMean(_)
            | GaussianKriging::ExternalDrift(_) => None,
        };
        let system = match (unbiased, with_drift, collocated) {
            (_, true, _) => "external drift Gaussian",
            (true, false, _) => "ordinary Gaussian",
            (false, false, Some(_)) => "collocated Gaussian",
            (false, false, None) => "simple Gaussian",
        };
        let rows = Rows {
            unbiased,
            drift: with_drift.then_some(drifts.as_slice()),
            collocated,
        };
        matrix = self.border(node, matrix, &mut rhs, &rows, legacy);
        // GSLIB solves one equation as `r/a`, untested (l. 1491).
        if legacy && matrix.nrows() > 1 && gslib_ksol_singular(matrix.clone()) {
            return Ok(NodePlan {
                neighbours: Vec::new(),
                weights: Vec::new(),
                means: Vec::new(),
                mean,
                sd: 1.0,
                ordinary_as_simple,
                without_drift,
                secondary: 0.0,
            });
        }
        let rank = if legacy { Rank::Report } else { Rank::Enforce };
        let b = DVector::from_column_slice(&rhs);
        let solved = if unbiased {
            solve_general(matrix, &b, system, rank)?
        } else {
            solve_spd(matrix, &b, system, rank)?
        };
        // GSLIB's `cstdev = cbb − Σ s(i)·rr(i)`, in neighbour order, then
        // `− s(na+1)` under OK (l. 1517–1527); and here each multiplier
        // under external drift (D-089), unless GSLIB's variance is asked.
        let terms = if is_drift && policies.drift_variance == DriftVariance::GslibOmitsMultipliers {
            n
        } else {
            rhs.len()
        };
        let variance = solved
            .x
            .iter()
            .zip(&rhs)
            .take(terms)
            .fold(c0, |v, (w, r)| (-w).mul_add(*r, v));
        let weights: Vec<f64> = solved.x.iter().take(n).copied().collect();
        let secondary = match collocated {
            Some(_) => solved.x.get(n).copied().unwrap_or(0.0),
            None => 0.0,
        };
        Ok(NodePlan {
            means: Self::at_neighbours(self.means.as_ref(), &neighbours),
            neighbours,
            weights,
            mean,
            sd: standard_deviation(variance, solved.cond, c0, target, system, policies.variance)?,
            ordinary_as_simple,
            without_drift,
            secondary,
        })
    }

    /// The value of a simulated node from its plan, the current values and
    /// its uniform `u`: `mean + Σ wᵢ (yᵢ − meansᵢ) + σ·Φ⁻¹(u)`, summed as
    /// GSLIB's `cmean` (`SGSIM.FOR` l. 1520–1529).
    fn value(
        &self,
        node: usize,
        plan: &NodePlan,
        values: &[Option<f64>],
        secondary: Option<&[f64]>,
        u: f64,
    ) -> Result<f64> {
        let wrap = at_node(node, self.grid.node(node));
        let deviate = self.config.arithmetic().quantile(u).map_err(wrap)?;
        let mut estimate = 0.0;
        for (k, (&nb, &w)) in plan.neighbours.iter().zip(&plan.weights).enumerate() {
            let y = match nb {
                Neighbour::Datum(d) => self.data.get(d).map(Sample::value),
                Neighbour::Node(i) => values.get(i).copied().flatten(),
            }
            .ok_or_else(|| {
                Error::invalid("neighbour", format!("{nb:?} of node {node} has no value"))
            })?;
            // `y − 0` is `y` exactly: without a local mean, the sum is SK's.
            let residual = y - plan.means.get(k).copied().unwrap_or(0.0);
            estimate = w.mul_add(residual, estimate);
        }
        // GSLIB's `cmean + s(na+1)·lvm` (l. 1532). The sum starts at +0 and
        // so is never −0: adding a secondary term `0·0` or a mean of 0 leaves
        // it exactly as it was.
        let s = secondary.and_then(|g| g.get(node)).copied().unwrap_or(0.0);
        estimate = plan.secondary.mul_add(s, estimate);
        Ok(plan.sd.mul_add(deviate, estimate + plan.mean))
    }
}

/// GSLIB's realizations in order from one ACORN stream
/// ([`GaussianSimulation::gslib_stream`]).
#[derive(Debug)]
pub struct GslibRealizations<'s, 'a> {
    simulation: &'s GaussianSimulation<'a>,
    acorn: Acorn,
    /// The next realization's index.
    next: usize,
    /// Whether a realization failed: nothing more is yielded.
    failed: bool,
}

impl Iterator for GslibRealizations<'_, '_> {
    type Item = Result<GaussianRealization>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let acorn = &mut self.acorn;
        let result = self
            .simulation
            .realization(self.next, &mut || acorn.next_acorni());
        self.failed = result.is_err();
        self.next = self.next.saturating_add(1);
        Some(result)
    }
}

/// A transform in the configuration's arithmetic (D-100): one table and its
/// back-transform, and the deviates, in GSLIB's or in neither.
fn check_arithmetic(config: &GaussianConfig) -> Result<()> {
    let deviates = config.arithmetic();
    if let Some(table) = config.transform().map(|t| t.scores().table().arithmetic())
        && table != deviates
    {
        return Err(Error::invalid(
            "transform",
            format!("built in {table:?} arithmetic, but the deviates are drawn in {deviates:?}"),
        ));
    }
    if let GaussianKriging::Collocated(secondary) = config.kriging()
        && secondary.arithmetic() != deviates
    {
        return Err(Error::invalid(
            "secondary grids",
            format!(
                "scored in {:?} arithmetic, but the deviates are drawn in {deviates:?}",
                secondary.arithmetic()
            ),
        ));
    }
    Ok(())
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

/// The data's normal scores (D-092), naming a row the transform cannot
/// score.
fn score_data(data: &[Sample], scores: &ScoreTransform) -> Result<Vec<Sample>> {
    data.iter()
        .enumerate()
        .map(|(row, d)| {
            scores
                .score(d.value())
                .and_then(|y| Sample::new(d.location(), y))
                .map_err(|e| Error::invalid("conditioning data", format!("row {}: {e}", row + 1)))
        })
        .collect()
}

/// Borders a kriging system with GSLIB's external-drift row and column:
/// the neighbours' drift values, 0 against the unbias row and on the
/// diagonal, right-hand side the target's drift (`SGSIM.FOR` l. 1437–1452).
/// With `scale`, the row is multiplied by `scale / max |drift|`, which
/// changes no weight; GSLIB's is unscaled.
fn add_drift_row(
    matrix: DMatrix<f64>,
    rhs: &mut Vec<f64>,
    drifts: &[f64],
    target: f64,
    scale: Option<f64>,
) -> DMatrix<f64> {
    let largest = drifts.iter().fold(0.0, |m: f64, d| m.max(d.abs()));
    let factor = match scale {
        Some(s) if largest.is_finite() && largest > 0.0 => s / largest,
        Some(_) | None => 1.0,
    };
    let last = matrix.nrows();
    let mut bordered = matrix.resize(last + 1, last + 1, 0.0);
    for (i, d) in drifts.iter().enumerate() {
        if let Some(e) = bordered.get_mut((i, last)) {
            *e = d * factor;
        }
        if let Some(e) = bordered.get_mut((last, i)) {
            *e = d * factor;
        }
    }
    rhs.push(target * factor);
    bordered
}

/// Borders a simple-kriging system with the collocated secondary under the
/// Markov model (`SGSIM.FOR` l. 1458–1472): its covariance with neighbour
/// `i` is `ρ·Cᵢ₀` (the neighbour's right-hand side), its variance 1, and its
/// right-hand side `ρ`.
fn add_secondary_row(matrix: DMatrix<f64>, rhs: &mut Vec<f64>, rho: f64) -> DMatrix<f64> {
    let last = matrix.nrows();
    let mut bordered = matrix.resize(last + 1, last + 1, 0.0);
    for (i, c) in rhs.iter().enumerate() {
        if let Some(e) = bordered.get_mut((i, last)) {
            *e = rho * c;
        }
        if let Some(e) = bordered.get_mut((last, i)) {
            *e = rho * c;
        }
    }
    if let Some(e) = bordered.get_mut((last, last)) {
        *e = 1.0;
    }
    rhs.push(rho);
    bordered
}

/// A local mean in normal scores (D-088): each node's value, scored in
/// the data's units with a transform; each searched datum's, its cell's
/// (`getindx`, `SGSIM.FOR` l. 579–586).
fn local_means(
    local: &LocalMean,
    transform: Option<&GaussianTransform>,
    grid: &Grid,
    searched: &[Sample],
    outside: OutsideGrid,
) -> Result<Gridded> {
    check_lengths("local means and grid nodes", grid.len(), local.values.len())?;
    let nodes: Vec<f64> = match (local.units, transform) {
        (LocalMeanUnits::Data, Some(t)) => local
            .values
            .iter()
            .enumerate()
            .map(|(node, &m)| {
                t.scores()
                    .score(m)
                    .map_err(|e| Error::invalid("local mean", format!("node {}: {e}", node + 1)))
            })
            .collect::<Result<_>>()?,
        (LocalMeanUnits::Data, None) | (LocalMeanUnits::NormalScores, _) => local.values.clone(),
    };
    let data = cell_values(&nodes, grid, searched, outside, "local mean")?;
    Ok(Gridded { nodes, data })
}

/// An external drift (D-090): each node's; each searched datum's, its own
/// where given, else its cell's (`SGSIM.FOR` l. 594–604).
fn external_drift(
    drift: &ExternalDrift,
    grid: &Grid,
    data: &[Sample],
    searched: bool,
    outside: OutsideGrid,
) -> Result<Gridded> {
    check_lengths(
        "external drift and grid nodes",
        grid.len(),
        drift.grid.len(),
    )?;
    if let Some(own) = &drift.data {
        check_lengths("data drift and data", data.len(), own.len())?;
    }
    let data = match (&drift.data, searched) {
        (_, false) => Vec::new(),
        (Some(own), true) => own.clone(),
        (None, true) => cell_values(&drift.grid, grid, data, outside, "drift")?,
    };
    Ok(Gridded {
        nodes: drift.grid.clone(),
        data,
    })
}

/// Each datum's cell's value of a gridded variable (`getindx`): a datum
/// outside the grid is an error naming it, or (legacy) takes the nearest
/// edge cell's.
fn cell_values(
    nodes: &[f64],
    grid: &Grid,
    data: &[Sample],
    outside: OutsideGrid,
    what: &str,
) -> Result<Vec<f64>> {
    data.iter()
        .enumerate()
        .map(|(row, d)| {
            let (cell, inside) = grid.clamped_cell(d.location());
            if !inside && outside == OutsideGrid::Error {
                return Err(Error::invalid(
                    "conditioning data",
                    format!(
                        "row {} at {:?} is outside the grid, so has no {what}",
                        row + 1,
                        d.location()
                    ),
                ));
            }
            grid.index_of(cell)
                .and_then(|i| nodes.get(i))
                .copied()
                .ok_or_else(|| {
                    Error::invalid("conditioning data", format!("row {} has no cell", row + 1))
                })
        })
        .collect()
}

/// GSLIB's data at nodes under the data search (`SGSIM.FOR` l. 856–883,
/// 982–994): each datum within L1 [`GSLIB_AT_NODE`] of its nearest node
/// (clamped to the grid, `getindx`) fixes that node, which is then not
/// informed (D-085).
/// The nodes the data fix, and the data search with its blocks under the
/// data search (`sstrat = 0`).
type Conditioning = (Vec<Option<FixedNode>>, Option<(DataSearch, DataBlocks)>);

fn conditioning(
    search: &GaussianSearch,
    data: &[Sample],
    grid: &Grid,
    two: OnTwoDataAtNode,
) -> Result<Conditioning> {
    Ok(match search.conditioning {
        GaussianConditioning::Search(data_search) => {
            let blocks = DataBlocks::new(search.order, grid, data, data_search.ellipsoid())?;
            // GSLIB fixes nodes in its data's order, which `setsupr` has
            // sorted by block by then (l. 763, 982–994).
            let order: Vec<usize> = match &blocks {
                DataBlocks::Exact(_) => (0..data.len()).collect(),
                DataBlocks::Gslib(b) => b.rows().collect(),
            };
            (
                fix_near_nodes(data, &order, grid, two)?,
                Some((data_search, blocks)),
            )
        }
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
    })
}

fn fix_near_nodes(
    data: &[Sample],
    order: &[usize],
    grid: &Grid,
    two: OnTwoDataAtNode,
) -> Result<Vec<Option<FixedNode>>> {
    let mut rows: Vec<Option<usize>> = vec![None; grid.len()];
    for (row, d) in order.iter().filter_map(|&r| data.get(r).map(|d| (r, d))) {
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
    use crate::search::GSLIB_SUPER_BLOCKS;
    use crate::simulation::Axis;
    use crate::transform::{OutsideTable, ScorePolicies, gslib_gauinv};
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
            order: SearchOrder::Total,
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
        sim.path(&mut replay(values, &mut drawn)).unwrap()
    }

    /// A realization from `values`, and the number of uniforms it drew.
    fn run(sim: &GaussianSimulation<'_>, values: &[f64]) -> (Result<GaussianRealization>, usize) {
        let mut drawn = 0;
        let result = sim.realization(0, &mut replay(values, &mut drawn));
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
            let path = sim.path(&mut replay(&us, &mut drawn)).unwrap();
            assert_eq!(
                path.order(),
                gslib_path_with(&mut replay(&us, &mut reference), &grid, levels).unwrap(),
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
        // GSLIB's policies with unestimated nodes; SK, OK, a local mean, an
        // external drift and a collocated secondary.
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
        let means: Vec<Option<f64>> = (0..grid.len())
            .map(|i| Some((f64::from(u32::try_from(i).unwrap()) * 0.37).sin() * 0.5))
            .collect();
        let local = LocalMean::new(&means, LocalMeanUnits::Data).unwrap();
        let drift = ExternalDrift::new(&means, None).unwrap();
        let secondary = Collocated::new(std::slice::from_ref(&means), 0.6, 0.9).unwrap();
        let krigings = [
            GaussianKriging::Simple,
            GaussianKriging::Ordinary,
            GaussianKriging::LocalMean(local),
            GaussianKriging::ExternalDrift(drift),
            GaussianKriging::Collocated(secondary),
        ];
        for (case, ((policies, conditioning, levels), kriging)) in cases
            .into_iter()
            .flat_map(|c| krigings.clone().map(|k| (c, k)))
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
                let fused = sim.fused(0, &mut replay(&us, &mut fused_drawn)).unwrap();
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
    fn gslibs_later_datum_is_later_in_setsuprs_order() {
        // Regression (D-102): under the GSLIB order, rows 0 and 2 at one
        // node, all three data in one super block. setsupr's sortem of three
        // equal block keys orders the data [2, 0, 1] (F-048), so GSLIB's
        // later datum is row 0; in input order it is row 2.
        let grid = square(6);
        let data = [
            sample(2.5 + 0.000_03, 2.5, 0.4),
            sample(0.5, 0.5, 0.1),
            sample(2.5 - 0.000_02, 2.5 + 0.000_01, 0.9),
        ];
        let keep = GaussianPolicies {
            two_data_at_node: OnTwoDataAtNode::KeepLast,
            ..GaussianPolicies::default()
        };
        let cfg = config(model(0.2, 0.8, 5.0), keep);
        let node = grid.node_index(Point3::new(2.5, 2.5, 0.5)).unwrap();
        let held = |order: SearchOrder| {
            let searches = GaussianSearch {
                order,
                ..search(data_search(10.0, 0, 8), 3.0)
            };
            let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
            sim.fixed[node].map(|f| f.value.to_bits())
        };
        let one_block = SearchOrder::Gslib {
            super_blocks: [1, 1, 1],
        };
        assert_eq!(held(one_block), Some(0.4_f64.to_bits()));
        assert_eq!(held(SearchOrder::Total), Some(0.9_f64.to_bits()));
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
        let n = to_f64(values.len());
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
                order: SearchOrder::Total,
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
                    kriging.clone(),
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

    // --- the locally varying mean (D-088; SG14-SG16) --------------------

    /// A mean varying across `grid`: `0.1 + 0.3·ix − 0.2·iy`.
    fn varying_mean(grid: &Grid) -> Vec<f64> {
        (0..grid.len())
            .map(|node| {
                let [ix, iy, _] = grid.cell_of(node);
                let (ix, iy) = (
                    f64::from(u32::try_from(ix).unwrap()),
                    f64::from(u32::try_from(iy).unwrap()),
                );
                0.3f64.mul_add(ix, 0.2f64.mul_add(-iy, 0.1))
            })
            .collect()
    }

    fn local_mean(values: &[f64], units: LocalMeanUnits) -> GaussianKriging {
        let values: Vec<Option<f64>> = values.iter().copied().map(Some).collect();
        GaussianKriging::LocalMean(LocalMean::new(&values, units).unwrap())
    }

    /// Five data off the nodes of `square(4)`.
    fn five_data() -> Vec<Sample> {
        vec![
            sample(0.3, 0.9, 1.1),
            sample(1.8, 2.2, -0.4),
            sample(3.1, 0.4, 0.7),
            sample(2.6, 3.3, -1.0),
            sample(0.7, 2.9, 0.2),
        ]
    }

    #[test]
    fn local_mean_residuals_match_a_hand_built_system() {
        // SG14: with data only, each node is m(x₀) + SK of the residuals
        // y − m(cell of the datum), with SK's variance.
        let grid = square(4);
        let means = varying_mean(&grid);
        let data = five_data();
        let cov = model(0.1, 0.9, 4.0);
        let cfg = GaussianConfig::new(
            cov.clone(),
            local_mean(&means, LocalMeanUnits::NormalScores),
            GaussianPolicies::default(),
        );
        let sim =
            GaussianSimulation::new(&cfg, &data, &grid, &search(data_search(10.0, 0, 8), 0.5))
                .unwrap();
        // The cell holding a datum, independently: cells are [k, k + 1).
        let cell = |c: f64| {
            (0..4_u32)
                .position(|k| f64::from(k) <= c && c < f64::from(k + 1))
                .unwrap()
        };
        let cell_mean = |d: &Sample| means[cell(d.location().x) + 4 * cell(d.location().y)];
        let residuals: Vec<Sample> = data
            .iter()
            .map(|d| Sample::new(d.location(), d.value() - cell_mean(d)).unwrap())
            .collect();
        let us = uniforms(50, 2 * grid.len());
        let realization = run(&sim, &us).0.unwrap();
        let path = path_of(&sim, &us);
        for (position, &node) in path.order().iter().enumerate() {
            let sk = simple_kriging_solution(&residuals, grid.node(node), &cov, 0.0).unwrap();
            let deviate = standard_normal_quantile(us[grid.len() + position]).unwrap();
            let expected = sk
                .estimate
                .variance
                .sqrt()
                .mul_add(deviate, means[node] + sk.estimate.value);
            let value = realization.values[node].unwrap();
            assert!(
                (value - expected).abs() < 1e-12,
                "node {node}: {value} vs {expected}"
            );
        }
    }

    #[test]
    fn local_mean_applies_to_node_neighbours() {
        // SG14: a node neighbour's residual is from its own cell's mean.
        let grid = line(6, 0.5, 1.0);
        let means = [0.5, -0.3, 0.8, 0.1, -0.6, 0.2];
        let cfg = GaussianConfig::new(
            model(0.0, 1.0, 20.0),
            local_mean(&means, LocalMeanUnits::Data),
            GaussianPolicies::default(),
        );
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &search(data_search(30.0, 0, 8), 30.0))
            .unwrap();
        let us = uniforms(51, 2 * grid.len());
        let realization = run(&sim, &us).0.unwrap();
        let path = path_of(&sim, &us);
        for (position, planned) in plans(&sim, &path).into_iter().enumerate() {
            let node = path.order()[position];
            let plan = node_plan(planned);
            assert_eq!(plan.mean.to_bits(), means[node].to_bits(), "node {node}");
            let mut expected = means[node];
            for (nb, w) in plan.neighbours.iter().zip(&plan.weights) {
                let Neighbour::Node(i) = *nb else {
                    panic!("no data here");
                };
                expected += w * (realization.values[i].unwrap() - means[i]);
            }
            let deviate = standard_normal_quantile(us[grid.len() + position]).unwrap();
            expected = plan.sd.mul_add(deviate, expected);
            let value = realization.values[node].unwrap();
            assert!(
                (value - expected).abs() < 1e-12,
                "node {node}: {value} vs {expected}"
            );
        }
    }

    #[test]
    fn local_mean_with_nothing_found_or_a_singular_system() {
        // SG14 (D-096): nothing found is N(m(x₀), C(0)); a singular system
        // under GSLIB's policy is its prior around m(x₀).
        let grid = square(3);
        let means = varying_mean(&grid);
        let cfg = GaussianConfig::new(
            model(0.0, 2.0, 4.0),
            local_mean(&means, LocalMeanUnits::Data),
            GaussianPolicies::default(),
        );
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &search(data_search(5.0, 0, 8), 0.5))
            .unwrap();
        let us = uniforms(52, 2 * grid.len());
        let realization = run(&sim, &us).0.unwrap();
        for (position, &node) in path_of(&sim, &us).order().iter().enumerate() {
            let deviate = standard_normal_quantile(us[grid.len() + position]).unwrap();
            let expected = 2.0f64.sqrt().mul_add(deviate, means[node]);
            let value = realization.values[node].unwrap();
            assert!(
                (value - expected).abs() < 1e-15,
                "node {node}: {value} vs {expected}"
            );
        }

        let one = square(1);
        let twins = [sample(0.2, 0.3, 1.0), sample(0.2, 0.3, -1.0)];
        let legacy = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            local_mean(&[0.7], LocalMeanUnits::Data),
            GaussianPolicies::gslib(),
        );
        let gslib =
            GaussianSimulation::new(&legacy, &twins, &one, &search(data_search(5.0, 0, 8), 0.5))
                .unwrap();
        let plan = node_plan(gslib.plan_at(&path_of(&gslib, &[0.5]), 0).unwrap().0);
        assert!(plan.weights.is_empty(), "{plan:?}");
        assert_eq!(
            (plan.mean.to_bits(), plan.sd.to_bits()),
            (0.7_f64.to_bits(), 1.0_f64.to_bits())
        );
    }

    /// Data in their own units, and their transform (clamped tails).
    fn units_data() -> (Vec<Sample>, GaussianTransform) {
        let data = vec![
            sample(0.3, 0.9, 1.0),
            sample(1.8, 2.2, 2.0),
            sample(3.1, 0.4, 2.0),
            sample(2.6, 3.3, 3.5),
            sample(0.7, 2.9, 5.0),
            sample(3.4, 2.1, 8.0),
        ];
        let values: Vec<f64> = data.iter().map(Sample::value).collect();
        let scores = ScoreTransform::new(&values, None, ScorePolicies::default()).unwrap();
        (
            data,
            GaussianTransform::new(scores, Tail::Clamp, Tail::Clamp).unwrap(),
        )
    }

    #[test]
    fn local_mean_units() {
        // SG15: in the data's units the grid is scored as a datum is; in
        // normal scores it is used as is; with untransformed data the two
        // agree, bit for bit.
        let grid = square(4);
        let (data, transform) = units_data();
        let raw: Vec<f64> = (0..grid.len())
            .map(|n| 0.4f64.mul_add(f64::from(u32::try_from(n).unwrap()), 1.5))
            .collect();
        let scored: Vec<f64> = raw
            .iter()
            .map(|&m| transform.scores().score(m).unwrap())
            .collect();
        let searches = search(data_search(10.0, 0, 8), 2.0);
        let us = uniforms(53, 2 * grid.len());
        let realize = |kriging: GaussianKriging, given: Option<&GaussianTransform>| {
            let mut cfg =
                GaussianConfig::new(model(0.1, 0.9, 4.0), kriging, GaussianPolicies::default());
            if let Some(t) = given {
                cfg = cfg.with_transform(t.clone());
            }
            let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
            bits(&run(&sim, &us).0.unwrap())
        };
        let in_data_units = realize(local_mean(&raw, LocalMeanUnits::Data), Some(&transform));
        let pre_scored = realize(
            local_mean(&scored, LocalMeanUnits::NormalScores),
            Some(&transform),
        );
        let raw_as_scores = realize(
            local_mean(&raw, LocalMeanUnits::NormalScores),
            Some(&transform),
        );
        assert_eq!(in_data_units, pre_scored, "data units = the scored grid");
        assert_ne!(in_data_units, raw_as_scores, "normal scores: used as is");
        let untransformed = |units| realize(local_mean(&scored, units), None);
        assert_eq!(
            untransformed(LocalMeanUnits::Data),
            untransformed(LocalMeanUnits::NormalScores),
            "no transform: the same"
        );

        // A mean outside the table (8 is the largest value) fails, naming
        // its node, unless the transform maps it to the nearest end.
        let mut high = raw;
        high[5] = 9.0;
        let strict = GaussianConfig::new(
            model(0.1, 0.9, 4.0),
            local_mean(&high, LocalMeanUnits::Data),
            GaussianPolicies::default(),
        )
        .with_transform(transform.clone());
        let err = GaussianSimulation::new(&strict, &data, &grid, &searches).unwrap_err();
        assert!(err.to_string().contains("node 6"), "{err}");
        let values: Vec<f64> = data.iter().map(Sample::value).collect();
        let near = ScorePolicies {
            outside: OutsideTable::NearestEnd,
            ..ScorePolicies::default()
        };
        let nearest = GaussianTransform::new(
            ScoreTransform::new(&values, None, near).unwrap(),
            Tail::Clamp,
            Tail::Clamp,
        )
        .unwrap();
        let cfg = GaussianConfig::new(
            model(0.1, 0.9, 4.0),
            local_mean(&high, LocalMeanUnits::Data),
            GaussianPolicies::default(),
        )
        .with_transform(nearest);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        let at_end = sim.means.as_ref().unwrap().nodes[5];
        assert_eq!(
            at_end.to_bits(),
            transform.scores().score(8.0).unwrap().to_bits()
        );
    }

    #[test]
    fn local_mean_inputs() {
        // SG16: missing or non-finite values, the wrong count, and a
        // searched datum outside the grid.
        let missing =
            LocalMean::new(&[Some(0.1), Some(0.2), None], LocalMeanUnits::Data).unwrap_err();
        assert!(missing.to_string().contains("node 3"), "{missing}");
        let nan = LocalMean::new(&[Some(f64::NAN)], LocalMeanUnits::Data).unwrap_err();
        assert!(nan.to_string().contains("node 1"), "{nan}");

        let grid = square(4);
        let means = varying_mean(&grid);
        let searches = search(data_search(10.0, 0, 8), 2.0);
        let short = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            local_mean(&means[..15], LocalMeanUnits::Data),
            GaussianPolicies::default(),
        );
        let mismatch = GaussianSimulation::new(&short, &five_data(), &grid, &searches).unwrap_err();
        assert!(
            matches!(mismatch, Error::LengthMismatch { .. }),
            "{mismatch}"
        );

        let mut outside = five_data();
        outside.push(sample(5.2, 1.4, 0.3));
        let strict = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            local_mean(&means, LocalMeanUnits::Data),
            GaussianPolicies::default(),
        );
        let err = GaussianSimulation::new(&strict, &outside, &grid, &searches).unwrap_err();
        assert!(err.to_string().contains("row 6"), "{err}");
        // GSLIB's clamp: the edge cell (3, 1)'s mean.
        let clamp = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            local_mean(&means, LocalMeanUnits::Data),
            GaussianPolicies {
                outside_grid: OutsideGrid::ClampToEdge,
                ..GaussianPolicies::default()
            },
        );
        let sim = GaussianSimulation::new(&clamp, &outside, &grid, &searches).unwrap();
        assert_eq!(
            sim.means.as_ref().unwrap().data[5].to_bits(),
            means[3 + 4].to_bits()
        );
        // The two-part search's own policy governs its data: no local-mean
        // check (its data are nodes, with their node's mean).
        let assigned = search(
            GaussianConditioning::AssignToNodes {
                shared: OnSharedNode::Error,
                outside: OutsideGrid::ClampToEdge,
            },
            2.0,
        );
        assert!(GaussianSimulation::new(&strict, &outside, &grid, &assigned).is_ok());
    }

    #[test]
    fn a_transform_scores_the_data_and_back_transforms_the_output() {
        // SG28 and D-092: with a transform, a realization is the
        // back-transform of the realization of the scored data, bit for
        // bit; a datum held at its node comes back exactly (midpoint ties).
        let grid = square(4);
        let (mut data, _) = units_data();
        data.push(sample(2.5, 1.5, 2.0));
        let values: Vec<f64> = data.iter().map(Sample::value).collect();
        let table = ScoreTransform::new(&values, None, ScorePolicies::default()).unwrap();
        let transform =
            GaussianTransform::new(table, Tail::Linear(0.0), Tail::Linear(10.0)).unwrap();
        let scored: Vec<Sample> = data
            .iter()
            .map(|d| {
                Sample::new(d.location(), transform.scores().score(d.value()).unwrap()).unwrap()
            })
            .collect();
        let searches = search(data_search(10.0, 0, 8), 2.0);
        let plain = config(model(0.1, 0.9, 4.0), GaussianPolicies::default());
        let with = plain.clone().with_transform(transform.clone());
        let us = uniforms(54, 2 * grid.len());
        let in_scores = run(
            &GaussianSimulation::new(&plain, &scored, &grid, &searches).unwrap(),
            &us,
        )
        .0
        .unwrap();
        let in_units = run(
            &GaussianSimulation::new(&with, &data, &grid, &searches).unwrap(),
            &us,
        )
        .0
        .unwrap();
        let expected: Vec<Option<u64>> = in_scores
            .values
            .iter()
            .map(|v| v.map(|y| transform.back().apply(y).to_bits()))
            .collect();
        assert_eq!(bits(&in_units), expected);
        let held = grid.node_index(Point3::new(2.5, 1.5, 0.5)).unwrap();
        assert_eq!(
            in_units.values[held].map(f64::to_bits),
            Some(2.0_f64.to_bits())
        );

        // A datum the transform cannot score fails, naming its row.
        let reference =
            ScoreTransform::new(&[1.5, 3.0, 6.0], None, ScorePolicies::default()).unwrap();
        let narrow = plain
            .with_transform(GaussianTransform::new(reference, Tail::Clamp, Tail::Clamp).unwrap());
        let err = GaussianSimulation::new(&narrow, &data, &grid, &searches).unwrap_err();
        assert!(err.to_string().contains("row 1"), "{err}");
    }

    // --- external drift (D-089, D-090; SG17-SG19) -----------------------

    fn drift_kriging(grid: &[f64], data: Option<&[f64]>) -> GaussianKriging {
        let grid: Vec<Option<f64>> = grid.iter().copied().map(Some).collect();
        let data: Option<Vec<Option<f64>>> = data.map(|d| d.iter().copied().map(Some).collect());
        GaussianKriging::ExternalDrift(ExternalDrift::new(&grid, data.as_deref()).unwrap())
    }

    /// The drift at `around_one_node()`'s six data, and at the node.
    const DATA_DRIFT: [f64; 6] = [0.4, 1.3, -0.2, 0.9, 2.1, 0.7];
    const NODE_DRIFT: f64 = 0.8;

    /// The plan of `square(1)`'s node under external drift, nearest `max`
    /// data, the data's drift scaled by `scale`.
    fn drift_plan(policies: GaussianPolicies, max: usize, scale: f64) -> NodePlan {
        let grid = square(1);
        let data = around_one_node();
        let own: Vec<f64> = DATA_DRIFT.iter().map(|d| d * scale).collect();
        let cfg = GaussianConfig::new(
            model(0.2, 1.3, 4.0),
            drift_kriging(&[NODE_DRIFT * scale], Some(&own)),
            policies,
        );
        let searches = search(data_search(10.0, 0, max), 0.5);
        let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
        node_plan(sim.plan_at(&path_of(&sim, &[0.5]), 0).unwrap().0)
    }

    fn data_rows(plan: &NodePlan) -> Vec<usize> {
        plan.neighbours
            .iter()
            .map(|nb| match nb {
                Neighbour::Datum(row) => *row,
                Neighbour::Node(i) => panic!("node {i} in a one-node grid"),
            })
            .collect()
    }

    #[test]
    fn external_drift_variance_matches_a_hand_built_system() {
        // SG17: 5 neighbours with a varying drift, at a sill of 1.5 with a
        // nugget, against GSLIB's unscaled system solved by LU here: the
        // weights, both constraints, and either variance within 1e-12·C(0).
        let data = around_one_node();
        let cov = model(0.2, 1.3, 4.0);
        let c0 = cov.sill();
        let target = square(1).node(0);
        let gslib_variance = GaussianPolicies {
            drift_variance: DriftVariance::GslibOmitsMultipliers,
            ..GaussianPolicies::default()
        };
        for (policies, full) in [
            (GaussianPolicies::default(), true),
            (gslib_variance, false),
            (GaussianPolicies::gslib(), false),
        ] {
            let plan = drift_plan(policies, 5, 1.0);
            assert!(!plan.without_drift && !plan.ordinary_as_simple);
            let rows = data_rows(&plan);
            let n = rows.len();
            assert_eq!(n, 5);
            let at = |i: usize| data[rows[i]].location();
            let mut a = DMatrix::<f64>::zeros(n + 2, n + 2);
            let mut b = DVector::<f64>::zeros(n + 2);
            for i in 0..n {
                for j in 0..n {
                    a[(i, j)] = cov.covariance(at(i), at(j));
                }
                a[(i, n)] = 1.0;
                a[(n, i)] = 1.0;
                a[(i, n + 1)] = DATA_DRIFT[rows[i]];
                a[(n + 1, i)] = DATA_DRIFT[rows[i]];
                b[i] = cov.covariance(at(i), target);
            }
            b[n] = 1.0;
            b[n + 1] = NODE_DRIFT;
            let x = a.lu().solve(&b).unwrap();
            let explained: f64 = (0..n).map(|i| x[i] * b[i]).sum();
            let expected = if full {
                x[n + 1].mul_add(-NODE_DRIFT, c0 - explained - x[n])
            } else {
                c0 - explained
            };
            assert!(expected > 0.0, "{expected}");
            for (i, w) in plan.weights.iter().enumerate() {
                assert!((w - x[i]).abs() < 1e-12, "weight {i}: {w} vs {}", x[i]);
            }
            let sum: f64 = plan.weights.iter().sum();
            let drift: f64 = plan
                .weights
                .iter()
                .zip(&rows)
                .map(|(w, &r)| w * DATA_DRIFT[r])
                .sum();
            assert!((sum - 1.0).abs() < 1e-12 && (drift - NODE_DRIFT).abs() < 1e-12);
            let variance = plan.sd * plan.sd;
            assert!(
                (variance - expected).abs() < 1e-12 * c0,
                "{variance} vs {expected}"
            );
        }
        // The drift row's scaling changes no weight: a drift 1000 times
        // larger gives the same weights.
        let unit = drift_plan(GaussianPolicies::default(), 5, 1.0);
        let large = drift_plan(GaussianPolicies::default(), 5, 1000.0);
        for (w, v) in unit.weights.iter().zip(&large.weights) {
            assert!((w - v).abs() < 1e-12, "{w} vs {v}");
        }
    }

    #[test]
    fn gslib_tests_the_unscaled_drift_row() {
        // GSLIB's pivot test is absolute (`|p| < 1e-7`) and its drift row
        // unscaled, so a small but varying drift is singular under GSLIB's
        // policies and draws its prior N(0, 1); by default the row is
        // scaled, so the rank test is free of the drift's units (unscaled, a
        // drift of 1e-9 would fail it), and the system solved with the
        // weights of a unit drift.
        let unit = drift_plan(GaussianPolicies::default(), 5, 1.0);
        for scale in [1e-4, 1e-9, 1e9] {
            let scaled = drift_plan(GaussianPolicies::default(), 5, scale);
            assert_eq!(scaled.weights.len(), 5);
            for (w, v) in unit.weights.iter().zip(&scaled.weights) {
                assert!((w - v).abs() < 1e-12, "{scale}: {w} vs {v}");
            }
        }
        let gslib = drift_plan(GaussianPolicies::gslib(), 5, 1e-4);
        assert!(gslib.weights.is_empty(), "{gslib:?}");
        assert_eq!(gslib.sd.to_bits(), 1.0_f64.to_bits());
        assert!(
            !gslib.without_drift,
            "the drift row was kept, then singular"
        );
        // At a unit drift GSLIB's test passes.
        assert_eq!(
            drift_plan(GaussianPolicies::gslib(), 5, 1.0).weights.len(),
            5
        );
    }

    #[test]
    fn flat_drift_is_solved_by_ordinary_kriging() {
        // SG18: one neighbour is OK's weight 1; three of equal drift are
        // OK's weights; two of different drift solve the full system, whose
        // weights the constraints alone fix.
        let data = around_one_node();
        let cov = model(0.2, 1.3, 4.0);
        let c0 = cov.sill();
        let target = square(1).node(0);
        let gslib_variance = GaussianPolicies {
            drift_variance: DriftVariance::GslibOmitsMultipliers,
            ..GaussianPolicies::default()
        };
        // One neighbour: w = 1, μ₀ = c − C(0), so the variance is 2(C(0) − c);
        // GSLIB's omits μ₀: C(0) − c.
        for (policies, factor) in [
            (GaussianPolicies::default(), 2.0_f64),
            (gslib_variance, 1.0),
        ] {
            let one = drift_plan(policies, 1, 1.0);
            assert!(one.without_drift);
            assert!((one.weights[0] - 1.0).abs() < 1e-15, "{:?}", one.weights);
            let c = cov.covariance(data[data_rows(&one)[0]].location(), target);
            let variance = one.sd * one.sd;
            assert!(factor.mul_add(c - c0, variance).abs() < 1e-12, "{variance}");
        }

        // Three neighbours of equal drift: with no data drift column, each
        // takes the one cell's (these data lie outside it: the edge cell).
        let grid = square(1);
        let edge = GaussianPolicies {
            outside_grid: OutsideGrid::ClampToEdge,
            ..GaussianPolicies::default()
        };
        let cfg = GaussianConfig::new(cov.clone(), drift_kriging(&[NODE_DRIFT], None), edge);
        let sim =
            GaussianSimulation::new(&cfg, &data, &grid, &search(data_search(10.0, 0, 3), 0.5))
                .unwrap();
        let three = node_plan(sim.plan_at(&path_of(&sim, &[0.5]), 0).unwrap().0);
        assert!(three.without_drift && !three.ordinary_as_simple);
        let nearest: Vec<Sample> = data_rows(&three).iter().map(|&r| data[r]).collect();
        let ok = ordinary_kriging_solution(&nearest, target, cov.variogram()).unwrap();
        for (w, r) in three.weights.iter().zip(&ok.weights) {
            assert!((w - r).abs() < 1e-12, "{w} vs {r}");
        }
        assert!(three.sd.mul_add(three.sd, -ok.estimate.variance).abs() < 1e-12);

        // Two of different drift: w₁ d₁ + w₂ d₂ = m₀ and w₁ + w₂ = 1.
        let two = drift_plan(GaussianPolicies::default(), 2, 1.0);
        assert!(!two.without_drift);
        let rows = data_rows(&two);
        let (d1, d2) = (DATA_DRIFT[rows[0]], DATA_DRIFT[rows[1]]);
        let w1 = (NODE_DRIFT - d2) / (d1 - d2);
        assert!((two.weights[0] - w1).abs() < 1e-12 && (two.weights[1] - (1.0 - w1)).abs() < 1e-12);
    }

    #[test]
    fn realizations_count_the_nodes_solved_without_the_drift() {
        // SG18, SG39: on a line whose node search finds every earlier node,
        // position 0 finds nothing and position 1 one neighbour, so a
        // varying drift counts 2 whatever the path; a flat drift counts
        // every node, beyond GSLIB's ±999999 too (whose span starts there,
        // so it would call equal drifts of 2e6 varying). D-087's rule does
        // not apply.
        let grid = line(6, 0.5, 1.0);
        let varying = [0.1, 0.5, -0.3, 0.8, 0.2, 1.1];
        for (drift, expected) in [(varying, 2), ([0.4; 6], 6), ([2e6; 6], 6)] {
            let cfg = GaussianConfig::new(
                model(0.0, 1.0, 20.0),
                drift_kriging(&drift, None),
                GaussianPolicies::default(),
            );
            let sim =
                GaussianSimulation::new(&cfg, &[], &grid, &search(data_search(30.0, 0, 8), 30.0))
                    .unwrap();
            for seed in 0..3 {
                let report = run(&sim, &uniforms(60 + seed, 2 * grid.len()))
                    .0
                    .unwrap()
                    .report;
                assert_eq!(report.without_drift, expected, "{drift:?}");
                assert_eq!(report.ordinary_as_simple, 0);
            }
        }
        // Nothing found under external drift is N(0, C(0)), counted.
        let cfg = GaussianConfig::new(
            model(0.0, 1.0, 20.0),
            drift_kriging(&varying, None),
            GaussianPolicies::default(),
        );
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &search(data_search(30.0, 0, 8), 0.5))
            .unwrap();
        let us = uniforms(63, 2 * grid.len());
        let realization = run(&sim, &us).0.unwrap();
        assert_eq!(realization.report.without_drift, grid.len());
        for (position, &node) in path_of(&sim, &us).order().iter().enumerate() {
            let expected = standard_normal_quantile(us[grid.len() + position]).unwrap();
            assert_eq!(
                realization.values[node].map(f64::to_bits),
                Some(expected.to_bits())
            );
        }
        // Simple kriging counts nothing.
        let sk = config(model(0.0, 1.0, 20.0), GaussianPolicies::default());
        let simple =
            GaussianSimulation::new(&sk, &[], &grid, &search(data_search(30.0, 0, 8), 30.0))
                .unwrap();
        assert_eq!(run(&simple, &us).0.unwrap().report.without_drift, 0);
    }

    #[test]
    fn drift_inputs() {
        // SG19: a datum's own drift where given, else its cell's; missing
        // values, wrong counts, a datum outside the grid.
        let grid = square(4);
        let cells = varying_mean(&grid);
        let data = five_data();
        let searches = search(data_search(10.0, 0, 8), 2.0);
        let build = |kriging: GaussianKriging, policies: GaussianPolicies, rows: &[Sample]| {
            let cfg = GaussianConfig::new(model(0.0, 1.0, 4.0), kriging, policies);
            GaussianSimulation::new(&cfg, rows, &grid, &searches).map(|sim| sim.drift.unwrap().data)
        };
        let own = [0.3, -0.1, 0.7, 1.9, 0.0];
        let given = build(
            drift_kriging(&cells, Some(&own)),
            GaussianPolicies::default(),
            &data,
        )
        .unwrap();
        assert_eq!(given, own);
        let from_cells = build(
            drift_kriging(&cells, None),
            GaussianPolicies::default(),
            &data,
        )
        .unwrap();
        // Cells of the data at (0.3, 0.9), (1.8, 2.2), (3.1, 0.4), (2.6, 3.3)
        // and (0.7, 2.9).
        let expected: Vec<f64> = [0, 1 + 4 * 2, 3, 2 + 4 * 3, 4 * 2]
            .iter()
            .map(|&c| cells[c])
            .collect();
        assert_eq!(from_cells, expected);

        let mut outside = data.clone();
        outside.push(sample(5.2, 1.4, 0.3));
        let err = build(
            drift_kriging(&cells, None),
            GaussianPolicies::default(),
            &outside,
        )
        .unwrap_err();
        assert!(err.to_string().contains("row 6"), "{err}");
        let clamp = GaussianPolicies {
            outside_grid: OutsideGrid::ClampToEdge,
            ..GaussianPolicies::default()
        };
        let edge = build(drift_kriging(&cells, None), clamp, &outside).unwrap();
        assert_eq!(
            edge[5].to_bits(),
            cells[3 + 4].to_bits(),
            "the edge cell (3, 1)"
        );
        let mut own_outside = own.to_vec();
        own_outside.push(0.5);
        assert!(
            build(
                drift_kriging(&cells, Some(&own_outside)),
                GaussianPolicies::default(),
                &outside
            )
            .is_ok(),
            "a datum with its own drift needs no cell"
        );

        let missing = ExternalDrift::new(&[Some(0.1), None], None).unwrap_err();
        assert!(missing.to_string().contains("node 2"), "{missing}");
        let nan = ExternalDrift::new(&[Some(f64::NAN)], None).unwrap_err();
        assert!(nan.to_string().contains("node 1"), "{nan}");
        let row = ExternalDrift::new(&[Some(0.1)], Some(&[Some(0.2), None])).unwrap_err();
        assert!(row.to_string().contains("row 2"), "{row}");
        let short_grid = build(
            drift_kriging(&cells[..15], None),
            GaussianPolicies::default(),
            &data,
        );
        assert!(matches!(short_grid, Err(Error::LengthMismatch { .. })));
        let short_data = build(
            drift_kriging(&cells, Some(&own[..4])),
            GaussianPolicies::default(),
            &data,
        );
        assert!(matches!(short_data, Err(Error::LengthMismatch { .. })));
    }

    #[test]
    fn a_singular_drift_system() {
        // D-086 under external drift: two data at one location are an error
        // by default, GSLIB's prior N(0, 1) under its policy.
        let grid = square(1);
        let data = [
            sample(0.0, 1.2, 0.4),
            sample(0.0, 1.2, -0.3),
            sample(1.3, 0.1, -1.1),
            sample(-0.8, -0.4, 0.9),
        ];
        let own = [0.2, 0.2, 1.0, -0.5];
        let searches = search(data_search(10.0, 0, 8), 0.5);
        let strict = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            drift_kriging(&[0.3], Some(&own)),
            GaussianPolicies::default(),
        );
        let sim = GaussianSimulation::new(&strict, &data, &grid, &searches).unwrap();
        let err = run(&sim, &[0.5, 0.5]).0.unwrap_err();
        assert!(
            matches!(source(&err), Error::SingularSystem { .. }),
            "{err}"
        );
        let legacy = GaussianConfig::new(
            model(0.0, 1.0, 4.0),
            drift_kriging(&[0.3], Some(&own)),
            GaussianPolicies::gslib(),
        );
        let gslib = GaussianSimulation::new(&legacy, &data, &grid, &searches).unwrap();
        let plan = node_plan(gslib.plan_at(&path_of(&gslib, &[0.5]), 0).unwrap().0);
        assert!(
            plan.weights.is_empty() && plan.sd.to_bits() == 1.0_f64.to_bits(),
            "{plan:?}"
        );
        assert!(!plan.without_drift, "the drift varied");
    }

    // --- collocated cokriging (D-091; SG20-SG23) ------------------------

    fn secondary(grids: &[&[f64]], rho: f64, varred: f64) -> Collocated {
        secondary_in(grids, rho, varred, NormalArithmetic::Exact)
    }

    fn secondary_in(
        grids: &[&[f64]],
        rho: f64,
        varred: f64,
        arithmetic: NormalArithmetic,
    ) -> Collocated {
        let grids: Vec<Vec<Option<f64>>> = grids
            .iter()
            .map(|g| g.iter().copied().map(Some).collect())
            .collect();
        Collocated::with_arithmetic(&grids, rho, varred, arithmetic).unwrap()
    }

    fn collocated(grids: &[&[f64]], rho: f64, varred: f64) -> GaussianKriging {
        GaussianKriging::Collocated(secondary(grids, rho, varred))
    }

    /// [`collocated`] scored in GSLIB's arithmetic, for the exact mode.
    fn gslib_collocated(grids: &[&[f64]], rho: f64, varred: f64) -> GaussianKriging {
        GaussianKriging::Collocated(secondary_in(grids, rho, varred, NormalArithmetic::Gslib))
    }

    /// A secondary grid for `square(3)`: distinct values, out of order.
    const SECONDARY: [f64; 9] = [3.1, -0.4, 2.2, 0.9, 5.0, -1.7, 0.3, 1.1, 4.4];

    #[test]
    fn collocated_system_matches_a_hand_built_system() {
        // SG20: the first node of the path, 4 data neighbours, at a sill of
        // 1.5 with a nugget, against the Markov-model system solved by LU:
        // the weights, the secondary's, the variance and the realized value.
        let grid = square(3);
        let data = around_one_node();
        let cov = model(0.2, 1.3, 4.0);
        let c0 = cov.sill();
        let (rho, varred) = (0.6, 0.8);
        let cfg = GaussianConfig::new(
            cov.clone(),
            collocated(&[&SECONDARY], rho, varred),
            GaussianPolicies::default(),
        );
        let sim =
            GaussianSimulation::new(&cfg, &data, &grid, &search(data_search(10.0, 0, 4), 0.5))
                .unwrap();
        let us = uniforms(70, 2 * grid.len());
        let path = path_of(&sim, &us);
        let node = path.order()[0];
        let plan = node_plan(sim.plan_at(&path, 0).unwrap().0);
        let rows = data_rows(&plan);
        let n = rows.len();
        assert_eq!(n, 4);
        let target = grid.node(node);
        let at = |i: usize| data[rows[i]].location();
        let mut lhs = DMatrix::<f64>::zeros(n + 1, n + 1);
        let mut rhs = DVector::<f64>::zeros(n + 1);
        for i in 0..n {
            for j in 0..n {
                lhs[(i, j)] = cov.covariance(at(i), at(j));
            }
            rhs[i] = cov.covariance(at(i), target);
            lhs[(i, n)] = rho * rhs[i];
            lhs[(n, i)] = rho * rhs[i];
        }
        lhs[(n, n)] = 1.0;
        rhs[n] = rho;
        let x = lhs.lu().solve(&rhs).unwrap();
        for (i, w) in plan.weights.iter().enumerate() {
            assert!((w - x[i]).abs() < 1e-12, "weight {i}: {w} vs {}", x[i]);
        }
        assert!((plan.secondary - x[n]).abs() < 1e-12);
        assert!(x[n].abs() > 0.1, "the secondary matters: {}", x[n]);
        let variance = c0 - (0..=n).map(|i| x[i] * rhs[i]).sum::<f64>();
        assert!(plan.sd.mul_add(plan.sd, -variance).abs() < 1e-12 * c0);

        let scores = rank_scores(&SECONDARY, varred).unwrap();
        let kriged: f64 = (0..n).map(|i| x[i] * data[rows[i]].value()).sum();
        let mean = x[n].mul_add(scores[node], kriged);
        let deviate = standard_normal_quantile(us[grid.len()]).unwrap();
        let expected = variance.sqrt().mul_add(deviate, mean);
        let value = run(&sim, &us).0.unwrap().values[node].unwrap();
        assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");

        // ρ = 0 is simple kriging.
        let zero = GaussianConfig::new(
            cov.clone(),
            collocated(&[&SECONDARY], 0.0, varred),
            GaussianPolicies::default(),
        );
        let simple = config(cov, GaussianPolicies::default());
        let searches = search(data_search(10.0, 0, 4), 0.5);
        let plan_of = |given: &GaussianConfig| {
            let built = GaussianSimulation::new(given, &data, &grid, &searches).unwrap();
            node_plan(built.plan_at(&path, 0).unwrap().0)
        };
        let (z, sk) = (plan_of(&zero), plan_of(&simple));
        assert_eq!(z.secondary.to_bits(), 0.0_f64.to_bits());
        for (w, v) in z.weights.iter().zip(&sk.weights) {
            assert!((w - v).abs() < 1e-14, "{w} vs {v}");
        }
        assert!((z.sd - sk.sd).abs() < 1e-14);
    }

    #[test]
    fn collocated_nothing_found() {
        // SG21: no neighbours (radius below the spacing, no data): the
        // one-equation system N(ρ·s(x₀), C(0) − ρ²), or GSLIB's N(0, 1)
        // ignoring the secondary, bit for bit.
        let grid = square(3);
        let rho = 0.7;
        let scores = rank_scores(&SECONDARY, 1.0).unwrap();
        let us = uniforms(71, 2 * grid.len());
        let legacy = GaussianPolicies {
            collocated_nothing_found: CollocatedNothingFound::GslibIgnoresSecondary,
            ..GaussianPolicies::default()
        };
        for (policies, kriged) in [
            (GaussianPolicies::default(), true),
            (legacy, false),
            (GaussianPolicies::gslib(), false),
        ] {
            let cfg = GaussianConfig::new(
                model(0.0, 1.0, 4.0),
                collocated(&[&SECONDARY], rho, 1.0),
                policies,
            );
            let sim =
                GaussianSimulation::new(&cfg, &[], &grid, &search(data_search(0.5, 0, 8), 0.5))
                    .unwrap();
            let realization = run(&sim, &us).0.unwrap();
            for (position, &node) in path_of(&sim, &us).order().iter().enumerate() {
                let q = standard_normal_quantile(us[grid.len() + position]).unwrap();
                let expected = if kriged {
                    (-rho)
                        .mul_add(rho, 1.0)
                        .sqrt()
                        .mul_add(q, rho * scores[node])
                } else {
                    q
                };
                assert_eq!(
                    realization.values[node].map(f64::to_bits),
                    Some(expected.to_bits()),
                    "node {node}, kriged {kriged}"
                );
            }
        }
    }

    #[test]
    fn secondary_rank_scores() {
        // SG22: distinct values give Φ⁻¹((r − ½)/N)·varred at rank r, bit
        // for bit; a run of ties shares its combined interval's midpoint;
        // one value scores 0.
        let values = [0.7, -2.0, 3.5, 1.1, 0.0, 9.0, -0.3];
        let ranks = [4, 1, 6, 5, 3, 7, 2];
        for varred in [1.0, 0.6] {
            let scores = rank_scores(&values, varred).unwrap();
            for (score, r) in scores.iter().zip(ranks) {
                let expected =
                    standard_normal_quantile((f64::from(r) - 0.5) / 7.0).unwrap() * varred;
                assert_eq!(score.to_bits(), expected.to_bits(), "rank {r}");
            }
        }
        // 1.0 alone, then 2.0 twice (ranks 2 and 3), −0.0 and 0.0 together
        // below them: sorted −1, ±0 (2), 1, 2 (2), 5 over 7 values.
        let tied = [2.0, 1.0, 0.0, 2.0, -0.0, 5.0, -1.0];
        let scores = rank_scores(&tied, 1.0).unwrap();
        let q = |p: f64| standard_normal_quantile(p).unwrap();
        let expected = [
            q(5.0 / 7.0),
            q(3.5 / 7.0),
            q(2.0 / 7.0),
            q(5.0 / 7.0),
            q(2.0 / 7.0),
            q(6.5 / 7.0),
            q(0.5 / 7.0),
        ];
        for (i, (got, want)) in scores.iter().zip(expected).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "value {i}");
        }
        assert_eq!(rank_scores(&[42.0], 0.5).unwrap(), [0.0]);
    }

    #[test]
    fn the_gslib_order_breaks_ties_as_gslib() {
        // D-102: four data at distance 1 from the centre node, ndmax 2.
        // GSLIB's super-block search ranks them [2, 3, 0, 1] (F-048), the
        // total order [0, 1, 2, 3] (D-024).
        let grid = square(3);
        let data = [
            sample(0.5, 1.5, 0.1),
            sample(1.5, 0.5, 0.2),
            sample(1.5, 2.5, 0.3),
            sample(2.5, 1.5, 0.4),
        ];
        let us = uniforms(7, 40);
        let cfg = config(model(0.0, 1.0, 4.0), GaussianPolicies::default());
        let neighbours = |order: SearchOrder| {
            let searches = GaussianSearch {
                order,
                ..search(data_search(1.0, 0, 2), 0.5)
            };
            let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches).unwrap();
            let path = path_of(&sim, &us);
            let at = path.order().iter().position(|&n| n == 4).unwrap();
            node_plan(sim.plan_at(&path, at).unwrap().0).neighbours
        };
        let gslib = SearchOrder::Gslib {
            super_blocks: GSLIB_SUPER_BLOCKS,
        };
        assert_eq!(
            neighbours(gslib),
            [Neighbour::Datum(2), Neighbour::Datum(3)]
        );
        assert_eq!(
            neighbours(SearchOrder::Total),
            [Neighbour::Datum(0), Neighbour::Datum(1)]
        );
        // The node search too: with the centre node last on the path and
        // one node kept, GSLIB's spiral takes offset (0, 1) (node 7), the
        // total order (0, −1) (node 1), as `search::nodes` traces.
        let mut draws: Vec<f64> = (0..9)
            .map(|i| 0.1_f64.mul_add(f64::from(i), 0.05))
            .collect();
        draws.swap(4, 8);
        let nearest = |order: SearchOrder| {
            let searches = GaussianSearch {
                order,
                max_nodes: 1,
                ..search(data_search(0.5, 0, 2), 1.0)
            };
            let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
            let path = path_of(&sim, &draws);
            assert_eq!(path.order().last(), Some(&4));
            node_plan(sim.plan_at(&path, 8).unwrap().0).neighbours
        };
        assert_eq!(nearest(gslib), [Neighbour::Node(7)]);
        assert_eq!(nearest(SearchOrder::Total), [Neighbour::Node(1)]);
        // No super blocks along an axis is an error.
        let searches = GaussianSearch {
            order: SearchOrder::Gslib {
                super_blocks: [21, 0, 1],
            },
            ..search(data_search(1.0, 0, 2), 0.5)
        };
        assert!(GaussianSimulation::new(&cfg, &data, &grid, &searches).is_err());
    }

    #[test]
    #[expect(clippy::manual_midpoint, reason = "GSLIB's arithmetic, written out")]
    fn gslib_secondary_ranks_follow_sortem() {
        // D-102: in GSLIB's arithmetic every node takes its own score, ties
        // too, in sortem's order: [2, 1, 2, 1, 2] sorts as nodes
        // [1, 3, 4, 0, 2] (F-048), and cp grows by 1/N (`SGSIM.FOR`
        // l. 615–625).
        let values = [2.0, 1.0, 2.0, 1.0, 2.0];
        let grid: Vec<Option<f64>> = values.iter().copied().map(Some).collect();
        let gslib = Collocated::with_arithmetic(
            std::slice::from_ref(&grid),
            0.6,
            0.8,
            NormalArithmetic::Gslib,
        )
        .unwrap();
        assert_eq!(gslib.arithmetic(), NormalArithmetic::Gslib);
        let mut expected = [0.0; 5];
        let (mut cp, mut old) = (0.0_f64, 0.0_f64);
        for node in [1, 3, 4, 0, 2] {
            cp += 1.0 / 5.0;
            expected[node] = gslib_gauinv((cp + old) / 2.0) * 0.8;
            old = cp;
        }
        let bits = |s: &[f64]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(gslib.scores(0).unwrap()), bits(&expected));
        // The exact ranks give each run one score instead.
        let exact = Collocated::new(&[grid], 0.6, 0.8).unwrap();
        assert_eq!(exact.arithmetic(), NormalArithmetic::Exact);
        let q = |p: f64| standard_normal_quantile(p).unwrap() * 0.8;
        assert_eq!(
            bits(exact.scores(0).unwrap()),
            bits(&[q(0.7), q(0.2), q(0.7), q(0.2), q(0.7)])
        );
    }

    #[test]
    fn secondary_grids_per_realization() {
        // SG23: one grid serves every realization; with several, realization
        // k takes grid k, each ranked on its own; too few grids are an error
        // (GSLIB reuses the last); wrong lengths and bad values.
        let grid = square(3);
        let data = around_one_node();
        let searches = search(data_search(10.0, 0, 4), 1.5);
        let g0 = SECONDARY;
        let g1 = [0.2, 7.0, -3.0, 1.5, 0.1, 2.9, 6.1, -0.8, 4.0];
        let g2 = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let us = uniforms(72, 2 * grid.len());
        let bits = |kriging: GaussianKriging, policies: GaussianPolicies, k: usize| {
            let cfg = GaussianConfig::new(model(0.0, 1.0, 4.0), kriging, policies);
            let sim = GaussianSimulation::new(&cfg, &data, &grid, &searches)?;
            let mut drawn = 0;
            sim.realization(k, &mut replay(&us, &mut drawn)).map(|r| {
                r.values
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>()
            })
        };
        let strict = GaussianPolicies::default();
        let one = bits(collocated(&[&g0], 0.6, 1.0), strict, 0).unwrap();
        assert_eq!(bits(collocated(&[&g0], 0.6, 1.0), strict, 4).unwrap(), one);
        let three = || collocated(&[&g0, &g1, &g2], 0.6, 1.0);
        for (k, g) in [g0, g1, g2].iter().enumerate() {
            let alone = bits(collocated(&[g], 0.6, 1.0), strict, 0).unwrap();
            assert_eq!(bits(three(), strict, k).unwrap(), alone, "realization {k}");
        }
        assert_ne!(bits(three(), strict, 1).unwrap(), one, "the grids differ");
        let too_few = bits(three(), strict, 3).unwrap_err();
        assert!(
            matches!(too_few, Error::InvalidInput { .. })
                && too_few.to_string().contains("realization 4"),
            "{too_few}"
        );
        let reuse = GaussianPolicies {
            too_few_grids: OnTooFewGrids::ReuseLast,
            ..strict
        };
        let last = bits(collocated(&[&g2], 0.6, 1.0), strict, 0).unwrap();
        assert_eq!(bits(three(), reuse, 5).unwrap(), last);

        let c = secondary(&[&g0, &g1, &g2], 0.6, 1.0);
        assert_eq!(c.grid_for(2, OnTooFewGrids::Error).unwrap(), 2);
        assert!(c.grid_for(3, OnTooFewGrids::Error).is_err());
        assert_eq!(c.grid_for(3, OnTooFewGrids::ReuseLast).unwrap(), 2);
        let single = secondary(&[&g0], 0.6, 1.0);
        assert_eq!(single.grid_for(1000, OnTooFewGrids::Error).unwrap(), 0);

        let short = bits(collocated(&[&g0, &g1[..8]], 0.6, 1.0), strict, 0);
        assert!(
            matches!(short, Err(Error::LengthMismatch { .. })),
            "{short:?}"
        );
        let present: Vec<Option<f64>> = g0.iter().copied().map(Some).collect();
        let mut missing = present.clone();
        missing[3] = None;
        let absent = Collocated::new(&[present.clone(), missing], 0.6, 1.0).unwrap_err();
        assert!(absent.to_string().contains("grid 2, node 4"), "{absent}");
        let mut nan = present.clone();
        nan[0] = Some(f64::NAN);
        let not_finite = Collocated::new(&[nan], 0.6, 1.0).unwrap_err();
        assert!(
            not_finite.to_string().contains("grid 1, node 1"),
            "{not_finite}"
        );
        assert!(Collocated::new(&[], 0.6, 1.0).is_err());
        for rho in [1.2, -1.5, f64::NAN] {
            assert!(
                Collocated::new(std::slice::from_ref(&present), rho, 1.0).is_err(),
                "ρ = {rho}"
            );
        }
        for rho in [1.0, -1.0, 0.0] {
            assert!(
                Collocated::new(std::slice::from_ref(&present), rho, 1.0).is_ok(),
                "ρ = {rho}"
            );
        }
        for varred in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                Collocated::new(std::slice::from_ref(&present), 0.6, varred).is_err(),
                "varred {varred}"
            );
        }
    }

    #[test]
    fn a_singular_collocated_system() {
        // D-086 under collocated cokriging: two data at one location are an
        // error by default; GSLIB's prior N(0, 1), the secondary ignored,
        // under its policies.
        let grid = square(1);
        let data = [
            sample(0.0, 1.2, 0.4),
            sample(0.0, 1.2, -0.3),
            sample(1.3, 0.1, -1.1),
        ];
        let searches = search(data_search(10.0, 0, 8), 0.5);
        let build = |policies| {
            GaussianConfig::new(
                model(0.0, 1.0, 4.0),
                collocated(&[&[2.0]], 0.6, 1.0),
                policies,
            )
        };
        let strict = build(GaussianPolicies::default());
        let sim = GaussianSimulation::new(&strict, &data, &grid, &searches).unwrap();
        let err = run(&sim, &[0.5, 0.5]).0.unwrap_err();
        assert!(
            matches!(source(&err), Error::SingularSystem { .. }),
            "{err}"
        );
        let legacy = build(GaussianPolicies::gslib());
        let gslib = GaussianSimulation::new(&legacy, &data, &grid, &searches).unwrap();
        let plan = node_plan(gslib.plan_at(&path_of(&gslib, &[0.5]), 0).unwrap().0);
        assert!(plan.weights.is_empty() && plan.secondary.to_bits() == 0.0_f64.to_bits());
        assert_eq!(plan.sd.to_bits(), 1.0_f64.to_bits());
    }

    /// A simple-kriging configuration in GSLIB's arithmetic and policies,
    /// with sill `sill`.
    fn gslib_config(sill: f64, kriging: GaussianKriging) -> GaussianConfig {
        GaussianConfig::new(model(0.0, sill, 4.0), kriging, GaussianPolicies::gslib())
            .with_arithmetic(NormalArithmetic::Gslib)
    }

    #[test]
    fn the_exact_mode_is_one_acorn_stream() {
        // SG30 (D-093, D-096): realization 1 starts ACORN from the seed,
        // realization k continues where k − 1 ended; with nothing found
        // each node is gauinv(p), N(0, 1) whatever the sill.
        let grid = square(5);
        let searches = search(data_search(0.5, 0, 8), 0.5);
        let cfg = gslib_config(2.5, GaussianKriging::Simple);
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
        let ours: Vec<Vec<Option<u64>>> = sim
            .gslib_stream(69069)
            .unwrap()
            .take(3)
            .map(|r| bits(&r.unwrap()))
            .collect();
        let mut acorn = Acorn::gslib(69069).unwrap();
        let expected: Vec<Vec<Option<u64>>> = (0..3)
            .map(|_| {
                let path = crate::random::gslib_path(&mut acorn, &grid, None).unwrap();
                let mut values = vec![None; grid.len()];
                for node in path {
                    values[node] = Some(gslib_gauinv(acorn.next_acorni()).to_bits());
                }
                values
            })
            .collect();
        assert_eq!(ours, expected);
        assert_ne!(ours[0], ours[1], "the stream continues");
        assert!(sim.gslib_stream(0).is_err(), "ACORN's seed");
    }

    #[test]
    fn nothing_found_variance_is_the_sill_or_gslibs_one() {
        // D-096: N(0, C(0)) by default, N(0, 1) under GSLIB's policy.
        let grid = square(4);
        let searches = search(data_search(0.5, 0, 8), 0.5);
        let us = uniforms(7, 2 * grid.len());
        for (variance, sd) in [
            (NothingFoundVariance::Sill, 2.5_f64.sqrt()),
            (NothingFoundVariance::GslibUnit, 1.0),
        ] {
            let policies = GaussianPolicies {
                nothing_found_variance: variance,
                ..GaussianPolicies::default()
            };
            let cfg = config(model(0.0, 2.5, 4.0), policies);
            let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
            let realization = run(&sim, &us).0.unwrap();
            let path = path_of(&sim, &us);
            for (position, &node) in path.order().iter().enumerate() {
                let z = standard_normal_quantile(us[grid.len() + position]).unwrap();
                assert_eq!(
                    realization.values[node].map(f64::to_bits),
                    Some((sd * z).to_bits()),
                    "{variance:?}, node {node}"
                );
            }
        }
        // GSLIB's collocated rule with nothing found takes the same 1.
        let legacy = gslib_config(2.5, gslib_collocated(&[&[2.0; 16]], 0.6, 1.0));
        let sim = GaussianSimulation::new(&legacy, &[], &grid, &searches).unwrap();
        let plan = node_plan(sim.plan_at(&path_of(&sim, &us), 0).unwrap().0);
        assert_eq!(plan.sd.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn the_stream_stops_after_an_error() {
        // D-093: after a failed realization the stream's position is no
        // longer GSLIB's, so nothing more is yielded.
        let grid = square(3);
        let searches = search(data_search(0.5, 0, 8), 0.5);
        let mut cfg = gslib_config(1.0, gslib_collocated(&[&SECONDARY, &SECONDARY], 0.6, 1.0));
        cfg.policies.too_few_grids = OnTooFewGrids::Error;
        let sim = GaussianSimulation::new(&cfg, &[], &grid, &searches).unwrap();
        let results: Vec<_> = sim.gslib_stream(5).unwrap().take(5).collect();
        assert_eq!(results.len(), 3, "two grids, then an error, then nothing");
        assert!(results[0].is_ok() && results[1].is_ok());
        assert!(matches!(results[2], Err(Error::InvalidInput { .. })));
    }

    #[test]
    fn a_transform_in_another_arithmetic_is_an_error() {
        // D-100: the table, its back-transform and the deviates share one
        // arithmetic.
        let grid = square(2);
        let searches = search(data_search(0.5, 0, 8), 0.5);
        let values = [0.5, 1.0, 2.0, 4.0];
        for (table, deviates, ok) in [
            (NormalArithmetic::Exact, NormalArithmetic::Exact, true),
            (NormalArithmetic::Gslib, NormalArithmetic::Gslib, true),
            (NormalArithmetic::Exact, NormalArithmetic::Gslib, false),
            (NormalArithmetic::Gslib, NormalArithmetic::Exact, false),
        ] {
            let scores =
                ScoreTransform::with_arithmetic(&values, None, ScorePolicies::gslib(), table)
                    .unwrap();
            let transform =
                GaussianTransform::new(scores, Tail::Linear(0.0), Tail::Linear(5.0)).unwrap();
            let cfg = config(model(0.0, 1.0, 4.0), GaussianPolicies::gslib())
                .with_transform(transform)
                .with_arithmetic(deviates);
            let made = GaussianSimulation::new(&cfg, &[], &grid, &searches);
            assert_eq!(made.is_ok(), ok, "{table:?} table, {deviates:?} deviates");
            if let Err(e) = made {
                assert!(matches!(e, Error::InvalidInput { .. }), "{e}");
            }
            // D-102: so do the secondary's scores.
            let kriging = GaussianKriging::Collocated(secondary_in(
                &[&[1.0, 2.0, 2.0, 3.0]],
                0.6,
                1.0,
                table,
            ));
            let collocated =
                GaussianConfig::new(model(0.0, 1.0, 4.0), kriging, GaussianPolicies::gslib())
                    .with_arithmetic(deviates);
            let built = GaussianSimulation::new(&collocated, &[], &grid, &searches);
            assert_eq!(
                built.is_ok(),
                ok,
                "{table:?} secondary, {deviates:?} deviates"
            );
            if let Err(e) = built {
                assert!(matches!(e, Error::InvalidInput { .. }), "{e}");
            }
        }
    }
}
