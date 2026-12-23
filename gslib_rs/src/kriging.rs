//! Kriging estimators: simple, ordinary, and simple cokriging.
//!
//! [`Kriging`] is a kriging configuration, an [`Estimator`] with its model
//! and the [`Policies`] that replace GSLIB's silent coercions (D-064);
//! [`Kriging::solve`] estimates one target from the samples it is given.
//! Choosing a search neighbourhood is the caller's job; [`kt3d`] runs the
//! search and the solve over many targets, as GSLIB's `kt3d` does.
//! [`simple_kriging`] and [`ordinary_kriging`] are the same solves with the
//! default policies.
//!
//! # Singular systems and variances
//!
//! - A system is singular when its reciprocal condition number (1-norm,
//!   estimated, exact near the threshold) is below `n·ε` (D-055, D-067, see
//!   `linalg`): [`Error::SingularSystem`]. Ordinary
//!   kriging borders its variogram matrix with the model's scale (the sill,
//!   or the largest γ in the system for a model without one) rather than 1,
//!   so the test does not depend on the data's units.
//! - Variances are reported as computed, **not clamped** (D-063), as GSLIB
//!   reports them. Rounding can make one slightly negative; one below
//!   `−100·cond(A)·ε·scale` (D-035's bound, `scale` as above) is
//!   [`Error::NegativeVariance`].

use std::num::NonZeroUsize;

use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result, check_lengths};
use crate::geometry::Point3;
use crate::linalg::{Rank, gslib_pivot_singular, solve_general, solve_spd, symmetric_matrix};
use crate::model::{CovarianceModel, VariogramModel};
use crate::num::to_f64;
use crate::sample::Sample;

pub mod drift;
pub mod kt3d;

pub use drift::{
    Drift, DriftBasis, DriftDataRule, DriftFrame, DriftTerm, OnMissingSecondary, Quantity,
    TrendVariance,
};

/// `k` in the rounding bound `k·cond(A)·ε·scale` for variances (D-035, D-063).
const VARIANCE_K: f64 = 100.0;

/// A kriging estimate and its kriging (error) variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// The estimated value.
    pub value: f64,
    /// The kriging variance, as computed (D-063): never below
    /// `−100·cond(A)·ε·scale`, but possibly slightly negative from rounding.
    pub variance: f64,
}

/// A kriging solution: the estimate and the weights that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// The estimate and its variance.
    pub estimate: Estimate,
    /// One weight per sample, in the order given.
    pub weights: Vec<f64>,
    /// One Lagrange multiplier per constraint, in order: empty for simple
    /// kriging; `[μ]` for ordinary kriging, in variogram form (GSLIB's
    /// covariance form reports −μ, D-063); then one per drift term, in
    /// `idrif` order, for the drift's frame.
    pub lagrange: Vec<f64>,
    /// cond₁ of the system as solved (D-055, D-067): LAPACK's estimate, a
    /// lower bound, except within 1000× of the singular threshold, where it
    /// is exact; at most `1/(n·ε)` under the default rank test.
    pub condition: f64,
}

fn dot(a: &DVector<f64>, b: impl IntoIterator<Item = f64>) -> f64 {
    a.iter().zip(b).map(|(w, v)| w * v).sum()
}

/// The variance, unless it is negative beyond rounding and `report` checks
/// it (D-063).
pub(crate) fn checked_variance(
    variance: f64,
    cond: f64,
    scale: f64,
    target: Point3,
    system: &'static str,
    report: VarianceReport,
) -> Result<f64> {
    let bound = VARIANCE_K * cond * f64::EPSILON * scale.abs();
    if report == VarianceReport::Raw || variance >= -bound {
        Ok(variance)
    } else {
        Err(Error::NegativeVariance {
            system,
            target,
            variance,
            bound,
        })
    }
}

/// The estimator and its model.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimator {
    /// Simple kriging around a known stationary mean (GSLIB `ktype = 0`).
    Simple {
        /// The known mean (GSLIB `skmean`).
        mean: f64,
        /// The covariance model.
        model: CovarianceModel,
    },
    /// Simple kriging with a locally varying mean, known at every datum and
    /// at the target (GSLIB `ktype = 2`): `m(x₀) + Σ wᵢ (zᵢ − m(xᵢ))`,
    /// with the simple-kriging weights and variance (D-059).
    LocalMean {
        /// The covariance model (of the residuals).
        model: CovarianceModel,
        /// Which mean each datum's residual uses.
        residuals: LocalMeanResiduals,
        /// What a target without its mean becomes (D-060).
        on_missing: OnMissingSecondary,
    },
    /// Ordinary kriging, an unknown constant mean, or with `drift` terms
    /// kriging with a trend (GSLIB `ktype = 1`). Written in variograms, so
    /// models without a sill work.
    Ordinary {
        /// The variogram model.
        model: VariogramModel,
        /// Drift terms beyond the constant ([`Drift::NONE`] for ordinary
        /// kriging), their frame and the rule for too few data.
        drift: Drift,
    },
}

/// Which mean a datum's residual uses in simple kriging with a locally
/// varying mean (D-059).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LocalMeanResiduals {
    /// Its own: `zᵢ − m(xᵢ)`. The data's means are required.
    #[default]
    DataMeans,
    /// The target's, as GSLIB's `kt3d` (`skmean = extest`, `KT3D.FOR` lines
    /// 975–986): `zᵢ − m(x₀)`. The data's means are not used.
    GslibTargetMean,
}

impl Estimator {
    /// Ordinary kriging without drift terms.
    #[must_use]
    pub const fn ordinary(model: VariogramModel) -> Self {
        Self::Ordinary {
            model,
            drift: Drift::NONE,
        }
    }
}

/// How a singular system is detected (D-055).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SingularTest {
    /// Singular when rcond < n·ε (unit-free).
    #[default]
    Rank,
    /// GSLIB's `ktsol`: rebuild `kt3d`'s matrix (covariances, OK bordered by
    /// `unbias = C(0)`, drift rows in its frame scaled by `resc`) and call it
    /// singular when an elimination pivot has `|p| < 1e-11`. Needs a model
    /// with a sill.
    GslibPivot(GslibSystem),
}

/// What GSLIB's matrix needs beyond the model: the cell size (its drift
/// frame) and the first search radius (its `resc`, `KT3D.FOR` lines
/// 479–483).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GslibSystem {
    cell_size: [f64; 3],
    search_radius: f64,
}

impl GslibSystem {
    /// # Errors
    /// [`Error::InvalidInput`] unless every size and the radius are finite
    /// and positive.
    pub fn new(cell_size: [f64; 3], search_radius: f64) -> Result<Self> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !(cell_size.iter().all(|&s| positive(s)) && positive(search_radius)) {
            return Err(Error::invalid(
                "GSLIB system",
                format!("cell size {cell_size:?} and radius {search_radius} must be positive"),
            ));
        }
        Ok(Self {
            cell_size,
            search_radius,
        })
    }

    /// `resc = 4·radius²/max(covmax, 1e-4)`, or `2·radius/…` when
    /// `radius² < 1`.
    fn resc(&self, covmax: f64) -> f64 {
        let r = self.search_radius;
        let radsqd = r * r;
        let top = if radsqd < 1.0 { 2.0 * r } else { 4.0 * radsqd };
        top / covmax.max(0.0001)
    }
}

/// What happens to a target whose system is singular (D-056).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnSingular {
    /// Fail with [`Error::SingularSystem`].
    #[default]
    Error,
    /// Report the target as unestimated, as GSLIB's `kt3d` writes `UNEST`
    /// (`KT3D.FOR`, line 968).
    Unestimated,
}

impl OnSingular {
    /// Apply the policy to a solve: under [`OnSingular::Unestimated`],
    /// [`Error::SingularSystem`] becomes `None`.
    ///
    /// # Errors
    /// Any other error, and [`Error::SingularSystem`] under
    /// [`OnSingular::Error`].
    pub fn resolve<T>(self, result: Result<T>) -> Result<Option<T>> {
        match (self, result) {
            (_, Ok(v)) => Ok(Some(v)),
            (Self::Unestimated, Err(Error::SingularSystem { .. })) => Ok(None),
            (_, Err(e)) => Err(e),
        }
    }
}

/// How a computed kriging variance is reported (D-063).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VarianceReport {
    /// As computed, but one below `−100·cond(A)·ε·scale` is
    /// [`Error::NegativeVariance`].
    #[default]
    Checked,
    /// Any value, as GSLIB reports it.
    Raw,
}

/// The policies that apply to every estimator (D-064). The defaults fail
/// explicitly; GSLIB's behaviour is opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Policies {
    /// Singular systems (D-056).
    pub on_singular: OnSingular,
    /// How singularity is detected (D-055).
    pub singular_test: SingularTest,
    /// Negative variances (D-063).
    pub variance: VarianceReport,
}

/// GSLIB's squared raw distance below which `kt3d` removes the nugget
/// between a datum and a discretisation point (`EPSLON`, `KT3D.INC`;
/// `KT3D.FOR` lines 805–808).
const GSLIB_BLOCK_COINCIDENCE: f64 = 1e-6;

/// What a kriging estimate refers to (D-057).
#[derive(Debug, Clone, PartialEq)]
pub enum Support {
    /// The value at the target point.
    Point,
    /// The mean over a block centred on the target, discretised by points.
    Block(BlockSupport),
}

/// When the nugget is removed between a datum and a discretisation point
/// (D-057).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlockCoincidence {
    /// Where they coincide by the covariance's own rule (the model's
    /// coincidence test, distance below `geometry::COINCIDENT`).
    #[default]
    Model,
    /// GSLIB's rule: squared raw distance below `1e-6`. Between that and the
    /// model's rule the datum's covariance has no nugget already, so GSLIB
    /// removes it twice (reproduced).
    Gslib,
}

/// A block centred on the target, of size `size`, discretised by
/// `counts` points per axis at the centres of equal sub-cells (GSLIB's
/// `nxdis nydis nzdis`, `KT3D.FOR` lines 528–558).
#[derive(Debug, Clone, PartialEq)]
pub struct BlockSupport {
    size: [f64; 3],
    counts: [NonZeroUsize; 3],
    coincidence: BlockCoincidence,
    /// Offsets of the discretisation points from the centre, x outermost and
    /// z innermost, as GSLIB orders them.
    offsets: Vec<[f64; 3]>,
}

impl BlockSupport {
    /// # Errors
    /// [`Error::InvalidInput`] if a size is not finite and positive, or the
    /// number of points overflows.
    pub fn new(
        size: [f64; 3],
        counts: [NonZeroUsize; 3],
        coincidence: BlockCoincidence,
    ) -> Result<Self> {
        if !size.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(Error::invalid(
                "block size",
                format!("sizes must be finite and positive, got {size:?}"),
            ));
        }
        let [nx, ny, nz] = counts.map(NonZeroUsize::get);
        nx.checked_mul(ny)
            .and_then(|n| n.checked_mul(nz))
            .ok_or_else(|| Error::invalid("block discretisation", "too many points"))?;
        let axis = |length: f64, n: usize| -> Vec<f64> {
            let step = length / to_f64(n);
            (0..n)
                .map(|i| (to_f64(i) + 0.5).mul_add(step, -0.5 * length))
                .collect()
        };
        let [sx, sy, sz] = size;
        let (xs, ys, zs) = (axis(sx, nx), axis(sy, ny), axis(sz, nz));
        let offsets = xs
            .iter()
            .flat_map(|&x| {
                ys.iter()
                    .flat_map(|&y| zs.iter().map(move |&z| [x, y, z]))
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok(Self {
            size,
            counts,
            coincidence,
            offsets,
        })
    }

    /// The block's size along x, y and z.
    #[must_use]
    pub const fn size(&self) -> [f64; 3] {
        self.size
    }

    /// Discretisation points per axis.
    #[must_use]
    pub const fn counts(&self) -> [NonZeroUsize; 3] {
        self.counts
    }

    /// The nugget-removal rule.
    #[must_use]
    pub const fn coincidence(&self) -> BlockCoincidence {
        self.coincidence
    }

    fn points(&self, centre: Point3) -> impl Iterator<Item = Point3> + '_ {
        self.offsets
            .iter()
            .map(move |&[x, y, z]| Point3::new(centre.x + x, centre.y + y, centre.z + z))
    }

    /// γ̄ between a datum and the block: the mean of γ over the
    /// discretisation points, the nugget removed where they coincide.
    fn gamma_to(&self, model: &VariogramModel, datum: Point3, centre: Point3) -> f64 {
        let sum: f64 = self
            .points(centre)
            .map(|p| match self.coincidence {
                BlockCoincidence::Model => model.block_gamma(datum, p),
                BlockCoincidence::Gslib => {
                    let (dx, dy, dz) = (datum.x - p.x, datum.y - p.y, datum.z - p.z);
                    let close = dz.mul_add(dz, dx.mul_add(dx, dy * dy)) < GSLIB_BLOCK_COINCIDENCE;
                    model.gamma(datum, p) + if close { model.nugget() } else { 0.0 }
                }
            })
            .sum();
        sum / to_f64(self.offsets.len())
    }

    /// γ̄(B, B): the mean of γ over all pairs of discretisation points, the
    /// nugget kept at every separation (GSLIB removes it from `C(0)` on the
    /// diagonal, `KT3D.FOR` lines 576–586).
    fn gamma_within(&self, model: &VariogramModel) -> f64 {
        let origin = Point3::new(0.0, 0.0, 0.0);
        let points: Vec<Point3> = self.points(origin).collect();
        let sum: f64 = points
            .iter()
            .map(|&a| points.iter().map(|&b| model.block_gamma(a, b)).sum::<f64>())
            .sum();
        sum / to_f64(points.len() * points.len())
    }
}

/// What a solve needs beyond the data and the model: the support terms
/// (γ to the target, γ̄(B, B)) and the policies that act inside it.
#[derive(Debug, Clone, Copy)]
struct Setup<'a> {
    support: &'a Support,
    /// γ̄(B, B); 0 for a point.
    gamma_within: f64,
    report: VarianceReport,
    test: SingularTest,
}

impl Setup<'_> {
    /// Point support with the default policies (the wrappers').
    const POINT: Setup<'static> = Setup {
        support: &Support::Point,
        gamma_within: 0.0,
        report: VarianceReport::Checked,
        test: SingularTest::Rank,
    };

    fn gamma_to(&self, model: &VariogramModel, datum: Point3, target: Point3) -> f64 {
        match self.support {
            Support::Point => model.gamma(datum, target),
            Support::Block(b) => b.gamma_to(model, datum, target),
        }
    }

    /// The points the estimate averages: the target, or the block's
    /// discretisation.
    fn points(&self, target: Point3) -> Vec<Point3> {
        match self.support {
            Support::Point => vec![target],
            Support::Block(b) => b.points(target).collect(),
        }
    }

    /// Run GSLIB's pivot test on its matrix if the policy asks for it, and
    /// say which rank rule the solve then applies.
    fn rank(
        &self,
        samples: &[Sample],
        target: Point3,
        model: &VariogramModel,
        drift: Option<&Drift>,
        external: Option<&External>,
        system: &'static str,
    ) -> Result<Rank> {
        match self.test {
            SingularTest::Rank => Ok(Rank::Enforce),
            SingularTest::GslibPivot(g) => {
                let a = gslib_matrix(samples, target, model, drift, external, g)?;
                if gslib_pivot_singular(a) {
                    Err(Error::SingularSystem { system })
                } else {
                    Ok(Rank::Report)
                }
            }
        }
    }
}

/// The external drift's values: one per datum, and the target's.
type External = (Vec<f64>, f64);

/// `kt3d`'s kriging matrix (`KT3D.FOR`, lines 763–930) for GSLIB's pivot
/// test: covariances `cmax − γ`, OK's row and column `unbias = cmax`, then
/// each drift term at `x − xloc + 0.5·xsiz`, scaled by `resc`, in `idrif`
/// order, then the external drift scaled by `resce = cmax/max(s(x₀), 1e-4)`
/// (lines 669, 921–929). `drift` is `None` for simple kriging.
fn gslib_matrix(
    samples: &[Sample],
    target: Point3,
    model: &VariogramModel,
    drift: Option<&Drift>,
    external: Option<&External>,
    gslib: GslibSystem,
) -> Result<DMatrix<f64>> {
    let covmax = model.sill().ok_or_else(|| {
        Error::invalid(
            "singular test",
            "GSLIB's pivot test needs a model with a sill (its PMX is not reproduced)",
        )
    })?;
    let n = samples.len();
    let terms: Vec<DriftTerm> = drift
        .map(|d| d.basis().terms().collect())
        .unwrap_or_default();
    let border = usize::from(drift.is_some());
    let size = n + border + terms.len() + usize::from(external.is_some());
    let resc = gslib.resc(covmax);
    let resce = external.map_or(0.0, |(_, at_target)| covmax / at_target.max(0.0001));
    let local: Vec<[f64; 3]> = samples
        .iter()
        .map(|s| drift::gslib_local(s.location(), target, gslib.cell_size))
        .collect();
    let entry = |data: usize, extra: usize| -> f64 {
        if extra < border {
            covmax
        } else {
            let k = extra - border;
            match (terms.get(k), local.get(data)) {
                (Some(t), Some(&u)) => t.eval(u) * resc,
                _ => external
                    .and_then(|(values, _)| values.get(data))
                    .map_or(0.0, |v| v * resce),
            }
        }
    };
    Ok(DMatrix::from_fn(size, size, |i, j| {
        match (samples.get(i), samples.get(j)) {
            (Some(p), Some(q)) => covmax - model.gamma(p.location(), q.location()),
            (Some(_), None) => entry(i, j - n),
            (None, Some(_)) => entry(j, i - n),
            (None, None) => 0.0,
        }
    }))
}

/// A kriging configuration: an estimator with its model, and the policies
/// (D-064). It can only be built valid.
#[derive(Debug, Clone, PartialEq)]
pub struct Kriging {
    estimator: Estimator,
    support: Support,
    policies: Policies,
    /// γ̄(B, B) for a block, 0 for a point (computed once).
    gamma_within: f64,
}

impl Kriging {
    /// # Errors
    /// [`Error::InvalidInput`] if a simple-kriging mean is not finite.
    pub fn new(estimator: Estimator, support: Support, policies: Policies) -> Result<Self> {
        if let Estimator::Simple { mean, .. } = estimator
            && !mean.is_finite()
        {
            return Err(Error::invalid(
                "mean",
                format!("simple kriging needs a finite mean, got {mean}"),
            ));
        }
        if let Estimator::Ordinary { model, drift } = &estimator
            && matches!(drift.quantity(), Quantity::Trend(_))
            && model.sill().is_none()
        {
            return Err(Error::invalid(
                "quantity",
                "the trend's error variance needs a model with a sill",
            ));
        }
        let gamma_within = match (&support, &estimator) {
            (Support::Point, _) => 0.0,
            (
                Support::Block(b),
                Estimator::Simple { model, .. } | Estimator::LocalMean { model, .. },
            ) => b.gamma_within(model.variogram()),
            (Support::Block(b), Estimator::Ordinary { model, .. }) => b.gamma_within(model),
        };
        Ok(Self {
            estimator,
            support,
            policies,
            gamma_within,
        })
    }

    /// The support of the estimate.
    #[must_use]
    pub const fn support(&self) -> &Support {
        &self.support
    }

    /// The estimator and its model.
    #[must_use]
    pub const fn estimator(&self) -> &Estimator {
        &self.estimator
    }

    /// The policies.
    #[must_use]
    pub const fn policies(&self) -> Policies {
        self.policies
    }

    /// Whether the estimator uses a secondary variable (a local mean or an
    /// external drift), so [`Kriging::solve_with`] is needed.
    #[must_use]
    pub const fn needs_secondary(&self) -> bool {
        match &self.estimator {
            Estimator::Simple { .. } => false,
            Estimator::LocalMean { .. } => true,
            Estimator::Ordinary { drift, .. } => drift.external().is_some(),
        }
    }

    /// The policy for a target whose secondary value is missing, for an
    /// estimator that uses one.
    pub(crate) const fn on_missing_target(&self) -> Option<OnMissingSecondary> {
        match &self.estimator {
            Estimator::Simple { .. } => None,
            Estimator::LocalMean { on_missing, .. } => Some(*on_missing),
            Estimator::Ordinary { drift, .. } => drift.external(),
        }
    }

    /// Estimate `target` from `samples`, or `None` if
    /// [`OnSingular::Unestimated`] skips its singular system or
    /// [`DriftDataRule::GslibUnestimated`] skips it for too few data.
    ///
    /// # Errors
    /// - [`Error::InvalidInput`] for ordinary kriging without samples, or an
    ///   estimator that needs secondary values ([`Kriging::solve_with`]);
    /// - [`Error::SingularSystem`] under [`OnSingular::Error`];
    /// - [`Error::NegativeVariance`] under [`VarianceReport::Checked`].
    pub fn solve(&self, samples: &[Sample], target: Point3) -> Result<Option<Solution>> {
        if self.needs_secondary() {
            return Err(Error::invalid(
                "secondary",
                "this estimator needs secondary values: use Kriging::solve_with",
            ));
        }
        self.solve_with(samples, &[], target, None)
    }

    /// [`Kriging::solve`] with a secondary variable: `secondary` holds one
    /// value per sample (the local mean or the external drift), and
    /// `target_secondary` the target's. Estimators that use none ignore
    /// both.
    ///
    /// # Errors
    /// As [`Kriging::solve`], and [`Error::InvalidInput`] if a datum's value
    /// is missing where it is needed, or the target's is missing under
    /// [`OnMissingSecondary::Error`]; [`Error::LengthMismatch`] if
    /// `secondary` does not match `samples`.
    pub fn solve_with(
        &self,
        samples: &[Sample],
        secondary: &[Option<f64>],
        target: Point3,
        target_secondary: Option<f64>,
    ) -> Result<Option<Solution>> {
        let setup = Setup {
            support: &self.support,
            gamma_within: self.gamma_within,
            report: self.policies.variance,
            test: self.policies.singular_test,
        };
        let solved = match &self.estimator {
            Estimator::Simple { mean, model } => {
                simple_solution(samples, target, model, *mean, setup)
            }
            Estimator::LocalMean {
                model,
                residuals,
                on_missing,
            } => {
                let Some(m0) = target_value(target_secondary, *on_missing, target)? else {
                    return Ok(None);
                };
                let residual: Vec<Sample> = match residuals {
                    LocalMeanResiduals::GslibTargetMean => samples
                        .iter()
                        .map(|s| Sample::new(s.location(), s.value() - m0))
                        .collect::<Result<_>>()?,
                    LocalMeanResiduals::DataMeans => {
                        let means = data_values(secondary, samples.len())?;
                        samples
                            .iter()
                            .zip(means)
                            .map(|(s, m)| Sample::new(s.location(), s.value() - m))
                            .collect::<Result<_>>()?
                    }
                };
                simple_solution(&residual, target, model, 0.0, setup).map(|mut sol| {
                    sol.estimate.value += m0;
                    sol
                })
            }
            Estimator::Ordinary { model, drift } => {
                let external = match drift.external() {
                    None => None,
                    Some(on_missing) => {
                        let Some(at_target) = target_value(target_secondary, on_missing, target)?
                        else {
                            return Ok(None);
                        };
                        Some((data_values(secondary, samples.len())?, at_target))
                    }
                };
                let n = samples.len();
                if drift.data_rule() == DriftDataRule::GslibUnestimated
                    && (1..=drift.constraints()).contains(&n)
                {
                    return Ok(None);
                }
                ordinary_solution(samples, target, model, drift, external.as_ref(), setup)
            }
        };
        self.policies.on_singular.resolve(solved)
    }
}

/// The target's secondary value, `None` if it is missing and the policy
/// skips the target.
pub(crate) fn target_value(
    value: Option<f64>,
    on_missing: OnMissingSecondary,
    target: Point3,
) -> Result<Option<f64>> {
    match (value, on_missing) {
        (Some(v), _) => Ok(Some(v)),
        (None, OnMissingSecondary::Unestimated) => Ok(None),
        (None, OnMissingSecondary::Error) => Err(Error::invalid(
            "secondary",
            format!("no secondary value at the target {target:?}"),
        )),
    }
}

/// Every datum's secondary value; a missing one is an error (D-060).
fn data_values(secondary: &[Option<f64>], n: usize) -> Result<Vec<f64>> {
    check_lengths("samples and secondary values", n, secondary.len())?;
    secondary
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.ok_or_else(|| {
                Error::invalid("secondary", format!("datum {i} has no secondary value"))
            })
        })
        .collect()
}

/// Simple kriging around a known stationary `mean`.
///
/// Solves C·w = c and returns `mean + Σ wᵢ(zᵢ − mean)` with variance
/// `C(0) − wᵀc`. With no samples, returns the mean and the sill.
///
/// # Errors
/// - [`Error::SingularSystem`] if the covariance matrix is not positive
///   definite or is numerically singular (typically two samples at the same
///   location);
/// - [`Error::NegativeVariance`] if the variance is negative beyond rounding.
pub fn simple_kriging(
    samples: &[Sample],
    target: Point3,
    model: &CovarianceModel,
    mean: f64,
) -> Result<Estimate> {
    simple_kriging_solution(samples, target, model, mean).map(|s| s.estimate)
}

/// [`simple_kriging`], also returning the weights.
///
/// # Errors
/// As [`simple_kriging`].
pub fn simple_kriging_solution(
    samples: &[Sample],
    target: Point3,
    model: &CovarianceModel,
    mean: f64,
) -> Result<Solution> {
    simple_solution(samples, target, model, mean, Setup::POINT)
}

/// Simple kriging in covariances: `C(x, y) = sill − γ(x, y)`, so for a block
/// `c̄ᵢ = sill − γ̄(xᵢ, B)` and `C̄(B, B) = sill − γ̄(B, B)`.
fn simple_solution(
    samples: &[Sample],
    target: Point3,
    model: &CovarianceModel,
    mean: f64,
    setup: Setup<'_>,
) -> Result<Solution> {
    let rank = setup.rank(samples, target, model.variogram(), None, None, "simple")?;
    let a = symmetric_matrix(samples, |p, q| model.covariance(p.location(), q.location()));
    let sill = model.sill();
    let c = DVector::from_iterator(
        samples.len(),
        samples
            .iter()
            .map(|s| sill - setup.gamma_to(model.variogram(), s.location(), target)),
    );
    let solved = solve_spd(a, &c, "simple", rank)?;
    let w = solved.x;
    let variance = checked_variance(
        (sill - setup.gamma_within) - w.dot(&c),
        solved.cond,
        model.sill(),
        target,
        "simple",
        setup.report,
    )?;
    Ok(Solution {
        estimate: Estimate {
            value: mean + dot(&w, samples.iter().map(|s| s.value() - mean)),
            variance,
        },
        weights: w.iter().copied().collect(),
        lagrange: Vec::new(),
        condition: solved.cond,
    })
}

/// Ordinary kriging: unknown constant mean, weights constrained to sum to one.
///
/// Written in variograms, so it also works for models without a sill (power
/// model). Solves `Σⱼ wⱼ γᵢⱼ + μ = γᵢ₀`, `Σ wᵢ = 1`; variance is
/// `Σ wᵢ γᵢ₀ + μ`.
///
/// # Errors
/// - [`Error::InvalidInput`] if `samples` is empty (the mean is unknown);
/// - [`Error::SingularSystem`] if the system is singular or numerically
///   singular;
/// - [`Error::NegativeVariance`] if the variance is negative beyond rounding.
pub fn ordinary_kriging(
    samples: &[Sample],
    target: Point3,
    model: &VariogramModel,
) -> Result<Estimate> {
    ordinary_kriging_solution(samples, target, model).map(|s| s.estimate)
}

/// [`ordinary_kriging`], also returning the weights and μ.
///
/// # Errors
/// As [`ordinary_kriging`].
pub fn ordinary_kriging_solution(
    samples: &[Sample],
    target: Point3,
    model: &VariogramModel,
) -> Result<Solution> {
    ordinary_solution(samples, target, model, &Drift::NONE, None, Setup::POINT)
}

/// Ordinary kriging and kriging with a trend, in variograms:
/// `Σⱼ wⱼ γᵢⱼ + Σₖ μₖ fₖ(xᵢ) = γ̄(xᵢ, B)`, `Σᵢ wᵢ fₖ(xᵢ) = f̄ₖ(B)`, variance
/// `Σ wᵢ γ̄(xᵢ, B) + Σ μₖ f̄ₖ(B) − γ̄(B, B)`, with `f₀ = 1` and the drift
/// terms in the drift's frame (γ̄ is γ for a point, and γ̄(B, B) = 0).
///
/// Every constraint column is scaled to the matrix's scale `s` (the sill,
/// or the largest γ for a model without one): `f₀` by `s`, as GSLIB's
/// `unbias`, and each drift term by `s / maxᵢ |fₖ(xᵢ)|`. Scaling changes the
/// multipliers, which are scaled back, not the weights, and keeps the rank
/// test (D-055) unit-free.
fn ordinary_solution(
    samples: &[Sample],
    target: Point3,
    model: &VariogramModel,
    drift: &Drift,
    external: Option<&External>,
    setup: Setup<'_>,
) -> Result<Solution> {
    if samples.is_empty() {
        return Err(Error::invalid(
            "samples",
            "ordinary kriging needs at least one sample",
        ));
    }
    let system = match (drift.basis().is_empty(), external.is_some()) {
        (_, true) => "external drift",
        (false, false) => "trend",
        (true, false) => "ordinary",
    };
    let rank = setup.rank(samples, target, model, Some(drift), external, system)?;
    let n = samples.len();
    let trend = match drift.quantity() {
        Quantity::Value => None,
        Quantity::Trend(v) => Some(v),
    };
    // Estimating the trend, the data rows of the right-hand side are zero.
    let rhs_gamma: Vec<f64> = samples
        .iter()
        .map(|s| {
            if trend.is_some() {
                0.0
            } else {
                setup.gamma_to(model, s.location(), target)
            }
        })
        .collect();
    let gamma = symmetric_matrix(samples, |p, q| model.gamma(p.location(), q.location()));
    let scale = model
        .sill()
        .unwrap_or_else(|| gamma.iter().chain(&rhs_gamma).copied().fold(0.0, f64::max));
    let border = if scale > 0.0 { scale } else { 1.0 };
    let columns = constraint_columns(samples, target, drift, external, &setup);
    let factors: Vec<f64> = columns
        .iter()
        .map(|(col, _)| {
            let max = col.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            if max.is_finite() && max > 0.0 {
                border / max
            } else {
                1.0
            }
        })
        .collect();
    let size = n + columns.len();
    // Γ itself, for the trend's error variance.
    let gamma_lhs = trend.map(|_| gamma.clone());
    let mut lhs = gamma.resize(size, size, 0.0);
    for (k, ((col, _), &factor)) in columns.iter().zip(&factors).enumerate() {
        for (i, v) in col.iter().enumerate() {
            if let Some(e) = lhs.get_mut((i, n + k)) {
                *e = v * factor;
            }
            if let Some(e) = lhs.get_mut((n + k, i)) {
                *e = v * factor;
            }
        }
    }
    let rhs: Vec<f64> = rhs_gamma
        .iter()
        .copied()
        .chain(columns.iter().zip(&factors).map(|((_, r), f)| r * f))
        .collect();
    let solved = solve_general(lhs, &DVector::from_column_slice(&rhs), system, rank)?;
    let weights = solved.x.rows(0, n).into_owned();
    let multipliers: Vec<f64> = solved.x.iter().skip(n).copied().collect();
    let constraint_term: f64 = multipliers
        .iter()
        .zip(rhs.iter().skip(n))
        .map(|(u, r)| u * r)
        .sum();
    let computed = match (trend, gamma_lhs.as_ref()) {
        (Some(v), Some(g)) => trend_variance(&weights, g, model, v, setup.gamma_within),
        _ => dot(&weights, rhs_gamma) + constraint_term - setup.gamma_within,
    };
    let variance = checked_variance(computed, solved.cond, border, target, system, setup.report)?;
    Ok(Solution {
        estimate: Estimate {
            value: dot(&weights, samples.iter().map(Sample::value)),
            variance,
        },
        weights: weights.iter().copied().collect(),
        lagrange: multipliers
            .iter()
            .zip(&factors)
            .map(|(u, f)| u * f)
            .collect(),
        condition: solved.cond,
    })
}

/// The constraint columns of OK and KT: `f₀ = 1`, each drift term at the
/// data with its mean over the support's points, then the external drift
/// at the data with the target's value (GSLIB uses the target cell's value
/// for a block too, `KT3D.FOR` line 927).
fn constraint_columns(
    samples: &[Sample],
    target: Point3,
    drift: &Drift,
    external: Option<&External>,
    setup: &Setup<'_>,
) -> Vec<(Vec<f64>, f64)> {
    let points = setup.points(target);
    let mut columns: Vec<(Vec<f64>, f64)> = vec![(vec![1.0; samples.len()], 1.0)];
    for term in drift.basis().terms() {
        let at_data: Vec<f64> = samples
            .iter()
            .map(|s| term.eval(drift.frame_coordinates(s.location(), target)))
            .collect();
        let at_support = points
            .iter()
            .map(|&p| term.eval(drift.frame_coordinates(p, target)))
            .sum::<f64>()
            / to_f64(points.len());
        columns.push((at_data, at_support));
    }
    if let Some((values, at_target)) = external {
        columns.push((values.clone(), *at_target));
    }
    columns
}

/// The variance when estimating the trend (D-061): the error variance
/// `wᵀCw = s·(Σw)² − wᵀΓw` (with `C = s − Γ`; `Kriging::new` checked that the
/// model has a sill `s`), plus `C̄(B, B) = s − γ̄(B, B)` for GSLIB's.
fn trend_variance(
    weights: &DVector<f64>,
    gamma: &DMatrix<f64>,
    model: &VariogramModel,
    variance: TrendVariance,
    gamma_within: f64,
) -> f64 {
    let sill = model.sill().unwrap_or(f64::NAN);
    let sum: f64 = weights.iter().sum();
    let error = (sill * sum).mul_add(sum, -weights.dot(&(gamma * weights)));
    match variance {
        TrendVariance::Error => error,
        TrendVariance::Gslib => (sill - gamma_within) + error,
    }
}

/// The three models simple cokriging needs.
#[derive(Debug, Clone, PartialEq)]
pub struct CokrigingModel {
    /// Primary–primary covariance.
    pub primary: CovarianceModel,
    /// Primary–secondary cross-covariance.
    pub cross: CovarianceModel,
    /// Secondary–secondary covariance.
    pub secondary: CovarianceModel,
}

/// Stationary means of the primary and secondary variables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Means {
    /// Mean of the primary variable.
    pub primary: f64,
    /// Mean of the secondary variable.
    pub secondary: f64,
}

/// Simple cokriging of the primary variable from primary and secondary
/// samples (no unbiasedness constraints).
///
/// # Errors
/// - [`Error::SingularSystem`] if the joint covariance matrix is not positive
///   definite or is numerically singular, e.g. the cross-covariance is too
///   strong for the direct models;
/// - [`Error::NegativeVariance`] if the variance is negative beyond rounding,
///   e.g. the cross-covariance is too strong for the direct models at the
///   target.
pub fn simple_cokriging(
    primary: &[Sample],
    secondary: &[Sample],
    target: Point3,
    model: &CokrigingModel,
    means: Means,
) -> Result<Estimate> {
    #[derive(Clone, Copy)]
    enum Var {
        Primary,
        Secondary,
    }
    let all: Vec<(Var, Sample)> = primary
        .iter()
        .map(|&s| (Var::Primary, s))
        .chain(secondary.iter().map(|&s| (Var::Secondary, s)))
        .collect();
    let cov = |a: Var, b: Var| match (a, b) {
        (Var::Primary, Var::Primary) => &model.primary,
        (Var::Secondary, Var::Secondary) => &model.secondary,
        (Var::Primary, Var::Secondary) | (Var::Secondary, Var::Primary) => &model.cross,
    };
    let a = symmetric_matrix(&all, |&(va, sa), &(vb, sb)| {
        cov(va, vb).covariance(sa.location(), sb.location())
    });
    let c = DVector::from_iterator(
        all.len(),
        all.iter()
            .map(|&(v, s)| cov(Var::Primary, v).covariance(s.location(), target)),
    );
    let solved = solve_spd(a, &c, "cokriging", Rank::Enforce)?;
    let w = solved.x;
    let variance = checked_variance(
        model.primary.sill() - w.dot(&c),
        solved.cond,
        model.primary.sill(),
        target,
        "cokriging",
        VarianceReport::Checked,
    )?;
    let residuals = all.iter().map(|&(v, s)| match v {
        Var::Primary => s.value() - means.primary,
        Var::Secondary => s.value() - means.secondary,
    });
    Ok(Estimate {
        value: means.primary + dot(&w, residuals),
        variance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Kind, Structure};
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    const EPS: f64 = 1e-10;

    fn s(x: f64, v: f64) -> Sample {
        Sample::new(Point3::new(x, 0.0, 0.0), v).unwrap()
    }
    fn at(x: f64) -> Point3 {
        Point3::new(x, 0.0, 0.0)
    }
    fn exp_model(sill: f64, range: f64) -> VariogramModel {
        VariogramModel::new(
            0.0,
            vec![Structure::isotropic(Kind::Exponential, sill, range).unwrap()],
        )
        .unwrap()
    }
    fn exp_cov(sill: f64, range: f64) -> CovarianceModel {
        CovarianceModel::try_from(exp_model(sill, range)).unwrap()
    }
    fn zero_cov() -> CovarianceModel {
        CovarianceModel::try_from(VariogramModel::cross(0.0, vec![]).unwrap()).unwrap()
    }

    #[test]
    fn sk_is_exact_at_data() {
        let e = simple_kriging(
            &[s(0.0, 12.0), s(1.0, 14.0)],
            at(1.0),
            &exp_cov(1.0, 3.0),
            10.0,
        )
        .unwrap();
        assert_abs_diff_eq!(e.value, 14.0, epsilon = EPS);
        assert_abs_diff_eq!(e.variance, 0.0, epsilon = EPS);
    }

    #[test]
    fn sk_reverts_to_mean_and_sill_far_away() {
        let e = simple_kriging(
            &[s(0.0, 12.0), s(1.0, 14.0)],
            at(1000.0),
            &exp_cov(2.0, 3.0),
            10.0,
        )
        .unwrap();
        assert_abs_diff_eq!(e.value, 10.0, epsilon = EPS);
        assert_abs_diff_eq!(e.variance, 2.0, epsilon = EPS);
    }

    #[test]
    fn sk_single_datum_closed_form() {
        // w = C(h)/C(0); variance = C(0) − C(h)²/C(0).
        let model = exp_cov(1.0, 3.0);
        let ch = model.covariance(at(0.0), at(1.0));
        let e = simple_kriging(&[s(0.0, 12.0)], at(1.0), &model, 10.0).unwrap();
        assert_abs_diff_eq!(e.value, 10.0 + ch * 2.0, epsilon = EPS);
        assert_abs_diff_eq!(e.variance, 1.0 - ch * ch, epsilon = EPS);
    }

    #[test]
    fn sk_with_no_data_is_the_prior() {
        let e = simple_kriging(&[], at(0.0), &exp_cov(3.0, 1.0), 5.0).unwrap();
        assert_abs_diff_eq!(e.value, 5.0);
        assert_abs_diff_eq!(e.variance, 3.0);
    }

    #[test]
    fn duplicate_locations_are_an_error_not_a_fallback() {
        let r = simple_kriging(
            &[s(0.0, 1.0), s(0.0, 2.0)],
            at(0.5),
            &exp_cov(1.0, 3.0),
            0.0,
        );
        assert!(matches!(r, Err(Error::SingularSystem { .. })), "{r:?}");
    }

    #[test]
    fn ok_constant_data() {
        let samples = [s(0.0, 5.0), s(1.0, 5.0), s(3.0, 5.0)];
        let e = ordinary_kriging(&samples, at(0.4), &exp_model(1.0, 3.0)).unwrap();
        assert_abs_diff_eq!(e.value, 5.0, epsilon = EPS);
    }

    #[test]
    fn ok_midpoint_gets_equal_weights() {
        let e =
            ordinary_kriging(&[s(0.0, 1.0), s(1.0, 2.0)], at(0.5), &exp_model(1.0, 3.0)).unwrap();
        assert_abs_diff_eq!(e.value, 1.5, epsilon = EPS);
    }

    #[test]
    fn ok_single_datum_variance_is_twice_the_sill_far_away() {
        // Var(Z0 − Z1) = 2σ² when Z0 and Z1 are uncorrelated.
        let e = ordinary_kriging(&[s(0.0, 7.0)], at(1e6), &exp_model(1.5, 3.0)).unwrap();
        assert_abs_diff_eq!(e.value, 7.0, epsilon = EPS);
        assert_abs_diff_eq!(e.variance, 3.0, epsilon = 1e-9);
    }

    #[test]
    fn ok_works_with_power_model() {
        let m = VariogramModel::new(
            0.0,
            vec![Structure::isotropic(Kind::Power { exponent: 1.0 }, 1.0, 1.0).unwrap()],
        )
        .unwrap();
        let e = ordinary_kriging(&[s(0.0, 1.0), s(2.0, 3.0)], at(1.0), &m).unwrap();
        assert_abs_diff_eq!(e.value, 2.0, epsilon = EPS);
    }

    #[test]
    fn ok_needs_data() {
        assert!(
            ordinary_kriging(&[], at(0.0), &exp_model(1.0, 1.0)).is_err(),
            "no data"
        );
    }

    #[test]
    fn cokriging_without_secondary_equals_sk() {
        let primary = [s(0.0, 12.0), s(2.0, 9.0)];
        let model = CokrigingModel {
            primary: exp_cov(1.0, 3.0),
            cross: zero_cov(),
            secondary: exp_cov(1.0, 3.0),
        };
        let means = Means {
            primary: 10.0,
            secondary: 0.0,
        };
        let ck = simple_cokriging(&primary, &[], at(1.0), &model, means).unwrap();
        let sk = simple_kriging(&primary, at(1.0), &model.primary, 10.0).unwrap();
        assert_abs_diff_eq!(ck.value, sk.value, epsilon = EPS);
        assert_abs_diff_eq!(ck.variance, sk.variance, epsilon = EPS);
    }

    #[test]
    fn uncorrelated_secondary_gets_zero_weight() {
        let primary = [s(0.0, 12.0)];
        let secondary = [s(1.0, 100.0)];
        let model = CokrigingModel {
            primary: exp_cov(1.0, 3.0),
            cross: zero_cov(),
            secondary: exp_cov(1.0, 3.0),
        };
        let means = Means {
            primary: 10.0,
            secondary: 50.0,
        };
        let ck = simple_cokriging(&primary, &secondary, at(1.0), &model, means).unwrap();
        let sk = simple_kriging(&primary, at(1.0), &model.primary, 10.0).unwrap();
        assert_abs_diff_eq!(ck.value, sk.value, epsilon = EPS);
    }

    #[test]
    fn correlated_secondary_pulls_estimate() {
        let model = CokrigingModel {
            primary: exp_cov(1.0, 3.0),
            cross: CovarianceModel::try_from(
                VariogramModel::cross(
                    0.0,
                    vec![Structure::isotropic(Kind::Exponential, 0.8, 3.0).unwrap()],
                )
                .unwrap(),
            )
            .unwrap(),
            secondary: exp_cov(1.0, 3.0),
        };
        let means = Means {
            primary: 0.0,
            secondary: 0.0,
        };
        let e = simple_cokriging(&[], &[s(0.0, 1.0)], at(0.0), &model, means).unwrap();
        // Secondary at the target with correlation 0.8 ⇒ estimate 0.8, variance 1 − 0.64.
        assert_abs_diff_eq!(e.value, 0.8, epsilon = EPS);
        assert_abs_diff_eq!(e.variance, 0.36, epsilon = EPS);
    }

    #[test]
    fn solutions_report_their_weights() {
        let samples = [s(0.0, 1.0), s(10.0, 3.0)];
        let ok = ordinary_kriging_solution(&samples, at(5.0), &exp_model(1.0, 30.0)).unwrap();
        assert_abs_diff_eq!(ok.weights.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(ok.weights[0], 0.5, epsilon = 1e-12);
        assert_eq!(ok.lagrange.len(), 1);
        assert_eq!(
            ok.estimate,
            ordinary_kriging(&samples, at(5.0), &exp_model(1.0, 30.0)).unwrap()
        );
        let sk = simple_kriging_solution(&samples, at(5.0), &exp_cov(1.0, 30.0), 2.0).unwrap();
        assert_eq!(sk.weights.len(), 2);
        assert!(sk.lagrange.is_empty(), "SK has no constraint");
        let value: f64 = sk.weights[1].mul_add(1.0, sk.weights[0].mul_add(-1.0, 2.0));
        assert_abs_diff_eq!(sk.estimate.value, value, epsilon = 1e-12);
    }

    fn cross_cov(contribution: f64) -> CovarianceModel {
        CovarianceModel::try_from(
            VariogramModel::cross(
                0.0,
                vec![Structure::isotropic(Kind::Exponential, contribution, 3.0).unwrap()],
            )
            .unwrap(),
        )
        .unwrap()
    }

    /// K20 (D-063), and the regression test for the removed clamp: a cross
    /// covariance stronger than the direct ones (|ρ| = 1.2 > 1) gives
    /// `1 − 1.2²/1 = −0.44`, which used to be reported as 0.
    #[test]
    fn inconsistent_cross_model_is_a_negative_variance_error() {
        let model = CokrigingModel {
            primary: exp_cov(1.0, 3.0),
            cross: cross_cov(1.2),
            secondary: exp_cov(1.0, 3.0),
        };
        let means = Means {
            primary: 0.0,
            secondary: 0.0,
        };
        let r = simple_cokriging(&[], &[s(0.0, 1.0)], at(0.0), &model, means);
        match r {
            Err(Error::NegativeVariance {
                variance, bound, ..
            }) => {
                assert_abs_diff_eq!(variance, -0.44, epsilon = 1e-12);
                assert!(bound > 0.0 && bound < 1e-10, "bound {bound}");
            }
            other => panic!("expected NegativeVariance, got {other:?}"),
        }
    }

    /// K20 (`Raw`, D-063): the legacy report passes any value; the default
    /// rejects one beyond the bound and keeps one within it.
    #[test]
    fn variance_report_policies() {
        let t = at(0.0);
        let check = |v, report| checked_variance(v, 10.0, 2.0, t, "t", report);
        let bound = 100.0 * 10.0 * f64::EPSILON * 2.0;
        assert!(
            matches!(
                check(-1.0, VarianceReport::Checked),
                Err(Error::NegativeVariance { .. })
            ),
            "beyond the bound"
        );
        assert_abs_diff_eq!(check(-1.0, VarianceReport::Raw).unwrap(), -1.0);
        assert_abs_diff_eq!(
            check(-0.5 * bound, VarianceReport::Checked).unwrap(),
            -0.5 * bound
        );
        assert!(
            check(-2.0 * bound, VarianceReport::Checked).is_err(),
            "just beyond"
        );
        assert!(check(f64::NAN, VarianceReport::Checked).is_err(), "NaN");
    }

    /// Rounding noise is reported as computed, not clamped and not an error.
    #[test]
    fn variance_at_a_datum_is_reported_unclamped() {
        let samples = [s(0.0, 1.0), s(1.0, 2.0), s(2.5, 0.5)];
        let model = exp_model(1.0, 3.0);
        for t in [0.0, 1.0, 2.5] {
            let e = ordinary_kriging(&samples, at(t), &model).unwrap();
            assert_abs_diff_eq!(e.variance, 0.0, epsilon = 1e-12);
        }
    }

    /// K1 (D-055): two data that nearly coincide, with no nugget, make the
    /// system numerically singular although its factorisations succeed.
    #[test]
    fn near_coincident_data_without_nugget_are_singular() {
        let model = VariogramModel::new(
            0.0,
            vec![Structure::isotropic(Kind::Gaussian, 1.0, 10.0).unwrap()],
        )
        .unwrap();
        let near = [s(0.0, 1.0), s(1e-9, 2.0)];
        let ok = ordinary_kriging(&near, at(0.5), &model);
        assert!(matches!(ok, Err(Error::SingularSystem { .. })), "{ok:?}");
        let cov = CovarianceModel::try_from(model).unwrap();
        let sk = simple_kriging(&near, at(0.5), &cov, 0.0);
        assert!(matches!(sk, Err(Error::SingularSystem { .. })), "{sk:?}");
    }

    fn scaled_model(kind: Kind, nugget: f64, sill: f64, range: f64) -> VariogramModel {
        VariogramModel::new(
            nugget,
            vec![Structure::isotropic(kind, sill, range).unwrap()],
        )
        .unwrap()
    }

    proptest! {
        /// K3 (D-055): multiplying the data by k and the model's variances by
        /// k² changes neither which systems are singular nor the weights. k is
        /// a power of two (up to 2²¹ ≈ 2·10⁶), so scaling is exact and the
        /// property tests the formulation (the bordered matrix), not rounding
        /// at the threshold.
        #[test]
        fn rank_test_and_weights_are_unit_free(
            xs in prop::collection::vec(-50.0..50.0_f64, 1..8),
            values in prop::collection::vec(-10.0..10.0_f64, 8),
            nugget in prop_oneof![Just(0.0), 0.0..0.5_f64],
            gaussian in any::<bool>(),
            target in -60.0..60.0_f64,
            exp in -7_i32..=7,
        ) {
            let k = 2f64.powi(3 * exp);
            let kind = if gaussian { Kind::Gaussian } else { Kind::Spherical };
            let base = scaled_model(kind, nugget, 1.0, 30.0);
            let big = scaled_model(kind, nugget * k * k, k * k, 30.0);
            let data: Vec<Sample> = xs.iter().zip(&values).map(|(&x, &v)| s(x, v)).collect();
            let data_k: Vec<Sample> = xs.iter().zip(&values).map(|(&x, &v)| s(x, v * k)).collect();
            let a = ordinary_kriging_solution(&data, at(target), &base);
            let b = ordinary_kriging_solution(&data_k, at(target), &big);
            prop_assert_eq!(a.is_ok(), b.is_ok(), "{:?} vs {:?}", a, b);
            if let (Ok(a), Ok(b)) = (a, b) {
                for (wa, wb) in a.weights.iter().zip(&b.weights) {
                    prop_assert!((wa - wb).abs() <= 1e-6 * wa.abs().max(1.0), "{} vs {}", wa, wb);
                }
            }
            let ca = CovarianceModel::try_from(base).unwrap();
            let cb = CovarianceModel::try_from(big).unwrap();
            let sa = simple_kriging_solution(&data, at(target), &ca, 0.0);
            let sb = simple_kriging_solution(&data_k, at(target), &cb, 0.0);
            prop_assert_eq!(sa.is_ok(), sb.is_ok(), "{:?} vs {:?}", sa, sb);
        }
    }

    fn counts(n: [usize; 3]) -> [NonZeroUsize; 3] {
        n.map(|k| NonZeroUsize::new(k).unwrap())
    }

    fn block(size: [f64; 3], n: [usize; 3], rule: BlockCoincidence) -> Support {
        Support::Block(BlockSupport::new(size, counts(n), rule).unwrap())
    }

    fn nugget_model() -> VariogramModel {
        VariogramModel::new(
            0.2,
            vec![Structure::isotropic(Kind::Spherical, 0.8, 20.0).unwrap()],
        )
        .unwrap()
    }

    fn data_2d() -> Vec<Sample> {
        [
            (1.0, 2.0, 1.5),
            (9.0, 1.0, 2.5),
            (4.0, 8.0, 0.5),
            (12.0, 11.0, 3.0),
            (7.3, 5.1, 1.0),
        ]
        .into_iter()
        .map(|(x, y, v)| Sample::new(Point3::new(x, y, 0.0), v).unwrap())
        .collect()
    }

    fn both(support: &Support) -> [Kriging; 2] {
        let m = nugget_model();
        [
            Kriging::new(
                Estimator::Simple {
                    mean: 1.7,
                    model: CovarianceModel::try_from(m.clone()).unwrap(),
                },
                support.clone(),
                Policies::default(),
            )
            .unwrap(),
            Kriging::new(Estimator::ordinary(m), support.clone(), Policies::default()).unwrap(),
        ]
    }

    #[test]
    fn block_support_validates_and_orders_points_like_gslib() {
        let ok = BlockSupport::new([2.0, 4.0, 1.0], counts([2, 2, 1]), BlockCoincidence::Model);
        let b = ok.unwrap();
        // x outermost, z innermost (KT3D.FOR lines 542-556).
        assert_eq!(
            b.offsets,
            vec![
                [-0.5, -1.0, 0.0],
                [-0.5, 1.0, 0.0],
                [0.5, -1.0, 0.0],
                [0.5, 1.0, 0.0]
            ]
        );
        for bad in [[0.0, 1.0, 1.0], [1.0, -1.0, 1.0], [f64::NAN, 1.0, 1.0]] {
            assert!(
                BlockSupport::new(bad, counts([1, 1, 1]), BlockCoincidence::Model).is_err(),
                "{bad:?}"
            );
        }
    }

    /// K7 (D-057): a 1×1×1 block has the point's weights and estimate; its
    /// variance is the point's minus the nugget (C̄(B, B) = C(0) − c₀).
    #[test]
    fn one_point_block_is_point_kriging_without_the_nugget() {
        let data = data_2d();
        let t = Point3::new(6.0, 6.0, 0.0);
        let one = block([4.0, 4.0, 1.0], [1, 1, 1], BlockCoincidence::Model);
        for (p, b) in both(&Support::Point).iter().zip(both(&one).iter()) {
            let (p, b) = (
                p.solve(&data, t).unwrap().unwrap(),
                b.solve(&data, t).unwrap().unwrap(),
            );
            for (wp, wb) in p.weights.iter().zip(&b.weights) {
                assert_abs_diff_eq!(wp, wb, epsilon = 1e-13);
            }
            assert_abs_diff_eq!(p.estimate.value, b.estimate.value, epsilon = 1e-13);
            assert_abs_diff_eq!(
                p.estimate.variance - b.estimate.variance,
                0.2,
                epsilon = 1e-13
            );
        }
    }

    /// K9 (D-057): with no datum on a discretisation point, block weights
    /// and estimate are the means of point kriging at the points.
    #[test]
    fn block_kriging_is_the_mean_of_point_kriging() {
        let data = data_2d();
        let t = Point3::new(6.0, 6.0, 0.5);
        let size = [4.0, 3.0, 2.0];
        let n = [3, 2, 2];
        let b = BlockSupport::new(size, counts(n), BlockCoincidence::Model).unwrap();
        let points: Vec<Point3> = b.points(t).collect();
        for (pk, bk) in both(&Support::Point)
            .iter()
            .zip(both(&Support::Block(b)).iter())
        {
            let blk = bk.solve(&data, t).unwrap().unwrap();
            let pts: Vec<Solution> = points
                .iter()
                .map(|&p| pk.solve(&data, p).unwrap().unwrap())
                .collect();
            let m = to_f64(pts.len());
            for (i, w) in blk.weights.iter().enumerate() {
                let mean = pts.iter().map(|s| s.weights[i]).sum::<f64>() / m;
                assert!(
                    (w - mean).abs() <= 1e-12 * mean.abs().max(1.0),
                    "weight {i}: {w} vs {mean}"
                );
            }
            let mean = pts.iter().map(|s| s.estimate.value).sum::<f64>() / m;
            assert!(
                (blk.estimate.value - mean).abs() <= 1e-12 * mean.abs(),
                "estimate"
            );
        }
    }

    /// D-057: a datum exactly on a discretisation point loses its nugget there
    /// under both rules (once): γ̄ is the mean of `c₀ + γₛ`, not of γ (which is
    /// 0 at the coincident point).
    #[test]
    fn coincident_datum_loses_the_nugget_once() {
        let target = Point3::new(6.0, 6.0, 0.0);
        let datum = Point3::new(5.0, 5.0, 0.0);
        let model = nugget_model();
        let size = [4.0, 4.0, 1.0];
        let rule = |r| BlockSupport::new(size, counts([2, 2, 1]), r).unwrap();
        let (bm, bg) = (rule(BlockCoincidence::Model), rule(BlockCoincidence::Gslib));
        let plain: f64 = bm
            .points(target)
            .map(|p| model.gamma(datum, p))
            .sum::<f64>()
            / 4.0;
        let removed = bm.gamma_to(&model, datum, target);
        assert_abs_diff_eq!(removed - plain, 0.05, epsilon = 1e-15);
        assert_abs_diff_eq!(removed, bg.gamma_to(&model, datum, target), epsilon = 1e-15);
    }

    /// K10 (D-057): a datum 1e-4 from a discretisation point keeps its nugget
    /// under the default and loses it under GSLIB's rule (which, as GSLIB,
    /// removes a nugget the covariance no longer contains).
    #[test]
    fn near_coincident_datum_follows_the_block_rule() {
        let size = [4.0, 4.0, 1.0];
        let target = Point3::new(6.0, 6.0, 0.0);
        // A discretisation point is at (5, 5, 0).
        let datum = Point3::new(5.0 + 1e-4, 5.0, 0.0);
        let mut data = data_2d();
        data.push(Sample::new(datum, 2.0).unwrap());
        let bg = BlockSupport::new(size, counts([2, 2, 1]), BlockCoincidence::Gslib).unwrap();
        let bm = BlockSupport::new(size, counts([2, 2, 1]), BlockCoincidence::Model).unwrap();
        let model = nugget_model();
        // One of four points coincides under GSLIB's rule: c₀/4 more γ̄
        // (c₀/4 less covariance), on top of a γ that already has c₀.
        let gap = bg.gamma_to(&model, datum, target) - bm.gamma_to(&model, datum, target);
        assert_abs_diff_eq!(gap, 0.05, epsilon = 1e-15);
        let default_rule = both(&Support::Block(bm.clone()));
        let gslib_rule = both(&Support::Block(bg.clone()));
        for (a, b) in default_rule.iter().zip(gslib_rule.iter()) {
            let ea = a.solve(&data, target).unwrap().unwrap().estimate.value;
            let eb = b.solve(&data, target).unwrap().unwrap().estimate.value;
            assert!((ea - eb).abs() > 1e-3, "the rules differ: {ea} vs {eb}");
        }
        // Away from 1e-3 the rules agree exactly.
        let far = Point3::new(5.0 + 2e-3, 5.0, 0.0);
        assert_abs_diff_eq!(
            bg.gamma_to(&model, far, target),
            bm.gamma_to(&model, far, target)
        );
    }

    /// Ten scattered 2-D data: enough for the full 2-D quadratic drift.
    fn data_many() -> Vec<Sample> {
        (0..10_u32)
            .map(|i| {
                let f = f64::from(i);
                let (x, y) = (
                    (f * 0.618_034).fract() * 13.0,
                    (f * 0.414_214).fract() * 11.0,
                );
                Sample::new(Point3::new(x, y, 0.0), 0.1f64.mul_add(y, (0.3 * x).sin())).unwrap()
            })
            .collect()
    }

    fn trend(terms: &[DriftTerm], frame: DriftFrame, rule: DriftDataRule) -> Kriging {
        Kriging::new(
            Estimator::Ordinary {
                model: nugget_model(),
                drift: Drift::new(DriftBasis::new(terms), frame, rule).unwrap(),
            },
            Support::Point,
            Policies::default(),
        )
        .unwrap()
    }

    /// K5 (D-056): OK with one datum: weight 1 and variance 2γ(h) under
    /// `Solve`; unestimated under GSLIB's rule.
    #[test]
    fn ok_single_datum_follows_the_data_rule() {
        let d = [Sample::new(Point3::new(1.0, 2.0, 0.0), 3.5).unwrap()];
        let t = Point3::new(4.0, 6.0, 0.0);
        let solve = trend(&[], DriftFrame::Centred, DriftDataRule::Solve);
        let sol = solve.solve(&d, t).unwrap().unwrap();
        assert_abs_diff_eq!(sol.weights[0], 1.0, epsilon = 1e-14);
        let g = nugget_model().gamma(d[0].location(), t);
        assert_abs_diff_eq!(sol.estimate.variance, 2.0 * g, epsilon = 1e-13);
        let gslib = trend(&[], DriftFrame::Centred, DriftDataRule::GslibUnestimated);
        assert_eq!(gslib.solve(&d, t).unwrap(), None);
        assert!(gslib.solve(&data_2d(), t).unwrap().is_some(), "enough data");
    }

    /// K6 (D-056): linear drift in x and y (3 constraints) with exactly 3
    /// non-collinear data: the constraints alone fix the weights.
    #[test]
    fn kt_with_as_many_data_as_constraints() {
        use DriftTerm::{X, Y};
        let d = &data_2d()[..3];
        let t = Point3::new(5.0, 4.0, 0.0);
        let sol = trend(&[X, Y], DriftFrame::Centred, DriftDataRule::Solve)
            .solve(d, t)
            .unwrap()
            .unwrap();
        let sum = |f: &dyn Fn(Point3) -> f64| -> f64 {
            sol.weights
                .iter()
                .zip(d)
                .map(|(w, s)| w * f(s.location()))
                .sum()
        };
        assert_abs_diff_eq!(sum(&|_| 1.0), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(sum(&|p| p.x), t.x, epsilon = 1e-11);
        assert_abs_diff_eq!(sum(&|p| p.y), t.y, epsilon = 1e-11);
        assert_eq!(sol.lagrange.len(), 3);
        let gslib = trend(
            &[X, Y],
            DriftFrame::Centred,
            DriftDataRule::GslibUnestimated,
        );
        assert_eq!(gslib.solve(d, t).unwrap(), None);
    }

    /// K13 (D-058): the weights reproduce every drift term at the target, and
    /// the block's mean of each term for a block.
    #[test]
    fn kt_weights_satisfy_the_drift_constraints() {
        use DriftTerm::{X, Xx, Xy, Y, Yy};
        let d = data_many();
        let t = Point3::new(6.5, 5.5, 0.0);
        let terms = [X, Y, Xx, Yy, Xy];
        let point = trend(&terms, DriftFrame::Centred, DriftDataRule::Solve)
            .solve(&d, t)
            .unwrap()
            .unwrap();
        for term in terms {
            let at = |p: Point3| term.eval([p.x - t.x, p.y - t.y, p.z - t.z]);
            let reproduced: f64 = point
                .weights
                .iter()
                .zip(&d)
                .map(|(w, s)| w * at(s.location()))
                .sum();
            assert_abs_diff_eq!(reproduced, at(t), epsilon = 1e-9);
        }
        let b =
            BlockSupport::new([4.0, 4.0, 1.0], counts([2, 2, 1]), BlockCoincidence::Model).unwrap();
        let blk = Kriging::new(
            Estimator::Ordinary {
                model: nugget_model(),
                drift: Drift::new(
                    DriftBasis::new(&terms),
                    DriftFrame::Centred,
                    DriftDataRule::Solve,
                )
                .unwrap(),
            },
            Support::Block(b.clone()),
            Policies::default(),
        )
        .unwrap()
        .solve(&d, t)
        .unwrap()
        .unwrap();
        for term in terms {
            let at = |p: Point3| term.eval([p.x - t.x, p.y - t.y, p.z - t.z]);
            let reproduced: f64 = blk
                .weights
                .iter()
                .zip(&d)
                .map(|(w, s)| w * at(s.location()))
                .sum();
            let mean = b.points(t).map(at).sum::<f64>() / 4.0;
            assert_abs_diff_eq!(reproduced, mean, epsilon = 1e-9);
        }
    }

    /// D-058: for a closed basis GSLIB's frame gives the same weights.
    #[test]
    fn closed_basis_weights_do_not_depend_on_the_frame() {
        use DriftTerm::{X, Xx, Y};
        let d = data_many();
        let t = Point3::new(6.5, 5.5, 0.0);
        let gslib = DriftFrame::GslibLocal {
            cell_size: [3.0, 2.0, 1.0],
        };
        let centred = trend(&[X, Y, Xx], DriftFrame::Centred, DriftDataRule::Solve).solve(&d, t);
        let local = trend(&[X, Y, Xx], gslib, DriftDataRule::Solve).solve(&d, t);
        let (centred, local) = (centred.unwrap().unwrap(), local.unwrap().unwrap());
        for (wa, wb) in centred.weights.iter().zip(&local.weights) {
            assert_abs_diff_eq!(wa, wb, epsilon = 1e-11);
        }
        assert_abs_diff_eq!(
            centred.estimate.variance,
            local.estimate.variance,
            epsilon = 1e-11
        );
        // An incomplete basis does depend on it, which is why only GSLIB's
        // frame accepts one.
        let one = trend(&[Xx], gslib, DriftDataRule::Solve)
            .solve(&d, t)
            .unwrap()
            .unwrap();
        let other = DriftFrame::GslibLocal {
            cell_size: [9.0, 2.0, 1.0],
        };
        let two = trend(&[Xx], other, DriftDataRule::Solve)
            .solve(&d, t)
            .unwrap()
            .unwrap();
        assert!(
            (one.estimate.value - two.estimate.value).abs() > 1e-6,
            "frame-dependent"
        );
    }

    /// K2/K3 (D-055): GSLIB's absolute pivot test calls a tiny-unit system
    /// singular; the rank test solves it.
    #[test]
    fn gslib_pivot_test_depends_on_units() {
        let tiny = VariogramModel::new(
            1e-13,
            vec![Structure::isotropic(Kind::Spherical, 9e-13, 20.0).unwrap()],
        )
        .unwrap();
        let d = data_2d();
        let t = Point3::new(6.0, 6.0, 0.0);
        let with = |test| {
            Kriging::new(
                Estimator::ordinary(tiny.clone()),
                Support::Point,
                Policies {
                    singular_test: test,
                    ..Policies::default()
                },
            )
            .unwrap()
            .solve(&d, t)
        };
        assert!(
            with(SingularTest::Rank).unwrap().is_some(),
            "rank test solves it"
        );
        let gslib = SingularTest::GslibPivot(GslibSystem::new([1.0; 3], 40.0).unwrap());
        assert!(
            matches!(with(gslib), Err(Error::SingularSystem { .. })),
            "absolute pivots below 1e-11"
        );
        // At unit scale both accept it.
        let unit = Kriging::new(
            Estimator::ordinary(nugget_model()),
            Support::Point,
            Policies {
                singular_test: gslib,
                ..Policies::default()
            },
        )
        .unwrap();
        assert!(unit.solve(&d, t).unwrap().is_some(), "unit scale");
        assert!(GslibSystem::new([1.0, 0.0, 1.0], 1.0).is_err(), "zero cell");
    }

    /// The multipliers are reported in the drift's own units: with them
    /// the data rows of the system hold, `Σⱼ γᵢⱼ wⱼ + μ₀ + Σₖ μₖ fₖ(xᵢ) = γᵢ₀`.
    #[test]
    fn kt_multipliers_satisfy_the_system() {
        use DriftTerm::{X, Xx, Xy, Y, Yy};
        let data = data_many();
        let target = Point3::new(6.5, 5.5, 0.0);
        let terms = [X, Y, Xx, Yy, Xy];
        let model = nugget_model();
        let sol = trend(&terms, DriftFrame::Centred, DriftDataRule::Solve)
            .solve(&data, target)
            .unwrap()
            .unwrap();
        assert_eq!(sol.lagrange.len(), 1 + terms.len());
        for xi in &data {
            let loc = xi.location();
            let gw: f64 = data
                .iter()
                .zip(&sol.weights)
                .map(|(xj, w)| model.gamma(loc, xj.location()) * w)
                .sum();
            let f = [loc.x - target.x, loc.y - target.y, loc.z - target.z];
            let drift: f64 = std::iter::once(1.0)
                .chain(terms.iter().map(|term| term.eval(f)))
                .zip(&sol.lagrange)
                .map(|(v, mu)| v * mu)
                .sum();
            assert_abs_diff_eq!(gw + drift, model.gamma(loc, target), epsilon = 1e-10);
        }
    }

    /// GSLIB's matrix for the pivot test: covariances, `unbias = C(0)`, and
    /// drift rows at `x − xloc + xsiz/2` scaled by `resc = 4·radius²/C(0)`
    /// (`KT3D.FOR` lines 479–483, 691–693, 816–918).
    #[test]
    fn gslib_matrix_reproduces_kt3d() {
        use DriftTerm::{X, Xy};
        let data = &data_2d()[..3];
        let target = Point3::new(6.0, 6.0, 0.0);
        let model = nugget_model();
        let drift = Drift::new(
            DriftBasis::new(&[X, Xy]),
            DriftFrame::GslibLocal {
                cell_size: [2.0, 4.0, 1.0],
            },
            DriftDataRule::Solve,
        )
        .unwrap();
        let system = GslibSystem::new([2.0, 4.0, 1.0], 10.0).unwrap();
        let matrix = gslib_matrix(data, target, &model, Some(&drift), None, system).unwrap();
        assert_eq!(matrix.shape(), (6, 6));
        let resc = 4.0 * 100.0 / 1.0;
        for (i, s) in data.iter().enumerate() {
            let loc = s.location();
            let (x, y) = (loc.x - target.x + 1.0, loc.y - target.y + 2.0);
            assert_abs_diff_eq!(matrix[(i, 3)], 1.0, epsilon = 1e-15);
            assert_abs_diff_eq!(matrix[(i, 4)], x * resc, epsilon = 1e-9);
            assert_abs_diff_eq!(matrix[(5, i)], x * y * resc, epsilon = 1e-9);
            assert_abs_diff_eq!(matrix[(i, i)], 1.0, epsilon = 1e-15);
        }
        assert_abs_diff_eq!(matrix[(4, 5)], 0.0);
        // A radius below 1 takes kt3d's other branch: 2·radius/C(0).
        let small = GslibSystem::new([2.0, 4.0, 1.0], 0.5).unwrap();
        assert_abs_diff_eq!(small.resc(1.0), 1.0);
        assert_abs_diff_eq!(system.resc(1e-9), 400.0 / 1e-4);
    }

    proptest! {
        /// K12 (D-058): shifting every coordinate leaves the weights of a
        /// closed basis unchanged (centred frame).
        #[test]
        fn kt_is_translation_invariant(
            shift in prop::array::uniform3(-1e6..1e6_f64),
            quadratic in any::<bool>(),
        ) {
            use DriftTerm::{X, Xx, Xy, Y, Yy};
            let terms: &[DriftTerm] = if quadratic { &[X, Y, Xx, Yy, Xy] } else { &[X, Y] };
            let k = trend(terms, DriftFrame::Centred, DriftDataRule::Solve);
            let d = data_many();
            let t = Point3::new(6.5, 5.5, 0.0);
            let moved: Vec<Sample> = d
                .iter()
                .map(|s| {
                    let l = s.location();
                    Sample::new(Point3::new(l.x + shift[0], l.y + shift[1], l.z + shift[2]), s.value()).unwrap()
                })
                .collect();
            let tm = Point3::new(t.x + shift[0], t.y + shift[1], t.z + shift[2]);
            let a = k.solve(&d, t).unwrap().unwrap();
            let b = k.solve(&moved, tm).unwrap().unwrap();
            for (wa, wb) in a.weights.iter().zip(&b.weights) {
                prop_assert!((wa - wb).abs() <= 1e-6, "{} vs {}", wa, wb);
            }
        }
    }

    fn local_mean(residuals: LocalMeanResiduals, on_missing: OnMissingSecondary) -> Kriging {
        Kriging::new(
            Estimator::LocalMean {
                model: CovarianceModel::try_from(nugget_model()).unwrap(),
                residuals,
                on_missing,
            },
            Support::Point,
            Policies::default(),
        )
        .unwrap()
    }

    /// K14 (D-059): each datum's residual uses its own mean; GSLIB's formula
    /// uses the target's for all; with a constant mean both are SK.
    #[test]
    fn local_mean_residuals() {
        let d = data_many();
        let t = Point3::new(6.5, 5.5, 0.0);
        let mean = |p: Point3| 0.1f64.mul_add(p.x, 1.0);
        let means: Vec<Option<f64>> = d.iter().map(|s| Some(mean(s.location()))).collect();
        let m0 = mean(t);
        let cov = CovarianceModel::try_from(nugget_model()).unwrap();
        let sk = simple_kriging_solution(&d, t, &cov, 0.0).unwrap();
        let own: f64 = sk
            .weights
            .iter()
            .zip(&d)
            .map(|(w, s)| w * (s.value() - mean(s.location())))
            .sum::<f64>()
            + m0;
        let gslib_formula: f64 = sk
            .weights
            .iter()
            .zip(&d)
            .map(|(w, s)| w * (s.value() - m0))
            .sum::<f64>()
            + m0;
        let ours = local_mean(LocalMeanResiduals::DataMeans, OnMissingSecondary::Error)
            .solve_with(&d, &means, t, Some(m0))
            .unwrap()
            .unwrap();
        assert_abs_diff_eq!(ours.estimate.value, own, epsilon = 1e-12);
        assert_abs_diff_eq!(
            ours.estimate.variance,
            sk.estimate.variance,
            epsilon = 1e-15
        );
        let legacy = local_mean(
            LocalMeanResiduals::GslibTargetMean,
            OnMissingSecondary::Error,
        )
        .solve_with(&d, &[], t, Some(m0))
        .unwrap()
        .unwrap();
        assert_abs_diff_eq!(legacy.estimate.value, gslib_formula, epsilon = 1e-12);
        assert!(
            (own - gslib_formula).abs() > 1e-3,
            "the formulas differ here"
        );
        // A constant mean: both are SK with that mean.
        let flat = vec![Some(2.0); d.len()];
        let sk2 = simple_kriging(&d, t, &cov, 2.0).unwrap();
        for residuals in [
            LocalMeanResiduals::DataMeans,
            LocalMeanResiduals::GslibTargetMean,
        ] {
            let e = local_mean(residuals, OnMissingSecondary::Error)
                .solve_with(&d, &flat, t, Some(2.0))
                .unwrap()
                .unwrap();
            assert_abs_diff_eq!(e.estimate.value, sk2.value, epsilon = 1e-12);
        }
    }

    /// K15 (D-060): a missing target value fails by default and is `None`
    /// under `Unestimated`; a missing datum value is always an error.
    #[test]
    fn missing_secondary_values() {
        let d = data_many();
        let t = Point3::new(6.5, 5.5, 0.0);
        let mut means: Vec<Option<f64>> = vec![Some(1.0); d.len()];
        let strict = local_mean(LocalMeanResiduals::DataMeans, OnMissingSecondary::Error);
        assert!(strict.solve_with(&d, &means, t, None).is_err(), "target");
        let lenient = local_mean(
            LocalMeanResiduals::DataMeans,
            OnMissingSecondary::Unestimated,
        );
        assert_eq!(lenient.solve_with(&d, &means, t, None).unwrap(), None);
        means[3] = None;
        let err = lenient
            .solve_with(&d, &means, t, Some(1.0))
            .unwrap_err()
            .to_string();
        assert!(err.contains("datum 3"), "{err}");
        // GSLIB's residuals do not use the data's means.
        let legacy = local_mean(
            LocalMeanResiduals::GslibTargetMean,
            OnMissingSecondary::Error,
        );
        assert!(
            legacy
                .solve_with(&d, &means, t, Some(1.0))
                .unwrap()
                .is_some(),
            "not needed"
        );
        assert!(
            strict.solve(&d, t).is_err(),
            "solve without secondary values"
        );
        assert!(
            matches!(
                strict.solve_with(&d, &means[..2], t, Some(1.0)),
                Err(Error::LengthMismatch { .. })
            ),
            "lengths"
        );
    }

    /// GSLIB's external-drift row: `s(xᵢ)·resce`, `resce = cmax/max(s(x₀), 1e-4)`
    /// (`KT3D.FOR` lines 669, 921–929), so a negative `s(x₀)` gives
    /// `cmax/1e-4`.
    #[test]
    fn gslib_matrix_external_row() {
        let data = &data_2d()[..3];
        let target = Point3::new(6.0, 6.0, 0.0);
        let model = nugget_model();
        let drift = Drift::NONE.with_external(OnMissingSecondary::Error);
        let system = GslibSystem::new([2.0, 4.0, 1.0], 10.0).unwrap();
        for (at_target, resce) in [(2.0, 0.5), (-3.0, 1e4)] {
            let ext: External = (vec![1.0, 2.0, 4.0], at_target);
            let matrix =
                gslib_matrix(data, target, &model, Some(&drift), Some(&ext), system).unwrap();
            assert_eq!(matrix.shape(), (5, 5));
            for (i, v) in ext.0.iter().enumerate() {
                assert_abs_diff_eq!(matrix[(i, 4)], v * resce, epsilon = 1e-9);
                assert_abs_diff_eq!(matrix[(4, i)], v * resce, epsilon = 1e-9);
            }
            assert_abs_diff_eq!(matrix[(3, 4)], 0.0);
        }
    }

    /// External drift: the weights reproduce the secondary variable at the
    /// target as well as the constant (KT3D.FOR lines 921–929).
    #[test]
    fn external_drift_constraints() {
        let d = data_many();
        let t = Point3::new(6.5, 5.5, 0.0);
        let sec = |p: Point3| 0.3f64.mul_add(p.y, (0.2 * p.x).cos());
        let values: Vec<Option<f64>> = d.iter().map(|s| Some(sec(s.location()))).collect();
        for support in [
            Support::Point,
            Support::Block(
                BlockSupport::new([2.0, 2.0, 1.0], counts([2, 2, 1]), BlockCoincidence::Model)
                    .unwrap(),
            ),
        ] {
            let k = Kriging::new(
                Estimator::Ordinary {
                    model: nugget_model(),
                    drift: Drift::NONE.with_external(OnMissingSecondary::Error),
                },
                support,
                Policies::default(),
            )
            .unwrap();
            assert!(k.needs_secondary(), "external drift");
            let sol = k.solve_with(&d, &values, t, Some(sec(t))).unwrap().unwrap();
            let sum: f64 = sol.weights.iter().sum();
            let s_sum: f64 = sol
                .weights
                .iter()
                .zip(&d)
                .map(|(w, s)| w * sec(s.location()))
                .sum();
            assert_abs_diff_eq!(sum, 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(s_sum, sec(t), epsilon = 1e-11);
            assert_eq!(sol.lagrange.len(), 2);
        }
    }

    fn trend_of(terms: &[DriftTerm], variance: TrendVariance, support: Support) -> Kriging {
        Kriging::new(
            Estimator::Ordinary {
                model: nugget_model(),
                drift: Drift::new(
                    DriftBasis::new(terms),
                    DriftFrame::Centred,
                    DriftDataRule::Solve,
                )
                .unwrap()
                .estimating(Quantity::Trend(variance)),
            },
            support,
            Policies::default(),
        )
        .unwrap()
    }

    /// K16 (D-061): data exactly on a linear trend give that trend at the
    /// target; the variance is wᵀCw, and GSLIB's adds C̄(B, B).
    #[test]
    fn trend_estimation() {
        use DriftTerm::{X, Y};
        let trend = |p: Point3| 0.3f64.mul_add(p.x, 0.2f64.mul_add(-p.y, 1.0));
        let data: Vec<Sample> = data_many()
            .iter()
            .map(|s| Sample::new(s.location(), trend(s.location())).unwrap())
            .collect();
        let target = Point3::new(6.5, 5.5, 0.0);
        let sol = trend_of(&[X, Y], TrendVariance::Error, Support::Point)
            .solve(&data, target)
            .unwrap()
            .unwrap();
        assert_abs_diff_eq!(sol.estimate.value, trend(target), epsilon = 1e-10);
        let cov = CovarianceModel::try_from(nugget_model()).unwrap();
        let wcw: f64 = data
            .iter()
            .zip(&sol.weights)
            .map(|(a, wa)| {
                data.iter()
                    .zip(&sol.weights)
                    .map(|(b, wb)| wa * wb * cov.covariance(a.location(), b.location()))
                    .sum::<f64>()
            })
            .sum();
        assert_abs_diff_eq!(sol.estimate.variance, wcw, epsilon = 1e-12);
        assert!(sol.estimate.variance >= -1e-12, "non-negative");
        let gslib = trend_of(&[X, Y], TrendVariance::Gslib, Support::Point)
            .solve(&data, target)
            .unwrap()
            .unwrap();
        assert_abs_diff_eq!(gslib.estimate.variance, 1.0 + wcw, epsilon = 1e-12);
        assert_eq!(gslib.weights, sol.weights);
        // A block: the trend's block mean, and GSLIB adds C̄(B, B) = C(0) − γ̄(B, B).
        let b =
            BlockSupport::new([4.0, 4.0, 1.0], counts([2, 2, 1]), BlockCoincidence::Model).unwrap();
        let block_mean = b.points(target).map(trend).sum::<f64>() / 4.0;
        let blk = trend_of(&[X, Y], TrendVariance::Gslib, Support::Block(b.clone()))
            .solve(&data, target)
            .unwrap()
            .unwrap();
        assert_abs_diff_eq!(blk.estimate.value, block_mean, epsilon = 1e-10);
        let cbb = 1.0 - b.gamma_within(&nugget_model());
        let err = trend_of(&[X, Y], TrendVariance::Error, Support::Block(b))
            .solve(&data, target)
            .unwrap()
            .unwrap();
        assert_abs_diff_eq!(
            blk.estimate.variance - err.estimate.variance,
            cbb,
            epsilon = 1e-12
        );
    }

    /// D-061: under OK the trend is the generalised-least-squares mean, the
    /// same at every target with the same data; a model without a sill is
    /// refused.
    #[test]
    fn ok_trend_is_the_gls_mean() {
        let data = data_many();
        let k = trend_of(&[], TrendVariance::Error, Support::Point);
        let a = k.solve(&data, Point3::new(1.0, 2.0, 0.0)).unwrap().unwrap();
        let b = k.solve(&data, Point3::new(9.0, 7.0, 0.0)).unwrap().unwrap();
        assert_abs_diff_eq!(a.estimate.value, b.estimate.value, epsilon = 1e-12);
        for (wa, wb) in a.weights.iter().zip(&b.weights) {
            assert_abs_diff_eq!(wa, wb, epsilon = 1e-12);
        }
        let power = VariogramModel::new(
            0.0,
            vec![Structure::isotropic(Kind::Power { exponent: 1.0 }, 1.0, 1.0).unwrap()],
        )
        .unwrap();
        let refused = Kriging::new(
            Estimator::Ordinary {
                model: power,
                drift: Drift::NONE.estimating(Quantity::Trend(TrendVariance::Error)),
            },
            Support::Point,
            Policies::default(),
        );
        assert!(refused.is_err(), "no sill");
    }
}
