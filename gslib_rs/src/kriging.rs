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
//! - A system is singular when its reciprocal condition number is below
//!   `n·ε` (D-055, see `linalg`): [`Error::SingularSystem`]. Ordinary
//!   kriging borders its variogram matrix with the model's scale (the sill,
//!   or the largest γ in the system for a model without one) rather than 1,
//!   so the test does not depend on the data's units.
//! - Variances are reported as computed, **not clamped** (D-063), as GSLIB
//!   reports them. Rounding can make one slightly negative; one below
//!   `−100·cond(A)·ε·scale` (D-035's bound, `scale` as above) is
//!   [`Error::NegativeVariance`].

use std::num::NonZeroUsize;

use nalgebra::DVector;

use crate::error::{Error, Result};
use crate::geometry::Point3;
use crate::linalg::{solve_general, solve_spd, symmetric_matrix};
use crate::model::{CovarianceModel, VariogramModel};
use crate::num::to_f64;
use crate::sample::Sample;

pub mod kt3d;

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
    /// covariance form reports −μ, D-063).
    pub lagrange: Vec<f64>,
}

fn dot(a: &DVector<f64>, b: impl IntoIterator<Item = f64>) -> f64 {
    a.iter().zip(b).map(|(w, v)| w * v).sum()
}

/// The variance, unless it is negative beyond rounding and `report` checks
/// it (D-063).
fn checked_variance(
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
    /// Ordinary kriging: an unknown constant mean (GSLIB `ktype = 1` with
    /// no drift terms). Written in variograms, so models without a sill
    /// work.
    Ordinary {
        /// The variogram model.
        model: VariogramModel,
    },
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Policies {
    /// Singular systems (D-056).
    pub on_singular: OnSingular,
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

/// The right-hand side's support terms: γ to the target, and γ̄(B, B).
#[derive(Debug, Clone, Copy)]
struct Terms<'a> {
    support: &'a Support,
    /// γ̄(B, B); 0 for a point.
    gamma_within: f64,
}

impl Terms<'_> {
    const POINT: Terms<'static> = Terms {
        support: &Support::Point,
        gamma_within: 0.0,
    };

    fn gamma_to(&self, model: &VariogramModel, datum: Point3, target: Point3) -> f64 {
        match self.support {
            Support::Point => model.gamma(datum, target),
            Support::Block(b) => b.gamma_to(model, datum, target),
        }
    }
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
        let gamma_within = match (&support, &estimator) {
            (Support::Point, _) => 0.0,
            (Support::Block(b), Estimator::Simple { model, .. }) => {
                b.gamma_within(model.variogram())
            }
            (Support::Block(b), Estimator::Ordinary { model }) => b.gamma_within(model),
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

    /// Estimate `target` from `samples`, or `None` if
    /// [`OnSingular::Unestimated`] skips its singular system.
    ///
    /// # Errors
    /// - [`Error::InvalidInput`] for ordinary kriging without samples;
    /// - [`Error::SingularSystem`] under [`OnSingular::Error`];
    /// - [`Error::NegativeVariance`] under [`VarianceReport::Checked`].
    pub fn solve(&self, samples: &[Sample], target: Point3) -> Result<Option<Solution>> {
        let report = self.policies.variance;
        let terms = Terms {
            support: &self.support,
            gamma_within: self.gamma_within,
        };
        let solved = match &self.estimator {
            Estimator::Simple { mean, model } => {
                simple_solution(samples, target, model, *mean, terms, report)
            }
            Estimator::Ordinary { model } => {
                ordinary_solution(samples, target, model, terms, report)
            }
        };
        self.policies.on_singular.resolve(solved)
    }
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
    simple_solution(
        samples,
        target,
        model,
        mean,
        Terms::POINT,
        VarianceReport::Checked,
    )
}

/// Simple kriging in covariances: `C(x, y) = sill − γ(x, y)`, so for a block
/// `c̄ᵢ = sill − γ̄(xᵢ, B)` and `C̄(B, B) = sill − γ̄(B, B)`.
fn simple_solution(
    samples: &[Sample],
    target: Point3,
    model: &CovarianceModel,
    mean: f64,
    terms: Terms<'_>,
    report: VarianceReport,
) -> Result<Solution> {
    let a = symmetric_matrix(samples, |p, q| model.covariance(p.location(), q.location()));
    let sill = model.sill();
    let c = DVector::from_iterator(
        samples.len(),
        samples
            .iter()
            .map(|s| sill - terms.gamma_to(model.variogram(), s.location(), target)),
    );
    let solved = solve_spd(a, &c, "simple")?;
    let w = solved.x;
    let variance = checked_variance(
        (sill - terms.gamma_within) - w.dot(&c),
        solved.cond,
        model.sill(),
        target,
        "simple",
        report,
    )?;
    Ok(Solution {
        estimate: Estimate {
            value: mean + dot(&w, samples.iter().map(|s| s.value() - mean)),
            variance,
        },
        weights: w.iter().copied().collect(),
        lagrange: Vec::new(),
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
    ordinary_solution(
        samples,
        target,
        model,
        Terms::POINT,
        VarianceReport::Checked,
    )
}

/// Ordinary kriging in variograms: `Σⱼ wⱼ γᵢⱼ + μ = γ̄(xᵢ, B)`, `Σ wᵢ = 1`,
/// variance `Σ wᵢ γ̄(xᵢ, B) + μ − γ̄(B, B)` (γ̄ is γ for a point, and
/// γ̄(B, B) = 0).
fn ordinary_solution(
    samples: &[Sample],
    target: Point3,
    model: &VariogramModel,
    terms: Terms<'_>,
    report: VarianceReport,
) -> Result<Solution> {
    if samples.is_empty() {
        return Err(Error::invalid(
            "samples",
            "ordinary kriging needs at least one sample",
        ));
    }
    let n = samples.len();
    let rhs_gamma: Vec<f64> = samples
        .iter()
        .map(|s| terms.gamma_to(model, s.location(), target))
        .collect();
    let gamma = symmetric_matrix(samples, |p, q| model.gamma(p.location(), q.location()));
    // The border holds the model's scale rather than 1, as GSLIB's `unbias`
    // does, so the rank test (D-055) does not depend on the data's units.
    // It rescales μ, not the weights.
    let scale = model
        .sill()
        .unwrap_or_else(|| gamma.iter().chain(&rhs_gamma).copied().fold(0.0, f64::max));
    let border = if scale > 0.0 { scale } else { 1.0 };
    // [Γ s; sᵀ 0]: the variogram matrix bordered by the unbiasedness constraint.
    let mut a = gamma.resize(n + 1, n + 1, border);
    if let Some(corner) = a.get_mut((n, n)) {
        *corner = 0.0;
    }
    let b = DVector::from_iterator(
        n + 1,
        rhs_gamma.iter().copied().chain(std::iter::once(border)),
    );
    let solved = solve_general(a, &b, "ordinary")?;
    let weights = solved.x.rows(0, n).into_owned();
    let mu = border * solved.x.iter().skip(n).sum::<f64>();
    let variance = checked_variance(
        dot(&weights, rhs_gamma) + mu - terms.gamma_within,
        solved.cond,
        border,
        target,
        "ordinary",
        report,
    )?;
    Ok(Solution {
        estimate: Estimate {
            value: dot(&weights, samples.iter().map(Sample::value)),
            variance,
        },
        weights: weights.iter().copied().collect(),
        lagrange: vec![mu],
    })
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
    let solved = solve_spd(a, &c, "cokriging")?;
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
            Kriging::new(
                Estimator::Ordinary { model: m },
                support.clone(),
                Policies::default(),
            )
            .unwrap(),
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
}
