//! GSLIB `kt3d`'s loops: search, then solve, at many targets.
//!
//! Each target is independent: [`estimate_at`] searches the data around it
//! and solves the configured [`Kriging`] system. [`estimate_points`] and
//! [`estimate_grid`] apply it in order, sequentially. For parallel use, map
//! [`estimate_at`] with `parallel::try_map` (feature `parallel`); the
//! results are bit-identical for any thread count (D-030).
//!
//! A target is `None` (GSLIB's `UNEST`) when the search finds too few data
//! under [`OnTooFewData::Unestimated`], or its system is singular under
//! [`OnSingular::Unestimated`](crate::kriging::OnSingular::Unestimated).
//!
//! Block support and drift come with the [`Kriging`] configuration. For
//! GSLIB's blocks, the block size is the grid spacing.
//!
//! Estimators with a secondary variable (a local mean, an external drift)
//! use [`estimate_at_with`] and [`estimate_grid_with`]: one value per datum,
//! aligned with the neighbourhood's samples, and one per target. A target
//! whose value is missing is resolved before the search, as `kt3d` does
//! (`KT3D.FOR`, lines 659–667).
//!
//! [`cross_validate`] and [`jackknife`] estimate known values (GSLIB
//! `koption = 1, 2`) and [`summarize`] their errors (D-062).

use crate::error::{Result, check_lengths};
use crate::geometry::Point3;
use crate::kriging::{Estimate, Kriging, target_value};
use crate::num::to_f64;
use crate::sample::Sample;
use crate::search::{Candidate, DataSearch, Neighbourhood, OnTooFewData};
use crate::simulation::Grid;

/// The search and the kriging configuration used at every target.
#[derive(Debug, Clone, Copy)]
pub struct Estimation<'a> {
    /// The kriging configuration.
    pub kriging: &'a Kriging,
    /// The data search (GSLIB's `ndmin`, `ndmax`, radii, octants).
    pub search: &'a DataSearch,
    /// What a target with too few data becomes.
    pub on_too_few: OnTooFewData,
}

/// Estimate one target, or `None` if it is unestimated.
///
/// # Errors
/// Any search or kriging error not turned into `None` by the policies.
pub fn estimate_at(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    target: Point3,
) -> Result<Option<Estimate>> {
    let Some(near) = estimation
        .on_too_few
        .resolve(estimation.search.select_samples(data, target))?
    else {
        return Ok(None);
    };
    Ok(estimation.kriging.solve(&near, target)?.map(|s| s.estimate))
}

/// [`estimate_at`] with a secondary variable: `secondary` holds one value per
/// sample of `data` (in its order), `target_secondary` the target's.
///
/// # Errors
/// As [`estimate_at`]; [`Error::InvalidInput`](crate::Error::InvalidInput)
/// for a missing value where the estimator needs one (a target's only under
/// `OnMissingSecondary::Error`); [`Error::LengthMismatch`](crate::Error::LengthMismatch)
/// if `secondary` does not match the data.
pub fn estimate_at_with(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    target: Point3,
    target_secondary: Option<f64>,
) -> Result<Option<Estimate>> {
    check_lengths(
        "data and secondary values",
        data.samples().len(),
        secondary.len(),
    )?;
    estimate_excluding(
        estimation,
        data,
        secondary,
        target,
        target_secondary,
        |_| false,
    )
}

/// The search and solve at one target, without the candidates `exclude`
/// rejects. `secondary` is per datum (missing entries read as `None`).
fn estimate_excluding(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    target: Point3,
    target_secondary: Option<f64>,
    exclude: impl Fn(&Candidate) -> bool,
) -> Result<Option<Estimate>> {
    if let (Some(policy), None) = (estimation.kriging.on_missing_target(), target_secondary) {
        target_value(None, policy, target)?;
        return Ok(None);
    }
    let Some(rows) = estimation
        .on_too_few
        .resolve(estimation.search.select_excluding(data, target, exclude))?
    else {
        return Ok(None);
    };
    let near: Vec<_> = rows
        .iter()
        .filter_map(|&r| data.samples().get(r).copied())
        .collect();
    let values: Vec<Option<f64>> = rows
        .iter()
        .map(|&r| secondary.get(r).copied().flatten())
        .collect();
    Ok(estimation
        .kriging
        .solve_with(&near, &values, target, target_secondary)?
        .map(|s| s.estimate))
}

/// Which data a cross-validation or jackknife target leaves out of its
/// search (D-062).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrossValidationExclusion {
    /// Cross-validation leaves out the target's own row; a jackknife leaves
    /// out nothing (its targets are not data).
    #[default]
    OwnRow,
    /// GSLIB's: every datum within L1 distance `< 1e-6` of the target, in
    /// raw units, for cross-validation and jackknife alike (`KT3D.FOR`,
    /// lines 685–688). With an octant search, GSLIB applies the octant quota
    /// before dropping them, which this does not reproduce.
    GslibCoincident,
}

/// `kt3d`'s `EPSLON` for the coincidence of a datum and a target (L1, raw).
const GSLIB_COINCIDENT_L1: f64 = 1e-6;

impl CrossValidationExclusion {
    fn excludes(
        self,
        own_row: Option<usize>,
        data: &[Sample],
        c: &Candidate,
        target: Point3,
    ) -> bool {
        match self {
            Self::OwnRow => own_row == Some(c.row),
            Self::GslibCoincident => data.get(c.row).is_some_and(|d| {
                let l = d.location();
                (l.x - target.x).abs() + (l.y - target.y).abs() + (l.z - target.z).abs()
                    < GSLIB_COINCIDENT_L1
            }),
        }
    }
}

/// One cross-validated or jackknifed target (D-062).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Validated {
    /// The target's location.
    pub location: Point3,
    /// Its true value, if known.
    pub truth: Option<f64>,
    /// The estimate, or `None` if unestimated.
    pub estimate: Option<Estimate>,
}

impl Validated {
    /// `estimate − truth`, if both are known.
    #[must_use]
    pub fn error(&self) -> Option<f64> {
        Some(self.estimate?.value - self.truth?)
    }
}

/// The errors of a validation over the targets with both an estimate and a
/// true value (D-062; GSLIB's screen summary also adds UNEST errors).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Targets with an error.
    pub count: usize,
    /// Mean error (bias).
    pub mean_error: f64,
    /// Mean absolute error.
    pub mean_absolute_error: f64,
    /// Mean squared error.
    pub mean_squared_error: f64,
}

/// The [`Summary`] of `results`, or `None` if no target has an error.
#[must_use]
pub fn summarize(results: &[Validated]) -> Option<Summary> {
    let errors: Vec<f64> = results.iter().filter_map(Validated::error).collect();
    let count = errors.len();
    if count == 0 {
        return None;
    }
    let n = to_f64(count);
    Some(Summary {
        count,
        mean_error: errors.iter().sum::<f64>() / n,
        mean_absolute_error: errors.iter().map(|e| e.abs()).sum::<f64>() / n,
        mean_squared_error: errors.iter().map(|e| e * e).sum::<f64>() / n,
    })
}

/// Leave-one-out cross-validation (GSLIB `koption = 1`, D-062).
///
/// Every datum of `data`, in order, is estimated without the data
/// `exclusion` leaves out. `secondary` holds one value per datum for an
/// estimator that uses one (the datum's own value is the target's), and may
/// be empty otherwise.
///
/// # Errors
/// The first error, in data order; [`Error::LengthMismatch`](crate::Error::LengthMismatch)
/// if the estimator needs `secondary` and it does not match the data.
pub fn cross_validate(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    exclusion: CrossValidationExclusion,
) -> Result<Vec<Validated>> {
    (0..data.samples().len())
        .map(|row| cross_validate_row(estimation, data, secondary, row, exclusion))
        .collect()
}

/// [`cross_validate`] for the one datum `row`; for parallel maps.
///
/// # Errors
/// As [`cross_validate`], and [`Error::InvalidInput`](crate::Error::InvalidInput)
/// if `row` is not a datum.
pub fn cross_validate_row(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    row: usize,
    exclusion: CrossValidationExclusion,
) -> Result<Validated> {
    let samples = data.samples();
    if estimation.kriging.needs_secondary() {
        check_lengths("data and secondary values", samples.len(), secondary.len())?;
    }
    let s = samples
        .get(row)
        .ok_or_else(|| crate::Error::invalid("row", format!("no datum {row}")))?;
    let target = s.location();
    let target_secondary = secondary.get(row).copied().flatten();
    let estimate =
        estimate_excluding(estimation, data, secondary, target, target_secondary, |c| {
            exclusion.excludes(Some(row), samples, c, target)
        })?;
    Ok(Validated {
        location: target,
        truth: Some(s.value()),
        estimate,
    })
}

/// A jackknife target: a location not among the data, its true value if
/// known, and its secondary value for an estimator that uses one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JackknifeTarget {
    /// The location.
    pub location: Point3,
    /// The true value, if known.
    pub truth: Option<f64>,
    /// The secondary value (local mean or external drift), if any.
    pub secondary: Option<f64>,
}

/// Jackknife (GSLIB `koption = 2`, D-062): every target estimated from
/// `data`; a target without a true value is still estimated.
///
/// # Errors
/// As [`cross_validate`].
pub fn jackknife(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    targets: &[JackknifeTarget],
    exclusion: CrossValidationExclusion,
) -> Result<Vec<Validated>> {
    targets
        .iter()
        .map(|t| jackknife_target(estimation, data, secondary, *t, exclusion))
        .collect()
}

/// [`jackknife`] for one target; for parallel maps.
///
/// # Errors
/// As [`jackknife`].
pub fn jackknife_target(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    target: JackknifeTarget,
    exclusion: CrossValidationExclusion,
) -> Result<Validated> {
    let samples = data.samples();
    if estimation.kriging.needs_secondary() {
        check_lengths("data and secondary values", samples.len(), secondary.len())?;
    }
    let t = target.location;
    let estimate = estimate_excluding(estimation, data, secondary, t, target.secondary, |c| {
        exclusion.excludes(None, samples, c, t)
    })?;
    Ok(Validated {
        location: t,
        truth: target.truth,
        estimate,
    })
}

/// [`estimate_grid`] with a secondary variable: `secondary` per datum and
/// `grid_secondary` per node, x fastest.
///
/// # Errors
/// As [`estimate_at_with`], at the first failing node;
/// [`Error::LengthMismatch`](crate::Error::LengthMismatch) if
/// `grid_secondary` does not match the grid.
pub fn estimate_grid_with(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    secondary: &[Option<f64>],
    grid: &Grid,
    grid_secondary: &[Option<f64>],
) -> Result<Vec<Option<Estimate>>> {
    check_lengths(
        "grid nodes and secondary values",
        grid.len(),
        grid_secondary.len(),
    )?;
    grid.nodes()
        .iter()
        .zip(grid_secondary)
        .map(|(&t, &v)| estimate_at_with(estimation, data, secondary, t, v))
        .collect()
}

/// Estimate every target, in order.
///
/// # Errors
/// The first error, in target order.
pub fn estimate_points(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    targets: &[Point3],
) -> Result<Vec<Option<Estimate>>> {
    targets
        .iter()
        .map(|&t| estimate_at(estimation, data, t))
        .collect()
}

/// Estimate every node of `grid`, x fastest (GSLIB's grid order).
///
/// # Errors
/// The first error, in node order.
pub fn estimate_grid(
    estimation: Estimation<'_>,
    data: &impl Neighbourhood,
    grid: &Grid,
) -> Result<Vec<Option<Estimate>>> {
    estimate_points(estimation, data, &grid.nodes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::kriging::{
        Drift, Estimator, OnMissingSecondary, OnSingular, Policies, Support, VarianceReport,
        ordinary_kriging, ordinary_kriging_solution, simple_kriging_solution,
    };
    use crate::model::{CovarianceModel, Kind, Structure, VariogramModel};
    use crate::sample::Sample;
    use crate::search::{SearchEllipsoid, SuperBlock};
    use crate::simulation::Axis;

    fn s(x: f64, y: f64, v: f64) -> Sample {
        Sample::new(Point3::new(x, y, 0.0), v).unwrap()
    }

    fn model() -> VariogramModel {
        VariogramModel::new(
            0.1,
            vec![Structure::isotropic(Kind::Spherical, 0.9, 30.0).unwrap()],
        )
        .unwrap()
    }

    fn ordinary(policies: Policies) -> Kriging {
        Kriging::new(Estimator::ordinary(model()), Support::Point, policies).unwrap()
    }

    fn simple(mean: f64) -> Result<Kriging> {
        Kriging::new(
            Estimator::Simple {
                mean,
                model: CovarianceModel::try_from(model())?,
            },
            Support::Point,
            Policies::default(),
        )
    }

    /// Scattered data with no duplicate locations.
    fn field() -> Vec<Sample> {
        (0..120_u32)
            .map(|i| {
                let f = f64::from(i);
                let (x, y) = (
                    (f * 0.618_034).fract() * 100.0,
                    (f * 0.414_214).fract() * 100.0,
                );
                s(x, y, y.mul_add(0.02, (x * 0.07).sin()))
            })
            .collect()
    }

    fn search(min: usize) -> DataSearch {
        DataSearch::new(SearchEllipsoid::isotropic(25.0).unwrap(), min, 12).unwrap()
    }

    fn grid() -> Grid {
        let axis = |count| Axis {
            count,
            first_center: 2.5,
            spacing: 5.0,
        };
        let z = Axis {
            count: 1,
            first_center: 0.0,
            spacing: 1.0,
        };
        Grid::new(axis(20), axis(20), z).unwrap()
    }

    #[test]
    fn simple_mean_must_be_finite() {
        assert!(simple(f64::NAN).is_err(), "NaN mean");
        assert!(simple(f64::INFINITY).is_err(), "infinite mean");
        assert!(simple(0.0).is_ok(), "finite mean");
    }

    /// K21 (the part that exists in step 2): the wrappers are `solve` with
    /// the default policies, bit for bit.
    #[test]
    fn wrappers_equal_solve_with_default_policies() {
        let data = &field()[..10];
        let t = Point3::new(40.0, 40.0, 0.0);
        let ok = ordinary(Policies::default()).solve(data, t).unwrap();
        assert_eq!(
            ok,
            Some(ordinary_kriging_solution(data, t, &model()).unwrap())
        );
        let cov = CovarianceModel::try_from(model()).unwrap();
        let sk = simple(0.3).unwrap().solve(data, t).unwrap();
        assert_eq!(
            sk,
            Some(simple_kriging_solution(data, t, &cov, 0.3).unwrap())
        );
    }

    /// K4 (D-056): a singular target fails under the default and is `None`
    /// under `OnSingular::Unestimated`; the other targets are unaffected.
    #[test]
    fn singular_targets_follow_the_policy() {
        // Two data at one location with different values, and one apart.
        let data = [s(10.0, 10.0, 1.0), s(10.0, 10.0, 2.0), s(80.0, 80.0, 3.0)];
        let index = SuperBlock::new(&data);
        let near = Point3::new(12.0, 10.0, 0.0);
        let far = Point3::new(78.0, 80.0, 0.0);
        let strict = ordinary(Policies::default());
        let est = Estimation {
            kriging: &strict,
            search: &search(1),
            on_too_few: OnTooFewData::Error,
        };
        assert!(
            matches!(
                estimate_at(est, &index, near),
                Err(Error::SingularSystem { .. })
            ),
            "default fails"
        );
        let lenient = ordinary(Policies {
            on_singular: OnSingular::Unestimated,
            ..Policies::default()
        });
        let est = Estimation {
            kriging: &lenient,
            ..est
        };
        let got = estimate_points(est, &index, &[near, far]).unwrap();
        assert_eq!(got[0], None);
        let alone = ordinary_kriging(&data[2..], far, &model()).unwrap();
        assert_eq!(got[1], Some(alone));
    }

    #[test]
    fn negative_variance_is_not_a_singular_system() {
        let r: Result<()> = Err(Error::NegativeVariance {
            system: "t",
            target: Point3::new(0.0, 0.0, 0.0),
            variance: -1.0,
            bound: 1e-12,
        });
        assert!(
            OnSingular::Unestimated.resolve(r).is_err(),
            "only singular systems are skipped"
        );
    }

    /// K20 (`Raw`): the policy reaches the variance check. Valid SK and OK
    /// models cannot produce a negative variance beyond rounding, so this
    /// checks the configuration and the check itself.
    #[test]
    fn raw_variances_pass_through() {
        let raw = ordinary(Policies {
            variance: VarianceReport::Raw,
            ..Policies::default()
        });
        assert_eq!(raw.policies().variance, VarianceReport::Raw);
        let data = &field()[..8];
        let t = Point3::new(50.0, 50.0, 0.0);
        assert_eq!(
            raw.solve(data, t).unwrap(),
            ordinary(Policies::default()).solve(data, t).unwrap()
        );
    }

    #[test]
    fn grid_order_is_x_fastest_and_too_few_is_none() {
        let data = field();
        let index = SuperBlock::new(&data);
        let k = ordinary(Policies::default());
        let est = Estimation {
            kriging: &k,
            search: &search(3),
            on_too_few: OnTooFewData::Unestimated,
        };
        let g = grid();
        let got = estimate_grid(est, &index, &g).unwrap();
        assert_eq!(got.len(), g.len());
        let by_point = estimate_points(est, &index, &g.nodes()).unwrap();
        assert_eq!(got, by_point);
        let second = g.nodes()[1];
        assert!(second.x > g.nodes()[0].x, "x fastest");
        // With a radius of 25 over a 100 × 100 field, every node finds data.
        assert!(got.iter().all(Option::is_some), "no node unestimated");
        let strict = Estimation {
            search: &DataSearch::new(SearchEllipsoid::isotropic(1.0).unwrap(), 3, 12).unwrap(),
            ..est
        };
        let sparse = estimate_grid(strict, &index, &g).unwrap();
        assert!(
            sparse.iter().any(Option::is_none),
            "short search leaves nodes unestimated"
        );
    }

    fn external(on_missing: OnMissingSecondary) -> Kriging {
        Kriging::new(
            Estimator::Ordinary {
                model: model(),
                drift: Drift::NONE.with_external(on_missing),
            },
            Support::Point,
            Policies::default(),
        )
        .unwrap()
    }

    /// D-060: a target without its secondary value is resolved before the
    /// search, as kt3d tests `extest` first (lines 659–667): an error by
    /// default even where the search would find too few data.
    #[test]
    fn missing_target_value_comes_before_the_search() {
        let data = field();
        let index = SuperBlock::new(&data);
        let secondary: Vec<Option<f64>> = data.iter().map(|s| Some(s.location().x)).collect();
        let short = DataSearch::new(SearchEllipsoid::isotropic(0.5).unwrap(), 3, 12).unwrap();
        let far = Point3::new(-500.0, -500.0, 0.0);
        let strict = external(OnMissingSecondary::Error);
        let est = Estimation {
            kriging: &strict,
            search: &short,
            on_too_few: OnTooFewData::Unestimated,
        };
        let r = estimate_at_with(est, &index, &secondary, far, None);
        assert!(
            matches!(
                r,
                Err(Error::InvalidInput {
                    what: "secondary",
                    ..
                })
            ),
            "{r:?}"
        );
        assert_eq!(
            estimate_at_with(est, &index, &secondary, far, Some(1.0)).unwrap(),
            None
        );
        let lenient = external(OnMissingSecondary::Unestimated);
        let est = Estimation {
            kriging: &lenient,
            ..est
        };
        assert_eq!(
            estimate_at_with(est, &index, &secondary, far, None).unwrap(),
            None
        );
        // The grid driver checks its lengths and solves node by node.
        let g = grid();
        let nodes: Vec<Option<f64>> = g.nodes().iter().map(|p| Some(p.x)).collect();
        let full = Estimation {
            search: &search(3),
            ..est
        };
        let got = estimate_grid_with(full, &index, &secondary, &g, &nodes).unwrap();
        assert!(got.iter().all(Option::is_some), "every node estimated");
        assert!(
            matches!(
                estimate_grid_with(full, &index, &secondary, &g, &nodes[1..]),
                Err(Error::LengthMismatch { .. })
            ),
            "grid lengths"
        );
        assert!(
            matches!(
                estimate_at_with(full, &index, &secondary[1..], far, Some(1.0)),
                Err(Error::LengthMismatch { .. })
            ),
            "data lengths"
        );
    }

    /// K17 (D-062): leave-one-out equals kriging the data with that row
    /// deleted; GSLIB's rule also drops a coincident duplicate.
    #[test]
    fn cross_validation_leaves_out_the_row() {
        let mut data = field();
        let first = data[0];
        // A duplicate of datum 0 with another value, at the end.
        data.push(s(
            first.location().x,
            first.location().y,
            first.value() + 1.0,
        ));
        let index = SuperBlock::new(&data);
        // Targets near the pair see both copies: singular, so unestimated.
        let k = ordinary(Policies {
            on_singular: OnSingular::Unestimated,
            ..Policies::default()
        });
        let est = Estimation {
            kriging: &k,
            search: &search(3),
            on_too_few: OnTooFewData::Unestimated,
        };
        let own = cross_validate(est, &index, &[], CrossValidationExclusion::OwnRow).unwrap();
        assert_eq!(own.len(), data.len());
        for row in [5, 17, 60] {
            let mut without = data.clone();
            without.remove(row);
            let direct =
                estimate_at(est, &SuperBlock::new(&without), data[row].location()).unwrap();
            assert_eq!(own[row].estimate, direct, "row {row}");
            assert_eq!(own[row].truth, Some(data[row].value()));
        }
        // OwnRow keeps the duplicate: datum 0 is estimated from its partner
        // (exact interpolation at a datum's location).
        let e0 = own[0].estimate.unwrap();
        assert!((e0.value - (first.value() + 1.0)).abs() < 1e-9, "{e0:?}");
        // GSLIB's rule drops both.
        let gslib =
            cross_validate(est, &index, &[], CrossValidationExclusion::GslibCoincident).unwrap();
        let mut without = data.clone();
        without.remove(data.len() - 1);
        without.remove(0);
        let direct = estimate_at(est, &SuperBlock::new(&without), first.location()).unwrap();
        assert_eq!(gslib[0].estimate, direct);
        assert_eq!(gslib[5].estimate, own[5].estimate, "no duplicate at row 5");
    }

    /// K19 (D-062): a jackknife target without a true value is estimated, has
    /// no error, and the summary leaves it out.
    #[test]
    fn jackknife_and_summary() {
        let data = field();
        let index = SuperBlock::new(&data);
        let k = ordinary(Policies::default());
        let est = Estimation {
            kriging: &k,
            search: &search(3),
            on_too_few: OnTooFewData::Unestimated,
        };
        let at = |x, y| Point3::new(x, y, 0.0);
        let targets = [
            JackknifeTarget {
                location: at(40.0, 40.0),
                truth: Some(1.0),
                secondary: None,
            },
            JackknifeTarget {
                location: at(60.0, 20.0),
                truth: None,
                secondary: None,
            },
            JackknifeTarget {
                location: at(-900.0, 0.0),
                truth: Some(2.0),
                secondary: None,
            },
        ];
        let got = jackknife(est, &index, &[], &targets, CrossValidationExclusion::OwnRow).unwrap();
        assert!(
            got[1].estimate.is_some() && got[1].error().is_none(),
            "{:?}",
            got[1]
        );
        assert!(got[2].estimate.is_none(), "too few data far away");
        assert_eq!(
            got[0].estimate,
            estimate_at(est, &index, at(40.0, 40.0)).unwrap()
        );
        let summary = summarize(&got).unwrap();
        let e = got[0].error().unwrap();
        assert_eq!(summary.count, 1);
        assert!((summary.mean_error - e).abs() < 1e-15);
        assert!((summary.mean_absolute_error - e.abs()).abs() < 1e-15);
        assert!(e.mul_add(-e, summary.mean_squared_error).abs() < 1e-15);
        assert_eq!(summarize(&got[1..]), None);
        // A jackknife leaves out nothing by default: a target on a datum
        // reproduces it (exact interpolation), unlike GSLIB's rule.
        let on = data[0];
        let target = [JackknifeTarget {
            location: on.location(),
            truth: Some(on.value()),
            secondary: None,
        }];
        let kept = jackknife(est, &index, &[], &target, CrossValidationExclusion::OwnRow).unwrap();
        let on_datum = kept[0].estimate.unwrap();
        assert!((on_datum.value - on.value()).abs() < 1e-9, "{on_datum:?}");
        let dropped = jackknife(
            est,
            &index,
            &[],
            &target,
            CrossValidationExclusion::GslibCoincident,
        )
        .unwrap();
        assert!(
            dropped[0]
                .estimate
                .is_some_and(|d| (d.value - on.value()).abs() > 1e-6),
            "{dropped:?}"
        );
    }

    /// K22 (D-030): the parallel map of `estimate_at` equals the sequential
    /// drivers bit for bit, for 1, 2 and 8 threads.
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_drivers_are_bit_identical() {
        use crate::parallel::{try_map, with_threads};
        use std::num::NonZeroUsize;
        let data = field();
        let index = SuperBlock::new(&data);
        let bits = |v: &[Option<Estimate>]| -> Vec<Option<(u64, u64)>> {
            v.iter()
                .map(|e| e.map(|e| (e.value.to_bits(), e.variance.to_bits())))
                .collect()
        };
        for kriging in [ordinary(Policies::default()), simple(0.2).unwrap()] {
            let est = Estimation {
                kriging: &kriging,
                search: &search(3),
                on_too_few: OnTooFewData::Unestimated,
            };
            let nodes = grid().nodes();
            let sequential = estimate_grid(est, &index, &grid()).unwrap();
            for n in [1, 2, 8] {
                let threads = NonZeroUsize::new(n).unwrap();
                let parallel = with_threads(threads, || {
                    try_map(&nodes, |&t| estimate_at(est, &index, t))
                })
                .unwrap()
                .unwrap();
                assert_eq!(bits(&parallel), bits(&sequential), "{n} threads");
            }
        }
    }
}
