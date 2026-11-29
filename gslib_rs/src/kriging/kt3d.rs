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
//! Not yet ported (`docs/spec/kt3d.md`): trend estimation,
//! cross-validation and jackknife.

use crate::error::{Result, check_lengths};
use crate::geometry::Point3;
use crate::kriging::{Estimate, Kriging, target_value};
use crate::search::{DataSearch, Neighbourhood, OnTooFewData};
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
    if let (Some(policy), None) = (estimation.kriging.on_missing_target(), target_secondary) {
        target_value(None, policy, target)?;
        return Ok(None);
    }
    let Some(rows) = estimation
        .on_too_few
        .resolve(estimation.search.select(data, target))?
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
