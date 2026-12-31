//! Parallel maps over the core's pure per-item functions
//! (`docs/spec/parallelism.md`; feature `parallel`, D-030).
//!
//! The algorithms stay sequential and pure per item (one target, one block,
//! one realization). This module only runs many items at once, and its
//! results never depend on the thread count (`AGENTS.md`, precedence 1):
//!
//! - **Order:** results come back in item order, whatever order the threads
//!   finish in.
//! - **Errors (P2):** if any item fails, the error returned is the one from
//!   the *first failing item in item order*, not whichever thread failed
//!   first. Every item is therefore evaluated even when one fails, which
//!   keeps the outcome independent of scheduling.
//!
//! Entry points: [`try_map`] for any per-item function (e.g. kriging at many
//! targets), [`experimental_variogram`] for the pair loop's blocks, and
//! [`realizations`] for stochastic simulation, where realization `k` draws
//! from its own stream `Seed::realization(k)` (D-037), so the result does not
//! depend on scheduling.
//!
//! The threads come from `rayon`'s global pool (sized by `RAYON_NUM_THREADS`
//! or the number of cores) unless the call runs inside [`with_threads`].
//!
//! # Example
//!
//! Ordinary kriging at many targets, each from its own search:
//!
//! ```
//! # fn main() -> gslib_rs::Result<()> {
//! use gslib_rs::geometry::Point3;
//! use gslib_rs::kriging::ordinary_kriging;
//! use gslib_rs::model::{Kind, Structure, VariogramModel};
//! use gslib_rs::parallel::try_map;
//! use gslib_rs::sample::Sample;
//! use gslib_rs::search::{DataSearch, SearchEllipsoid, SuperBlock};
//!
//! let data = vec![
//!     Sample::new(Point3::new(0.0, 0.0, 0.0), 1.0)?,
//!     Sample::new(Point3::new(10.0, 0.0, 0.0), 2.0)?,
//!     Sample::new(Point3::new(0.0, 10.0, 0.0), 3.0)?,
//! ];
//! let model = VariogramModel::new(0.0, vec![Structure::isotropic(Kind::Spherical, 1.0, 20.0)?])?;
//! let search = DataSearch::new(SearchEllipsoid::isotropic(50.0)?, 1, 8)?;
//! let index = SuperBlock::new(&data);
//! let targets = [Point3::new(2.0, 2.0, 0.0), Point3::new(8.0, 1.0, 0.0)];
//! let estimates = try_map(&targets, |&t| {
//!     ordinary_kriging(&search.select_samples(&index, t)?, t, &model)
//! })?;
//! assert_eq!(estimates.len(), 2);
//! # Ok(())
//! # }
//! ```

use std::num::NonZeroUsize;

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::geometry::Point3;
use crate::random::{Seed, Stream};
use crate::sample::Sample;
use crate::simulation::{
    GaussianRealization, GaussianSimulation, IndicatorRealization, IndicatorSimulation,
};
use crate::variogram::{Lag, LagScheme, LagSums, PairPlan};

/// Apply `f` to every item in parallel and return the results in item
/// order, or the first error in item order (P2).
///
/// # Errors
/// The error of the first item, in item order, for which `f` fails.
pub fn try_map<I, T, F>(items: &[I], f: F) -> Result<Vec<T>>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> Result<T> + Sync,
{
    // `collect` into a `Vec` keeps item order; the sequential pass then
    // picks the first error by position, not by time.
    let results: Vec<Result<T>> = items.par_iter().map(&f).collect();
    results.into_iter().collect()
}

/// The experimental semivariogram of `samples`, with its row blocks summed
/// in parallel: bit-identical to [`crate::variogram::experimental_variogram`]
/// for any thread count (D-031, P3).
///
/// Each block of rows is summed sequentially, as in the sequential path,
/// and the block sums are combined in block order.
#[must_use]
pub fn experimental_variogram<L>(samples: &[Sample], lags: &L) -> Vec<Lag>
where
    L: LagScheme + Sync + ?Sized,
{
    let points: Vec<Point3> = samples.iter().map(Sample::location).collect();
    let values: Vec<f64> = samples.iter().map(Sample::value).collect();
    let plan = PairPlan::new(&points, &values, lags);
    let blocks: Vec<usize> = (0..plan.block_count()).collect();
    // `collect` into a `Vec` keeps block order.
    let sums: Vec<Vec<LagSums>> = blocks.par_iter().map(|&b| plan.block_sums(b)).collect();
    plan.finish(sums)
}

/// Run `count` realizations in parallel, each on its own stream.
///
/// Calls `simulate(k, stream)` with `stream = seed.realization(k)` for `k`
/// in `0..count`. Results come back in realization order, or the first
/// error in realization order (P2, P5).
///
/// Each realization depends only on `(seed, k)`, so the results are the
/// same for any thread count, and realization `k` equals a run of
/// realization `k` alone.
///
/// # Errors
/// The error of the first realization, in order, for which `simulate`
/// fails.
pub fn realizations<T, F>(seed: Seed, count: usize, simulate: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, &mut Stream) -> Result<T> + Sync,
{
    let indices: Vec<usize> = (0..count).collect();
    try_map(&indices, |&k| {
        let stream = u64::try_from(k)
            .map_err(|_| Error::invalid("realization", format!("index {k} exceeds u64")))?;
        simulate(k, &mut seed.realization(stream))
    })
}

/// Realization `realization` (from 0) of Gaussian simulation, its path
/// positions planned in parallel, chunk by chunk (D-069,
/// `docs/spec/sgsim.md` step 1).
///
/// Bit for bit [`GaussianSimulation::realization`] for any thread count
/// (SG38): each position's plan is computed by the same arithmetic,
/// collected in position order, and the chunks are fixed by the algorithm.
///
/// # Errors
/// As [`GaussianSimulation::realization`]: the first error in path order.
pub fn gaussian_realization(
    simulation: &GaussianSimulation<'_>,
    realization: usize,
    uniform: &mut impl FnMut() -> f64,
) -> Result<GaussianRealization> {
    simulation.realization_with(realization, uniform, |path, positions| {
        // `collect` into a `Vec` keeps position order.
        positions
            .into_par_iter()
            .map(|p| simulation.plan_at(path, p))
            .collect()
    })
}

/// One realization of indicator simulation, its path positions planned in
/// parallel, chunk by chunk (D-069, `docs/spec/sisim.md` step 5).
///
/// The kriging systems, which dominate the cost, are solved on many
/// threads; the cheap pass that needs earlier values stays sequential.
///
/// Bit for bit [`IndicatorSimulation::realization`] for any thread count
/// (SI3, SI4): each position's plan is computed by the same arithmetic,
/// collected in position order, and the chunks are fixed by the algorithm.
///
/// # Errors
/// As [`IndicatorSimulation::realization`]: the first error in path order.
pub fn indicator_realization(
    simulation: &IndicatorSimulation<'_>,
    uniform: &mut impl FnMut() -> f64,
) -> Result<IndicatorRealization> {
    simulation.realization_with(uniform, |path, positions| {
        // `collect` into a `Vec` keeps position order.
        positions
            .into_par_iter()
            .map(|p| simulation.plan_at(path, p))
            .collect()
    })
}

/// Run `work` in a dedicated pool of exactly `threads` threads.
///
/// Parallel maps inside `work` use that many threads. Results do not depend
/// on the choice; this exists to cap resource use and to test that they do
/// not.
///
/// # Errors
/// [`Error::InvalidInput`] if the operating system cannot provide the pool.
pub fn with_threads<R, W>(threads: NonZeroUsize, work: W) -> Result<R>
where
    R: Send,
    W: FnOnce() -> R + Send,
{
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.get())
        .build()
        .map_err(|e| Error::invalid("thread pool", e.to_string()))?;
    Ok(pool.install(work))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point3;
    use crate::kriging::{Estimate, ordinary_kriging};
    use crate::model::{CovarianceModel, Kind, Structure, VariogramModel};
    use crate::sample::Sample;
    use crate::search::{DataSearch, SearchEllipsoid, SuperBlock};

    fn pools() -> [NonZeroUsize; 3] {
        [1, 2, 8].map(|n| NonZeroUsize::new(n).unwrap())
    }

    /// Scattered data and a model for kriging tests.
    fn field() -> (Vec<Sample>, VariogramModel) {
        let data = (0..300_u32)
            .map(|i| {
                let f = f64::from(i);
                let (x, y) = (
                    (f * 0.618_034).fract() * 100.0,
                    (f * 0.414_214).fract() * 100.0,
                );
                Sample::new(Point3::new(x, y, 0.0), y.mul_add(0.01, (x * 0.05).sin())).unwrap()
            })
            .collect();
        let model = VariogramModel::new(
            0.05,
            vec![Structure::isotropic(Kind::Spherical, 1.0, 40.0).unwrap()],
        )
        .unwrap();
        (data, model)
    }

    fn bits(estimates: &[Estimate]) -> Vec<(u64, u64)> {
        estimates
            .iter()
            .map(|e| (e.value.to_bits(), e.variance.to_bits()))
            .collect()
    }

    #[test]
    fn kriging_is_identical_for_any_thread_count() {
        // P1, P2: 400 targets with ordinary kriging from 16 neighbours each.
        let (data, model) = field();
        let index = SuperBlock::new(&data);
        let search = DataSearch::new(SearchEllipsoid::isotropic(30.0).unwrap(), 1, 16).unwrap();
        let targets: Vec<Point3> = (0..400_u32)
            .map(|i| {
                let f = f64::from(i);
                Point3::new(
                    (f * 0.732_051).fract() * 100.0,
                    (f * 0.236_068).fract() * 100.0,
                    0.0,
                )
            })
            .collect();
        let krige = |&t: &Point3| ordinary_kriging(&search.select_samples(&index, t)?, t, &model);
        let sequential: Vec<Estimate> = targets.iter().map(krige).collect::<Result<_>>().unwrap();
        for threads in pools() {
            let parallel = with_threads(threads, || try_map(&targets, krige))
                .unwrap()
                .unwrap();
            assert_eq!(bits(&parallel), bits(&sequential), "{threads} threads");
        }
    }

    #[test]
    fn the_first_error_in_item_order_wins() {
        // P2: items 50 and 150 fail; item 50 is made slow, so with several
        // threads item 150 usually fails first in time. The reported error
        // must still be item 50's.
        let items: Vec<u32> = (0..200).collect();
        let f = |&i: &u32| -> Result<u32> {
            if i == 50 {
                let started = std::time::Instant::now();
                while started.elapsed() < std::time::Duration::from_millis(20) {
                    std::hint::spin_loop();
                }
            }
            if i == 50 || i == 150 {
                return Err(Error::invalid("item", format!("item {i} failed")));
            }
            Ok(i * 2)
        };
        for threads in pools() {
            match with_threads(threads, || try_map(&items, f)).unwrap() {
                Err(Error::InvalidInput { reason, .. }) => {
                    assert_eq!(reason, "item 50 failed", "{threads} threads");
                }
                other => panic!("expected item 50's error, got {other:?}"),
            }
        }
        // And without errors, results in item order.
        let ok = try_map(&items, |&i| Ok(i * 2)).unwrap();
        assert_eq!(ok, items.iter().map(|i| i * 2).collect::<Vec<_>>());
    }

    #[test]
    fn kriging_errors_name_the_first_failing_target() {
        // P2 with a real failure: targets beyond the data's reach find too
        // few data; the error names the first such target in order.
        let (data, model) = field();
        let index = SuperBlock::new(&data);
        let search = DataSearch::new(SearchEllipsoid::isotropic(10.0).unwrap(), 3, 8).unwrap();
        let mut targets: Vec<Point3> = (0..100_u32)
            .map(|i| Point3::new(f64::from(i), 50.0, 0.0))
            .collect();
        targets.insert(30, Point3::new(500.0, 500.0, 0.0));
        targets.insert(80, Point3::new(-400.0, 0.0, 0.0));
        let krige = |&t: &Point3| ordinary_kriging(&search.select_samples(&index, t)?, t, &model);
        for threads in pools() {
            match with_threads(threads, || try_map(&targets, krige)).unwrap() {
                Err(Error::TooFewData { target, .. }) => {
                    assert_eq!(target, Point3::new(500.0, 500.0, 0.0), "{threads} threads");
                }
                other => panic!("expected a too-few-data error, got {other:?}"),
            }
        }
    }

    #[test]
    fn variogram_is_identical_for_any_thread_count() {
        // P1, P3: several row blocks (1 500 data, 6 blocks), both lag
        // schemes; parallel equals sequential bit for bit.
        use crate::variogram::{CentredLags, LagClasses};
        let samples: Vec<Sample> = (0..1_500_u32)
            .map(|i| {
                let f = f64::from(i);
                let (x, y) = (
                    (f * 0.618_034).fract() * 200.0,
                    (f * 0.414_214).fract() * 200.0,
                );
                Sample::new(Point3::new(x, y, (f * 0.1).fract()), (x * 0.03).sin() * y).unwrap()
            })
            .collect();
        let lag_bits = |lags: &[Lag]| -> Vec<[u64; 5]> {
            lags.iter()
                .map(|l| {
                    let b = |v: Option<f64>| v.map_or(u64::MAX, f64::to_bits);
                    [
                        l.center.to_bits(),
                        b(l.mean_distance),
                        u64::try_from(l.pairs).unwrap(),
                        b(l.gamma),
                        b(l.pair_mean),
                    ]
                })
                .collect()
        };
        let centred = CentredLags::new(12, 4.0, 3.0).unwrap();
        let classes = LagClasses::new(60.0, 15).unwrap();
        let sequential = (
            lag_bits(&crate::variogram::experimental_variogram(
                &samples, &centred,
            )),
            lag_bits(&crate::variogram::experimental_variogram(
                &samples, &classes,
            )),
        );
        assert!(sequential.0.iter().any(|l| l[2] > 1000), "a real workload");
        for threads in pools() {
            let parallel = with_threads(threads, || {
                (
                    lag_bits(&experimental_variogram(&samples, &centred)),
                    lag_bits(&experimental_variogram(&samples, &classes)),
                )
            })
            .unwrap();
            assert_eq!(parallel, sequential, "{threads} threads");
        }
        // Degenerate inputs.
        assert_eq!(
            lag_bits(&experimental_variogram(&[], &centred)),
            lag_bits(&crate::variogram::experimental_variogram(&[], &centred))
        );
    }

    #[test]
    #[ignore = "timing evidence; run with --release --features parallel --ignored --nocapture"]
    fn variogram_timing() {
        use crate::variogram::CentredLags;
        let samples: Vec<Sample> = (0..20_000_u32)
            .map(|i| {
                let f = f64::from(i);
                let (x, y) = (
                    (f * 0.618_034).fract() * 1000.0,
                    (f * 0.414_214).fract() * 1000.0,
                );
                Sample::new(Point3::new(x, y, 0.0), (x * 0.01).sin()).unwrap()
            })
            .collect();
        for lags in [
            CentredLags::new(10, 5.0, 2.5).unwrap(),
            CentredLags::new(10, 20.0, 10.0).unwrap(),
        ] {
            let started = std::time::Instant::now();
            let sequential = crate::variogram::experimental_variogram(&samples, &lags);
            let one = started.elapsed();
            for threads in pools() {
                let timer = std::time::Instant::now();
                let parallel =
                    with_threads(threads, || experimental_variogram(&samples, &lags)).unwrap();
                let took = timer.elapsed();
                assert_eq!(parallel, sequential);
                println!("{lags:?}: sequential {one:?}, {threads} threads {took:?}");
            }
        }
    }

    #[test]
    fn realizations_are_independent_of_threads_and_batch() {
        // P1, P5: 12 sgsim realizations on a 15 x 15 grid with a datum.
        use crate::random::open_uniforms;
        use crate::search::{SearchOrder, TableExtent};
        use crate::simulation::{
            Axis, GaussianConditioning, GaussianConfig, GaussianKriging, GaussianPolicies,
            GaussianSearch, Grid,
        };
        let axis = |count| Axis {
            count,
            first_center: 0.5,
            spacing: 1.0,
        };
        let grid = Grid::new(axis(15), axis(15), axis(1)).unwrap();
        let (_, variogram) = field();
        let model = CovarianceModel::try_from(variogram).unwrap();
        let data = [Sample::new(Point3::new(7.5, 7.5, 0.0), 1.0).unwrap()];
        let ellipsoid = SearchEllipsoid::isotropic(10.0).unwrap();
        let searches = GaussianSearch {
            conditioning: GaussianConditioning::Search(DataSearch::new(ellipsoid, 0, 8).unwrap()),
            nodes: ellipsoid,
            max_nodes: 12,
            node_octants: None,
            extent: TableExtent::Ellipsoid,
            multiple_grid: None,
            order: SearchOrder::Total,
        };
        let config =
            GaussianConfig::new(model, GaussianKriging::Simple, GaussianPolicies::default());
        let sim = GaussianSimulation::new(&config, &data, &grid, &searches).unwrap();
        let simulate = |k: usize, rng: &mut Stream| {
            sim.realization(k, &mut open_uniforms(rng))
                .map(|r| r.values)
        };
        let bits = |runs: &[Vec<Option<f64>>]| -> Vec<Vec<Option<u64>>> {
            runs.iter()
                .map(|r| r.iter().map(|v| v.map(f64::to_bits)).collect())
                .collect()
        };
        let seed = Seed(69069);
        let sequential: Vec<Vec<Option<f64>>> = (0..12_u64)
            .map(|k| simulate(0, &mut seed.realization(k)).unwrap())
            .collect();
        for threads in pools() {
            let parallel = with_threads(threads, || realizations(seed, 12, simulate))
                .unwrap()
                .unwrap();
            assert_eq!(bits(&parallel), bits(&sequential), "{threads} threads");
        }
        // Realization 7 alone.
        let alone = simulate(7, &mut seed.realization(7)).unwrap();
        assert_eq!(bits(&[alone]), bits(&sequential[7..8]));
        // The first failing realization, in order, is reported.
        let failing = |k: usize, _: &mut Stream| -> Result<usize> {
            if k == 3 || k == 9 {
                Err(Error::invalid(
                    "realization",
                    format!("realization {k} failed"),
                ))
            } else {
                Ok(k)
            }
        };
        match realizations(seed, 12, failing) {
            Err(Error::InvalidInput { reason, .. }) => assert_eq!(reason, "realization 3 failed"),
            other => panic!("expected realization 3's error, got {other:?}"),
        }
    }

    // --- Indicator simulation (sisim spec step 5, SI3, SI4) ---------------

    mod indicator {
        use super::*;
        use crate::ccdf::{LowerTail, Middle, Tails, UpperTail};
        use crate::search::TableExtent;
        use crate::simulation::{
            Axis, Grid, IndicatorConditioning, IndicatorConfig, IndicatorKriging, IndicatorModels,
            IndicatorSearch, Secondary, SisimPolicies, Variable,
        };
        use rand::RngExt;

        fn grid(side: usize) -> Grid {
            let axis = Axis {
                count: side,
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

        fn setup() -> (IndicatorConfig, Vec<Sample>, IndicatorSearch) {
            let tails = Tails::new(
                LowerTail::Linear,
                Middle::Linear,
                UpperTail::Linear,
                0.0,
                5.0,
                None,
            )
            .unwrap();
            let variable =
                Variable::continuous(vec![1.0, 2.5, 4.0], vec![0.2, 0.5, 0.85], tails).unwrap();
            let model = |range: f64| {
                CovarianceModel::try_from(
                    VariogramModel::new(
                        0.05,
                        vec![Structure::isotropic(Kind::Spherical, 0.2, range).unwrap()],
                    )
                    .unwrap(),
                )
                .unwrap()
            };
            let config = IndicatorConfig::new(
                variable,
                IndicatorModels::Full(vec![model(4.0), model(7.0), model(5.0)]),
                IndicatorKriging::Ordinary,
                Secondary::None,
                SisimPolicies::default(),
            )
            .unwrap();
            let data = (0..25)
                .map(|i| {
                    let t = f64::from(i);
                    let at = Point3::new(
                        (t * 7.31).rem_euclid(70.0),
                        (t * 3.17).rem_euclid(70.0),
                        0.0,
                    );
                    Sample::new(at, 2.4_f64.mul_add((t * 0.37).sin(), 2.5)).unwrap()
                })
                .collect();
            let search = IndicatorSearch {
                conditioning: IndicatorConditioning::Search(
                    DataSearch::new(SearchEllipsoid::isotropic(10.0).unwrap(), 0, 8).unwrap(),
                ),
                nodes: SearchEllipsoid::isotropic(6.0).unwrap(),
                max_nodes: 10,
                max_soft_nodes: 4,
                extent: TableExtent::Ellipsoid,
                multiple_grid: Some(2),
            };
            (config, data, search)
        }

        /// SI4: a planned realization on 70 × 70 nodes (two chunks) is the
        /// sequential one, bit for bit, with 1, 2 and 8 threads.
        #[test]
        fn indicator_realizations_are_identical_for_any_thread_count() {
            let (config, data, search) = setup();
            let g = grid(70);
            let sim = IndicatorSimulation::new(&config, &data, &g, &search).unwrap();
            let seed = Seed(20_261_201);
            let mut stream = seed.realization(0);
            let sequential = sim.realization(&mut || stream.random::<f64>()).unwrap();
            for threads in pools() {
                let mut fresh = seed.realization(0);
                let parallel = with_threads(threads, || {
                    indicator_realization(&sim, &mut || fresh.random::<f64>())
                })
                .unwrap()
                .unwrap();
                assert!(parallel == sequential, "{threads} threads");
            }
        }

        /// SI4 (P5, RN2): realization k of a parallel batch is realization k
        /// alone.
        #[test]
        fn indicator_realization_k_alone_equals_the_batch() {
            let (config, data, search) = setup();
            let g = grid(24);
            let sim = IndicatorSimulation::new(&config, &data, &g, &search).unwrap();
            let seed = Seed(7);
            let batch = realizations(seed, 4, |_, stream| {
                indicator_realization(&sim, &mut || stream.random::<f64>())
            })
            .unwrap();
            let mut stream = seed.realization(2);
            let alone = sim.realization(&mut || stream.random::<f64>()).unwrap();
            assert_eq!(batch[2], alone);
            assert!(batch[1] != alone, "different streams");
        }
    }

    // --- Gaussian simulation (sgsim spec step 1, SG5, SG38) ---------------

    mod gaussian {
        use super::*;
        use crate::search::{DataSearch, OnTooFewData, SearchEllipsoid, SearchOrder, TableExtent};
        use crate::simulation::{
            Axis, Collocated, ExternalDrift, GaussianConditioning, GaussianConfig, GaussianKriging,
            GaussianPolicies, GaussianSearch, Grid,
        };
        use rand::RngExt;
        use rand::distr::Open01;

        fn grid(side: usize) -> Grid {
            let axis = Axis {
                count: side,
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

        fn setup(
            policies: GaussianPolicies,
            min: usize,
            kriging: GaussianKriging,
        ) -> (GaussianConfig, Vec<Sample>, GaussianSearch) {
            let model = CovarianceModel::try_from(
                VariogramModel::new(
                    0.1,
                    vec![Structure::isotropic(Kind::Spherical, 0.9, 6.0).unwrap()],
                )
                .unwrap(),
            )
            .unwrap();
            let config = GaussianConfig::new(model, kriging, policies);
            let data = (0..25)
                .map(|i| {
                    let t = f64::from(i);
                    let at = Point3::new(
                        (t * 7.31).rem_euclid(70.0),
                        (t * 3.17).rem_euclid(70.0),
                        0.5,
                    );
                    Sample::new(at, (t * 0.37).sin()).unwrap()
                })
                .collect();
            let search = GaussianSearch {
                conditioning: GaussianConditioning::Search(
                    DataSearch::new(SearchEllipsoid::isotropic(10.0).unwrap(), min, 8).unwrap(),
                ),
                nodes: SearchEllipsoid::isotropic(6.0).unwrap(),
                max_nodes: 12,
                node_octants: None,
                extent: TableExtent::Ellipsoid,
                multiple_grid: Some(2),
                order: SearchOrder::Total,
            };
            (config, data, search)
        }

        /// SG5, SG38: a planned realization on 70 × 70 nodes (two chunks) is
        /// the sequential one, bit for bit, with 1, 2 and 8 threads, its
        /// report too (SG39); also with GSLIB's unestimated nodes, and under
        /// ordinary kriging and an external drift.
        #[test]
        fn gaussian_realizations_are_identical_for_any_thread_count() {
            let legacy = GaussianPolicies {
                too_few_data: OnTooFewData::Unestimated,
                ..GaussianPolicies::default()
            };
            let drift: Vec<Option<f64>> = (0..70_u32)
                .flat_map(|y| (0..70_u32).map(move |x| (x, y)))
                .map(|(x, y)| Some((f64::from(x) * 0.37).sin() + (f64::from(y) * 0.21).cos()))
                .collect();
            let drift = GaussianKriging::ExternalDrift(ExternalDrift::new(&drift, None).unwrap());
            let cases = [
                (GaussianPolicies::default(), 0, GaussianKriging::Simple),
                (legacy, 2, GaussianKriging::Simple),
                (GaussianPolicies::default(), 0, GaussianKriging::Ordinary),
                (GaussianPolicies::default(), 0, drift),
            ];
            for (policies, min, kriging) in cases {
                let (config, data, search) = setup(policies, min, kriging.clone());
                let g = grid(70);
                let sim = GaussianSimulation::new(&config, &data, &g, &search).unwrap();
                let seed = Seed(20_261_223);
                let mut stream = seed.realization(0);
                let sequential = sim.realization(0, &mut || stream.sample(Open01)).unwrap();
                let bits = |r: &GaussianRealization| -> Vec<Option<u64>> {
                    r.values.iter().map(|v| v.map(f64::to_bits)).collect()
                };
                for threads in pools() {
                    let mut fresh = seed.realization(0);
                    let parallel = with_threads(threads, || {
                        gaussian_realization(&sim, 0, &mut || fresh.sample(Open01))
                    })
                    .unwrap()
                    .unwrap();
                    assert_eq!(
                        bits(&parallel),
                        bits(&sequential),
                        "{threads} threads, ndmin {min}, {kriging:?}"
                    );
                    assert_eq!(parallel.report, sequential.report, "{threads} threads");
                }
                // Early nodes have fewer than 4 neighbours, and some none:
                // the counts are not vacuous.
                let counted = sequential.report.ordinary_as_simple;
                assert_eq!(
                    counted > 0,
                    kriging == GaussianKriging::Ordinary,
                    "{counted}"
                );
                let without = sequential.report.without_drift;
                assert_eq!(
                    without > 0,
                    matches!(kriging, GaussianKriging::ExternalDrift(_)),
                    "{without}"
                );
            }
        }

        /// SG5 (P5, RN2): realization k of a parallel batch is realization k
        /// alone.
        #[test]
        fn gaussian_realization_k_alone_equals_the_batch() {
            let (config, data, search) =
                setup(GaussianPolicies::default(), 0, GaussianKriging::Simple);
            let g = grid(24);
            let sim = GaussianSimulation::new(&config, &data, &g, &search).unwrap();
            let seed = Seed(7);
            let batch = realizations(seed, 4, |k, stream| {
                gaussian_realization(&sim, k, &mut || stream.sample(Open01))
            })
            .unwrap();
            let mut stream = seed.realization(2);
            let alone = sim.realization(2, &mut || stream.sample(Open01)).unwrap();
            assert_eq!(batch[2], alone);
            assert!(batch[1] != alone, "different streams");
        }

        /// SG23: with one secondary grid per realization, realization k of a
        /// batch takes grid k whatever the thread count: each equals the
        /// sequential realization k, for 1, 2 and 8 threads.
        #[test]
        fn gaussian_secondary_grids_follow_the_realization() {
            let g = grid(24);
            let grids: Vec<Vec<Option<f64>>> = (0..4_u32)
                .map(|k| {
                    (0..576_u32)
                        .map(|i| Some(f64::from(k).mul_add(1.7, f64::from(i) * 0.11).sin()))
                        .collect()
                })
                .collect();
            let kriging = GaussianKriging::Collocated(Collocated::new(&grids, 0.7, 1.0).unwrap());
            let (config, data, search) = setup(GaussianPolicies::default(), 0, kriging);
            let sim = GaussianSimulation::new(&config, &data, &g, &search).unwrap();
            let seed = Seed(11);
            let sequential: Vec<GaussianRealization> = (0..4_u64)
                .map(|k| {
                    let mut stream = seed.realization(k);
                    sim.realization(usize::try_from(k).unwrap(), &mut || stream.sample(Open01))
                        .unwrap()
                })
                .collect();
            for threads in pools() {
                let batch = with_threads(threads, || {
                    realizations(seed, 4, |k, stream| {
                        gaussian_realization(&sim, k, &mut || stream.sample(Open01))
                    })
                })
                .unwrap()
                .unwrap();
                assert_eq!(batch, sequential, "{threads} threads");
            }
            // Realization 1 on grid 0 differs: the grid is the realization's.
            let mut stream = seed.realization(1);
            let other = sim.realization(0, &mut || stream.sample(Open01)).unwrap();
            assert_ne!(other, sequential[1]);
        }
    }
}
