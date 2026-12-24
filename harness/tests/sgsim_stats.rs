//! `sgsim` statistical parity (`docs/spec/harness.md` step 8, R8, D-011;
//! `docs/spec/sgsim.md` D-094 C, SG29, SG36).
//!
//! For each statistical case, GSLIB's N realizations (from the fixture) and
//! N realizations from gslib-rs (stream k of the case's seed, D-037) are
//! reduced to the same per-realization statistics, in the output's units
//! (normal scores, or the data's units with the transform):
//! - the experimental semivariogram along x and along y at lags 1–6 (pairs
//!   of grid nodes h apart in that direction);
//! - the proportion of nodes below each decile: of N(0, 1) without the
//!   transform; with it, of the transform's distribution (the data's, or the
//!   reference's, with its weights), the smallest value whose cumulative
//!   weight reaches d/10;
//! - with a secondary grid (a local mean, external drift, collocated
//!   cokriging): the realization's correlation with the grid;
//! - where the transform's distribution has tied values: the proportion of
//!   nodes at the most-tied value (the spike, SG29).
//!
//! For a stationary Gaussian field the first two are unbiased for the model:
//! `E[γ̂(h)] = γ(h)` and `E[proportion below z] = Φ(z)`. (Sample quantiles
//! would be biased by each realization's own mean, which is why "per
//! quantile" is taken at fixed deciles.)
//!
//! gslib-rs runs its default policies, except where they depart from
//! GSLIB's behaviour (D-094): external drift's variance (D-089), a
//! collocated node with nothing found (D-091) and the score of tied data
//! (D-092) are GSLIB's there. Any other coercion GSLIB would make silently
//! fails the comparison, as the default fails. Separate tests check those
//! three defaults against their invariants.
//!
//! Checks, each within 5 standard errors (D-011, D-040):
//! - GSLIB's ensemble mean against gslib-rs's, with the combined standard
//!   error `sqrt(s²_gslib/N + s²_ours/N)`;
//! - unconditional cases without the transform: gslib-rs's ensemble mean
//!   against the model (R8's independent check; GSLIB's distance from the
//!   model is reported);
//! - conditional cases: every realization of both reproduces every datum
//!   at its node (relative 1e-12: with the transform the node's value is
//!   the back-transform of the datum's score).

#[cfg(test)]
mod sgsim_stats {
    use std::path::{Path, PathBuf};

    use gslib_rs::geometry::Point3;
    use gslib_rs::io::{GslibData, parse_gslib};
    use gslib_rs::model::CovarianceModel;
    use gslib_rs::random::{Seed, open_uniforms};
    use gslib_rs::sample::Sample;
    use gslib_rs::search::{DataSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, TableExtent};
    use gslib_rs::simulation::{
        Axis, Collocated, CollocatedNothingFound, DriftVariance, ExternalDrift,
        GaussianConditioning, GaussianConfig, GaussianKriging, GaussianPolicies, GaussianSearch,
        GaussianSimulation, GaussianTransform, Grid, LocalMean, LocalMeanUnits,
    };
    use gslib_rs::transform::{
        ScorePolicies, ScoreTransform, Tail, TieScore, standard_normal_quantile,
    };
    use harness::compare::{Comparison, DIRECT};
    use oracle_case::Fixture;
    use oracle_case::sgsim::{Kriging, OUTPUT_FILE, Params};

    /// The comparison bound in standard errors (D-011).
    const SIGMAS: f64 = 5.0;
    /// Lags compared along each axis.
    const LAGS: usize = 6;

    fn grid(p: &Params) -> Grid {
        let axis = |a: usize| Axis {
            count: usize::try_from(p.grid_counts[a]).unwrap(),
            first_center: p.grid_origin[a],
            spacing: p.grid_spacing[a],
        };
        Grid::new(axis(0), axis(1), axis(2)).unwrap()
    }

    fn read(dir: &Path, file: &str) -> GslibData {
        parse_gslib(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
    }

    /// Column `c` (1-based) of a file.
    fn column(file: &GslibData, c: u32) -> Vec<f64> {
        file.column(usize::try_from(c - 1).unwrap()).unwrap()
    }

    /// The conditioning data and, where the case names their columns, their
    /// weights and their own external drift.
    #[derive(Default)]
    struct Data {
        samples: Vec<Sample>,
        weights: Option<Vec<f64>>,
        drift: Option<Vec<Option<f64>>>,
    }

    fn data(dir: &Path, p: &Params) -> Data {
        let Some(file) = &p.data else {
            return Data::default();
        };
        let d = read(dir, file);
        // GSLIB: a coordinate column of 0 puts every datum at the grid's
        // origin on that axis (`SGSIM.FOR` l. 468–482).
        let coordinate = |a: usize| match p.coordinate_columns[a] {
            0 => vec![p.grid_origin[a]; d.nrows()],
            c => column(&d, c),
        };
        let (xs, ys, zs) = (coordinate(0), coordinate(1), coordinate(2));
        let vs = column(&d, p.variable_column);
        Data {
            samples: (0..d.nrows())
                .map(|i| Sample::new(Point3::new(xs[i], ys[i], zs[i]), vs[i]).unwrap())
                .collect(),
            weights: (p.weight_column > 0).then(|| column(&d, p.weight_column)),
            drift: (p.secondary_column > 0).then(|| {
                column(&d, p.secondary_column)
                    .into_iter()
                    .map(Some)
                    .collect()
            }),
        }
    }

    /// The secondary file's whole grids, one value per node.
    fn secondary_grids(dir: &Path, p: &Params, g: &Grid) -> Vec<Vec<f64>> {
        let Some(s) = &p.secondary else {
            return Vec::new();
        };
        column(&read(dir, &s.file), s.column)
            .chunks_exact(g.len())
            .map(<[f64]>::to_vec)
            .collect()
    }

    /// The transform's distribution, if any: the reference's values and
    /// weights, or the data's.
    fn distribution(dir: &Path, p: &Params, data: &Data) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
        if !p.transform {
            return None;
        }
        let from_data = || {
            (
                data.samples.iter().map(Sample::value).collect(),
                data.weights.clone(),
            )
        };
        let from_reference = |file: &String| {
            let r = read(dir, file);
            let [cv, cw] = p.reference_columns;
            (column(&r, cv), (cw > 0).then(|| column(&r, cw)))
        };
        Some(p.reference.as_ref().map_or_else(from_data, from_reference))
    }

    /// Which policies gslib-rs runs.
    #[derive(Debug, Clone, Copy)]
    enum Mode {
        /// The defaults, except GSLIB's where they depart (D-094).
        Parity,
        /// The defaults.
        Default,
    }

    fn policies(mode: Mode) -> (GaussianPolicies, ScorePolicies) {
        match mode {
            Mode::Default => (GaussianPolicies::default(), ScorePolicies::default()),
            Mode::Parity => (
                GaussianPolicies {
                    drift_variance: DriftVariance::GslibOmitsMultipliers,
                    collocated_nothing_found: CollocatedNothingFound::GslibIgnoresSecondary,
                    ..GaussianPolicies::default()
                },
                ScorePolicies {
                    ties: TieScore::GslibLocate,
                    ..ScorePolicies::default()
                },
            ),
        }
    }

    /// gslib-rs's configuration for the case.
    fn config(dir: &Path, p: &Params, g: &Grid, data: &Data, mode: Mode) -> GaussianConfig {
        let model = CovarianceModel::try_from(
            harness::vmodel::model_from(p.nugget, &p.structures).unwrap(),
        )
        .unwrap();
        let grids: Vec<Vec<Option<f64>>> = secondary_grids(dir, p, g)
            .into_iter()
            .map(|grid| grid.into_iter().map(Some).collect())
            .collect();
        let kriging = match p.kriging {
            Kriging::Simple => GaussianKriging::Simple,
            Kriging::Ordinary => GaussianKriging::Ordinary,
            // Without the transform GSLIB uses the grid as is, whatever its
            // units (`SGSIM.FOR` l. 555).
            Kriging::LocalMean => {
                GaussianKriging::LocalMean(LocalMean::new(&grids[0], LocalMeanUnits::Data).unwrap())
            }
            Kriging::ExternalDrift => GaussianKriging::ExternalDrift(
                ExternalDrift::new(&grids[0], data.drift.as_deref()).unwrap(),
            ),
            Kriging::Collocated => {
                let s = p.secondary.as_ref().unwrap();
                GaussianKriging::Collocated(
                    Collocated::new(&grids, s.correlation, s.varred).unwrap(),
                )
            }
        };
        let (policies, scores) = policies(mode);
        let config = GaussianConfig::new(model, kriging, policies);
        let Some((values, weights)) = distribution(dir, p, data) else {
            return config;
        };
        let table = ScoreTransform::new(&values, weights.as_deref(), scores).unwrap();
        let [zmin, zmax] = p.tail_limits;
        let (lower, upper) = (p.lower_tail, p.upper_tail);
        let lower = match lower.option {
            1 => Tail::Linear(zmin),
            2 => Tail::Power {
                bound: zmin,
                omega: lower.parameter,
            },
            o => panic!("lower tail {o}"),
        };
        let upper = match upper.option {
            1 => Tail::Linear(zmax),
            2 => Tail::Power {
                bound: zmax,
                omega: upper.parameter,
            },
            4 => Tail::Hyperbolic {
                omega: upper.parameter,
                max: zmax,
            },
            o => panic!("upper tail {o}"),
        };
        config.with_transform(GaussianTransform::new(table, lower, upper).unwrap())
    }

    /// GSLIB's searches: the data search (up to `max_data`) or the two-part
    /// search, the node search (up to `max_nodes`) with the same isotropic
    /// ellipsoid, GSLIB's node-table limits.
    fn searches(p: &Params) -> GaussianSearch {
        assert_eq!(p.max_per_octant, 0, "octants are not compared here");
        let ellipsoid = SearchEllipsoid::isotropic(p.search_radius).unwrap();
        let conditioning = if p.assign_to_nodes && p.data.is_some() {
            GaussianConditioning::AssignToNodes {
                shared: OnSharedNode::Error,
                outside: OutsideGrid::Error,
            }
        } else {
            GaussianConditioning::Search(
                DataSearch::new(
                    ellipsoid,
                    usize::try_from(p.min_data).unwrap(),
                    usize::try_from(p.max_data).unwrap(),
                )
                .unwrap(),
            )
        };
        GaussianSearch {
            conditioning,
            nodes: ellipsoid,
            max_nodes: usize::try_from(p.max_nodes).unwrap(),
            node_octants: None,
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            multiple_grid: (p.multiple_grid > 0).then(|| usize::try_from(p.multiple_grid).unwrap()),
        }
    }

    /// gslib-rs's realizations, realization k from stream k of the seed.
    fn ours(p: &Params, grid: &Grid, data: &Data, config: &GaussianConfig) -> Vec<Vec<f64>> {
        let simulation =
            GaussianSimulation::new(config, &data.samples, grid, &searches(p)).unwrap();
        (0..u64::from(p.realizations))
            .map(|k| {
                let mut stream = Seed(u64::from(p.seed)).realization(k);
                simulation
                    .realization(usize::try_from(k).unwrap(), &mut open_uniforms(&mut stream))
                    .unwrap()
                    .values
                    .into_iter()
                    .map(Option::unwrap)
                    .collect()
            })
            .collect()
    }

    /// What a case's statistics are measured against.
    struct Measures {
        counts: [usize; 2],
        /// The names and values of the "below" thresholds.
        thresholds: Vec<(String, f64)>,
        /// The secondary grids: one for every realization, or one each.
        secondary: Vec<Vec<f64>>,
        /// The most-tied value of the transform's distribution, if any.
        spike: Option<f64>,
    }

    fn measures(dir: &Path, p: &Params, g: &Grid, data: &Data) -> Measures {
        let [nx, ny, _] = g.counts();
        let distribution = distribution(dir, p, data);
        let thresholds = distribution.as_ref().map_or_else(
            || {
                (1..=9_u32)
                    .map(|d| {
                        let z = standard_normal_quantile(f64::from(d) / 10.0).unwrap();
                        (format!("below_q{d}"), z)
                    })
                    .collect()
            },
            |(values, weights)| deciles(values, weights.as_deref()),
        );
        Measures {
            counts: [nx, ny],
            thresholds,
            secondary: secondary_grids(dir, p, g),
            spike: distribution.and_then(|(values, _)| spike(&values)),
        }
    }

    /// For d = 1–9, the smallest value whose cumulative weight reaches d/10
    /// of the total (equal weights without them).
    fn deciles(values: &[f64], weights: Option<&[f64]>) -> Vec<(String, f64)> {
        let mut rows: Vec<(f64, f64)> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, weights.map_or(1.0, |w| w[i])))
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = rows.iter().map(|r| r.1).sum();
        (1..=9_u32)
            .map(|d| {
                let target = f64::from(d) / 10.0 * total;
                let mut cumulative = 0.0;
                let (value, _) = rows
                    .iter()
                    .find(|r| {
                        cumulative += r.1;
                        cumulative >= target
                    })
                    .unwrap();
                (format!("below_q{d}"), *value)
            })
            .collect()
    }

    /// The value tied most often (the smaller on a tie), if any is tied.
    fn spike(values: &[f64]) -> Option<f64> {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted
            .chunk_by(|a, b| a.to_bits() == b.to_bits())
            .filter(|run| run.len() > 1)
            .fold(None, |best: Option<&[f64]>, run| match best {
                Some(b) if b.len() >= run.len() => Some(b),
                _ => Some(run),
            })
            .map(|run| run[0])
    }

    /// Whether a value is the spike's, allowing for the back-transform's
    /// rounding between two equal table values.
    fn at_spike(v: f64, spike: f64) -> bool {
        (v - spike).abs() <= 1e-12 * spike.abs().max(1.0)
    }

    fn fraction(count: usize, of: usize) -> f64 {
        f64::from(u32::try_from(count).unwrap()) / f64::from(u32::try_from(of).unwrap())
    }

    fn correlation(a: &[f64], b: &[f64]) -> f64 {
        let n = f64::from(u32::try_from(a.len()).unwrap());
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            let (dx, dy) = (x - ma, y - mb);
            sab = dx.mul_add(dy, sab);
            saa = dx.mul_add(dx, saa);
            sbb = dy.mul_add(dy, sbb);
        }
        sab / (saa * sbb).sqrt()
    }

    /// Realization k's statistics, in a fixed order with their names.
    fn statistics(k: usize, values: &[f64], m: &Measures) -> Vec<(String, f64)> {
        let [nx, ny] = m.counts;
        let at = |i: usize, j: usize| values[i + nx * j];
        let mut out = Vec::new();
        for h in 1..=LAGS {
            let (mut sx, mut nxp) = (0.0, 0.0);
            for j in 0..ny {
                for i in 0..nx - h {
                    sx = (at(i, j) - at(i + h, j)).powi(2).mul_add(0.5, sx);
                    nxp += 1.0;
                }
            }
            out.push((format!("gamma_x[{h}]"), sx / nxp));
            let (mut sy, mut nyp) = (0.0, 0.0);
            for j in 0..ny - h {
                for i in 0..nx {
                    sy = (at(i, j) - at(i, j + h)).powi(2).mul_add(0.5, sy);
                    nyp += 1.0;
                }
            }
            out.push((format!("gamma_y[{h}]"), sy / nyp));
        }
        for (name, z) in &m.thresholds {
            let below = values.iter().filter(|&&v| v < *z).count();
            out.push((name.clone(), fraction(below, values.len())));
        }
        let own = if m.secondary.len() == 1 { 0 } else { k };
        if let Some(s) = m.secondary.get(own) {
            out.push(("corr_secondary".to_owned(), correlation(values, s)));
        }
        if let Some(spike) = m.spike {
            let tied = values.iter().filter(|&&v| at_spike(v, spike)).count();
            out.push(("spike".to_owned(), fraction(tied, values.len())));
        }
        out
    }

    /// The dot product of two equally long slices.
    fn dot(left: &[f64], right: &[f64]) -> f64 {
        left.iter().zip(right).map(|(l, r)| l * r).sum()
    }

    /// Ensemble mean and the standard error of that mean.
    fn mean_se(xs: &[f64]) -> (f64, f64) {
        let n = f64::from(u32::try_from(xs.len()).unwrap());
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, (var / n).sqrt())
    }

    fn check(fixture: &Fixture) -> Vec<String> {
        let dir = &fixture.dir;
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let p = Params::from_table(&fixture.case.parameters).unwrap();
        let g = grid(&p);
        let data = data(dir, &p);
        let out = read(dir, OUTPUT_FILE);
        let all = out.column(0).unwrap();
        let gslib: Vec<Vec<f64>> = all.chunks_exact(g.len()).map(<[f64]>::to_vec).collect();
        let ours = ours(&p, &g, &data, &config(dir, &p, &g, &data, Mode::Parity));
        let mut cmp = Comparison::new(&fixture.case);
        cmp.structure(
            gslib.len() == ours.len() && all.len() == gslib.len() * g.len(),
            || {
                format!(
                    "{} GSLIB values for {} realizations of {} nodes",
                    all.len(),
                    ours.len(),
                    g.len()
                )
            },
        );
        let measured = measures(dir, &p, &g, &data);
        let per = |runs: &[Vec<f64>]| -> Vec<Vec<(String, f64)>> {
            runs.iter()
                .enumerate()
                .map(|(k, r)| statistics(k, r, &measured))
                .collect()
        };
        let (sg, so) = (per(&gslib), per(&ours));
        let model = harness::vmodel::model_from(p.nugget, &p.structures).unwrap();
        let against_model = data.samples.is_empty() && !p.transform;
        let (mut worst_parity, mut worst_ours, mut worst_gslib) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (k, (stat, _)) in sg[0].iter().enumerate() {
            let column =
                |s: &[Vec<(String, f64)>]| -> Vec<f64> { s.iter().map(|r| r[k].1).collect() };
            let ((mg, eg), (mo, eo)) = (mean_se(&column(&sg)), mean_se(&column(&so)));
            let z = (mg - mo).abs() / eg.hypot(eo);
            worst_parity = worst_parity.max(z);
            cmp.structure(z <= SIGMAS, || {
                format!("{stat}: GSLIB {mg:.4} vs gslib-rs {mo:.4}, {z:.2} standard errors")
            });
            if against_model {
                let target = model_value(stat, &model);
                let (zo, zg) = ((mo - target).abs() / eo, (mg - target).abs() / eg);
                worst_ours = worst_ours.max(zo);
                worst_gslib = worst_gslib.max(zg);
                cmp.structure(zo <= SIGMAS, || {
                    format!(
                        "{stat}: gslib-rs {mo:.4} vs model {target:.4}, {zo:.2} standard errors"
                    )
                });
            }
        }
        // Data reproduction at their nodes, in every realization of both.
        for datum in &data.samples {
            let node = g.node_index(datum.location()).unwrap();
            for (r, (theirs, mine)) in gslib.iter().zip(&ours).enumerate() {
                let at = || format!("datum at {:?}, realization {}", datum.location(), r + 1);
                cmp.value("data_gslib", datum.value(), theirs[node], 1.0, DIRECT, at);
                cmp.value("data_ours", datum.value(), mine[node], 1.0, DIRECT, at);
            }
        }
        println!(
            "{name}: {} statistics; worst GSLIB vs gslib-rs {worst_parity:.2} SE{}",
            sg[0].len(),
            if against_model {
                format!("; vs model: gslib-rs {worst_ours:.2} SE, GSLIB {worst_gslib:.2} SE")
            } else {
                String::new()
            }
        );
        cmp.failures()
            .iter()
            .map(|m| format!("{name}: {m}"))
            .collect()
    }

    /// The model's value of a statistic: γ(h) for variograms (isotropic
    /// model, unit spacing), the decile for proportions.
    fn model_value(stat: &str, model: &gslib_rs::model::VariogramModel) -> f64 {
        if let Some(rest) = stat.strip_prefix("below_q") {
            return f64::from(rest.parse::<u32>().unwrap()) / 10.0;
        }
        let h: f64 = stat
            .split_once('[')
            .and_then(|(_, rest)| rest.strip_suffix(']'))
            .unwrap()
            .parse()
            .unwrap();
        model.gamma(Point3::default(), Point3::new(h, 0.0, 0.0))
    }

    /// The statistical cases: those with something to search.
    fn statistical(p: &Params) -> bool {
        let shortest = p.grid_spacing.iter().copied().fold(f64::INFINITY, f64::min);
        p.data.is_some() || p.search_radius >= shortest
    }

    #[test]
    fn ensembles_match_gslib_and_the_model() {
        let fixtures: Vec<_> = oracle_case::discover(&harness::fixture_root())
            .unwrap()
            .into_iter()
            .filter(|f| f.case.program == "sgsim")
            .filter(|f| statistical(&Params::from_table(&f.case.parameters).unwrap()))
            .collect();
        assert!(!fixtures.is_empty(), "no statistical sgsim fixtures found");
        // Each case on its own thread: the results do not depend on it.
        let failures: Vec<String> = std::thread::scope(|s| {
            #[expect(
                clippy::needless_collect,
                reason = "every thread is spawned before any is joined, so the cases run at once"
            )]
            let handles: Vec<_> = fixtures.iter().map(|f| s.spawn(|| check(f))).collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let mut per_case: Vec<(&str, usize)> = Vec::new();
        for case in failures
            .iter()
            .filter_map(|m| m.split_once(':').map(|(c, _)| c))
        {
            match per_case.iter_mut().find(|(c, _)| *c == case) {
                Some((_, n)) => *n += 1,
                None => per_case.push((case, 1)),
            }
        }
        assert!(
            failures.is_empty(),
            "{} mismatches ({per_case:?}):\n{}",
            failures.len(),
            failures
                .iter()
                .take(30)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    /// One `sgsim` case's parameters and its directory (with its inputs).
    fn case(name: &str) -> (Params, PathBuf) {
        let f =
            oracle_case::load_fixture(&harness::fixture_root().join("sgsim").join(name)).unwrap();
        (Params::from_table(&f.case.parameters).unwrap(), f.dir)
    }

    /// Twice the mean of `(truth − y₁)² − (y₁ − y₂)²` over `truths` draws of
    /// a field from `model` plus the drift `a₀ + β·m(x)` at one target node
    /// and 5 data, each with two realizations `y₁`, `y₂` of the target.
    fn exchangeability(
        model: &CovarianceModel,
        policies: GaussianPolicies,
        truths: u64,
    ) -> (f64, f64) {
        // The data's drift spans 0–0.8; the target's is beyond it, so the
        // Lagrange terms GSLIB leaves out are large.
        let target_drift = 1.2;
        let sites: [(f64, f64, f64); 5] = [
            (2.5, 0.5, 0.0),
            (0.5, 3.0, 0.2),
            (-2.0, 1.5, 0.4),
            (1.5, -3.5, 0.6),
            (-1.5, -2.0, 0.8),
        ];
        let (a0, beta) = (0.5_f64, 3.0_f64);
        let target = Point3::new(0.5, 0.5, 0.5);
        let points: Vec<Point3> = std::iter::once(target)
            .chain(sites.iter().map(|&(x, y, _)| Point3::new(x, y, 0.5)))
            .collect();
        let drift: Vec<f64> = std::iter::once(target_drift)
            .chain(sites.iter().map(|s| s.2))
            .collect();
        let size = points.len();
        let lower =
            nalgebra::DMatrix::from_fn(size, size, |i, j| model.covariance(points[i], points[j]))
                .cholesky()
                .unwrap()
                .l();
        let one = Axis {
            count: 1,
            first_center: 0.5,
            spacing: 1.0,
        };
        let cell = Grid::new(one, one, one).unwrap();
        let data_drift: Vec<Option<f64>> = drift[1..].iter().copied().map(Some).collect();
        let config = GaussianConfig::new(
            model.clone(),
            GaussianKriging::ExternalDrift(
                ExternalDrift::new(&[Some(target_drift)], Some(&data_drift)).unwrap(),
            ),
            policies,
        );
        let ellipsoid = SearchEllipsoid::isotropic(12.0).unwrap();
        let search = GaussianSearch {
            conditioning: GaussianConditioning::Search(DataSearch::new(ellipsoid, 0, 8).unwrap()),
            nodes: ellipsoid,
            max_nodes: 12,
            node_octants: None,
            extent: TableExtent::Ellipsoid,
            multiple_grid: None,
        };
        let differences: Vec<f64> = (0..truths)
            .map(|t| {
                let mut stream = Seed(20_261_224).realization(t);
                let mut uniform = open_uniforms(&mut stream);
                let normals = nalgebra::DVector::from_fn(size, |_, _| {
                    standard_normal_quantile(uniform()).unwrap()
                });
                let field = &lower * normals;
                let truth = |i: usize| beta.mul_add(drift[i], field[i] + a0);
                let samples: Vec<Sample> = (1..size)
                    .map(|i| Sample::new(points[i], truth(i)).unwrap())
                    .collect();
                let simulation =
                    GaussianSimulation::new(&config, &samples, &cell, &search).unwrap();
                let draw = |r: u64| {
                    let mut s = Seed(20_261_225).realization(2 * t + r);
                    simulation
                        .realization(0, &mut open_uniforms(&mut s))
                        .unwrap()
                        .values[0]
                        .unwrap()
                };
                let (y1, y2) = (draw(0), draw(1));
                // (truth − y₁)² − (y₁ − y₂)², as a difference of squares.
                let (error, spread) = (truth(0) - y1, y1 - y2);
                (error - spread) * (error + spread)
            })
            .collect();
        mean_se(&differences)
    }

    /// D-089's default against its invariant: given the data, the truth and
    /// a realization are exchangeable. For a field drawn from the model plus
    /// any drift `a₀ + β·m(x)`, the target's error `truth − y*` has the
    /// variance `σ²_e` of the system solved, whatever `a₀` and `β`; two
    /// realizations `y₁`, `y₂` are `y* + σ·ε`. So `E[(truth − y₁)²] = σ²_e +
    /// σ²` and `E[(y₁ − y₂)²] = 2σ²`, and their difference has mean 0
    /// exactly when `σ² = σ²_e`. (D-094's "the model's variogram" cannot test
    /// it, F-046; D-099.) 2000 exact draws (Cholesky) of `stats_drift`'s model with
    /// `a₀ = 0.5`, `β = 3`; GSLIB's variance, without the multipliers, is
    /// shown to fail the same test.
    #[test]
    fn external_drift_default_makes_the_truth_exchangeable() {
        let (p, _) = case("stats_drift");
        let model = CovarianceModel::try_from(
            harness::vmodel::model_from(p.nugget, &p.structures).unwrap(),
        )
        .unwrap();
        let (d, se) = exchangeability(&model, GaussianPolicies::default(), 2000);
        let gslib = GaussianPolicies {
            drift_variance: DriftVariance::GslibOmitsMultipliers,
            ..GaussianPolicies::default()
        };
        let (dg, seg) = exchangeability(&model, gslib, 2000);
        println!(
            "external drift: E[(truth - y1)^2 - (y1 - y2)^2] = {d:.4} ({:.2} SE); \
             GSLIB's variance {dg:.4} ({:.2} SE)",
            d / se,
            dg / seg
        );
        assert!(d.abs() <= SIGMAS * se, "default: {d:.4}, {:.2} SE", d / se);
        assert!(dg > SIGMAS * seg, "GSLIB's: {dg:.4}, {:.2} SE", dg / seg);
    }

    /// D-091's default against its invariant: with nothing found a node is
    /// drawn from the collocated system alone, N(ρ·s, C(0) − ρ²), so at
    /// `stats_collocated`'s unit sill `E[(y − ρ·s)²] = 1 − ρ²` and the slope
    /// of y on s is ρ (s the node's secondary score). `stats_collocated`'s
    /// model, correlation and grids, without data and with a search radius
    /// below the node spacing, so nothing is ever found; GSLIB's rule
    /// (N(0, 1), the secondary ignored) is shown to fail.
    #[test]
    fn collocated_default_draws_from_the_collocated_variance() {
        let (mut p, dir) = case("stats_collocated");
        p.data = None;
        p.search_radius = 0.5;
        let g = grid(&p);
        let none = Data::default();
        let rho = p.secondary.as_ref().unwrap().correlation;
        let run = |mode: Mode| {
            let config = config(&dir, &p, &g, &none, mode);
            let GaussianKriging::Collocated(collocated) = config.kriging() else {
                panic!("stats_collocated is collocated")
            };
            let (mut spreads, mut slopes) = (Vec::new(), Vec::new());
            for (k, values) in ours(&p, &g, &none, &config).iter().enumerate() {
                let scores = collocated.scores(k).unwrap();
                let count = f64::from(u32::try_from(values.len()).unwrap());
                let residual = values
                    .iter()
                    .zip(scores)
                    .map(|(value, score)| rho.mul_add(-score, *value).powi(2));
                spreads.push(residual.sum::<f64>() / count);
                slopes.push(dot(values, scores) / dot(scores, scores));
            }
            (mean_se(&spreads), mean_se(&slopes))
        };
        let (spread, slope) = run(Mode::Default);
        let (spread_gslib, slope_gslib) = run(Mode::Parity);
        let variance = rho.mul_add(-rho, 1.0);
        let errors = |(value, se): (f64, f64), target: f64| (value - target) / se;
        let (zv, zb) = (errors(spread, variance), errors(slope, rho));
        let (zvg, zbg) = (errors(spread_gslib, variance), errors(slope_gslib, rho));
        println!(
            "collocated, nothing found: E[(y - rho s)^2] {:.4} ({zv:.2} SE from {variance}), \
             slope {:.4} ({zb:.2} SE from {rho}); GSLIB's rule {:.4} ({zvg:.2} SE), {:.4} \
             ({zbg:.2} SE)",
            spread.0, slope.0, spread_gslib.0, slope_gslib.0
        );
        assert!(
            zv.abs() <= SIGMAS && zb.abs() <= SIGMAS,
            "default: {zv:.2} and {zb:.2} SE"
        );
        assert!(
            zvg.abs() > SIGMAS && zbg.abs() > SIGMAS,
            "GSLIB's rule: {zvg:.2} and {zbg:.2} SE"
        );
    }

    /// D-092's default against its invariant (SG29): with tied data scored
    /// at the midpoint of their run, the proportion of nodes at the tied
    /// value is within 5 standard errors of the run's weight (`stats_spike`:
    /// 12 of 40 equally weighted data, 0.3). GSLIB's score, the run's first
    /// row, is reported but not required to fail (F-046).
    #[test]
    fn spike_default_reproduces_the_runs_weight() {
        let (p, dir) = case("stats_spike");
        let g = grid(&p);
        let data = data(&dir, &p);
        let values: Vec<f64> = data.samples.iter().map(Sample::value).collect();
        let tied = spike(&values).unwrap();
        let weight = fraction(
            values.iter().filter(|&&v| at_spike(v, tied)).count(),
            values.len(),
        );
        let proportion = |mode: Mode| {
            let runs = ours(&p, &g, &data, &config(&dir, &p, &g, &data, mode));
            let each: Vec<f64> = runs
                .iter()
                .map(|r| fraction(r.iter().filter(|&&v| at_spike(v, tied)).count(), r.len()))
                .collect();
            mean_se(&each)
        };
        let ((m, se), (mg, seg)) = (proportion(Mode::Default), proportion(Mode::Parity));
        println!(
            "spike at {tied}: weight {weight}; default {m:.4} ({:.2} SE), GSLIB's score {mg:.4} \
             ({:.2} SE)",
            (m - weight) / se,
            (mg - weight) / seg
        );
        assert!(
            (m - weight).abs() <= SIGMAS * se,
            "default {m:.4} ± {se:.4}"
        );
    }
}
