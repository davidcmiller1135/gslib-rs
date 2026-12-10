//! `sisim` statistical parity (`docs/spec/sisim.md` D-076 B, SI23), with
//! its variants `sisim_gs` (gridded secondary data, SI20) and `sisim_lm`
//! (prior means, SI21), which write the same output and report.
//!
//! For each statistical case, GSLIB's N realizations (`sisim.out`, and its
//! order-relation report in `sisim.dbg`) and N realizations from gslib-rs
//! (stream k of the case's seed, D-037, default policies) are reduced to the
//! same per-realization statistics, for each threshold or category k:
//! - the proportion of nodes at or below threshold k (continuous) or in
//!   category k;
//! - the indicator semivariogram along x and along y at lags 1–6 (pairs of
//!   grid nodes h apart in that direction);
//! - the order-relation correction per node: the total size of the
//!   corrections at k over all nodes (GSLIB's `nviol × aviol`, read from its
//!   debugging report).
//!
//! The rate of corrections, D-076's first choice, is printed but not
//! compared: GSLIB counts any change at all (`ccdf .ne. ccdfo`), so where
//! every neighbour is below a threshold the count records whether the
//! solver's `Σwᵢ` rounds above or below 1, which depends on `ksol` against
//! gslib-rs's factorisation (F-043). Rounding-sized corrections add ~1e-16
//! each to the total size, so it compares the behaviour, not the rounding.
//!
//! Checks (D-011, D-040):
//! - GSLIB's ensemble mean against gslib-rs's, within 5 combined standard
//!   errors `sqrt(s²_gslib/N + s²_ours/N)`;
//! - every realization of both reproduces every datum at its node, exactly.
//!
//! No model check: indicator simulation reproduces neither the global cdf
//! nor the indicator variograms exactly (the order-relation corrections and
//! the finite neighbourhoods bias both), so only GSLIB is the reference.
//! The distance of each ensemble's proportions from the global cdf is
//! printed for information.

#[cfg(test)]
mod sisim_stats {
    use gslib_rs::ccdf::{LowerTail, Middle, Tails, UpperTail};
    use gslib_rs::geometry::Point3;
    use gslib_rs::io::parse_gslib;
    use gslib_rs::model::CovarianceModel;
    use gslib_rs::random::{Seed, uniforms};
    use gslib_rs::sample::Sample;
    use gslib_rs::search::{DataSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, TableExtent};
    use gslib_rs::simulation::{
        Axis, Calibration, Grid, GriddedSecondary, IndicatorConditioning, IndicatorConfig,
        IndicatorKriging, IndicatorModels, IndicatorSearch, IndicatorSimulation, PriorMeans,
        Secondary, SisimPolicies, SoftData, SoftDraw, Variable,
    };
    use harness::compare::Comparison;
    use oracle_case::Fixture;
    use oracle_case::sisim::{DEBUG_FILE, OUTPUT_FILE, Params};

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

    fn samples(f: &Fixture, p: &Params) -> Vec<Sample> {
        let Some(file) = &p.data else {
            return Vec::new();
        };
        let data = parse_gslib(&std::fs::read_to_string(f.dir.join(file)).unwrap()).unwrap();
        let col = |c: u32| data.column(usize::try_from(c - 1).unwrap()).unwrap();
        let [cx, cy, cz] = p.coordinate_columns;
        let (xs, ys, zs, vs) = (col(cx), col(cy), col(cz), col(p.variable_column));
        (0..data.nrows())
            .map(|i| Sample::new(Point3::new(xs[i], ys[i], zs[i]), vs[i]).unwrap())
            .collect()
    }

    /// A `bicalib` calibration table as `sisim_gs` reads it (`SISIM_GS.FOR`
    /// l. 293–316): a title, `ncutv`, the secondary thresholds, a header,
    /// `ncutv + 1` rows of `K` priors, a header, `K` values of `B`.
    fn calibration(text: &str, k: usize) -> Calibration {
        let mut lines = text.lines().skip(1);
        let mut next = || lines.next().unwrap();
        let n: usize = next().trim().parse().unwrap();
        let number = |l: &str| {
            l.split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let cuts: Vec<f64> = (0..n).flat_map(|_| number(next())).collect();
        next();
        let table: Vec<f64> = (0..=n).flat_map(|_| number(next())).collect();
        next();
        let b: Vec<f64> = (0..k).flat_map(|_| number(next())).collect();
        Calibration::new(cuts, table, b).unwrap()
    }

    /// The case's secondary information: point soft data (`sisim`; GSLIB
    /// reads a negative value as missing, none here) or gridded secondary
    /// data with a calibration (`sisim_gs`; trimmed values would be missing,
    /// none here).
    fn soft(f: &Fixture, p: &Params) -> Secondary {
        let read =
            |file: &str| parse_gslib(&std::fs::read_to_string(f.dir.join(file)).unwrap()).unwrap();
        if let Some(g) = &p.gridded {
            let values = read(&g.file)
                .column(usize::try_from(g.column - 1).unwrap())
                .unwrap()
                .into_iter()
                .map(Some)
                .collect();
            let text = std::fs::read_to_string(f.dir.join(&g.calibration)).unwrap();
            let cal = calibration(&text, p.thresholds.len());
            return Secondary::Gridded(GriddedSecondary::new(values, cal).unwrap());
        }
        let Some(soft) = &p.soft else {
            return Secondary::None;
        };
        let file = parse_gslib(&std::fs::read_to_string(f.dir.join(&soft.file)).unwrap()).unwrap();
        let col = |c: u32| file.column(usize::try_from(c - 1).unwrap()).unwrap();
        let [cx, cy, cz] = soft.coordinate_columns.map(col);
        let columns: Vec<Vec<f64>> = soft.indicator_columns.iter().map(|&c| col(c)).collect();
        let locations = (0..file.nrows())
            .map(|i| Point3::new(cx[i], cy[i], cz[i]))
            .collect();
        let indicators = (0..file.nrows())
            .flat_map(|i| {
                columns
                    .iter()
                    .map(move |c| Some(c[i]).filter(|v| *v >= 0.0))
            })
            .collect();
        Secondary::Soft(
            SoftData::new(
                locations,
                p.thresholds.len(),
                indicators,
                soft.markov_bayes.clone(),
            )
            .unwrap(),
        )
    }

    /// `sisim_lm`'s prior means: one column per threshold, one row per node.
    fn priors(f: &Fixture, file: &str, k: usize) -> PriorMeans {
        let file = parse_gslib(&std::fs::read_to_string(f.dir.join(file)).unwrap()).unwrap();
        let values: Vec<Option<f64>> = file.rows().flatten().copied().map(Some).collect();
        PriorMeans::new(k, &values).unwrap()
    }

    /// The case as a gslib-rs configuration, with default policies except,
    /// without Markov–Bayes, GSLIB's soft draws once per run (the
    /// fixtures' soft data are then crisp, so the draws cannot bias the
    /// statistics).
    fn config(f: &Fixture, p: &Params) -> IndicatorConfig {
        let variable = if p.categorical {
            Variable::categorical(p.thresholds.clone(), p.global.clone()).unwrap()
        } else {
            let tails = Tails::new(
                LowerTail::Linear,
                Middle::Linear,
                UpperTail::Linear,
                p.bounds[0],
                p.bounds[1],
                None,
            )
            .unwrap();
            Variable::continuous(p.thresholds.clone(), p.global.clone(), tails).unwrap()
        };
        let models: Vec<CovarianceModel> = p
            .models_or_default()
            .iter()
            .map(|m| {
                CovarianceModel::try_from(harness::kt3d::model(m.nugget, &m.structures).unwrap())
                    .unwrap()
            })
            .collect();
        let models = match p.median_ik {
            Some(cutoff) => {
                IndicatorModels::median_gslib(&models, variable.nearest_cutoff(cutoff)).unwrap()
            }
            None => IndicatorModels::Full(models),
        };
        let kriging = p.prior_means.as_ref().map_or_else(
            || {
                if p.ordinary {
                    IndicatorKriging::Ordinary
                } else {
                    IndicatorKriging::Simple
                }
            },
            |prior| IndicatorKriging::SimpleWithPrior(priors(f, &prior.file, p.thresholds.len())),
        );
        let soft_draw = match &p.soft {
            Some(s) if s.markov_bayes.is_none() => SoftDraw::OncePerRun,
            Some(_) | None => SoftDraw::PerRealization,
        };
        let policies = SisimPolicies {
            soft_draw,
            ..SisimPolicies::default()
        };
        IndicatorConfig::new(variable, models, kriging, soft(f, p), policies).unwrap()
    }

    /// gslib-rs's realizations, each on stream k of the case's seed, with
    /// GSLIB's searches: isotropic, data up to `max_data`, nodes up to
    /// `max_nodes`, GSLIB's node-table cap. Values and violation counts.
    /// One realization: its values, and per threshold its order-relation
    /// corrections as (count, total size).
    type Run = (Vec<f64>, Vec<(usize, f64)>);

    fn ours(fixture: &Fixture, p: &Params, lattice: &Grid, data: &[Sample]) -> Vec<Run> {
        let config = config(fixture, p);
        let ellipsoid = SearchEllipsoid::isotropic(p.search_radius).unwrap();
        let search = IndicatorSearch {
            conditioning: if p.assign_to_nodes {
                IndicatorConditioning::AssignToNodes {
                    shared: OnSharedNode::Error,
                    outside: OutsideGrid::Error,
                }
            } else {
                IndicatorConditioning::Search(
                    DataSearch::new(ellipsoid, 0, usize::try_from(p.max_data).unwrap()).unwrap(),
                )
            },
            nodes: ellipsoid,
            max_nodes: usize::try_from(p.max_nodes).unwrap(),
            max_soft_nodes: p
                .soft
                .as_ref()
                .map_or(1, |s| usize::try_from(s.max_soft_nodes).unwrap()),
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            multiple_grid: (p.multiple_grid > 0).then(|| usize::try_from(p.multiple_grid).unwrap()),
        };
        let mut sim = IndicatorSimulation::new(&config, data, lattice, &search).unwrap();
        if config.policies().soft_draw == SoftDraw::OncePerRun {
            // The once-per-run draws come from a stream of their own.
            let mut stream = Seed(u64::from(p.seed)).realization(u64::MAX);
            sim = sim.with_soft_uniforms(&mut uniforms(&mut stream)).unwrap();
        }
        let k = p.thresholds.len();
        (0..u64::from(p.realizations))
            .map(|r| {
                let mut stream = Seed(u64::from(p.seed)).realization(r);
                let out = sim.realization(&mut uniforms(&mut stream)).unwrap();
                let values = out.values.into_iter().map(Option::unwrap).collect();
                let counts = (0..k)
                    .map(|t| {
                        let v = &out.violations;
                        (v.count(t).unwrap(), v.total(t).unwrap())
                    })
                    .collect();
                (values, counts)
            })
            .collect()
    }

    /// GSLIB's order-relation corrections, per realization and threshold,
    /// as (count, total size), from lines `threshold <k> number = <n>
    /// average = <a> maximum = …` of its report (`aviol` is the mean size).
    fn gslib_violations(text: &str, k: usize) -> Vec<Vec<(usize, f64)>> {
        let rows: Vec<(usize, f64)> = text
            .lines()
            .filter_map(|l| {
                let rest = l.trim().strip_prefix("threshold")?;
                let (_, after) = rest.split_once("number =")?;
                let (n, after) = after.split_once("average =")?;
                let n: usize = n.trim().parse().ok()?;
                let mean: f64 = after.split_whitespace().next()?.parse().ok()?;
                Some((n, mean * f64::from(u32::try_from(n).ok()?)))
            })
            .collect();
        rows.chunks_exact(k).map(<[(usize, f64)]>::to_vec).collect()
    }

    /// One realization's statistics, in a fixed order with their names.
    fn statistics(
        p: &Params,
        values: &[f64],
        violations: &[(usize, f64)],
        [nx, ny]: [usize; 2],
    ) -> Vec<(String, f64)> {
        let n = f64::from(u32::try_from(values.len()).unwrap());
        let mut out = Vec::new();
        for (k, &t) in p.thresholds.iter().enumerate() {
            let indicator: Vec<f64> = values
                .iter()
                .map(|&v| {
                    let hit = if p.categorical {
                        v.total_cmp(&t).is_eq()
                    } else {
                        v <= t
                    };
                    f64::from(u8::from(hit))
                })
                .collect();
            let at = |i: usize, j: usize| indicator[i + nx * j];
            out.push((
                format!("proportion[{k}]"),
                indicator.iter().sum::<f64>() / n,
            ));
            for h in 1..=LAGS {
                let (mut sx, mut cx) = (0.0, 0.0);
                for j in 0..ny {
                    for i in 0..nx - h {
                        sx = (at(i, j) - at(i + h, j)).powi(2).mul_add(0.5, sx);
                        cx += 1.0;
                    }
                }
                out.push((format!("gamma_x[{k}][{h}]"), sx / cx));
                let (mut sy, mut cy) = (0.0, 0.0);
                for j in 0..ny - h {
                    for i in 0..nx {
                        sy = (at(i, j) - at(i, j + h)).powi(2).mul_add(0.5, sy);
                        cy += 1.0;
                    }
                }
                out.push((format!("gamma_y[{k}][{h}]"), sy / cy));
            }
            let (count, total) = violations[k];
            out.push((format!("correction[{k}]"), total / n));
            out.push((
                format!("rate[{k}]"),
                f64::from(u32::try_from(count).unwrap()) / n,
            ));
        }
        out
    }

    /// Ensemble mean and the standard error of that mean.
    fn mean_se(xs: &[f64]) -> (f64, f64) {
        let n = f64::from(u32::try_from(xs.len()).unwrap());
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, (var / n).sqrt())
    }

    fn check(f: &Fixture) -> Vec<String> {
        let name = f.dir.file_name().unwrap().to_string_lossy().into_owned();
        let p = Params::from_table(&f.case.parameters).unwrap();
        let lattice = grid(&p);
        let thresholds = p.thresholds.len();
        let data = samples(f, &p);
        let out = parse_gslib(&std::fs::read_to_string(f.dir.join(OUTPUT_FILE)).unwrap()).unwrap();
        let all = out.column(0).unwrap();
        let gslib_values: Vec<Vec<f64>> = all
            .chunks_exact(lattice.len())
            .map(<[f64]>::to_vec)
            .collect();
        let gslib_viol = gslib_violations(
            &std::fs::read_to_string(f.dir.join(DEBUG_FILE)).unwrap(),
            thresholds,
        );
        let ours = ours(f, &p, &lattice, &data);
        let mut cmp = Comparison::new(&f.case);
        let runs = usize::try_from(p.realizations).unwrap();
        cmp.structure(
            gslib_values.len() == runs && gslib_viol.len() == runs && ours.len() == runs,
            || {
                format!(
                    "{} GSLIB realizations, {} reports, {} of gslib-rs's; expected {runs}",
                    gslib_values.len(),
                    gslib_viol.len(),
                    ours.len()
                )
            },
        );
        let [nx, ny, _] = lattice.counts();
        let sg: Vec<_> = gslib_values
            .iter()
            .zip(&gslib_viol)
            .map(|(v, c)| statistics(&p, v, c, [nx, ny]))
            .collect();
        let so: Vec<_> = ours
            .iter()
            .map(|(v, c)| statistics(&p, v, c, [nx, ny]))
            .collect();
        let mut worst = (0.0_f64, String::new());
        for (index, (stat, _)) in sg[0].iter().enumerate() {
            let column = |ensemble: &[Vec<(String, f64)>]| -> Vec<f64> {
                ensemble.iter().map(|r| r[index].1).collect()
            };
            let ((mg, eg), (mo, eo)) = (mean_se(&column(&sg)), mean_se(&column(&so)));
            let se = eg.hypot(eo);
            // A statistic constant in both ensembles (e.lattice. no violations)
            // agrees only if the constants are equal.
            let z = if se > 0.0 {
                (mg - mo).abs() / se
            } else if mg.to_bits() == mo.to_bits() {
                0.0
            } else {
                f64::INFINITY
            };
            if stat.starts_with("rate[") {
                // Information only (F-043).
                println!(
                    "{name}: {stat}: GSLIB {mg:.4} vs gslib-rs {mo:.4} ({z:.2} SE, not compared)"
                );
                continue;
            }
            if z > worst.0 {
                worst = (z, stat.clone());
            }
            cmp.structure(z <= SIGMAS, || {
                format!("{stat}: GSLIB {mg:.4} vs gslib-rs {mo:.4}, {z:.2} standard errors")
            });
            if let Some(rest) = stat.strip_prefix("proportion[") {
                let t: usize = rest.trim_end_matches(']').parse().unwrap();
                let target = p.global[t];
                println!(
                    "{name}: {stat}: global {target:.3}, GSLIB {mg:.3} ± {eg:.3}, gslib-rs {mo:.3} ± {eo:.3}"
                );
            }
        }
        // Data reproduction at their nodes, in every realization of both.
        for d in &data {
            let node = lattice.node_index(d.location()).unwrap();
            for (r, (a, (b, _))) in gslib_values.iter().zip(&ours).enumerate() {
                cmp.structure(a[node].to_bits() == d.value().to_bits(), || {
                    format!("GSLIB: datum at {:?}, realization {}", d.location(), r + 1)
                });
                cmp.structure(b[node].to_bits() == d.value().to_bits(), || {
                    format!(
                        "gslib-rs: datum at {:?}, realization {}",
                        d.location(),
                        r + 1
                    )
                });
            }
        }
        println!(
            "{name}: {} statistics; worst {:.2} SE ({})",
            sg[0].len(),
            worst.0,
            worst.1
        );
        cmp.failures()
            .iter()
            .map(|m| format!("{name}: {m}"))
            .collect()
    }

    /// The statistical cases: something to search.
    fn statistical(p: &Params) -> bool {
        let shortest = p.grid_spacing.iter().copied().fold(f64::INFINITY, f64::min);
        p.data.is_some() || p.search_radius >= shortest
    }

    #[test]
    fn ensembles_match_gslib() {
        let fixtures: Vec<_> = oracle_case::discover(&harness::fixture_root())
            .unwrap()
            .into_iter()
            .filter(|f| ["sisim", "sisim_gs", "sisim_lm"].contains(&f.case.program.as_str()))
            .filter(|f| statistical(&Params::from_table(&f.case.parameters).unwrap()))
            .collect();
        assert_eq!(
            fixtures.len(),
            9,
            "the nine statistical cases: seven of sisim, one each of sisim_gs and sisim_lm"
        );
        // The cases are independent: check them on scoped threads, then
        // gather the failures in fixture order.
        let failures: Vec<String> = std::thread::scope(|scope| {
            #[expect(
                clippy::needless_collect,
                reason = "spawn every case before joining any"
            )]
            let handles: Vec<_> = fixtures
                .iter()
                .map(|f| scope.spawn(move || check(f)))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        assert!(
            failures.is_empty(),
            "{} mismatches:\n{}",
            failures.len(),
            failures
                .iter()
                .take(30)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}
