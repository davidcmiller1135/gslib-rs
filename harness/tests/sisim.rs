//! gslib-rs's indicator simulation against GSLIB `sisim`'s exact-stream
//! fixtures (`docs/spec/sisim.md` D-076 A, SI22).
//!
//! The fixtures have no data and a search radius below the node spacing,
//! so every node is drawn from the global distribution: GSLIB's `beyond`
//! of one `acorni` (`SISIM.FOR` lines 786–793). Per realization, from one
//! ACORN stream (warmed up by 1 000 draws): one draw per node builds the
//! random path (RN5), then one draw per node in path order is its uniform.
//! GSLIB's output must be reproduced bit for bit twice:
//!
//! 1. from the building blocks: [`Acorn`], [`gslib_path`] and
//!    [`Tails::quantile`] (or [`draw_category`]) on the global distribution;
//! 2. by the kernel, [`IndicatorSimulation::realization`] fed the same
//!    stream.
//!
//! Both use GSLIB's tabulated tails (`LowerTabulated::GslibRawProbability`,
//! `UpperTabulated::GslibRestartAtThreshold`, D-078, D-079). How many draws
//! the default tails change is printed: the defects F-039 records, in
//! practice. The thresholds lie inside the table, so GSLIB's out-of-bounds
//! `cut(0)` is never read and middle option 3's overwrite equals the guarded
//! value (F-039).

#[cfg(test)]
mod sisim {
    use gslib_rs::ccdf::{
        Ccdf, LowerTabulated, LowerTail, Middle, ReferenceDistribution, Tails, UpperTabulated,
        UpperTail, draw_category,
    };
    use gslib_rs::io::parse_gslib;
    use gslib_rs::model::CovarianceModel;
    use gslib_rs::random::{Acorn, gslib_path};
    use gslib_rs::search::{DataSearch, SearchEllipsoid, TableExtent};
    use gslib_rs::simulation::{
        Axis, Grid, IndicatorConditioning, IndicatorConfig, IndicatorKriging, IndicatorModels,
        IndicatorSearch, IndicatorSimulation, Secondary, SisimPolicies, Variable,
    };
    use harness::compare::Comparison;
    use oracle_case::Fixture;
    use oracle_case::sisim::{OUTPUT_FILE, Params, TailOption};

    /// The exact cases: no data and a radius below the node spacing.
    fn nothing_found(p: &Params) -> bool {
        let shortest = p.grid_spacing.iter().copied().fold(f64::INFINITY, f64::min);
        p.data.is_none() && p.search_radius < shortest
    }

    fn grid(p: &Params) -> Grid {
        let axis = |a: usize| Axis {
            count: usize::try_from(p.grid_counts[a]).unwrap(),
            first_center: p.grid_origin[a],
            spacing: p.grid_spacing[a],
        };
        Grid::new(axis(0), axis(1), axis(2)).unwrap()
    }

    /// GSLIB's tabulated values: the table file's value and weight columns,
    /// trimmed by GSLIB's `[−1e21, 1e21)` (`SISIM.FOR` l. 386–429).
    fn table(f: &Fixture, p: &Params) -> Option<ReferenceDistribution> {
        let name = p.table.as_ref()?;
        let file = parse_gslib(&std::fs::read_to_string(f.dir.join(name)).unwrap()).unwrap();
        let [vc, wc] = p.table_columns.map(|c| usize::try_from(c).unwrap());
        let values = file.column(vc - 1).unwrap();
        let weights = (wc > 0).then(|| file.column(wc - 1).unwrap());
        let kept: Vec<usize> = (0..values.len())
            .filter(|&i| (-1.0e21..1.0e21).contains(&values[i]))
            .collect();
        let v: Vec<f64> = kept.iter().map(|&i| values[i]).collect();
        let w: Option<Vec<f64>> = weights.map(|w| kept.iter().map(|&i| w[i]).collect());
        Some(ReferenceDistribution::new(&v, w.as_deref()).unwrap())
    }

    /// The tails, with GSLIB's (`legacy`) or gslib-rs's tabulated rules.
    fn tails(f: &Fixture, p: &Params, legacy: bool) -> Tails {
        let lower = match p.lower {
            TailOption { option: 1, .. } => LowerTail::Linear,
            TailOption {
                option: 2,
                parameter,
            } => LowerTail::Power { omega: parameter },
            _ if legacy => LowerTail::Tabulated(LowerTabulated::GslibRawProbability),
            _ => LowerTail::Tabulated(LowerTabulated::Scaled),
        };
        let middle = match p.middle {
            TailOption { option: 1, .. } => Middle::Linear,
            TailOption {
                option: 2,
                parameter,
            } => Middle::Power { omega: parameter },
            _ => Middle::Tabulated,
        };
        let upper = match p.upper {
            TailOption { option: 1, .. } => UpperTail::Linear,
            TailOption {
                option: 2,
                parameter,
            } => UpperTail::Power { omega: parameter },
            TailOption {
                option: 4,
                parameter,
            } => UpperTail::Hyperbolic { omega: parameter },
            _ if legacy => UpperTail::Tabulated(UpperTabulated::GslibRestartAtThreshold),
            _ => UpperTail::Tabulated(UpperTabulated::Scaled),
        };
        Tails::new(lower, middle, upper, p.bounds[0], p.bounds[1], table(f, p)).unwrap()
    }

    /// The value GSLIB draws from the global distribution with `u`.
    fn global_draw(p: &Params, tails: &Tails, u: f64) -> f64 {
        if p.categorical {
            p.thresholds[draw_category(&p.global, u).unwrap()]
        } else {
            tails
                .quantile(Ccdf::new(&p.thresholds, &p.global).unwrap(), u)
                .unwrap()
        }
    }

    /// Prediction 1: the building blocks.
    fn from_blocks(p: &Params, g: &Grid, tails: &Tails) -> Vec<f64> {
        let mut acorn = Acorn::gslib(u64::from(p.seed)).unwrap();
        let levels = (p.multiple_grid > 0).then(|| usize::try_from(p.multiple_grid).unwrap());
        let mut out = Vec::new();
        for _ in 0..p.realizations {
            let path = gslib_path(&mut acorn, g, levels).unwrap();
            let mut values = vec![f64::NAN; g.len()];
            for node in path {
                values[node] = global_draw(p, tails, acorn.next_acorni());
            }
            out.extend(values);
        }
        out
    }

    /// Prediction 2: the kernel, fed GSLIB's stream.
    fn from_kernel(p: &Params, g: &Grid, tails: Tails) -> Vec<f64> {
        let variable = if p.categorical {
            Variable::categorical(p.thresholds.clone(), p.global.clone()).unwrap()
        } else {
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
        let config = IndicatorConfig::new(
            variable,
            IndicatorModels::Full(models),
            if p.ordinary {
                IndicatorKriging::Ordinary
            } else {
                IndicatorKriging::Simple
            },
            Secondary::None,
            SisimPolicies::gslib(),
        )
        .unwrap();
        let ellipsoid = SearchEllipsoid::isotropic(p.search_radius).unwrap();
        let search = IndicatorSearch {
            conditioning: IndicatorConditioning::Search(
                DataSearch::new(ellipsoid, 0, usize::try_from(p.max_data).unwrap()).unwrap(),
            ),
            nodes: ellipsoid,
            max_nodes: usize::try_from(p.max_nodes).unwrap(),
            max_soft_nodes: 1,
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            multiple_grid: (p.multiple_grid > 0).then(|| usize::try_from(p.multiple_grid).unwrap()),
        };
        let sim = IndicatorSimulation::new(&config, &[], g, &search).unwrap();
        let mut acorn = Acorn::gslib(u64::from(p.seed)).unwrap();
        let mut out = Vec::new();
        for _ in 0..p.realizations {
            let r = sim.realization(&mut || acorn.next_acorni()).unwrap();
            out.extend(r.values.into_iter().map(Option::unwrap));
        }
        out
    }

    fn check(fixture: &Fixture) -> Vec<String> {
        let name = fixture
            .dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let p = Params::from_table(&fixture.case.parameters).unwrap();
        let g = grid(&p);
        let out =
            parse_gslib(&std::fs::read_to_string(fixture.dir.join(OUTPUT_FILE)).unwrap()).unwrap();
        let gslib = out.column(0).unwrap();
        let mut cmp = Comparison::new(&fixture.case);
        cmp.structure(out.names() == ["Simulated Value"], || {
            format!("columns {:?}", out.names())
        });
        let blocks = from_blocks(&p, &g, &tails(fixture, &p, true));
        let kernel = from_kernel(&p, &g, tails(fixture, &p, true));
        for (what, ours) in [("building blocks", &blocks), ("kernel", &kernel)] {
            cmp.structure(gslib.len() == ours.len(), || {
                format!("{what}: {} values, expected {}", gslib.len(), ours.len())
            });
            for (i, (&o, &v)) in ours.iter().zip(&gslib).enumerate() {
                cmp.structure(o.to_bits() == v.to_bits(), || {
                    let (r, node) = (i.div_euclid(g.len()), i % g.len());
                    format!(
                        "{what}: realization {}, node {}: {o} vs GSLIB {v}",
                        r + 1,
                        node + 1
                    )
                });
            }
        }
        let fixed = from_blocks(&p, &g, &tails(fixture, &p, false));
        let changed = fixed
            .iter()
            .zip(&gslib)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "{name}: {} values; the default tails change {changed} of them",
            gslib.len()
        );
        cmp.failures()
            .iter()
            .map(|m| format!("{name}: {m}"))
            .collect()
    }

    #[test]
    fn gslib_sisim_streams_are_reproduced() {
        let fixtures: Vec<_> = oracle_case::discover(&harness::fixture_root())
            .unwrap()
            .into_iter()
            .filter(|f| f.case.program == "sisim")
            .filter(|f| nothing_found(&Params::from_table(&f.case.parameters).unwrap()))
            .collect();
        assert_eq!(fixtures.len(), 6, "the six exact cases");
        let failures: Vec<String> = fixtures.iter().flat_map(check).collect();
        assert!(
            failures.is_empty(),
            "{} mismatches:\n{}",
            failures.len(),
            failures
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}
