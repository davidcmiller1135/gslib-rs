//! `sisim` end to end (`docs/spec/sisim.md` SI25, SI26, D-077): each form's
//! output, parsed back, equals the library's run of the configuration the
//! flags document, built here from the library's types, bit for bit.
//!
//! The library runs plan each realization sequentially
//! (`IndicatorSimulation::realization`); the CLI plans in parallel, which
//! is bit for bit the same (SI3).

#[cfg(test)]
mod sisim {
    use std::path::{Path, PathBuf};

    use assert_cmd::Command;
    use gslib_rs::ccdf::{
        LowerTabulated, LowerTail, Middle, ReferenceDistribution, Tails, UpperTabulated, UpperTail,
    };
    use gslib_rs::geometry::Point3;
    use gslib_rs::io::read_gslib;
    use gslib_rs::model::{CovarianceModel, Kind, Structure, VariogramModel};
    use gslib_rs::random::{Seed, uniforms};
    use gslib_rs::sample::Sample;
    use gslib_rs::search::{DataSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, TableExtent};
    use gslib_rs::simulation::{
        Axis, Calibration, Grid, GriddedSecondary, IndicatorConditioning, IndicatorConfig,
        IndicatorKriging, IndicatorModels, IndicatorSearch, IndicatorSimulation, PriorMeans,
        Secondary, SisimPolicies, SoftData, SoftDraw, Variable,
    };
    use predicates::str::contains;
    use tempfile::TempDir;

    const SEED: u64 = 4242;
    const NSIM: usize = 3;
    /// `--unest`'s default, GSLIB's `UNEST` for `sisim`.
    const UNEST: f64 = -99.0;
    /// An 8 × 6 grid of unit cells from (0.5, 0.5).
    const GRID: [&str; 4] = ["--grid-x", "8:0.5:1", "--grid-y", "6:0.5:1"];
    const NODES: usize = 48;
    /// Hard data (x, y, value): five at nodes, one between them.
    const HARD: [(f64, f64, f64); 6] = [
        (1.5, 0.5, 0.8),
        (5.5, 2.5, 2.6),
        (3.5, 4.5, 1.7),
        (6.5, 5.5, 3.9),
        (0.5, 3.5, 2.2),
        (2.2, 1.9, 1.1),
    ];
    /// The same locations with category codes.
    const CODES: [f64; 6] = [1.0, 3.0, 2.0, 3.0, 2.0, 1.0];
    /// Three indicator models, as `--indicator-model` and as the library's.
    const MODELS: [(&str, f64, Kind, f64, f64); 3] = [
        ("0.02/sph:0.15:4", 0.02, Kind::Spherical, 0.15, 4.0),
        ("0.02/sph:0.23:5", 0.02, Kind::Spherical, 0.23, 5.0),
        ("0.03/exp:0.14:6", 0.03, Kind::Exponential, 0.14, 6.0),
    ];

    fn bin() -> Command {
        Command::cargo_bin("gslib-rs").unwrap()
    }

    fn write(dir: &TempDir, name: &str, contents: &str) -> String {
        let path = dir.path().join(name);
        std::fs::write(&path, contents).unwrap();
        path.to_str().unwrap().to_owned()
    }

    fn table(title: &str, names: &[&str], rows: &[Vec<f64>]) -> String {
        let mut text = format!("{title}\n{}\n", names.len());
        for n in names {
            text.push_str(n);
            text.push('\n');
        }
        for r in rows {
            let line: Vec<String> = r.iter().map(f64::to_string).collect();
            text.push_str(&line.join(" "));
            text.push('\n');
        }
        text
    }

    fn data_file(dir: &TempDir, values: impl Fn(usize) -> f64) -> String {
        let rows: Vec<Vec<f64>> = HARD
            .iter()
            .enumerate()
            .map(|(i, &(x, y, _))| vec![x, y, 0.0, values(i)])
            .collect();
        write(
            dir,
            "data.dat",
            &table("hard", &["x", "y", "z", "v"], &rows),
        )
    }

    fn samples(values: impl Fn(usize) -> f64) -> Vec<Sample> {
        HARD.iter()
            .enumerate()
            .map(|(i, &(x, y, _))| Sample::new(Point3::new(x, y, 0.0), values(i)).unwrap())
            .collect()
    }

    fn value(i: usize) -> f64 {
        HARD[i].2
    }

    fn code(i: usize) -> f64 {
        CODES[i]
    }

    fn grid() -> Grid {
        let axis = |count| Axis {
            count,
            first_center: 0.5,
            spacing: 1.0,
        };
        let one = Axis {
            count: 1,
            first_center: 0.0,
            spacing: 1.0,
        };
        Grid::new(axis(8), axis(6), one).unwrap()
    }

    fn model(nugget: f64, kind: Kind, cc: f64, range: f64) -> CovarianceModel {
        let s = Structure::isotropic(kind, cc, range).unwrap();
        CovarianceModel::try_from(VariogramModel::new(nugget, vec![s]).unwrap()).unwrap()
    }

    fn models() -> Vec<CovarianceModel> {
        MODELS
            .iter()
            .map(|&(_, c0, kind, cc, a)| model(c0, kind, cc, a))
            .collect()
    }

    fn model_flags() -> Vec<&'static str> {
        MODELS
            .iter()
            .flat_map(|m| ["--indicator-model", m.0])
            .collect()
    }

    /// The CLI's searches with their default flags: data and nodes
    /// unlimited, 24 data, 12 nodes, one soft node, the ellipsoid's extent.
    fn default_search() -> IndicatorSearch {
        IndicatorSearch {
            conditioning: IndicatorConditioning::Search(
                DataSearch::new(SearchEllipsoid::unlimited(), 0, 24).unwrap(),
            ),
            nodes: SearchEllipsoid::unlimited(),
            max_nodes: 12,
            max_soft_nodes: 1,
            extent: TableExtent::Ellipsoid,
            multiple_grid: None,
        }
    }

    /// The last column of each realization the CLI wrote, and its name.
    fn cli(args: &[&str]) -> Vec<(String, Vec<f64>)> {
        let dir = TempDir::new().unwrap();
        let prefix = dir.path().join("out");
        bin()
            .arg("sisim")
            .args(GRID)
            .args(args)
            .args(["--nsim", &NSIM.to_string(), "--seed", &SEED.to_string()])
            .arg("--out-prefix")
            .arg(&prefix)
            .assert()
            .success();
        (0..NSIM)
            .map(|i| {
                let file = read_gslib(realization(&prefix, i)).unwrap();
                let last = file.ncols() - 1;
                (file.names()[last].clone(), file.column(last).unwrap())
            })
            .collect()
    }

    fn realization(prefix: &Path, i: usize) -> PathBuf {
        PathBuf::from(format!("{}_{i}.gslib", prefix.display()))
    }

    /// The library's realizations: realization i on stream i of `SEED`,
    /// soft values drawn once per run from stream `u64::MAX`.
    fn library(
        config: &IndicatorConfig,
        data: &[Sample],
        search: &IndicatorSearch,
    ) -> Vec<Vec<Option<f64>>> {
        let g = grid();
        let mut sim = IndicatorSimulation::new(config, data, &g, search).unwrap();
        if config.policies().soft_draw == SoftDraw::OncePerRun
            && matches!(config.secondary(), Secondary::Soft(_))
        {
            let mut stream = Seed(SEED).realization(u64::MAX);
            sim = sim.with_soft_uniforms(&mut uniforms(&mut stream)).unwrap();
        }
        (0..NSIM)
            .map(|i| {
                let mut stream = Seed(SEED).realization(u64::try_from(i).unwrap());
                sim.realization(&mut uniforms(&mut stream)).unwrap().values
            })
            .collect()
    }

    /// The CLI's `sim_i` columns equal the library's values, `None` written
    /// as `UNEST`, bit for bit.
    fn assert_full_form(
        args: &[&str],
        config: &IndicatorConfig,
        data: &[Sample],
        search: &IndicatorSearch,
    ) {
        let ours = cli(args);
        let theirs = library(config, data, search);
        for (i, ((name, written), values)) in ours.iter().zip(&theirs).enumerate() {
            assert_eq!(name, &format!("sim_{i}"));
            let expected: Vec<f64> = values.iter().map(|v| v.unwrap_or(UNEST)).collect();
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(written), bits(&expected), "realization {i}");
        }
        assert_ne!(ours[0].1, ours[1].1, "realizations differ");
    }

    fn continuous(thresholds: Vec<f64>, cdf: Vec<f64>, tails: Tails) -> Variable {
        Variable::continuous(thresholds, cdf, tails).unwrap()
    }

    fn linear(zmin: f64, zmax: f64) -> Tails {
        Tails::new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Linear,
            zmin,
            zmax,
            None,
        )
        .unwrap()
    }

    fn config(
        variable: Variable,
        models: IndicatorModels,
        kriging: IndicatorKriging,
        secondary: Secondary,
        policies: SisimPolicies,
    ) -> IndicatorConfig {
        IndicatorConfig::new(variable, models, kriging, secondary, policies).unwrap()
    }

    /// SI25: the old form is one continuous threshold, its cdf the
    /// proportion of data at or below it, linear tails over `t ∓ (1 + |t|)`,
    /// the shared model, simple kriging, default policies; `ind_i` is the
    /// value at or below `t`. At `t = 1.7`, a datum equal to the threshold
    /// counts as below (`z ≤ t`, F-037): 3 of 6 data, and its node is 1.
    #[test]
    fn old_form_is_the_libraries_one_threshold_configuration() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        for (t, extra) in [("1.7", None), ("2.4", Some("--assign-data"))] {
            let mut args = vec![
                "--data",
                &data,
                "--threshold",
                t,
                "--structure",
                "sph:0.25:4",
            ];
            args.extend(extra);
            let ours = cli(&args);

            let t: f64 = t.parse().unwrap();
            let below = HARD.iter().filter(|h| h.2 <= t).count();
            let p0 = [3.0 / 6.0, 4.0 / 6.0][usize::from(extra.is_some())];
            assert_eq!(below, [3, 4][usize::from(extra.is_some())]);
            let c = config(
                continuous(
                    vec![t],
                    vec![p0],
                    linear(t - (1.0 + t.abs()), t + (1.0 + t.abs())),
                ),
                IndicatorModels::Full(vec![model(0.0, Kind::Spherical, 0.25, 4.0)]),
                IndicatorKriging::Simple,
                Secondary::None,
                SisimPolicies::default(),
            );
            let search = IndicatorSearch {
                conditioning: if extra.is_some() {
                    IndicatorConditioning::AssignToNodes {
                        shared: OnSharedNode::Error,
                        outside: OutsideGrid::Error,
                    }
                } else {
                    default_search().conditioning
                },
                ..default_search()
            };
            let theirs = library(&c, &samples(value), &search);
            for (i, ((name, written), values)) in ours.iter().zip(&theirs).enumerate() {
                assert_eq!(name, &format!("ind_{i}"));
                let expected: Vec<f64> = values
                    .iter()
                    .map(|v| if v.unwrap() <= t { 1.0 } else { 0.0 })
                    .collect();
                assert_eq!(written, &expected, "t = {t}, realization {i}");
                if extra.is_none() {
                    assert_eq!(
                        written[4 * 8 + 3].to_bits(),
                        1.0_f64.to_bits(),
                        "the datum 1.7 at (3.5, 4.5)"
                    );
                }
            }
            assert_ne!(ours[0].1, ours[1].1, "realizations differ");
        }
    }

    /// SI26: thresholds with a cdf, a model each, power and hyperbolic
    /// tails, ordinary kriging, multiple grids, a finite search.
    #[test]
    fn continuous_full_form_with_tails_and_ordinary_kriging() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        let mut args = vec![
            "--data",
            &data,
            "--thresholds",
            "1,2,3",
            "--cdf",
            "0.2,0.5,0.8",
            "--zmin",
            "0",
            "--zmax",
            "6",
            "--lower-tail",
            "power:2",
            "--middle",
            "power:0.5",
            "--upper-tail",
            "hyperbolic:1.5",
            "--kriging",
            "ordinary",
            "--multiple-grid",
            "2",
            "--radius",
            "5",
            "--max-samples",
            "6",
            "--max-nodes",
            "8",
        ];
        args.extend(model_flags());
        let tails = Tails::new(
            LowerTail::Power { omega: 2.0 },
            Middle::Power { omega: 0.5 },
            UpperTail::Hyperbolic { omega: 1.5 },
            0.0,
            6.0,
            None,
        )
        .unwrap();
        let c = config(
            continuous(vec![1.0, 2.0, 3.0], vec![0.2, 0.5, 0.8], tails),
            IndicatorModels::Full(models()),
            IndicatorKriging::Ordinary,
            Secondary::None,
            SisimPolicies::default(),
        );
        let five = SearchEllipsoid::isotropic(5.0).unwrap();
        let search = IndicatorSearch {
            conditioning: IndicatorConditioning::Search(DataSearch::new(five, 0, 6).unwrap()),
            nodes: five,
            max_nodes: 8,
            multiple_grid: Some(2),
            ..default_search()
        };
        assert_full_form(&args, &c, &samples(value), &search);
    }

    /// SI26 and D-077: `--gslib-compat` selects every legacy policy, the
    /// tabulated tails' GSLIB rules, the node-table limits and the two-part
    /// search's policies (overriding their flags). The table is trimmed as
    /// the data, and weighted.
    #[test]
    fn tabulated_tails_under_gslib_compat() {
        let dir = TempDir::new().unwrap();
        // GSLIB's two-part policies matter here: a second datum on the node
        // of (1.5, 0.5), which keeps the closer, and one outside the grid,
        // moved to its edge node (7.5, 2.5).
        let extra = [(1.8, 0.7, 1.3), (9.0, 2.3, 2.9)];
        let data_rows: Vec<Vec<f64>> = HARD
            .iter()
            .chain(&extra)
            .map(|&(x, y, v)| vec![x, y, 0.0, v])
            .collect();
        let data = write(
            &dir,
            "data.dat",
            &table("hard", &["x", "y", "z", "v"], &data_rows),
        );
        let mut hard = samples(value);
        hard.extend(
            extra
                .iter()
                .map(|&(x, y, v)| Sample::new(Point3::new(x, y, 0.0), v).unwrap()),
        );
        let rows = [
            [1.0, 0.5, 1.0],
            [2.0, -999.0, 1.0],
            [3.0, 1.4, 2.0],
            [4.0, 2.5, 1.0],
            [5.0, 3.3, 0.5],
            [6.0, 4.8, 1.0],
        ]
        .map(|r| r.to_vec());
        let tab = write(&dir, "tab.dat", &table("tab", &["id", "v", "w"], &rows));
        let args = [
            "--data",
            &data,
            "--tmin",
            "-998",
            "--thresholds",
            "1,2,3",
            "--cdf",
            "0.2,0.5,0.8",
            "--zmin",
            "0",
            "--zmax",
            "6",
            "--lower-tail",
            "tabulated",
            "--middle",
            "tabulated",
            "--upper-tail",
            "tabulated",
            "--table",
            &tab,
            "--table-value-col",
            "2",
            "--table-weight-col",
            "3",
            "--structure",
            "sph:0.25:4",
            "--assign-data",
            "--on-shared-node",
            "error",
            "--outside-grid",
            "error",
            "--gslib-compat",
        ];
        let reference = ReferenceDistribution::new(
            &[0.5, 1.4, 2.5, 3.3, 4.8],
            Some(&[1.0, 2.0, 1.0, 0.5, 1.0]),
        )
        .unwrap();
        let tails = Tails::new(
            LowerTail::Tabulated(LowerTabulated::GslibRawProbability),
            Middle::Tabulated,
            UpperTail::Tabulated(UpperTabulated::GslibRestartAtThreshold),
            0.0,
            6.0,
            Some(reference),
        )
        .unwrap();
        let shared = model(0.0, Kind::Spherical, 0.25, 4.0);
        let c = config(
            continuous(vec![1.0, 2.0, 3.0], vec![0.2, 0.5, 0.8], tails),
            IndicatorModels::Full(vec![shared; 3]),
            IndicatorKriging::Simple,
            Secondary::None,
            SisimPolicies::gslib(),
        );
        let search = IndicatorSearch {
            conditioning: IndicatorConditioning::AssignToNodes {
                shared: OnSharedNode::KeepClosest,
                outside: OutsideGrid::ClampToEdge,
            },
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            ..default_search()
        };
        assert_full_form(&args, &c, &hard, &search);
    }

    /// SI26: categories with a pdf and median IK (the model of the category
    /// nearest the cutoff krigs every one).
    #[test]
    fn categorical_median_ik() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, code);
        let mut args = vec![
            "--data",
            &data,
            "--categories",
            "1,2,3",
            "--pdf",
            "0.3,0.4,0.3",
            "--median-ik",
            "2.2",
        ];
        args.extend(model_flags());
        let variable = Variable::categorical(vec![1.0, 2.0, 3.0], vec![0.3, 0.4, 0.3]).unwrap();
        let chosen = variable.nearest_cutoff(2.2);
        assert_eq!(chosen, 1);
        let c = config(
            variable,
            IndicatorModels::median_gslib(&models(), chosen).unwrap(),
            IndicatorKriging::Simple,
            Secondary::None,
            SisimPolicies::default(),
        );
        assert_full_form(&args, &c, &samples(code), &default_search());
    }

    /// SI26: `--cdf-from-data` is the proportion of data at or below each
    /// threshold, equally weighted: 1, 3 and 5 of 6.
    #[test]
    fn cdf_from_data() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        let args = [
            "--data",
            &data,
            "--thresholds",
            "1,2,3",
            "--cdf-from-data",
            "--zmin",
            "0",
            "--zmax",
            "6",
            "--structure",
            "sph:0.25:4",
        ];
        let shared = model(0.0, Kind::Spherical, 0.25, 4.0);
        let c = config(
            continuous(
                vec![1.0, 2.0, 3.0],
                vec![1.0 / 6.0, 3.0 / 6.0, 5.0 / 6.0],
                linear(0.0, 6.0),
            ),
            IndicatorModels::Full(vec![shared; 3]),
            IndicatorKriging::Simple,
            Secondary::None,
            SisimPolicies::default(),
        );
        assert_full_form(&args, &c, &samples(value), &default_search());
    }

    /// Point soft data: a negative value is missing (F-044); with
    /// Markov–Bayes and `maxsec`, and without under `--gslib-compat` (drawn
    /// once per run).
    #[test]
    fn point_soft_data() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        let soft_rows: Vec<Vec<f64>> = vec![
            vec![4.5, 0.5, 0.0, 0.1, 0.6, 0.9],
            vec![7.5, 3.5, 0.0, 0.0, 0.2, 0.7],
            vec![2.5, 5.5, 0.0, 0.3, -1.0, 0.95],
            vec![1.0, 2.0, 0.0, 0.2, 0.5, 0.8],
        ];
        let soft = write(
            &dir,
            "soft.dat",
            &table("soft", &["x", "y", "z", "p1", "p2", "p3"], &soft_rows),
        );
        let soft_data = |b: Option<Vec<f64>>| {
            let locations = soft_rows
                .iter()
                .map(|r| Point3::new(r[0], r[1], r[2]))
                .collect();
            let indicators = soft_rows
                .iter()
                .flat_map(|r| r[3..].iter().map(|&p| (p >= 0.0).then_some(p)))
                .collect();
            Secondary::Soft(SoftData::new(locations, 3, indicators, b).unwrap())
        };
        let common = [
            "--data",
            &data,
            "--thresholds",
            "1,2,3",
            "--cdf",
            "0.2,0.5,0.8",
            "--zmin",
            "0",
            "--zmax",
            "6",
            "--soft",
            &soft,
            "--soft-cols",
            "4,5,6",
        ];
        let tails = || linear(0.0, 6.0);
        let variable = || continuous(vec![1.0, 2.0, 3.0], vec![0.2, 0.5, 0.8], tails());

        let mut with_b = common.to_vec();
        with_b.extend(["--markov-bayes", "0.6,0.7,0.6", "--max-soft-nodes", "2"]);
        with_b.extend(model_flags());
        let with_markov_bayes = config(
            variable(),
            IndicatorModels::Full(models()),
            IndicatorKriging::Simple,
            soft_data(Some(vec![0.6, 0.7, 0.6])),
            SisimPolicies::default(),
        );
        let maxsec = IndicatorSearch {
            max_soft_nodes: 2,
            ..default_search()
        };
        assert_full_form(&with_b, &with_markov_bayes, &samples(value), &maxsec);

        let mut compat = common.to_vec();
        compat.extend(["--gslib-compat"]);
        compat.extend(model_flags());
        let legacy = config(
            variable(),
            IndicatorModels::Full(models()),
            IndicatorKriging::Simple,
            soft_data(None),
            SisimPolicies::gslib(),
        );
        let capped = IndicatorSearch {
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            ..default_search()
        };
        assert_full_form(&compat, &legacy, &samples(value), &capped);
    }

    /// SI26 (`sisim_gs`): gridded secondary data through a calibration
    /// table, trimmed as the data (`--tmin`: one node's value is missing).
    #[test]
    fn gridded_secondary_data() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        let secondary: Vec<Option<f64>> = (0..NODES)
            .map(|i| (i != 17).then(|| f64::from(u32::try_from((i * 7) % 10).unwrap()) / 2.0))
            .collect();
        let rows: Vec<Vec<f64>> = secondary
            .iter()
            .map(|v| vec![v.unwrap_or(-999.0)])
            .collect();
        let grid_file = write(&dir, "sec.dat", &table("secondary", &["s"], &rows));
        let cal = write(
            &dir,
            "cal.dat",
            "bicalib\n2\n1.5\n3.0\npriors\n0.4 0.7 0.9\n0.2 0.5 0.8\n0.1 0.3 0.6\nB\n0.5\n0.6\n0.4\n",
        );
        let mut args = vec![
            "--data",
            &data,
            "--tmin",
            "-998",
            "--thresholds",
            "1,2,3",
            "--cdf",
            "0.2,0.5,0.8",
            "--zmin",
            "0",
            "--zmax",
            "6",
            "--secondary",
            &grid_file,
            "--secondary-col",
            "1",
            "--calibration",
            &cal,
        ];
        args.extend(model_flags());
        let calibration = Calibration::new(
            vec![1.5, 3.0],
            vec![0.4, 0.7, 0.9, 0.2, 0.5, 0.8, 0.1, 0.3, 0.6],
            vec![0.5, 0.6, 0.4],
        )
        .unwrap();
        let c = config(
            continuous(vec![1.0, 2.0, 3.0], vec![0.2, 0.5, 0.8], linear(0.0, 6.0)),
            IndicatorModels::Full(models()),
            IndicatorKriging::Simple,
            Secondary::Gridded(GriddedSecondary::new(secondary, calibration).unwrap()),
            SisimPolicies::default(),
        );
        assert_full_form(&args, &c, &samples(value), &default_search());
    }

    /// SI26 (`sisim_lm`): prior means, one row per node and one column per
    /// threshold.
    #[test]
    fn prior_means() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        let priors: Vec<[f64; 3]> = (0..NODES)
            .map(|i| {
                let a = 0.05_f64.mul_add(f64::from(u32::try_from(i % 5).unwrap()), 0.1);
                [a, a + 0.25, a + 0.45]
            })
            .collect();
        let rows: Vec<Vec<f64>> = priors.iter().map(|p| p.to_vec()).collect();
        let file = write(
            &dir,
            "prior.dat",
            &table("priors", &["p1", "p2", "p3"], &rows),
        );
        let mut args = vec![
            "--data",
            &data,
            "--thresholds",
            "1,2,3",
            "--cdf",
            "0.2,0.5,0.8",
            "--zmin",
            "0",
            "--zmax",
            "6",
            "--prior-means",
            &file,
        ];
        args.extend(model_flags());
        let values: Vec<Option<f64>> = priors.iter().flatten().copied().map(Some).collect();
        let c = config(
            continuous(vec![1.0, 2.0, 3.0], vec![0.2, 0.5, 0.8], linear(0.0, 6.0)),
            IndicatorModels::Full(models()),
            IndicatorKriging::SimpleWithPrior(PriorMeans::new(3, &values).unwrap()),
            Secondary::None,
            SisimPolicies::default(),
        );
        assert_full_form(&args, &c, &samples(value), &default_search());
    }

    /// SI26: the two forms are mutually exclusive, a usage error (exit code
    /// 2) naming the flag; so are the full form's own conflicts.
    #[test]
    fn the_forms_are_mutually_exclusive() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        let usage = |extra: &[&str], message: &str| {
            bin()
                .arg("sisim")
                .args(GRID)
                .args(["--data", &data, "--out-prefix", "o"])
                .args(extra)
                .assert()
                .code(2)
                .stderr(contains(message.to_owned()));
        };
        let model = ["--structure", "sph:0.25:4"];
        let old = [["--threshold", "2"].as_slice(), &model].concat();
        let full = [
            "--thresholds",
            "1,2",
            "--cdf",
            "0.3,0.6",
            "--zmin",
            "0",
            "--zmax",
            "5",
        ];
        usage(
            &[old.as_slice(), &full].concat(),
            "'--threshold <THRESHOLD>' cannot be used with:\n  --thresholds <THRESHOLDS>",
        );
        usage(
            &[old.as_slice(), &["--gslib-compat"]].concat(),
            "cannot be used with '--gslib-compat'",
        );
        usage(
            &[model.as_slice(), &["--categories", "1,2"]].concat(),
            "--pdf",
        );
        usage(&model, "--threshold");
        // Checked after parsing (`SisimArgs::validate`), still a usage error.
        usage(
            &[full.as_slice(), &["--indicator-model", "0/sph:1:3"]].concat(),
            "--indicator-model has 1 entries for 2",
        );
        usage(
            &[full.as_slice(), &model, &["--table", "t"]].concat(),
            "--table is used only by a tabulated",
        );
    }

    /// A failure names its realization (D-037), its cause kept: a data
    /// search that requires a datum within 0.1 fails at the first node of
    /// realization 0 holding no datum.
    #[test]
    fn a_failed_realization_is_named() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, value);
        bin()
            .arg("sisim")
            .args(GRID)
            .args([
                "--data",
                &data,
                "--thresholds",
                "1,2",
                "--cdf",
                "0.3,0.6",
                "--zmin",
                "0",
                "--zmax",
                "5",
                "--structure",
                "sph:0.25:4",
                "--min-samples",
                "1",
                "--radius",
                "0.1",
                "--nsim",
                "2",
                "--out-prefix",
            ])
            .arg(dir.path().join("o"))
            .assert()
            .code(1)
            .stderr(contains("error: realization 0: "))
            .stderr(contains("only 0 data within the search"));
    }
}
