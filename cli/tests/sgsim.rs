//! `sgsim` end to end (`docs/spec/sgsim.md` SG39, SG40, D-095, D-098): each
//! run's output, parsed back, equals the library's run of the configuration
//! the flags document, built here from the library's types, bit for bit;
//! the counts printed are the library's reports.
//!
//! The library runs plan each realization sequentially
//! (`GaussianSimulation::realization`); the CLI plans in parallel, which is
//! bit for bit the same (SG38).

#[cfg(test)]
mod sgsim {
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};

    use assert_cmd::Command;
    use gslib_rs::geometry::Point3;
    use gslib_rs::io::read_gslib;
    use gslib_rs::model::{CovarianceModel, Kind, Structure, VariogramModel};
    use gslib_rs::random::{Seed, open_uniforms};
    use gslib_rs::sample::Sample;
    use gslib_rs::search::{DataSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, TableExtent};
    use gslib_rs::simulation::{
        Axis, Collocated, ExternalDrift, GaussianConditioning, GaussianConfig, GaussianKriging,
        GaussianPolicies, GaussianRealization, GaussianSearch, GaussianSimulation,
        GaussianTransform, Grid, LocalMean, LocalMeanUnits,
    };
    use gslib_rs::transform::{ScorePolicies, ScoreTransform, Tail};
    use predicates::str::contains;
    use tempfile::TempDir;

    const SEED: u64 = 9191;
    const NSIM: usize = 3;
    /// An 8 × 6 grid of unit cells from (0.5, 0.5).
    const GRID: [&str; 4] = ["--grid-x", "8:0.5:1", "--grid-y", "6:0.5:1"];
    const NODES: usize = 48;
    /// Hard data (x, y, value, weight, drift): five at nodes, one between
    /// them.
    const HARD: [(f64, f64, f64, f64, f64); 6] = [
        (1.5, 0.5, 0.8, 1.0, 0.1),
        (5.5, 2.5, 2.6, 0.5, 0.9),
        (3.5, 4.5, 1.7, 2.0, 0.4),
        (6.5, 5.5, 3.9, 1.5, 1.3),
        (0.5, 3.5, 2.2, 0.7, 0.2),
        (2.2, 1.9, 1.1, 1.2, 0.3),
    ];
    const MODEL: [&str; 2] = ["--structure", "sph:1:4"];
    /// The flag names the counts of ordinary kriging and external drift.
    /// A local mean at (x, y).
    type Mean = fn(f64, f64) -> f64;
    const BY_SK: &str = "solved by simple kriging (fewer than 4 data and nodes)";
    const NO_DRIFT: &str = "solved without the drift (flat drift or no data and nodes)";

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

    /// The data file: x, y, z, value, weight, drift; the values mapped by
    /// `value`.
    fn data_file(dir: &TempDir, value: impl Fn(f64) -> f64) -> String {
        let rows: Vec<Vec<f64>> = HARD
            .iter()
            .map(|&(x, y, v, w, d)| vec![x, y, 0.0, value(v), w, d])
            .collect();
        write(
            dir,
            "data.dat",
            &table("hard", &["x", "y", "z", "v", "w", "d"], &rows),
        )
    }

    fn samples(value: impl Fn(f64) -> f64) -> Vec<Sample> {
        HARD.iter()
            .map(|&(x, y, v, _, _)| Sample::new(Point3::new(x, y, 0.0), value(v)).unwrap())
            .collect()
    }

    fn values() -> Vec<f64> {
        HARD.iter().map(|h| h.2).collect()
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

    /// A grid file, columns x, y, z and `value(ix, iy)`, x fastest; `copies`
    /// grids one after another, the g-th from `value(g, ix, iy)`.
    fn grid_file(
        dir: &TempDir,
        name: &str,
        copies: u32,
        value: impl Fn(u32, f64, f64) -> f64,
    ) -> String {
        let rows: Vec<Vec<f64>> = (0..copies)
            .flat_map(|g| {
                let value = &value;
                (0..6_u32).flat_map(move |iy| {
                    (0..8_u32).map(move |ix| {
                        let (x, y) = (f64::from(ix), f64::from(iy));
                        vec![x + 0.5, y + 0.5, 0.0, value(g, x, y)]
                    })
                })
            })
            .collect();
        write(dir, name, &table(name, &["x", "y", "z", "v"], &rows))
    }

    /// `value` at each node, x fastest.
    fn at_nodes(value: impl Fn(f64, f64) -> f64) -> Vec<Option<f64>> {
        (0..6_u32)
            .flat_map(|iy| (0..8_u32).map(move |ix| (f64::from(ix), f64::from(iy))))
            .map(|(x, y)| Some(value(x, y)))
            .collect()
    }

    fn model() -> CovarianceModel {
        let s = Structure::isotropic(Kind::Spherical, 1.0, 4.0).unwrap();
        CovarianceModel::try_from(VariogramModel::new(0.0, vec![s]).unwrap()).unwrap()
    }

    /// The CLI's searches with its default flags but `radius`: 0 to 24
    /// data, 12 nodes, no octants, the ellipsoid's extent, one grid.
    fn search(radius: f64) -> GaussianSearch {
        let ellipsoid = SearchEllipsoid::isotropic(radius).unwrap();
        GaussianSearch {
            conditioning: GaussianConditioning::Search(DataSearch::new(ellipsoid, 0, 24).unwrap()),
            nodes: ellipsoid,
            max_nodes: 12,
            node_octants: None,
            extent: TableExtent::Ellipsoid,
            multiple_grid: None,
        }
    }

    fn default_search() -> GaussianSearch {
        search(f64::INFINITY)
    }

    fn transform(
        values: &[f64],
        weights: Option<&[f64]>,
        policies: ScorePolicies,
        lower: Tail,
        upper: Tail,
    ) -> GaussianTransform {
        let scores = ScoreTransform::new(values, weights, policies).unwrap();
        GaussianTransform::new(scores, lower, upper).unwrap()
    }

    /// The data's own transform with linear tails over [0, 5].
    fn linear_0_5() -> GaussianTransform {
        transform(
            &values(),
            None,
            ScorePolicies::default(),
            Tail::Linear(0.0),
            Tail::Linear(5.0),
        )
    }

    /// The CLI's run: each realization's last column with its name, and
    /// standard output.
    struct Run {
        columns: Vec<(String, Vec<f64>)>,
        stdout: String,
    }

    fn cli(args: &[&str]) -> Run {
        let dir = TempDir::new().unwrap();
        let prefix = dir.path().join("out");
        let output = bin()
            .arg("sgsim")
            .args(GRID)
            .args(args)
            .args(["--nsim", &NSIM.to_string(), "--seed", &SEED.to_string()])
            .arg("--out-prefix")
            .arg(&prefix)
            .assert()
            .success()
            .get_output()
            .clone();
        let columns = (0..NSIM)
            .map(|i| {
                let file = read_gslib(realization(&prefix, i)).unwrap();
                assert_eq!(file.names()[..3], ["X", "Y", "Z"], "the node columns");
                let last = file.ncols() - 1;
                (file.names()[last].clone(), file.column(last).unwrap())
            })
            .collect();
        Run {
            columns,
            stdout: String::from_utf8(output.stdout).unwrap(),
        }
    }

    fn realization(prefix: &Path, i: usize) -> PathBuf {
        PathBuf::from(format!("{}_{i}.gslib", prefix.display()))
    }

    /// The library's realizations: realization i on stream i of `SEED`.
    fn library(
        config: &GaussianConfig,
        data: &[Sample],
        search: &GaussianSearch,
    ) -> Vec<GaussianRealization> {
        let g = grid();
        let sim = GaussianSimulation::new(config, data, &g, search).unwrap();
        (0..NSIM)
            .map(|i| {
                let mut stream = Seed(SEED).realization(u64::try_from(i).unwrap());
                sim.realization(i, &mut open_uniforms(&mut stream)).unwrap()
            })
            .collect()
    }

    /// The CLI's `sim_i` columns equal the library's values, `None` written
    /// as `unest`, bit for bit; the library's realizations and the CLI's
    /// standard output are returned.
    fn assert_same_with(
        args: &[&str],
        config: &GaussianConfig,
        data: &[Sample],
        search: &GaussianSearch,
        unest: f64,
    ) -> (Vec<GaussianRealization>, String) {
        let ours = cli(args);
        let theirs = library(config, data, search);
        for (i, ((name, written), r)) in ours.columns.iter().zip(&theirs).enumerate() {
            assert_eq!(name, &format!("sim_{i}"));
            let expected: Vec<f64> = r.values.iter().map(|v| v.unwrap_or(unest)).collect();
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(written), bits(&expected), "realization {i}");
        }
        assert_ne!(ours.columns[0].1, ours.columns[1].1, "realizations differ");
        (theirs, ours.stdout)
    }

    fn assert_same(
        args: &[&str],
        config: &GaussianConfig,
        data: &[Sample],
        search: &GaussianSearch,
    ) -> (Vec<GaussianRealization>, String) {
        assert_same_with(args, config, data, search, -99.0)
    }

    /// The lines the CLI prints: each realization's count.
    fn count_lines(counts: impl Iterator<Item = usize>, what: &str) -> String {
        counts.enumerate().fold(String::new(), |mut lines, (i, n)| {
            writeln!(lines, "realization {i}: {n} nodes {what}").unwrap();
            lines
        })
    }

    /// SG40: the flags `sgsim` had keep their meaning: simple kriging,
    /// GSLIB's transform of the data (D-092), linear tails towards
    /// `--zmin`/`--zmax` or, without them, the table's ends; the data
    /// search or the two-part search; nothing printed.
    #[test]
    fn existing_flags_are_simple_kriging_with_gslibs_transform() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let simple = |t: GaussianTransform| {
            GaussianConfig::new(
                model(),
                GaussianKriging::Simple,
                GaussianPolicies::default(),
            )
            .with_transform(t)
        };
        let base = [["--data", &data].as_slice(), &MODEL].concat();
        let tails = [base.as_slice(), &["--zmin", "0", "--zmax", "5"]].concat();
        let (_, printed) = assert_same(
            &tails,
            &simple(linear_0_5()),
            &samples(|v| v),
            &default_search(),
        );
        assert_eq!(printed, "", "simple kriging has no counts");

        let clamped = transform(
            &values(),
            None,
            ScorePolicies::default(),
            Tail::Clamp,
            Tail::Clamp,
        );
        assert_same(&base, &simple(clamped), &samples(|v| v), &default_search());

        let assigned = GaussianSearch {
            conditioning: GaussianConditioning::AssignToNodes {
                shared: OnSharedNode::KeepClosest,
                outside: OutsideGrid::Error,
            },
            ..default_search()
        };
        assert_same(
            &[
                tails.as_slice(),
                &["--assign-data", "--on-shared-node", "keep-closest"],
            ]
            .concat(),
            &simple(linear_0_5()),
            &samples(|v| v),
            &assigned,
        );
    }

    /// SG39 with SG13's case: under ordinary kriging, the CLI prints each
    /// realization's count of nodes solved by simple kriging, the
    /// library's; with a short radius some nodes, not all, have fewer than
    /// 4 data and nodes.
    #[test]
    fn ordinary_kriging_prints_its_counts() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let args = [
            ["--data", &data, "--zmin", "0", "--zmax", "5"].as_slice(),
            &MODEL,
            &["--kriging", "ordinary", "--radius", "2.5"],
        ]
        .concat();
        let config = GaussianConfig::new(
            model(),
            GaussianKriging::Ordinary,
            GaussianPolicies::default(),
        )
        .with_transform(linear_0_5());
        let (theirs, printed) = assert_same(&args, &config, &samples(|v| v), &search(2.5));
        let counts: Vec<usize> = theirs.iter().map(|r| r.report.ordinary_as_simple).collect();
        assert_eq!(printed, count_lines(counts.iter().copied(), BY_SK));
        assert!(
            counts.iter().all(|&n| n > 0 && n < NODES - 5),
            "some nodes, not all: {counts:?}"
        );
    }

    /// SG39 with SG18's case: under an external drift, the CLI prints each
    /// realization's count of nodes solved without the drift, the
    /// library's. The drift is flat within x < 4 and within x ≥ 4; the
    /// data's drift is their cells' or, with `--data-drift-col`, their own.
    #[test]
    fn external_drift_prints_its_counts() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let step = |x: f64| if x < 4.0 { 0.0 } else { 1.0 };
        let drift = grid_file(&dir, "drift.dat", 1, |_, x, _| step(x));
        let own: Vec<Option<f64>> = HARD.iter().map(|h| Some(h.4)).collect();
        for data_drift in [None, Some(own.as_slice())] {
            let mut args = [
                ["--data", &data, "--zmin", "0", "--zmax", "5"].as_slice(),
                &MODEL,
                &["--drift", &drift, "--radius", "2.5"],
            ]
            .concat();
            if data_drift.is_some() {
                args.extend(["--data-drift-col", "6"]);
            }
            let ed = ExternalDrift::new(&at_nodes(|x, _| step(x)), data_drift).unwrap();
            let config = GaussianConfig::new(
                model(),
                GaussianKriging::ExternalDrift(ed),
                GaussianPolicies::default(),
            )
            .with_transform(linear_0_5());
            let (theirs, printed) = assert_same(&args, &config, &samples(|v| v), &search(2.5));
            let counts: Vec<usize> = theirs.iter().map(|r| r.report.without_drift).collect();
            assert_eq!(printed, count_lines(counts.iter().copied(), NO_DRIFT));
            assert!(
                counts.iter().all(|&n| n > 0 && n < NODES - 5),
                "some nodes, not all: {counts:?}"
            );
        }
    }

    /// D-088 through the CLI: a local mean in the data's units (scored like
    /// a datum) and in normal scores.
    #[test]
    fn local_mean_in_both_units() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let cases: [(LocalMeanUnits, &str, Mean); 2] = [
            (LocalMeanUnits::Data, "data", |x, y| {
                0.3_f64.mul_add(x, 0.05_f64.mul_add(y, 1.0))
            }),
            (LocalMeanUnits::NormalScores, "normal-scores", |x, y| {
                0.15_f64.mul_add(x, 0.1_f64.mul_add(-y, -0.5))
            }),
        ];
        for (units, flag, mean) in cases {
            let file = grid_file(&dir, "mean.dat", 1, |_, x, y| mean(x, y));
            let args = [
                ["--data", &data, "--zmin", "0", "--zmax", "5"].as_slice(),
                &MODEL,
                &["--local-mean", &file, "--local-mean-units", flag],
            ]
            .concat();
            let local = LocalMean::new(&at_nodes(mean), units).unwrap();
            let config = GaussianConfig::new(
                model(),
                GaussianKriging::LocalMean(local),
                GaussianPolicies::default(),
            )
            .with_transform(linear_0_5());
            let (_, printed) = assert_same(&args, &config, &samples(|v| v), &default_search());
            assert_eq!(printed, "", "a local mean has no counts");
        }
    }

    /// The secondary grids' values: ties included, a different grid each.
    fn secondary(g: u32, x: f64, y: f64) -> f64 {
        (f64::from(g).mul_add(7.0, y.mul_add(5.0, x * 3.0)) % 11.0).mul_add(0.5, f64::from(g))
    }

    fn secondaries(count: u32) -> Vec<Vec<Option<f64>>> {
        (0..count)
            .map(|g| at_nodes(|x, y| secondary(g, x, y)))
            .collect()
    }

    /// D-091 through the CLI: one secondary grid for every realization, or
    /// one per realization, with `--correlation` and `--varred`.
    #[test]
    fn collocated_cokriging_with_one_grid_or_one_per_realization() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        for count in [1, 3] {
            let file = grid_file(&dir, "sec.dat", count, secondary);
            let args = [
                ["--data", &data, "--zmin", "0", "--zmax", "5"].as_slice(),
                &MODEL,
                &[
                    "--secondary",
                    &file,
                    "--correlation",
                    "-0.6",
                    "--varred",
                    "0.9",
                ],
            ]
            .concat();
            let c = Collocated::new(&secondaries(count), -0.6, 0.9).unwrap();
            let config = GaussianConfig::new(
                model(),
                GaussianKriging::Collocated(c),
                GaussianPolicies::default(),
            )
            .with_transform(linear_0_5());
            let (_, printed) = assert_same(&args, &config, &samples(|v| v), &default_search());
            assert_eq!(printed, "", "cokriging has no counts");
        }
    }

    /// Collocated cokriging's flags with the secondary `file`.
    fn flags<'a>(data: &'a str, file: &'a str) -> Vec<&'a str> {
        [
            ["--data", data, "--zmin", "0", "--zmax", "5"].as_slice(),
            &MODEL,
            &["--secondary", file, "--correlation", "0.5"],
        ]
        .concat()
    }

    /// D-091, SG23 through the CLI: fewer grids than realizations (but more
    /// than one) is an error before any realization is written; under
    /// `--gslib-compat` the last grid serves the rest. A partial grid is
    /// always an error naming the file.
    #[test]
    fn too_few_or_partial_secondary_grids() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let two = grid_file(&dir, "two.dat", 2, secondary);
        let prefix = dir.path().join("refused");
        bin()
            .arg("sgsim")
            .args(GRID)
            .args(flags(&data, &two))
            .args(["--nsim", "3", "--out-prefix"])
            .arg(&prefix)
            .assert()
            .code(1)
            .stderr(contains(
                "two.dat: invalid secondary grids: realization 3 has no grid",
            ));
        assert!(
            !realization(&prefix, 0).exists(),
            "refused before any realization runs"
        );

        let c = Collocated::new(&secondaries(2), 0.5, 1.0).unwrap();
        let config = GaussianConfig::new(
            model(),
            GaussianKriging::Collocated(c),
            GaussianPolicies::gslib(),
        )
        .with_transform(transform(
            &values(),
            None,
            ScorePolicies::gslib(),
            Tail::Linear(0.0),
            Tail::Linear(5.0),
        ));
        let legacy = GaussianSearch {
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            ..default_search()
        };
        assert_same(
            &[flags(&data, &two).as_slice(), &["--gslib-compat"]].concat(),
            &config,
            &samples(|v| v),
            &legacy,
        );

        let mut rows = std::fs::read_to_string(&two).unwrap();
        rows.push_str("0.5 0.5 0 1\n0.5 1.5 0 2\n");
        let partial = write(&dir, "partial.dat", &rows);
        bin()
            .arg("sgsim")
            .args(GRID)
            .args(flags(&data, &partial))
            .args(["--out-prefix", "unused"])
            .assert()
            .code(1)
            .stderr(contains(
                "partial.dat: 98 rows is not a whole number of grids of 48 nodes",
            ));
    }

    /// D-092 through the CLI: the data's declustering weights, power and
    /// hyperbolic tails, and the table written; then a reference
    /// distribution with its weights, trimmed as the data.
    #[test]
    fn weights_tails_reference_and_the_table() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let table_path = dir.path().join("table.dat");
        let tails = [
            "--zmin",
            "-1",
            "--zmax",
            "8",
            "--lower-tail",
            "power:2",
            "--upper-tail",
            "hyperbolic:1.5",
        ];
        let weights: Vec<f64> = HARD.iter().map(|h| h.3).collect();
        let weighted = transform(
            &values(),
            Some(&weights),
            ScorePolicies::default(),
            Tail::Power {
                bound: -1.0,
                omega: 2.0,
            },
            Tail::Hyperbolic {
                omega: 1.5,
                max: 8.0,
            },
        );
        let args = [
            ["--data", &data, "--weight-col", "5"].as_slice(),
            &MODEL,
            &tails,
            &["--write-table", table_path.to_str().unwrap()],
        ]
        .concat();
        let config = GaussianConfig::new(
            model(),
            GaussianKriging::Simple,
            GaussianPolicies::default(),
        )
        .with_transform(weighted.clone());
        assert_same(&args, &config, &samples(|v| v), &default_search());
        let written = read_gslib(&table_path).unwrap();
        assert_eq!(written.names(), ["value", "normal score"]);
        let pairs: Vec<(f64, f64)> = written.rows().map(|r| (r[0], r[1])).collect();
        let expected: Vec<(f64, f64)> = weighted.scores().table().pairs().collect();
        assert_eq!(pairs, expected, "the table, bit for bit");

        // A reference distribution: its -999 row is trimmed by --tmin.
        let reference = [
            (0.5, 1.0),
            (1.0, 2.0),
            (-999.0, 1.0),
            (1.5, 1.0),
            (2.5, 3.0),
            (3.0, 1.0),
            (4.5, 0.5),
        ];
        let rows: Vec<Vec<f64>> = reference.iter().map(|&(v, w)| vec![w, v]).collect();
        let file = write(&dir, "ref.dat", &table("ref", &["w", "v"], &rows));
        let (kept, kept_weights): (Vec<f64>, Vec<f64>) =
            reference.iter().copied().filter(|r| r.0 > -998.0).unzip();
        let from_reference = [
            ["--data", &data, "--tmin", "-998", "--reference", &file].as_slice(),
            &["--reference-value-col", "2", "--reference-weight-col", "1"],
            &MODEL,
            &["--zmin", "0", "--zmax", "5"],
        ]
        .concat();
        let reference_config = GaussianConfig::new(
            model(),
            GaussianKriging::Simple,
            GaussianPolicies::default(),
        )
        .with_transform(transform(
            &kept,
            Some(&kept_weights),
            ScorePolicies::default(),
            Tail::Linear(0.0),
            Tail::Linear(5.0),
        ));
        assert_same(
            &from_reference,
            &reference_config,
            &samples(|v| v),
            &default_search(),
        );
    }

    /// SG28 through the CLI: without the transform the data are normal
    /// scores and so is the output; an unconditional run needs no data,
    /// with no transform or with a reference distribution.
    #[test]
    fn no_transform_and_unconditional_runs() {
        let dir = TempDir::new().unwrap();
        let shift = |v: f64| v - 2.3;
        let data = data_file(&dir, shift);
        let scores = GaussianConfig::new(
            model(),
            GaussianKriging::Simple,
            GaussianPolicies::default(),
        );
        assert_same(
            &[["--data", &data, "--no-transform"].as_slice(), &MODEL].concat(),
            &scores,
            &samples(shift),
            &default_search(),
        );
        assert_same(
            &[["--no-transform"].as_slice(), &MODEL].concat(),
            &scores,
            &[],
            &default_search(),
        );
        let rows: Vec<Vec<f64>> = values().iter().map(|&v| vec![v]).collect();
        let reference = write(&dir, "ref.dat", &table("ref", &["v"], &rows));
        assert_same(
            &[
                ["--reference", &reference, "--zmin", "0", "--zmax", "5"].as_slice(),
                &MODEL,
            ]
            .concat(),
            &scores.with_transform(linear_0_5()),
            &[],
            &default_search(),
        );
    }

    /// D-095 through the CLI: `--gslib-compat` with nodes left unestimated
    /// by too few data (written as `--unest`), multiple grids and GSLIB's
    /// node-table limits.
    #[test]
    fn gslib_compat_with_unestimated_nodes_and_multiple_grids() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let args = [
            ["--data", &data, "--zmin", "0", "--zmax", "5"].as_slice(),
            &MODEL,
            &["--gslib-compat", "--min-samples", "2", "--radius", "2.1"],
            &["--multiple-grid", "2", "--unest", "-77"],
        ]
        .concat();
        let config =
            GaussianConfig::new(model(), GaussianKriging::Simple, GaussianPolicies::gslib())
                .with_transform(transform(
                    &values(),
                    None,
                    ScorePolicies::gslib(),
                    Tail::Linear(0.0),
                    Tail::Linear(5.0),
                ));
        let ellipsoid = SearchEllipsoid::isotropic(2.1).unwrap();
        let legacy = GaussianSearch {
            conditioning: GaussianConditioning::Search(DataSearch::new(ellipsoid, 2, 24).unwrap()),
            extent: TableExtent::Gslib { max: [71, 71, 1] },
            multiple_grid: Some(2),
            ..search(2.1)
        };
        let (theirs, _) = assert_same_with(&args, &config, &samples(|v| v), &legacy, -77.0);
        let unestimated = theirs[0].values.iter().filter(|v| v.is_none()).count();
        assert!(
            unestimated > 0 && unestimated < NODES,
            "some nodes unestimated: {unestimated}"
        );
    }

    /// D-098: a grid's values pass the sentinel guard and the trimming, so
    /// a missing-value code is refused, and a trimmed value is an error
    /// naming the file and the node.
    #[test]
    fn a_missing_grid_value_is_an_error_naming_the_node() {
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let mean = grid_file(&dir, "mean.dat", 1, |_, x, y| {
            if (x - 2.0).abs() < 0.5 && (y - 1.0).abs() < 0.5 {
                -999.0
            } else {
                1.5
            }
        });
        let run = |extra: &[&str], message: &str| {
            bin()
                .arg("sgsim")
                .args(GRID)
                .args([
                    "--data",
                    &data,
                    "--local-mean",
                    &mean,
                    "--out-prefix",
                    "unused",
                ])
                .args(MODEL)
                .args(extra)
                .assert()
                .code(1)
                .stderr(contains(message.to_owned()));
        };
        run(
            &[],
            "mean.dat: column 4 (v), row 11: -999 looks like a missing-value code",
        );
        run(
            &["--tmin", "-998"],
            "mean.dat: invalid local mean: node 11 has no value",
        );
    }

    /// SG40: contradictory or incomplete flags are a usage error (exit code
    /// 2) naming the flag.
    #[test]
    fn contradictory_flags_are_usage_errors() {
        fn usage(extra: &[impl AsRef<std::ffi::OsStr>], message: &str) {
            bin()
                .arg("sgsim")
                .args(GRID)
                .args(MODEL)
                .args(["--out-prefix", "o"])
                .args(extra)
                .assert()
                .code(2)
                .stderr(contains(message.to_owned()));
        }
        let dir = TempDir::new().unwrap();
        let data = data_file(&dir, |v| v);
        let with = |extra: &[&str]| -> Vec<String> {
            ["--data", data.as_str()]
                .iter()
                .chain(extra)
                .map(|s| (*s).to_owned())
                .collect()
        };
        usage(
            &with(&["--kriging", "ordinary", "--local-mean", "m"]),
            "'--kriging <KRIGING>' cannot be used with '--local-mean <LOCAL_MEAN>'",
        );
        usage(
            &with(&["--local-mean", "m", "--drift", "e"]),
            "cannot be used with",
        );
        usage(
            &with(&["--drift", "e", "--secondary", "s", "--correlation", "0.5"]),
            "cannot be used with",
        );
        usage(
            &with(&[
                "--kriging",
                "simple",
                "--secondary",
                "s",
                "--correlation",
                "0.5",
            ]),
            "cannot be used with",
        );
        usage(&with(&["--secondary", "s"]), "--correlation <CORRELATION>");
        usage(&with(&["--correlation", "0.5"]), "--secondary <SECONDARY>");
        usage(&with(&["--varred", "0.5"]), "--secondary <SECONDARY>");
        usage(&with(&["--data-drift-col", "6"]), "--drift <DRIFT>");
        usage(
            &["--no-transform", "--drift", "e", "--data-drift-col", "6"],
            "--data <DATA>",
        );
        usage(
            &with(&["--local-mean-units", "normal-scores"]),
            "--local-mean <LOCAL_MEAN>",
        );
        usage(
            &with(&["--no-transform", "--zmin", "0"]),
            "cannot be used with",
        );
        usage(
            &with(&["--no-transform", "--write-table", "t"]),
            "cannot be used with",
        );
        usage(
            &with(&["--weight-col", "5", "--reference", "r"]),
            "cannot be used with",
        );
        usage(&["--weight-col", "5", "--no-transform"], "--data <DATA>");
        usage(&with(&["--lower-tail", "power:2"]), "--zmin <ZMIN>");
        usage(&with(&["--upper-tail", "power:2"]), "--zmax <ZMAX>");
        usage(
            &with(&["--reference-weight-col", "2"]),
            "--reference <REFERENCE>",
        );
        // Checked after parsing (`SgsimArgs::validate`), still a usage error.
        usage(
            &with(&["--zmin", "0", "--lower-tail", "hyperbolic:2"]),
            "hyperbolic is an --upper-tail option only",
        );
        usage(
            &with(&["--zmax", "9", "--upper-tail", "tabulated"]),
            "not tabulated",
        );
        let nothing: [&str; 0] = [];
        usage(&nothing, "give --reference, or --no-transform");
    }
}
