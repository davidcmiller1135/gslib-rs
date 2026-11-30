//! `krige`'s four modes end to end (`docs/spec/kt3d.md` K23, D-065): each
//! runs on fixture data, and its output, written at full precision, parses
//! back to exactly what the library computes.

#[cfg(test)]
mod krige {
    use std::path::{Path, PathBuf};

    use assert_cmd::Command;
    use gslib_rs::geometry::Point3;
    use gslib_rs::io::{Extraction, Trimming, parse_gslib, read_gslib};
    use gslib_rs::kriging::kt3d::{
        CrossValidationExclusion, Estimation, JackknifeTarget, Validated, cross_validate,
        estimate_grid, jackknife,
    };
    use gslib_rs::kriging::{
        BlockCoincidence, BlockSupport, Drift, DriftBasis, DriftDataRule, DriftFrame, DriftTerm,
        Estimate, Estimator, GslibSystem, Kriging, OnSingular, Policies, Quantity, SingularTest,
        Support, TrendVariance, VarianceReport,
    };
    use gslib_rs::model::{Kind, Structure, VariogramModel};
    use gslib_rs::sample::Sample;
    use gslib_rs::search::{DataSearch, OnTooFewData, SearchEllipsoid, SuperBlock};
    use gslib_rs::simulation::{Axis, Grid};
    use predicates::str::contains;
    use tempfile::TempDir;

    fn suite(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/data")
            .join(name)
    }

    fn bin() -> Command {
        Command::cargo_bin("gslib-rs").unwrap()
    }

    /// The model the commands use: nugget 0.1 plus spherical 0.9, range 50.
    const MODEL: [&str; 4] = ["--nugget", "0.1", "--structure", "sph:0.9:50"];
    /// 2-D data: z from the grid origin is not available on the command
    /// line, so use column 3 (all zero in the suites).
    fn model() -> VariogramModel {
        VariogramModel::new(
            0.1,
            vec![Structure::isotropic(Kind::Spherical, 0.9, 50.0).unwrap()],
        )
        .unwrap()
    }

    fn samples(file: &Path, trimming: Trimming) -> Vec<Sample> {
        read_gslib(file)
            .unwrap()
            .samples(0, 1, 2, 3, &Extraction::new(trimming))
            .unwrap()
            .into_samples()
    }

    /// The output's rows, by column name.
    fn read(path: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
        let data = parse_gslib(&std::fs::read_to_string(path).unwrap()).unwrap();
        let columns: Vec<Vec<f64>> = (0..data.ncols()).map(|c| data.column(c).unwrap()).collect();
        let rows = (0..data.nrows())
            .map(|r| columns.iter().map(|c| c[r]).collect())
            .collect();
        (data.names().to_vec(), rows)
    }

    fn bits(estimate: Option<Estimate>) -> Option<(u64, u64)> {
        let pair = |e: Estimate| (e.value.to_bits(), e.variance.to_bits());
        estimate.map(pair)
    }

    fn written(row: &[f64], value: usize) -> Option<(u64, u64)> {
        let (v, var) = (row[value], row[value + 1]);
        (v.to_bits() != (-999.0_f64).to_bits()).then(|| (v.to_bits(), var.to_bits()))
    }

    fn grid() -> Grid {
        let axis = |count| Axis {
            count,
            first_center: 5.0,
            spacing: 12.0,
        };
        Grid::new(
            axis(8),
            axis(8),
            Axis {
                count: 1,
                first_center: 0.0,
                spacing: 1.0,
            },
        )
        .unwrap()
    }

    /// `krige grid`, block kriging with a quadratic trend: the library's
    /// `estimate_grid`, bit for bit.
    #[test]
    fn grid_mode_is_the_library_bit_for_bit() {
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("g.dat");
        bin()
            .args([
                "krige",
                "grid",
                "--kind",
                "trend",
                "--drift",
                "x,y,xx,yy,xy",
            ])
            .args([
                "--grid-x", "8:5:12", "--grid-y", "8:5:12", "--block", "3,3,1",
            ])
            .args([
                "--min-samples",
                "8",
                "--max-samples",
                "16",
                "--radius",
                "50",
            ])
            .args(MODEL)
            .arg("--data")
            .arg(suite("smooth.dat"))
            .arg("--out")
            .arg(&out)
            .assert()
            .success();
        let data = samples(&suite("smooth.dat"), Trimming::NONE);
        let quadratic = [
            DriftTerm::X,
            DriftTerm::Y,
            DriftTerm::Xx,
            DriftTerm::Yy,
            DriftTerm::Xy,
        ];
        let k = Kriging::new(
            Estimator::Ordinary {
                model: model(),
                drift: Drift::new(
                    DriftBasis::new(&quadratic),
                    DriftFrame::Centred,
                    DriftDataRule::Solve,
                )
                .unwrap(),
            },
            Support::Block(
                BlockSupport::new(
                    [12.0, 12.0, 1.0],
                    [3, 3, 1].map(|n| std::num::NonZeroUsize::new(n).unwrap()),
                    BlockCoincidence::Model,
                )
                .unwrap(),
            ),
            Policies::default(),
        )
        .unwrap();
        let search = DataSearch::new(SearchEllipsoid::isotropic(50.0).unwrap(), 8, 16).unwrap();
        let est = Estimation {
            kriging: &k,
            search: &search,
            on_too_few: OnTooFewData::Error,
        };
        let lib = estimate_grid(est, &SuperBlock::new(&data), &grid()).unwrap();
        let (names, rows) = read(&out);
        assert_eq!(names, ["X", "Y", "Z", "estimate", "variance"]);
        assert_eq!(rows.len(), 64);
        for (row, e) in rows.iter().zip(&lib) {
            assert_eq!(written(row, 3), bits(*e), "{row:?}");
        }
        // x fastest.
        assert_eq!(rows[1][0].to_bits(), 17.0_f64.to_bits());
    }

    /// `krige cross-validate --gslib-compat` on `duplicates.dat`: the
    /// library's `cross_validate` under every GSLIB policy, bit for bit, with
    /// unestimated targets written as -999, and the summary on stderr.
    #[test]
    fn cross_validation_mode_is_the_library_bit_for_bit() {
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("x.dat");
        bin()
            .args(["krige", "cross-validate", "--gslib-compat"])
            .args(["--min-samples", "2", "--max-samples", "8", "--radius", "15"])
            .args(["--nugget", "0.1", "--structure", "sph:0.9:30"])
            .arg("--data")
            .arg(suite("duplicates.dat"))
            .arg("--out")
            .arg(&out)
            .assert()
            .success()
            .stderr(contains("targets with an error: mean error"));
        let data = samples(&suite("duplicates.dat"), Trimming::NONE);
        let m = VariogramModel::new(
            0.1,
            vec![Structure::isotropic(Kind::Spherical, 0.9, 30.0).unwrap()],
        )
        .unwrap();
        let k = Kriging::new(
            Estimator::Ordinary {
                model: m,
                drift: Drift::new(
                    DriftBasis::EMPTY,
                    DriftFrame::GslibLocal {
                        cell_size: [1.0; 3],
                    },
                    DriftDataRule::GslibUnestimated,
                )
                .unwrap(),
            },
            Support::Point,
            Policies {
                on_singular: OnSingular::Unestimated,
                singular_test: SingularTest::GslibPivot(GslibSystem::new([1.0; 3], 15.0).unwrap()),
                variance: VarianceReport::Raw,
            },
        )
        .unwrap();
        let search = DataSearch::new(SearchEllipsoid::isotropic(15.0).unwrap(), 2, 8).unwrap();
        let est = Estimation {
            kriging: &k,
            search: &search,
            on_too_few: OnTooFewData::Unestimated,
        };
        let lib = cross_validate(
            est,
            &SuperBlock::new(&data),
            &[],
            CrossValidationExclusion::GslibCoincident,
        )
        .unwrap();
        let (names, rows) = read(&out);
        assert_eq!(
            names,
            ["X", "Y", "Z", "true", "estimate", "variance", "error"]
        );
        assert_eq!(rows.len(), lib.len());
        assert!(lib.iter().any(|v| v.estimate.is_none()), "some unestimated");
        for (row, v) in rows.iter().zip(&lib) {
            assert_eq!(written(row, 4), bits(v.estimate), "{row:?}");
            assert_eq!(row[3].to_bits(), v.truth.unwrap().to_bits());
            let err = v.error().map_or(-999.0, |e| e);
            assert_eq!(row[6].to_bits(), err.to_bits());
        }
    }

    /// `krige jackknife` with `--tmin`: a `-999` truth is missing, so its
    /// error is written as the code, and the estimate is still made.
    #[test]
    fn jackknife_mode_is_the_library_bit_for_bit() {
        let dir = TempDir::new().unwrap();
        let out = dir.path().join("j.dat");
        bin()
            .args(["krige", "jackknife", "--tmin", "-998"])
            .args([
                "--min-samples",
                "4",
                "--max-samples",
                "12",
                "--radius",
                "40",
            ])
            .args(MODEL)
            .arg("--data")
            .arg(suite("smooth.dat"))
            .arg("--jackknife")
            .arg(suite("with_sentinels.dat"))
            .arg("--out")
            .arg(&out)
            .assert()
            .success();
        let data = samples(
            &suite("smooth.dat"),
            Trimming::limits(-998.0, f64::INFINITY).unwrap(),
        );
        let jk = read_gslib(suite("with_sentinels.dat")).unwrap();
        let truth = jk
            .extract(
                3,
                &Extraction::new(Trimming::limits(-998.0, f64::INFINITY).unwrap()),
            )
            .unwrap();
        let targets: Vec<JackknifeTarget> = jk
            .points(0, 1, 2)
            .unwrap()
            .into_iter()
            .zip(truth)
            .map(|(location, truth)| JackknifeTarget {
                location,
                truth,
                secondary: None,
            })
            .collect();
        let k = Kriging::new(
            Estimator::ordinary(model()),
            Support::Point,
            Policies::default(),
        )
        .unwrap();
        let search = DataSearch::new(SearchEllipsoid::isotropic(40.0).unwrap(), 4, 12).unwrap();
        let est = Estimation {
            kriging: &k,
            search: &search,
            on_too_few: OnTooFewData::Error,
        };
        let lib: Vec<Validated> = jackknife(
            est,
            &SuperBlock::new(&data),
            &[],
            &targets,
            CrossValidationExclusion::OwnRow,
        )
        .unwrap();
        let (_, rows) = read(&out);
        let missing = lib.iter().filter(|v| v.truth.is_none()).count();
        assert_eq!(missing, 8, "every fifth of 40");
        for (row, v) in rows.iter().zip(&lib) {
            assert_eq!(written(row, 4), bits(v.estimate), "{row:?}");
            if v.truth.is_none() {
                assert_eq!(row[3].to_bits(), (-999.0_f64).to_bits());
                assert_eq!(row[6].to_bits(), (-999.0_f64).to_bits());
            }
        }
    }

    /// `krige points` estimating the trend: the library, bit for bit.
    #[test]
    fn points_mode_estimates_the_trend() {
        let dir = TempDir::new().unwrap();
        let targets = dir.path().join("t.dat");
        std::fs::write(&targets, "t\n3\nX\nY\nZ\n40 40 0\n60 20 0\n").unwrap();
        let out = dir.path().join("p.dat");
        bin()
            .args(["krige", "points", "--estimate-trend", "--radius", "40"])
            .args(MODEL)
            .arg("--data")
            .arg(suite("smooth.dat"))
            .arg("--targets")
            .arg(&targets)
            .arg("--out")
            .arg(&out)
            .assert()
            .success();
        let data = samples(&suite("smooth.dat"), Trimming::NONE);
        let k = Kriging::new(
            Estimator::Ordinary {
                model: model(),
                drift: Drift::NONE.estimating(Quantity::Trend(TrendVariance::Error)),
            },
            Support::Point,
            Policies::default(),
        )
        .unwrap();
        let search = DataSearch::new(SearchEllipsoid::isotropic(40.0).unwrap(), 0, 24).unwrap();
        let est = Estimation {
            kriging: &k,
            search: &search,
            on_too_few: OnTooFewData::Error,
        };
        let (_, rows) = read(&out);
        let index = SuperBlock::new(&data);
        for row in &rows {
            let t = Point3::new(row[0], row[1], row[2]);
            let e = gslib_rs::kriging::kt3d::estimate_at(est, &index, t).unwrap();
            assert_eq!(written(row, 3), bits(e));
        }
    }

    /// K23: conflicting flags are usage errors (exit code 2), before any
    /// file is read.
    #[test]
    fn conflicting_flags_are_usage_errors() {
        for args in [
            vec![
                "points",
                "--targets",
                "t",
                "--kind",
                "ordinary",
                "--drift",
                "x",
            ],
            vec![
                "points",
                "--targets",
                "t",
                "--kind",
                "simple",
                "--estimate-trend",
            ],
            vec!["points", "--targets", "t", "--secondary-grid", "g"],
            vec!["cross-validate", "--kind", "external-drift", "--drift", "x"],
        ] {
            bin()
                .arg("krige")
                .args(&args)
                .args([
                    "--data",
                    "missing.dat",
                    "--out",
                    "o",
                    "--structure",
                    "sph:1:10",
                ])
                .assert()
                .code(2);
        }
    }

    /// `--gslib-compat` selects GSLIB's absolute pivot test (D-055): with a
    /// model in tiny units every system is singular for it, while the
    /// default rank test solves them all.
    #[test]
    fn gslib_compat_selects_the_pivot_test() {
        let dir = TempDir::new().unwrap();
        let targets = dir.path().join("t.dat");
        std::fs::write(&targets, "t\n3\nX\nY\nZ\n40 40 0\n60 20 0\n").unwrap();
        let run = |compat: bool| {
            let out = dir.path().join(format!("p{compat}.dat"));
            let mut cmd = bin();
            cmd.args(["krige", "points", "--radius", "40", "--min-samples", "4"])
                .args(["--nugget", "1e-13", "--structure", "sph:9e-13:50"])
                .arg("--data")
                .arg(suite("smooth.dat"))
                .arg("--targets")
                .arg(&targets)
                .arg("--out")
                .arg(&out);
            if compat {
                cmd.arg("--gslib-compat");
            }
            cmd.assert().success();
            read(&out).1
        };
        assert!(
            run(true).iter().all(|r| written(r, 3).is_none()),
            "GSLIB: all UNEST"
        );
        assert!(
            run(false).iter().all(|r| written(r, 3).is_some()),
            "rank test: all solved"
        );
    }

    /// D-056: a singular system names its target.
    #[test]
    fn a_singular_system_names_its_target() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("d.dat");
        std::fs::write(&data, "d\n4\nX\nY\nZ\nV\n0 0 0 1\n0 0 0 2\n9 0 0 3\n").unwrap();
        let targets = dir.path().join("t.dat");
        std::fs::write(&targets, "t\n3\nX\nY\nZ\n50 0 0\n1 0 0\n").unwrap();
        bin()
            .args([
                "krige",
                "points",
                "--structure",
                "sph:1:10",
                "--radius",
                "5",
                "--min-samples",
                "1",
                "--on-too-few",
                "unestimated",
            ])
            .arg("--data")
            .arg(&data)
            .arg("--targets")
            .arg(&targets)
            .arg("--out")
            .arg(dir.path().join("o.dat"))
            .assert()
            .failure()
            .stderr(contains("target 2 at (1, 0, 0)"))
            .stderr(contains("singular"));
    }
}
