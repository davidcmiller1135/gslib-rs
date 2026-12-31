//! Synthetic input data for reference cases (`docs/spec/harness.md`, R4).
//!
//! Each suite is a pure function of a fixed seed, so `cargo xtask gen-data`
//! always writes byte-identical files; `--check` verifies the committed copies
//! in `tests/fixtures/data/`. Every suite says what it targets, and the tests
//! below check that it really contains those features.
//!
//! Files are GSLIB (Geo-EAS) format with columns `X Y Z V` (plus `W` where
//! noted). Coordinates are written with 4 decimals and values with 6, so the
//! text, not the generator's `f64`s, is the data: GSLIB and gslib-rs both read
//! the same decimal strings.

use std::fmt::Write as _;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

/// One generated data set.
pub(crate) struct Suite {
    /// File stem: the data is written to `<name>.dat`.
    pub(crate) name: &'static str,
    /// Seed for [`ChaCha8Rng::seed_from_u64`].
    pub(crate) seed: u64,
    /// What the suite is for (copied into the data README).
    pub(crate) note: &'static str,
    /// Produces the rows `[x, y, z, v, (w)]`.
    build: fn(&mut ChaCha8Rng) -> Rows,
    /// How the rows are written.
    format: Format,
}

/// File layout of a suite.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    /// GSLIB (Geo-EAS): title, variable count, names, rows. Columns 1-3 are
    /// coordinates (4 decimals), the rest values (6 decimals).
    Gslib,
    /// Bare whitespace-separated rows, 6 decimals: e.g. a `backtr` table.
    Columns,
    /// GSLIB (Geo-EAS) with no coordinates: every column a value (6
    /// decimals), e.g. `sisim_lm`'s prior means, one column per threshold.
    GslibValues,
    /// `bicalib`'s calibration table, as `sisim_gs` reads it
    /// (`SISIM_GS.FOR` l. 293–316): a title, the number of secondary
    /// thresholds, one per line, a header, one row of primary probabilities
    /// per secondary class, a header, one `B(z)` per line. The rows are the
    /// secondary thresholds, then the table, then the `B` values.
    Calibration,
}

/// Column names and rows of a data set.
pub(crate) struct Rows {
    names: &'static [&'static str],
    rows: Vec<Vec<f64>>,
}

impl Suite {
    /// The rows this suite generates.
    pub(crate) fn rows(&self) -> Rows {
        (self.build)(&mut ChaCha8Rng::seed_from_u64(self.seed))
    }

    /// The suite as GSLIB file text.
    pub(crate) fn text(&self) -> String {
        let data = self.rows();
        let mut out = String::new();
        if self.format == Format::Calibration {
            return self.calibration_text(&data);
        }
        // Writing to a String cannot fail.
        if matches!(self.format, Format::Gslib | Format::GslibValues) {
            let _ = writeln!(
                out,
                "gslib-rs synthetic suite '{}' (seed {})",
                self.name, self.seed
            );
            let _ = writeln!(out, "{}", data.names.len());
            for name in data.names {
                let _ = writeln!(out, "{name}");
            }
        }
        for row in &data.rows {
            let fields: Vec<String> = row
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    if j < 3 && self.format == Format::Gslib {
                        format!("{v:.4}")
                    } else {
                        format!("{v:.6}")
                    }
                })
                .collect();
            let _ = writeln!(out, "{}", fields.join(" "));
        }
        out
    }

    /// [`Format::Calibration`]'s text.
    fn calibration_text(&self, data: &Rows) -> String {
        let mut out = String::new();
        let fixed = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:.6}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let (Some(cuts), Some(b)) = (data.rows.first(), data.rows.last()) else {
            return out;
        };
        let table = data.rows.get(1..data.rows.len() - 1).unwrap_or(&[]);
        // Writing to a String cannot fail.
        let _ = writeln!(
            out,
            "gslib-rs synthetic calibration '{}' (seed {})",
            self.name, self.seed
        );
        let _ = writeln!(out, "{}", cuts.len());
        for c in cuts {
            let _ = writeln!(out, "{c:.6}");
        }
        let _ = writeln!(
            out,
            "prior probability of each threshold per secondary class"
        );
        for row in table {
            let _ = writeln!(out, "{}", fixed(row));
        }
        let _ = writeln!(out, "Markov-Bayes B(z) per threshold");
        for v in b {
            let _ = writeln!(out, "{v:.6}");
        }
        out
    }
}

const XYZV: &[&str] = &["X", "Y", "Z", "V"];
const XYZVW: &[&str] = &["X", "Y", "Z", "V", "W"];
const XYZVWC: &[&str] = &["X", "Y", "Z", "V", "W", "C"];

fn uniform(rng: &mut ChaCha8Rng, lo: f64, hi: f64) -> f64 {
    rng.random::<f64>().mul_add(hi - lo, lo)
}

fn normal(rng: &mut ChaCha8Rng) -> f64 {
    StandardNormal.sample(rng)
}

/// Round to `decimals` places, as the file will store it.
fn rounded(v: f64, decimals: i32) -> f64 {
    let scale = 10_f64.powi(decimals);
    (v * scale).round() / scale
}

/// Rows of `[x, y, 0, v]` at random locations in a square.
fn scattered(
    rng: &mut ChaCha8Rng,
    n: u32,
    side: f64,
    value: impl Fn(&mut ChaCha8Rng, f64, f64) -> f64,
) -> Vec<Vec<f64>> {
    (0..n)
        .map(|_| {
            let x = rounded(uniform(rng, 0.0, side), 4);
            let y = rounded(uniform(rng, 0.0, side), 4);
            let v = rounded(value(rng, x, y), 6);
            vec![x, y, 0.0, v]
        })
        .collect()
}

fn smooth(rng: &mut ChaCha8Rng) -> Rows {
    let rows = scattered(rng, 60, 100.0, |r, x, y| {
        0.2_f64.mul_add(normal(r), (x / 20.0).sin() + (y / 25.0).cos() + 2.0)
    });
    Rows { names: XYZV, rows }
}

fn ties(rng: &mut ChaCha8Rng) -> Rows {
    // Values from a small set, so many are exactly equal.
    let levels = [1.0, 2.0, 2.5, 4.0];
    let rows = scattered(rng, 40, 50.0, |r, _, _| {
        levels
            .get(r.random_range(0..levels.len()))
            .copied()
            .unwrap_or(4.0)
    });
    Rows { names: XYZV, rows }
}

fn skewed(rng: &mut ChaCha8Rng) -> Rows {
    // Lognormal: exp(N(0, 1)), strongly right-skewed with a long upper tail.
    let rows = scattered(rng, 80, 100.0, |r, _, _| normal(r).exp());
    Rows { names: XYZV, rows }
}

fn weighted(rng: &mut ChaCha8Rng) -> Rows {
    let rows = scattered(rng, 50, 100.0, |r, x, _| x / 10.0 + normal(r))
        .into_iter()
        .map(|mut row| {
            row.push(rounded(uniform(rng, 0.2, 3.0), 6));
            row
        })
        .collect();
    Rows { names: XYZVW, rows }
}

fn duplicates(rng: &mut ChaCha8Rng) -> Rows {
    // 30 scattered points, then 5 of them repeated with different values.
    let mut rows = scattered(rng, 30, 40.0, |r, _, _| 10.0 + normal(r));
    let repeats: Vec<Vec<f64>> = rows
        .iter()
        .step_by(6)
        .map(|row| {
            let mut copy = row.clone();
            if let Some(v) = copy.get_mut(3) {
                *v = rounded(*v + 1.0 + normal(rng).abs(), 6);
            }
            copy
        })
        .collect();
    rows.extend(repeats);
    Rows { names: XYZV, rows }
}

fn grid_3d(rng: &mut ChaCha8Rng) -> Rows {
    // 6 x 5 x 4 regular grid (spacing 2, 2, 1), x fastest, with values that
    // vary faster vertically than horizontally.
    let mut rows = Vec::new();
    for iz in 0..4_u32 {
        for iy in 0..5_u32 {
            for ix in 0..6_u32 {
                let (x, y, z) = (2.0 * f64::from(ix), 2.0 * f64::from(iy), f64::from(iz));
                let v = 0.1_f64.mul_add(normal(rng), (x / 6.0).sin() + (z / 1.5).cos());
                rows.push(vec![x, y, z, rounded(v, 6)]);
            }
        }
    }
    Rows { names: XYZV, rows }
}

fn clustered(rng: &mut ChaCha8Rng) -> Rows {
    // 40 points in a dense cluster with high values, 20 spread out with low.
    let mut rows = Vec::new();
    for k in 0..60_u32 {
        let in_cluster = k < 40;
        let (lo, hi) = if in_cluster {
            (10.0, 25.0)
        } else {
            (0.0, 100.0)
        };
        let x = rounded(uniform(rng, lo, hi), 4);
        let y = rounded(uniform(rng, lo, hi), 4);
        let base = if in_cluster { 8.0 } else { 2.0 };
        rows.push(vec![x, y, 0.0, rounded(base + normal(rng), 6)]);
    }
    Rows { names: XYZV, rows }
}

fn constant(rng: &mut ChaCha8Rng) -> Rows {
    let rows = scattered(rng, 20, 30.0, |_, _, _| 3.5);
    Rows { names: XYZV, rows }
}

fn tiny(_: &mut ChaCha8Rng) -> Rows {
    Rows {
        names: XYZV,
        rows: vec![vec![0.0, 0.0, 0.0, 1.0], vec![3.0, 4.0, 0.0, 2.0]],
    }
}

fn with_sentinels(rng: &mut ChaCha8Rng) -> Rows {
    // Every fifth value is GSLIB's customary missing-value code, -999.
    let mut rows = scattered(rng, 40, 60.0, |r, _, _| 5.0 + normal(r));
    for row in rows.iter_mut().step_by(5) {
        if let Some(v) = row.get_mut(3) {
            *v = -999.0;
        }
    }
    Rows { names: XYZV, rows }
}

/// Number of rows in [`backtr_table`].
const TABLE_ROWS: u32 = 25;

/// The `k`-th of `n` midpoint normal scores, rounded as written.
fn table_score(k: u32, n: u32) -> f64 {
    let p = (f64::from(k) + 0.5) / f64::from(n);
    rounded(
        gslib_rs::transform::standard_normal_quantile(p).unwrap_or(0.0),
        6,
    )
}

fn backtr_table(rng: &mut ChaCha8Rng) -> Rows {
    // Sorted lognormal values against midpoint normal scores, as nscore
    // would produce for equally weighted data: strictly increasing pairs.
    let mut values: Vec<f64> = (0..TABLE_ROWS)
        .map(|_| rounded(normal(rng).exp(), 6))
        .collect();
    values.sort_by(f64::total_cmp);
    let rows = values
        .into_iter()
        .zip(0..)
        .map(|(v, k)| vec![v, table_score(k, TABLE_ROWS)])
        .collect();
    Rows {
        names: &["value", "score"],
        rows,
    }
}

fn normal_scores(_: &mut ChaCha8Rng) -> Rows {
    // Scores from -4.5 to 4.5 in steps of 0.25 (both tails and the
    // interior), then every table node exactly.
    let grid = (0..37_u32).map(|k| 0.25_f64.mul_add(f64::from(k), -4.5));
    let nodes = (0..TABLE_ROWS).map(|k| table_score(k, TABLE_ROWS));
    let rows = grid
        .chain(nodes)
        .zip(0_u32..)
        .map(|(score, i)| vec![f64::from(i), 0.0, 0.0, score])
        .collect();
    Rows { names: XYZV, rows }
}

fn gaussian_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    // 12 distinct nodes of a 16 x 16 grid with centres at 0.5, 1.5, ...,
    // 15.5, each with a standard normal value: conditioning data in
    // normal-score units that sit exactly on nodes.
    let mut nodes: Vec<(u32, u32)> = Vec::new();
    while nodes.len() < 12 {
        let node = (rng.random_range(0..16_u32), rng.random_range(0..16_u32));
        if !nodes.contains(&node) {
            nodes.push(node);
        }
    }
    let rows = nodes
        .into_iter()
        .map(|(i, j)| {
            let centre = |k: u32| f64::from(k) + 0.5;
            vec![centre(i), centre(j), 0.5, rounded(normal(rng), 6)]
        })
        .collect();
    Rows { names: XYZV, rows }
}

/// As [`gaussian_on_grid`], with the rows in node order (y, then x). On a
/// 16 x 16 grid GSLIB's super blocks are the cells (`setsupr`: `nxsup =
/// min(nx, MAXSBX = 21)`), so the rows are already in super-block order and
/// `sortem` leaves them in place: `sisim`'s data search then keeps each value
/// with its coordinates despite F-042's defect.
fn gaussian_on_grid_sorted(rng: &mut ChaCha8Rng) -> Rows {
    let mut data = gaussian_on_grid(rng);
    data.rows.sort_by(|a, b| {
        let key = |r: &Vec<f64>| (r.get(1).copied(), r.first().copied());
        let (ka, kb) = (key(a), key(b));
        ka.0.partial_cmp(&kb.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    data
}

const SOFT_COLUMNS: &[&str] = &["X", "Y", "Z", "P1", "P2", "P3", "Q1", "Q2", "Q3"];

/// Soft indicator data for `sisim` at 30 node centres of the 16 x 16 grid of
/// `gaussian_on_grid`, none at one of its data's nodes: P1-P3 the prior
/// probability of being at or below -0.8, 0 and 0.8 under a smooth local
/// mean (`Φ((t − m)/0.6)`, `m = 0.8·sin(x/4)·cos(y/5)`), Q1-Q3 the same
/// rounded to 0 or 1 (crisp classes).
fn soft_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    let mut hard = ChaCha8Rng::seed_from_u64(13);
    let taken: Vec<(f64, f64)> = gaussian_on_grid(&mut hard)
        .rows
        .iter()
        .filter_map(|r| Some((*r.first()?, *r.get(1)?)))
        .collect();
    let mut nodes: Vec<(f64, f64)> = Vec::new();
    while nodes.len() < 30 {
        let centre = |k: u32| f64::from(k) + 0.5;
        let node = (
            centre(rng.random_range(0..16_u32)),
            centre(rng.random_range(0..16_u32)),
        );
        if !nodes.contains(&node) && !taken.contains(&node) {
            nodes.push(node);
        }
    }
    let rows = nodes
        .into_iter()
        .map(|(x, y)| {
            let m = local_mean(x, y);
            let p: Vec<f64> = [-0.8, 0.0, 0.8]
                .iter()
                .map(|t| rounded(gslib_rs::transform::standard_normal_cdf((t - m) / 0.6), 4))
                .collect();
            let q: Vec<f64> = p.iter().map(|v| v.round()).collect();
            [vec![x, y, 0.5], p, q].concat()
        })
        .collect();
    Rows {
        names: SOFT_COLUMNS,
        rows,
    }
}

/// `soft_on_grid`'s smooth local mean, `0.8·sin(x/4)·cos(y/5)`.
fn local_mean(x: f64, y: f64) -> f64 {
    0.8 * (x / 4.0).sin() * (y / 5.0).cos()
}

/// The thresholds of the `*_on_grid` indicator suites.
const ON_GRID_THRESHOLDS: [f64; 3] = [-0.8, 0.0, 0.8];

/// The node centres of `gaussian_on_grid`'s 16 x 16 grid, x fastest.
fn on_grid_nodes() -> impl Iterator<Item = (f64, f64)> {
    let centre = |k: u32| f64::from(k) + 0.5;
    (0..16_u32).flat_map(move |j| (0..16_u32).map(move |i| (centre(i), centre(j))))
}

/// A gridded secondary variable for `sisim_gs` on `gaussian_on_grid`'s 16 x
/// 16 grid (x fastest): S the local mean of `soft_on_grid` plus noise of
/// standard deviation 0.3, no missing value (GSLIB puts a trimmed one in
/// class 1, D-074).
fn secondary_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    let rows = on_grid_nodes()
        .map(|(x, y)| {
            let s = 0.3f64.mul_add(normal(rng), local_mean(x, y));
            vec![x, y, 0.5, rounded(s, 4)]
        })
        .collect();
    Rows {
        names: &["X", "Y", "Z", "S"],
        rows,
    }
}

/// Prior indicator means for `sisim_lm` on the same grid, one column per
/// threshold (as `sisim_lm` requires): `Φ((t − m)/0.6)` at -0.8, 0 and 0.8
/// under `soft_on_grid`'s local mean, to 4 decimals. A valid cdf at every
/// node, in (0, 1] (D-074, D-082).
fn prior_on_grid(_: &mut ChaCha8Rng) -> Rows {
    let rows = on_grid_nodes()
        .map(|(x, y)| {
            let m = local_mean(x, y);
            ON_GRID_THRESHOLDS
                .iter()
                .map(|t| rounded(gslib_rs::transform::standard_normal_cdf((t - m) / 0.6), 4))
                .collect()
        })
        .collect();
    Rows {
        names: &["P1", "P2", "P3"],
        rows,
    }
}

/// A calibration table for `secondary_on_grid` in `bicalib`'s format:
/// secondary thresholds -0.4, 0 and 0.4; in the class centred at c (-0.6,
/// -0.2, 0.2, 0.6) the prior of each threshold t is `Φ((t − c)/0.6)`, to 4
/// decimals; `B(z)` 0.5, 0.4, 0.5.
fn calibration_on_grid(_: &mut ChaCha8Rng) -> Rows {
    let mut rows = vec![vec![-0.4, 0.0, 0.4]];
    for c in [-0.6, -0.2, 0.2, 0.6] {
        rows.push(
            ON_GRID_THRESHOLDS
                .iter()
                .map(|t| rounded(gslib_rs::transform::standard_normal_cdf((t - c) / 0.6), 4))
                .collect(),
        );
    }
    rows.push(vec![0.5, 0.4, 0.5]);
    Rows { names: &[], rows }
}

/// A 7 x 7 regular 2-D grid (spacing 1, origin 0, x fastest) with a normal
/// V and a positive lognormal W.
fn grid_2d(rng: &mut ChaCha8Rng) -> Rows {
    let rows = (0..7_u32)
        .flat_map(|j| (0..7_u32).map(move |i| (i, j)))
        .map(|(i, j)| {
            let v = rounded(normal(rng), 6);
            let w = rounded((0.5 * normal(rng)).exp(), 6);
            vec![f64::from(i), f64::from(j), 0.0, v, w]
        })
        .collect();
    Rows { names: XYZVW, rows }
}

/// 60 scattered 3-D points with three variables: V (ties on a 0.5 grid,
/// zeros, a value of exactly 10, and -999 codes), W (positive, with zeros and
/// -999 codes) and C (category codes 0, 1, 2, with -999 codes). The codes sit
/// in different rows per variable, so most rows keep some variable.
fn multivariate(rng: &mut ChaCha8Rng) -> Rows {
    let rows = (0..60_u32)
        .map(|k| {
            let east = rounded(uniform(rng, 0.0, 30.0), 4);
            let north = rounded(uniform(rng, 0.0, 30.0), 4);
            let elev = rounded(uniform(rng, 0.0, 6.0), 4);
            let half_steps = (2.0 * normal(rng).mul_add(2.0, 4.0)).round();
            let mut val = (0.5 * half_steps).max(0.0);
            let mut pos = rounded((0.7 * normal(rng)).exp(), 6);
            let mut cat = f64::from(rng.random_range(0..3_u32));
            if k % 7 == 3 {
                val = -999.0;
            }
            if k == 20 {
                val = 10.0;
            }
            if k % 9 == 4 {
                pos = 0.0;
            }
            if k % 11 == 5 {
                pos = -999.0;
            }
            if k % 13 == 6 {
                cat = -999.0;
            }
            vec![east, north, elev, val, pos, cat]
        })
        .collect();
    Rows {
        names: XYZVWC,
        rows,
    }
}

/// The smooth local mean (and external drift) of the `secondary` suites:
/// `2 + x/40 + sin(y/25)/2`.
fn secondary_mean(x: f64, y: f64) -> f64 {
    0.5f64.mul_add((y / 25.0).sin(), x / 40.0 + 2.0)
}

/// 60 scattered 2-D points with W the local mean at the datum and V that
/// mean plus a smooth residual and noise.
fn secondary(rng: &mut ChaCha8Rng) -> Rows {
    let rows = (0..60_u32)
        .map(|_| {
            let x = rounded(uniform(rng, 0.0, 100.0), 4);
            let y = rounded(uniform(rng, 0.0, 100.0), 4);
            let w = secondary_mean(x, y);
            let v = 0.2_f64.mul_add(normal(rng), 0.4_f64.mul_add((x / 15.0).sin(), w));
            vec![x, y, 0.0, rounded(v, 6), rounded(w, 6)]
        })
        .collect();
    Rows { names: XYZVW, rows }
}

/// The node of `secondary_grid` whose value is the `-999` code.
const SECONDARY_GRID_MISSING: usize = 27;

/// The `secondary` suite's mean at the nodes of an 8 x 8 grid (origin 5,
/// spacing 12, x fastest), one node coded `-999`.
fn secondary_grid(_: &mut ChaCha8Rng) -> Rows {
    let rows = (0..8_u32)
        .flat_map(|j| (0..8_u32).map(move |i| (i, j)))
        .enumerate()
        .map(|(k, (i, j))| {
            let x = 12.0_f64.mul_add(f64::from(i), 5.0);
            let y = 12.0_f64.mul_add(f64::from(j), 5.0);
            let w = if k == SECONDARY_GRID_MISSING {
                -999.0
            } else {
                rounded(secondary_mean(x, y), 6)
            };
            vec![x, y, 0.0, w]
        })
        .collect();
    Rows {
        names: &["X", "Y", "Z", "W"],
        rows,
    }
}

/// `n` distinct node centres of `gaussian_on_grid`'s 16 x 16 grid, in the
/// order drawn.
fn distinct_nodes(rng: &mut ChaCha8Rng, n: usize) -> Vec<(f64, f64)> {
    let centre = |k: u32| f64::from(k) + 0.5;
    let mut nodes: Vec<(f64, f64)> = Vec::new();
    while nodes.len() < n {
        let node = (
            centre(rng.random_range(0..16_u32)),
            centre(rng.random_range(0..16_u32)),
        );
        if !nodes.contains(&node) {
            nodes.push(node);
        }
    }
    nodes
}

/// A declustered reference distribution for `sgsim`: 60 values V,
/// lognormal (`exp(0.7·N(0, 1))`), each with a declustering weight W that
/// falls as V rises (`1.5/(0.5 + V)`, as when high values are
/// oversampled); no coordinates.
fn skewed_reference(rng: &mut ChaCha8Rng) -> Rows {
    let rows = (0..60)
        .map(|_| {
            let v = rounded((0.7 * normal(rng)).exp(), 6);
            vec![v, rounded(1.5 / (0.5 + v), 6)]
        })
        .collect();
    Rows {
        names: &["V", "W"],
        rows,
    }
}

/// 25 distinct node centres of the 16 x 16 grid, each with a distinct
/// value of `skewed_reference` (seed 23): data in original units that lie
/// in the reference's table.
fn skewed_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    let reference = skewed_reference(&mut ChaCha8Rng::seed_from_u64(23)).rows;
    let nodes = distinct_nodes(rng, 25);
    let mut picked: Vec<f64> = Vec::new();
    while picked.len() < nodes.len() {
        let v = reference
            .get(rng.random_range(0..reference.len()))
            .and_then(|r| r.first())
            .copied()
            .unwrap_or(1.0);
        if !picked.contains(&v) {
            picked.push(v);
        }
    }
    let rows = nodes
        .into_iter()
        .zip(picked)
        .map(|((x, y), v)| vec![x, y, 0.5, v])
        .collect();
    Rows { names: XYZV, rows }
}

/// The number of grids in `secondary_by_realization`.
const SECONDARY_GRIDS: u32 = 100;

/// A secondary grid per realization for `sgsim`'s collocated cokriging on
/// the 16 x 16 grid: 100 grids one after another, each x fastest, grid k
/// `soft_on_grid`'s local mean plus its own noise (sd 0.3), to 6 decimals;
/// no value repeated within a grid; one column, no coordinates. GSLIB's
/// `sgsim` reads one grid per realization and stops at the second read past
/// the end of the file (F-046), so 100 realizations need 100 grids.
fn secondary_by_realization(rng: &mut ChaCha8Rng) -> Rows {
    let mut rows = Vec::new();
    for _ in 0..SECONDARY_GRIDS {
        let mut grid: Vec<f64> = Vec::new();
        for (x, y) in on_grid_nodes() {
            // A value already in this grid is drawn again: GSLIB ranks ties
            // in `sortem`'s order, gslib-rs by their midpoint (D-092).
            let value = loop {
                let v = rounded(0.3f64.mul_add(normal(rng), local_mean(x, y)), 6);
                if !grid.contains(&v) {
                    break v;
                }
            };
            grid.push(value);
        }
        rows.extend(grid.into_iter().map(|v| vec![v]));
    }
    Rows {
        names: &["S"],
        rows,
    }
}

/// The tied value of `spike_on_grid`.
const SPIKE: f64 = 1.0;

/// 40 distinct node centres of the 16 x 16 grid: 12 (30%) at exactly
/// [`SPIKE`], the others lognormal (`exp(0.5·N(0, 1))`, 4 decimals, never
/// the spike), so the tied run sits inside the distribution.
fn spike_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    let nodes = distinct_nodes(rng, 40);
    let rows = nodes
        .into_iter()
        .zip(0_u32..)
        .map(|((x, y), k)| {
            let mut v = SPIKE;
            if k % 10 >= 3 {
                while v.to_bits() == SPIKE.to_bits() {
                    v = rounded((0.5 * normal(rng)).exp(), 4);
                }
            }
            vec![x, y, 0.5, v]
        })
        .collect();
    Rows { names: XYZV, rows }
}

/// The tied runs of `ties_on_grid`: (value, rows), the lowest, one inside
/// and the highest.
const TIED_RUNS: [(f64, usize); 3] = [(0.5, 5), (2.0, 6), (6.0, 4)];

/// 36 distinct node centres of the 16 x 16 grid with values V and weights
/// W: the tied runs of [`TIED_RUNS`] (the minimum, one inside, the
/// maximum), the 21 others distinct and strictly between the ends
/// (`exp(0.5·N(0, 1))`, 4 decimals); W = `1.5/(0.5 + V)` (4 decimals), a
/// function of V, so a run's rows have equal weights and GSLIB's table does
/// not depend on the order `sortem` leaves them in.
fn ties_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    let (low, high) = (TIED_RUNS[0].0, TIED_RUNS[2].0);
    let mut values: Vec<f64> = TIED_RUNS
        .iter()
        .flat_map(|&(v, n)| std::iter::repeat_n(v, n))
        .collect();
    let tied = values.len();
    while values.len() < tied + 21 {
        let v = rounded((0.5 * normal(rng)).exp() * 1.6, 4);
        if v > low && v < high && !values.contains(&v) {
            values.push(v);
        }
    }
    // Interleave the runs with the others, so no run is contiguous in the file.
    let mut order: Vec<usize> = (0..values.len()).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.random_range(0..=i));
    }
    let nodes = distinct_nodes(rng, values.len());
    let rows = nodes
        .into_iter()
        .zip(order)
        .map(|((x, y), k)| {
            let v = values.get(k).copied().unwrap_or(1.0);
            vec![x, y, 0.5, v, rounded(1.5 / (0.5 + v), 4)]
        })
        .collect();
    Rows { names: XYZVW, rows }
}

/// A local mean in original units for `sgsim` on the 16 x 16 grid (x
/// fastest), in the range of `ties_on_grid`'s table (seed 27): at a quarter
/// of the nodes one of its tied values (0.5, 2.0 or 6.0), at an eighth one
/// of its untied values, elsewhere `2.4 + 1.6·sin(x/4)·cos(y/5)` plus noise
/// (sd 0.2) kept in [0.6, 5.5], to 6 decimals; one column. A local mean at a
/// tied value makes the tie score visible where nothing is searched (D-092):
/// its score is the node's mean (`SGSIM.FOR` l. 555–564, 939–943).
fn mean_on_grid(rng: &mut ChaCha8Rng) -> Rows {
    let table = ties_on_grid(&mut ChaCha8Rng::seed_from_u64(27)).rows;
    let tied: Vec<f64> = TIED_RUNS.iter().map(|r| r.0).collect();
    let untied: Vec<f64> = table
        .iter()
        .filter_map(|r| r.get(3).copied())
        .filter(|v| !tied.contains(v))
        .collect();
    let pick = |source: &mut ChaCha8Rng, from: &[f64]| {
        from.get(source.random_range(0..from.len()))
            .copied()
            .unwrap_or(1.0)
    };
    let rows = on_grid_nodes()
        .map(|(x, y)| {
            let u: f64 = rng.random();
            let m = if u < 0.25 {
                pick(rng, &tied)
            } else if u < 0.375 {
                pick(rng, &untied)
            } else {
                let trend = 1.6_f64.mul_add((x / 4.0).sin() * (y / 5.0).cos(), 2.4);
                rounded(0.2f64.mul_add(normal(rng), trend).clamp(0.6, 5.5), 6)
            };
            vec![m]
        })
        .collect();
    Rows {
        names: &["M"],
        rows,
    }
}

/// Every suite, in the order the README lists them.
pub(crate) const SUITES: [Suite; 28] = [
    Suite {
        name: "smooth",
        seed: 1,
        note: "60 scattered 2-D points with a smooth trend plus noise and no tied values: general-purpose input for nscore, gamv and kt3d.",
        build: smooth,
        format: Format::Gslib,
    },
    Suite {
        name: "ties",
        seed: 2,
        note: "40 points whose values take only 4 levels, so most are tied: nscore/backtr tie handling (GSLIB's random despiking, F-005).",
        build: ties,
        format: Format::Gslib,
    },
    Suite {
        name: "skewed",
        seed: 3,
        note: "80 points with lognormal values (strong positive skew, long upper tail): normal-score transform and back-transform tails.",
        build: skewed,
        format: Format::Gslib,
    },
    Suite {
        name: "weighted",
        seed: 4,
        note: "50 points with a positive weight column W: weighted nscore and declustering weights.",
        build: weighted,
        format: Format::Gslib,
    },
    Suite {
        name: "duplicates",
        seed: 5,
        note: "30 points plus 5 repeats at identical locations with different values: zero-distance pairs in gamv and singular systems in kt3d.",
        build: duplicates,
        format: Format::Gslib,
    },
    Suite {
        name: "grid_3d",
        seed: 6,
        note: "A 6 x 5 x 4 regular 3-D grid (x fastest), varying faster vertically: directional and vertical gamv lags.",
        build: grid_3d,
        format: Format::Gslib,
    },
    Suite {
        name: "clustered",
        seed: 7,
        note: "40 high-valued points in a dense cluster plus 20 sparse low-valued points: preferential sampling for declus.",
        build: clustered,
        format: Format::Gslib,
    },
    Suite {
        name: "constant",
        seed: 8,
        note: "20 points with one identical value (zero variance): degenerate input for every program.",
        build: constant,
        format: Format::Gslib,
    },
    Suite {
        name: "tiny",
        seed: 9,
        note: "Two points 5 apart: the smallest non-trivial input.",
        build: tiny,
        format: Format::Gslib,
    },
    Suite {
        name: "with_sentinels",
        seed: 10,
        note: "40 points where every fifth value is -999: trimming limits and missing values (docs/spec/missing-values.md).",
        build: with_sentinels,
        format: Format::Gslib,
    },
    Suite {
        name: "backtr_table",
        seed: 11,
        note: "A 25-row backtr transformation table (no header): sorted lognormal values against exact midpoint normal scores.",
        build: backtr_table,
        format: Format::Columns,
    },
    Suite {
        name: "normal_scores",
        seed: 12,
        note: "Normal scores from -4.5 to 4.5 in steps of 0.25 plus every backtr_table node: back-transform tails and interior.",
        build: normal_scores,
        format: Format::Gslib,
    },
    Suite {
        name: "gaussian_on_grid",
        seed: 13,
        note: "12 standard normal values at distinct node centres of a 16 x 16 grid (origin 0.5, spacing 1): conditioning data in normal-score units for sgsim statistical parity, reproduced exactly at their nodes.",
        build: gaussian_on_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "gaussian_on_grid_sorted",
        seed: 18,
        note: "As gaussian_on_grid (12 standard normal values at distinct node centres of a 16 x 16 grid), with the rows in node order: already in GSLIB's super-block order, so sisim's data search keeps each value with its coordinates despite F-042's sorting defect.",
        build: gaussian_on_grid_sorted,
        format: Format::Gslib,
    },
    Suite {
        name: "soft_on_grid",
        seed: 19,
        note: "Soft indicator data for sisim at 30 node centres of gaussian_on_grid's 16 x 16 grid, none at its data's nodes: P1-P3 smooth prior probabilities of being at or below -0.8, 0 and 0.8, Q1-Q3 the same rounded to 0 or 1 (crisp classes).",
        build: soft_on_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "grid_2d",
        seed: 14,
        note: "A 7 x 7 regular 2-D grid (spacing 1) with a normal V and a positive lognormal W: gamv directions at 0, 45 and 90 degrees, where many pairs sit exactly on a tolerance edge (F-020, F-023), and every variogram type.",
        build: grid_2d,
        format: Format::Gslib,
    },
    Suite {
        name: "multivariate",
        seed: 15,
        note: "60 scattered 3-D points with V (ties on a 0.5 grid, zeros, one value of 10, -999 codes), W (positive, zeros, -999 codes) and C (categories 0-2, -999 codes): multi-variable gamv, indicators with ties at the cut-off, and gamv's trimming intervals.",
        build: multivariate,
        format: Format::Gslib,
    },
    Suite {
        name: "secondary",
        seed: 16,
        note: "60 scattered 2-D points with W a smooth local mean (2 + x/40 + sin(y/25)/2) and V that mean plus a smooth residual and noise: kt3d's locally varying mean (ktype 2) and external drift (ktype 3).",
        build: secondary,
        format: Format::Gslib,
    },
    Suite {
        name: "secondary_grid",
        seed: 17,
        note: "The secondary suite's mean W at the 64 nodes of an 8 x 8 grid (origin 5, spacing 12, x fastest), with node 27 coded -999: kt3d's gridded mean / external drift file, and a target whose value is trimmed.",
        build: secondary_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "secondary_on_grid",
        seed: 20,
        note: "A gridded secondary variable S on gaussian_on_grid's 16 x 16 grid (x fastest): soft_on_grid's local mean plus noise (sd 0.3), none missing: sisim_gs's secondary file.",
        build: secondary_on_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "prior_on_grid",
        seed: 21,
        note: "Prior indicator means P1-P3 (thresholds -0.8, 0, 0.8) on the same grid, one column per threshold and no coordinates, from soft_on_grid's local mean: sisim_lm's prior file, a valid cdf in (0, 1] at every node.",
        build: prior_on_grid,
        format: Format::GslibValues,
    },
    Suite {
        name: "calibration_on_grid",
        seed: 22,
        note: "A bicalib calibration table for secondary_on_grid (secondary thresholds -0.4, 0, 0.4; priors of -0.8, 0, 0.8 per class; B = 0.5, 0.4, 0.5): sisim_gs's calibration file.",
        build: calibration_on_grid,
        format: Format::Calibration,
    },
    Suite {
        name: "skewed_reference",
        seed: 23,
        note: "A reference distribution of 60 lognormal values V, each with a declustering weight W = 1.5/(0.5 + V) that falls as V rises, no coordinates: sgsim's reference distribution with weights.",
        build: skewed_reference,
        format: Format::GslibValues,
    },
    Suite {
        name: "skewed_on_grid",
        seed: 24,
        note: "25 distinct values of skewed_reference at distinct node centres of a 16 x 16 grid (origin 0.5, spacing 1): sgsim's conditioning data in original units, inside the reference's table.",
        build: skewed_on_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "spike_on_grid",
        seed: 25,
        note: "40 values at distinct node centres of a 16 x 16 grid, 12 of them (30%) exactly 1.0 and the rest lognormal around it: a spike of tied values inside the distribution for sgsim's transform (SG29).",
        build: spike_on_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "secondary_by_realization",
        seed: 26,
        note: "100 gridded secondary variables S on gaussian_on_grid's 16 x 16 grid, one after another (x fastest), each soft_on_grid's local mean plus its own noise (sd 0.3), no ties within a grid, one column: sgsim's collocated secondary, one grid per realization.",
        build: secondary_by_realization,
        format: Format::GslibValues,
    },
    Suite {
        name: "ties_on_grid",
        seed: 27,
        note: "36 values V with weights W = 1.5/(0.5 + V) at distinct node centres of a 16 x 16 grid: tied runs at the minimum (5 at 0.5), inside (6 at 2.0) and at the maximum (4 at 6.0), the other 21 distinct between them: sgsim's exact-mode table from weighted, tied data (D-094 A).",
        build: ties_on_grid,
        format: Format::Gslib,
    },
    Suite {
        name: "mean_on_grid",
        seed: 28,
        note: "A local mean M in original units on a 16 x 16 grid (x fastest) in ties_on_grid's range: a quarter of the nodes at its tied values (0.5, 2.0, 6.0), an eighth at its untied values, the rest a smooth trend plus noise in [0.6, 5.5], one column: sgsim's exact-mode local mean in the data's units, which shows the tie score (D-094 A).",
        build: mean_on_grid,
        format: Format::GslibValues,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    fn suite(name: &str) -> &'static Suite {
        SUITES.iter().find(|s| s.name == name).unwrap()
    }

    fn column(name: &str, j: usize) -> Vec<f64> {
        suite(name).rows().rows.iter().map(|r| r[j]).collect()
    }

    fn distinct(values: &[f64]) -> usize {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        v.dedup();
        v.len()
    }

    #[test]
    fn grid_2d_is_a_unit_grid() {
        let rows = suite("grid_2d").rows().rows;
        assert_eq!(rows.len(), 49);
        assert!(
            rows.iter()
                .all(|r| r[0].fract() == 0.0 && r[1].fract() == 0.0)
        );
        assert!(column("grid_2d", 4).iter().all(|&w| w > 0.0), "W positive");
    }

    #[test]
    fn multivariate_has_its_features() {
        let v = column("multivariate", 3);
        let w = column("multivariate", 4);
        let c = column("multivariate", 5);
        assert!(
            v.contains(&-999.0) && w.contains(&-999.0) && c.contains(&-999.0),
            "codes"
        );
        assert!(v.contains(&0.0) && w.contains(&0.0), "zeros");
        assert!(v.contains(&10.0), "a value of exactly 10");
        assert!(
            v.iter().all(|x| (2.0 * x).fract() == 0.0),
            "V on a 0.5 grid"
        );
        assert!(
            c.iter().all(|x| [0.0, 1.0, 2.0, -999.0].contains(x)),
            "categories"
        );
        assert!(distinct(&v) < 20, "V has ties");
    }

    #[test]
    fn generation_is_deterministic() {
        for s in &SUITES {
            assert_eq!(s.text(), s.text(), "{} differs between runs", s.name);
        }
    }

    #[test]
    fn names_and_seeds_are_unique() {
        let names: std::collections::BTreeSet<_> = SUITES.iter().map(|s| s.name).collect();
        let seeds: std::collections::BTreeSet<_> = SUITES.iter().map(|s| s.seed).collect();
        assert_eq!(names.len(), SUITES.len(), "duplicate suite name");
        assert_eq!(seeds.len(), SUITES.len(), "duplicate seed");
    }

    #[test]
    fn table_is_strictly_increasing_and_scores_cover_both_tails() {
        let rows = suite("backtr_table").rows().rows;
        assert!(
            rows.windows(2)
                .all(|w| w[0][0] < w[1][0] && w[0][1] < w[1][1]),
            "strictly increasing"
        );
        assert_eq!(
            suite("backtr_table").text().lines().count(),
            25,
            "no header"
        );
        let scores = column("normal_scores", 3);
        assert!(
            scores.iter().any(|&s| s < rows[0][1]) && scores.iter().any(|&s| s > rows[24][1]),
            "both tails"
        );
        assert!(
            rows.iter().all(|r| scores.contains(&r[1])),
            "every node present"
        );
    }

    #[test]
    fn written_text_parses_back_to_the_same_rows() {
        for s in SUITES
            .iter()
            .filter(|s| matches!(s.format, Format::Gslib | Format::GslibValues))
        {
            let parsed = gslib_rs::io::parse_gslib(&s.text()).unwrap();
            let rows = s.rows();
            assert_eq!(parsed.nrows(), rows.rows.len(), "{}", s.name);
            for (a, b) in parsed.rows().zip(&rows.rows) {
                assert_eq!(
                    a,
                    b.as_slice(),
                    "{}: rounding must make text and rows agree",
                    s.name
                );
            }
        }
    }

    #[test]
    fn indicator_grids_fit_sisim_gs_and_sisim_lm() {
        let secondary = suite("secondary_on_grid").rows().rows;
        assert_eq!(secondary.len(), 256);
        assert!((secondary[1][0] - 1.5).abs() < 1e-12 && (secondary[16][1] - 1.5).abs() < 1e-12);
        let priors = suite("prior_on_grid").rows().rows;
        assert_eq!(priors.len(), 256);
        for p in &priors {
            assert_eq!(p.len(), 3, "one column per threshold");
            assert!(
                p[0] > 0.0 && p[2] <= 1.0 && p[0] <= p[1] && p[1] <= p[2],
                "{p:?}"
            );
        }
        let header = suite("prior_on_grid").text();
        assert!(
            header.lines().nth(1) == Some("3"),
            "three columns: {header}"
        );
        let cal = suite("calibration_on_grid").text();
        let lines: Vec<&str> = cal.lines().collect();
        // Title, count, 3 thresholds, header, 4 classes, header, 3 B values.
        assert_eq!(lines.len(), 1 + 1 + 3 + 1 + 4 + 1 + 3, "{cal}");
        assert_eq!(lines[1], "3");
        assert_eq!(lines[6].split_whitespace().count(), 3, "{cal}");
        assert_eq!(lines[13], "0.500000");
    }

    #[test]
    fn secondary_grid_matches_the_mean_with_one_code() {
        let rows = suite("secondary_grid").rows().rows;
        assert_eq!(rows.len(), 64);
        let codes: Vec<usize> = (0..64)
            .filter(|&k| (rows[k][3] + 999.0).abs() < 1e-9)
            .collect();
        assert_eq!(codes, vec![SECONDARY_GRID_MISSING]);
        // x fastest from the origin 5, spacing 12.
        assert!((rows[1][0] - 17.0).abs() < 1e-12 && (rows[8][1] - 17.0).abs() < 1e-12);
        let w = rows[0][3];
        assert!((w - secondary_mean(5.0, 5.0)).abs() < 1e-6, "{w}");
    }

    #[test]
    fn secondary_data_carry_their_mean() {
        for r in suite("secondary").rows().rows {
            assert!((r[4] - secondary_mean(r[0], r[1])).abs() < 1e-6, "{r:?}");
        }
    }

    #[test]
    fn smooth_has_no_ties() {
        let v = column("smooth", 3);
        assert_eq!(distinct(&v), v.len(), "smooth must have no tied values");
    }

    #[test]
    fn ties_are_mostly_tied() {
        let v = column("ties", 3);
        assert!(distinct(&v) <= 4, "ties has at most 4 distinct values");
        assert!(distinct(&v) >= 3, "but enough levels to rank");
    }

    #[test]
    fn skewed_is_positively_skewed() {
        let v = column("skewed", 3);
        let n = f64::from(u32::try_from(v.len()).unwrap());
        let mean = v.iter().sum::<f64>() / n;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let skew = v.iter().map(|x| (x - mean).powi(3)).sum::<f64>() / n / var.powf(1.5);
        assert!(skew > 1.0, "skewness {skew}");
        assert!(v.iter().all(|&x| x > 0.0), "lognormal values are positive");
    }

    #[test]
    fn weights_are_positive() {
        assert!(
            column("weighted", 4).iter().all(|&w| w > 0.0),
            "weights must be positive"
        );
    }

    #[test]
    fn duplicates_share_locations_with_different_values() {
        let rows = suite("duplicates").rows().rows;
        let mut pairs = 0;
        for (i, a) in rows.iter().enumerate() {
            for b in rows.iter().skip(i + 1) {
                if a[..3] == b[..3] {
                    assert!(
                        (a[3] - b[3]).abs() > 0.5,
                        "coincident points must differ in value"
                    );
                    pairs += 1;
                }
            }
        }
        assert_eq!(pairs, 5);
    }

    #[test]
    fn grid_is_regular_and_x_fastest() {
        let rows = suite("grid_3d").rows().rows;
        assert_eq!(rows.len(), 120);
        assert_eq!(rows[1][..3], [2.0, 0.0, 0.0]);
        assert_eq!(rows[6][..3], [0.0, 2.0, 0.0]);
        assert_eq!(rows[30][..3], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn clustered_is_preferentially_sampled() {
        let rows = suite("clustered").rows().rows;
        let in_box = |r: &Vec<f64>| (10.0..=25.0).contains(&r[0]) && (10.0..=25.0).contains(&r[1]);
        assert!(
            rows.iter().filter(|r| in_box(r)).count() >= 40,
            "dense cluster present"
        );
        let mean = |f: &dyn Fn(&&Vec<f64>) -> bool| {
            let v: Vec<f64> = rows.iter().filter(f).map(|r| r[3]).collect();
            v.iter().sum::<f64>() / f64::from(u32::try_from(v.len()).unwrap())
        };
        assert!(
            mean(&|r| in_box(r)) > mean(&|r| !in_box(r)) + 2.0,
            "cluster has high values"
        );
    }

    #[test]
    fn constant_has_zero_variance() {
        assert_eq!(distinct(&column("constant", 3)), 1);
    }

    #[test]
    fn sentinels_appear_every_fifth_value() {
        let v = column("with_sentinels", 3);
        let is_sentinel = |x: f64| (x + 999.0).abs() < 1e-9;
        assert_eq!(v.iter().filter(|&&x| is_sentinel(x)).count(), 8);
        assert!(
            v.iter().filter(|&&x| !is_sentinel(x)).all(|&x| x > -100.0),
            "no accidental sentinels"
        );
    }

    #[test]
    fn gaussian_data_sit_on_distinct_node_centres() {
        let rows = suite("gaussian_on_grid").rows().rows;
        assert_eq!(rows.len(), 12);
        let on_centre = |v: f64| (0.5..16.0).contains(&v) && (v - 0.5).fract() == 0.0;
        assert!(
            rows.iter()
                .all(|r| on_centre(r[0]) && on_centre(r[1]) && r[2].to_bits() == 0.5_f64.to_bits())
        );
        let mut cells: Vec<(u64, u64)> = rows
            .iter()
            .map(|r| (r[0].to_bits(), r[1].to_bits()))
            .collect();
        cells.sort_unstable();
        cells.dedup();
        assert_eq!(cells.len(), 12, "distinct nodes");
        assert!(
            rows.iter().all(|r| r[3].abs() < 4.0),
            "plausible normal scores"
        );
    }

    /// Every row sits on a distinct node centre of the 16 x 16 grid.
    fn on_distinct_centres(rows: &[Vec<f64>]) -> bool {
        let on_centre = |v: f64| (0.5..16.0).contains(&v) && (v - 0.5).fract() == 0.0;
        let mut cells: Vec<(u64, u64)> = rows
            .iter()
            .map(|r| (r[0].to_bits(), r[1].to_bits()))
            .collect();
        cells.sort_unstable();
        cells.dedup();
        cells.len() == rows.len()
            && rows
                .iter()
                .all(|r| on_centre(r[0]) && on_centre(r[1]) && r[2].to_bits() == 0.5_f64.to_bits())
    }

    #[test]
    fn reference_weights_fall_as_values_rise() {
        let mut rows = suite("skewed_reference").rows().rows;
        assert_eq!(rows.len(), 60);
        assert_eq!(distinct(&column("skewed_reference", 0)), 60, "no ties");
        rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert!(rows.iter().all(|r| r[0] > 0.0 && r[1] > 0.0));
        assert!(rows.windows(2).all(|w| w[1][1] <= w[0][1]), "W falls");
    }

    #[test]
    fn skewed_data_are_reference_values_on_nodes() {
        let rows = suite("skewed_on_grid").rows().rows;
        assert_eq!(rows.len(), 25);
        assert!(on_distinct_centres(&rows));
        let reference = column("skewed_reference", 0);
        assert!(rows.iter().all(|r| reference.contains(&r[3])));
        assert_eq!(distinct(&column("skewed_on_grid", 3)), 25);
    }

    #[test]
    fn secondary_grids_are_whole_and_untied() {
        let values = column("secondary_by_realization", 0);
        assert_eq!(values.len(), 100 * 256);
        for grid in values.chunks_exact(256) {
            assert_eq!(distinct(grid), 256, "no ties within a grid");
        }
        assert_ne!(values[..256], values[256..512], "grids differ");
    }

    #[test]
    fn ties_are_at_both_ends_and_inside() {
        let rows = suite("ties_on_grid").rows().rows;
        assert_eq!(rows.len(), 36);
        assert!(on_distinct_centres(&rows));
        let values = column("ties_on_grid", 3);
        for (v, n) in TIED_RUNS {
            let run = values.iter().filter(|x| x.to_bits() == v.to_bits());
            assert_eq!(run.count(), n, "the run at {v}");
        }
        assert_eq!(distinct(&values), 24, "the others are distinct");
        let (low, high) = (TIED_RUNS[0].0, TIED_RUNS[2].0);
        assert!(values.iter().all(|&v| (low..=high).contains(&v)));
        let weights = column("ties_on_grid", 4);
        for (v, w) in values.iter().zip(&weights) {
            let expected = rounded(1.5 / (0.5 + v), 4);
            assert_eq!(w.to_bits(), expected.to_bits(), "W is a function of V");
        }
    }

    #[test]
    fn mean_on_grid_hits_the_tied_values() {
        let means = column("mean_on_grid", 0);
        assert_eq!(means.len(), 256);
        let values = column("ties_on_grid", 3);
        let (low, high) = (TIED_RUNS[0].0, TIED_RUNS[2].0);
        assert!(
            means.iter().all(|&m| (low..=high).contains(&m)),
            "in the table"
        );
        for (v, _) in TIED_RUNS {
            let at = means.iter().filter(|m| m.to_bits() == v.to_bits()).count();
            assert!(at >= 10, "{at} nodes at the tied {v}");
        }
        let untied = means
            .iter()
            .filter(|m| {
                values.contains(m) && !TIED_RUNS.iter().any(|r| r.0.to_bits() == m.to_bits())
            })
            .count();
        assert!(untied >= 15, "{untied} nodes at an untied value");
    }

    #[test]
    fn spike_is_thirty_percent_and_inside() {
        let rows = suite("spike_on_grid").rows().rows;
        assert_eq!(rows.len(), 40);
        assert!(on_distinct_centres(&rows));
        let values = column("spike_on_grid", 3);
        let tied = values.iter().filter(|v| v.to_bits() == SPIKE.to_bits());
        assert_eq!(tied.count(), 12);
        assert_eq!(distinct(&values), 29, "the others are distinct");
        let below = values.iter().filter(|&&v| v < SPIKE).count();
        assert!((5..=23).contains(&below), "{below} below the spike");
    }
}
