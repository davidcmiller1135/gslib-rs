//! Kriging and `sgsim` timings at realistic sizes (`docs/spec/decisions.md`,
//! F-034): sequential, through the public API, best of several runs.
//!
//! ```sh
//! cargo run --release -p gslib_rs --example kriging_bench --no-default-features
//! ```
//!
//! Workloads (synthetic data from a fixed LCG, so every run is identical):
//! - W1: ordinary kriging of 2 000 2-D data on a 100 × 100 grid, ndmax 24;
//! - W2: kriging with the full 2-D quadratic trend, ndmax 32 (38 equations);
//! - W3: 3-D ordinary kriging of 5 000 data on 50 × 50 × 10, ndmax 48;
//! - W4: `sgsim` on 100 × 100, 50 data, ndmax 8, nodmax 16, 5 realizations.
//!
//! Times include the search and covariance evaluation, not only the solves.

use std::error::Error;
use std::io::Write as _;
use std::time::Instant;

use gslib_rs::geometry::{Angles, Point3, Ranges};
use gslib_rs::kriging::kt3d::{Estimation, estimate_grid};
use gslib_rs::kriging::{
    Drift, DriftBasis, DriftDataRule, DriftFrame, DriftTerm, Estimator, Kriging, Policies, Support,
};
use gslib_rs::model::{CovarianceModel, Kind, Structure, VariogramModel};
use gslib_rs::random::{Seed, open_uniforms};
use gslib_rs::sample::Sample;
use gslib_rs::search::{
    DataSearch, OnTooFewData, SearchEllipsoid, SearchOrder, SuperBlock, TableExtent,
};
use gslib_rs::simulation::{
    Axis, GaussianConditioning, GaussianConfig, GaussianKriging, GaussianPolicies, GaussianSearch,
    GaussianSimulation, Grid,
};

type Res<T> = Result<T, Box<dyn Error>>;

/// Uniform values in [0, 1) from a 64-bit LCG (24-bit resolution).
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top = u32::try_from(state >> 40).unwrap_or(0);
        f64::from(top) / f64::from(1_u32 << 24)
    }
}

/// `n` scattered data in a `side × side × depth` box with a smooth field.
fn data(count: usize, side: f64, depth: f64, seed: u64) -> Res<Vec<Sample>> {
    let mut next = lcg(seed);
    (0..count)
        .map(|_| {
            let (x, y, z) = (next() * side, next() * side, next() * depth);
            let field = 0.01f64.mul_add(z, (x / 20.0).sin() + (y / 25.0).cos());
            let v = 0.2f64.mul_add(next() - 0.5, field);
            Ok(Sample::new(Point3::new(x, y, z), v)?)
        })
        .collect()
}

const fn axis(count: usize, spacing: f64) -> Axis {
    Axis {
        count,
        first_center: spacing / 2.0,
        spacing,
    }
}

fn model(range: f64, vertical: f64) -> Res<VariogramModel> {
    let angles = Angles {
        azimuth: 0.0,
        dip: 0.0,
        plunge: 0.0,
    };
    let ranges = Ranges {
        major: range,
        minor: range,
        vertical,
    };
    let s = Structure::new(Kind::Spherical, 0.9, angles, ranges)?;
    Ok(VariogramModel::new(0.1, vec![s])?)
}

/// The best of `reps` timed runs (after one warm-up), printed.
fn time<T>(name: &str, reps: usize, f: impl Fn() -> Res<T>) -> Res<f64> {
    std::hint::black_box(f()?);
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let start = Instant::now();
        std::hint::black_box(f()?);
        best = best.min(start.elapsed().as_secs_f64());
    }
    writeln!(std::io::stdout().lock(), "{name:48} {best:8.3} s")?;
    Ok(best)
}

fn main() -> Res<()> {
    let m2 = model(30.0, 30.0)?;
    let d2 = data(2000, 100.0, 0.0, 1)?;
    let idx2 = SuperBlock::new(&d2);
    let g2 = Grid::new(axis(100, 1.0), axis(100, 1.0), axis(1, 1.0))?;

    let s24 = DataSearch::new(SearchEllipsoid::isotropic(15.0)?, 4, 24)?;
    let ok = Kriging::new(
        Estimator::ordinary(m2.clone()),
        Support::Point,
        Policies::default(),
    )?;
    let w1 = Estimation {
        kriging: &ok,
        search: &s24,
        on_too_few: OnTooFewData::Unestimated,
    };
    time("W1 OK 100x100, ndmax 24 (n = 25)", 3, || {
        Ok(estimate_grid(w1, &idx2, &g2)?)
    })?;

    let quadratic = Drift::new(
        DriftBasis::new(&[
            DriftTerm::X,
            DriftTerm::Y,
            DriftTerm::Xx,
            DriftTerm::Yy,
            DriftTerm::Xy,
        ]),
        DriftFrame::Centred,
        DriftDataRule::Solve,
    )?;
    let kt = Kriging::new(
        Estimator::Ordinary {
            model: m2,
            drift: quadratic,
        },
        Support::Point,
        Policies::default(),
    )?;
    let s32 = DataSearch::new(SearchEllipsoid::isotropic(20.0)?, 8, 32)?;
    let w2 = Estimation {
        kriging: &kt,
        search: &s32,
        on_too_few: OnTooFewData::Unestimated,
    };
    time("W2 KT quadratic 100x100, ndmax 32 (n = 38)", 3, || {
        Ok(estimate_grid(w2, &idx2, &g2)?)
    })?;

    w3()?;
    w4(&g2)?;
    Ok(())
}

fn w3() -> Res<()> {
    let d3 = data(5000, 100.0, 20.0, 2)?;
    let idx3 = SuperBlock::new(&d3);
    let g3 = Grid::new(axis(50, 2.0), axis(50, 2.0), axis(10, 2.0))?;
    let e3 = SearchEllipsoid::new(
        Angles {
            azimuth: 0.0,
            dip: 0.0,
            plunge: 0.0,
        },
        Ranges {
            major: 20.0,
            minor: 20.0,
            vertical: 6.0,
        },
    )?;
    let s48 = DataSearch::new(e3, 4, 48)?;
    let ok3 = Kriging::new(
        Estimator::ordinary(model(30.0, 6.0)?),
        Support::Point,
        Policies::default(),
    )?;
    let w3 = Estimation {
        kriging: &ok3,
        search: &s48,
        on_too_few: OnTooFewData::Unestimated,
    };
    time("W3 OK 3-D 50x50x10, ndmax 48 (n = 49)", 2, || {
        Ok(estimate_grid(w3, &idx3, &g3)?)
    })?;

    Ok(())
}

fn w4(g2: &Grid) -> Res<()> {
    let cov = CovarianceModel::try_from(model(20.0, 20.0)?)?;
    let ds: Vec<Sample> = data(50, 100.0, 0.0, 3)?
        .into_iter()
        .map(|s| Sample::new(s.location(), s.value() - 2.0))
        .collect::<Result<_, _>>()?;
    let es = SearchEllipsoid::isotropic(25.0)?;
    let searches = GaussianSearch {
        conditioning: GaussianConditioning::Search(DataSearch::new(es, 0, 8)?),
        nodes: es,
        max_nodes: 16,
        node_octants: None,
        extent: TableExtent::Gslib { max: [71, 71, 1] },
        multiple_grid: None,
        order: SearchOrder::Total,
    };
    let config = GaussianConfig::new(cov, GaussianKriging::Simple, GaussianPolicies::default());
    // Setup (node search, covariance table) is timed, as before.
    time("W4 sgsim 100x100, 5 realizations (n <= 24)", 2, || {
        let simulation = GaussianSimulation::new(&config, &ds, g2, &searches)?;
        (0..5_u64)
            .map(|k| {
                let mut stream = Seed(7).realization(k);
                Ok(simulation.realization(usize::try_from(k)?, &mut open_uniforms(&mut stream))?)
            })
            .collect::<Res<Vec<_>>>()
    })?;
    Ok(())
}
