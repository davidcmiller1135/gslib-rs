# gslib-rs

A Rust port of [GSLIB](http://www.gslib.com/), the Geostatistical Software
Library: variograms, kriging, and stochastic simulation. It is a library
(`gslib_rs`) plus a command-line tool (`gslib-rs`).

> **Status: early.** The core is built and tested, but it covers only part of
> what GSLIB does and has not yet been checked against the Fortran.
> [`docs/ROADMAP.md`](docs/ROADMAP.md) compares it with GSLIB program by program.

## What works

- **Variogram models:** nugget plus nested spherical, exponential, Gaussian,
  power and hole-effect structures, with GSLIB three-angle anisotropy.
- **Experimental variograms (GSLIB `gamv`):** GSLIB's lag classes and
  direction windows, all of gamv's variogram types, cross variograms and
  indicator variograms. `--gslib-compat` selects GSLIB's legacy behaviour
  (`docs/spec/gamv.md`).
- **Kriging:** simple, ordinary (also with the power model) and simple
  cokriging, each returning the kriging variance.
- **Search neighbourhood:** GSLIB's anisotropic search ellipsoid with `ndmin`/`ndmax` and octants (the CLI exposes the nearest `--max-samples` within `--radius`).
- **Transforms:** normal scores (weighted, ties handled) and back-transform
  with GSLIB tail options.
- **Simulation:** sequential Gaussian (SGS), sequential indicator (SIS) and
  simulated annealing (SASIM). Each takes an explicit, seedable random number
  generator.
- **GSLIB file I/O:** tolerant of blank lines, grid headers and Fortran `D`
  exponents; parse errors report line numbers.
- **Plots (PNG/SVG):** variogram, scatter, histogram and pixel map. These sit
  behind the default `plot` feature.

## Command line

```sh
cargo build --release

# Experimental variograms (columns default to x y z value = 1 2 3 4):
# 10 lags of 10, north and east (azimuth, tolerance, bandwidth, dip,
# tolerance, bandwidth), plotted against a model: nugget 0.1 + spherical
# (sill 0.9, range 40). Add --format gamv for GSLIB's output layout.
gslib-rs variogram -i data.dat --nlag 10 --xlag 10 \
    --dir 0,22.5,25,0,22.5,25 --dir 90,22.5,25,0,22.5,25 \
    -o vario.csv --plot vario.png --nugget 0.1 --structure sph:0.9:40

# Ordinary kriging at target locations, with an anisotropic model
# (major range 40 at azimuth 45, minor 20, vertical 5).
gslib-rs krige points --data data.dat --targets targets.dat --out est.dat \
    --nugget 0.1 --structure sph:0.9:40:20:5:45:0:0 --max-samples 16

# Block kriging with a linear trend on a 50 x 50 grid (4 x 4 points per
# cell), then leave-one-out cross-validation of the same model.
gslib-rs krige grid --data data.dat --grid-x 50:0.5:1 --grid-y 50:0.5:1 \
    --block 4,4,1 --kind trend --drift x,y --out grid.dat \
    --nugget 0.1 --structure sph:0.9:40 --radius 30
gslib-rs krige cross-validate --data data.dat --out xval.dat \
    --nugget 0.1 --structure sph:0.9:40 --radius 30

# Sequential Gaussian simulation. Data are normal-scored and results
# back-transformed, so give the model in normal-score units (sill 1).
gslib-rs sgsim --data data.dat --grid-x 50:0.5:1 --grid-y 50:0.5:1 \
    --nsim 10 --seed 69069 --max-nodes 12 \
    --out-prefix sgs --structure exp:1:50

# Sequential indicator simulation at one threshold: writes indicators.
gslib-rs sisim --data data.dat --grid-x 50:0.5:1 --grid-y 50:0.5:1 --threshold 2.5 \
    --out-prefix sis --structure sph:0.25:30

# ... or at several thresholds, a model each: writes simulated values.
gslib-rs sisim --data data.dat --grid-x 50:0.5:1 --grid-y 50:0.5:1 \
    --thresholds 1,2.5,4 --cdf 0.25,0.5,0.75 --zmin 0 --zmax 10 \
    --indicator-model 0.05/sph:0.15:30 --indicator-model 0.05/sph:0.2:40 \
    --indicator-model 0.05/exp:0.14:35 --upper-tail hyperbolic:1.5 \
    --nsim 10 --out-prefix sis
```

`--structure` takes `TYPE:CC:A_HMAX[:A_HMIN:A_VERT[:AZIMUTH:DIP:PLUNGE]]`,
where `TYPE` is `sph`, `exp`, `gau` or `hol`, or takes `pow:CC:OMEGA`. These
are the same numbers as a GSLIB parameter file. `--grid-x`, `--grid-y` and
`--grid-z` take `N:MIN:SIZ`, GSLIB's `nx xmn xsiz` (y and z default to one
node); simulation output lists X, Y, Z and one value column per node, x
fastest. Run `gslib-rs <command> --help` for every option.

**Missing values.** No trimming is applied unless you ask for it, but a
command refuses data whose value column contains −999, −99 or a value of
magnitude 10²¹ or more, since GSLIB files use these as missing-value codes.
Give `--tmin`/`--tmax` to trim them (a value is kept if `tmin ≤ v < tmax`,
so `--tmin -998` drops −999), or `--no-trimming` if they are real data. NaN
and infinite values are errors unless `--nan missing` or
`--inf missing|clamp` says otherwise. Coordinates are never trimmed.

**Kriging.** `krige` has four modes, as GSLIB `kt3d`'s: `points`, `grid`
(x fastest; `--block NX,NY,NZ` for block kriging), `cross-validate` (each
datum without itself) and `jackknife` (the rows of `--jackknife FILE`, read
with the data's column flags); the last two write X, Y, Z, true, estimate,
variance and error, and print the mean error, mean absolute error and mean
squared error. `--kind simple|local-mean|ordinary|trend|external-drift`,
`--drift x,y,xx,…`, `--estimate-trend`, and for a local mean or external
drift `--secondary-column` plus `--secondary-grid FILE` (grid) or
`--targets-secondary-column` (points). Where gslib-rs and GSLIB differ on
purpose (docs/ROADMAP.md §2), `--gslib-compat` selects GSLIB's behaviour
throughout: its singular test, unestimated nodes, drift frame, local-mean
residuals, trend variance and cross-validation rule.

**Gaussian simulation.** `sgsim` transforms the data to normal scores with
GSLIB `sgsim`'s table (`--weight-col` for declustering weights, or
`--reference FILE` for a reference distribution; `--write-table` writes
it), simulates, and back-transforms with the tails (`--zmin`, `--zmax`,
`--lower-tail linear|power:W`, `--upper-tail linear|power:W|hyperbolic:W`;
without a bound, values are clamped to the table's ends); `--no-transform`
simulates normal scores. `--kriging simple|ordinary`, or a grid file with
one row per node, x fastest: `--local-mean` (`--local-mean-units
data|normal-scores`), `--drift` (`--data-drift-col` for the data's own) or
`--secondary` with `--correlation` and `--varred` (one grid, or one per
realization). Under ordinary kriging or an external drift it prints, per
realization, how many nodes GSLIB's rules solved another way. Leave out
`--data` to simulate unconditionally. `--multiple-grid N`, `--unest` and
`--gslib-compat` as for `sisim`.

**Indicator simulation.** `sisim` has two forms, which cannot be mixed.
`--threshold T` simulates one threshold, its probability the proportion of
data at or below `T`, and writes `ind_i` (1 at or below `T`). The full form
(GSLIB `sisim`, `sisim_gs` and `sisim_lm`) takes `--thresholds` with `--cdf`
or `--cdf-from-data`, or `--categories` with `--pdf`; `--indicator-model`
per threshold (else `--nugget`/`--structure` for all) or `--median-ik
CUTOFF`; `--kriging simple|ordinary`; point soft data (`--soft`,
`--soft-cols`, `--markov-bayes`), gridded secondary data (`--secondary`,
`--calibration`, a `bicalib` table) or prior means (`--prior-means`); the
tails (`--zmin`, `--zmax`, `--lower-tail`, `--middle`, `--upper-tail` as
`linear`, `power:W`, `tabulated` with `--table`, or `hyperbolic:W`); and
`--multiple-grid N`. It writes `sim_i`, with `--unest` (default −99) at an
unestimated node. `--gslib-compat` selects GSLIB's behaviour where gslib-rs
differs on purpose (docs/ROADMAP.md §2).

**Search.** `--min-samples`/`--max-samples` (GSLIB `ndmin`/`ndmax`),
`--per-octant`, and an anisotropic ellipsoid from `--radius`,
`--radius-minor`, `--radius-vertical` and `--search-angles AZ:DIP:PLUNGE`.
`krige … --on-too-few unestimated` writes `--unest` (default −999) where a
target has too few data, as `kt3d` does. `sgsim`/`sisim` take
`--max-nodes`, `--assign-data` (GSLIB's two-part search, with
`--on-shared-node` and `--outside-grid`) and `--node-table gslib` for
GSLIB's node-table limits. As in GSLIB, `sisim`'s node search has no
octants: there `--per-octant` limits only the data.

**Seeds.** `--seed` is a master seed: realization i draws from its own
stream (ChaCha8, stream i), so it is the same whatever `--nsim` is and in
whatever order realizations run.

**Threads.** `krige`, `sgsim` and `sisim` use every core (the
simulations run realizations in parallel); set `RAYON_NUM_THREADS` to limit
them.
Results are identical for any number of threads.

## Library

```rust
use gslib_rs::geometry::Point3;
use gslib_rs::kriging::ordinary_kriging;
use gslib_rs::model::{Kind, Structure, VariogramModel};
use gslib_rs::sample::Sample;

let model = VariogramModel::new(0.1, vec![Structure::isotropic(Kind::Spherical, 0.9, 10.0)?])?;
let data = [
    Sample::new(Point3::new(0.0, 0.0, 0.0), 1.0)?,
    Sample::new(Point3::new(4.0, 0.0, 0.0), 3.0)?,
];
let estimate = ordinary_kriging(&data, Point3::new(2.0, 0.0, 0.0), &model)?;
println!("{} ± {}", estimate.value, estimate.variance.sqrt());
```

## Engineering standards

This project is deliberately stricter than most Rust code:

- **Lints:** every clippy group is denied (`all`, `pedantic`, `nursery`,
  `cargo`), plus restriction lints:
  - library code cannot `unwrap`, `expect`, `panic`, or index with `[]`;
  - there are no `as` casts outside [`num.rs`](gslib_rs/src/num.rs);
  - every exception is an `#[expect(lint, reason = "…")]`.

  There are currently two exceptions in the whole codebase.
- **Errors:** library functions return `Result` and never panic on bad input.
- **Toolchain:** pinned in `rust-toolchain.toml` (so new lints arrive only
  deliberately). The MSRV is 1.89, checked locally (`CONTRIBUTING.md`).
- **Supply chain:** `cargo deny` checks advisories, licences, duplicate crate
  versions and crate sources.
- **Tests:** unit, property-based (`proptest`) and end-to-end CLI tests.

Before pushing, run:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
```

## License

MIT. See [LICENSE](LICENSE).

The GSLIB 2.0 source is vendored unmodified in
[`vendor/gslib-2.0/`](vendor/gslib-2.0/README.md) as the parity reference.
Parts of gslib-rs are derived from it; its 1996 Stanford copyright notice is
reproduced in [NOTICE](NOTICE).
