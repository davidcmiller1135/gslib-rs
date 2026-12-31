# Changelog

Changes that affect users of the `gslib-rs` command line or the `gslib_rs`
library. Nothing has been released yet. This file begins with the `sisim`
command line; earlier work is described in `docs/ROADMAP.md`.

## Unreleased

### `gslib-rs sgsim`

- **Every option of GSLIB `sgsim`** (`docs/spec/sgsim.md` step 8, D-095,
  D-098):
  - kriging: `--kriging simple|ordinary`, a locally varying mean
    (`--local-mean`, `--local-mean-col`, `--local-mean-units
    data|normal-scores`), an external drift (`--drift`, `--drift-col`,
    `--data-drift-col`) or collocated cokriging (`--secondary`,
    `--secondary-col`, `--correlation`, `--varred`, one grid or one per
    realization);
  - the transform: declustering weights (`--weight-col`), a reference
    distribution (`--reference`, `--reference-value-col`,
    `--reference-weight-col`), the tails (`--lower-tail linear|power:W`,
    `--upper-tail linear|power:W|hyperbolic:W` towards `--zmin`/`--zmax`),
    `--write-table FILE`, or `--no-transform` to simulate normal scores;
  - `--multiple-grid N`, `--unest` (default −99) and `--gslib-compat`,
    which selects GSLIB's behaviour wherever gslib-rs differs on purpose;
  - `--data` is optional: without it the simulation is unconditional;
  - under ordinary kriging or an external drift, each realization's count
    of nodes GSLIB's rules solved another way is printed on standard
    output.
- **The normal-score transform is now GSLIB `sgsim`'s** (D-092): one table
  row per datum, a run of tied data spanning its scores, in place of
  `nscore`'s. Existing invocations keep their flags and output columns,
  but a given seed gives different values. A run on a single datum with
  the transform now fails, as GSLIB's does; give `--no-transform` or
  `--reference`.
- Values in the grid files, the data's drift column and a reference
  distribution pass the same missing-value guard and `--tmin`/`--tmax` as
  the data's values; a missing grid value is an error naming the node.
- **It runs on the new Gaussian kernel** (`docs/spec/sgsim.md` steps 1–2)
  and keeps every flag, but a given seed gives different realizations
  than before:
  - the random path and each node's deviate come from one uniform each,
    in a fixed order (D-084), instead of a shuffle and a normal draw that
    took a variable number of draws;
  - covariances between nodes come from a lookup table, which can change
    the last bits of a kriging weight.
- **A datum within L1 0.0001 of a node now fixes that node** (GSLIB's
  rule, D-085; it was within 1e-10). Two such data on one node are an
  error naming both; they were taken silently, the later winning.
- An error during a realization names the realization and the node.

### `gslib-rs sisim`

- **The full form** (GSLIB `sisim`, `sisim_gs` and `sisim_lm`;
  `docs/spec/sisim.md`, D-077). It takes several thresholds with a cdf
  (`--thresholds`, `--cdf` or `--cdf-from-data`) or categories with a pdf
  (`--categories`, `--pdf`), and a model per threshold (`--indicator-model`)
  or median IK (`--median-ik`). It also takes `--kriging simple|ordinary`,
  point soft data with or without Markov–Bayes (`--soft`), gridded
  secondary data with a `bicalib` table (`--secondary`, `--calibration`),
  prior means (`--prior-means`), the tails (`--zmin`, `--zmax`,
  `--lower-tail`, `--middle`, `--upper-tail`, `--table`) and
  `--multiple-grid`. It writes the simulated values as `sim_i`, with
  `--unest` (default −99) at an unestimated node. `--gslib-compat` selects
  GSLIB's behaviour wherever gslib-rs differs on purpose.
- **`sisim --threshold T` keeps its flags and its `ind_i` output**, but it
  now runs on the indicator kernel, so a given seed gives different
  realizations than before:
  - a value equal to the threshold counts as below it (`z ≤ t`, as in
    GSLIB; it was `z < t`), both in the data's indicators and in the
    proportion of data used as the threshold's probability;
  - the random path and the draws come from the new kernel;
  - `--per-octant` limits only the data search: GSLIB `sisim`'s search of
    simulated nodes has no octants;
  - a model with a Gaussian structure is refused, as GSLIB `sisim` refuses
    it (D-072).
- A failure names the realization it happened in.
- The two forms cannot be mixed: `--threshold` with any full-form flag is a
  usage error that names the flag.

### Library

- `Error::InRealization { realization, source }`: an error in one
  realization of a batch, its cause kept.
- `io::parse_calibration` and `io::read_calibration` read `bicalib`'s
  calibration table as `sisim_gs` does.
- `simulation::GaussianSimulation` (`docs/spec/sgsim.md` step 1): sequential
  Gaussian simulation with simple kriging on the covariance table, planned
  and passed as `IndicatorSimulation` is, bit for bit the same for any
  thread count (`parallel::gaussian_realization`). It draws its path and
  one `Open01` uniform per simulated node from a caller's source, and its
  values are `Φ⁻¹(u)` deviates. With the data search, a datum within L1
  `0.0001` of a node fixes that node (D-085). Singular systems, negative
  variances beyond rounding, too few data and two data at one node are
  errors by default; `GaussianPolicies::gslib()` selects GSLIB's
  behaviour for each. `random::open_uniforms` draws the uniforms it takes
  from a realization's stream.
- `sgsim`'s exact-stream mode, part 1 (`docs/spec/sgsim.md` step 10,
  D-100):
  - `transform::NormalArithmetic { Exact, Gslib }`. Under `Gslib`, GSLIB's
    `gauinv` and `gcum` replace Φ⁻¹ and Φ, and the back-transform is
    `backtr`'s, unfused;
  - `ScoreTransform::with_arithmetic` and `NormalScoreTable::arithmetic`;
  - `GaussianConfig::with_arithmetic` and `arithmetic`. A transform in
    another arithmetic than the deviates is an error;
  - `GaussianSimulation::gslib_stream`, which runs realizations in order
    from one ACORN stream (`GslibRealizations`);
  - `simulation::NothingFoundVariance`: GSLIB's N(`gmean`, 1) for a node
    with nothing found, whatever the sill. `GaussianPolicies::gslib()`
    selects it, and so does `gslib-rs sgsim --gslib-compat`.
- `sort::gslib_sortem` (`docs/spec/sgsim.md` step 11, D-101): the order
  in which GSLIB's `sortem` quicksort leaves its keys, equal keys
  included, for the exact-stream mode. A NaN key is an error.
- `sgsim`'s exact-stream mode, part 2a (`docs/spec/sgsim.md` step 12a,
  D-102): GSLIB's search orders.
  - `search::SearchOrder { Total, Gslib { super_blocks } }`, chosen by
    `GaussianSearch::order`. `Total` is today's behaviour. `Gslib` ranks
    the spiral (`NodeSearch::gslib`) and the data search
    (`search::GslibSuperBlock`, `DataSearch::select_gslib`) as GSLIB
    does, in its arithmetic, `picksup`'s missed blocks included;
    `search::GSLIB_SUPER_BLOCKS` holds the stock counts.
  - Under `NormalArithmetic::Gslib`, the transform's tied rows take
    GSLIB's order. `Collocated::with_arithmetic` scores the secondary as
    GSLIB does, each node its own score; `GaussianSimulation::new`
    refuses a secondary in another arithmetic than the deviates.
  - The random path's equal draws take `sortem`'s order.
  - Under `SearchOrder::Gslib`, `OnTwoDataAtNode::KeepLast` keeps the
    later datum in GSLIB's super-block order, as GSLIB does.
- **Breaking:**
  - `GaussianSearch` gains `order`; a struct literal must name it.
  - `random::gslib_path`, `random::gslib_path_with`,
    `GaussianSimulation::path` and `IndicatorSimulation::path` return
    `Result`: a NaN draw is an error.
- **Fixed:** `ScoreTransform` takes `−0` and `+0` as one tied value.
  Under `TieScore::Midpoint` both used to take the first row's score, not
  the run's.
- **Breaking:** `GaussianPolicies` gains `nothing_found_variance`; a
  struct literal must name it or use `..`.
- `ScoreTransform` now totals the weights in input order, as GSLIB does.
  The total used to be taken after sorting; the two differ by rounding
  only.
- `simulation::GaussianKriging::Collocated` (`docs/spec/sgsim.md` step 7,
  D-091): collocated cokriging with a secondary variable (`Collocated`:
  one or more grids, the correlation and `varred`). Each grid becomes
  normal scores by rank; one grid serves every realization, or
  realization k takes grid k (`Collocated::grid_for`). A node with no
  neighbours is drawn from the one-equation collocated system.
  `GaussianPolicies` gains `too_few_grids` and `collocated_nothing_found`,
  which select GSLIB's reuse of the last grid and its draw ignoring the
  secondary.
- **Breaking:** `GaussianSimulation::realization`, `realization_with` and
  `parallel::gaussian_realization` take the realization's index (from 0),
  which picks the secondary grid under collocated cokriging.
- `simulation::GaussianKriging::ExternalDrift` (`docs/spec/sgsim.md`
  step 6, D-089, D-090): kriging with an external drift
  (`ExternalDrift`: the grid's drift and, optionally, the data's). Where
  the neighbours' drift is flat the node is solved by ordinary kriging,
  as GSLIB, and `GaussianReport::without_drift` counts those nodes and
  those with no neighbours. The variance includes both Lagrange
  multipliers; `GaussianPolicies::drift_variance` selects GSLIB's, which
  omits them. `GaussianPolicies` gains that field and `GaussianReport`
  the count.
- `simulation::GaussianKriging::LocalMean` (`docs/spec/sgsim.md` step 5,
  D-088): simple kriging of the residuals from a locally varying mean
  (`LocalMean`), given in the data's units (scored with the data, as
  GSLIB) or in normal scores (`LocalMeanUnits`). A searched datum outside
  the grid is an error; `GaussianPolicies::outside_grid` selects GSLIB's
  edge cell.
- `simulation::GaussianTransform` and `GaussianConfig::with_transform`:
  with a transform, `GaussianSimulation` scores the data and
  back-transforms every realization. `GaussianKriging` is no longer
  `Copy`, and `GaussianConfig::kriging` returns a reference.
- `simulation::GaussianKriging::Ordinary` (`docs/spec/sgsim.md` step 4,
  D-087): ordinary kriging in `GaussianSimulation`, with GSLIB's rule that
  a node with fewer than `GSLIB_ORDINARY_MIN_NEIGHBOURS` (4) data and
  nodes is solved by simple kriging. `GaussianRealization` gains a
  `report` (`GaussianReport`) counting those nodes.
- `transform::ScoreTransform` (`docs/spec/sgsim.md` step 3, D-092): GSLIB
  `sgsim`'s normal-score transform, one table row per reference value, so
  a run of tied data keeps its spike through the back-transform. Tied data
  are scored at the run's midpoint; `ScorePolicies::gslib()` selects
  GSLIB's scores, drops rows with weight ≤ 0 and maps values outside the
  table to the nearest end, which are errors by default.
- `transform::Tail::{Power, Hyperbolic}`: GSLIB's tail options 2 and 4 for
  `BackTransform`. `NormalScoreTable::from_pairs` now accepts repeated
  values (a table with tied rows), as GSLIB's `backtr` does.
  `BackTransform::new` now rejects a tail whose end score has probability
  0 or 1 in `f64`, where the linear tail returned NaN.
- `transform::gslib_gcum`: GSLIB's normal CDF approximation, reproduced
  for the exact-stream mode.
- **Removed:** `simulation::{sgsim, sisim, DataConditioning, Searches}`
  (D-095). Use `GaussianSimulation` and `IndicatorSimulation`, whose
  searches are `GaussianSearch` and `IndicatorSearch`.
