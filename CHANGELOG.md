# Changelog

Changes that affect users of the `gslib-rs` command line or the `gslib_rs`
library. Nothing has been released yet. This file begins with the `sisim`
command line; earlier work is described in `docs/ROADMAP.md`.

## Unreleased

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
  behaviour for each. `simulation::sgsim` is unchanged until step 2
  replaces it.
