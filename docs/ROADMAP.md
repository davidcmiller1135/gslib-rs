# Roadmap

Goal, in order:

1. **Parity:** everything GSLIB (2nd edition, Deutsch & Journel 1998) can do,
   gslib-rs can do, validated against the Fortran.
2. **Foundations:** clean architecture (hexagonal, DDD vocabulary, functional
   core / imperative shell, test-first) so parity work doesn't calcify.
3. **Extension:** beyond what GSLIB offers.

Status key: ✅ done · 🟡 partial · ⬜ missing.

## 1. Program parity

### Data, transforms, utilities

| GSLIB | Status | gslib-rs | Missing for parity |
|---|---|---|---|
| file format | 🟡 | `io::parse_gslib` / `format_gslib`; trimming and non-finite policies on extraction (`io::Extraction`); missing results written with a code (`io::MissingCode`) | CLI trimming flags and sentinel guard; Fortran fixed-format output |
| `.par` files | ⬜ | (CLI flags) | read GSLIB parameter files so existing workflows run unchanged |
| `nscore` | 🟡 | `transform::normal_scores`; parity fixtures (F-007), with trimming (F-011) | reference distribution option; rank output (negative column); random despiking as a legacy policy; writing the transformation table; CLI subcommand |
| `backtr` | 🟡 | `transform::BackTransform` with GSLIB's tail options 1, 2 and 4 (D-092; the power and hyperbolic tails checked against `BACKTR.FOR`'s formulas) and tables with tied rows; parity fixtures (F-007, linear tails) | CLI subcommand; fixtures with power and hyperbolic tails |
| `declus` | ⬜ | | cell declustering with cell-size scan and origin offsets |
| `trans` | ⬜ | | histogram identification with control on how far data may move |
| `rotcoord` | ✅ | `geometry::Rotation2` | CLI subcommand |
| `addcoord` | ⬜ | | add grid coordinates to a gridded file (`simulation::Grid::nodes` does the maths) |
| `draw` | ⬜ | | draw a random sample from a distribution |
| `histsmth`, `scatsmth` | ⬜ | | smoothed (annealed) univariate/bivariate distributions |
| `bicalib` | ⬜ | | calibration of secondary data for Markov–Bayes |
| `postik`, `postsim` | ⬜ | | post-processing of IK/simulation results (E-type, quantiles, probabilities) |

### Variograms

| GSLIB | Status | gslib-rs | Missing for parity |
|---|---|---|---|
| `cova3` / `setrot` | ✅ | `model::VariogramModel`, `geometry::Anisotropy` | all five structure types and three-angle anisotropy; tested against hand-derived values, not yet against Fortran |
| `gamv` | ✅ | `variogram::{gamv, Direction, CentredLags, indicator_continuous, indicator_categorical}`, CLI `variogram`; 17 parity fixtures (F-008, F-011, F-027) | a parallel `gamv`; flagged corrections (`docs/spec/gamv.md`) |
| `gam` | ⬜ | | variograms of gridded data along grid directions |
| `varmap` | ⬜ | | variogram maps |
| `vmodel` | 🟡 | `VariogramModel::gamma` | write model values along directions |
| `vargplt` | 🟡 | `plot::VariogramPlot` | multiple directions on one plot |

### Estimation

| GSLIB | Status | gslib-rs | Missing for parity |
|---|---|---|---|
| `kb2d` / `kt3d` | 🟡 | `kriging::{Kriging, simple_kriging, ordinary_kriging}`, `kriging::kt3d` drivers (points, grid, `cross_validate`, `jackknife`), block support, polynomial and external drift, locally varying mean, trend estimation, GSLIB's singular test; `krige points|grid|cross-validate|jackknife` with `--gslib-compat`; parity fixtures for every mode (F-015, F-030…F-035) | the undocumented IK-type distribution from the weights (negative `koption`; deferred to the `ik3d` spec, D-054); fixed-format output (`f9.3`, `f12.3`) with the `.par` adapter |
| search (`setsupr`/`srchsupr`) | 🟡 | `search::{DataSearch, SearchEllipsoid, BruteForce, SuperBlock, NodeSearch}`: anisotropic ellipsoid, `ndmin`/`ndmax`, octants, an exact super-block, `sgsim`'s node search; `kt3d` parity fixtures (F-015) and the two-part search (`assign_to_nodes`, `GaussianConditioning::AssignToNodes`, `IndicatorConditioning::AssignToNodes`) (`docs/spec/search.md` steps 1–5), with CLI flags | k-d tree (ROADMAP §5) |
| `cokb3d` | 🟡 | `kriging::simple_cokriging` | ordinary cokriging (both constraint forms); collocated cokriging; check the linear model of coregionalisation |
| `ik3d` | ⬜ | (single threshold via `sisim`'s kriging) | multiple thresholds; median IK; **order-relation corrections**; categorical variables; soft data |

### Simulation

| GSLIB | Status | gslib-rs | Missing for parity |
|---|---|---|---|
| `sgsim` | 🟡 | `simulation::GaussianSimulation` on a `Grid` with separate data and node searches (`search::NodeSearch`, GSLIB's covariance-ranked "spiral" table), `sgsim` CLI; statistical parity fixtures (F-018) and GSLIB's random stream reproduced bit for bit (F-017) | **covariance lookup table** for the kriging matrices (built: `simulation::CovarianceTable`, used by `sisim` from its step 4; `sgsim` to adopt it); multiple-grid refinement; assigning data to grid nodes; locally varying mean; collocated cokriging with a secondary variable Specified in `docs/spec/sgsim.md` (D-083 to D-103; 13 steps): steps 1–11 and 12a done, the kernel `simulation::GaussianSimulation` (simple and ordinary kriging, the locally varying mean, external drift and collocated cokriging with a secondary grid per realization on the covariance table and the plan/pass shape, OK with GSLIB's simple kriging below 4 neighbours and external drift with GSLIB's OK for flat drift, each counted in the realization's `GaussianReport`), with the CLI, the harness and the examples on it and the old `simulation::sgsim` removed, and GSLIB's transform (`transform::ScoreTransform`, power and hyperbolic tails), which the kernel takes as a `GaussianTransform`; the `sgsim` CLI exposes every option (kriging types and grids, the transform's reference, weights, tails and table, multiple grids, `--gslib-compat`) and prints the counts (step 8); statistical fixtures for OK, the two-part search, the local mean, external drift, collocated cokriging, the multiple grid, a weighted reference with power and hyperbolic tails, and a spike, with the defaults' invariants (step 9, F-046); the exact mode's stream and arithmetic (`GaussianSimulation::gslib_stream`, `NormalArithmetic::Gslib`), equal to GSLIB bit for bit on six fixtures without neighbours: ties, a reference, every tail and a local mean (step 10, F-047); `sort::gslib_sortem`, GSLIB's `sortem` order for equal keys (step 11, F-048); the exact mode's search orders, `SearchOrder::Gslib`, in GSLIB's arithmetic, matching the vendored routines (step 12a, F-049). The plan closes every item here and adds the exact-stream mode. |
| `sisim` | 🟡 | `simulation::IndicatorSimulation` (spec `docs/spec/sisim.md`, D-068…D-082): continuous and categorical, full and median IK, SK and OK, order relations, every `beyond` option, point soft data with or without Markov–Bayes, gridded secondary data (`sisim_gs`) and prior means (`sisim_lm`), the covariance table, plan and pass; 6 exact fixtures and 9 statistical ones (7 `sisim`, 1 each `sisim_gs`, `sisim_lm`); the `sisim` CLI, its old one-threshold form and the full form with `--gslib-compat` (step 10, D-077) | the exact-stream mode (opt-in); 3-D fixtures; fixed-format output (`.par` adapter, D5) |
| `sasim` | 🟡 | `simulation::sasim` | conditional-distribution objective; **incremental objective updates** (currently a full recompute per perturbation); variogram objectives in several directions; CLI subcommand |
| `anneal` | ⬜ | | post-processing of an existing realization by annealing |
| `lusim` | ⬜ | | LU (Cholesky) simulation for small grids |
| `gtsim` | ⬜ | | truncated Gaussian simulation |
| `pfsim` | ⬜ | | probability-field simulation |
| `ellipsim` | ⬜ | | Boolean simulation of ellipsoids |

### Plotting

| GSLIB | Status | gslib-rs | Missing for parity |
|---|---|---|---|
| `histplt` | 🟡 | `plot::HistogramPlot` | summary statistics on the plot; weights; log scale; CLI |
| `scatplt` | 🟡 | `plot::ScatterPlot` | statistics; log scales; CLI |
| `pixelplt` | 🟡 | `plot::PixelMap` | slices of 3-D grids; categorical palettes; colour bar; CLI |
| `probplt`, `qpplt`, `locmap`, `bivplt` | ⬜ | | |

### Suggested order

1. Trimming limits and missing values. Every GSLIB program assumes them.
2. Golden-file validation harness (§3). Do this before more algorithms.
3. Directional `gamv`, then variogram types.
4. Anisotropic and super-block search; covariance lookup table in `sgsim`.
5. `kt3d` completeness (block kriging, trend, cross-validation).
6. `declus`; `nscore`/`backtr` CLI, tails.
7. `ik3d` and multi-threshold `sisim` with order-relation corrections.
8. `.par` file adapter, so GSLIB users can switch over.
9. The remaining simulation and plotting programs.

## 2. Deliberate divergences from GSLIB

Rules (see `AGENTS.md`): explicit failure is the default, and GSLIB's silent
coercions become **opt-in legacy policies, off by default**. Each divergence
is documented at its definition and covered by tests. Descriptions of GSLIB
behaviour in this table are recalled from memory until checked off in §6.

| Topic | GSLIB | gslib-rs default | Legacy policy |
|---|---|---|---|
| Errors | stops, or writes a message and carries on | returns `Result`; never panics | (n/a) |
| Unsolvable kriging system | node written as `UNEST` when `ktsol` finds a pivot below an absolute `1e-11` (`KTSOL.FOR`; `KT3D.FOR` line 968) | `Error::SingularSystem` when rcond < n·ε (D-055) | `OnSingular::Unestimated` with `SingularTest::GslibPivot` (D-056, F-031) |
| Anisotropy ratio ≤ 0 | clamped to `EPSLON` | `Error::InvalidInput` | planned: clamp policy |
| Power model covariance | `PMX − γ` with a large `PMX` | `CovarianceModel` cannot be built from it | planned, if exact parity needs it |
| Ties in `nscore` | every datum perturbed by ACORN × 1e-6 (seed 69069), so ties break randomly (F-005) | tied values share one score | planned: random despiking with ACORN |
| Normal quantile | `gauinv`: rational approximation, error ≤ 1.501e-8 (F-007) | `erfc_inv`, ~1e-16 | `transform::gslib_gauinv`, for `sgsim`'s exact-stream mode: `NormalArithmetic::Gslib` (D-093, D-100) |
| Normal CDF (`backtr` tails) | `gcum`: polynomial approximation, error ≤ 7.458e-8, exactly 0 or 1 past \|x\| > 6 (F-007) | `libm::erfc`, ~1 ulp | `transform::gslib_gcum`, with `backtr`'s unfused interpolation, for `sgsim`'s exact-stream mode: `NormalArithmetic::Gslib` (D-093, D-100) |
| Back-transform tails | options 1 (linear), 2 (power), 4 (hyperbolic, upper only); no clamping option | the same three (`Tail::{Linear, Power, Hyperbolic}`, D-092), plus `Tail::Clamp` (an extension); a power ω ≤ 0 is an error (GSLIB's `sgsim` rejects only ω < 0, `backtr` nothing); a tail at an end score whose probability is 0 or 1 is an error, where GSLIB's `powint` returns the mean of the end value and the bound (with `gcum`, past \|6\|; with the exact Φ only a hand-written table gets there) | n/a |
| RNG | ACORN, global state, one stream across all realizations (F-016) | caller-supplied `rand::Rng`; by default ChaCha8, realization k on stream k of the master seed (D-036, D-037) | ACORN as a `rand` generator with GSLIB's seeding and warm-up, for exact-stream parity (D-038; `docs/spec/rng.md`) |
| Lag classes | centres at multiples of `xlag`, inclusive tolerance `xltol`, may overlap; `xltol ≤ 0` silently becomes `xlag/2` | `CentredLags` reproduces this (F-008); a non-positive tolerance is an error; equal-width `LagClasses` also available | n/a; `sasim` should move to grid lag vectors, as GSLIB's SASIM uses (D-042) |
| Zero-distance lag (`gamv`) | also pairs each datum with itself, diluting γ there towards 0 (F-008) | distinct coincident pairs only | none (GSLIB's value is recoverable via F-008's relations); D-017 |
| Super-block selection misses data (kt3d) | `picksup` tests 27 lattice points between blocks, so a thin rotated search ellipsoid can reach into a skipped block: data inside the ellipsoid are ignored (F-012, confirmed in F-015) | exact block bound, never skips an in-range datum (D-025) | none (a defect); `sgsim`'s exact-stream mode reproduces it (`search::GslibSuperBlock`, D-102) |
| Ordinary kriging with one datum (kt3d) | UNEST, since OK's unbiasedness counts as a drift term (`1 ≤ na ≤ mdt = 1`, F-014) | estimates with weight 1, variance 2γ(h) | `DriftDataRule::GslibUnestimated`, which skips every `1 ≤ na ≤ mdt` (D-056, F-031) |
| Locally varying mean (kt3d, `ktype = 2`) | every datum's residual uses the target's mean: `m(x₀) + Σ wᵢ(z(xᵢ) − m(x₀))` (`KT3D.FOR` lines 975–986) | each datum's own mean, from a data column (D-059) | `LocalMeanResiduals::GslibTargetMean` (F-032) |
| Trend variance (kt3d, `itrend = 1`) | `cbb + wᵀCw`, from the zeroed right-hand side (`KT3D.FOR` lines 942–947, 976–978) | `wᵀCw`, the trend's error variance (D-061) | `TrendVariance::Gslib` (F-033; the relation confirmed against kt3d's `cbb`) |
| Kriging variance | not clamped (`estv = cbb − Σ sⱼrⱼ`) | not clamped; below `−100·cond(A)·ε·C(0)` is `Error::NegativeVariance` (D-063; the earlier clamp to 0 is removed) | `VarianceReport::Raw` (F-029; selected by `krige --gslib-compat`) |
| Block nugget removal (kt3d) | where a datum is within squared raw distance `< 1e-6` of a discretisation point (lines 805–808) | `cova3`'s coincidence rule (D-057) | `BlockCoincidence::Gslib` (F-030); between the two rules GSLIB removes a nugget the covariance no longer has |
| Incomplete drift bases (kt3d) | accepted; drift evaluated per target relative to the block's lower-left corner, so e.g. `xx` without `x` changes with the target (lines 691–693) | `Error::InvalidInput` unless the basis is translation-closed (D-058) | `DriftFrame::GslibLocal` (F-031) |
| Missing local mean / external drift at a target (kt3d) | UNEST (lines 659–667) | `Error::InvalidInput` (D-060) | `OnMissingSecondary::Unestimated` (F-032) |
| Cross-validation exclusion (kt3d) | drops every datum within L1 `< 1e-6` of the target; targets re-read untrimmed; screen summary adds UNEST errors (lines 685–688, 643–653, 1022) | leave one out by row; targets from extracted rows; summary over known errors (D-062) | `CrossValidationExclusion::GslibCoincident` (F-035; also applied to jackknife targets, as kt3d; with octants, kt3d applies the quota before dropping, which is not reproduced) |
| Simple kriging with one datum (kt3d) | returns the datum and the OK variance 2(C(0) − C(h)) (F-014) | true SK: m + (C(h)/C(0))(v − m), variance C(0) − C(h)²/C(0) | none (a defect) |
| Node-search extent (`sgsim`) | the covariance table is capped at ±35 nodes in x and y and 0 in z (`MAXCTX = MAXCTY = 71`, `MAXCTZ = 1`), so nodes inside the radius beyond the cap, and every node above or below, are silently ignored (F-013) | the whole search ellipsoid (S10) | `TableExtent::Gslib { max }` |
| Node-search order (`sgsim`) | unstable sort by `−C(h) + 10⁻¹⁰·q(h)` (F-012) | decreasing `C(h)`, then `q(h)`, then offset index: a total order (D-026) | `SearchOrder::Gslib` (`NodeSearch::gslib`): `ctable`'s offsets and key in GSLIB's arithmetic, sorted by `sortem`'s port; matches the vendored routines (F-049, D-102); checked against `sgsim` fixtures in step 12b |
| Two data on one node (`sgsim`, `sstrat = 1`) | keeps the datum closer to the node (L1; the later on a tie) and drops the other, with only a debug-file warning (D-028) | error naming both data and the node | `OnSharedNode::KeepClosest` |
| Data outside the grid (`sgsim`, `sstrat = 1`) | `getindx` clamps the datum to the edge node, however far away (F-013) | error naming the datum | `OutsideGrid::ClampToEdge` |
| Two data at one node (`sgsim`, `sstrat = 0`) | each datum within L1 `0.0001` of a node flags it as not simulated, and after the realization the node takes the later datum's value (`SGSIM.FOR` l. 883, 992), silently; "later" in `setsupr`'s order, which has sorted the data by super block (l. 763) | error naming both data and the node (D-085) | `OnTwoDataAtNode::KeepLast`; in input order, or under `SearchOrder::Gslib` in `setsupr`'s (D-102) |
| Singular system (`sgsim`) | the node is drawn from N(`gmean`, 1) when `ksol` finds a pivot `< 1e-7`; one equation is solved as `r/a` untested (l. 1491–1507); a warning only in the debug file at `idbg ≥ 1` | `Error::SingularSystem` by D-055's rank test (D-086) | `GaussianSingular::GslibPrior` |
| Negative variance (`sgsim`) | set to 0, with a message in the debug file (l. 1538–1542) | below `−100·cond(A)·ε·C(0)` `Error::NegativeVariance`; above it taken as 0 (D-063, D-086) | `VarianceReport::Raw` |
| Too few data (`sgsim`, `sstrat = 0`) | the node is left at −99, uninformed, silently (l. 927) | `Error::TooFewData` naming the node (D-086) | `OnTooFewData::Unestimated` |
| Tied data scores (`sgsim`) | one table row per datum; a tied datum is scored by `locate`/`powint`: the run's first row in the interior (biased low), the mean of two rows at an end (`SGSIM.FOR` l. 497–503) | Φ⁻¹ of the midpoint of the run's combined interval, inside the run's score range (D-092) | `TieScore::GslibLocate` |
| Reference rows with weight ≤ 0 (`sgsim`) | dropped from the transformation table silently (l. 381–385) | `Error::InvalidInput` naming the row (D-092) | `OnNonPositiveWeight::Drop` |
| Values outside the transformation table (`sgsim`) | a datum or a local-mean value (data units) is clamped to the end scores, except above the table, where `vrgtr(nd)` (a datum's index) reads the wrong row or past the table (l. 502–503, 562–563, F-045) | `Error::InvalidInput` naming the value (D-092) | `OutsideTable::NearestEnd`, the nearest end value's score (the defect is not reproduced) |
| Local mean at a datum outside the grid (`sgsim`) | `getindx` clamps the datum to the edge cell and takes its mean, however far away, silently (l. 579–586) | `Error::InvalidInput` naming the datum (D-088) | `OutsideGrid::ClampToEdge` (`GaussianPolicies::outside_grid`) |
| Missing local-mean value (`sgsim`) | every value is read as a number, so a missing code (e.g. −999) becomes a mean | `Error::InvalidInput` naming the node (D-060, D-088) | none |
| External drift's variance (`sgsim`) | `C(0) − Σ wᵢ Cᵢ₀`: neither multiplier is subtracted, with the drift row or without (l. 1518–1526) | the kriging variance of the system solved, `C(0) − Σ wᵢ Cᵢ₀ − μ₀ − μ₁·m(x₀)`, or `− μ₀` where the drift row was dropped (D-089) | `DriftVariance::GslibOmitsMultipliers` (`GaussianPolicies::drift_variance`) |
| External drift's flat test (`sgsim`) | the span starts from ±999999 (l. 1438–1453), so equal drifts beyond ±999999 keep the drift row, and the system is singular | the drift values' own span (D-097) | none |
| External drift at a datum outside the grid (`sgsim`) | a datum without its own drift takes its `getindx` cell's, clamped to the edge, however far away (l. 594–604) | `Error::InvalidInput` naming the datum (D-090) | `OutsideGrid::ClampToEdge` (`GaussianPolicies::outside_grid`) |
| Collocated cokriging with nothing found (`sgsim`) | N(0, 1), the secondary ignored (l. 939–943) | the one-equation collocated system, N(ρ·s(x₀), C(0) − ρ²) (D-091) | `CollocatedNothingFound::GslibIgnoresSecondary`: N(0, C(0)), GSLIB's at the unit sill (D-096) |
| Fewer secondary grids than realizations (`sgsim`) | from the second realization on, a grid is read per realization; when the file has no more, the last grid's scores serve the next realization, silently, and the read after that stops the run ("Read past ENDFILE record", l. 790, under gfortran 13.3.0; F-046), so G grids serve at most G + 1 realizations (l. 782–811) | one grid serves every realization; otherwise realization k without grid k is `Error::InvalidInput` (D-091) | `OnTooFewGrids::ReuseLast`, which reuses the last grid for every later realization, beyond GSLIB's one |
| Partial secondary grid (`sgsim`) | a file ending inside a grid leaves that realization's grid a mix of new raw values and the previous grid's scores (`end=977`, l. 790) | a grid without one value per node is an error (`Error::LengthMismatch` in the library; the CLI's file check from step 8) | none (a defect) |
| Tied secondary values (`sgsim`) | distinct scores in `sortem`'s order, which is arbitrary (l. 615–625) | the midpoint of the run's combined interval (D-092) | `Collocated::with_arithmetic(…, NormalArithmetic::Gslib)`: each node's own score in `sortem`'s order (D-102); checked against `sgsim` fixtures in step 12b |
| Collocated cokriging's parameters (`sgsim`) | any correlation and variance reduction factor are taken | a correlation outside [−1, 1] or a `varred` that is not finite and positive is `Error::InvalidInput` (not asked; step 7) | none |
| Missing secondary value (`sgsim`) | every value is read as a number, so a missing code becomes a secondary value | `Error::InvalidInput` naming the grid and node (D-060, D-091) | none |
| Missing external-drift value (`sgsim`) | the grid's values are read as numbers, so a missing code becomes a drift; a datum whose drift column holds −99 (`UNEST`) takes its cell's (l. 597–603) | `Error::InvalidInput` naming the node or row (D-060, D-090) | none |
| Missing data file (`sgsim`) | a warning, then an unconditional simulation with `ndmin = ndmax = 0` and `sstrat = 1`; with the transform and no reference distribution it stops, as its table needs a file (`SGSIM.FOR` l. 305–315, 334–338) | a file named by `--data` must exist; leave `--data` out to simulate unconditionally, with the search flags as given; the transform then needs `--reference` (D-098) | n/a |
| Values in `sgsim`'s grid files | read as numbers, never trimmed (l. 549–550) | each value column passes the sentinel guard and the data's `--tmin`/`--tmax`, so a missing-value code is refused or trimmed, and the trimmed value is an error naming the node (D-098) | `--no-trimming` keeps every value |
| Transformation table file (`sgsim`) | two columns without a header, `f12.5` (l. 402–421) | a GSLIB file with columns `value` and `normal score`, full precision (`--write-table`, D-098) | n/a |
| Nothing found with a sill ≠ 1 (`sgsim`) | N(`gmean`, 1) (l. 941–943) | N(`gmean`, C(0)), simple kriging with no data, under every kriging type (D-096); identical at the unit sill | `NothingFoundVariance::GslibUnit`, in `GaussianPolicies::gslib()` (D-100) |
| Order of equidistant search data | unstable quicksort over super-block order (F-012) | by distance, then input row (D-024) | `SearchOrder::Gslib` (`search::GslibSuperBlock`): `setsupr`'s and `srchsupr`'s orders in GSLIB's arithmetic, sorted by `sortem`'s port; matches the vendored routines (F-049, D-102); checked against `sgsim` fixtures in step 12b |
| Trimming interval | mostly `tmin ≤ v < tmax`; `gamv` uses four intervals: reading `[tmin, tmax)`, pairing `[tmin, tmax]`, the omnidirectional swapped ordering `[tmin, tmax)`, indicators `(tmin, tmax]` (F-011, F-021, F-026); closed tests also in `sasim`, `ik3d`, `sisim_gs`, `bivplt` (F-009) | `tmin ≤ v < tmax` everywhere (D-019) | per program, only if a fixture shows it matters |
| NaN / ±Inf in data | NaN kept as data; ±Inf trimmed by ±1e21 limits (F-010) | explicit policies, default error, applied before trimming (D-020, M9) | `Missing` / `ClampToRange` are opt-in policies |
| `lusim` unestimated code | −1.0 (collides with real data) | −999 by default, configurable (D-023) | `--unest -1` |
| Omnidirectional pair counts (`gamv`) | each pair counted in both orderings, so `np` is doubled; with tail ≠ head this averages the two orderings | each pair reported once; both orderings still averaged, so values equal GSLIB's (D-043) | n/a (reporting convention); D-017 |
| Angle tolerances ≤ 0 (`gamv`) | silently 45° | `Error::InvalidInput` | `NonPositiveAngleTolerance::Gslib45` (D-044) |
| Types 6/7, omnidirectional, tail ≠ head (`gamv`) | the swapped term is computed from the unswapped values; can give `NaN`/`Inf` | uses the swapped values; non-finite → error | `OmniRelativeLog::GslibDuplicate` (D-047) |
| Undefined lag values (`gamv`) | γ = 0 (types 4, 5) or −999 (type −3); standardisation silently skipped for a sill ≤ 0 | `gamma: None`; standardising with a sill ≤ 0 is an error | GSLIB's values at output (D-049) |
| Indicators (`gamv`, types 9/10) | `I = 1` if `v ≥ c`; categories by `int(v + 0.5)`; categorical sill 0 (F-022) | `I = 1` if `v ≤ c` (IK3D's convention); exact integer categories; sill p(1−p) | gamv's conventions in the fixture adapter (D-050). Flag: `sasim` uses `v < t` |
| `gamv` edge cases | `atol = 90` drops pairs exactly perpendicular to the azimuth (F-023, confirmed by fixture); tail/head depends on row order for mixed-sign pairs (F-024) | same (reproduced) | flagged: correct later |
| Missing indicators (`gamv`) | a missing indicator is stored as `tmin − 1e-20`, which rounds to `tmin` and is paired as data (F-025, confirmed by fixture) | `None`, never paired | none (a defect; reproduced only by the fixture adapter) |
| π in angle conversion | `3.141592654` (`setrot`), `3.14159265` (`cova3`, `gamv`) | exact `π` | `PiConstant::Gslib`: planned for exact-stream parity, and needed for exact `gamv` pair counts at tolerance edges (F-020, D-046). Flagged: a symmetric boundary rule |
| Coincident points (`cova3`) | squared anisotropic distance < `1e-10` | Euclidean distance < `1e-10` | planned: GSLIB coincidence policy |
| Power model range | range slot holds ω | `Kind::Power { exponent }`; range is a unit distance | range 1 reproduces GSLIB |
| Hard data at a sisim threshold | `I = 1` iff `z ≤ z_k` (F-037) | same (D-071); the earlier `z < z_k` was a bug | n/a |
| sisim global distribution and categories | unchecked cdf/pdf; categories by `int(v + 0.5)` (F-037) | validated; exact integer categories (D-071) | `CategoryMatch::GslibRounded` |
| Singular indicator system (sisim) | probability 0 at that threshold, also for an empty SK system (`ksol` pivot `< 1e-7`, F-037) | `Error::SingularSystem`; SK with no data gives the prior mean (D-072) | `OnSingular::GslibZero` with `SingularTest::GslibKsol` |
| All-zero categorical pdf (sisim) | −99 written as the simulated value; the node stays uninformed (F-037) | error naming the node (D-073) | `OnEmptyPdf::GslibUnest` (fused loop) |
| `beyond` middle option 3 | the guarded inverse is overwritten by an unguarded one (`BEYOND.FOR` l. 242–246) | guarded value kept (D-073) | none (a defect) |
| Soft data without Markov–Bayes (sisim) | each soft value drawn once per run: every realization agrees there (F-037) | drawn per realization (D-074) | `SoftDraw::OncePerRun` |
| Missing data file (sisim) | a warning, then an unconditional simulation (`SISIM.FOR` l. 291–296) | a file named by `--data` must exist; leave `--data` out to simulate unconditionally (`docs/spec/sisim.md` step 10) | n/a |
| Soft datum at a hard datum (sisim) | dropped silently (F-037) | error (D-074) | `SoftAtHard::Drop` |
| Missing gridded secondary (sisim_gs) | −99 falls in calibration class 1 and conditions the node (F-038) | no soft datum at that node (D-074) | none (a defect) |
| Invalid prior mean (sisim_lm) | replaced by a path-dependent value that persists across realizations (F-038); where nothing is found, a node's priors are drawn from unchecked (l. 735–740) | error: a prior outside (0, 1] (D-074), or a node's priors not a cdf or a pdf (D-082) | none (not reproducible) |
| `beyond` lower option 3, inverse | the fallbacks interpolate with p, not the rescaled probability, and towards the table's first value, not the threshold: non-monotone, can exceed the threshold (F-039) | rescaled probability; option 1 when no table value is below the threshold (D-078) | `LowerTabulated::GslibRawProbability` |
| `beyond` upper option 3, inverse | past the table's last cdf, a straight line restarts at the last threshold: non-monotone (F-039) | continues from the last table value to `zmax` (D-079) | `UpperTabulated::GslibRestartAtThreshold` |
| `beyond` tabulated options, forward | upper option 3 off by one bracket; forward and inverse disagree beside thresholds (F-039) | `InvalidInput` until the `postik` spec (D-078) | n/a |
| `beyond` `cut(0)` | read out of bounds when a threshold is at or below the first table value (F-039) | −∞ (D-078) | none (undefined in GSLIB) |
| Categorical draw at p = 0 | first category, even with probability 0 (F-039) | first category with positive probability (D-078) | none (measure zero) |
| Lag moments (`gamv` types 3, −3, 4) | one-pass `E[x²] − E[x]²`, which cancels when a lag's values are nearly equal; the correlogram is 0 when `σ_t·σ_h < 1e-20` | centred co-moments; a correlogram lag whose variance is exactly 0 is undefined (D-080, F-041) | `MomentArithmetic::GslibOnePass` |
| sisim data search (`sstrat = 0`) | `setsupr` sorts the data's coordinates but not their values, so every datum's location is paired with another datum's value (F-042; `sisim_lm` also sorts an undeclared scalar, undefined behaviour) | values stay with their coordinates (D-081) | none (a defect) |
| sisim soft node missing at a threshold | the negative code is used as an indicator in the system (F-044) | the soft node is left out of that threshold's system (SI18) | none (a defect) |
| sisim soft draw with missing thresholds | missing codes clamped to 0 before `ordrel` (F-044) | the corrected cdf at the present thresholds; a categorical one is an error | none |
| Power model nugget | **defect:** the nugget cancels out of γ (`cova3` puts `c0` in `cmax`, F-006) | the nugget applies at every h > 0 | not planned (GSLIB defect) |

## 3. Validation strategy

Parity levels (from `AGENTS.md`):

| Programs | Default parity | Opt-in |
|---|---|---|
| Deterministic (`gamv`, `kt3d`, `nscore`, `declus`, …) | numerical, within documented tolerances | (n/a) |
| Stochastic (`sgsim`, `sisim`, `sasim`, …) | statistical: histogram, variogram and proportions over many realizations | exact stream parity (ACORN, same path and search, against the promoted build) |

Planned verification work:

- **Reference build.** Fortran GSLIB compiled with double promotion
  (`-fdefault-real-8 -fdefault-double-8`), with output formats widened (or
  tolerances derived from the formats). Compiler, flags and source patches are
  recorded with every fixture. Check GSLIB's licence before vendoring its
  source or data; until then, commit generated fixtures plus the recipe.
- **Golden fixtures** in `tests/fixtures/gslib/`, from the book's data sets
  (e.g. `cluster.dat`, `true.dat`), each with a provenance note.
- **Statistical tests** for simulations: fixed seeds; tolerances justified by
  sample size.
- **Property tests** (`proptest`, already in use): symmetry, round trips,
  monotonicity, positive definiteness for valid models.
- **Performance budgets:** `criterion` benchmarks at realistic sizes, so
  regressions are caught.

## 4. Architecture direction

The guiding principle is **no ceremony**: structure has to earn its place
(`AGENTS.md`).

**Now:**
- one library crate with a pure core (`geometry`, `model`, `variogram`,
  `kriging`, `search`, `transform`, `simulation`);
- boundary modules in the same crate (`io`, and `plot` behind a feature);
- a CLI shell.

**Next, when justified:**

- **Neighbourhood trait.** Brute force, super-block and k-d tree searches are
  genuine substitutes, so they share a trait. This is the one trait currently
  planned.
- **Crate split only for a concrete reason**, such as a boundary that drags in
  heavy dependencies. The `plot` feature already keeps system libraries out of
  the core; a separate I/O crate becomes worth it if formats like VTK or
  Parquet arrive.
- **Missing values.** `Option` in memory; sentinels and trimming limits only in
  `io` (and a parameter-file adapter).
- **Domain types at the edges of algorithms, flat slices inside.** Kernels
  work on `&[f64]` / `&mut [f64]`, with grid indexing through one `Grid` type.
- **Parse, don't validate.** `Sample`, `VariogramModel`, `CovarianceModel`,
  `LagClasses`, `Search` and `Grid` can only be built valid. SASIM's
  `Schedule` is still checked at use; fix that.
- **Legacy policies as values.** For example, `OnSingular`, passed explicitly
  and selected by a GSLIB-compatibility mode in the CLI.
- **Parallelism at the edge.** The core stays sequential and pure per item
  (one target, one block of pairs, one realization). Parallel maps over
  those items live in a boundary module behind an opt-in feature, and their
  output never depends on the thread count (`docs/spec/parallelism.md`).

## 5. Beyond GSLIB

Once parity is solid:

- **Parallel execution** (`docs/spec/parallelism.md`, D-029–D-033), with output
  bit-identical for any thread count:
  - kriging at many targets (done: `parallel::try_map`, used by `krige`);
  - experimental variograms, with a fixed-block deterministic reduction and
    exact pruning of pairs beyond the largest lag through the super-block
    (done: pruning, D-034, gives 14× on 20 000 data with short lags and 1.6× with lags to 20% of the domain; parallel blocks add 3.9× on 4 cores);
  - realizations (done: `parallel::realizations`, realization k on stream k
    of the master seed, D-037).
- **GPU acceleration** (opt-in, evidence first): only the regular O(N²) pair
  loop is a good fit. Obstacles: slow `f64` on consumer GPUs and none in
  WebGPU, `unsafe`-based CUDA bindings, non-deterministic atomic reductions,
  and no GPU to test on. Each kernel must be checked against the CPU result.
- **Automatic variogram fitting** (weighted least squares with constraints).
  GSLIB leaves this to the user.
- **Faster sequential simulation** (enabled by the plan/pass kernel,
  D-069): weights planned in parallel, a GPU benchmark of the batched
  solves, and, as opt-in extensions that change the statistics or the
  path, one path shared across realizations or a conflict-free parallel
  path schedule. The planned kernel is done for `sisim`
  (`parallel::indicator_realization`, 3.7× on 4 cores).
- **Fast neighbourhoods:** a k-d tree as a third exact `Neighbourhood`, and
  streaming over large grids. (The exact super-block is done, about 48×
  faster than brute force on 20 000 data. An *approximate* search would
  break D-025's exactness, so it could only be a named opt-in.)
- **True-cone direction tolerance** for `gamv` (angle to the 3-D direction
  vector, cylindrical bandwidth), alongside GSLIB's window (D-045).
- **Non-stationarity:** locally varying anisotropy and trends.
- **Multiple-point statistics** (SNESIM-style) and Gaussian-process
  formulations of kriging.
- **Bindings:** Python (PyO3) and WebAssembly (the `plot` feature already
  keeps the core free of system dependencies).
- **Uncertainty workflows:** Bayesian model parameters and realization
  ranking.

## 6. Provenance ledger

Claims about GSLIB written from memory, not yet checked against its source or
a reference run. Each is marked `TODO(parity-verify)` in the code. Tick an
item off only after checking it against the Fortran source or a recorded
reference run, and say which.

- [x] `setrot` rotation matrix and angle conventions: matches term for term;
  dip is negative downward per `gamv`'s comment and `setrot`'s arithmetic
  (`setrot`'s own comment says otherwise). F-004.
- [x] `setrot` clamps anisotropy ratios to `EPSLON = 1.e-20`. F-004.
- [x] `cova3` formulas, types 1–5, power ω in the range slot, `PMX = 999.`:
  all match **except the Gaussian, which was wrong in gslib-rs and is now
  fixed**. F-004.
- [x] `backtr` interior interpolation (linear in score space) and the meaning
  of tail option 1 (linear in probability, via `gcum`): `BACKTR.FOR`,
  confirmed by fixtures to 1.4e-16. F-007.
- [x] `nscore` tie handling: random despiking of every datum (`EPSLON =
  1.0e-6`, ACORN seeded 69069), `NSCORE.FOR` lines 31, 142, 179. F-005.
- [x] `gauinv` algorithm and accuracy: rational approximation (Kennedy &
  Gentle 1980, per its own comment), measured error ≤ 1.501e-8. F-007.
- [x] ACORN as the generator and 69069 as its seed: `nscore` (F-005), and
  every stochastic program from its source (`sgsim`, `sisim`, `sasim`,
  `lusim`, `ellipsim`, `draw`, …; 69069 in `SGSIM.PAR` and `SISIM.PAR`).
  F-016. §2, `cli/src/main.rs`
- [x] Grid conventions: `xmn` is the first cell's centre, x-fastest order:
  `simulation/grid.rs`. Confirmed for `kt3d` (`KT3D.FOR` lines 636–641,
  F-029), and for `sgsim` and `sisim` by their fixtures: the exact ones
  compare every node's value by index with the predicted path (F-017,
  `sisim` step 6), the conditional ones find each datum's value at the node
  this convention gives (F-018, `sisim` steps 7–8)
- [x] Search parameter names (`ndmax`, `nodmax`, `radius`): `ndmin, ndmax`,
  `noct`, `radius radius1 radius2`, `sang1..3` in `KT3D.FOR`; `nodmax`,
  `sstrat` in `SGSIM.FOR`. F-012.
- [x] GSLIB's super-block selection (`picksup`) can miss data inside the
  search ellipsoid under a rotated anisotropic search: confirmed by the
  `kt3d/picksup_probe` fixture (150 of 1 764 nodes). F-015.
- [x] `sisim_lm` calls `setsupr` with `nsec = 1` where `sisim` uses 0:
  `sec1` is undeclared (an implicit scalar), so the sort writes past it,
  undefined behaviour; and the data's values are not sorted with their
  coordinates, as in `sisim`. Read from the source; `sisim`'s case
  confirmed by a reference run (F-042, D-081)
- [ ] `sortem`'s order of equal tabulated values with different weights
  (`ccdf::ReferenceDistribution` keeps input order); `docs/spec/sisim.md`.
  `sortem` does not keep input order for equal keys (F-048), so the two
  orders differ; open until `sisim`'s exact mode
- [ ] `sasim` schedule parameters (`t0, redfac, ka, k, num, Omin`) and
  objective normalisation by initial values: `simulation/sasim.rs`
- [x] `gamv` lag definition: centres `(il−2)·xlag`, inclusive `±xltol`
  (overlapping), zero class `h ≤ 1e-20`, cut-off `(nlag + 0.5)·xlag`.
  `GAMV.FOR`, confirmed by fixtures including exact-boundary pairs. F-008.
- [x] Unsolvable kriging systems are written as `UNEST`: `KT3D.FOR` line 968 on `ktsol`'s `ising` (absolute pivot `tol = 0.1e-10`, `KTSOL.FOR`); also `1 ≤ na ≤ mdt` without solving (lines 707–716). Read from the source (D-055, D-056); fixture check planned (K2)
- [x] Standard-normal reference values in the `transform.rs` tests: agree
  within 4.4e-16 with Python's `statistics.NormalDist` (CPython 3.13). F-007.
- [x] GSLIB version and licence terms of the reference source: GSLIB 2.0
  (`VERSION=2.000`), 1996 Stanford notice. Verified from the archive itself
  (F-003, D-013 in `docs/spec/decisions.md`).
