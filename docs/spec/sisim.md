# Spec: sisim (sequential indicator simulation)

Status: **implemented** (grill session 2026-11-30, decisions D-068 to D-082,
findings F-037 to F-044); steps 1–10 done. GSLIB facts are in
F-037, read from `vendor/gslib-2.0/src/SISIM/SISIM.FOR`, `SISIM.INC` and
`GSLIB/{ORDREL,BEYOND,KSOL}.FOR`.

## Purpose

Bring `simulation::sisim` to parity with GSLIB 2.0 `sisim` (PLAN D3,
milestone M5's most visible gap), and shape it so that later parallel and
GPU execution needs no rewrite of the algorithm.

## Current state

As specified; the one-threshold `simulation::sisim` and `sequential()`
were removed by `docs/spec/sgsim.md` step 2 (D-095).

- `simulation::sisim` simulates **one** threshold: indicators by `z < t`
  (GSLIB uses `z ≤ t`, F-037), SK around the data proportion p₀ (GSLIB uses
  the given global cdf), the probability clamped to [0, 1], a `bool` per node.
- It shares `sequential()` with `sgsim`: the data and node searches
  (`search.md`), the two-part search, a random path from `SliceRandom`.
- `parallel::realizations` runs realizations in parallel, realization k on
  stream k (D-037); output is thread-count invariant (P1, P5).
- CLI: `sisim --threshold`, writing one indicator column per realization.

## Fixed by AGENTS.md and earlier decisions

- Stochastic program: **statistical parity by default** (D-011); exact
  stream parity is opt-in and defined against the double-promoted build.
- GSLIB's silent coercions are errors by default, with named legacy
  policies (`AGENTS.md`, *Legacy behaviour*).
- Realization k depends only on (master seed, k) (D-037); results never
  depend on the thread count (precedence 1).
- The search's divergences stand: exact super-block (D-025), total node
  order (D-026), node-search extent (S10, `TableExtent::Gslib`), the
  two-part search policies (D-028, F-013).
- GPU work only with benchmark evidence (D-033).

## Scope (D-068)

In scope, from `SISIM.FOR` (F-037) and its two variants (F-038):
- continuous (cdf) and categorical (pdf) variables, any number of
  thresholds or categories;
- full IK (one model per threshold) and median IK (one system, its weights
  reused);
- SK around the global cdf, OK, and SK around a gridded prior per node
  (`sisim_lm`);
- order-relation corrections, with their statistics;
- drawing from the corrected ccdf: every lower, middle and upper option of
  `beyond`, tabulated values included;
- secondary information: none; point soft indicator data, with or without
  Markov–Bayes (`sisim`); gridded secondary data through a calibration
  table, always Markov–Bayes (`sisim_gs`);
- the multiple-grid random path; both search strategies (`sstrat` 0, 1).

Deferred: 3-D fixtures (stock `MAXZ = 1`, a recorded patch needed),
the `.par` adapter (D5), the exact-stream mode, `bicalib`.

## Decisions

- **Scope** (D-068): `SISIM.FOR` plus `sisim_gs` and `sisim_lm`, one kernel.
- **Kernel shape** (D-069): a pure **plan** (path, pre-drawn uniforms for the simulated nodes, and
  per simulated node its neighbourhood and weights), computed in fixed
  chunks of path positions that may be planned in parallel, then a
  sequential **pass** (ccdf from weights, order relations, draw). The fused
  loop is kept as a test reference.
- **Data at nodes** (D-070): `SISIM.FOR`'s rule exactly. A datum within
  L1 `0.0001` of its node (`sstrat = 0`), or every datum (`sstrat = 1`), is
  held by the node and enters systems only through the node search; the
  data search is truncated to `ndmax` before held data are removed.
- **Indicators and validation** (D-071): `I_k = 1` iff `z ≤ z_k` (today's
  `<` is a bug); the global cdf/pdf is a required input; thresholds strictly
  increase, a cdf is in [0, 1] and non-decreasing, a pdf is in [0, 1] and
  sums to 1 within `1e-6`; categories and categorical data are exact
  integers (`CategoryMatch::GslibRounded` is the legacy policy).
- **Unsolvable systems** (D-072): singular is `Error::SingularSystem`
  (D-055); SK with no usable data gives the prior mean, OK an error.
  Legacy `OnSingular::GslibZero` + `SingularTest::GslibKsol` gives
  GSLIB's 0. Gaussian structures are refused.
- **Order relations and drawing** (D-073): `ordrel` as written, with its
  statistics returned; an all-zero pdf is an error (legacy
  `OnEmptyPdf::GslibUnest`, fused loop); a draw above the sum by `≤ K·ε`
  takes the last positive category; `beyond`'s middle-3 overwrite is a
  fixed defect; all `beyond` options, as a shared pure function.
- **`beyond`'s tabulated options** (D-078, F-039): lower option 3's
  fallback uses the rescaled probability (legacy
  `LowerTabulated::GslibRawProbability`); the tabulated forward direction
  waits for `postik`; `cut(0)` is −∞. Upper option 3 continues past the
  table from its last value to `zmax` (D-079; legacy
  `UpperTabulated::GslibRestartAtThreshold`).
- **Soft-data defects** (D-074): soft nodes without Markov–Bayes are drawn
  per realization (legacy `SoftDraw::OncePerRun`); soft at hard is an error
  (legacy `SoftAtHard::Drop`); a missing gridded secondary is no soft
  datum; an invalid `sisim_lm` prior is an error.
- **Covariance table** (D-075): a flat per-threshold table over the node
  search's offsets (shared with `sgsim` later); the node search is ranked
  by threshold `max(⌊K/2⌋, 1)`, one neighbourhood per node.
- **Evidence** (D-076): exact fixtures with nothing found (`beyond` of
  ACORN draws along GSLIB's path, bit for bit, every option); nine
  statistical cases, N = 100, 16 × 16, within 5 SE; mutation checks.
- **API and CLI** (D-077): one configuration built only valid, the variants
  as types; plan and pass functions; `Vec<Option<f64>>` plus order-relation
  statistics. `sisim --threshold T` is kept (same flags and `ind_i` output,
  data proportion as its cdf, only the `z ≤ t` fix); a full form writes
  `sim_i` values; `--gslib-compat` gathers the legacy policies.

## Open questions

- Resolved: `sisim_lm`'s `nsec = 1` (F-042: undefined behaviour); its
  fixtures use `sstrat = 1` (D-081).
- Resolved: `sisim_lm`'s priors where nothing is found need not be a
  distribution in GSLIB; here they must be one (D-082).
- Deferred by D-068, not open: 3-D fixtures, the `.par` adapter, the
  exact-stream mode, `bicalib`.

## Requirements

Tolerances: "bit for bit" means equal `f64`; statistical comparisons are
within 5 combined standard errors (D-011, D-040).

### Inputs (D-071)

- **SI1 Indicators.** Given a continuous variable with threshold `t` and a
  datum `z = t`, its indicator is 1. A regression test fails with the
  current `z < t`.
- **SI2 Validation.** Each is `Error::InvalidInput` naming the item: no
  thresholds; thresholds not strictly increasing or non-finite; a cdf value
  outside [0, 1] or decreasing; a pdf value outside [0, 1] or a sum
  further than `1e-6` from 1; repeated or non-integer categories; a
  categorical datum matching no category (unless
  `CategoryMatch::GslibRounded`, under which `1.3` matches `1` and a datum
  matching none has all indicators 0); a model count that differs from the
  thresholds (full IK); a Gaussian structure (D-072).

### Kernel (D-069, D-070, D-075)

- **SI2a Path.** The random path is GSLIB's rule (one uniform per node,
  nodes in increasing order of their draws, `imult` added on the multiple
  grid; RN5) driven by the realization's stream, followed by one uniform
  per simulated node in path order, none for nodes holding hard data
  (D-069). A soft node without Markov–Bayes draws one by default and none
  under `SoftDraw::OncePerRun` (D-074). With `Acorn::gslib(seed)` and the
  legacy policies this is GSLIB's path and draw sequence.
- **SI3 Plan and pass equal the fused loop.** For every configuration in
  the unit and fixture tests, plan-then-pass gives the same values, bit for
  bit, as the reference fused loop with the same uniforms.
- **SI4 Thread-count invariance.** Planning with 1, 2 and 8 threads gives
  identical plans and realizations (P1); the chunk size is fixed by the
  algorithm. Realization k alone equals realization k of a batch (P5,
  RN2).
- **SI5 Value-free plan.** A plan computed once and passed twice with
  different hard-data *values* (same locations) gives the weights of each
  fused run: the plan reads no value.
- **SI6 Data at nodes.** With `sstrat = 0`, a datum 0.00009 (L1) from a
  node is held by it, and one 0.00011 away is not; a held datum is never in
  a system as a datum, appears as a node, and counts against `nodmax`. With
  `ndmax = 2` and three data in range of which the nearest is held, the
  system holds one datum (truncation before removal, D-070).
- **SI7 Covariance table.** Table entries equal direct evaluation between
  node coordinates within `4ε·C(0) + L·4√3·ε·M`, with `M` the coordinates'
  magnitude and `L = 3·C(0)/a_min` the model's largest slope (property test
  over models and grids; the first bound, `4ε·C(0)` alone, ignored the
  rounding of the coordinates themselves and failed far from the origin); the node search is
  ranked by threshold `max(⌊K/2⌋, 1)`: with thresholds of different
  ranges, swapping the ranking threshold's model changes the neighbourhood,
  swapping another does not.
- **SI8 Median IK.** One solve per node; every threshold's estimate uses
  its weights (test: the plan holds one weight set; estimates equal
  `Σ wᵢ Iᵢ(z_k) + (1 − Σ wᵢ)·cdf_k`). The model is the one given (the
  library takes it explicitly; the CLI picks GSLIB's nearest threshold to
  `cutmik`).

### Kriging and failures (D-072)

- **SI9 Estimates.** SK: `p_k = m_k + Σ wᵢ (Iᵢ − m_k)` with `m_k` the
  global cdf or (SimpleWithPrior) the target's prior, applied to every
  neighbour's residual as GSLIB (F-038); OK: `Σ wᵢ Iᵢ`, weights summing to
  1 within `n·ε`. Checked against hand-computed two-datum systems.
- **SI10 Exactness.** Every hard datum's node holds its value (continuous)
  or category in every realization.
- **SI11 Singular and empty.** Two data at one location: default
  `Error::SingularSystem` naming node, threshold and realization; under
  `OnSingular::GslibZero` + `SingularTest::GslibKsol` the threshold's
  probability is 0, and a pivot of `5e-8` is singular. All neighbours
  missing at a threshold: SK gives `m_k`, OK `Error::TooFewData`; under the
  legacy policy both give 0. The first error in path order is reported.

### Order relations and drawing (D-073)

- **SI12 `ordrel`.** Unit tests from hand-worked vectors: clamping;
  continuous up/down average; categorical normalisation; statistics (count,
  mean, max per threshold) equal GSLIB's definitions. Property: the output
  is a valid cdf (non-decreasing, in [0, 1]) or a pdf summing to 1 within
  `K·ε`, or the input has every value ≤ 0 (categorical).
- **SI13 `beyond`.** Pure function. The inverse (p → z) for every
  option, the forward (z → p) for options 1, 2 and 4, the tabulated
  forward an error until `postik` (D-078). The inverse is non-decreasing in
  p and lies in `[zmin, zmax]` (property tests, every option, the fixed
  lower option 3 included); for options 1, 2 and 4 the
  inverse is the forward's inverse to z's precision: p lies within `1e-12`
  of the forward cdf 4 ulps either side of z (a bound on p alone fails
  where the cdf is steep, F-039's note on conditioning). Lower option 3 under
  `LowerTabulated::GslibRawProbability` reproduces F-039's probe values,
  and `UpperTabulated::GslibRestartAtThreshold` GSLIB's restart (D-079);
  middle option 3's guarded and overwriting expressions agree wherever both
  are in bounds (F-039); a threshold at or below the first table value
  reads `cut(0)` as −∞.
- **SI14 Empty pdf.** An all-zero corrected pdf is `Error::InvalidInput`
  naming the node; under `OnEmptyPdf::GslibUnest` the node is `None` and
  no later system contains it.
- **SI15 Rounding at the top.** A draw above the cumulative sum by `≤ K·ε`
  gives the last positive category.

### Soft and secondary data (D-074)

- **SI16 Per-realization soft draws.** Without Markov–Bayes, over 400
  realizations a soft-data node's values follow its corrected soft ccdf
  (each class frequency within 5 SE); under `SoftDraw::OncePerRun` the
  value is the same in every realization.
- **SI17 Soft at hard.** Error naming both rows; `SoftAtHard::Drop` drops
  the soft row.
- **SI18 Missing at a threshold.** A negative soft indicator is `None` at
  that threshold and the datum is left out of that threshold's system only.
- **SI19 Markov–Bayes.** The system's soft–hard covariances are scaled by
  `B`, soft–soft off-diagonal by `B²`, soft diagonal by `B`, soft
  right-hand sides by `B` (test against a hand-built two-datum system);
  `maxsec` limits soft nodes in the node search.
- **SI20 Gridded secondary (`sisim_gs`).** Calibration classes `≤ v₁` → 1,
  `> v_n` → `n + 1`; `B` checked in [0, 1]; the collocated secondary is in
  every node's system; a missing secondary is no soft datum.
- **SI21 Prior means (`sisim_lm`).** A prior outside (0, 1] or missing is
  an error naming node and threshold; a node's priors that are not a cdf
  (non-decreasing) or a pdf (summing to 1 within `1e-6`) are an error
  naming the node (D-082). Where nothing is found, the node's priors are
  drawn from (a pdf normalised as the global one).

### Parity (D-076)

- **SI22 Exact fixtures.** Nothing found: every value equals
  `beyond(cdf, u)` with `u` from `Acorn::gslib(seed)` along
  `random::gslib_path`, bit for bit, for each lower, middle and upper
  option (tabulated included) and a categorical case; middle-3 overwrite
  cases explained by reproducing GSLIB's arithmetic and counted.
- **SI23 Statistical fixtures.** The nine cases of D-076: ensemble means
  of proportions, indicator variograms (x, y, lags 1–6) and order-relation
  corrections (total size per node, F-043) within 5 SE of GSLIB's; data
  exact at their nodes in both.
- **SI24 Mutation checks.** Each comparison catches planted bugs; counts
  recorded in the finding.

### CLI (D-077)

- **SI25 Old form kept.** `sisim --threshold T` accepts the same flags
  and writes the same `ind_i` columns. Values change for a given seed (new
  path draws, and the `z ≤ t` fix), so the check is end to end against the
  library's one-threshold configuration, bit for bit, plus the changelog
  note.
- **SI26 Full form.** Continuous, categorical, median IK, soft and gridded
  secondary, prior means and tails end to end, parsed back and compared bit
  for bit with the library; `--gslib-compat` selects exactly D-077's
  policies; the two forms are mutually exclusive (clap usage error).

## Implementation plan

Each step is one reviewable PR; every check in `AGENTS.md` runs locally.

1. **`beyond` and `ordrel` as pure functions** (done: `gslib_rs::ccdf`:
   `correct_cdf`, `correct_pdf`, `OrderViolations`, `draw_category`, `Ccdf`,
   `ReferenceDistribution`, `Tails` with every lower, middle and upper
   option, the inverse for all and the forward for options 1, 2 and 4).
   - Evidence:
     - GSLIB's values from F-039's gfortran probes reproduced: lower
       option 3 under the legacy policy (nine draws and the no-table case)
       and upper option 3's inverse;
     - property tests: corrected cdfs valid and pdfs summing to 1; the
       inverse monotone and in `[zmin, zmax]` for every option combination
       (also at 20 000 cases); options 1, 2, 4 invert the forward to z's precision;
       middle option 3's overwrite equal to the guarded value in bounds;
     - the property test found two more defects, lower option 3's no-table
       fallback and upper option 3 past the table (F-039, D-078 amended,
       D-079), both now fixed with legacy policies;
     - 8 planted bugs, 8 caught (`ordrel` up-pass only, `locate`
       non-strict, each of the three tabulated fixes reverted, a strict
       categorical draw, no step midpoint, `cut(0)` as +∞).
   - Tests: SI12, SI13, SI15.
2. **Configuration types and validation** (done: `simulation::indicator`:
   `Variable` (continuous with `Tails`, categorical), `IndicatorModels`,
   `IndicatorKriging` with `PriorMeans`, `Secondary` with `SoftData` and
   `GriddedSecondary`/`Calibration`, `SisimPolicies` and `IndicatorConfig`,
   which checks the parts against each other and offers `check_grid`,
   `hard_indicators` and `soft_rows`. The `z ≤ t` fix in
   `simulation::sisim`, with its regression test).
   - Settled while implementing, within D-071 and D-074:
     - point soft data's `B` must lie in [−1, 1], its theoretical range
       (GSLIB's `sisim` does not check it; `sisim_gs` requires [0, 1],
       kept for the calibration);
     - prior means with soft or gridded data are refused: GSLIB has no
       such program;
     - under `CategoryMatch::GslibRounded`, Fortran's truncation maps
       category −1 to 0, so with negative codes a datum can match two
       categories, as in GSLIB (documented and tested).
   - Evidence: 8 planted bugs, 8 caught (`z < t` in either place, `floor`
     for Fortran's `int`, a loosened pdf tolerance, no Gaussian check,
     `SoftAtHard::Drop` ignored, the last tie for the median threshold, the
     calibration class boundary).
   - Tests: SI1, SI2.
3. **Covariance table** (done: `simulation::CovarianceTable`, flat blocks
   x fastest, one per kriging model, spanning twice the node search's
   reach (`NodeSearch::reach`) capped by the grid, `None` outside, where the
   caller evaluates the model as GSLIB falls back to `cova3`;
   `IndicatorModels::ranking` gives GSLIB's ranking model;
   `IndicatorModels::Median` holds a separate ranking model, built by
   `median_gslib` (F-040)).
   - SI7's tolerance was corrected while implementing: `4ε·C(0)` alone
     ignored the rounding of node coordinates far from the origin (a
     property-test case at −990 with 0.1 spacing differed by 5e-14); the
     bound now adds the model's slope times that rounding.
   - Evidence: the property test at 5 000 cases; GSLIB's slot for K = 1…7
     and for median IK; a ranking-threshold swap changes the node search's
     order and any other swap does not; 6 planted bugs, 6 caught (an axis
     spacing swapped, an off-by-one bound, the table not doubled, a missing
     stride, a shifted ranking slot, median IK ranked by its own model).
   - Tests: SI7.
4. **Fused reference loop, hard data only** (done: `simulation::sis`:
   `IndicatorSimulation::new(config, data, grid, &IndicatorSearch)` holds
   the data at nodes, the node search ranked by GSLIB's threshold and the
   covariance table; `realization(&mut uniform)` returns
   `IndicatorRealization { values, violations }`. Each simulated node is
   planned from which nodes are informed, then estimated and drawn from the
   current values, interleaved: the fused loop. Supporting changes:
   `Error::AtNode`, `linalg::gslib_ksol_singular`,
   `random::gslib_path_with`).
   - Settled while implementing, within the decisions:
     - D-072's `OnSingular::GslibZero` with `SingularTest::GslibKsol` is
       one policy, `IndicatorSingular::GslibZero`, since `sisim` always
       uses the two together; `kt3d`'s enums are unchanged;
     - errors name the node and threshold (`Error::AtNode`); the
       realization is named by the caller that runs realizations (step 10);
     - the categorical global pdf, typed within `1e-6` of 1 (D-071), is
       normalised before drawing from it, so a draw cannot fall past it;
     - uniforms are accepted in [0, 1];
     - the node search's ellipsoid is its own parameter (GSLIB uses the
       data search's), and an ordinary system is bordered by the sill, as
       `kriging` does, so the rank test stays unit-free;
     - soft and gridded secondary data and prior means are rejected with a
       clear error until steps 8 and 9.
   - Evidence: hand-computed two-datum SK, OK and median-IK systems; each
     threshold kriged with its own model; GSLIB's at-node distance and tie
     rule; truncation before removal; singular, empty and all-zero cases
     under both policies; the global branch, also under OK; order
     violations counted; 11 planted bugs, 11 caught (2 only after adding
     the global-branch-under-OK and order-violation tests they exposed).
   - Tests: SI6, SI8, SI9, SI10, SI11, SI14.
5. **Plan and pass** (done: `IndicatorSimulation::path` draws the path
   and every simulated node's uniform first; `plan_at` plans one path
   position from the locations and the path only; `realization_with` plans
   chunks of `PLAN_CHUNK = 4096` positions with a given planner and passes
   them in path order, reporting the first error in path order;
   `realization` plans sequentially and `parallel::indicator_realization`
   with rayon. Under `OnEmptyPdf::GslibUnest` the fused loop runs, as D-069
   requires).
   - Evidence:
     - SI3: planned equals fused, bit for bit, for continuous and
       categorical, full and median IK, SK and OK, both search strategies,
       the multiple grid and the legacy policies, on 24 × 24 (one chunk)
       and 70 × 70 (two chunks); the same first error;
     - SI4: 70 × 70 bit-identical with 1, 2 and 8 threads; realization 2
       alone equals realization 2 of a parallel batch;
     - SI5: plans made with one set of values, passed with another at the
       same locations, give the second set's fused realization;
     - 6 planted bugs, 5 caught; the sixth (a node counted as informing
       itself) is equivalent, since the node search's table excludes the
       zero offset (S8);
     - timing (release, 4 cores, 150 × 150 nodes, 5 thresholds, 200 data,
       12 data and 12 nodes): 2.63 s planned sequentially, 0.70 s on 4
       threads (3.7×), identical output.
   - Tests: SI3, SI4, SI5.
6. **Exact fixtures** (done: `oracle-case::sisim` writes `SISIM.FOR`'s
   parameter file; six cases under `tests/fixtures/gslib/sisim/`
   (`beyond_linear`, `beyond_power`, `beyond_hyperbolic`,
   `beyond_tabulated` on `weighted.dat`, `categorical`, `multiple_grid`),
   no data and a radius below the spacing; `harness/tests/sisim.rs`).
   - Evidence:
     - all 2 520 values of GSLIB's six runs reproduced **bit for bit**,
       twice: from the building blocks (ACORN, `gslib_path`,
       `Tails::quantile`, `draw_category`) and by the kernel
       (`IndicatorSimulation::realization` fed the ACORN stream, continuing
       across realizations), with GSLIB's tabulated tails;
     - with the default tails, 5 of the 360 tabulated draws change: F-039's
       defects (D-078, D-079) on real draws;
     - 6 planted bugs, 4 caught (default tails in the kernel, a fused
       `powint`, an ulp in the table's cdf, one more grid level); the
       survivors are a value-preserving control and a strict `≤` in the
       categorical draw, which only a draw exactly on 0.25 or 0.5 shows
       (`ccdf`'s unit tests cover it).
   - Adding the generator changed the recipe, so every fixture was
     regenerated: all 70 existing outputs are byte-identical (R3), only
     their provenance changed.
   - Tests: SI22.
7. **Statistical fixtures, hard data** (done: five cases, 100
   realizations on 16 × 16 nodes each; `harness/tests/sisim_stats.rs`).
   - Cases: `stats_sk` (data search, on `gaussian_on_grid_sorted`, D-081),
     `stats_ok`, `stats_median`, `stats_multiple_grid` (two-part search, on
     `gaussian_on_grid`), `stats_categorical` (unconditional). The recipe
     keeps `sisim.dbg` for GSLIB's order-relation report.
   - Found on the way: GSLIB's data search scrambles values against
     coordinates (F-042, D-081); GSLIB's correction count measures solver
     rounding, so the correction size per node is compared instead (F-043).
   - Evidence: 45 statistics per case (proportion, x and y indicator
     variograms at lags 1–6, correction size per node, per threshold;
     rates printed only), worst 1.96 SE; the data reproduced exactly at
     their nodes in every realization of both. Planted kernel bugs: weights
     10% low (67 mismatches), the wrong SK mean (90), held data not used as
     nodes (63), only 4 nodes kept (18) caught; ignoring the multiple grid
     is not visible statistically on 16 × 16 (the exact `multiple_grid`
     fixture pins that path). The five cases run on scoped threads (24 s
     in a debug build, 82 s sequentially).
   - Tests: SI23, SI24 for these cases.
8. **Point soft data and Markov–Bayes** (done: the kernel takes
   `Secondary::Soft`; `IndicatorSearch::max_soft_nodes` (`maxsec`);
   `IndicatorSimulation::with_soft_uniforms` for `SoftDraw::OncePerRun`;
   F-044).
   - Kernel: hard and kept soft data form one list (searched and held
     together); a soft-held node is soft until its turn (value-free);
     without Markov–Bayes it is drawn from its corrected soft distribution
     (per realization by default), with Markov–Bayes it is simulated, its
     own soft datum first; a value missing at a threshold leaves only that
     threshold's system, soft nodes included (a GSLIB defect fixed, F-044);
     Markov–Bayes scales soft covariances by `B`, `B²` and `B` (median IK:
     threshold 1's `B`, as GSLIB).
   - Recipe: soft data in the case schema; suite `soft_on_grid` (30 node
     centres, smooth P1–P3 and crisp Q1–Q3); cases `stats_soft_mb`
     (Markov–Bayes, smooth, `maxsec` 1) and `stats_soft_drawn` (no
     Markov–Bayes, crisp, `maxsec` 2, compared under `OncePerRun`), both
     with the two-part search (F-042).
   - Evidence: SI16 (400 realizations follow the soft cdf; once-per-run
     fixed and required), SI17, SI18, SI19 (a hand-built Markov–Bayes
     system), the own datum first, the `maxsec` limit, planned = fused with
     soft data under both searches; the two fixtures within 1.69 and
     1.82 SE (all seven cases pass); planted soft bugs caught statistically
     5 of 5 (Markov–Bayes off: 8 mismatches; soft diagonal `B²`: 5; own
     datum left out: 1; `maxsec` ignored: 1, after lowering the fixtures'
     `maxsec` from 4, where it was invisible; priors replaced by 0.5: 66).
   - Tests: SI16–SI19, SI23 and SI24 for these cases.
9. **Gridded secondary (`sisim_gs`) and prior means (`sisim_lm`)** (done:
   the kernel takes `Secondary::Gridded` and
   `IndicatorKriging::SimpleWithPrior`; D-082).
   - Kernel: under `sisim_gs` every node holding no hard datum and with a
     secondary value is a soft node until its turn (`Holding::Secondary`),
     its indicators the calibration's priors of its class, Markov–Bayes
     always on with the calibration's `B`, no `maxsec`; the collocated
     secondary is the node's own soft datum, first in its system; a missing
     secondary holds nothing (D-074). Under `sisim_lm` SK's mean is the
     target's prior at every threshold (F-038), also for an empty system,
     and nothing found draws the node's priors.
   - Settled while implementing: the priors drawn where nothing is found
     must be valid, checked in `IndicatorConfig::new` (D-082, owner).
   - Recipe: `oracle_case::sisim::Params` takes `[gridded]` (`sisim_gs`)
     or `[prior_means]` (`sisim_lm`), checked per program, with each
     variant's parameter-file layout; suites `secondary_on_grid`,
     `prior_on_grid` (one column per threshold, as `sisim_lm` requires)
     and `calibration_on_grid` (`bicalib`'s layout); cases
     `sisim_gs/stats_gs` and `sisim_lm/stats_lm` (100 realizations,
     16 × 16, `gaussian_on_grid`'s hard data, `sstrat = 1`). The recipe
     changed, so all 85 fixtures were regenerated: the 83 earlier outputs
     are byte-identical (R3).
   - Evidence: SI20 and SI21 by hand (class boundary, `B` per threshold in
     a two-neighbour Markov–Bayes system, the collocated datum first, no
     `maxsec`, a missing secondary, SK around the target's prior, nothing
     found, an empty system, a normalised pdf); SI3 and SI10 for both under
     both searches; `stats_gs` within 2.31 SE and `stats_lm` within 1.29 SE
     (all nine cases pass), data exact at their nodes in both. Planted
     bugs, 7 of 7 caught by the unit tests, 6 of 7 by the fixtures:
     Markov–Bayes off for gridded data (23 mismatches), the collocated
     secondary left out (7), `maxsec` applied (11), `B²` on the soft
     diagonal (34), the global cdf as SK's mean (2), no constant term (32);
     nothing found drawing the global cdf is invisible on the fixture
     (radius 12 always finds something) and was missed by the first unit
     test too, whose node had priors equal to the global cdf; the test now
     uses a node whose priors differ.
   - Tests: SI20, SI21, SI23 and SI24 for these cases.
10. **CLI** (done: `cli/src/sisim.rs`; in the library
    `Error::InRealization` and `io::read_calibration`).
    - Old form: `sisim --threshold T` keeps its flags and `ind_i`, run by
      the kernel as one continuous threshold whose cdf is the proportion of
      data at or below `T`, with the shared model, SK, default policies and
      linear tails over `T ∓ (1 + |T|)` (the indicators do not depend on
      them). It refuses every full-form flag by name.
    - Full form: as D-077, writing `sim_i` with `--unest`.
      `--gslib-compat` selects `SisimPolicies::gslib()`, the tabulated
      tails' GSLIB rules (D-078), `TableExtent::Gslib` and, with
      `--assign-data`, `KeepClosest` and `ClampToEdge`, overriding those
      flags.
    - Settled while implementing:
      - defaults from GSLIB's parameter and include files: `maxsec` 1
        (`SISIM.PAR`), the secondary variable in column 4 (`SISIM_GS.PAR`),
        `UNEST = −99` (`SISIM.INC`);
      - one `--tmin`/`--tmax` trims the data, the tabulated values (as
        `SISIM.FOR` l. 383) and the gridded secondary values, each behind
        the sentinel guard. A finite negative soft value is missing
        (F-044); NaN and infinities are refused. The prior-means file has
        exactly one column per threshold (`SISIM_LM.FOR` l. 427);
      - `--cdf-from-data` weighs the data equally (no declustering);
      - without `--data` the full form simulates unconditionally, as GSLIB
        does when its data file is absent (`SISIM.FOR` l. 291–296); a
        named file that does not exist is an error;
      - GSLIB `sisim`'s node search has no octants, so `--per-octant` limits
        only the data search (the old form limited nodes too);
      - soft values drawn once per run come from stream `u64::MAX` of the
        seed, which no realization uses (as in the statistical harness);
      - a failed realization is named and its cause kept
        (`Error::InRealization`, D-037);
      - the calibration reader moved into the library, shared with the
        harness.
    - Evidence, end to end and bit for bit against the library's
      configuration built from its types (`cli/tests/sisim.rs`):
      - SI25: the old form under the data search (a datum equal to the
        threshold counts as below it) and the two-part search; RN2 in
        `cli_integration.rs` now checks against the same configuration;
      - SI26: continuous with power and hyperbolic tails, ordinary kriging
        and multiple grids; tabulated tails under `--gslib-compat`, with a
        datum sharing a node and one outside the grid; categorical median
        IK; `--cdf-from-data`; point soft data with Markov–Bayes and
        `maxsec` 2, and without under `--gslib-compat`; gridded secondary
        data with a trimmed value; prior means; usage errors for both
        forms and for the full form's own rules; a failed realization
        named.
    - Unit tests: every full-form flag is in the conflict list; compat's
      selection; the tail parser; `validate`'s rules; `z ≤ t` in the
      proportions.
    - Planted CLI bugs, 13 of 13 caught: compat not overriding the two-part
      flags; the cdf, and the indicators, by `z < t`; negative soft values
      kept; soft draws on stream 0; table weights ignored; GSLIB's tabulated
      rules never chosen; hyperbolic as power; `maxsec` ignored; median IK
      from slot 0; multiple grids ignored; the secondary untrimmed; compat's
      node-table limits ignored. The last is caught only by the unit test,
      because an 8 × 6 single-layer grid never reaches them.
    - Changelog: `CHANGELOG.md` (what changes for the old form).
    - Tests: SI25, SI26.

Later, outside this spec: `sgsim` adopts the table and the plan (D-069,
D-075); a GPU benchmark of the plan's batched solves (D-033, P6); the
exact-stream mode; 3-D fixtures.
