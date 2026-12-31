# Spec: sgsim (sequential Gaussian simulation)

Status: **specified** (grill session 2026-12-10 to 2026-12-23, decisions
D-083 to D-095, finding F-045; D-096 clarifies D-086, D-097 D-090, D-098
D-095's command line, D-099 D-094's test of D-089, D-100 the exact mode's
API, D-101 the `sortem` port's, D-102 the exact mode's orders, D-103 step
12's split); steps 1–11 and 12a of the implementation plan are done
(`simulation::GaussianSimulation` with simple and ordinary kriging, the
locally varying mean, external drift and collocated cokriging, every
caller on it, `transform::ScoreTransform`, which the kernel takes as a
`GaussianTransform`, and every option on the `sgsim` command line; the
statistical fixtures, F-046; the exact mode's stream and arithmetic with
the fixtures without neighbours, F-047; the `sortem` port, F-048; the
exact mode's search orders, F-049). GSLIB
facts are in F-045, read
from `vendor/gslib-2.0/src/SGSIM/SGSIM.FOR` and `SGSIM.INC`.

## Purpose

Bring `simulation::sgsim` to parity with GSLIB 2.0 `sgsim`, closing the
ROADMAP §1 `sgsim` row, and move it onto the kernel shape `sisim` uses:
the covariance lookup table (D-075) and a pure plan followed by a
sequential pass (D-069), so that parallel and GPU execution need no
rewrite of the algorithm.

## Current state

As specified; step 2 removed this code, and `simulation::GaussianSimulation`
(step 1) replaced it.

- `simulation::sgsim` does simple kriging around a given mean, with the
  data and node searches (`search.md`) and the two-part search, through
  the fused `sequential()` loop it shares with the one-threshold
  `simulation::sisim`.
- The random path comes from `SliceRandom::shuffle`, and each deviate from
  `rand_distr::StandardNormal`, which uses a variable number of draws.
- Covariances are evaluated directly; there is no table.
- A node within Euclidean `COINCIDENT` (`1e-10`) of a datum takes the
  datum's value and is not simulated; it is not an informed node, and the
  datum stays in the data search.
- `parallel::realizations` runs realizations in parallel, realization k on
  stream k (D-037).
- CLI: `sgsim` normal-scores the data (`transform::normal_scores`, equal
  weights, ties sharing one score), simulates with mean 0, and
  back-transforms with clamped tails, or linear ones to `--zmin`/`--zmax`.
- Evidence: the exact fixtures check GSLIB's random stream (F-017); the
  statistical fixtures check unconditional and conditional ensembles
  (F-018, D-040).

## Fixed by AGENTS.md and earlier decisions

- Stochastic program: **statistical parity by default** (D-011); exact
  stream parity is opt-in and defined against the double-promoted build
  (D-038).
- GSLIB's silent coercions are errors by default, with named legacy
  policies (`AGENTS.md`, *Legacy behaviour*).
- Realization k depends only on (master seed, k) (D-037); results never
  depend on the thread count (precedence 1).
- The search's divergences stand: exact super-block (D-025), total node
  order (D-026), node-search extent (S10, `TableExtent::Gslib`), the
  two-part search policies (D-028, F-013). The exact mode's
  `SearchOrder::Gslib` reproduces GSLIB's super blocks and orders instead
  (D-102).
- Kriging variances are not clamped; a clearly negative one is an error
  (D-063).
- GPU work only with benchmark evidence (D-033).

## Scope (D-083)

In scope, from `SGSIM.FOR` (F-045):
- the kernel on the covariance table (D-075) and plan/pass (D-069);
- kriging types: simple, ordinary, locally varying mean, external drift,
  collocated cokriging with a secondary grid;
- the multiple-grid random path; both search strategies (`sstrat` 0, 1);
- the transform: declustering weights, a reference distribution, the
  lower and upper tail options, `zmin` and `zmax`.

Also in scope: the exact-stream mode (D-093).

## Decisions

- **Scope** (D-083): the whole of `SGSIM.FOR`.
- **Random stream** (D-084): GSLIB's shape (path uniforms, then one per
  simulated node in path order) on the realization's stream, uniforms in
  (0, 1), deviates by the exact Φ⁻¹.
- **Data at nodes** (D-085): `SGSIM.FOR`'s rule, L1 `0.0001`; two data at
  one node are an error, GSLIB's "later wins" a legacy policy.
- **Failures** (D-086): singular systems, clearly negative variances and
  too few data are errors; GSLIB's handling of each is a legacy policy.
- **OK with few neighbours** (D-087): GSLIB's rule by default, SK below 4
  neighbours, documented and counted.
- **Locally varying mean** (D-088): residuals from each cell's mean; the
  grid in the data's units by default (transformed with them, as GSLIB),
  or already in normal scores by an explicit choice.
- **External drift's variance** (D-089): the correct kriging variance by
  default; GSLIB's, which omits the Lagrange terms, as a legacy policy.
- **External drift, sparse or flat** (D-090): GSLIB's rules by default
  (flat drift: OK; nothing found: N(0, 1)), documented and counted.
- **Collocated cokriging** (D-091): GSLIB's Markov-model system; with
  nothing found, N(ρ·s(x₀), 1 − ρ²) by default and GSLIB's N(0, 1) as
  legacy; one secondary grid for all realizations, or one per realization.
- **Transform** (D-092): GSLIB's table, one row per datum (spikes are
  reproduced), tied data scored at their run's midpoint (GSLIB's first-row
  score as legacy); weights, a reference distribution, GSLIB's tails and
  limits.
- **Exact-stream mode** (D-093): in this plan; ACORN across realizations,
  `gauinv` and `gcum`, every legacy policy, GSLIB's search orders through
  a `sortem` port; values within a solver tolerance measured when the first
  conditional exact fixture exists.
- **Evidence** (D-094): exact no-neighbour cases bit for bit, exact
  conditional cases within the tolerance, statistical cases for every
  feature in the default mode, with mutation checks.
- **API and CLI** (D-095): a configured `GaussianSimulation` mirroring
  `IndicatorSimulation`; the CLI keeps its flags and adds the new options;
  the old `simulation::{sgsim, sisim, DataConditioning, Searches}` and
  `sequential()` are removed.

### Where the owner departed from AGENTS.md's defaults

D-087 (OK below 4 neighbours) and D-090 (external drift in sparse or flat
neighbourhoods) keep GSLIB's fallbacks **on by default**, against
*Legacy behaviour*'s "silent coercions are off by default". The owner
chose this; the fallbacks are made visible instead, documented in the
types and the CLI help and counted in every realization's report.

### Consistency notes

- **Two data at one node** under `sstrat = 0` are an error here (D-085),
  while `sisim` keeps the closer silently (D-070). The cases differ: in
  `sgsim` both data stay in the data search and the node's output would
  be one of two values, while in `sisim` the kept datum replaces both.
- **Unestimated nodes under the legacy too-few-data policy** (D-086) do
  not force the fused loop, unlike `sisim`'s empty pdf (D-069): whether a
  node is skipped depends only on the data search, never on values, so
  the plan can tell.
- **No data file** (settled by the `sisim` precedent, ROADMAP §2 "Missing
  data file"): a file named by `--data` must exist; leaving `--data` out
  simulates unconditionally. Unconditional runs with the transform need a
  reference distribution, as GSLIB stops without one (F-045).

## Requirements

Each requirement is an acceptance criterion; its test is named in the
implementation plan.

- **SG1 (scope).** Every in-scope feature above is reachable from the
  library and the CLI, and each has at least one test against GSLIB
  (a fixture) or, where GSLIB has a defect, against a stated invariant.

### Random stream (D-084)

- **SG2 (path).** Given a realization's stream, the path is
  `gslib_path_with` of its first `N` uniforms (`N` nodes), with the
  multiple-grid offsets when set. Test: the path equals `gslib_path_with`
  on a copy of the stream, with and without a multiple grid.
- **SG3 (draws).** After the path, the stream gives one uniform per
  simulated node in path order, and none to a node holding a datum or left
  unestimated (D-086). Test: with a recording source of uniforms, the
  number drawn is `N + simulated nodes`, and replacing the uniform of
  simulated node j changes only that node and nodes after it in the path.
- **SG4 (deviates).** With nothing found and SK, a node's value is
  `standard_normal_quantile(u)` for its uniform `u`, bit for bit. In the
  default mode a uniform of exactly 0 or 1 from a caller is
  `Error::InvalidInput` naming the node (the exact mode's `gslib_gauinv`
  takes the closed interval, as GSLIB). Test: unconditional, radius below
  the node spacing.
- **SG5 (seeds).** The same (seed, k) gives the same realization for any
  thread count (P1); different k give different streams (D-037). Test: as
  `indicator_realizations_are_identical_for_any_thread_count`.

### Data at nodes (D-085)

- **SG6 (`sstrat = 0`).** Given a datum within L1 `0.0001` of a node, that
  node's output is the datum's value in every realization; the node draws
  no uniform; no later node's system contains it as a node; and the datum
  is found by the data search. A datum at L1 `0.00011` does not fix its
  node. Tests: a datum at offsets `(0.00005, 0.00004, 0)` and
  `(0.00011, 0, 0)`.
- **SG7 (shared node).** Two data within L1 `0.0001` of one node give
  `Error::InvalidInput` naming both rows and the node; under the legacy
  policy the node takes the later datum's value, and both data are found
  by the data search.
- **SG8 (`sstrat = 1`).** D-028's rules and their tests stand; a held datum
  is an informed node and the data search is not used.

### Failures (D-086)

- **SG9 (singular).** A singular system is `Error::SingularSystem` naming
  the node and realization, found before any value is drawn. Under the
  legacy policy the node is drawn from N(`gmean`, 1), and the singular test
  is `ksol`'s. Test: two data at one location, no nugget.
- **SG10 (negative variance).** A variance below `−100·cond(A)·ε·C(0)` is
  `Error::NegativeVariance`; one between that bound and 0 is taken as 0.
  Under the legacy policy any negative variance is 0.
- **SG11 (too few data).** Under `sstrat = 0` with fewer than `ndmin` data
  found, `Error::TooFewData` names the node. Under the legacy policy the
  node is missing in the output, is not a neighbour of any later node, and
  draws no uniform (SG3).
- **SG12 (nothing found).** Under SK, or a locally varying mean, a node
  with no data and no nodes is drawn from N(`gmean`, C(0)), SK with no
  data: N(`gmean`, 1) at the unit sill `sgsim` expects (D-096; the
  exact-stream mode always uses 1, as GSLIB).

### Ordinary kriging (D-087)

- **SG13 (OK).** Under OK, a node with at least 4 data and nodes is drawn
  from N(OK estimate, OK variance), the variance including the Lagrange
  multiplier; one with 1–3 is drawn from N(SK estimate around 0, SK
  variance), and one with none from N(0, C(0)) (D-096; N(0, 1) at the
  unit sill). Each realization reports the
  number of nodes solved by SK. Tests: a node with 3 neighbours gives SK's
  weights, one with 4 OK's (weights summing to 1); the count equals the
  number of such nodes in a small hand-checked case.

### Locally varying mean (D-088)

- **SG14 (estimate).** With a local mean, a node's mean and variance are
  `m(x₀) + Σ wᵢ (yᵢ − m(xᵢ))` and SK's variance, `m` the grid value of the
  cell holding the target, datum or node. With nothing found the node is
  drawn from N(`m(x₀)`, 1). Test: a mean that varies across the
  neighbourhood, checked against a hand-built SK system on the residuals.
- **SG15 (units).** By default the grid is mapped through the data's score
  table exactly as a datum is; with the normal-score option it is used as
  is. With untransformed data both options give the same realization, bit
  for bit. Tests: one per option, and the agreement test.
- **SG16 (inputs).** A datum outside the grid is `Error::InvalidInput`
  naming its row (legacy: clamped to the edge cell); a missing grid value,
  or a grid without exactly one value per node, is `Error::InvalidInput`.

### External drift (D-089)

- **SG17 (variance).** Under external drift a node's variance is
  `C(0) − Σ wᵢ Cᵢ₀ − μ₀ − μ₁·m(x₀)` (`− μ₀` only, where the system solved
  is OK's); under the legacy policy it is `C(0) − Σ wᵢ Cᵢ₀`. Test: a
  hand-built system of 5 neighbours with a varying drift, both policies,
  within `1e-12·C(0)`.
- **SG18 (flat drift).** Under external drift, a node whose neighbours'
  drift values span less than `1e-20` (their own span, D-097) is solved
  by OK, and one with no neighbours is drawn from N(0, C(0)) (D-096;
  N(0, 1) at the unit sill); with 2 or more neighbours of varying
  drift, the full system is solved, however few they are. Each realization
  reports the number of nodes solved without the drift row. Tests: one
  neighbour (OK's weight 1), three neighbours of equal drift (OK's
  weights), two of different drift (the full system), and the count.
- **SG19 (drift inputs).** A datum's drift is its drift column where
  given, else its cell's grid value; a datum outside the grid, a missing
  drift value, or a grid without one value per node is
  `Error::InvalidInput` (legacy for the first: the edge cell).

### Collocated cokriging (D-091)

- **SG20 (system).** Under collocated cokriging, a node's mean and
  variance are those of SK with its neighbours plus the collocated
  secondary, cross-covariance `ρ·C(h)`, secondary variance 1, right-hand
  side ρ; the mean adds the secondary's weight times `s(x₀)`. Test: a
  hand-built system of 4 neighbours, within `1e-12`.
- **SG21 (nothing found).** With no neighbours a node is drawn from
  N(ρ·s(x₀), C(0) − ρ²), the one-equation system; under the legacy policy
  from N(0, C(0)) (D-096; `1 − ρ²` and N(0, 1) at the unit sill). Test: radius
  below the node spacing, both policies, bit for bit against
  `standard_normal_quantile`.
- **SG22 (secondary transform).** The secondary grid becomes normal scores
  by rank with equal weights, times `varred`. Test: a grid of distinct
  values gives `Φ⁻¹((r − ½)/N)·varred` at rank r.
- **SG23 (grids per realization).** One grid serves every realization;
  with `nsim` or more, realization k uses grid k, transformed on its own.
  2 to `nsim − 1` whole grids are `Error::InvalidInput` (legacy: the last
  grid reused, where GSLIB's reference build stops after one more
  realization, F-046); a partial grid, or a missing value, is always
  `Error::InvalidInput`. Tests: one test per case, and realization k
  equal for 1 and 4 threads.

### Transform (D-092)

- **SG24 (table).** The table has one row per datum (or reference row),
  sorted by value, row j's score Φ⁻¹ of the midpoint of its cumulative
  weight interval. Test: 5 values with weights, hand-computed scores within
  `1e-15`; a weight ≤ 0 is `Error::InvalidInput` (legacy: the row dropped).
- **SG25 (ties).** A run of k tied data gets Φ⁻¹ of the midpoint of the
  run's combined interval, and the back-transform of any score in the
  run's range is the tied value. Under the legacy policy a tied datum gets
  GSLIB's `locate`/`powint` score: the run's first row in the interior, the
  mean of two rows at the table's ends. Tests: a run in the interior, one
  at each end, both policies; a round trip of every datum.
- **SG26 (outside the table).** A datum or a local-mean value (data units)
  outside the table's value range is `Error::InvalidInput` naming it;
  under the legacy policy it takes the end row's score.
- **SG27 (tails and limits).** Scores beyond the table back-transform by
  GSLIB's tail options (lower 1, 2; upper 1, 2, 4) with the exact Φ, and
  the result is clamped to `[zmin, zmax]`; `zmin` above the table's
  minimum, `zmax` below its maximum, a power ω ≤ 0 or a hyperbolic ω < 1
  is `Error::InvalidInput`. Tests: each option against the formulas of
  `BACKTR.FOR` at 3 scores; the clamp under the hyperbolic tail.
- **SG28 (no transform).** Without the transform, the data are used as
  normal scores and the output is the simulated scores. An unconditional
  run with the transform and no reference distribution is
  `Error::InvalidInput`.
- **SG29 (spike).** In a realization of data with a run of tied values,
  the proportion of nodes equal to the tied value is within 5 standard
  errors of the run's weight. Test: statistical, 30% of the data tied.

### Exact-stream mode (D-093)

- **SG30 (stream).** In the exact mode, realization 1 uses `Acorn::gslib`
  from the seed and realization k continues the stream where k − 1 ended;
  deviates are `gslib_gauinv(u)`. Test: the RN7 fixtures
  (`sgsim/unconditional`, `sgsim/multiple_grid`) run through the kernel
  equal GSLIB's output bit for bit (after the recipe's widened format).
  The runner is `GaussianSimulation::gslib_stream` (D-100).
- **SG31 (`sortem`).** The port sorts like `SORTEM.FOR` for every input,
  equal keys included. Tests: property tests (the output is a permutation
  in non-decreasing key order); hand-traced cases from the algorithm with
  equal keys; and, through the exact fixtures, the node and data orders.
- **SG32 (orders and table).** In the exact mode the spiral search ranks
  offsets by `sortem` on `−(C − 10⁻¹⁰·h²)` in `ctable`'s loop order, the
  data search sorts super-block-ordered candidates by `sortem` on `hsqd`,
  and the table's extent is `TableExtent::Gslib` with `cova3` beyond it.
  Test: the spiral order of a model with symmetric ties equals the order
  GSLIB's `ctable` produces, read from a conditional exact fixture.
- **SG33 (conditional exact parity).** For each conditional exact fixture
  without `picksup` misses or ties at a search cut, every node's value is
  within the tolerance recorded with the fixture; a fixture with such a
  case is reported, not compared. Tests: the exact fixtures of the
  evidence decision.

### Evidence (D-094)

- **SG34 (exact, no neighbours).** Each (A) fixture of D-094 equals
  gslib-rs's exact mode bit for bit. Mutation check: a wrong tail, a wrong
  tie score, a skipped uniform and a wrong path are each caught.
- **SG35 (exact, conditional).** Each (B) fixture passes SG33.
- **SG36 (statistical).** Each (C) fixture's ensemble means agree within 5
  combined standard errors, and every realization reproduces the data at
  their nodes. Mutation check: dropping the drift row always, ignoring the
  local mean, ignoring the secondary, and a wrong OK variance are each
  caught.

### API and CLI (D-095)

- **SG37 (configuration).** The configuration is built only valid: a
  power structure, an inconsistent grid (local mean, drift or secondary
  without one value per node), an invalid tail or limit, or a policy that
  does not apply is `Error::InvalidInput` at construction. Tests: one per
  rule.
- **SG38 (plan/pass).** `realization` equals the test-only fused loop bit
  for bit, and `parallel::gaussian_realization` equals `realization` for
  1, 2 and 8 threads. Tests: as `sisim`'s SI3 and P1.
- **SG39 (report).** Each realization reports D-087's and D-090's counts,
  and the CLI prints them. Test: SG13's and SG18's cases through the CLI.
- **SG40 (CLI).** Every existing `sgsim` invocation still runs, with the
  same output columns; each new flag reaches the library (end-to-end tests
  bit for bit against the library, as `cli/tests/sisim.rs`);
  `--exact-stream` selects every legacy policy; contradictory flags are a
  usage error.
- **SG41 (removal).** The old functions are gone and no caller is left.

## Implementation plan

Each step is one reviewable PR that passes every check in `AGENTS.md`.
Each lists its requirements, the tests that prove them (with their oracle
or invariant), and the ROADMAP §2 rows it adds. Steps 1, 3 and 11 do not
depend on each other.

1. **Kernel: SK on plan/pass with the table.** `GaussianSimulation` with
   `Simple` kriging (D-095's shape): the stream of D-084
   (`gslib_path_with`, `Open01`, `standard_normal_quantile`), data at nodes
   (D-085), the failures and their legacy policies (D-086), node and
   target covariances from `CovarianceTable::covering` (D-075),
   `parallel::gaussian_realization`, and the fused loop as a test
   reference. The old `simulation::sgsim` stays until step 2.
   - Tests: SG2–SG12 as unit tests; SG5 and SG38 (bit for bit against the
     fused loop; 1, 2 and 8 threads); the table against direct
     evaluation within `4ε·C(0)` (as D-075).
   - ROADMAP §2: "Two data on one node (`sgsim`, `sstrat = 0`)";
     `sgsim` rows for singular systems, negative variances and too few
     data; nothing found with a sill other than 1 (D-096).
   - **Done.** `simulation::gaussian` (`GaussianSimulation`,
     `GaussianConfig`, `GaussianPolicies` with `gslib()`, `GaussianSearch`)
     and `parallel::gaussian_realization`. With the data search, nodes
     left unestimated by the legacy too-few-data policy depend only on the
     data's geometry, so they are found once in `GaussianSimulation::new`
     and every plan knows them. Mutation checks: making a fixed node
     informed, an unestimated node informed, testing one equation with
     `ksol`, drawing a uniform at every position, drawing N(0, 1) with
     nothing found, dropping the L1 test, keeping the first of two data,
     not checking the variance, and flipping the deviate's sign each fail
     at least one test.
2. **Move the callers; remove the old API** (D-095). The `sgsim` CLI (its
   existing flags), `harness/tests/sgsim_stats.rs`, the `kriging_bench`
   example and `parallel.rs`'s tests move to `GaussianSimulation`;
   `simulation::{sgsim, sisim, DataConditioning, Searches}` and
   `sequential.rs` are deleted. CHANGELOG: realizations change for a given
   seed (D-084, D-085), and the removed functions.
   - Tests: `stats_unconditional` and `stats_conditional` still pass
     unchanged (SG36); every existing CLI test still passes (SG40); SG41
     by compilation.
   - Depends on 1.
   - **Done.** The CLI builds a `GaussianSearch` from its existing flags
     (`--per-octant` still limits the node search too) and runs
     `parallel::gaussian_realization` with `random::open_uniforms`, a new
     helper drawing `Open01`. `rand_distr` is no longer a dependency of the
     library. Three of the removed tests whose invariants the new ones did
     not cover move to `simulation::gaussian`: unconditional N(0, 1)
     moments (5 standard errors), bounded searches equal to unlimited ones
     when they cover everything (bit for bit), and the two-part search's
     policies.
3. **Transform** (D-092), pure, in `transform`: a table allowing repeated
   values, midpoint scores for ties and GSLIB's as legacy, weights and a
   reference distribution, the out-of-table rule, power and hyperbolic
   tails, the `[zmin, zmax]` clamp, and GSLIB's `gcum` moved from the
   harness into the library (D-093). `normal_scores` is unchanged.
   - Tests: SG24–SG28, the tail formulas against `BACKTR.FOR`'s
     arithmetic; `nscore`'s D-016 parity unchanged.
   - ROADMAP §2: tie scores (D-092); weight ≤ 0; values outside the
     table.
   - **Done.** `transform::ScoreTransform` (one row per reference value,
     GSLIB's cumulative arithmetic, `ScorePolicies` with `gslib()`:
     `TieScore`, `OnNonPositiveWeight`, `OutsideTable`), `Tail::Power` and
     `Tail::Hyperbolic` on `BackTransform` with their validation, and
     `transform::gslib_gcum` (the harness re-exports it). `NormalScoreTable`
     now accepts repeated values (scores still strictly increasing), as
     GSLIB's `backtr` does; `normal_scores` is unchanged. Notes:
     - a value between two rows is interpolated linearly in score between
       them in both tie modes, as GSLIB: the inverse of the back-transform
       there;
     - under `OutsideTable::NearestEnd` a value outside the range takes
       the nearest end value's score, which is what GSLIB's clamp gives,
       without its `vrgtr(nd)` defect;
     - under GSLIB's tie rule a datum's round trip holds within rounding
       (`powint` lands within an ulp or so of a row's score); under the
       midpoint rule it is exact;
     - `BackTransform::new` rejects a tail whose end score has probability
       0 or 1 in `f64` (the linear tail was 0/0 there, the hyperbolic 0),
       with a regression test;
     - SG28's first half (no transform: the data are scores) is the
       kernel's behaviour since step 1; a transform with no reference rows
       is `Error::InvalidInput` here. The kernel takes the transform with
       the local mean (step 5) and the CLI (step 8).
   - Mutation checks: 13 mutations of the transform (the tie rule, the
     weight policy, the row midpoint, the run's interval, interpolation
     between rows, the outside policy, the power exponent, the hyperbolic
     cap and its lower-tail ban, repeated scores in a table, `gcum`'s
     saturation) each fail at least one test. GSLIB's clamp to the end
     scores could never trigger after the nearest-end substitution, so it
     was removed rather than tested.
4. **Ordinary kriging** (D-087) and the realization report.
   - Tests: SG13; SG39's counts in the library.
   - Depends on 1.
   - **Done.** `GaussianKriging::Ordinary`, `GSLIB_ORDINARY_MIN_NEIGHBOURS`
     (4), and `GaussianRealization::report`, a `GaussianReport` whose
     `ordinary_as_simple` counts the simulated nodes solved by simple
     kriging under OK. Notes:
     - the count includes nodes with no neighbours (drawn from
       N(0, C(0))), as D-087's rule covers them: under OK it is the number
       of simulated nodes not solved by OK. A singular OK system under
       `GaussianSingular::GslibPrior` is not counted: OK's rule applied,
       and GSLIB's prior replaced it (D-086);
     - the system is GSLIB's, in covariances, with the unbias row and
       column scaled to the sill, as `kt3d`'s, which keeps D-055's rank
       test unit-free and changes no weight; at the unit sill it is
       GSLIB's matrix exactly. Under `GaussianSingular::GslibPrior` the
       border is GSLIB's 1s, for `ksol`'s pivot test. The variance is
       `C(0) − Σ wᵢ Cᵢ₀ − μ`, in GSLIB's order;
     - tests: OK's plan with 1–3 data equals SK's bit for bit; with 4–6
       data the weights sum to 1 and the weights and variance equal
       `kriging::ordinary_kriging_solution`'s (variograms, its own
       scaling) within `1e-12`, at a sill of 1.5 with a nugget, under both
       policy sets; the count on a line of nodes whose node search finds
       every earlier node (position p has p neighbours plus the data), for
       every path; nothing found under OK; a singular OK system under both
       policies; the planned and fused loops and 1, 2 and 8 threads give
       the same report.
   - Mutation checks: 10 mutations (the threshold either way, the
     multiplier's term in the variance, the unbias corner, the unbias
     right-hand side, the fallback flag, nothing found uncounted, the pass
     not counting, the legacy prior counted, the multiplier kept as a
     weight) each fail at least one test.
5. **Locally varying mean** (D-088), both units.
   - Tests: SG14–SG16.
   - ROADMAP §2: data outside the grid for the local mean (legacy clamp).
   - Depends on 1 and 3.
   - **Done.** `GaussianKriging::LocalMean(LocalMean)` with
     `LocalMeanUnits::{Data, NormalScores}`, and
     `GaussianPolicies::outside_grid`. The data's units need the data's
     transform, so the kernel now takes it (D-095's "the transform, `None`
     or a normal-score transform"): `GaussianTransform` (a
     `ScoreTransform` and the tails of its back-transform), given by
     `GaussianConfig::with_transform`. With one, `GaussianSimulation::new`
     takes the data in their own units and scores them, a local mean in
     the data's units is scored as a datum is, and every node of a
     realization is back-transformed (GSLIB back-transforms data at nodes
     too, l. 1007–1012); without one, nothing changes. This completes
     SG28 in the library; the CLI keeps its own transform until step 8.
     Notes:
     - the estimate is GSLIB's `cmean`, `Σ wᵢ (yᵢ − mᵢ)` summed from 0
       then `+ m(x₀)`; with no local mean every `mᵢ` and `m(x₀)` is 0 and
       the arithmetic is SK's bit for bit (the existing tests pass
       unchanged);
     - a datum's mean is its cell's by `getindx` (`Grid::clamped_cell`),
       for searched data only: under the two-part search the data are
       nodes, with their node's mean, and the search's own `OutsideGrid`
       governs them;
     - a local mean of the wrong length is `Error::LengthMismatch`, the
       crate's error for a count mismatch (as the indicator kernel's
       gridded inputs), where SG16 says `Error::InvalidInput`;
     - `GaussianKriging` holds the grid, so it is no longer `Copy` and
       `GaussianConfig::kriging` returns a reference;
     - tests: each node against a hand-built SK system on the residuals
       (`kriging::simple_kriging_solution`) within `1e-12`; node
       neighbours' residuals from their own cells; nothing found
       (N(m(x₀), C(0)) at a sill of 2) and GSLIB's prior around m(x₀) for
       a singular system; SG15's three comparisons bit for bit; a mean
       outside the table (error naming the node; the nearest end under
       `OutsideTable::NearestEnd`); SG16's inputs, the legacy clamp's edge
       cell and the two-part search's exemption; a realization with a
       transform equals the back-transform of one of the scored data, bit
       for bit, and a datum at its node comes back exactly; the planned
       and fused loops agree under a local mean.
   - Mutation checks: 13 mutations (a neighbour's mean, the target's mean,
     the mean with nothing found and in GSLIB's prior, a datum's and a
     node's mean, the data-unit scoring, the outside-grid check and its
     scope, the back-transform, the data's scoring, the length check, a
     missing mean) each fail at least one test.
6. **External drift** (D-089, D-090).
   - Tests: SG17–SG19.
   - ROADMAP §2: external drift's variance.
   - Depends on 4 (the OK system and the report).
   - **Done.** `GaussianKriging::ExternalDrift(ExternalDrift)`: OK's
     system plus GSLIB's drift row and column (l. 1437–1453), the drift
     row dropped where the neighbours' drift spans less than
     `GSLIB_FLAT_DRIFT_SPAN` (`1e-20`, l. 1453). `ExternalDrift::new`
     takes the grid's drift and, optionally, the data's; a datum without
     its own takes its cell's, by `getindx` under
     `GaussianPolicies::outside_grid` (l. 594–604). The variance is
     D-089's by default, `DriftVariance::GslibOmitsMultipliers` GSLIB's
     (`GaussianPolicies::drift_variance`). `GaussianReport::without_drift`
     counts the nodes solved without the drift row: flat neighbours and
     no neighbours. Notes:
     - as OK's unbias row, the drift row is scaled here, to
       `C(0) / max |drift|`, so the rank test does not depend on the
       drift's units and no weight changes; the legacy policy keeps
       GSLIB's unscaled row, so a small drift (`1e-4`) fails GSLIB's
       absolute pivot test (`1e-7`) and draws its prior, as in GSLIB;
     - GSLIB starts the span's minimum and maximum at ±999999
       (l. 1438–1439), so equal drifts beyond them keep the drift row and
       the system is singular; the span here is the drift's own (D-097,
       not asked);
     - nothing found draws from N(0, C(0)), as SK with no data (D-096,
       which this extends to external drift; GSLIB's N(0, 1) at the unit
       sill, D-090);
     - GSLIB's `gmean` is 0 under external drift (l. 936–940), so GSLIB's
       prior for a singular system is N(0, 1) here too, and not counted
       (the drift row was there);
     - a drift of the wrong length, or a data drift without one value per
       datum, is `Error::LengthMismatch`, as step 5's local mean; a
       missing or non-finite value is `Error::InvalidInput` naming the
       node or row (GSLIB takes the cell's value for a datum whose column
       holds −99, l. 597–603: a ROADMAP §2 row);
     - SG17's and D-089's citation "l. 1455" for the flat test is l. 1453
       (corrected in D-089);
     - tests: 5 neighbours against GSLIB's unscaled system solved by LU,
       under both variances and GSLIB's policies, within `1e-12·C(0)`,
       the weights summing to 1 and reproducing the target's drift; the
       weights unchanged by drift units from `1e-9` to `1e9`; GSLIB's
       prior for a small drift under GSLIB's policies; one neighbour (OK's
       weight 1, variance `2(C(0) − c)` or GSLIB's `C(0) − c`), three of
       equal drift (`kriging::ordinary_kriging_solution`), two of
       different drift (the weights the constraints fix); the count on a
       line (2 with a varying drift, every node with a flat one, also
       beyond ±999999), nothing found (N(0, C(0)) bit for bit, counted),
       0 under SK; SG19's inputs (a datum's own drift, its cell's, an
       outside datum, GSLIB's edge cell, missing, NaN and short inputs);
       a singular system (an error, GSLIB's prior under its policies); the
       planned and fused loops, and 1, 2 and 8 threads, agree under
       external drift.
   - Mutation checks: 22 mutations (the drift row never added or never
     dropped, no unbias row, D-087's rule applied, GSLIB's ±999999 span,
     the multipliers never or always subtracted or the drift's omitted,
     the target's drift, the row's scaling in either mode and of the
     matrix or right-hand side, the count with nothing found and its
     increment, a datum's own drift and its cell, both length checks,
     missing and non-finite values, the outside-grid policy) each fail at
     least one test.
7. **Collocated cokriging** (D-091), with the secondary's rank transform
   and the grids per realization.
   - Tests: SG20–SG23.
   - ROADMAP §2: cokriging with nothing found; the number of secondary
     grids; the partial-grid defect.
   - Depends on 1 and 3.
   - **Done.** `GaussianKriging::Collocated(Collocated)`: SK with the
     neighbours plus the node's secondary score under the Markov model
     (l. 1458–1472, 1530–1534). `Collocated::new(grids, correlation,
     varred)` ranks each grid into normal scores on its own,
     `Φ⁻¹((r − ½)/N)·varred`, ties sharing their run's midpoint (D-092).
     `Collocated::grid_for` gives realization k's grid: the only one, or
     grid k; too few is an error, `OnTooFewGrids::ReuseLast` GSLIB's.
     `GaussianPolicies` gains `too_few_grids` and
     `collocated_nothing_found` (`CollocatedNothingFound`). Notes:
     - **the realization's index:** `GaussianSimulation::realization`,
       `realization_with` and `parallel::gaussian_realization` now take
       `k` (from 0), which picks the secondary grid under collocated
       cokriging and is ignored otherwise, so realization k's grid is
       fixed by k and parallel batches stay deterministic (D-037, D-091).
       The weights do not depend on the secondary's values, only on `ρ`,
       so plans (`plan_at`) take no index; only the pass reads the grid;
     - the estimate is GSLIB's `cmean + s(na+1)·lvm` (l. 1532), added
       after the neighbours' sum; with no secondary its weight and score
       are 0 and the arithmetic is unchanged bit for bit;
     - nothing found solves the one-equation system (weight `ρ`, variance
       `C(0) − ρ²`), D-091's `1 − ρ²` at the unit sill; GSLIB's legacy is
       SK with no data, N(0, C(0)), GSLIB's N(0, 1) at the unit sill, as
       D-096 (the exact mode, step 10, uses 1);
     - GSLIB's prior for a singular system ignores the secondary too
       (`cmean = gmean = 0`, l. 1505);
     - a grid of the wrong length is `Error::LengthMismatch` (as steps 5
       and 6); a partial grid in a file, and the count against `nsim`
       before running (`grid_for(nsim − 1)`), are the CLI's, step 8;
     - `ρ` outside `[−1, 1]` and a `varred` that is not finite and
       positive are `Error::InvalidInput` (GSLIB checks neither; not
       asked: a correlation outside `[−1, 1]` is not a valid model,
       `AGENTS.md` *Explicit failures*);
     - tests: the first node of a path against the Markov system solved
       by LU (weights, the secondary's weight, variance, the realized
       value) within `1e-12`; `ρ = 0` is SK within `1e-14`; nothing found
       under both policies and GSLIB's, bit for bit; the rank scores bit
       for bit, ties (−0 and +0 together) and `varred`; one grid for
       every realization, grid k for realization k (equal to that grid
       alone), too few grids (an error naming the realization; GSLIB's
       reuse), `grid_for`, wrong lengths, missing and NaN values, the
       parameters; a singular system under both policies; the planned and
       fused loops; batches with 1, 2 and 8 threads equal the sequential
       realizations, grid k each.
   - Mutation checks: 24 mutations; 23 fail at least one test (the
     secondary's weight, score, row, variance, right-hand side and
     cross-covariances, its term in the variance, both nothing-found
     policies, the rank scores' midpoint, ties, signed zeros, `varred` and
     ranks, the grid choice in each case, the length and parameter checks,
     non-finite values). The survivor scales only the upper triangle's
     cross-covariance, which the Cholesky solve does not read.
8. **CLI: every new option** (D-095): kriging types, grids, transform
   options, tails, `--multiple-grid`, writing the table, `--unest`,
   `--gslib-compat`, the counts printed.
   - Tests: SG39 and SG40, end to end bit for bit against the library (as
     `cli/tests/sisim.rs`); a mutation check of the flag wiring.
   - Depends on 2–7.
   - **Done.** `cli/src/sgsim.rs` builds the `GaussianConfig` and
     `GaussianSearch` the flags document (D-095, D-098): `--kriging
     simple|ordinary`, `--local-mean` (with `--local-mean-col`,
     `--local-mean-units`), `--drift` (`--drift-col`, `--data-drift-col`),
     `--secondary` (`--secondary-col`, `--correlation`, `--varred`); the
     transform from the data with `--weight-col`, or from `--reference`
     (`--reference-value-col`, `--reference-weight-col`), with
     `--lower-tail`/`--upper-tail` towards `--zmin`/`--zmax`, or
     `--no-transform`; `--write-table`, `--multiple-grid`, `--unest`,
     `--gslib-compat`. `--data` is optional. Notes:
     - the CLI now uses GSLIB `sgsim`'s transform (D-092) in place of
       `nscore`'s, so a given seed gives different values than before,
       and one datum is too few for the table, as in GSLIB; the existing
       test of octants in the node search runs with `--no-transform`;
     - every value column read passes the sentinel guard and the data's
       trimming limits (D-098), so a missing grid value is the library's
       error naming the node;
     - a partial secondary grid is an error naming the file, and so is a
       count of grids that leaves a realization without one, before any
       realization runs (`Collocated::grid_for(nsim − 1)`);
     - the counts (SG39) are printed on standard output after the run,
       one line per realization, under ordinary kriging and external
       drift only;
     - `--gslib-compat` selects `GaussianPolicies::gslib()`,
       `ScorePolicies::gslib()`, GSLIB's node-table limits and, with
       `--assign-data`, the two-part search's legacy policies, as
       `sisim`'s; `--exact-stream` is step 13;
     - tests (`cli/tests/sgsim.rs`): the existing flags (simple kriging,
       linear or clamped tails, the two-part search), ordinary kriging and
       external drift with their counts printed (some nodes, not all, in
       every realization; the data's drift from their cells or their
       column), the local mean in both units, cokriging with one grid and
       with a grid per realization, too few grids (refused before any
       file is written; reused under `--gslib-compat`), a partial grid,
       data weights with power and hyperbolic tails and the table written
       (bit for bit), a reference distribution trimmed by `--tmin` with
       its weights, `--no-transform` with and without data, an
       unconditional run from a reference distribution, `--gslib-compat`
       with unestimated nodes written as `--unest` and multiple grids, a
       missing grid value (refused by the guard, then named by node), and
       20 contradictory or incomplete combinations as usage errors; each
       run's `sim_i` equals the library's bit for bit; unit tests of
       `validate` and of `--gslib-compat`'s policies and searches.
   - Mutation check: 25 mutations of the flag wiring, each failing at
     least one test: the local mean's units and column, the data's drift
     column, `--varred` and the correlation's sign, each of
     `--gslib-compat`'s parts (kernel policies, transform policies, node
     table, two-part search), `--multiple-grid`, each tail option, the data
     and reference weights, the reference's trimming, each count and
     printing counts for other kriging, `--unest`, `--kriging ordinary`,
     the grid-count check before running, a partial grid accepted, the
     table's column order, and grid values left untrimmed.
9. **Recipe and statistical fixtures** (D-094 C). The oracle recipe's
   `sgsim` case gains D-094's parameters; every fixture is regenerated
   and its outputs must stay byte-identical (R3); then the new
   statistical cases and their harness tests, with the legacy policies
   where the defaults depart (D-089, D-091, D-092) and the default's
   invariant tests.
   - Tests: SG29, SG36; mutation checks with counts in a finding.
   - Depends on 3–7 (the harness calls the library).
   - **Done.** The recipe's `sgsim` case (`oracle-case/src/sgsim.rs`)
     takes the kriging type with its secondary file, column, `colocorr`
     and `varred`, the weight and the data's secondary columns, the
     transform with a reference file and columns, the tails and their
     limits, `sstrat` and `noct`. Every fixture was regenerated and its
     outputs stayed byte-identical (R3, F-046). Eight new statistical
     cases, each 16 × 16 nodes with N = 100:
     - `stats_ok`, with a nugget so that OK's multiplier matters (F-046);
     - `stats_two_part`;
     - `stats_local_mean` and `stats_drift`, on `secondary_on_grid`;
     - `stats_collocated`, with a grid per realization;
     - `stats_multiple_grid`;
     - `stats_reference`: declustering weights falling as values rise,
       a power lower tail and a hyperbolic upper tail;
     - `stats_spike`: 30% of the data tied.

     Four new data suites back them (`xtask/src/data.rs`, seeds 23–26).
     `harness/tests/sgsim_stats.rs` compares each case's ensemble means,
     and those of the two existing cases, with gslib-rs's within 5
     combined SE, and checks that every datum is reproduced at its node
     in every realization. The statistics are in the output's units:
     - the variogram along x and along y at lags 1–6;
     - the proportions below the deciles (with the transform, the
       transform distribution's own);
     - the correlation with the realization's secondary grid;
     - the proportion at the tied value.

     gslib-rs runs its defaults there, except D-089's, D-091's and
     D-092's legacy policies. Notes:
     - the defaults' invariants are three tests:
       - external drift's variance by exchangeability of the truth and a
         realization (D-099, replacing D-094's "model's variogram",
         which cannot test it, F-046);
       - collocated cokriging with nothing found, against
         `E[(y − ρs)²] = 1 − ρ²` and slope ρ;
       - the spike's proportion against the run's weight (SG29).

       GSLIB's rules fail the first two. GSLIB's tie score is at
       −4.1 SE in the third, so that test checks only the default;
     - GSLIB's reuse of the last secondary grid lasts one realization
       under the reference build: the next read aborts the run (F-046).
       `OnTooFewGrids::ReuseLast` documents this;
     - mutation check: 16 kernel and transform mutations (F-046). Each of
       SG36's four is caught: the drift row always dropped, the local
       mean ignored, the secondary ignored, and OK's variance without
       its multiplier. So are the secondary value at the node, grid 1
       for every realization, OK solved as SK, assigned data left
       uninformed and reference weights ignored, and each default
       replaced by GSLIB's rule where its invariant separates them.
       Not caught at N = 100: GSLIB's simple kriging below 4 neighbours
       (rare here), the multiple grid, the tails and the default's tie
       score. The exact fixtures (`multiple_grid`, step 10's (A) cases)
       and the transform's unit tests cover those.
10. **Exact mode, part 1: the stream** (D-093). ACORN as one stream across
    realizations, a sequential runner, `gslib_gauinv` and `gcum`, every
    legacy policy, and N(`gmean`, 1) with nothing found whatever the sill
    (D-096). The (A) fixtures of D-094.
    - Tests: SG30, SG34; the RN7 fixtures through the kernel, bit for
      bit.
    - Depends on 3, 9.
    - **Done.** The library gains three pieces (D-100, not asked):
      - **`transform::NormalArithmetic { Exact, Gslib }`.**
        `ScoreTransform::with_arithmetic` builds a table in GSLIB's
        arithmetic: rows scored with `gslib_gauinv`, tail probabilities
        with `gslib_gcum`, and the back-transform is `backtr`'s `locate`
        and `powint`, unfused. `GaussianConfig::with_arithmetic` draws the
        deviates with `gauinv`; a transform in the other arithmetic is an
        error. Both arithmetics now total the weights in input order, as
        GSLIB.
      - **`NothingFoundVariance::GslibUnit`**, in
        `GaussianPolicies::gslib()`: N(`gmean`, 1) with nothing found
        whatever the sill (D-096).
      - **`GaussianSimulation::gslib_stream(seed)`**: realizations in
        order from one ACORN stream, ending after a failure.

      Four (A) fixtures join `unconditional` and `multiple_grid`:
      `exact_ties`, `exact_reference` (with a sill of 2.5),
      `exact_hyperbolic` (zmax clamps 15 values) and `exact_local_mean`
      (a local mean in the data's units, a quarter of it at tied values,
      so that the tie score is visible). Two data suites back them
      (`ties_on_grid`, `mean_on_grid`, seeds 27–28). Every existing
      fixture stayed byte-identical (R3). `harness/tests/sgsim.rs` runs
      every exact case through the kernel's exact mode, and all 9000
      values equal GSLIB's bit for bit (SG30, SG34). It keeps the RN7
      prediction from the building blocks as an independent check.
      Mutation check: 22 mutations, 21 caught, covering wrong tails
      (7), wrong tie scores (2), the arithmetic (5), skipped or extra
      uniforms (4) and wrong paths (3). The one not caught, the
      interior's `locate` convention, never changes a value in these
      fixtures; a unit test catches it (F-047). The new unit tests
      catch ten mutations on their own.
11. **`sortem` port** (D-093).
    - Tests: SG31's property tests and hand-traced cases with equal keys.
    - **Done.** `sort::gslib_sortem` gives the order in which `SORTEM.FOR`
      leaves its keys (D-101, not asked). It is tested on the traced
      cases with equal keys (`−0` and `+0` among them) and by property
      tests: a permutation in non-decreasing key order, and for distinct
      keys their only order. A one-off reference run of the vendored
      `SORTEM.FOR` matched it on 5509 inputs, 4783 with ties (F-048).
      F-048 also finds that the random path's ties need the port, so
      step 12 includes the path.
12. **Exact mode, part 2: GSLIB's orders.** The spiral and data-search
    orders by the port, `TableExtent::Gslib`, the transform's and the
    secondary's tie orders, and the random path's equal keys (F-048); the
    (B) fixtures; the solver tolerance measured and justified in a
    finding, and recorded with the fixtures. In two PRs (D-103, not
    asked).
    - Tests: SG32, SG33, SG35.
    - ROADMAP §2: "Node-search order (`sgsim`)" gains its legacy policy.
    - Depends on 10, 11.

    **12a. The library's orders.** **Done.** `GaussianSearch::order`
    selects `SearchOrder::Gslib { super_blocks }`, which takes GSLIB's
    candidates in GSLIB's arithmetic and sorts them with the port (D-102,
    not asked):
    - `setrot`, `sqdist` and `cova3` ported with their π literals,
      unfused;
    - `ctable`'s spiral (`NodeSearch::gslib`);
    - `setsupr`, `picksup` and `srchsupr` (`search::GslibSuperBlock`,
      `DataSearch::select_gslib`), so `picksup`'s misses are reproduced
      too;
    - the random path, the transform's table under
      `NormalArithmetic::Gslib`, and the secondary's ranks
      (`Collocated::with_arithmetic`), all sorted by the port.

    The kernel refuses a secondary scored in another arithmetic than the
    configuration's, and under `KeepLast` fixes data at nodes in
    `setsupr`'s order, as GSLIB does. The path functions now return `Result`, and `−0` and
    `+0` form one run in `ScoreTransform` (a fix). A one-off run of the
    vendored routines matched the ports bit for bit, and every order:
    - 2700 `setrot` entries and 600 `sqdist` values;
    - 3000 `cova3` values;
    - 40 spiral tables;
    - 600 data-search targets.

    The unit tests pin cases from it. Mutation check: 19 mutations, all
    caught (F-049). The fixtures and SG32's, SG33's and SG35's harness
    tests are 12b.

    **12b. The (B) fixtures and the tolerance.** The recipe's debug file,
    for `ctable`'s order (SG32); the nine (B) fixtures; the solver
    tolerance's finding; the harness tests SG32, SG33 and SG35, with the
    exact cases on `SearchOrder::Gslib`; and ROADMAP §2's rows checked
    against them.
13. **`--exact-stream` and the docs.** The CLI flag; README; CHANGELOG;
    ROADMAP §1's `sgsim` row; this spec's status set to implemented;
    `rng.md` step 5 marked done.
    - Tests: SG40's `--exact-stream` case end to end.
    - Depends on 8, 12.

Nothing is blocked on `TODO(parity-verify)`: every GSLIB fact used here is
read from the source (F-045). The one open number, step 12's solver
tolerance, waits on evidence, not on a decision.
