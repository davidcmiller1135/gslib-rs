# Integration plan and handoff

The single entry point for picking up this project. It sequences all remaining
work and names the specs that still have to be written before code. Rules:
`AGENTS.md`. What is ported and what diverges: `docs/ROADMAP.md`. Decisions
and findings: `docs/spec/decisions.md`.

## 1. State at handoff (2026-12-10)

- **`main` holds all work to date.** PR #4 (the harness, missing values,
  search, parallelism, the RNG building blocks, `sgsim` statistical
  parity), PR #5 (directional `gamv`), PR #7 (`kt3d` completeness), PR #8
  (the `sisim` spec), PR #9 (`sisim` steps 1–8 and the `gamv` moments
  fix), PR #11 (`sisim` steps 9 and 10: `sisim_gs`, `sisim_lm` and the
  CLI) and the lock-file update that replaced yanked crates are merged.
  The `sisim` spec is implemented.
- **Checks are local** (D-053): there is no CI. Every check in `AGENTS.md`
  passes, with 85 reference fixtures (`oracle status`: none from an older
  recipe), 22 synthetic data suites, decisions D-001…D-082 and findings
  F-001…F-044. `Cargo.lock` is part of the recipe: updating it means
  regenerating every fixture and checking the outputs are byte-identical
  (R3). With several packages, `cargo update -p` can pick an old version
  for one of them (it chose serde 1.0.102); update one at a time, or pin
  with `--precise`, and read the lock diff.

### Milestones

| # | Milestone | State |
|---|---|---|
| M0 | Foundations | done |
| M1 | Merged on GitHub | done; no CI, by decision (D-053) |
| M2 | Missing values handled correctly | done (F-011) |
| M3 | Variograms match GSLIB | `gamv` done: directions, every variogram type, several variables, indicators, 17 fixtures (F-027); centred lag moments for types 3, −3, 4 (D-080, F-041). `gam` and `varmap` remain (no spec yet) |
| M4 | Kriging matches GSLIB | `kt3d` done (`docs/spec/kt3d.md`). Left: the IK-type distribution (with `ik3d`), `cokb3d` (D4), fixed-format output (with the `.par` adapter, D5) |
| M5 | Simulation matches statistically | `sgsim` statistical parity (F-018) and GSLIB's stream (F-017). `sisim`: hard data, point soft data with Markov–Bayes, gridded secondary data (`sisim_gs`) and prior means (`sisim_lm`) match GSLIB (six exact fixtures bit for bit, nine statistical ones), with a CLI for every form (spec implemented). `sgsim`'s ten statistical fixtures cover every kriging type, the two-part search, the multiple grid and the transform (`docs/spec/sgsim.md` step 9, F-046), and its exact mode reproduces GSLIB bit for bit where nothing is searched: six fixtures, with ties, a reference, every tail and a local mean (step 10, F-047). Its search orders, `SearchOrder::Gslib`, match the vendored routines (step 12a, F-049). Open (specified in `docs/spec/sgsim.md`, steps 12b–13): 3-D fixtures (stock builds are 2-D; need a recorded patch), the optional exact-stream modes |
| M6 | Drop-in for GSLIB users | not started: `.par` files and a compatibility mode, `declus`, finishing `nscore`/`backtr` |
| M7 | Every GSLIB program | not started: `ik3d`, `cokb3d`, the rest (`sisim` done) |
| M8 | Beyond GSLIB | parallel kriging, variograms, realizations, and planned `sisim` realizations (3.7× on 4 cores); optional GPU benchmark and roadmap §5 remain |

**Specs still to write (grill sessions):** `.par` files and the
compatibility mode (D5); then `declus` and `ik3d` (which also takes `kt3d`'s
IK-type distribution, D-054). `postik` must decide `beyond`'s tabulated
forward direction (D-078).

### Where `sisim` stands (`docs/spec/sisim.md`, D-068…D-082, F-037…F-044)

- **Done (all ten steps):** `ccdf` (`beyond`, `ordrel`, the categorical
  draw); `simulation::indicator` (configuration and validation); the
  covariance table; `simulation::IndicatorSimulation` (fused reference
  loop, then plan and pass with `parallel::indicator_realization`); six
  exact fixtures; nine statistical fixtures (hard data; soft data with and
  without Markov–Bayes; `sisim_gs/stats_gs`, `sisim_lm/stats_lm`); every
  `sisim` legacy policy in `SisimPolicies::gslib()`; the CLI
  (`cli/src/sisim.rs`): `sisim --threshold` on the new kernel (same flags
  and `ind_i`) and the full form writing `sim_i`, with `--gslib-compat`,
  each checked bit for bit against the library (`cli/tests/sisim.rs`).
  Step 9 settled D-082 (a node's prior means must be a distribution).
  `CHANGELOG.md` lists what changes for the old form.
- **Left, outside the spec:** a GPU benchmark of the batched solves
  (D-033); `sisim`'s exact-stream mode; 3-D fixtures. The old
  one-threshold kernel `simulation::sisim` was removed by the `sgsim`
  plan's step 2 (D-095).
- **`sgsim` spec** (`docs/spec/sgsim.md`, grill session 2026-12-10 to
  2026-12-23): decisions D-083 to D-103 and findings F-045 to F-049 cover
  the whole of `SGSIM.FOR` on the covariance table and plan/pass, plus the
  exact-stream mode, in 13 steps. Steps 1–11 and 12a are done: the kernel
  `simulation::GaussianSimulation` (simple and ordinary kriging, with
  GSLIB's simple kriging below 4 neighbours counted in each realization's
  `GaussianReport`, the locally varying mean in either units, external
  drift, with GSLIB's ordinary kriging for flat drift counted too, and
  collocated cokriging with a secondary grid per realization, the
  realization's index passed to `realization`; with a
  `GaussianTransform` it scores the data and back-transforms) and
  `parallel::gaussian_realization`; the `sgsim` CLI, the harness and the
  `kriging_bench` example use it, and the old `simulation::{sgsim, sisim}`
  and `sequential.rs` are gone; GSLIB's transform
  (`transform::ScoreTransform`, power and hyperbolic tails, `gslib_gcum`)
  is in the kernel. The `sgsim` CLI (`cli/src/sgsim.rs`) exposes every
  option (D-095, D-098: kriging types and their grids, the transform's
  weights, reference, tails and table, `--no-transform`,
  `--multiple-grid`, `--unest`, `--gslib-compat`) and prints the counts;
  each run is checked bit for bit against the library
  (`cli/tests/sgsim.rs`). The oracle recipe takes every `sgsim`
  parameter, and eight new statistical fixtures compare each feature
  with GSLIB (`harness/tests/sgsim_stats.rs`), with the defaults that
  depart from GSLIB tested against their invariants (D-099). F-046
  records the mutation counts and a GSLIB crash when a secondary file
  runs out a second time. The exact mode's first part (step 10, D-100):
  `NormalArithmetic::Gslib` gives GSLIB's `gauinv`, `gcum` and `backtr`;
  `NothingFoundVariance::GslibUnit` gives its N(`gmean`, 1); and
  `GaussianSimulation::gslib_stream` runs one ACORN stream across
  realizations. Six exact fixtures without neighbours run through it and
  equal GSLIB bit for bit (`harness/tests/sgsim.rs`, F-047). Step 11
  ported GSLIB's `sortem` (`sort::gslib_sortem`, D-101), checked by hand
  traces and property tests and confirmed against the vendored source on
  5509 inputs (F-048). Step 12a (D-102, D-103) added the exact mode's
  search orders: `SearchOrder::Gslib` takes GSLIB's spiral and
  super-block candidates in GSLIB's arithmetic, with `picksup`'s misses,
  and sorts them, the path, the transform's table and the secondary's
  ranks with the port. It matches a run of the vendored routines bit for
  bit (F-049).

**Suggested next steps:** (A) the `sgsim` plan, step 12b (the recipe's
debug file, the conditional exact fixtures, the solver tolerance and
SG32, SG33, SG35); (B) the `ik3d` spec, reusing `ccdf` and
`simulation::indicator`; (C) the `.par` adapter and the compatibility mode
(D5); (D) a fixture with a wide dip tolerance, to confirm F-024.

## 2. GitHub and checks

- **There is no CI, by the owner's decision** (D-053, 2026-11-28).
  `.github/workflows/ci.yml` was removed. Before a change is merged, every
  check in `AGENTS.md` is run locally, and the PR says which were run and
  which were not (`AGENTS.md`, *Report honestly*).
- **Dependabot** still opens weekly crate-update PRs, which run on GitHub's
  side at no cost. Run the checks locally before merging one. Its GitHub
  Actions updates were removed along with the workflow, so its PR #2
  (`actions/checkout`) is obsolete and can be closed.
- **Owner housekeeping:** delete the merged or stale branches `master`,
  `docs/agent-rules` and `ccr-af700c64-3iveok`. Agent sessions cannot
  delete branches.

## 3. Setting up a new session

- **Toolchain:** pinned in `rust-toolchain.toml` (1.97.0); rustup installs it
  on first use. The MSRV is 1.89: check it with `cargo +1.89 test
  --workspace` (`rustup toolchain install 1.89 --profile minimal` first).
- **gfortran** is needed only to regenerate fixtures, not to run tests. The
  tests use the committed fixtures. To install it:

  ```sh
  apt-get update && apt-get install -y gfortran
  ```

  The recipe records gfortran 13.3.0. A different version is allowed, but it
  is recorded in each fixture's provenance, and its outputs must be compared
  with the committed ones before they are committed (R3).
- **cargo-deny** is needed only for `cargo deny check`: `cargo install
  cargo-deny --locked`.
- **First commands:**

  ```sh
  cargo test --workspace
  cargo xtask oracle verify-source
  cargo xtask oracle status
  ```

## 4. Work queue

Steps are in dependency order. Each is one reviewable PR. **Spec first**
marks work whose decisions are not yet recorded: run the project `grill-me`
skill on it before writing code. Steps without that mark already have a spec
and acceptance tests named in it.

### Phase A: close out the current PR

| # | Work | Spec | Depends on |
|---|---|---|---|
| A2 | **Done.** PR #4 merged (2026-11-28). CI dropped (D-053) | §2 above | |

### Phase B: missing values (every later program reads data through this)

| # | Work | Spec | Depends on |
|---|---|---|---|
| B1 | **Done.** Extraction API: `Trimming`, `NonFinite`, `GslibData::extract`, `samples` with row indices | `missing-values.md` step 1 (M1, M4, M5, M7, M9) | A2 |
| B2 | **Done.** Row-aligned writing: `with_optional_column` | step 2 (M3, M8) | B1 |
| B3 | **Done** (`--unest` deferred to the first row-aligned output). CLI flags and the sentinel guard | step 3 (M6) | B1, B2 |
| B4 | **Done** (F-011). Parity fixtures with trimming (`nscore`, `gamv`, a limit equal to a datum) | step 4 | B1 |

### Phase C: finish the harness plan

| # | Work | Spec | Depends on |
|---|---|---|---|
| C1 | **Done** on PR #5 (F-027): directional `gamv` and the other nine variogram types, with fixtures. | `docs/spec/gamv.md` | A2 |
| C2 | **Done** (`docs/spec/search.md`, D-024…D-028, all six steps, with CLI flags). Search neighbourhood: data search with brute force and an exact super-block, `kt3d` debug fixtures, `sgsim` node search and two-part search (plan steps 1–6) | `docs/spec/search.md` | A2 |
| C3 | **Done** (F-015, D-035): `kt3d` harness step 7, simple and ordinary point kriging, with the search checked through `kt3d`'s debug output; the `picksup` miss confirmed | `harness.md` step 7 | — |
| C4 | **Done** (`docs/spec/kt3d.md`, D-054…D-067, F-028…F-036): block support, polynomial and external drift, LVM SK, trend estimation, cross-validation and jackknife, `OnSingular` and the other UNEST paths, the `krige` CLI subcommands with `--gslib-compat`. Deferred: the IK-type distribution (to D3) | `docs/spec/kt3d.md` | C3 |
| C5 | **Spec done** (`docs/spec/rng.md`, D-036…D-039); **steps 1–4 done** (F-017: ACORN, path and `gauinv` bit for bit against GSLIB): ChaCha8 by default with realization k on stream k; ACORN, GSLIB's path and `gauinv` as checked building blocks; an `sgsim` exact mode, now specified (`docs/spec/sgsim.md` D-093, steps 10–13) | `docs/spec/rng.md` | A2 |
| C6 | **Done** (F-018, D-040): `sgsim` statistical parity (harness step 8), unconditional and conditional, within 5 SE of GSLIB and of the model; each feature's case from `docs/spec/sgsim.md` step 9 (F-046) | `harness.md` step 8 | — |
| C7 | **Spec done** (`docs/spec/parallelism.md`, D-029…D-033); **steps 1–4 done**: `rayon` in an opt-in `parallel` module; parallel kriging over targets; exact pair pruning and a fixed-block parallel variogram; parallel realizations after C5; GPU only with evidence | `docs/spec/parallelism.md` | C2 step 2 (done); realizations also need C5 |

### Phase D: remaining parity (ROADMAP §1, suggested order)

Each item is **spec first**, except where noted.

| # | Work | Notes |
|---|---|---|
| D1 | `declus` | cell-size scan, origin offsets; deterministic, fixture-friendly |
| D2 | `nscore`/`backtr` completion | reference distribution, power/hyperbolic tails, writing the transformation table, despiking as a legacy policy, CLI subcommands |
| D3 | `ik3d`; multi-threshold `sisim` | `sisim`: **done**, all ten steps (`docs/spec/sisim.md`; see §1). `ik3d` still spec first; it reuses `ccdf` (`ordrel`, `beyond`) and `simulation::indicator`'s types |
| D4 | `cokb3d` | ordinary/collocated cokriging; check of the linear model of coregionalisation |
| D5 | `.par` adapter / GSLIB-compatibility mode | the one place that selects every legacy policy (D-020, D-021, D-023, `OnSingular`) |
| D6 | the rest: `gam`, `varmap`, `trans`, `addcoord`, `draw`, `histsmth`/`scatsmth`, `bicalib`, `postik`/`postsim`, `anneal`, `lusim`, `gtsim`, `pfsim`, `ellipsim`, plotting programs | one at a time, each with its own fixtures |
| D7 | **Audit: implicit state machines** (owner, D-064) | look for configuration that is a bag of flags or modes whose valid combinations live only in `if` chains (CLI flag groups, simulation options, policy structs) and move them into types where it pays; a guideline, not a hard rule |

### Phase E: beyond GSLIB

`docs/ROADMAP.md` §5. Not started. The architecture direction in §4 applies
throughout: functional core, imperative shell, domain types.

## 5. Open provenance items (ROADMAP §6)

These must be checked against the vendored source or a fixture before code
relies on them:

- `sortem`'s order of equal tabulated values with different weights
  (`ccdf::ReferenceDistribution` keeps input order).
- `sasim` schedule parameters and objective normalisation.

## 5a. Resolved: `gamv` correlogram bound (2026-11-30)

`correlogram_is_bounded` failed on rare random cases where a lag's values
are nearly equal: GSLIB's one-pass moments cancel there. Fixed by D-080
(`gamv.md` step 7): centred co-moments by default, GSLIB's arithmetic as
`MomentArithmetic::GslibOnePass`. Both saved cases are committed as
regressions.

## 6. Rules for the next session

- Read `AGENTS.md` first. It wins over this plan where they conflict.
- Specs are written with the project `grill-me` skill: one question at a
  time, a recommendation each time, and the decision recorded at once.
- GSLIB facts come from `vendor/gslib-2.0/src/`, cited by file and routine,
  or from a fixture. Never from memory.
- Never edit generated fixtures. Change `case.toml` or the recipe, commit,
  then run `cargo xtask oracle generate --program <name>`, then check
  `cargo xtask oracle status`.
- Every parity deviation is either a documented divergence (ROADMAP §2) or
  explained by a check that reproduces GSLIB's own arithmetic (D-016).
- Run mutation checks on new comparisons: plant a bug, confirm the harness
  catches it, and record the count in the finding.
- Do not merge without the owner's go-ahead.
- Fixture regeneration needs the recipe committed first, and any change
  to `xtask/` or `oracle-case/` makes every fixture "older": regenerate all
  (`cargo xtask oracle generate`) and check that only `provenance.toml`
  files changed for existing cases (R3). Run clippy on `oracle-case` and
  `xtask` *before* that commit, so the recorded recipe passes every check.
- Statistical comparisons must not count rounding-level events (F-043):
  compare sizes, not exact-change counts.
