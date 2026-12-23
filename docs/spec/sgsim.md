# Spec: sgsim (sequential Gaussian simulation)

Status: **in progress** (grill session 2026-12-10, decisions from D-083,
finding F-045). GSLIB facts are in F-045, read from
`vendor/gslib-2.0/src/SGSIM/SGSIM.FOR` and `SGSIM.INC`.

## Purpose

Bring `simulation::sgsim` to parity with GSLIB 2.0 `sgsim`, closing the
ROADMAP §1 `sgsim` row, and move it onto the kernel shape `sisim` uses:
the covariance lookup table (D-075) and a pure plan followed by a
sequential pass (D-069), so that parallel and GPU execution need no
rewrite of the algorithm.

## Current state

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
  two-part search policies (D-028, F-013).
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

Not yet decided: the exact-stream mode (D-038).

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
  `standard_normal_quantile(u)` for its uniform `u`, bit for bit. A uniform
  of exactly 0 or 1 from a caller is `Error::InvalidInput` naming the node.
  Test: unconditional, radius below the node spacing.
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
  with no data and no nodes is drawn from N(`gmean`, 1).

### Ordinary kriging (D-087)

- **SG13 (OK).** Under OK, a node with at least 4 data and nodes is drawn
  from N(OK estimate, OK variance), the variance including the Lagrange
  multiplier; one with 1–3 is drawn from N(SK estimate around 0, SK
  variance), and one with none from N(0, 1). Each realization reports the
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
