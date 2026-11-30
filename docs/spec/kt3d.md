# Spec: kt3d completeness (block kriging, drift, cross-validation)

Status: **implemented** (grill session 2026-11-28/29, decisions D-054 to
D-067 in `decisions.md`; steps 1–8 in findings F-028 to F-036). The
IK-type distribution (D-054) is deferred to the `ik3d` spec.
GSLIB facts are read from
`vendor/gslib-2.0/src/KT3D/KT3D.FOR` (`readparm`, `kt3d`),
`KT3D.INC` and `vendor/gslib-2.0/src/GSLIB/KTSOL.FOR`, cited by line.

## Purpose

Bring `kriging` to parity with GSLIB 2.0 `kt3d` beyond point SK/OK
(PLAN C4, milestone M4).

## Current state (before this work)

- `kriging::{simple_kriging, ordinary_kriging}` and their `*_solution`
  forms estimate one point from given samples. OK is written in variograms.
- The search (`docs/spec/search.md`) selects data as `kt3d` does, except
  for `picksup`'s misses (D-025, F-015). Too few data is `Error::TooFewData`,
  or `None` under `OnTooFewData::Unestimated`.
- Nine point SK/OK `kt3d` fixtures, compared within `k·cond(A)·ε`, k = 100
  (D-035).
- Linear solves (`linalg::solve_spd`, `solve_general`) fail only on a
  failed Cholesky, an exact zero pivot, or a non-finite result.

## Fixed by AGENTS.md or earlier decisions

- Deterministic program: numerical parity within documented tolerances
  (D-010, D-015, D-035, D-066).
- GSLIB's silent coercions are errors by default, with opt-in legacy
  policies (`AGENTS.md`, *Legacy behaviour*).
- Missing values are `Option` in memory; `UNEST` exists only at output
  (D-018 to D-023).
- Known `kt3d` divergences stand: SK and OK with one datum (F-014), and the
  exact super-block (D-025).

## Scope (D-054)

In scope:
- point and block kriging;
- kriging with a trend (the nine polynomial drift terms);
- external drift (`ktype = 3`);
- simple kriging with a locally varying mean (`ktype = 2`);
- trend estimation (`itrend = 1`);
- cross-validation (`koption = 1`) and jackknife (`koption = 2`);
- gridded output;
- the `OnSingular` policy and the other UNEST paths.

Deferred, but required for parity: the undocumented IK-type distribution
built from the kriging weights (negative `koption`). It belongs to the
`ik3d`/`postik` spec (PLAN D3).

## GSLIB behaviour (from the source)

- **Drift count** (`kt3d`, lines 508–519): `mdt = 1 + Σ idrif` for OK and
  KT, plus 1 for external drift; 0 for SK and LVM SK, whose `idrif` are
  forced to 0.
- **Block discretisation** (lines 528–558): `nxdis·nydis·nzdis` points
  (each clamped to ≥ 1, at most `MAXDIS = 64`), at the centres of equal
  sub-cells, as offsets from the block's lower-left corner.
- **Block covariance** (lines 566–588): `cbb = C(0)` for a point;
  otherwise the mean of `C(xᵢ, xⱼ)` over all pairs of discretisation
  points, with the nugget removed on the diagonal (`i = j`).
- **Right-hand side** (lines 792–812): the mean covariance between the datum
  and the discretisation points, with the nugget removed where a datum is
  within `EPSLON = 1e-6` (squared distance) of a point.
- **Drift rows** (lines 816–930): data coordinates relative to the block's
  lower-left corner, scaled by `resc = 4·radius²/max(covmax, 1e-4)`
  (`2·radius/…` when `radius² < 1`, lines 479–483); the right-hand side is the
  block mean of each drift function (`bv`). External drift is scaled by
  `resce = covmax/max(extest, 1e-4)`.
- **OK row** holds `unbias = C(0)` instead of 1 (line 573).
- **Solve** (`ktsol`): Gaussian elimination, partial pivoting; singular if
  `n ≤ 1` or a pivot has `|p| < 1e-11` (absolute).
- **Results** (lines 968–990): `est = Σ sᵢvᵢ` (OK, KT, external drift) or
  `m + Σ sᵢ(vᵢ − m)` (SK, LVM SK); `estv = cbb − Σ sⱼrⱼ` over all rows,
  not clamped.
- **UNEST paths:** too few data (`na < ndmin`); `1 ≤ na ≤ mdt` (lines
  707–716); a singular system (line 968); an external-drift or LVM value at
  the target outside `[tmin, tmax)` (lines 659–667, read at 657–663).
- **One datum, `mdt = 0`** (lines 722–757): `est = v₁` and
  `estv = cbb − 2·cb + C(0)` (F-014).
- **Defects and coercions flagged from the source** (decided in D-059,
  D-061, D-062; the stale read below needs no policy):
  - LVM SK (`ktype = 2`) uses the target's mean for every datum's residual:
    `skmean = extest`, then `vra(j) − skmean` (lines 975–986); the data's
    local means are never read (`readparm`, lines 304–313, reads `ve` only
    for `ktype = 3`).
  - With `ndmin = 0`, SK and no data found, the one-datum branch reads a
    stale `xa(1)` (lines 707–757). gslib-rs's SK with no data returns the
    mean and the sill (`simple_kriging`); GSLIB's value is undefined, so
    there is no legacy policy and fixtures keep `ndmin ≥ 1`.
  - Cross-validation drops every datum within L1 distance `1e-6` of the
    target, not only the datum itself (lines 685–688).
  - `itrend = 1` zeroes the data rows of the right-hand side (lines
    942–947), and the variance is computed from the same zeroed vector.

## Decisions (summary)

| # | Topic | Default (gslib-rs) | Legacy (GSLIB) |
|---|---|---|---|
| D-054 | Scope | all of `kt3d` except the IK-type distribution (deferred to D3) | (n/a) |
| D-055 | Singular test | `SingularTest::Rank`: rcond < n·ε, failed factorisation, non-finite result | `SingularTest::GslibPivot`: `ktsol` on GSLIB's scaled matrix, `\|p\| < 1e-11` |
| D-056 | Unsolvable / too few for the drift | `OnSingular::Error`; `DriftDataRule::Solve` | `OnSingular::Unestimated`; `DriftDataRule::GslibUnestimated` (`1 ≤ na ≤ mdt` → UNEST) |
| D-057 | Block support | `Support::Block` (≥ 1 point per axis, no limit); nugget removed where a datum coincides with a point by `cova3`'s rule | `BlockCoincidence::Gslib` (squared raw distance < 1e-6) |
| D-058 | Drift frame | translation-closed bases only, in a centred, radius-scaled frame; otherwise `Error::InvalidInput` | `DriftFrame::GslibLocal`: any basis, GSLIB's per-target lower-left frame and `resc` |
| D-059 | LVM SK residuals | `m(x₀) + Σ wᵢ(z(xᵢ) − m(xᵢ))`, data means from a column | `LocalMeanResiduals::GslibTargetMean`: `m(x₀) + Σ wᵢ(z(xᵢ) − m(x₀))` |
| D-060 | Missing mean / external drift | error at targets and at data | `OnMissingSecondary::Unestimated` at targets; data always an error (as GSLIB) |
| D-061 | Trend estimation | GSLIB's trend estimate; variance `wᵀCw` | `TrendVariance::Gslib`: `cbb + wᵀCw` |
| D-062 | Cross-validation | leave one out by row; targets from extracted rows; summary over known errors only | `CrossValidationExclusion::GslibCoincident` (L1 < 1e-6) |
| D-063 | Variance | not clamped; below `−100·cond(A)·ε·C(0)` is `Error::NegativeVariance`; `lagrange: Vec<f64>` | `VarianceReport::Raw` |
| D-064 | API | `Kriging { estimator, support, quantity, policies }`, built valid, policies placed by type where they apply; `kriging::kt3d` drivers | (n/a) |
| D-065 | CLI | `krige points|grid|cross-validate|jackknife`; full-precision GSLIB files | `--gslib-compat` |
| D-066 | Tolerance | `100·cond(A)·ε` with gslib-rs's cond(A), not the larger of both (supersedes part of D-035) | (n/a) |
| D-067 | Condition number | 1-norm, LAPACK's estimate, exact within 1000× of the threshold | (n/a) |

## Notes for implementers

- **GSLIB's 1×1×1 is point kriging.** `ndb = 1` gives `cbb = C(0)` and point
  right-hand sides (lines 573–575, 794–796), so the `.par` adapter and the
  fixture adapter map `nxdis = nydis = nzdis = 1` to `Support::Point`, not to
  a one-point `Support::Block` (which removes the nugget, K7).
- **Variogram form.** OK, KT and external drift stay in variogram form (as
  `ordinary_kriging`, so the power model works). For blocks, `γ̄` terms use
  `γ(0) = c₀` on the diagonal of `γ̄(B, B)` and at coinciding
  datum–discretisation points, which is GSLIB's nugget removal written for
  variograms; K8 checks the equivalence. The scale for D-055's rank test and
  D-063's bound is `C(0)`, or the largest `γ` in the system for a model
  without a sill.
- **Fixture recipe.** `cargo xtask oracle build` widens every output
  format in the copied source (`rewrite::widen_formats`); step 7 confirms
  that the cross-validation write (`7(f12.3,1x)`, line 1020) is among the
  rewritten formats before relying on it.
  New `case.toml` keys: discretisation, `ktype`, `skmean`, `idrif`,
  `itrend`, `koption`, jackknife file and columns, external-drift file and
  column.

## Acceptance criteria

- **K1 (D-055).** Given a system whose reciprocal condition number is
  below `n·ε` (e.g. two data at one location with a zero nugget), when it is
  solved under `SingularTest::Rank`, then it is singular. Given the
  `gaussian_ill_conditioned` fixture's systems, then none is singular.
- **K2 (D-055).** Under `SingularTest::GslibPivot`, the set of systems called
  singular equals the set GSLIB writes as UNEST for that reason, on fixtures
  with coincident data (`ties.dat`) and on one with data in units where
  `C(0) ≈ 1e-12`, so the absolute threshold binds.
- **K3 (D-055).** Unit invariance: scaling every value by 10⁶ and the
  model's variance contributions by 10¹² does not change which systems
  `SingularTest::Rank` calls singular (property test).
- **K4 (D-056).** Given a singular system, when the target is estimated
  under `OnSingular::Error`, then the result is `Error::SingularSystem`;
  under `OnSingular::Unestimated`, it is `None` and the other targets are
  unaffected.
- **K5 (D-056).** Given OK with one datum, under `DriftDataRule::Solve`
  the estimate is the datum with weight 1 and variance `2γ(h)` (point);
  under `DriftDataRule::GslibUnestimated` it is `None`, as at the
  `picksup_probe` fixture's single-datum nodes (F-014).
- **K6 (D-056).** Given KT with linear drift in x and y (`mdt = 3`) and
  exactly 3 non-collinear data, under `Solve` the weights reproduce the
  drift exactly (`Σ wᵢ = 1`, `Σ wᵢxᵢ = x₀`, `Σ wᵢyᵢ = y₀`); under
  `GslibUnestimated` the target is `None`, matching a fixture.
- **K7 (D-057).** Given `Support::Block` with discretisation 1×1×1, the
  estimate equals point kriging at the block centre except for the nugget
  (`cbb = C(0)` vs `C(0) − c₀`): checked on both forms.
- **K8 (D-057).** Block parity: `kt3d` fixtures with 4×4×1 and 3×3×3
  discretisation, SK and OK, agree within D-035's bound on `cbb`, weights,
  estimates and variances.
- **K9 (D-057).** Linearity: with the same data and no datum coinciding with a
  discretisation point, the block weights and estimate equal the mean of the
  point-kriging weights and estimates at the discretisation points (SK, OK and
  KT; property test, to 1e-12 relative).
- **K10 (D-057).** A datum 1e-4 from a discretisation point: under the default
  its nugget is kept; under `BlockCoincidence::Gslib` it is removed, matching a
  fixture.
- **K11 (D-058).** Given a basis with `xx` but not `x`, then
  `Error::InvalidInput` names `x`; under `DriftFrame::GslibLocal` it is
  solved and matches a `kt3d` fixture with that basis.
- **K12 (D-058).** Translation invariance: for a closed basis, shifting every
  coordinate (data and targets) by a constant vector of size up to 10⁶
  leaves weights and estimates unchanged within D-035's bound (property test).
- **K13 (D-058).** KT parity: `kt3d` fixtures with linear drift (x, y) and with
  the full 2-D quadratic (x, y, xx, yy, xy) agree within D-035's bound; the
  weights satisfy every drift constraint to 1e-10 relative.
- **K14 (D-059).** Given a mean that varies across the neighbourhood, the
  estimate equals `m(x₀) + Σ wᵢ(z(xᵢ) − m(xᵢ))` with the SK weights (hand
  check), and differs from GSLIB's formula; under
  `LocalMeanResiduals::GslibTargetMean` it matches a `ktype = 2` fixture.
  With a constant mean both equal SK with that mean (to 1e-12 relative).
- **K15 (D-060).** A target whose mean or external drift is missing:
  `Error::InvalidInput` by default; `None` under
  `OnMissingSecondary::Unestimated`, matching a fixture where the gridded
  file holds a value outside `[tmin, tmax)`. A datum missing its external
  drift: always an error.
- **K16 (D-061).** Data lying exactly on a linear trend (no residual), KT with
  linear drift: the trend estimate equals the trend at the target (1e-10
  relative). The reported variance equals `wᵀCw` computed from the weights
  (1e-12 relative) and is ≥ −1e-12·C(0). Under OK the weights are the GLS
  mean's. Under `TrendVariance::Gslib` the estimate and variance match a
  `kt3d` fixture with `itrend = 1`.
- **K17 (D-062).** Cross-validation on data with no duplicate locations:
  default and legacy exclusion agree, and match a `koption = 1` fixture
  within D-035's bound (estimate, variance, error).
- **K18 (D-062).** On `ties.dat`: under the default, a duplicated location's
  other datum stays in the search; under `GslibCoincident` it is dropped,
  matching a fixture.
- **K19 (D-062).** A jackknife fixture (`koption = 2`) with a separate file,
  one of whose true values is missing: the estimate is made, `error` is
  `None`, and the summary leaves it out (regression test for the summary
  defect).
- **K20 (D-063).** A constructed non-positive-definite case (an invalid
  cokriging cross model) whose clamped variance was 0: now
  `Error::NegativeVariance`; under `VarianceReport::Raw` the raw value is
  returned. Every existing `kt3d` fixture still passes unclamped (its small
  negative variances, if any, lie within the bound).
- **K21 (D-064).** Invalid combinations do not compile or cannot be built:
  `Quantity::Trend` with `Simple`/`LocalMean`, `LocalMeanResiduals` outside
  `LocalMean`, `DriftFrame` without a drift (doc tests with
  `compile_fail` where the type system enforces it, unit tests where a
  constructor does). The wrappers `simple_kriging`/`ordinary_kriging` give
  the same results as `Kriging::solve` (1e-15 relative).
- **K22 (D-064).** `estimate_grid`, `cross_validate` and `jackknife` give
  bit-identical results sequentially and through `parallel::try_map` with
  1, 2 and 8 threads (D-030).
- **K23 (D-065).** Each subcommand runs end to end on a fixture's inputs and
  its output parses back to the library's results exactly (full
  precision); clap rejects `--drift` with `--kind ordinary`,
  `--estimate-trend` with `--kind simple`, and `--secondary-grid` outside
  `grid`.

## Implementation plan

Each step is one reviewable PR. Fixture steps follow AGENTS.md: write
`case.toml`, commit recipe changes, run `cargo xtask oracle generate
--program kt3d` (gfortran), check `cargo xtask oracle status`, and run
mutation checks on the new comparisons (PLAN §6).

| # | Work | Tests | Depends on |
|---|---|---|---|
| 1 | **Done** (F-028). **Solve and variance.** `SingularTest::Rank` (rcond < n·ε) in `linalg`; unclamped variance with `Error::NegativeVariance` (D-063); `lagrange: Vec<f64>`; OK bordered by the model's scale; docs of `simple_kriging`, `ordinary_kriging`, `simple_cokriging`. `VarianceReport::Raw` moved to step 2. **Resolved by D-067 (F-034):** the SVD (~1.85× in `sgsim_stats`) is replaced by LAPACK's 1-norm estimate, exact within 1000× of the threshold (1.13×) | K1, K3, K20; all nine existing `kt3d` fixtures still pass | — |
| 2 | **Done** (F-029; `Support`, `Quantity` and the `secondary` slice deferred to steps 3, 6 and 5). **`Kriging` configuration** (D-064) with `Simple`, `Ordinary`, `Support::Point`, `Quantity::Value`, `OnSingular` (D-056), `VarianceReport::Raw` (D-063, from step 1); the old functions become wrappers; `kriging::kt3d::estimate_grid` over a `Grid` and over points | K4, K20 (`Raw`), K21 (the parts that exist), K22 | 1 |
| 3 | **Done** (F-030). **Block support** (D-057), `BlockCoincidence`; recipe: discretisation; fixtures 4×4×1 and 3×3×3 (SK, OK) and a near-coincident datum | K7, K8, K9, K10 | 2 |
| 4 | **Done** (F-031; KT folded into `Estimator::Ordinary`, column scaling instead of the radius, `duplicates.dat` for coincident data). **Polynomial drift** (D-058, D-056): `DriftBasis` with the closure check, the centred frame, `DriftDataRule`; `DriftFrame::GslibLocal` and `SingularTest::GslibPivot` (GSLIB's scaled matrix, `ktsol`'s pivot test); recipe: `ktype`, `idrif`; fixtures: linear, full quadratic, an incomplete basis, `mdt = na`, `ties.dat`, tiny-unit data | K2, K5, K6, K11, K12, K13 | 2 (3 for block KT) |
| 5 | **Done** (F-032; `solve_with` beside `solve`, external drift inside `Drift`, `OnMissingSecondary` inside the variants). **Secondary data:** external drift and LVM SK (D-059, D-060), `LocalMeanResiduals`, `OnMissingSecondary`; recipe: the gridded secondary file; fixtures for `ktype = 2` and `3`, one with a trimmed value at a node | K14, K15 | 4 |
| 6 | **Done** (F-033; `Quantity` inside `Drift`). **Trend estimation** (D-061), `Quantity::Trend`, `TrendVariance`; recipe: `itrend`; fixture with linear drift | K16 | 4 |
| 7 | **Done** (F-035; `duplicates.dat` for coincident data). **Cross-validation and jackknife** (D-062), `CrossValidationExclusion`; recipe: `koption`, jackknife file, widened write; fixtures on `smooth.dat`, `ties.dat` and a jackknife file with a missing true value | K17, K18, K19 | 2 |
| 8 | **Done** (F-036; grid output with X, Y, Z; `--block` on `grid` only; see the finding). **CLI** (D-065): `krige points/grid/cross-validate/jackknife`, `--gslib-compat`; ROADMAP §1 `kt3d` row updated | K23 | 3–7 |

Nothing is blocked on `parity-verify`: every GSLIB fact above is read from
the source. D-061's variance derivation and the 1×1×1 mapping are confirmed
by their fixtures (steps 6 and 3).
