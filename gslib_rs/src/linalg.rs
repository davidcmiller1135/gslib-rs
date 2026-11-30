//! Dense linear solves for kriging systems.
//!
//! # When a system is singular (D-055, D-067)
//!
//! A system of `n` equations is singular when its reciprocal condition
//! number in the 1-norm, `1/(‖A‖₁‖A⁻¹‖₁)`, is below `n·ε`, with
//! ε = [`f64::EPSILON`]: its solution then has no correct digits. A failed
//! factorisation or a non-finite solution is singular too. The test is
//! unit-free as long as the caller builds the system in commensurate units
//! (kriging borders the matrix with its own scale, not with 1).
//!
//! `‖A⁻¹‖₁` is estimated from the factorisation the solve already holds, by
//! LAPACK's estimator (`DLACN2`: Hager's method with Higham's refinements, a
//! handful of extra solves), which never overestimates it. Where the
//! estimated reciprocal condition number is within 1000× of `n·ε`, `‖A⁻¹‖₁`
//! is computed exactly from the factor's inverse, so the decision near the
//! threshold is exact unless the estimate is more than 1000× low. The
//! reported condition number is the estimate elsewhere: a lower bound, so a
//! tolerance built from it errs tight (D-066, D-067).
//!
//! GSLIB's `ktsol` (`KTSOL.FOR`) instead calls a pivot below an absolute
//! `1e-11` singular, which depends on the data's units; that test is a
//! planned legacy policy (`docs/spec/kt3d.md`, step 4).

use nalgebra::{DMatrix, DVector};

use crate::error::{Error, Result};
use crate::num::to_f64;

/// A solution `x` of `A·x = b`, with the condition number of `A`.
#[derive(Debug)]
pub(crate) struct Solved {
    /// The solution.
    pub(crate) x: DVector<f64>,
    /// cond₁(A) = `‖A‖₁‖A⁻¹‖₁`, estimated (a lower bound) unless near the
    /// threshold, where it is exact; at most `1 / (n·ε)` under
    /// [`Rank::Enforce`]. 1 for an empty system.
    pub(crate) cond: f64,
}

/// Whether a solve applies the rank test (D-055), or leaves singularity to
/// a test the caller has already run (GSLIB's pivot test).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rank {
    /// Singular when rcond₁ < n·ε.
    Enforce,
    /// Only a failed factorisation or a non-finite solution is singular;
    /// cond₁ is still reported (it may then exceed `1 / (n·ε)`).
    Report,
}

/// Below `FALLBACK · n·ε` the estimated reciprocal condition number is
/// replaced by the exact one (D-067).
const FALLBACK: f64 = 1000.0;

/// At most this many estimator iterations (`ITMAX` in `DLACN2`).
const ESTIMATOR_ITERATIONS: usize = 5;

/// `‖a‖₁`: the largest absolute column sum.
fn norm1_matrix(a: &DMatrix<f64>) -> f64 {
    a.column_iter()
        .map(|c| c.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

fn norm1(v: &DVector<f64>) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}

/// The first index of the largest `|v|` (`IDAMAX`).
fn idamax(v: &DVector<f64>) -> usize {
    let mut best = 0;
    let mut max = -1.0;
    for (i, x) in v.iter().enumerate() {
        if x.abs() > max {
            max = x.abs();
            best = i;
        }
    }
    best
}

fn unit(n: usize, j: usize) -> DVector<f64> {
    DVector::from_fn(n, |i, _| if i == j { 1.0 } else { 0.0 })
}

fn signs(v: &DVector<f64>) -> DVector<f64> {
    v.map(|x| if x >= 0.0 { 1.0 } else { -1.0 })
}

/// LAPACK's `DLACN2` estimate of `‖B‖₁` for `B = A⁻¹`, given `apply(x) = B·x`
/// and `apply_t(x) = Bᵀ·x`: Hager's method with Higham's stopping rules and
/// alternating-sign test vector. Never larger than `‖B‖₁` (each candidate is
/// `‖B·x‖₁` for some `‖x‖₁ = 1`). `None` if a solve fails.
fn inverse_norm1_estimate(
    n: usize,
    apply: &dyn Fn(&DVector<f64>) -> Option<DVector<f64>>,
    apply_t: &dyn Fn(&DVector<f64>) -> Option<DVector<f64>>,
) -> Option<f64> {
    let nf = to_f64(n);
    let first = apply(&DVector::from_element(n, 1.0 / nf))?;
    if n == 1 {
        return Some(norm1(&first));
    }
    let mut est = norm1(&first);
    let mut sign = signs(&first);
    let mut j = idamax(&apply_t(&sign)?);
    let mut iter = 2;
    loop {
        let w = apply(&unit(n, j))?;
        let old = est;
        est = norm1(&w);
        let new_sign = signs(&w);
        // A repeated sign vector, or no growth: converged. DLACN2 then keeps
        // the new, smaller value; this keeps the larger, as Higham's
        // Algorithm 4.1 does (both are attained, so both are lower bounds).
        if new_sign == sign || est <= old {
            est = est.max(old);
            break;
        }
        sign = new_sign;
        let back = apply_t(&sign)?;
        let last = j;
        j = idamax(&back);
        let at_last = back.get(last).copied().unwrap_or(0.0);
        let at_max = back.get(j).map_or(0.0, |m| m.abs());
        if !((at_last - at_max).abs() > 0.0 && iter < ESTIMATOR_ITERATIONS) {
            break;
        }
        iter += 1;
    }
    // Higham's alternating-sign vector, x_i = ±(1 + (i−1)/(n−1)), ‖x‖₁ = 3n/2.
    let alt = DVector::from_fn(n, |i, _| {
        let magnitude = 1.0 + to_f64(i) / (nf - 1.0);
        if i % 2 == 0 { magnitude } else { -magnitude }
    });
    let temp = 2.0 * norm1(&apply(&alt)?) / (3.0 * nf);
    Some(est.max(temp))
}

/// cond₁ from `‖A‖₁`, the estimate of `‖A⁻¹‖₁`, and the exact value on
/// demand; `None` if `rank` enforces the test and it fails (D-067).
fn condition(
    n: usize,
    anorm: f64,
    estimate: Option<f64>,
    exact: &dyn Fn() -> Option<f64>,
    rank: Rank,
) -> Option<f64> {
    if n == 0 {
        return Some(1.0);
    }
    let threshold = to_f64(n) * f64::EPSILON;
    let mut cond = estimate.map_or(f64::INFINITY, |e| anorm * e);
    // Near (or past) the threshold, or if the estimate failed: exact.
    if !(cond.is_finite() && 1.0 / cond >= FALLBACK * threshold) {
        cond = exact().map_or(f64::INFINITY, |inv| anorm * inv);
    }
    let full_rank = cond.is_finite() && anorm > 0.0 && 1.0 / cond >= threshold;
    match rank {
        Rank::Enforce => full_rank.then_some(cond),
        Rank::Report => Some(if cond.is_finite() {
            cond
        } else {
            f64::INFINITY
        }),
    }
}

/// GSLIB's singularity test (`ktsol`, `KTSOL.FOR`): Gaussian elimination
/// with partial pivoting, singular when a pivot has `|p| < 1e-11`.
///
/// The arithmetic is `ktsol`'s: the first largest `|a(i, k)|` (strict `>`)
/// is the pivot, multipliers are `−a(i, k)/p`, and updates are
/// `a(i, j) + m·a(k, j)`, unfused. `ktsol`'s `n ≤ 1` rule is not applied:
/// `kt3d` never calls it with fewer than two equations.
pub(crate) fn gslib_pivot_singular(mut a: DMatrix<f64>) -> bool {
    const TOL: f64 = 0.1e-10;
    let n = a.nrows();
    for k in 0..n {
        let mut piv = k;
        for i in k + 1..n {
            if a.get((i, k)).map_or(0.0, |v| v.abs()) > a.get((piv, k)).map_or(0.0, |v| v.abs()) {
                piv = i;
            }
        }
        a.swap_rows(k, piv);
        let p = a.get((k, k)).copied().unwrap_or(0.0);
        // A NaN pivot is singular too.
        if p.abs() < TOL || p.is_nan() {
            return true;
        }
        for i in k + 1..n {
            let m = -(a.get((i, k)).copied().unwrap_or(0.0) / p);
            for j in k + 1..n {
                let akj = a.get((k, j)).copied().unwrap_or(0.0);
                if let Some(aij) = a.get_mut((i, j)) {
                    // ktsol's unfused a + m·b.
                    *aij += m * akj;
                }
            }
        }
    }
    false
}

/// GSLIB's singularity test of `ksol` (`KSOL.FOR`), as `sisim` uses it:
/// Gaussian elimination **without** pivoting on the symmetric matrix,
/// singular when `n ≤ 1` or a pivot has `|p| < 1e-7` (absolute).
///
/// The arithmetic is `ksol`'s: each row's multiplier is `a(k, i)·(1/p)`, and
/// updates are `a(i, j) − m·a(k, j)` on the upper triangle, unfused.
pub(crate) fn gslib_ksol_singular(mut a: DMatrix<f64>) -> bool {
    const TOL: f64 = 0.1e-6;
    let n = a.nrows();
    if n <= 1 {
        return true;
    }
    for k in 0..n {
        let p = a.get((k, k)).copied().unwrap_or(0.0);
        if p.abs() < TOL || p.is_nan() {
            return true;
        }
        let piv = 1.0 / p;
        for i in k + 1..n {
            let m = a.get((k, i)).copied().unwrap_or(0.0) * piv;
            for j in i..n {
                let akj = a.get((k, j)).copied().unwrap_or(0.0);
                if let Some(aij) = a.get_mut((i, j)) {
                    // ksol's unfused a − m·b.
                    *aij -= m * akj;
                }
            }
        }
    }
    false
}

/// Build the symmetric `n × n` matrix `f(items[i], items[j])`.
pub(crate) fn symmetric_matrix<T, F>(items: &[T], f: F) -> DMatrix<f64>
where
    F: Fn(&T, &T) -> f64,
{
    let n = items.len();
    // nalgebra fills column-major: column j outer, row i inner.
    let f = &f;
    DMatrix::from_iterator(
        n,
        n,
        items
            .iter()
            .flat_map(|b| items.iter().map(move |a| f(a, b))),
    )
}

/// Solve `A·x = b` for symmetric positive-definite `A` (Cholesky).
///
/// Simple-kriging covariance matrices must be SPD; failure means duplicate
/// locations or an invalid model, and is reported rather than papered over.
pub(crate) fn solve_spd(
    a: DMatrix<f64>,
    b: &DVector<f64>,
    system: &'static str,
    rank: Rank,
) -> Result<Solved> {
    let n = a.nrows();
    let anorm = norm1_matrix(&a);
    let chol = a.cholesky().ok_or(Error::SingularSystem { system })?;
    let apply = |v: &DVector<f64>| Some(chol.solve(v));
    // A is symmetric, so A⁻ᵀ = A⁻¹.
    let estimate = inverse_norm1_estimate(n, &apply, &apply);
    let exact = || Some(norm1_matrix(&chol.inverse()));
    let cond =
        condition(n, anorm, estimate, &exact, rank).ok_or(Error::SingularSystem { system })?;
    finite(chol.solve(b), system).map(|x| Solved { x, cond })
}

/// Solve `A·x = b` for general square `A` (LU with partial pivoting). Used for
/// ordinary kriging, whose Lagrange row makes the matrix indefinite.
pub(crate) fn solve_general(
    a: DMatrix<f64>,
    b: &DVector<f64>,
    system: &'static str,
    rank: Rank,
) -> Result<Solved> {
    let n = a.nrows();
    let anorm = norm1_matrix(&a);
    // Kriging matrices are built exactly symmetric, so A⁻ᵀ = A⁻¹ and one
    // factorisation serves both; otherwise Aᵀ is factorised too.
    let transposed = (a != a.transpose()).then(|| a.transpose().lu());
    let lu = a.lu();
    let apply = |v: &DVector<f64>| lu.solve(v);
    let apply_t = |v: &DVector<f64>| {
        transposed
            .as_ref()
            .map_or_else(|| lu.solve(v), |t| t.solve(v))
    };
    let estimate = inverse_norm1_estimate(n, &apply, &apply_t);
    let exact = || lu.try_inverse().map(|inv| norm1_matrix(&inv));
    let cond =
        condition(n, anorm, estimate, &exact, rank).ok_or(Error::SingularSystem { system })?;
    let x = lu.solve(b).ok_or(Error::SingularSystem { system })?;
    finite(x, system).map(|x| Solved { x, cond })
}

fn finite(x: DVector<f64>, system: &'static str) -> Result<DVector<f64>> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err(Error::SingularSystem { system })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn symmetric_matrix_layout() {
        let m = symmetric_matrix(&[1.0, 2.0, 3.0], |a, b| a * 10.0 + b);
        assert_abs_diff_eq!(m[(0, 2)], 13.0);
        assert_abs_diff_eq!(m[(2, 0)], 31.0);
    }

    #[test]
    fn spd_solve_and_failure() {
        let a = DMatrix::from_row_slice(2, 2, &[4.0, 2.0, 2.0, 3.0]);
        let b = DVector::from_vec(vec![2.0, 1.0]);
        let x = solve_spd(a, &b, "test", Rank::Enforce).unwrap().x;
        assert_abs_diff_eq!(x[0], 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(x[1], 0.0, epsilon = 1e-12);
        let singular = DMatrix::from_element(2, 2, 1.0);
        assert!(
            solve_spd(singular, &b, "test", Rank::Enforce).is_err(),
            "singular SPD must fail"
        );
    }

    #[test]
    fn general_solve_pivots() {
        let a = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let b = DVector::from_vec(vec![1.0, 2.0]);
        let s = solve_general(a, &b, "test", Rank::Enforce).unwrap();
        assert_abs_diff_eq!(s.x[0], 2.0);
        assert_abs_diff_eq!(s.x[1], 1.0);
        assert_abs_diff_eq!(s.cond, 1.0, epsilon = 1e-12);
    }

    /// K1 (D-055): a matrix whose rcond is just below `n·ε` is singular
    /// even though Cholesky and LU both succeed on it; one just above is not.
    #[test]
    fn rank_test_rejects_numerically_singular_systems() {
        let b = DVector::from_vec(vec![1.0, 1.0]);
        let diag = |d: f64| DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, d]);
        let n_eps = 2.0 * f64::EPSILON;
        assert!(
            diag(0.5 * n_eps).cholesky().is_some(),
            "Cholesky alone succeeds"
        );
        assert!(
            matches!(
                solve_spd(diag(0.5 * n_eps), &b, "t", Rank::Enforce),
                Err(Error::SingularSystem { .. })
            ),
            "rcond below n·ε"
        );
        assert!(
            matches!(
                solve_general(diag(0.5 * n_eps), &b, "t", Rank::Enforce),
                Err(Error::SingularSystem { .. })
            ),
            "rcond below n·ε"
        );
        let ok = solve_spd(diag(2.0 * n_eps), &b, "t", Rank::Enforce).unwrap();
        assert_abs_diff_eq!(ok.cond, 1.0 / (2.0 * n_eps), epsilon = 1.0);
    }

    #[test]
    fn rank_test_handles_degenerate_matrices() {
        let empty = DMatrix::<f64>::zeros(0, 0);
        let cond = solve_spd(empty, &DVector::zeros(0), "t", Rank::Enforce)
            .unwrap()
            .cond;
        assert_abs_diff_eq!(cond, 1.0);
        let b = DVector::from_vec(vec![1.0]);
        let zero = DMatrix::from_element(1, 1, 0.0);
        assert!(
            solve_general(zero, &b, "t", Rank::Enforce).is_err(),
            "zero matrix"
        );
        let nan = DMatrix::from_element(1, 1, f64::NAN);
        assert!(
            solve_general(nan, &b, "t", Rank::Enforce).is_err(),
            "NaN matrix"
        );
    }

    #[test]
    fn gslib_pivot_test_is_absolute() {
        let scaled = |k: f64| DMatrix::from_row_slice(2, 2, &[2.0 * k, k, k, 2.0 * k]);
        // Pivots 2k and 1.5k: singular for GSLIB once below 1e-11.
        assert!(!gslib_pivot_singular(scaled(1.0)), "unit scale");
        assert!(gslib_pivot_singular(scaled(1e-12)), "tiny units");
        let ones = DMatrix::from_element(3, 3, 1.0);
        assert!(gslib_pivot_singular(ones), "rank 1");
        // Partial pivoting: a zero leading entry is not singular.
        let swap = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        assert!(!gslib_pivot_singular(swap), "pivoting");
    }

    #[test]
    fn report_mode_returns_huge_conditions() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1e-17]);
        let b = DVector::from_vec(vec![1.0, 1.0]);
        assert!(
            solve_general(a.clone(), &b, "t", Rank::Enforce).is_err(),
            "enforced"
        );
        let s = solve_general(a, &b, "t", Rank::Report).unwrap();
        assert!(s.cond > 1e16, "{}", s.cond);
    }

    /// Kriging-like matrices: a spherical covariance on scattered points
    /// (two of them `gap` apart), optionally bordered as ordinary kriging.
    fn kriging_like(n: usize, seed: u64, gap: f64, bordered: bool) -> DMatrix<f64> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            to_f64(usize::try_from(state >> 40).unwrap()) / to_f64(1 << 24)
        };
        let mut pts: Vec<(f64, f64)> = (0..n).map(|_| (next() * 20.0, next() * 20.0)).collect();
        if let Some(&(x, y)) = pts.first()
            && let Some(last) = pts.last_mut()
        {
            *last = (x + gap, y);
        }
        let cov = |i: usize, j: usize| {
            let (a, b) = (pts[i], pts[j]);
            let h = (a.0 - b.0).hypot(a.1 - b.1) / 8.0;
            if h < 1.0 {
                1.0 - h * (-0.5 * h).mul_add(h, 1.5)
            } else {
                0.0
            }
        };
        let size = if bordered { n + 1 } else { n };
        DMatrix::from_fn(size, size, |i, j| match (i < n, j < n) {
            (true, true) => cov(i, j),
            (false, false) => 0.0,
            _ => 1.0,
        })
    }

    /// D-067: the estimate of ‖A⁻¹‖₁ never exceeds the exact value. On
    /// kriging-like matrices it is within 20× of it (measured worst 0.060, for
    /// a near-duplicate pair with n = 32: the inverse is then dominated by the
    /// antisymmetric vector (e₀ − eₙ)/√2, which the starting vector 1/n
    /// misses and Higham's alternating vector catches only at about 1/n of
    /// its size). Decisions stay exact through the fallback (next test).
    #[test]
    fn inverse_norm_estimate_is_a_close_lower_bound() {
        let mut worst: f64 = 1.0;
        for n in [2, 3, 8, 16, 32] {
            for seed in 1..40 {
                for gap in [1e-6, 1e-3, 0.5, 3.0] {
                    for bordered in [false, true] {
                        let a = kriging_like(n, seed, gap, bordered);
                        let size = a.nrows();
                        let lu = a.clone().lu();
                        let Some(inv) = lu.try_inverse() else {
                            continue;
                        };
                        let exact = norm1_matrix(&inv);
                        let apply = |v: &DVector<f64>| lu.solve(v);
                        let est = inverse_norm1_estimate(size, &apply, &apply).unwrap();
                        assert!(
                            est <= exact * (1.0 + 1e-10),
                            "{n} {seed} {gap}: {est} > {exact}"
                        );
                        worst = worst.min(est / exact);
                    }
                }
            }
        }
        assert!(worst > 1.0 / 20.0, "worst estimate/exact {worst}");
    }

    /// D-067: near the threshold the decision is the exact one: sweeping two
    /// points together, the estimated and exact rank tests agree.
    #[test]
    fn decisions_near_the_threshold_are_exact() {
        for n in [3, 8, 16] {
            for seed in 1..10 {
                for e in 0..=60 {
                    let gap = 10f64.powf(0.15f64.mul_add(f64::from(e), -12.0));
                    let a = kriging_like(n, seed, gap, true);
                    let size = a.nrows();
                    let b = DVector::from_element(size, 1.0);
                    let lu = a.clone().lu();
                    let exact = lu
                        .try_inverse()
                        .map(|inv| norm1_matrix(&a) * norm1_matrix(&inv));
                    let exact_ok = exact
                        .is_some_and(|c| c.is_finite() && 1.0 / c >= to_f64(size) * f64::EPSILON);
                    let ours = solve_general(a, &b, "t", Rank::Enforce).is_ok();
                    assert_eq!(ours, exact_ok, "n {n}, seed {seed}, gap {gap:e}");
                }
            }
        }
    }
}
