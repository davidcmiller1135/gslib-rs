//! Dense linear solves for kriging systems.
//!
//! # When a system is singular (D-055)
//!
//! A system of `n` equations is singular when its reciprocal condition
//! number (2-norm, from the singular values) is below `n·ε`, with
//! ε = [`f64::EPSILON`]: its solution then has no correct digits. A failed
//! factorisation or a non-finite solution is singular too. The test is
//! unit-free as long as the caller builds the system in commensurate units
//! (kriging borders the matrix with its own scale, not with 1).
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
    /// cond₂(A) = `σ_max / σ_min`, at most `1 / (n·ε)` (otherwise the system is
    /// singular). 1 for an empty system.
    pub(crate) cond: f64,
}

/// Whether a solve applies the rank test (D-055), or leaves singularity to
/// a test the caller has already run (GSLIB's pivot test).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rank {
    /// Singular when rcond < n·ε.
    Enforce,
    /// Only a failed factorisation or a non-finite solution is singular;
    /// cond₂ is still reported (it may then exceed `1 / (n·ε)`).
    Report,
}

/// cond₂(A), or `None` if `rank` enforces the test and it fails (D-055).
fn rank_condition(a: &DMatrix<f64>, rank: Rank) -> Option<f64> {
    let n = a.nrows();
    if n == 0 {
        return Some(1.0);
    }
    let sv = a.singular_values();
    let max = sv.iter().copied().fold(0.0, f64::max);
    let min = sv.iter().copied().fold(f64::INFINITY, f64::min);
    // rcond = min / max must be at least n·ε; written without dividing by
    // `min`, which may be 0. NaN entries fail the comparison.
    let full_rank =
        min.is_finite() && max.is_finite() && min >= to_f64(n) * f64::EPSILON * max && max > 0.0;
    match rank {
        Rank::Enforce => full_rank.then(|| max / min),
        Rank::Report => Some(if max.is_finite() && min.is_finite() {
            max / min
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
    let cond = rank_condition(&a, rank).ok_or(Error::SingularSystem { system })?;
    let x = a
        .cholesky()
        .ok_or(Error::SingularSystem { system })?
        .solve(b);
    finite(x, system).map(|x| Solved { x, cond })
}

/// Solve `A·x = b` for general square `A` (LU with partial pivoting). Used for
/// ordinary kriging, whose Lagrange row makes the matrix indefinite.
pub(crate) fn solve_general(
    a: DMatrix<f64>,
    b: &DVector<f64>,
    system: &'static str,
    rank: Rank,
) -> Result<Solved> {
    let cond = rank_condition(&a, rank).ok_or(Error::SingularSystem { system })?;
    let x = a.lu().solve(b).ok_or(Error::SingularSystem { system })?;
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
}
