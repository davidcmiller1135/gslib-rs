//! GSLIB's sort, `sortem` (`vendor/gslib-2.0/src/GSLIB/SORTEM.FOR`), for the
//! exact-stream mode (`docs/spec/sgsim.md` D-093, SG31).
//!
//! `sortem` is Scowen's quickersort (ACM algorithm 271): the middle element
//! of each segment is the pivot, the smaller part is split first and the
//! larger one stacked. It is not stable, so equal keys leave in an order
//! that depends on the whole input. GSLIB sorts its random path, its
//! search candidates, its covariance-ranked node offsets and its
//! transformation table with it, so reproducing GSLIB where keys tie means
//! reproducing that order. [`gslib_sortem`] does, comparison for
//! comparison and move for move.

use crate::error::{Error, Result};

/// The order in which GSLIB's `sortem` leaves `keys`.
///
/// `order[p]` is the index (from 0) of the key at sorted position `p`. The
/// keys are in non-decreasing order along it; equal keys, `−0` and `+0`
/// included, are in the order `sortem` leaves them, which is not input
/// order (for three equal keys it is `[2, 0, 1]`).
///
/// `sortem` permutes up to seven companion arrays with the key array, and
/// only the keys decide the moves, so the order is all a caller needs: a
/// companion `b` ends as `order.iter().map(|&i| b[i])`. GSLIB sorts from
/// index 1 (`sortem(1, n, …)`); the algorithm depends on positions only
/// through differences and midpoints, so sorting a slice is the same.
///
/// # Errors
/// [`Error::InvalidInput`] if a key is NaN, naming its index (GSLIB's
/// comparisons give an arbitrary order for NaN); infinities sort as
/// numbers.
#[expect(
    clippy::many_single_char_names,
    reason = "SORTEM.FOR's names (a, n, i, j, k, p, q), so the port reads against it"
)]
pub fn gslib_sortem(keys: &[f64]) -> Result<Vec<usize>> {
    if let Some(i) = keys.iter().position(|k| k.is_nan()) {
        return Err(Error::invalid("sort keys", format!("key {i} is NaN")));
    }
    let mut a = Segment {
        rows: keys.iter().copied().zip(0..).collect(),
    };
    let n = isize::try_from(a.rows.len())
        .map_err(|_| Error::invalid("sort keys", "too many to index"))?;
    // `sortem`'s `i`, `j` (1-based) and its `lt`/`ut` stack.
    let (mut i, mut j) = (1_isize, n);
    let mut stack: Vec<(isize, isize)> = Vec::new();
    loop {
        // l. 10: `if (j-i-1) 100, 90, 15`.
        match (j - i - 1).cmp(&0) {
            std::cmp::Ordering::Greater => {
                // l. 15: the middle element is the pivot `ta`; `a(i)` moves
                // into its place.
                let p = (j + i).div_euclid(2);
                let ta = a.get(p)?;
                a.set(p, a.get(i)?)?;
                let (mut q, mut k) = (j, i);
                'scan: loop {
                    // l. 20: search up for `a(k) > t`.
                    k += 1;
                    if k > q {
                        break 'scan;
                    }
                    if a.key(k)? <= ta.0 {
                        continue 'scan;
                    }
                    // l. 30: search down for `a(q) < t`.
                    loop {
                        if a.key(q)? < ta.0 {
                            // l. 40: interchange, then search up again.
                            a.swap(k, q)?;
                            q -= 1;
                            continue 'scan;
                        }
                        q -= 1;
                        if q <= k {
                            // l. 50.
                            q = k - 1;
                            break 'scan;
                        }
                    }
                }
                // l. 60: the pivot goes to `q`, `a(q)` to `a(i)`.
                a.set(i, a.get(q)?)?;
                a.set(q, ta)?;
                // l. 65–80: stack the larger part, split the smaller.
                if 2 * q <= i + j {
                    stack.push((q + 1, j));
                    j = q - 1;
                } else {
                    stack.push((i, q - 1));
                    i = q + 1;
                }
                continue;
            }
            // l. 90: two elements, interchanged unless `a(i) <= a(j)`.
            std::cmp::Ordering::Equal => {
                if a.key(i)? > a.key(j)? {
                    a.swap(i, j)?;
                }
            }
            std::cmp::Ordering::Less => {}
        }
        // l. 100: the next stacked segment, if any.
        let Some((next_i, next_j)) = stack.pop() else {
            break;
        };
        (i, j) = (next_i, next_j);
    }
    Ok(a.rows.into_iter().map(|(_, index)| index).collect())
}

/// The array being sorted, each key with its input index, addressed from 1
/// as in `SORTEM.FOR`.
struct Segment {
    rows: Vec<(f64, usize)>,
}

impl Segment {
    /// The 0-based position of 1-based `k`.
    fn at(&self, k: isize) -> Result<usize> {
        usize::try_from(k - 1)
            .ok()
            .filter(|&p| p < self.rows.len())
            .ok_or_else(|| Error::invalid("sortem", format!("position {k} is out of range")))
    }

    fn get(&self, k: isize) -> Result<(f64, usize)> {
        let p = self.at(k)?;
        self.rows
            .get(p)
            .copied()
            .ok_or_else(|| Error::invalid("sortem", format!("position {k} is out of range")))
    }

    fn key(&self, k: isize) -> Result<f64> {
        self.get(k).map(|r| r.0)
    }

    fn set(&mut self, k: isize, row: (f64, usize)) -> Result<()> {
        let p = self.at(k)?;
        if let Some(slot) = self.rows.get_mut(p) {
            *slot = row;
        }
        Ok(())
    }

    fn swap(&mut self, k: isize, q: isize) -> Result<()> {
        let (x, y) = (self.at(k)?, self.at(q)?);
        self.rows.swap(x, y);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sorted(keys: &[f64]) -> Vec<usize> {
        gslib_sortem(keys).unwrap()
    }

    #[test]
    fn hand_traced_orders() {
        // SG31: traced by hand through `SORTEM.FOR`'s labels (F-048).
        assert_eq!(sorted(&[]), Vec::<usize>::new());
        assert_eq!(sorted(&[7.0]), [0]);
        // Two elements (l. 90): interchanged only if out of order.
        assert_eq!(sorted(&[5.0, 5.0]), [0, 1]);
        assert_eq!(sorted(&[5.0, 3.0]), [1, 0]);
        // −0 and +0 compare equal, as in Fortran.
        assert_eq!(sorted(&[0.0, -0.0]), [0, 1]);
        assert_eq!(sorted(&[-0.0, 0.0]), [0, 1]);
        // All equal: the pivot (the middle) ends the segment and the last
        // element starts it.
        assert_eq!(sorted(&[1.0; 3]), [2, 0, 1]);
        assert_eq!(sorted(&[1.0; 4]), [2, 3, 0, 1]);
        // Mixed ties: neither run keeps input order.
        assert_eq!(sorted(&[2.0, 1.0, 2.0, 1.0, 2.0]), [1, 3, 4, 0, 2]);
    }

    #[test]
    fn nan_is_an_error_and_infinities_sort() {
        let err = gslib_sortem(&[1.0, f64::NAN]).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert_eq!(sorted(&[f64::INFINITY, 0.0, f64::NEG_INFINITY]), [2, 1, 0]);
    }

    proptest! {
        #[test]
        fn a_permutation_in_non_decreasing_key_order(
            keys in prop::collection::vec(-4_i8..4, 0..200)
        ) {
            // SG31: few distinct keys, so most of them tie.
            let keys: Vec<f64> = keys.into_iter().map(f64::from).collect();
            let order = sorted(&keys);
            let mut seen = order.clone();
            seen.sort_unstable();
            prop_assert_eq!(seen, (0..keys.len()).collect::<Vec<_>>());
            prop_assert!(order.windows(2).all(|w| keys[w[0]] <= keys[w[1]]));
        }

        #[test]
        fn distinct_keys_have_their_only_order(
            keys in prop::collection::hash_set(-1000_i32..1000, 0..200)
        ) {
            let keys: Vec<f64> = keys.into_iter().map(f64::from).collect();
            let mut expected: Vec<usize> = (0..keys.len()).collect();
            expected.sort_by(|&x, &y| keys[x].total_cmp(&keys[y]));
            prop_assert_eq!(sorted(&keys), expected);
        }
    }
}
