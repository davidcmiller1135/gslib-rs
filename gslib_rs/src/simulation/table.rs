//! A covariance lookup table at grid offsets (GSLIB `ctable`'s `covtab`,
//! `docs/spec/sisim.md` D-075), one block per model, shared by indicator
//! and (later) Gaussian sequential simulation.
//!
//! Entry `(i, j, k)` of a block is `C(0, h)` with `h = (i·dx, j·dy, k·dz)`,
//! computed by the model's own arithmetic, as GSLIB computes `covtab` with
//! `cova3(0,0,0, i·xsiz, j·ysiz, k·zsiz)`. It differs from the covariance
//! evaluated between two nodes' coordinates only through the rounding of
//! those coordinates, amplified by the model's slope (SI7). Far from the
//! origin the table is the more accurate of the two, since `i·dx` carries
//! no rounding of the coordinates themselves.
//!
//! Blocks are flat and contiguous, x fastest, one per model: the layout a
//! batched kernel reads (D-069, D-033).
//!
//! **Extent.** [`CovarianceTable::covering`] spans twice the node search's
//! reach, capped by the grid, so it holds every target–node and node–node
//! offset of a neighbourhood. GSLIB's table spans the search reach only and
//! evaluates `cova3` beyond it; both give the same covariances up to that
//! rounding.

use crate::error::{Error, Result};
use crate::geometry::Point3;
use crate::model::CovarianceModel;
use crate::num::to_f64_signed;
use crate::search::NodeSearch;
use crate::simulation::Grid;

/// Covariances at grid offsets, one block per model.
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceTable {
    half: [usize; 3],
    width: [usize; 3],
    block: usize,
    values: Vec<f64>,
}

fn signed(n: usize) -> Option<i64> {
    i64::try_from(n).ok()
}

impl CovarianceTable {
    /// The table for offsets up to `half` cells along each axis (capped at
    /// the grid's `n − 1`, since no larger offset exists), for each model.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if `models` is empty or the table would not
    /// fit in memory.
    pub fn new(grid: &Grid, models: &[CovarianceModel], half: [usize; 3]) -> Result<Self> {
        if models.is_empty() {
            return Err(Error::invalid(
                "covariance table",
                "needs at least one model",
            ));
        }
        let counts = grid.counts();
        let half = [0, 1, 2].map(|a| {
            let n = counts.get(a).copied().unwrap_or(1);
            half.get(a).copied().unwrap_or(0).min(n.saturating_sub(1))
        });
        let too_big = || Error::invalid("covariance table", format!("{half:?} is too large"));
        let width = half.map(|h| h.saturating_mul(2).saturating_add(1));
        let block = width
            .iter()
            .try_fold(1_usize, |acc, &w| acc.checked_mul(w))
            .ok_or_else(too_big)?;
        let total = block.checked_mul(models.len()).ok_or_else(too_big)?;
        let [dx, dy, dz] = grid.spacing();
        let [Some(hx), Some(hy), Some(hz)] = half.map(signed) else {
            return Err(too_big());
        };
        let mut values = Vec::with_capacity(total);
        for model in models {
            for k in -hz..=hz {
                for j in -hy..=hy {
                    for i in -hx..=hx {
                        let h = Point3::new(
                            to_f64_signed(i) * dx,
                            to_f64_signed(j) * dy,
                            to_f64_signed(k) * dz,
                        );
                        values.push(model.covariance(Point3::default(), h));
                    }
                }
            }
        }
        Ok(Self {
            half,
            width,
            block,
            values,
        })
    }

    /// The table covering every offset within `search`'s neighbourhoods:
    /// twice its reach along each axis, capped by the grid.
    ///
    /// # Errors
    /// As [`CovarianceTable::new`].
    pub fn covering(grid: &Grid, models: &[CovarianceModel], search: &NodeSearch) -> Result<Self> {
        Self::new(grid, models, search.reach().map(|r| r.saturating_mul(2)))
    }

    /// The largest offset held along each axis.
    #[must_use]
    pub const fn half(&self) -> [usize; 3] {
        self.half
    }

    /// The number of models (blocks).
    #[must_use]
    pub fn models(&self) -> usize {
        self.values.len().checked_div(self.block).unwrap_or(0)
    }

    /// The covariance of model `m` at an offset of `cells`, or `None` if the
    /// offset is outside the table (the caller then evaluates the model, as
    /// GSLIB falls back to `cova3`) or `m` is out of range.
    #[must_use]
    pub fn get(&self, m: usize, cells: [i64; 3]) -> Option<f64> {
        let mut index = 0_usize;
        let mut stride = 1_usize;
        for ((&c, &h), &w) in cells.iter().zip(&self.half).zip(&self.width) {
            let shifted = usize::try_from(c.checked_add(signed(h)?)?).ok()?;
            if shifted >= w {
                return None;
            }
            index = index.checked_add(shifted.checked_mul(stride)?)?;
            stride = stride.checked_mul(w)?;
        }
        self.values
            .get(m.checked_mul(self.block)?.checked_add(index)?)
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Angles, Ranges};
    use crate::model::{Kind, Structure, VariogramModel};
    use crate::num::to_f64;
    use crate::search::{SearchEllipsoid, TableExtent};
    use crate::simulation::Axis;
    use proptest::prelude::*;

    fn grid(n: [usize; 3], d: [f64; 3], first: [f64; 3]) -> Grid {
        let axis = |a: usize| Axis {
            count: n[a],
            first_center: first[a],
            spacing: d[a],
        };
        Grid::new(axis(0), axis(1), axis(2)).unwrap()
    }

    fn model(kind: Kind, range: f64, azimuth: f64) -> CovarianceModel {
        let angles = Angles {
            azimuth,
            dip: 0.0,
            plunge: 0.0,
        };
        let ranges = Ranges {
            major: range,
            minor: range * 0.5,
            vertical: range * 0.25,
        };
        let s = Structure::new(kind, 0.8, angles, ranges).unwrap();
        CovarianceModel::try_from(VariogramModel::new(0.2, vec![s]).unwrap()).unwrap()
    }

    #[test]
    fn entries_are_the_model_at_lattice_offsets() {
        let g = grid([5, 4, 3], [2.0, 1.5, 0.5], [0.0, 0.0, 0.0]);
        let m = [
            model(Kind::Spherical, 6.0, 30.0),
            model(Kind::Exponential, 3.0, 0.0),
        ];
        let t = CovarianceTable::new(&g, &m, [2, 9, 1]).unwrap();
        assert_eq!(t.half(), [2, 3, 1], "capped at n − 1");
        assert_eq!(t.models(), 2);
        let h = |i: f64, j: f64, k: f64| Point3::new(i * 2.0, j * 1.5, k * 0.5);
        assert_eq!(t.get(0, [0, 0, 0]), Some(m[0].sill()));
        assert_eq!(
            t.get(1, [-2, 3, 1]),
            Some(m[1].covariance(Point3::default(), h(-2.0, 3.0, 1.0)))
        );
        assert_eq!(t.get(0, [3, 0, 0]), None, "outside");
        assert_eq!(t.get(0, [0, -4, 0]), None, "outside");
        assert_eq!(t.get(2, [0, 0, 0]), None, "no such model");
        assert!(CovarianceTable::new(&g, &[], [1, 1, 1]).is_err());
    }

    #[test]
    fn covering_spans_twice_the_search_reach() {
        let g = grid([40, 40, 1], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]);
        let m = model(Kind::Spherical, 10.0, 0.0);
        let e = SearchEllipsoid::isotropic(5.0).unwrap();
        let ns = NodeSearch::new(&g, &e, &m, 12, None, TableExtent::Ellipsoid).unwrap();
        assert_eq!(ns.reach(), [5, 5, 0]);
        let t = CovarianceTable::covering(&g, &[m], &ns).unwrap();
        assert_eq!(t.half(), [10, 10, 0]);
    }

    proptest! {
        /// SI7: a table entry equals the covariance evaluated between two
        /// nodes' coordinates within `4ε·C(0) + L·4√3·ε·M`: each coordinate
        /// of magnitude up to `M` is rounded once when the node is placed,
        /// so the separation is off by at most `4√3·ε·M`, and the model's
        /// slope against separation is at most `L = 3·C(0)/a_min` (the
        /// exponential's, the steeper of the two kinds, in the shortest
        /// range `a_min`).
        #[test]
        fn entries_match_direct_evaluation(
            n in prop::array::uniform3(1_usize..7),
            d in prop::array::uniform3(0.1..5.0_f64),
            first in prop::array::uniform3(-1000.0..1000.0_f64),
            range in 0.5..20.0_f64,
            azimuth in 0.0..180.0_f64,
            exponential in any::<bool>(),
            a in 0_usize..1000,
            b in 0_usize..1000,
        ) {
            let g = grid(n, d, first);
            let kind = if exponential { Kind::Exponential } else { Kind::Spherical };
            let m = model(kind, range, azimuth);
            let t = CovarianceTable::new(&g, std::slice::from_ref(&m), n).unwrap();
            let (a, b) = (a % g.len(), b % g.len());
            let (ca, cb) = (g.cell_of(a), g.cell_of(b));
            let cells = [0, 1, 2].map(|i| {
                i64::try_from(ca[i]).unwrap() - i64::try_from(cb[i]).unwrap()
            });
            let table = t.get(0, cells).unwrap();
            let direct = m.covariance(g.node(b), g.node(a));
            let magnitude = (0..3)
                .map(|i| to_f64(n[i]).mul_add(d[i], first[i].abs()))
                .fold(0.0, f64::max);
            let slope = 3.0 * m.sill() / (range * 0.25);
            let rounding = 4.0 * 3.0_f64.sqrt() * f64::EPSILON * magnitude;
            let bound = slope.mul_add(rounding, 4.0 * f64::EPSILON * m.sill());
            prop_assert!((table - direct).abs() <= bound, "{table} vs {direct}, bound {bound}");
        }
    }
}
