//! GSLIB's own super-block data search (`vendor/gslib-2.0/src/GSLIB/
//! SETSUPR.FOR`, `PICKSUPR.FOR`, `SRCHSUPR.FOR`), for the exact-stream mode
//! (`docs/spec/sgsim.md` D-093, D-102).
//!
//! [`super::SuperBlock`] finds exactly [`super::BruteForce`]'s candidates in
//! a total order (D-024, D-025). GSLIB's candidates for a target come in the
//! order its super blocks list them, and are then sorted by `sortem` on
//! their squared distances, which leaves equal distances in an order that
//! depends on that list. Reproducing which datum survives an `ndmax` cut
//! between equal distances therefore needs GSLIB's whole procedure:
//!
//! - **`setsupr`:** `min(n, MAXSB)` blocks per axis over the simulation
//!   grid's extent; each datum's block from `getindx`; the data sorted by
//!   block with [`gslib_sortem`], so a block's data are in `sortem`'s order.
//! - **`picksup`:** block offsets in loop order (x outermost, z innermost),
//!   kept where the shortest squared distance between the 8 corners of two
//!   blocks is within `radius²`. GSLIB tests only corners, so under a
//!   rotated anisotropic search it can drop a block holding data inside the
//!   ellipsoid (F-015): this reproduces that too.
//! - **`srchsupr`:** from the target's block, each listed block in turn, its
//!   data kept where `sqdist ≤ radius²`, then [`gslib_sortem`] on `sqdist`.
//!
//! Distances are GSLIB's (`GslibRotation`), so ties and near-ties are
//! GSLIB's too. [`super::DataSearch::select_gslib`] then applies the octant
//! rule and the `ndmax` cut as for any search.

use crate::error::{Error, Result};
use crate::geometry::{GslibRotation, Point3};
use crate::num::{floor_index, to_f64, to_f64_signed};
use crate::sample::Sample;
use crate::simulation::Grid;
use crate::sort::gslib_sortem;

use super::{Candidate, SearchEllipsoid};

/// GSLIB's super-block search over a simulation grid (see the module).
#[derive(Debug, Clone, PartialEq)]
pub struct GslibSuperBlock {
    /// The ellipsoid it was built for.
    ellipsoid: SearchEllipsoid,
    rotation: GslibRotation,
    radsqd: f64,
    /// `nxsup, nysup, nzsup`.
    counts: [usize; 3],
    /// `xmnsup, ymnsup, zmnsup`.
    origin: [f64; 3],
    /// `xsizsup, ysizsup, zsizsup`.
    size: [f64; 3],
    /// The data in `setsupr`'s order: input row and location.
    data: Vec<(usize, [f64; 3])>,
    /// `nisb`: block `b` (from 0) holds `data[ends[b − 1]..ends[b]]`.
    ends: Vec<usize>,
    /// `picksup`'s block offsets, in its order.
    offsets: Vec<[i64; 3]>,
}

/// GSLIB's `getindx`: the 1-based cell of `loc` on `n` cells of size `siz`
/// from the first centre `min`, clamped to `1..=n`.
fn getindx(n: usize, min: f64, siz: f64, loc: f64) -> usize {
    let v = (loc - min) / siz + 1.5;
    match floor_index(v) {
        Some(i) => i.clamp(1, n.max(1)),
        None if v > 0.0 => n.max(1),
        None => 1,
    }
}

fn signed(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The super-block grid.
struct Blocks {
    counts: [usize; 3],
    origin: [f64; 3],
    size: [f64; 3],
}

impl Blocks {
    /// `getindx` along each axis: the 1-based block of a location.
    fn cell(&self, c: [f64; 3]) -> [usize; 3] {
        let [nx, ny, nz] = self.counts;
        let [ox, oy, oz] = self.origin;
        let [sx, sy, sz] = self.size;
        let [x, y, z] = c;
        [
            getindx(nx, ox, sx, x),
            getindx(ny, oy, sy, y),
            getindx(nz, oz, sz, z),
        ]
    }
}

impl GslibSuperBlock {
    /// `setsupr` and `picksup` for `samples` on `grid`, under `ellipsoid`,
    /// with at most `max` blocks per axis (`MAXSBX, MAXSBY, MAXSBZ`: 21, 21
    /// and 1 in the stock `sgsim`).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if a count in `max` is 0, the ellipsoid has no
    /// finite radius, or a location is not finite.
    pub fn new(
        grid: &Grid,
        samples: &[Sample],
        ellipsoid: &SearchEllipsoid,
        max: [usize; 3],
    ) -> Result<Self> {
        if max.contains(&0) {
            return Err(Error::invalid(
                "super blocks",
                format!("each count must be at least 1, got {max:?}"),
            ));
        }
        let (rotation, radsqd) = ellipsoid.gslib()?;
        let first = grid.node(0).delta(Point3::default());
        let mut counts = [1; 3];
        let mut size = [0.0; 3];
        let mut origin = [0.0; 3];
        let axes = grid
            .counts()
            .into_iter()
            .zip(max)
            .zip(grid.spacing())
            .zip(first);
        for (((c, s), o), (((n, m), siz), mn)) in
            counts.iter_mut().zip(&mut size).zip(&mut origin).zip(axes)
        {
            // setsupr: nxsup = min(nx, MAXSBX), xsizsup = nx·xsiz/nxsup,
            // xmnsup = (xmn − xsiz/2) + xsizsup/2.
            *c = n.min(m).max(1);
            *s = to_f64(n) * siz / to_f64(*c);
            #[expect(
                clippy::suboptimal_flops,
                reason = "setsupr's arithmetic, unfused, bit for bit"
            )]
            let start = (mn - 0.5 * siz) + 0.5 * *s;
            *o = start;
        }
        let blocks = Blocks {
            counts,
            origin,
            size,
        };
        let [per_row, per_column, _] = counts;
        let mut keys = Vec::with_capacity(samples.len());
        let mut located = Vec::with_capacity(samples.len());
        let mut nisb = vec![0_usize; counts.iter().product()];
        for (row, s) in samples.iter().enumerate() {
            let p = s.location();
            if !p.is_finite() {
                return Err(Error::invalid(
                    "conditioning data",
                    format!("row {} has a location that is not finite", row + 1),
                ));
            }
            let c = [p.x, p.y, p.z];
            let [ix, iy, iz] = blocks.cell(c);
            let ii = ix + (iy - 1) * per_row + (iz - 1) * per_row * per_column;
            keys.push(to_f64(ii));
            if let Some(count) = nisb.get_mut(ii - 1) {
                *count += 1;
            }
            located.push((row, c));
        }
        let data = gslib_sortem(&keys)?
            .into_iter()
            .filter_map(|i| located.get(i).copied())
            .collect();
        let mut total = 0;
        let ends = nisb
            .into_iter()
            .map(|count| {
                total += count;
                total
            })
            .collect();
        Ok(Self {
            ellipsoid: *ellipsoid,
            rotation,
            radsqd,
            counts,
            origin,
            size,
            data,
            ends,
            offsets: picksup(counts, size, &rotation, radsqd),
        })
    }

    /// The ellipsoid it was built for.
    #[must_use]
    pub const fn ellipsoid(&self) -> &SearchEllipsoid {
        &self.ellipsoid
    }

    /// The data's input rows in `setsupr`'s order: sorted by block, a
    /// block's data in `sortem`'s order.
    pub(crate) fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.data.iter().map(|&(row, _)| row)
    }

    /// `srchsupr` without its octant rule: every datum GSLIB finds for
    /// `target`, in its order.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the target is not finite.
    pub fn candidates(&self, target: Point3) -> Result<Vec<Candidate>> {
        if !target.is_finite() {
            return Err(Error::invalid("search target", "is not finite"));
        }
        let t = [target.x, target.y, target.z];
        let blocks = Blocks {
            counts: self.counts,
            origin: self.origin,
            size: self.size,
        };
        let [ix, iy, iz] = blocks.cell(t).map(signed);
        let [nx, ny, nz] = self.counts.map(signed);
        let mut found = Vec::new();
        let mut keys = Vec::new();
        for &[ox, oy, oz] in &self.offsets {
            let (bx, by, bz) = (ix + ox, iy + oy, iz + oz);
            if bx <= 0 || bx > nx || by <= 0 || by > ny || bz <= 0 || bz > nz {
                continue;
            }
            let ii = bx + (by - 1) * nx + (bz - 1) * nx * ny;
            let Ok(b) = usize::try_from(ii - 1) else {
                continue;
            };
            let start = b
                .checked_sub(1)
                .and_then(|p| self.ends.get(p))
                .copied()
                .unwrap_or(0);
            let end = self.ends.get(b).copied().unwrap_or(start);
            for &(row, c) in self.data.get(start..end).unwrap_or(&[]) {
                let hsqd = self.rotation.sqdist(t, c);
                if hsqd > self.radsqd {
                    continue;
                }
                let [cx, cy, cz] = c;
                found.push(Candidate {
                    row,
                    squared_distance: hsqd,
                    offset: [cx - target.x, cy - target.y, cz - target.z],
                });
                keys.push(hsqd);
            }
        }
        Ok(gslib_sortem(&keys)?
            .into_iter()
            .filter_map(|i| found.get(i).copied())
            .collect())
    }
}

/// `picksup`: the block offsets to search, in loop order (x outermost).
#[expect(
    clippy::suboptimal_flops,
    reason = "reproduce GSLIB's unfused arithmetic bit for bit"
)]
fn picksup(
    counts: [usize; 3],
    size: [f64; 3],
    rotation: &GslibRotation,
    radsqd: f64,
) -> Vec<[i64; 3]> {
    const CORNERS: [f64; 2] = [-1.0, 1.0];
    let [nx, ny, nz] = counts.map(|n| signed(n) - 1);
    let [xs, ys, zs] = size;
    let mut offsets = Vec::new();
    for i in -nx..=nx {
        for j in -ny..=ny {
            for k in -nz..=nz {
                let xo = to_f64_signed(i) * xs;
                let yo = to_f64_signed(j) * ys;
                let zo = to_f64_signed(k) * zs;
                let mut shortest = 1.0e21;
                for i1 in CORNERS {
                    for j1 in CORNERS {
                        for k1 in CORNERS {
                            for i2 in CORNERS {
                                for j2 in CORNERS {
                                    for k2 in CORNERS {
                                        let xdis = (i1 - i2) * 0.5 * xs + xo;
                                        let ydis = (j1 - j2) * 0.5 * ys + yo;
                                        let zdis = (k1 - k2) * 0.5 * zs + zo;
                                        let hsqd = rotation.sqdist([0.0; 3], [xdis, ydis, zdis]);
                                        if hsqd < shortest {
                                            shortest = hsqd;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if shortest <= radsqd {
                    offsets.push([i, j, k]);
                }
            }
        }
    }
    offsets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Angles, Ranges};
    use crate::search::{BruteForce, DataSearch, Neighbourhood};
    use crate::simulation::Axis;
    use proptest::prelude::*;

    fn grid(nx: usize, ny: usize) -> Grid {
        let axis = |count| Axis {
            count,
            first_center: 0.5,
            spacing: 1.0,
        };
        Grid::new(axis(nx), axis(ny), axis(1)).unwrap()
    }

    fn at(x: f64, y: f64) -> Sample {
        Sample::new(Point3::new(x, y, 0.5), 0.0).unwrap()
    }

    const STOCK: [usize; 3] = [21, 21, 1];

    #[test]
    fn gslib_data_search_is_srchsuprs_traced_by_hand() {
        // D-102: four data at distance 1 from the centre of 3 × 3 nodes,
        // one super block per node. setsupr's block keys in input order are
        // 4, 2, 8, 6, so its data order is rows 1, 0, 3, 2; picksup lists
        // blocks x outermost, so srchsupr meets rows 0, 1, 2, 3, every
        // sqdist exactly 1 under GSLIB's rotation. sortem of four equal keys
        // leaves [2, 3, 0, 1] (F-048), as a run of the vendored routines
        // gives (F-049).
        let g = grid(3, 3);
        let data = [at(0.5, 1.5), at(1.5, 0.5), at(1.5, 2.5), at(2.5, 1.5)];
        let ellipsoid = SearchEllipsoid::isotropic(1.0).unwrap();
        let block = GslibSuperBlock::new(&g, &data, &ellipsoid, STOCK).unwrap();
        let centre = Point3::new(1.5, 1.5, 0.5);
        let rows: Vec<usize> = block
            .candidates(centre)
            .unwrap()
            .iter()
            .map(|c| c.row)
            .collect();
        assert_eq!(rows, [2, 3, 0, 1]);
        // An ndmax of 2 so keeps rows 2 and 3, where the total order
        // (D-024) keeps 0 and 1.
        let search = DataSearch::new(ellipsoid, 0, 2).unwrap();
        assert_eq!(search.select_gslib(&block, centre).unwrap(), [2, 3]);
        assert_eq!(
            search.select(&BruteForce::new(&data), centre).unwrap(),
            [0, 1]
        );
        // In one super block, setsupr's sortem of four equal block keys
        // orders the data [2, 3, 0, 1] first, and srchsupr's sortem of
        // their equal distances then gives [0, 1, 2, 3] (F-049).
        let one = GslibSuperBlock::new(&g, &data, &ellipsoid, [1, 1, 1]).unwrap();
        let in_one: Vec<usize> = one
            .candidates(centre)
            .unwrap()
            .iter()
            .map(|c| c.row)
            .collect();
        assert_eq!(in_one, [0, 1, 2, 3]);
        // A search over another ellipsoid is refused.
        let other = DataSearch::new(SearchEllipsoid::isotropic(2.0).unwrap(), 0, 2).unwrap();
        assert!(other.select_gslib(&block, centre).is_err());
    }

    #[test]
    fn super_blocks_cover_the_grid_like_setsupr() {
        // setsupr: min(n, MAXSB) blocks of n·xsiz/nsup from
        // (xmn − xsiz/2) + xsizsup/2; data outside the grid are clamped
        // into the edge blocks (getindx).
        let g = grid(30, 4);
        let data = [at(-3.0, 0.2), at(31.0, 3.9), at(15.0, 2.0)];
        let block =
            GslibSuperBlock::new(&g, &data, &SearchEllipsoid::isotropic(2.0).unwrap(), STOCK)
                .unwrap();
        assert_eq!(block.counts, [21, 4, 1]);
        assert_eq!(block.size[0].to_bits(), (30.0_f64 / 21.0).to_bits());
        assert_eq!(
            block.origin[0].to_bits(),
            (0.5 * (30.0_f64 / 21.0)).to_bits()
        );
        assert_eq!(block.ends.last(), Some(&3));
        assert_eq!(block.ends.first(), Some(&1), "row 0 clamps into block 1");
        assert!(GslibSuperBlock::new(&g, &data, &SearchEllipsoid::unlimited(), STOCK).is_err());
        assert!(
            GslibSuperBlock::new(
                &g,
                &data,
                &SearchEllipsoid::isotropic(2.0).unwrap(),
                [0, 1, 1]
            )
            .is_err()
        );
    }

    proptest! {
        #[test]
        fn an_axis_aligned_search_finds_every_datum_in_range(
            points in prop::collection::vec((0.0_f64..12.0, 0.0_f64..9.0), 1..60),
            target in (0_usize..12, 0_usize..9),
            radius in 0.7_f64..6.0,
            minor in 0.3_f64..1.0,
        ) {
            // picksup's corner test misses no block when the search is not
            // rotated (F-049); away from the radius the candidates are then
            // BruteForce's, sorted by distance.
            let g = grid(12, 9);
            let data: Vec<Sample> = points.iter().map(|&(x, y)| at(x, y)).collect();
            let ellipsoid = SearchEllipsoid::new(
                Angles::default(),
                Ranges { major: radius, minor: radius * minor, vertical: radius },
            )
            .unwrap();
            let block = GslibSuperBlock::new(&g, &data, &ellipsoid, [5, 4, 1]).unwrap();
            let t = Point3::new(0.5 + to_f64(target.0), 0.5 + to_f64(target.1), 0.5);
            let ours = block.candidates(t).unwrap();
            prop_assert!(ours.windows(2).all(|w| w[0].squared_distance <= w[1].squared_distance));
            let r2 = radius * radius;
            let mut rows: Vec<usize> = ours
                .iter()
                .filter(|c| (c.squared_distance - r2).abs() > 1e-9 * r2)
                .map(|c| c.row)
                .collect();
            let mut exact: Vec<usize> = BruteForce::new(&data)
                .candidates(&ellipsoid, t)
                .iter()
                .filter(|c| (c.squared_distance - r2).abs() > 1e-9 * r2)
                .map(|c| c.row)
                .collect();
            rows.sort_unstable();
            exact.sort_unstable();
            prop_assert_eq!(rows, exact);
        }
    }
}
