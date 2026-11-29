//! Polynomial drift terms for kriging with a trend (D-056, D-058).
//!
//! GSLIB's `kt3d` offers nine drift terms (`idrif`, in this order): `x`,
//! `y`, `z`, `xx`, `yy`, `zz`, `xy`, `xz`, `yz`, on top of ordinary
//! kriging's constant (`KT3D.FOR`, lines 508–519, 816–918).
//!
//! # Frames (D-058)
//!
//! A basis that is closed under translation (`xx` with `x`, `xy` with `x`
//! and `y`, …) gives the same weights in any frame. By default only such
//! bases are accepted, evaluated in a frame centred on the target; each
//! drift column is then scaled to the matrix's own scale, which changes the
//! Lagrange multipliers but not the weights, and keeps the rank test
//! (D-055) unit-free.
//!
//! GSLIB evaluates every basis relative to the target cell's lower-left
//! corner (`xa = x − xloc + 0.5·xsiz`, lines 691–693), so an incomplete
//! basis means something different at each target. [`DriftFrame::GslibLocal`]
//! reproduces that, for any basis.
//!
//! # External drift (D-060)
//!
//! [`Drift::with_external`] adds GSLIB's external drift (`ktype = 3`,
//! lines 921–929): one more constraint, `Σ wᵢ s(xᵢ) = s(x₀)`, on a
//! secondary variable known at every datum and at the target.

use std::fmt;

use crate::error::{Error, Result};
use crate::geometry::Point3;

/// One polynomial drift term, in GSLIB's `idrif` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriftTerm {
    /// Linear in x.
    X,
    /// Linear in y.
    Y,
    /// Linear in z.
    Z,
    /// Quadratic in x.
    Xx,
    /// Quadratic in y.
    Yy,
    /// Quadratic in z.
    Zz,
    /// Cross term xy.
    Xy,
    /// Cross term xz.
    Xz,
    /// Cross term yz.
    Yz,
}

impl DriftTerm {
    /// Every term, in GSLIB's `idrif` order.
    pub const ALL: [Self; 9] = [
        Self::X,
        Self::Y,
        Self::Z,
        Self::Xx,
        Self::Yy,
        Self::Zz,
        Self::Xy,
        Self::Xz,
        Self::Yz,
    ];

    const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
            Self::Xx => 3,
            Self::Yy => 4,
            Self::Zz => 5,
            Self::Xy => 6,
            Self::Xz => 7,
            Self::Yz => 8,
        }
    }

    /// The term's value at `u` (coordinates in the drift frame).
    #[must_use]
    pub fn eval(self, [x, y, z]: [f64; 3]) -> f64 {
        match self {
            Self::X => x,
            Self::Y => y,
            Self::Z => z,
            Self::Xx => x * x,
            Self::Yy => y * y,
            Self::Zz => z * z,
            Self::Xy => x * y,
            Self::Xz => x * z,
            Self::Yz => y * z,
        }
    }

    /// The linear terms a translation of this term produces.
    const fn needs(self) -> &'static [Self] {
        match self {
            Self::X | Self::Y | Self::Z => &[],
            Self::Xx => &[Self::X],
            Self::Yy => &[Self::Y],
            Self::Zz => &[Self::Z],
            Self::Xy => &[Self::X, Self::Y],
            Self::Xz => &[Self::X, Self::Z],
            Self::Yz => &[Self::Y, Self::Z],
        }
    }
}

impl fmt::Display for DriftTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
            Self::Xx => "xx",
            Self::Yy => "yy",
            Self::Zz => "zz",
            Self::Xy => "xy",
            Self::Xz => "xz",
            Self::Yz => "yz",
        })
    }
}

/// A set of drift terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DriftBasis {
    terms: [bool; 9],
}

impl DriftBasis {
    /// The empty basis: ordinary kriging.
    pub const EMPTY: Self = Self { terms: [false; 9] };

    /// The basis holding `terms` (repeats are ignored).
    #[must_use]
    pub fn new(terms: &[DriftTerm]) -> Self {
        let mut basis = Self::EMPTY;
        for t in terms {
            if let Some(slot) = basis.terms.get_mut(t.index()) {
                *slot = true;
            }
        }
        basis
    }

    /// Whether the basis holds `term`.
    #[must_use]
    pub fn contains(&self, term: DriftTerm) -> bool {
        self.terms.get(term.index()).copied().unwrap_or(false)
    }

    /// The terms, in GSLIB's order.
    pub fn terms(&self) -> impl Iterator<Item = DriftTerm> + '_ {
        DriftTerm::ALL.into_iter().filter(|&t| self.contains(t))
    }

    /// Number of terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.iter().filter(|&&t| t).count()
    }

    /// Whether the basis is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The terms missing for the basis to be closed under translation.
    #[must_use]
    pub fn missing_for_closure(&self) -> Vec<DriftTerm> {
        let mut missing: Vec<DriftTerm> = self
            .terms()
            .flat_map(|t| t.needs().iter().copied())
            .filter(|&t| !self.contains(t))
            .collect();
        missing.sort_unstable();
        missing.dedup();
        missing
    }
}

/// The frame drift terms are evaluated in (D-058).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DriftFrame {
    /// Centred on the target; only translation-closed bases.
    #[default]
    Centred,
    /// GSLIB's: relative to the lower-left corner of the target's cell,
    /// `x − target + cell_size/2`; any basis.
    GslibLocal {
        /// The cell size (GSLIB's `xsiz ysiz zsiz`).
        cell_size: [f64; 3],
    },
}

/// What a target with no more data than constraints becomes (D-056).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DriftDataRule {
    /// Solve whatever the number of data; the singular test decides.
    #[default]
    Solve,
    /// GSLIB's: unestimated when `1 ≤ n ≤ 1 + terms` (`KT3D.FOR`, lines
    /// 707–716), without solving. Ordinary kriging counts its constraint, so
    /// one datum is unestimated (F-014).
    GslibUnestimated,
}

/// The drift of ordinary kriging or kriging with a trend: its terms, frame
/// and data rule. Built only valid.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Drift {
    basis: DriftBasis,
    frame: DriftFrame,
    data_rule: DriftDataRule,
    /// External drift and what a target without its secondary value
    /// becomes; `None` without external drift.
    external: Option<OnMissingSecondary>,
    /// Whether the value or the trend is estimated.
    quantity: Quantity,
}

/// What kriging with a drift estimates (D-061).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quantity {
    /// The variable.
    #[default]
    Value,
    /// The trend, GSLIB's `itrend = 1`: the data rows of the right-hand side
    /// are zero (`KT3D.FOR` lines 942–947), so the weights give the
    /// generalised-least-squares drift at the target.
    Trend(TrendVariance),
}

/// The variance reported when estimating the trend (D-061).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrendVariance {
    /// The trend's error variance `E[(m* − m)²] = wᵀCw`. Needs a model with
    /// a sill.
    #[default]
    Error,
    /// GSLIB's: `C̄(B, B) + wᵀCw`, from its zeroed right-hand side.
    Gslib,
}

/// What a target whose secondary value is missing becomes (D-060). A
/// datum's missing secondary value is always an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnMissingSecondary {
    /// Fail with [`Error::InvalidInput`] naming the target.
    #[default]
    Error,
    /// Unestimated, as GSLIB writes `UNEST` for a value outside the
    /// trimming limits (`KT3D.FOR`, lines 659–667).
    Unestimated,
}

impl Drift {
    /// No terms beyond ordinary kriging's constant, with the default rules.
    pub const NONE: Self = Self {
        basis: DriftBasis::EMPTY,
        frame: DriftFrame::Centred,
        data_rule: DriftDataRule::Solve,
        external: None,
        quantity: Quantity::Value,
    };

    /// # Errors
    /// [`Error::InvalidInput`] if the basis is not translation-closed in
    /// [`DriftFrame::Centred`] (naming the missing terms), or a cell size
    /// is not finite and positive.
    pub fn new(basis: DriftBasis, frame: DriftFrame, data_rule: DriftDataRule) -> Result<Self> {
        match frame {
            DriftFrame::Centred => {
                let missing = basis.missing_for_closure();
                if !missing.is_empty() {
                    let names: Vec<String> = missing.iter().map(ToString::to_string).collect();
                    return Err(Error::invalid(
                        "drift basis",
                        format!(
                            "not closed under translation: add {} (or use DriftFrame::GslibLocal)",
                            names.join(", ")
                        ),
                    ));
                }
            }
            DriftFrame::GslibLocal { cell_size } => {
                if !cell_size.iter().all(|s| s.is_finite() && *s > 0.0) {
                    return Err(Error::invalid(
                        "cell size",
                        format!("must be finite and positive, got {cell_size:?}"),
                    ));
                }
            }
        }
        Ok(Self {
            basis,
            frame,
            data_rule,
            external: None,
            quantity: Quantity::Value,
        })
    }

    /// The same drift, estimating `quantity` (the trend with GSLIB's
    /// `itrend = 1`).
    #[must_use]
    pub const fn estimating(self, quantity: Quantity) -> Self {
        Self { quantity, ..self }
    }

    /// What is estimated.
    #[must_use]
    pub const fn quantity(&self) -> Quantity {
        self.quantity
    }

    /// The same drift plus GSLIB's external drift (`ktype = 3`).
    #[must_use]
    pub const fn with_external(self, on_missing: OnMissingSecondary) -> Self {
        Self {
            external: Some(on_missing),
            ..self
        }
    }

    /// The external drift's missing-value policy, if there is one.
    #[must_use]
    pub const fn external(&self) -> Option<OnMissingSecondary> {
        self.external
    }

    /// The drift terms.
    #[must_use]
    pub const fn basis(&self) -> DriftBasis {
        self.basis
    }

    /// The frame.
    #[must_use]
    pub const fn frame(&self) -> DriftFrame {
        self.frame
    }

    /// The rule for too few data.
    #[must_use]
    pub const fn data_rule(&self) -> DriftDataRule {
        self.data_rule
    }

    /// Constraints: ordinary kriging's, one per term, and one for the
    /// external drift (GSLIB's `mdt`).
    #[must_use]
    pub fn constraints(&self) -> usize {
        1 + self.basis.len() + usize::from(self.external.is_some())
    }

    /// `p` in the drift frame for `target`.
    pub(crate) fn frame_coordinates(&self, p: Point3, target: Point3) -> [f64; 3] {
        match self.frame {
            DriftFrame::Centred => [p.x - target.x, p.y - target.y, p.z - target.z],
            DriftFrame::GslibLocal { cell_size } => gslib_local(p, target, cell_size),
        }
    }
}

/// GSLIB's drift coordinates: `x − xloc + 0.5·xsiz` in `kt3d`'s operation
/// order (lines 691–693), for its pivot test.
pub(crate) fn gslib_local(p: Point3, target: Point3, [sx, sy, sz]: [f64; 3]) -> [f64; 3] {
    #[expect(
        clippy::suboptimal_flops,
        reason = "kt3d's unfused x − xloc + 0.5·xsiz"
    )]
    let c = |a: f64, t: f64, s: f64| a - t + 0.5 * s;
    [
        c(p.x, target.x, sx),
        c(p.y, target.y, sy),
        c(p.z, target.z, sz),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_names_missing_terms() {
        use DriftTerm::{X, Xx, Xy, Y, Yy, Z, Zz};
        let full = DriftBasis::new(&[X, Y, Xx, Yy, Xy]);
        assert!(full.missing_for_closure().is_empty(), "full 2-D quadratic");
        assert_eq!(DriftBasis::new(&[Xx]).missing_for_closure(), vec![X]);
        assert_eq!(
            DriftBasis::new(&[Xy, Zz]).missing_for_closure(),
            vec![X, Y, Z]
        );
        let err = Drift::new(
            DriftBasis::new(&[Xx]),
            DriftFrame::Centred,
            DriftDataRule::Solve,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("add x"), "{err}");
        let gslib = DriftFrame::GslibLocal {
            cell_size: [1.0; 3],
        };
        assert!(
            Drift::new(DriftBasis::new(&[Xx]), gslib, DriftDataRule::Solve).is_ok(),
            "GSLIB's frame takes any basis"
        );
        let bad = DriftFrame::GslibLocal {
            cell_size: [1.0, 0.0, 1.0],
        };
        assert!(
            Drift::new(DriftBasis::EMPTY, bad, DriftDataRule::Solve).is_err(),
            "zero cell"
        );
        assert_eq!(
            DriftBasis::new(&[Zz, Z, Z]).terms().collect::<Vec<_>>(),
            vec![Z, Zz]
        );
    }

    #[test]
    fn frames() {
        let d = Drift::new(
            DriftBasis::EMPTY,
            DriftFrame::GslibLocal {
                cell_size: [2.0, 4.0, 1.0],
            },
            DriftDataRule::Solve,
        )
        .unwrap();
        let t = Point3::new(10.0, 10.0, 0.0);
        let bits = |v: [f64; 3]| v.map(f64::to_bits);
        assert_eq!(bits(d.frame_coordinates(t, t)), bits([1.0, 2.0, 0.5]));
        let centred = Drift::NONE.frame_coordinates(Point3::new(11.0, 9.0, 0.0), t);
        assert_eq!(bits(centred), bits([1.0, -1.0, 0.0]));
        assert_eq!(
            bits(gslib_local(t, t, [2.0, 4.0, 1.0])),
            bits([1.0, 2.0, 0.5])
        );
    }
}
