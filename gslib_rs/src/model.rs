//! Variogram models: nugget plus nested structures (GSLIB `cova3`).

use std::f64::consts::PI;

use crate::error::{Error, Result};
use crate::geometry::{Angles, Anisotropy, COINCIDENT, GslibRotation, Point3, Ranges};

/// The shape of one nested structure, with GSLIB's practical-range scaling.
/// At the range `a`, the exponential reaches 1 − e⁻³ ≈ 95% of its sill and
/// the Gaussian 1 − e⁻⁹ ≈ 99.99%.
///
/// Verified against `vendor/gslib-2.0/src/GSLIB/COVA3.FOR` (F-004 in
/// `docs/spec/decisions.md`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Kind {
    /// γ = c·(1.5·h/a − 0.5·(h/a)³) for h < a, else c. GSLIB type 1.
    Spherical,
    /// γ = c·(1 − exp(−3h/a)). GSLIB type 2.
    Exponential,
    /// γ = c·(1 − exp(−(3h/a)²)). GSLIB type 3.
    Gaussian,
    /// γ = c·(h/a)^ω with 0 < ω < 2; no sill. GSLIB type 4.
    ///
    /// GSLIB stores ω in the range slot; here the range `a` is a unit
    /// distance (use 1 to match GSLIB) and its ratios still give anisotropy.
    ///
    /// Unlike GSLIB 2.0, a nugget still applies at h > 0: GSLIB's `cova3`
    /// cancels it out of γ for power models (a defect; F-006 in
    /// `docs/spec/decisions.md`).
    Power {
        /// The exponent ω, strictly between 0 and 2.
        exponent: f64,
    },
    /// γ = c·(1 − cos(π·h/a)). GSLIB type 5. Only valid in 1-D; GSLIB uses
    /// it along one direction.
    HoleEffect,
}

/// One nested structure: a shape, a sill contribution, and an anisotropy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Structure {
    kind: Kind,
    contribution: f64,
    major: f64,
    anisotropy: Anisotropy,
    /// As given, for GSLIB's own rotation ([`GslibCova3`]).
    angles: Angles,
    ranges: Ranges,
}

impl Structure {
    /// A structure with the given orientation and ranges.
    ///
    /// The contribution may be negative (needed for cross-variograms);
    /// [`VariogramModel::new`] rejects negative contributions for direct
    /// variograms.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the contribution is not finite, the ranges
    /// or angles are invalid, or a power exponent is outside (0, 2).
    pub fn new(kind: Kind, contribution: f64, angles: Angles, ranges: Ranges) -> Result<Self> {
        if !contribution.is_finite() {
            return Err(Error::invalid("structure contribution", "must be finite"));
        }
        if let Kind::Power { exponent } = kind
            && !(exponent > 0.0 && exponent < 2.0)
        {
            return Err(Error::invalid(
                "power exponent",
                format!("must be strictly between 0 and 2, got {exponent}"),
            ));
        }
        Ok(Self {
            kind,
            contribution,
            major: ranges.major,
            anisotropy: Anisotropy::new(angles, ranges)?,
            angles,
            ranges,
        })
    }

    /// An isotropic structure.
    ///
    /// # Errors
    /// As for [`Structure::new`].
    pub fn isotropic(kind: Kind, contribution: f64, range: f64) -> Result<Self> {
        Self::new(
            kind,
            contribution,
            Angles::default(),
            Ranges::isotropic(range),
        )
    }

    /// The structure's shape.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// The sill contribution `c`.
    #[must_use]
    pub const fn contribution(&self) -> f64 {
        self.contribution
    }

    /// γ for this structure alone at separation `a`–`b`.
    fn gamma(&self, a: Point3, b: Point3) -> f64 {
        let hr = self.anisotropy.scaled_distance(a, b) / self.major;
        let c = self.contribution;
        match self.kind {
            Kind::Spherical => {
                if hr < 1.0 {
                    c * hr * (-0.5 * hr).mul_add(hr, 1.5)
                } else {
                    c
                }
            }
            Kind::Exponential => c * -(-3.0 * hr).exp_m1(),
            Kind::Gaussian => {
                let s = 3.0 * hr;
                c * -(-s * s).exp_m1()
            }
            Kind::Power { exponent } => c * hr.powf(exponent),
            Kind::HoleEffect => c * (1.0 - (PI * hr).cos()),
        }
    }
}

/// A variogram model: a nugget effect plus zero or more nested structures.
#[derive(Debug, Clone, PartialEq)]
pub struct VariogramModel {
    nugget: f64,
    structures: Vec<Structure>,
}

impl VariogramModel {
    /// A model for a direct variogram (one variable with itself).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the nugget or any contribution is negative
    /// or not finite, or the model is identically zero.
    pub fn new(nugget: f64, structures: Vec<Structure>) -> Result<Self> {
        if !(nugget.is_finite() && nugget >= 0.0) {
            return Err(Error::invalid(
                "nugget",
                format!("must be finite and >= 0, got {nugget}"),
            ));
        }
        if let Some(s) = structures.iter().find(|s| s.contribution < 0.0) {
            return Err(Error::invalid(
                "structure contribution",
                format!(
                    "must be >= 0 for a direct variogram, got {}",
                    s.contribution
                ),
            ));
        }
        let total = nugget + structures.iter().map(|s| s.contribution).sum::<f64>();
        if total <= 0.0 {
            return Err(Error::invalid(
                "variogram model",
                "total sill must be positive",
            ));
        }
        Ok(Self { nugget, structures })
    }

    /// A model for a cross-variogram between two variables. Contributions,
    /// including the nugget, may be negative or zero.
    ///
    /// Validity of the joint model (the linear model of coregionalization) is
    /// not checked yet.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the nugget is not finite.
    pub fn cross(nugget: f64, structures: Vec<Structure>) -> Result<Self> {
        if !nugget.is_finite() {
            return Err(Error::invalid("nugget", "must be finite"));
        }
        Ok(Self { nugget, structures })
    }

    /// The nugget effect `c0`.
    #[must_use]
    pub const fn nugget(&self) -> f64 {
        self.nugget
    }

    /// The nested structures.
    #[must_use]
    pub fn structures(&self) -> &[Structure] {
        &self.structures
    }

    /// The semivariogram γ between two locations. γ is exactly 0 for
    /// coincident points; the nugget applies at any non-zero separation.
    #[must_use]
    pub fn gamma(&self, a: Point3, b: Point3) -> f64 {
        if a.distance(b) < COINCIDENT {
            return 0.0;
        }
        self.nugget + self.structures.iter().map(|s| s.gamma(a, b)).sum::<f64>()
    }

    /// γ with the nugget at every separation, including zero: `c0 + Σ γₛ`.
    /// The nugget is a point-support effect that block averages remove
    /// (D-057): this is the variogram between two points of a block's
    /// discretisation, or a point and one, once the nugget is removed where
    /// they coincide.
    pub(crate) fn block_gamma(&self, a: Point3, b: Point3) -> f64 {
        self.nugget + self.structures.iter().map(|s| s.gamma(a, b)).sum::<f64>()
    }

    /// The sill, `c0 + Σc`, or `None` if a power structure makes it infinite.
    #[must_use]
    pub fn sill(&self) -> Option<f64> {
        let has_power = self
            .structures
            .iter()
            .any(|s| matches!(s.kind, Kind::Power { .. }));
        (!has_power)
            .then(|| self.nugget + self.structures.iter().map(|s| s.contribution).sum::<f64>())
    }
}

/// A variogram model with a finite sill, and hence a covariance
/// C(h) = sill − γ(h).
///
/// Simple kriging, cokriging, and the sequential simulations need a
/// covariance. GSLIB fakes one for the power model by subtracting γ from a
/// large constant (`PMX = 999.` in `COVA3.FOR`); here that is a type error
/// instead.
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceModel {
    model: VariogramModel,
    sill: f64,
}

impl TryFrom<VariogramModel> for CovarianceModel {
    type Error = Error;

    fn try_from(model: VariogramModel) -> Result<Self> {
        let sill = model.sill().ok_or(Error::NoCovariance)?;
        Ok(Self { model, sill })
    }
}

impl CovarianceModel {
    /// The covariance between two locations.
    #[must_use]
    pub fn covariance(&self, a: Point3, b: Point3) -> f64 {
        self.sill - self.model.gamma(a, b)
    }

    /// C(0), the sill.
    #[must_use]
    pub const fn sill(&self) -> f64 {
        self.sill
    }

    /// The underlying variogram model.
    #[must_use]
    pub const fn variogram(&self) -> &VariogramModel {
        &self.model
    }
}

/// GSLIB's `cova3` in GSLIB's own arithmetic (`vendor/gslib-2.0/src/GSLIB/
/// COVA3.FOR`), for the exact-stream mode's spiral keys (D-102).
///
/// [`CovarianceModel::covariance`] is the same covariance in exact
/// arithmetic, from γ. This one is `cova3`'s: `cmax = c0 + Σ cc`; `cmax`
/// where structure 1's squared distance is below 10⁻¹⁰; otherwise the sum of
/// each structure's covariance (the nugget left out), each with its own
/// [`GslibRotation`], its π literal (`3.14159265`) and Fortran's order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GslibCova3 {
    cmax: f64,
    structures: Vec<(Kind, f64, f64, GslibRotation)>,
}

impl GslibCova3 {
    /// `cova3`'s view of `model`, as `sgsim` sets it up (`SGSIM.FOR`
    /// l. 238–245, 750–754): `anis = a_minor / max(a, 10⁻²⁰)`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the model has no structure (GSLIB needs
    /// `nst ≥ 1`) or a power structure (`sgsim` refuses one).
    pub(crate) fn new(model: &CovarianceModel) -> Result<Self> {
        const EPSLON: f64 = 1e-20;
        let structures = model.variogram().structures();
        if structures.is_empty() {
            return Err(Error::invalid(
                "variogram model",
                "GSLIB's cova3 needs at least one structure",
            ));
        }
        let mut cmax = model.variogram().nugget();
        let mut kept = Vec::with_capacity(structures.len());
        for s in structures {
            if matches!(s.kind, Kind::Power { .. }) {
                return Err(Error::invalid(
                    "variogram model",
                    "GSLIB's sgsim refuses a power structure",
                ));
            }
            cmax += s.contribution;
            let a = s.ranges.major.max(EPSLON);
            let rotation = GslibRotation::new(s.angles, s.ranges.minor / a, s.ranges.vertical / a);
            kept.push((s.kind, s.contribution, s.ranges.major, rotation));
        }
        Ok(Self {
            cmax,
            structures: kept,
        })
    }

    /// `cova3(x1, y1, z1, x2, y2, z2)`.
    #[expect(
        clippy::suboptimal_flops,
        reason = "reproduce GSLIB's unfused arithmetic bit for bit"
    )]
    pub(crate) fn cova(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        const EPSLON: f64 = 1e-10;
        #[expect(
            clippy::approx_constant,
            reason = "cova3's literal, reproduced on purpose for the exact mode"
        )]
        const PI: f64 = 3.141_592_65;
        let Some((_, _, _, first)) = self.structures.first() else {
            return self.cmax;
        };
        let hsqd = first.sqdist(a, b);
        if hsqd < EPSLON {
            return self.cmax;
        }
        let mut cova = 0.0;
        for (i, &(kind, cc, aa, rotation)) in self.structures.iter().enumerate() {
            let hsqd = if i == 0 { hsqd } else { rotation.sqdist(a, b) };
            let h = hsqd.sqrt();
            match kind {
                Kind::Spherical => {
                    let hr = h / aa;
                    if hr < 1.0 {
                        cova += cc * (1.0 - hr * (1.5 - 0.5 * hr * hr));
                    }
                }
                Kind::Exponential => cova += cc * (-(3.0 * h / aa)).exp(),
                Kind::Gaussian => {
                    let t = 3.0 * h / aa;
                    cova += cc * (-(t * t)).exp();
                }
                Kind::HoleEffect => cova += cc * (h / aa * PI).cos(),
                // Refused by `new`.
                Kind::Power { .. } => {}
            }
        }
        cova
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    const ORIGIN: Point3 = Point3::new(0.0, 0.0, 0.0);
    const EPS: f64 = 1e-12;

    fn at(h: f64) -> Point3 {
        Point3::new(h, 0.0, 0.0)
    }

    fn bits(v: f64) -> i64 {
        i64::from_ne_bytes(v.to_bits().to_ne_bytes())
    }

    fn rotated(kind: Kind, cc: f64, azimuth: f64, a: [f64; 3]) -> Structure {
        let angles = Angles {
            azimuth,
            dip: 0.0,
            plunge: 0.0,
        };
        let ranges = Ranges {
            major: a[0],
            minor: a[1],
            vertical: a[2],
        };
        Structure::new(kind, cc, angles, ranges).unwrap()
    }

    #[test]
    fn gslib_cova3_is_cova3s_bits() {
        // F-049: bits from a one-off run of the vendored COVA3.FOR.
        let model = CovarianceModel::try_from(
            VariogramModel::new(
                0.1,
                vec![
                    rotated(Kind::Spherical, 1.0, 0.0, [4.0; 3]),
                    rotated(Kind::Exponential, 0.5, 30.0, [10.0, 5.0, 10.0]),
                ],
            )
            .unwrap(),
        )
        .unwrap();
        let cova3 = GslibCova3::new(&model).unwrap();
        let o = [0.0; 3];
        assert_eq!(
            bits(cova3.cova(o, o)),
            4_609_884_578_576_439_706,
            "cmax 1.6"
        );
        assert_eq!(
            bits(cova3.cova(o, [3.0, 4.0, 0.0])),
            4_592_451_487_071_845_131
        );
        assert_eq!(
            bits(cova3.cova(o, [1e-6, 0.0, 0.0])),
            4_609_884_578_576_439_706,
            "below 10⁻¹⁰ squared, cmax"
        );
        assert_eq!(
            bits(cova3.cova([1.0, 2.0, 0.0], [-2.0, 5.0, 0.0])),
            4_586_190_242_029_477_776
        );
        let smooth = CovarianceModel::try_from(
            VariogramModel::new(
                0.0,
                vec![
                    rotated(Kind::Gaussian, 0.7, 0.0, [6.0; 3]),
                    rotated(Kind::HoleEffect, 0.3, 0.0, [8.0; 3]),
                ],
            )
            .unwrap(),
        )
        .unwrap();
        let cova3_smooth = GslibCova3::new(&smooth).unwrap();
        assert_eq!(
            bits(cova3_smooth.cova(o, [2.0, 0.0, 0.0])),
            4_602_132_039_724_546_447
        );
        assert_eq!(
            bits(cova3_smooth.cova(o, [3.0, 4.0, 0.0])),
            -4_630_532_414_728_418_584
        );
    }

    #[test]
    fn gslib_cova3_is_close_to_the_exact_covariance() {
        let model = CovarianceModel::try_from(
            VariogramModel::new(
                0.2,
                vec![
                    rotated(Kind::Spherical, 0.5, 30.0, [9.0, 4.0, 3.0]),
                    rotated(Kind::Gaussian, 0.3, 300.0, [5.0, 5.0, 2.0]),
                ],
            )
            .unwrap(),
        )
        .unwrap();
        let cova3 = GslibCova3::new(&model).unwrap();
        for h in [[1.0, 2.0, 0.5], [-3.0, 0.5, 1.0], [6.0, -6.0, 0.0]] {
            let exact = model.covariance(ORIGIN, Point3::new(h[0], h[1], h[2]));
            assert_abs_diff_eq!(cova3.cova([0.0; 3], h), exact, epsilon = 1e-8);
        }
    }

    fn single(kind: Kind, c: f64, a: f64) -> VariogramModel {
        VariogramModel::new(0.0, vec![Structure::isotropic(kind, c, a).unwrap()]).unwrap()
    }

    #[test]
    fn spherical_known_values() {
        let m = single(Kind::Spherical, 4.0, 2.0);
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(1.0)), 2.75, epsilon = EPS);
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(2.0)), 4.0, epsilon = EPS);
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(10.0)), 4.0, epsilon = EPS);
    }

    #[test]
    fn exponential_reaches_95_percent_at_practical_range() {
        let m = single(Kind::Exponential, 1.0, 10.0);
        assert_abs_diff_eq!(
            m.gamma(ORIGIN, at(10.0)),
            1.0 - (-3.0_f64).exp(),
            epsilon = EPS
        );
    }

    /// Regression: GSLIB's `COVA3.FOR` type 3 is `exp(-(3h/a)*(3h/a))`;
    /// gslib-rs previously used `exp(-3(h/a)²)` (F-004).
    #[test]
    fn gaussian_matches_gslib_cova3() {
        let m = single(Kind::Gaussian, 1.0, 10.0);
        assert_abs_diff_eq!(
            m.gamma(ORIGIN, at(10.0)),
            1.0 - (-9.0_f64).exp(),
            epsilon = EPS
        );
        let h = 4.0_f64;
        let expected = 1.0 - (-(3.0 * h / 10.0) * (3.0 * h / 10.0)).exp();
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(h)), expected, epsilon = EPS);
    }

    #[test]
    fn power_model_has_no_sill_or_covariance() {
        let m = single(Kind::Power { exponent: 1.5 }, 2.0, 1.0);
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(4.0)), 2.0 * 8.0, epsilon = EPS);
        assert_eq!(m.sill(), None);
        assert!(
            matches!(CovarianceModel::try_from(m), Err(Error::NoCovariance)),
            "power has no covariance"
        );
    }

    #[test]
    fn hole_effect_peaks_at_range() {
        let m = single(Kind::HoleEffect, 1.0, 5.0);
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(5.0)), 2.0, epsilon = EPS);
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(10.0)), 0.0, epsilon = EPS);
    }

    #[test]
    fn nugget_is_discontinuous_at_origin() {
        let m = VariogramModel::new(
            0.3,
            vec![Structure::isotropic(Kind::Spherical, 0.7, 10.0).unwrap()],
        )
        .unwrap();
        assert_abs_diff_eq!(m.gamma(ORIGIN, ORIGIN), 0.0);
        assert!(
            m.gamma(ORIGIN, at(1e-6)) > 0.3,
            "nugget applies at any separation"
        );
        let cov = CovarianceModel::try_from(m).unwrap();
        assert_abs_diff_eq!(cov.sill(), 1.0, epsilon = EPS);
        assert_abs_diff_eq!(cov.covariance(ORIGIN, ORIGIN), 1.0, epsilon = EPS);
        assert_abs_diff_eq!(cov.covariance(ORIGIN, at(20.0)), 0.0, epsilon = EPS);
    }

    #[test]
    fn nested_structures_add() {
        let m = VariogramModel::new(
            0.1,
            vec![
                Structure::isotropic(Kind::Spherical, 0.4, 5.0).unwrap(),
                Structure::isotropic(Kind::Exponential, 0.5, 30.0).unwrap(),
            ],
        )
        .unwrap();
        let h = 3.0;
        let expected = 0.1
            + single(Kind::Spherical, 0.4, 5.0).gamma(ORIGIN, at(h))
            + single(Kind::Exponential, 0.5, 30.0).gamma(ORIGIN, at(h));
        assert_abs_diff_eq!(m.gamma(ORIGIN, at(h)), expected, epsilon = EPS);
    }

    #[test]
    fn anisotropic_structure_uses_scaled_distance() {
        let s = Structure::new(
            Kind::Spherical,
            1.0,
            Angles::default(),
            Ranges {
                major: 10.0,
                minor: 5.0,
                vertical: 1.0,
            },
        )
        .unwrap();
        let m = VariogramModel::new(0.0, vec![s]).unwrap();
        // 5 east (minor axis) is as far as 10 north (major axis): both at range.
        assert_abs_diff_eq!(
            m.gamma(ORIGIN, Point3::new(5.0, 0.0, 0.0)),
            1.0,
            epsilon = EPS
        );
        assert_abs_diff_eq!(
            m.gamma(ORIGIN, Point3::new(0.0, 10.0, 0.0)),
            1.0,
            epsilon = EPS
        );
        assert!(
            m.gamma(ORIGIN, Point3::new(0.0, 5.0, 0.0)) < 1.0,
            "5 north is within range"
        );
    }

    #[test]
    fn rejects_invalid_direct_models() {
        assert!(
            VariogramModel::new(-0.1, vec![]).is_err(),
            "negative nugget"
        );
        assert!(VariogramModel::new(0.0, vec![]).is_err(), "zero model");
        let neg = Structure::isotropic(Kind::Spherical, -1.0, 1.0).unwrap();
        assert!(
            VariogramModel::new(0.5, vec![neg]).is_err(),
            "negative contribution"
        );
        assert!(
            VariogramModel::cross(0.0, vec![neg]).is_ok(),
            "allowed for cross-variograms"
        );
        assert!(
            Structure::isotropic(Kind::Power { exponent: 2.0 }, 1.0, 1.0).is_err(),
            "ω = 2"
        );
    }
}
