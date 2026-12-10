//! Configuration of sequential indicator simulation (GSLIB `sisim`,
//! `sisim_gs`, `sisim_lm`): the variable and its global distribution, the
//! indicator models, the kriging type, secondary information and the legacy
//! policies, each built only valid (`docs/spec/sisim.md`, D-071, D-077).
//!
//! Missing values are `None` here; GSLIB's negative "missing at this
//! threshold" soft indicators and `−99` secondary values exist only at the
//! I/O boundary.

use std::cmp::Ordering;

use crate::ccdf::{Ccdf, Tails};
use crate::error::{Error, Result, check_lengths};
use crate::geometry::Point3;
use crate::model::{CovarianceModel, Kind};
use crate::sample::Sample;
use crate::simulation::Grid;

/// The tolerance on a typed pdf's sum (D-071): for values typed by hand,
/// not a numerical bound.
pub const PDF_SUM_TOLERANCE: f64 = 1e-6;

/// IEEE equality (−0 = +0), for values compared exactly on purpose.
fn equal(a: f64, b: f64) -> bool {
    a.partial_cmp(&b) == Some(Ordering::Equal)
}

fn check_unit(what: &'static str, values: &[f64]) -> Result<()> {
    values
        .iter()
        .find(|v| !(v.is_finite() && (0.0..=1.0).contains(*v)))
        .map_or(Ok(()), |v| {
            Err(Error::invalid(what, format!("{v} is not in [0, 1]")))
        })
}

fn check_increasing(what: &'static str, values: &[f64]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid(what, "must be finite"));
    }
    if values.windows(2).any(|w| !matches!(w, [a, b] if a < b)) {
        return Err(Error::invalid(what, "must be strictly increasing"));
    }
    Ok(())
}

/// How categorical data are matched to categories (D-071).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CategoryMatch {
    /// A datum must equal a category exactly; otherwise an error.
    #[default]
    Exact,
    /// GSLIB's `int(v + 0.5) = int(c + 0.5)` with Fortran's truncation
    /// towards zero (`SISIM.FOR` l. 334–339). A datum matching no category
    /// has every indicator 0. Truncation maps category −1 to 0, so with
    /// negative codes a datum can match two categories, as in GSLIB.
    GslibRounded,
}

/// The simulated variable and its global distribution (GSLIB `ivtype`,
/// `thres`, `cdf`).
#[derive(Debug, Clone, PartialEq)]
pub enum Variable {
    /// A continuous variable: the global cdf at increasing thresholds, and
    /// how to interpolate and extrapolate a ccdf ([`Tails`]).
    Continuous {
        /// Thresholds, strictly increasing.
        thresholds: Vec<f64>,
        /// The global cdf at each threshold.
        cdf: Vec<f64>,
        /// Tails and middle options, with `zmin`, `zmax`.
        tails: Tails,
    },
    /// A categorical variable: integer category codes, in drawing order,
    /// and their global proportions.
    Categorical {
        /// Distinct integer codes.
        categories: Vec<f64>,
        /// The global pdf, one probability per category.
        pdf: Vec<f64>,
    },
}

impl Variable {
    /// A continuous variable.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] unless there is at least one threshold, the
    /// thresholds are finite and strictly increasing, the cdf is in [0, 1]
    /// and non-decreasing, the thresholds lie in the tails' `[zmin, zmax]`,
    /// and a hyperbolic upper tail has a positive last threshold;
    /// [`Error::LengthMismatch`] if the counts differ.
    pub fn continuous(thresholds: Vec<f64>, cdf: Vec<f64>, tails: Tails) -> Result<Self> {
        // `Ccdf` checks the thresholds and the cdf; `Tails` the bounds.
        tails.check(Ccdf::new(&thresholds, &cdf)?)?;
        Ok(Self::Continuous {
            thresholds,
            cdf,
            tails,
        })
    }

    /// A categorical variable.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] unless there is at least one category, the
    /// codes are distinct finite integers, and the pdf is in [0, 1] and sums
    /// to 1 within [`PDF_SUM_TOLERANCE`]; [`Error::LengthMismatch`] if the
    /// counts differ.
    pub fn categorical(categories: Vec<f64>, pdf: Vec<f64>) -> Result<Self> {
        check_lengths("categories and pdf", categories.len(), pdf.len())?;
        if categories.is_empty() {
            return Err(Error::invalid("categories", "at least one is required"));
        }
        if let Some(c) = categories
            .iter()
            .find(|c| !(c.is_finite() && equal(c.trunc(), **c)))
        {
            return Err(Error::invalid(
                "categories",
                format!("{c} is not an integer"),
            ));
        }
        let mut sorted = categories.clone();
        sorted.sort_by(f64::total_cmp);
        if sorted
            .windows(2)
            .any(|w| matches!(w, [a, b] if equal(*a, *b)))
        {
            return Err(Error::invalid("categories", "must be distinct"));
        }
        check_unit("pdf", &pdf)?;
        let sum = pdf.iter().fold(0.0, |s, p| s + p);
        if (sum - 1.0).abs() > PDF_SUM_TOLERANCE {
            return Err(Error::invalid(
                "pdf",
                format!("sums to {sum}, not 1 within {PDF_SUM_TOLERANCE}"),
            ));
        }
        Ok(Self::Categorical { categories, pdf })
    }

    /// The number of thresholds or categories, `K`.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Continuous { thresholds, .. } => thresholds.len(),
            Self::Categorical { categories, .. } => categories.len(),
        }
    }

    /// Always false: a variable has at least one threshold or category.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The global cdf (continuous) or pdf (categorical): the simple-kriging
    /// means, and the distribution drawn from where nothing is found.
    #[must_use]
    pub fn global(&self) -> &[f64] {
        match self {
            Self::Continuous { cdf, .. } => cdf,
            Self::Categorical { pdf, .. } => pdf,
        }
    }

    /// The thresholds or category codes.
    #[must_use]
    pub fn cutoffs(&self) -> &[f64] {
        match self {
            Self::Continuous { thresholds, .. } => thresholds,
            Self::Categorical { categories, .. } => categories,
        }
    }

    /// Code a hard datum `z` as `K` indicators into `out` (SI1): continuous
    /// `I_k = 1` iff `z ≤ z_k` (`SISIM.FOR` l. 341–344, D-071);
    /// categorical `I_k = 1` iff `z` is category `k`.
    ///
    /// # Errors
    /// [`Error::LengthMismatch`] unless `out` has `K` slots;
    /// [`Error::InvalidInput`] if `z` is not finite, or, under
    /// [`CategoryMatch::Exact`], a categorical `z` is no category.
    pub fn indicators(&self, z: f64, matching: CategoryMatch, out: &mut [f64]) -> Result<()> {
        check_lengths("indicators", self.len(), out.len())?;
        if !z.is_finite() {
            return Err(Error::invalid("datum", format!("{z} is not finite")));
        }
        match self {
            Self::Continuous { thresholds, .. } => {
                for (slot, &t) in out.iter_mut().zip(thresholds) {
                    *slot = if z <= t { 1.0 } else { 0.0 };
                }
            }
            Self::Categorical { categories, .. } => {
                let rounded = |v: f64| (v + 0.5).trunc();
                let mut any = false;
                for (slot, &c) in out.iter_mut().zip(categories) {
                    let hit = match matching {
                        CategoryMatch::Exact => equal(z, c),
                        CategoryMatch::GslibRounded => equal(rounded(z), rounded(c)),
                    };
                    any |= hit;
                    *slot = if hit { 1.0 } else { 0.0 };
                }
                if !any && matching == CategoryMatch::Exact {
                    return Err(Error::invalid(
                        "categorical datum",
                        format!("{z} is not one of the categories {categories:?}"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// GSLIB's choice of the median-IK threshold (`SISIM.FOR` l. 511–522):
    /// the first threshold nearest `target`.
    #[must_use]
    pub fn nearest_cutoff(&self, target: f64) -> usize {
        let mut best = (0, f64::INFINITY);
        for (k, &c) in self.cutoffs().iter().enumerate() {
            let d = (target - c).abs();
            if d < best.1 {
                best = (k, d);
            }
        }
        best.0
    }
}

/// The indicator covariance models (GSLIB `mik`).
#[derive(Debug, Clone, PartialEq)]
pub enum IndicatorModels {
    /// Full IK: one model per threshold or category, a system per
    /// threshold.
    Full(Vec<CovarianceModel>),
    /// Median IK: one model and one system per node, its weights reused at
    /// every threshold, and the model that ranks the node search (D-075).
    /// [`IndicatorModels::median_gslib`] builds both as GSLIB does.
    Median {
        /// The kriging model.
        model: CovarianceModel,
        /// The model ranking the node search.
        ranking: CovarianceModel,
    },
}

impl IndicatorModels {
    /// Median IK as GSLIB sets it up from all `K` models (F-040): `chosen`
    /// (e.g. [`Variable::nearest_cutoff`] of `cutmik`) is copied into slot
    /// 1 and krigs every threshold, while the node search is ranked by slot
    /// `max(⌊K/2⌋, 1)`, which holds that threshold's own model unless it is
    /// slot 1.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if `chosen` is not a model.
    pub fn median_gslib(models: &[CovarianceModel], chosen: usize) -> Result<Self> {
        let model = models
            .get(chosen)
            .ok_or_else(|| Error::invalid("median IK", format!("no model {chosen}")))?
            .clone();
        let slot = ranking_slot(models.len());
        let ranking = if slot == 0 {
            model.clone()
        } else {
            models
                .get(slot)
                .ok_or_else(|| Error::invalid("median IK", format!("no model {slot}")))?
                .clone()
        };
        Ok(Self::Median { model, ranking })
    }

    /// Every model held, for validation.
    fn all(&self) -> Vec<&CovarianceModel> {
        match self {
            Self::Full(models) => models.iter().collect(),
            Self::Median { model, ranking } => vec![model, ranking],
        }
    }

    /// The models the systems are kriged with: one per threshold (full IK)
    /// or the one (median IK). Their order is the covariance table's.
    #[must_use]
    pub fn kriging(&self) -> &[CovarianceModel] {
        match self {
            Self::Full(models) => models,
            Self::Median { model, .. } => std::slice::from_ref(model),
        }
    }

    /// The model ranking the node search (D-075): threshold
    /// `max(⌊K/2⌋, 1)` (1-based) under full IK, as GSLIB's `ctable`.
    #[must_use]
    pub fn ranking(&self) -> Option<&CovarianceModel> {
        match self {
            Self::Full(models) => models.get(ranking_slot(models.len())),
            Self::Median { ranking, .. } => Some(ranking),
        }
    }
}

/// GSLIB's `ilooku = max(ncut/2, 1)`, 0-based.
fn ranking_slot(k: usize) -> usize {
    k.div_euclid(2).max(1) - 1
}

/// How each threshold's probability is kriged (GSLIB `ktype`, and
/// `sisim_lm`).
#[derive(Debug, Clone, PartialEq)]
pub enum IndicatorKriging {
    /// Simple kriging around the global cdf or pdf.
    Simple,
    /// Ordinary kriging.
    Ordinary,
    /// Simple kriging around a prior mean per node and threshold
    /// (`sisim_lm`), applied to every neighbour's residual as GSLIB
    /// (F-038).
    SimpleWithPrior(PriorMeans),
}

/// Prior indicator means per node and threshold (`sisim_lm`), node-major
/// (`K` values per node, nodes x fastest).
#[derive(Debug, Clone, PartialEq)]
pub struct PriorMeans {
    thresholds: usize,
    values: Vec<f64>,
}

impl PriorMeans {
    /// From one value per node and threshold, node-major, `None` where the
    /// file had none.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] naming the node and threshold if a value is
    /// missing or outside (0, 1] (D-074), or `thresholds` is 0;
    /// [`Error::LengthMismatch`] unless the count is a multiple of
    /// `thresholds`.
    pub fn new(thresholds: usize, values: &[Option<f64>]) -> Result<Self> {
        if thresholds == 0 {
            return Err(Error::invalid("prior means", "need at least one threshold"));
        }
        if values.len().checked_rem(thresholds) != Some(0) {
            return Err(Error::LengthMismatch {
                what: "prior means (a multiple of the thresholds)",
                left: values.len(),
                right: thresholds,
            });
        }
        let mut out = Vec::with_capacity(values.len());
        for (i, v) in values.iter().enumerate() {
            match v {
                Some(p) if p.is_finite() && *p > 0.0 && *p <= 1.0 => out.push(*p),
                Some(_) | None => {
                    return Err(Error::invalid(
                        "prior mean",
                        format!(
                            "node {} threshold {}: {v:?} is missing or outside (0, 1]",
                            i.checked_div(thresholds).unwrap_or(0),
                            i.checked_rem(thresholds).unwrap_or(0)
                        ),
                    ));
                }
            }
        }
        Ok(Self {
            thresholds,
            values: out,
        })
    }

    /// Each node's priors must be a distribution (D-082): a cdf
    /// non-decreasing in threshold, or a pdf summing to 1 within `1e-6`, as
    /// the global distribution (D-071). GSLIB draws from them unchecked where
    /// nothing is found (`SISIM_LM.FOR` l. 735–740).
    fn check_distributions(&self, variable: &Variable) -> Result<()> {
        for (node, at) in self.values.chunks_exact(self.thresholds).enumerate() {
            let fault = match variable {
                Variable::Continuous { .. } => at
                    .windows(2)
                    .any(|w| matches!(w, [a, b] if b < a))
                    .then_some("decrease with the threshold"),
                Variable::Categorical { .. } => ((at.iter().sum::<f64>() - 1.0).abs() > 1e-6)
                    .then_some("do not sum to 1 within 1e-6"),
            };
            if let Some(fault) = fault {
                return Err(Error::invalid(
                    "prior means",
                    format!("node {node}: {at:?} {fault}"),
                ));
            }
        }
        Ok(())
    }

    /// The number of nodes.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.values.len().checked_div(self.thresholds).unwrap_or(0)
    }

    /// The `K` prior means of `node`.
    #[must_use]
    pub fn at(&self, node: usize) -> Option<&[f64]> {
        let start = node.checked_mul(self.thresholds)?;
        self.values.get(start..start.checked_add(self.thresholds)?)
    }
}

/// Point soft indicator data (`sisim`'s "file with soft indicator input").
#[derive(Debug, Clone, PartialEq)]
pub struct SoftData {
    locations: Vec<Point3>,
    thresholds: usize,
    indicators: Vec<Option<f64>>,
    markov_bayes: Option<Vec<f64>>,
}

impl SoftData {
    /// Soft data at `locations`, with `K` prior probabilities per datum,
    /// datum-major, `None` where missing at that threshold, and the
    /// Markov–Bayes calibration `B(z_k)` if it is used.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if a location is not finite, a probability is
    /// outside [0, 1], a `B` is not finite or outside [−1, 1] (its
    /// theoretical range; GSLIB's `sisim` does not check it), or
    /// `thresholds` is 0; [`Error::LengthMismatch`] if the counts disagree.
    pub fn new(
        locations: Vec<Point3>,
        thresholds: usize,
        indicators: Vec<Option<f64>>,
        markov_bayes: Option<Vec<f64>>,
    ) -> Result<Self> {
        if thresholds == 0 {
            return Err(Error::invalid("soft data", "need at least one threshold"));
        }
        check_lengths(
            "soft locations and indicators",
            locations.len() * thresholds,
            indicators.len(),
        )?;
        if let Some(p) = locations.iter().find(|p| !p.is_finite()) {
            return Err(Error::invalid(
                "soft location",
                format!("{p:?} is not finite"),
            ));
        }
        let present: Vec<f64> = indicators.iter().flatten().copied().collect();
        check_unit("soft indicator", &present)?;
        if let Some(b) = &markov_bayes {
            check_lengths("Markov–Bayes B and thresholds", thresholds, b.len())?;
            if let Some(v) = b.iter().find(|v| !(v.is_finite() && v.abs() <= 1.0)) {
                return Err(Error::invalid(
                    "Markov–Bayes B",
                    format!("{v} is not in [-1, 1]"),
                ));
            }
        }
        Ok(Self {
            locations,
            thresholds,
            indicators,
            markov_bayes,
        })
    }

    /// The locations.
    #[must_use]
    pub fn locations(&self) -> &[Point3] {
        &self.locations
    }

    /// The `K` prior probabilities of datum `i`.
    #[must_use]
    pub fn indicators(&self, i: usize) -> Option<&[Option<f64>]> {
        let start = i.checked_mul(self.thresholds)?;
        self.indicators
            .get(start..start.checked_add(self.thresholds)?)
    }

    /// `B(z_k)` per threshold, if Markov–Bayes is used.
    #[must_use]
    pub fn markov_bayes(&self) -> Option<&[f64]> {
        self.markov_bayes.as_deref()
    }

    fn any_missing(&self) -> bool {
        self.indicators.iter().any(Option::is_none)
    }
}

/// A `bicalib` calibration table (`sisim_gs`): secondary thresholds, the
/// prior probability of each primary threshold in each secondary class, and
/// `B(z_k)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    secondary_thresholds: Vec<f64>,
    thresholds: usize,
    table: Vec<f64>,
    b: Vec<f64>,
}

impl Calibration {
    /// `table` is class-major: `secondary_thresholds.len() + 1` classes, `K`
    /// probabilities each.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] unless the secondary thresholds are finite
    /// and strictly increasing (at least one), the table's values and each
    /// `B` lie in [0, 1] (`B` checked as GSLIB, `SISIM_GS.FOR` l. 312–316);
    /// [`Error::LengthMismatch`] if the counts disagree.
    pub fn new(secondary_thresholds: Vec<f64>, table: Vec<f64>, b: Vec<f64>) -> Result<Self> {
        if secondary_thresholds.is_empty() {
            return Err(Error::invalid(
                "secondary thresholds",
                "at least one is required",
            ));
        }
        check_increasing("secondary thresholds", &secondary_thresholds)?;
        let thresholds = b.len();
        if thresholds == 0 {
            return Err(Error::invalid("calibration B", "at least one is required"));
        }
        check_lengths(
            "calibration table",
            (secondary_thresholds.len() + 1) * thresholds,
            table.len(),
        )?;
        check_unit("calibration table", &table)?;
        check_unit("calibration B", &b)?;
        Ok(Self {
            secondary_thresholds,
            thresholds,
            table,
            b,
        })
    }

    /// The class of a secondary value, 0-based: `v ≤ v₁` → 0, `v > v_n` →
    /// `n`, else `i` with `v_i < v ≤ v_{i+1}` (`SISIM_GS.FOR` l. 1199–1211).
    #[must_use]
    pub fn class(&self, v: f64) -> usize {
        self.secondary_thresholds.partition_point(|&t| t < v)
    }

    /// The `K` prior probabilities of a secondary value's class.
    #[must_use]
    pub fn priors(&self, v: f64) -> Option<&[f64]> {
        let start = self.class(v).checked_mul(self.thresholds)?;
        self.table.get(start..start.checked_add(self.thresholds)?)
    }

    /// `B(z_k)` per threshold.
    #[must_use]
    pub fn b(&self) -> &[f64] {
        &self.b
    }
}

/// Gridded secondary data with a calibration (`sisim_gs`).
#[derive(Debug, Clone, PartialEq)]
pub struct GriddedSecondary {
    values: Vec<Option<f64>>,
    calibration: Calibration,
}

impl GriddedSecondary {
    /// One value per node (x fastest), `None` where missing: such a node has
    /// no soft datum (D-074).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if a value is not finite.
    pub fn new(values: Vec<Option<f64>>, calibration: Calibration) -> Result<Self> {
        if let Some(v) = values.iter().flatten().find(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "secondary value",
                format!("{v} is not finite"),
            ));
        }
        Ok(Self {
            values,
            calibration,
        })
    }

    /// The value at each node.
    #[must_use]
    pub fn values(&self) -> &[Option<f64>] {
        &self.values
    }

    /// The calibration.
    #[must_use]
    pub const fn calibration(&self) -> &Calibration {
        &self.calibration
    }
}

/// Secondary information.
#[derive(Debug, Clone, PartialEq)]
pub enum Secondary {
    /// Hard data only.
    None,
    /// Point soft indicator data, with or without Markov–Bayes (`sisim`).
    Soft(SoftData),
    /// Gridded secondary data through a calibration, always Markov–Bayes
    /// (`sisim_gs`).
    Gridded(GriddedSecondary),
}

/// How a soft datum held by a node is drawn without Markov–Bayes (D-074).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoftDraw {
    /// Per realization, from its corrected soft ccdf.
    #[default]
    PerRealization,
    /// GSLIB: once per run, before the first realization (legacy).
    OncePerRun,
}

/// A soft datum at the location of a hard datum (D-074).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoftAtHard {
    /// Fail, naming both rows.
    #[default]
    Error,
    /// GSLIB: drop the soft datum (L1 distance ≤ `1e-20`).
    Drop,
}

/// An all-zero corrected categorical pdf (D-073).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnEmptyPdf {
    /// Fail, naming the node.
    #[default]
    Error,
    /// GSLIB: the node is unestimated and stays uninformed.
    GslibUnest,
}

/// A singular or empty indicator system (D-072).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndicatorSingular {
    /// The rank test (D-055): a singular system is
    /// [`Error::SingularSystem`]; simple kriging with no usable neighbour
    /// gives the prior mean, ordinary kriging [`Error::TooFewData`].
    #[default]
    Error,
    /// GSLIB: `ksol`'s pivot test (`|p| < 1e-7`, or fewer than two
    /// equations except simple kriging with one), and probability 0 for a
    /// singular or empty system (`SISIM.FOR` l. 1370–1387). D-072 names this
    /// `OnSingular::GslibZero` with `SingularTest::GslibKsol`; for `sisim`
    /// the two always go together, so they are one policy.
    GslibZero,
}

/// The legacy policies of indicator simulation that are not part of
/// another type (the tails carry their own, [`crate::ccdf`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SisimPolicies {
    /// Matching categorical data (D-071).
    pub category_match: CategoryMatch,
    /// Soft data held by nodes (D-074).
    pub soft_draw: SoftDraw,
    /// Soft data at hard data (D-074).
    pub soft_at_hard: SoftAtHard,
    /// All-zero pdfs (D-073).
    pub empty_pdf: OnEmptyPdf,
    /// Singular and empty systems (D-072).
    pub singular: IndicatorSingular,
}

impl SisimPolicies {
    /// Every legacy policy: GSLIB's behaviour.
    #[must_use]
    pub const fn gslib() -> Self {
        Self {
            category_match: CategoryMatch::GslibRounded,
            soft_draw: SoftDraw::OncePerRun,
            soft_at_hard: SoftAtHard::Drop,
            empty_pdf: OnEmptyPdf::GslibUnest,
            singular: IndicatorSingular::GslibZero,
        }
    }
}

/// A validated indicator-simulation configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct IndicatorConfig {
    variable: Variable,
    models: IndicatorModels,
    kriging: IndicatorKriging,
    secondary: Secondary,
    policies: SisimPolicies,
}

impl IndicatorConfig {
    /// # Errors
    /// [`Error::InvalidInput`] if a model has a Gaussian structure (GSLIB
    /// refuses them, `SISIM.FOR` l. 255; D-072), full IK has not one model
    /// per threshold, median IK meets a soft datum missing at a threshold
    /// (GSLIB stops, l. 494–504), or the soft data, calibration or prior
    /// means do not have `K` thresholds; prior means (`sisim_lm`) with
    /// secondary information, as GSLIB has no such program; a node's prior
    /// means that are not a cdf (non-decreasing) or a pdf (summing to 1
    /// within `1e-6`), naming the node (D-082).
    pub fn new(
        variable: Variable,
        models: IndicatorModels,
        kriging: IndicatorKriging,
        secondary: Secondary,
        policies: SisimPolicies,
    ) -> Result<Self> {
        let k = variable.len();
        if let IndicatorModels::Full(m) = &models {
            check_lengths("indicator models and thresholds", k, m.len())?;
        }
        for (i, model) in models.all().into_iter().enumerate() {
            if model
                .variogram()
                .structures()
                .iter()
                .any(|s| s.kind() == Kind::Gaussian)
            {
                return Err(Error::invalid(
                    "indicator model",
                    format!("model {i} has a Gaussian structure, which sisim does not allow"),
                ));
            }
        }
        if let IndicatorKriging::SimpleWithPrior(prior) = &kriging {
            check_lengths("prior means and thresholds", k, prior.thresholds)?;
            prior.check_distributions(&variable)?;
            if !matches!(secondary, Secondary::None) {
                return Err(Error::invalid(
                    "secondary information",
                    "prior means (sisim_lm) take no soft or gridded secondary data",
                ));
            }
        }
        match &secondary {
            Secondary::None => {}
            Secondary::Soft(soft) => {
                check_lengths("soft data and thresholds", k, soft.thresholds)?;
                if matches!(models, IndicatorModels::Median { .. }) && soft.any_missing() {
                    return Err(Error::invalid(
                        "soft data",
                        "median IK allows no soft indicator missing at a threshold",
                    ));
                }
            }
            Secondary::Gridded(gridded) => {
                check_lengths(
                    "calibration and thresholds",
                    k,
                    gridded.calibration.thresholds,
                )?;
            }
        }
        Ok(Self {
            variable,
            models,
            kriging,
            secondary,
            policies,
        })
    }

    /// The variable.
    #[must_use]
    pub const fn variable(&self) -> &Variable {
        &self.variable
    }

    /// The models.
    #[must_use]
    pub const fn models(&self) -> &IndicatorModels {
        &self.models
    }

    /// The kriging type.
    #[must_use]
    pub const fn kriging(&self) -> &IndicatorKriging {
        &self.kriging
    }

    /// The secondary information.
    #[must_use]
    pub const fn secondary(&self) -> &Secondary {
        &self.secondary
    }

    /// The legacy policies.
    #[must_use]
    pub const fn policies(&self) -> SisimPolicies {
        self.policies
    }

    /// Check the gridded inputs against the grid.
    ///
    /// # Errors
    /// [`Error::LengthMismatch`] unless prior means and gridded secondary
    /// values have one entry per node.
    pub fn check_grid(&self, grid: &Grid) -> Result<()> {
        if let IndicatorKriging::SimpleWithPrior(prior) = &self.kriging {
            check_lengths("prior means and grid nodes", grid.len(), prior.nodes())?;
        }
        if let Secondary::Gridded(gridded) = &self.secondary {
            check_lengths(
                "secondary values and grid nodes",
                grid.len(),
                gridded.values.len(),
            )?;
        }
        Ok(())
    }

    /// The hard data's indicators, datum-major (`K` per datum).
    ///
    /// # Errors
    /// As [`Variable::indicators`], naming the row.
    pub fn hard_indicators(&self, data: &[Sample]) -> Result<Vec<f64>> {
        let k = self.variable.len();
        let mut out = vec![0.0; data.len() * k];
        for (row, (d, slots)) in data.iter().zip(out.chunks_exact_mut(k.max(1))).enumerate() {
            self.variable
                .indicators(d.value(), self.policies.category_match, slots)
                .map_err(|e| Error::invalid("hard datum", format!("row {row}: {e}")))?;
        }
        Ok(out)
    }

    /// The soft data rows that take part, given the hard data (D-074): every
    /// row, unless one shares a hard datum's location (L1 distance ≤
    /// `1e-20`, GSLIB's `EPSLON`), which is an error by default and dropped
    /// under [`SoftAtHard::Drop`]. Empty without point soft data.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] naming both rows, under [`SoftAtHard::Error`].
    pub fn soft_rows(&self, hard: &[Sample]) -> Result<Vec<usize>> {
        let Secondary::Soft(soft) = &self.secondary else {
            return Ok(Vec::new());
        };
        let mut rows = Vec::with_capacity(soft.locations.len());
        for (i, &p) in soft.locations.iter().enumerate() {
            let l1 = |q: Point3| (p.x - q.x).abs() + (p.y - q.y).abs() + (p.z - q.z).abs();
            match hard.iter().position(|h| l1(h.location()) <= 1e-20) {
                None => rows.push(i),
                Some(h) => match self.policies.soft_at_hard {
                    SoftAtHard::Error => {
                        return Err(Error::invalid(
                            "soft datum",
                            format!("soft row {i} is at the location of hard row {h}"),
                        ));
                    }
                    SoftAtHard::Drop => {}
                },
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccdf::{LowerTail, Middle, UpperTail};
    use crate::model::{Structure, VariogramModel};
    use crate::simulation::Axis;

    fn tails() -> Tails {
        Tails::new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Linear,
            0.0,
            30.0,
            None,
        )
        .unwrap()
    }

    fn continuous() -> Variable {
        Variable::continuous(vec![0.5, 1.0, 2.5], vec![0.2, 0.5, 0.8], tails()).unwrap()
    }

    fn model(kind: Kind) -> CovarianceModel {
        CovarianceModel::try_from(
            VariogramModel::new(0.1, vec![Structure::isotropic(kind, 0.9, 10.0).unwrap()]).unwrap(),
        )
        .unwrap()
    }

    fn median(model: CovarianceModel) -> IndicatorModels {
        IndicatorModels::Median {
            ranking: model.clone(),
            model,
        }
    }

    fn indicators(v: &Variable, z: f64, m: CategoryMatch) -> Result<Vec<f64>> {
        let mut out = vec![0.0; v.len()];
        v.indicators(z, m, &mut out).map(|()| out)
    }

    #[test]
    fn a_datum_at_a_threshold_is_below_it() {
        // SI1: I = 1 iff z ≤ t (GSLIB), so z = 1.0 is at or below 1.0.
        let v = continuous();
        assert_eq!(
            indicators(&v, 1.0, CategoryMatch::Exact).unwrap(),
            [0.0, 1.0, 1.0]
        );
        assert_eq!(
            indicators(&v, 0.2, CategoryMatch::Exact).unwrap(),
            [1.0, 1.0, 1.0]
        );
        assert_eq!(
            indicators(&v, 9.0, CategoryMatch::Exact).unwrap(),
            [0.0, 0.0, 0.0]
        );
        assert!(indicators(&v, f64::NAN, CategoryMatch::Exact).is_err());
    }

    #[test]
    fn continuous_variables_are_validated() {
        let new = |t: Vec<f64>, f: Vec<f64>| Variable::continuous(t, f, tails());
        assert!(new(vec![], vec![]).is_err(), "no thresholds");
        assert!(
            new(vec![1.0, 1.0], vec![0.2, 0.4]).is_err(),
            "not increasing"
        );
        assert!(
            new(vec![1.0, f64::INFINITY], vec![0.2, 0.4]).is_err(),
            "not finite"
        );
        assert!(
            new(vec![1.0, 2.0], vec![0.4, 0.2]).is_err(),
            "cdf decreasing"
        );
        assert!(new(vec![1.0, 2.0], vec![0.2, 1.2]).is_err(), "cdf above 1");
        assert!(new(vec![1.0], vec![0.2, 0.4]).is_err(), "lengths");
        assert!(new(vec![-1.0, 2.0], vec![0.2, 0.4]).is_err(), "below zmin");
        assert!(new(vec![1.0, 31.0], vec![0.2, 0.4]).is_err(), "above zmax");
        let hyper = Tails::new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Hyperbolic { omega: 1.0 },
            -5.0,
            5.0,
            None,
        )
        .unwrap();
        assert!(
            Variable::continuous(vec![-2.0, -1.0], vec![0.2, 0.4], hyper).is_err(),
            "hyperbolic tail with a non-positive last threshold"
        );
    }

    #[test]
    fn categorical_variables_are_validated() {
        assert!(Variable::categorical(vec![0.0, 1.0, 2.0], vec![0.2, 0.3, 0.5]).is_ok());
        let near = vec![0.2, 0.3, 0.5 + 0.9e-6];
        assert!(
            Variable::categorical(vec![0.0, 1.0, 2.0], near).is_ok(),
            "within 1e-6"
        );
        let far = vec![0.2, 0.3, 0.5 + 2e-6];
        assert!(
            Variable::categorical(vec![0.0, 1.0, 2.0], far).is_err(),
            "sum"
        );
        assert!(
            Variable::categorical(vec![0.0, 1.5], vec![0.5, 0.5]).is_err(),
            "integer"
        );
        assert!(
            Variable::categorical(vec![1.0, 1.0], vec![0.5, 0.5]).is_err(),
            "distinct"
        );
        assert!(
            Variable::categorical(vec![0.0, 1.0], vec![1.5, -0.5]).is_err(),
            "range"
        );
        assert!(Variable::categorical(vec![], vec![]).is_err(), "empty");
    }

    #[test]
    fn categorical_matching() {
        let v = Variable::categorical(vec![3.0, -1.0, 0.0], vec![0.2, 0.3, 0.5]).unwrap();
        assert_eq!(
            indicators(&v, -1.0, CategoryMatch::Exact).unwrap(),
            [0.0, 1.0, 0.0]
        );
        assert!(
            indicators(&v, 2.7, CategoryMatch::Exact).is_err(),
            "not a category"
        );
        // GSLIB: int(2.7 + 0.5) = 3. Truncation towards zero maps the
        // category −1 itself to int(−0.5) = 0, the same as category 0, so
        // −0.7 (int(−0.2) = 0), −1 and 0 all match categories −1 and 0.
        let g = CategoryMatch::GslibRounded;
        assert_eq!(indicators(&v, 2.7, g).unwrap(), [1.0, 0.0, 0.0]);
        for z in [-0.7, -1.0, 0.0] {
            assert_eq!(indicators(&v, z, g).unwrap(), [0.0, 1.0, 1.0], "{z}");
        }
        assert_eq!(
            indicators(&v, 7.0, g).unwrap(),
            [0.0, 0.0, 0.0],
            "no match: all 0"
        );
    }

    #[test]
    fn nearest_cutoff_takes_the_first_minimum() {
        let v = continuous();
        assert_eq!(v.nearest_cutoff(2.4), 2);
        assert_eq!(
            v.nearest_cutoff(0.75),
            0,
            "tie between 0.5 and 1.0: the first"
        );
        assert_eq!(v.nearest_cutoff(-9.0), 0);
    }

    #[test]
    fn configurations_are_validated() {
        let full = || IndicatorModels::Full(vec![model(Kind::Spherical); 3]);
        let ok = IndicatorConfig::new(
            continuous(),
            full(),
            IndicatorKriging::Simple,
            Secondary::None,
            SisimPolicies::default(),
        );
        assert!(ok.is_ok());
        let two = IndicatorModels::Full(vec![model(Kind::Spherical); 2]);
        let new = |models, kriging, secondary| {
            IndicatorConfig::new(
                continuous(),
                models,
                kriging,
                secondary,
                SisimPolicies::default(),
            )
        };
        assert!(
            new(two, IndicatorKriging::Simple, Secondary::None).is_err(),
            "model count"
        );
        let gaussian = median(model(Kind::Gaussian));
        assert!(
            new(gaussian, IndicatorKriging::Ordinary, Secondary::None).is_err(),
            "Gaussian"
        );
        let soft_missing = SoftData::new(
            vec![Point3::new(1.0, 1.0, 0.0)],
            3,
            vec![Some(0.1), None, Some(0.9)],
            None,
        )
        .unwrap();
        assert!(
            new(
                median(model(Kind::Spherical)),
                IndicatorKriging::Simple,
                Secondary::Soft(soft_missing.clone())
            )
            .is_err(),
            "median IK with a missing soft indicator"
        );
        assert!(
            new(
                full(),
                IndicatorKriging::Simple,
                Secondary::Soft(soft_missing)
            )
            .is_ok()
        );
        let prior = PriorMeans::new(3, &[Some(0.2), Some(0.5), Some(0.9)]).unwrap();
        let soft = SoftData::new(
            vec![Point3::new(1.0, 1.0, 0.0)],
            3,
            vec![Some(0.5); 3],
            None,
        )
        .unwrap();
        assert!(
            new(
                full(),
                IndicatorKriging::SimpleWithPrior(prior),
                Secondary::Soft(soft)
            )
            .is_err(),
            "prior means with secondary data"
        );
        let wrong_k = PriorMeans::new(2, &[Some(0.2), Some(0.5)]).unwrap();
        assert!(
            new(
                full(),
                IndicatorKriging::SimpleWithPrior(wrong_k),
                Secondary::None
            )
            .is_err()
        );
    }

    fn ranged(range: f64) -> CovarianceModel {
        CovarianceModel::try_from(
            VariogramModel::new(
                0.0,
                vec![Structure::isotropic(Kind::Spherical, 1.0, range).unwrap()],
            )
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn the_ranking_model_is_gslibs_slot() {
        // ilooku = max(K/2, 1): K = 1, 2, 3 → slot 1; K = 4, 5 → 2; K = 7 → 3.
        let models: Vec<_> = (1..=7).map(|r| ranged(f64::from(r))).collect();
        for (k, slot) in [(1, 0), (2, 0), (3, 0), (4, 1), (5, 1), (7, 2)] {
            let full = IndicatorModels::Full(models[..k].to_vec());
            assert_eq!(full.ranking(), Some(&models[slot]), "K = {k}");
        }
        // Median IK (F-040): the chosen model krigs; the node search is
        // ranked by slot max(K/2, 1), which is the chosen model only when
        // that slot is 1.
        let five = &models[..5];
        let m = IndicatorModels::median_gslib(five, 3).unwrap();
        assert_eq!(m.kriging(), std::slice::from_ref(&models[3]));
        assert_eq!(m.ranking(), Some(&models[1]), "K = 5: slot 2's own model");
        let three = IndicatorModels::median_gslib(&models[..3], 2).unwrap();
        assert_eq!(
            three.ranking(),
            Some(&models[2]),
            "K = 3: slot 1, the chosen model"
        );
        assert!(IndicatorModels::median_gslib(five, 9).is_err());
        let gaussian = IndicatorModels::Median {
            model: ranged(2.0),
            ranking: model(Kind::Gaussian),
        };
        assert!(
            IndicatorConfig::new(
                continuous(),
                gaussian,
                IndicatorKriging::Simple,
                Secondary::None,
                SisimPolicies::default()
            )
            .is_err(),
            "a Gaussian ranking model is refused too"
        );
    }

    #[test]
    fn only_the_ranking_threshold_shapes_the_node_search() {
        // SI7: thresholds with different (anisotropic) models; the node
        // search's order follows threshold max(K/2, 1) = 2 of K = 5.
        use crate::search::{NodeSearch, SearchEllipsoid, TableExtent};
        use crate::simulation::Axis;
        let aniso = |azimuth: f64| {
            let s = Structure::new(
                Kind::Spherical,
                1.0,
                crate::geometry::Angles {
                    azimuth,
                    dip: 0.0,
                    plunge: 0.0,
                },
                crate::geometry::Ranges {
                    major: 8.0,
                    minor: 2.0,
                    vertical: 2.0,
                },
            )
            .unwrap();
            CovarianceModel::try_from(VariogramModel::new(0.0, vec![s]).unwrap()).unwrap()
        };
        let axis = Axis {
            count: 9,
            first_center: 0.5,
            spacing: 1.0,
        };
        let one = Axis {
            count: 1,
            first_center: 0.5,
            spacing: 1.0,
        };
        let grid = Grid::new(axis, axis, one).unwrap();
        let ellipsoid = SearchEllipsoid::isotropic(4.0).unwrap();
        let order = |models: Vec<CovarianceModel>| {
            let ranking = IndicatorModels::Full(models).ranking().unwrap().clone();
            NodeSearch::new(&grid, &ellipsoid, &ranking, 8, None, TableExtent::Ellipsoid)
                .unwrap()
                .offsets()
        };
        let base: Vec<_> = (0..5).map(|_| aniso(0.0)).collect();
        let mut other = base.clone();
        other[3] = aniso(90.0);
        assert_eq!(
            order(base.clone()),
            order(other),
            "another threshold's model"
        );
        let mut ranking = base.clone();
        ranking[1] = aniso(90.0);
        assert_ne!(order(base), order(ranking), "the ranking threshold's model");
    }

    #[test]
    fn prior_means_are_validated() {
        let p = PriorMeans::new(2, &[Some(0.2), Some(0.5), Some(1.0), Some(0.7)]).unwrap();
        assert_eq!(p.nodes(), 2);
        assert_eq!(p.at(1).unwrap(), [1.0, 0.7]);
        assert_eq!(p.at(2), None);
        assert!(PriorMeans::new(2, &[Some(0.2), None]).is_err(), "missing");
        assert!(
            PriorMeans::new(2, &[Some(0.0), Some(0.5)]).is_err(),
            "0 is outside (0, 1]"
        );
        assert!(
            PriorMeans::new(2, &[Some(0.2), Some(1.1)]).is_err(),
            "above 1"
        );
        assert!(
            PriorMeans::new(2, &[Some(0.2), Some(0.5), Some(0.5)]).is_err(),
            "count"
        );
        assert!(PriorMeans::new(0, &[]).is_err());
    }

    /// D-082: each node's priors are a distribution of the variable's kind.
    #[test]
    fn prior_means_must_be_distributions() {
        let config = |variable: Variable, models: usize, values: &[f64]| {
            let k = variable.len();
            let values: Vec<Option<f64>> = values.iter().copied().map(Some).collect();
            IndicatorConfig::new(
                variable,
                IndicatorModels::Full(vec![model(Kind::Spherical); models]),
                IndicatorKriging::SimpleWithPrior(PriorMeans::new(k, &values).unwrap()),
                Secondary::None,
                SisimPolicies::default(),
            )
        };
        let cdf = [0.2, 0.5, 0.9, 0.1, 0.1, 1.0];
        assert!(config(continuous(), 3, &cdf).is_ok(), "ties allowed");
        let e = config(continuous(), 3, &[0.2, 0.5, 0.9, 0.3, 0.2, 1.0]).unwrap_err();
        assert!(e.to_string().contains("node 1"), "{e}");
        let pdf = || Variable::categorical(vec![0.0, 1.0], vec![0.4, 0.6]).unwrap();
        assert!(config(pdf(), 2, &[0.4, 0.6, 0.3, 0.700_000_5]).is_ok());
        let short = config(pdf(), 2, &[0.4, 0.6, 0.3, 0.6]).unwrap_err();
        assert!(short.to_string().contains("node 1"), "{short}");
        // A pdf need not be non-decreasing, nor a cdf sum to 1.
        assert!(config(pdf(), 2, &[0.9, 0.1]).is_ok());
    }

    #[test]
    fn soft_data_are_validated() {
        let at = vec![Point3::new(0.0, 0.0, 0.0)];
        assert!(SoftData::new(at.clone(), 2, vec![Some(0.3), Some(1.2)], None).is_err());
        assert!(
            SoftData::new(at.clone(), 2, vec![Some(0.3)], None).is_err(),
            "count"
        );
        assert!(SoftData::new(at.clone(), 2, vec![Some(0.3), None], Some(vec![0.5])).is_err());
        assert!(SoftData::new(at.clone(), 2, vec![Some(0.3), None], Some(vec![0.5, 1.5])).is_err());
        let s = SoftData::new(at, 2, vec![Some(0.3), None], Some(vec![0.5, -0.2])).unwrap();
        assert_eq!(s.indicators(0).unwrap(), [Some(0.3), None]);
        assert_eq!(s.markov_bayes().unwrap(), [0.5, -0.2]);
    }

    #[test]
    fn calibration_classes_follow_gslib() {
        // Two secondary thresholds: three classes, K = 2.
        let c = Calibration::new(
            vec![1.0, 2.0],
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            vec![0.5, 0.6],
        )
        .unwrap();
        assert_eq!(c.class(0.5), 0);
        assert_eq!(c.class(1.0), 0, "v ≤ v₁");
        assert_eq!(c.class(1.5), 1);
        assert_eq!(c.class(2.0), 1, "v ≤ v₂");
        assert_eq!(c.class(2.5), 2, "v > v_n");
        assert_eq!(c.priors(1.5).unwrap(), [0.3, 0.4]);
        assert!(Calibration::new(vec![2.0, 1.0], vec![0.1; 6], vec![0.5, 0.5]).is_err());
        assert!(
            Calibration::new(vec![1.0], vec![0.1; 3], vec![0.5, 0.5]).is_err(),
            "table size"
        );
        assert!(
            Calibration::new(vec![1.0], vec![0.1; 4], vec![0.5, 1.5]).is_err(),
            "B"
        );
        assert!(Calibration::new(vec![1.0], vec![0.1, 0.1, 0.1, 1.1], vec![0.5, 0.5]).is_err());
    }

    #[test]
    fn soft_rows_at_hard_data() {
        let hard = [Sample::new(Point3::new(1.0, 1.0, 0.0), 0.7).unwrap()];
        let soft = SoftData::new(
            vec![Point3::new(1.0, 1.0, 0.0), Point3::new(2.0, 1.0, 0.0)],
            3,
            vec![Some(0.5); 6],
            None,
        )
        .unwrap();
        let config = |policies| {
            IndicatorConfig::new(
                continuous(),
                IndicatorModels::Full(vec![model(Kind::Spherical); 3]),
                IndicatorKriging::Simple,
                Secondary::Soft(soft.clone()),
                policies,
            )
            .unwrap()
        };
        assert!(config(SisimPolicies::default()).soft_rows(&hard).is_err());
        assert_eq!(
            config(SisimPolicies::gslib()).soft_rows(&hard).unwrap(),
            [1]
        );
        assert_eq!(
            config(SisimPolicies::default()).soft_rows(&[]).unwrap(),
            [0, 1]
        );
    }

    #[test]
    fn hard_indicators_are_datum_major_and_name_the_row() {
        let config = IndicatorConfig::new(
            Variable::categorical(vec![0.0, 1.0], vec![0.4, 0.6]).unwrap(),
            IndicatorModels::Full(vec![model(Kind::Exponential); 2]),
            IndicatorKriging::Ordinary,
            Secondary::None,
            SisimPolicies::default(),
        )
        .unwrap();
        let p = Point3::new(0.0, 0.0, 0.0);
        let data = [Sample::new(p, 1.0).unwrap(), Sample::new(p, 0.0).unwrap()];
        assert_eq!(config.hard_indicators(&data).unwrap(), [0.0, 1.0, 1.0, 0.0]);
        let bad = [Sample::new(p, 0.0).unwrap(), Sample::new(p, 0.5).unwrap()];
        let e = config.hard_indicators(&bad).unwrap_err().to_string();
        assert!(e.contains("row 1"), "{e}");
    }

    #[test]
    fn gridded_inputs_match_the_grid() {
        let one = Axis {
            count: 1,
            first_center: 0.0,
            spacing: 1.0,
        };
        let grid = Grid::new(
            Axis {
                count: 2,
                first_center: 0.0,
                spacing: 1.0,
            },
            one,
            one,
        )
        .unwrap();
        let k = 3;
        let prior = |nodes: usize| PriorMeans::new(k, &vec![Some(0.5); nodes * k]).unwrap();
        let config = |p| {
            IndicatorConfig::new(
                continuous(),
                median(model(Kind::Spherical)),
                IndicatorKriging::SimpleWithPrior(p),
                Secondary::None,
                SisimPolicies::default(),
            )
            .unwrap()
        };
        assert!(config(prior(2)).check_grid(&grid).is_ok());
        assert!(config(prior(3)).check_grid(&grid).is_err());
        let cal = Calibration::new(vec![1.0], vec![0.5; 6], vec![0.5; 3]).unwrap();
        let gridded = |n| {
            IndicatorConfig::new(
                continuous(),
                IndicatorModels::Full(vec![model(Kind::Spherical); 3]),
                IndicatorKriging::Simple,
                Secondary::Gridded(GriddedSecondary::new(vec![Some(1.0); n], cal.clone()).unwrap()),
                SisimPolicies::default(),
            )
            .unwrap()
        };
        assert!(gridded(2).check_grid(&grid).is_ok());
        assert!(gridded(1).check_grid(&grid).is_err());
        assert!(GriddedSecondary::new(vec![Some(f64::NAN)], cal).is_err());
    }
}
