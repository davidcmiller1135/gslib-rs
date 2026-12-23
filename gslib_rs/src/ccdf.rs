//! Conditional distributions known at a few thresholds: GSLIB's
//! order-relation corrections (`ordrel`) and its interpolation within and
//! extrapolation beyond the thresholds (`beyond`).
//!
//! Indicator kriging estimates a conditional cdf (or, for a categorical
//! variable, a pdf) at `K` thresholds. Those estimates need not be a valid
//! distribution, so they are first corrected ([`correct_cdf`],
//! [`correct_pdf`]), and a value is then drawn from the corrected
//! distribution ([`Tails::quantile`], [`draw_category`]).
//!
//! Everything here reproduces GSLIB's arithmetic in its evaluation order,
//! without fused multiply-adds, so that the exact-stream fixtures of
//! `docs/spec/sisim.md` (SI22) can match bit for bit. Facts and probes:
//! F-037 and F-039 in `docs/spec/decisions.md`.
//!
//! # Divergences from GSLIB (D-073, D-078, D-079; `docs/ROADMAP.md` §2)
//!
//! - **Lower tail option 3** ([`LowerTail::Tabulated`]): when the rescaled
//!   probability falls at or below the table's first cdf value, GSLIB
//!   interpolates with the raw probability, and when no table value lies
//!   below the first threshold it interpolates towards the table's first
//!   value instead of the threshold; both are non-monotone and can return
//!   values above the first threshold (F-039). By default the
//!   rescaled probability is used; [`LowerTabulated::GslibRawProbability`]
//!   reproduces GSLIB.
//! - **Upper tail option 3** ([`UpperTail::Tabulated`]): past the table's
//!   last cdf value GSLIB restarts a straight line from the last threshold,
//!   which is not monotone (F-039). By default the tail continues from the
//!   last table value to `zmax`; [`UpperTabulated::GslibRestartAtThreshold`]
//!   reproduces GSLIB.
//! - **Middle option 3**: GSLIB overwrites its guarded inverse with an
//!   unguarded one (`BEYOND.FOR` l. 242–246). In bounds the two agree
//!   (F-039); the guarded value is kept.
//! - **`cut(0)`**: middle and upper option 3 read the table's element 0 out
//!   of bounds when a threshold lies at or below the first table value. It
//!   is taken as −∞, the evident intent.
//! - **Forward direction** ([`Tails::cdf`]): options 1, 2 and 4 only. GSLIB's
//!   tabulated forward directions are inconsistent with its inverses
//!   (F-039); they wait for the `postik` spec.
//! - **Categorical draw at p = 0**: the first category with positive
//!   probability, where GSLIB takes the first category whatever its
//!   probability.
//! - **Validation**: GSLIB checks none of its inputs; here thresholds,
//!   probabilities, bounds, exponents and tables are validated, and a
//!   non-finite result is an error.

use crate::error::{Error, Result, check_lengths};
use crate::num::to_f64;

/// GSLIB's `EPSLON` in `powint`: an interval shorter than this is degenerate.
const EPSLON: f64 = 1e-20;

/// GSLIB's clamp of an estimated probability to [0, 1] (`ordrel`).
const fn clamp_unit(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn check_finite(what: &'static str, values: &[f64]) -> Result<()> {
    values
        .iter()
        .position(|v| !v.is_finite())
        .map_or(Ok(()), |i| {
            Err(Error::invalid(
                what,
                format!(
                    "value {} (index {i}) is not finite",
                    values.get(i).copied().unwrap_or(f64::NAN)
                ),
            ))
        })
}

/// Correct the order relations of a **conditional cdf**, as GSLIB's `ordrel`.
///
/// For a continuous variable (`ivtype = 1`), each value is clamped to
/// [0, 1]; an upward pass replaces a value below its predecessor by the
/// predecessor, a downward pass replaces a value above its successor by the
/// successor, and the result is the mean of the two passes.
///
/// The output is non-decreasing and lies in [0, 1].
///
/// # Errors
/// [`Error::LengthMismatch`] if `output` differs in length from `input`;
/// [`Error::InvalidInput`] if a value is not finite.
pub fn correct_cdf(input: &[f64], output: &mut [f64]) -> Result<()> {
    check_lengths("ccdf and its correction", input.len(), output.len())?;
    check_finite("ccdf", input)?;
    // Downward pass (GSLIB's `ccdf2`), from the last threshold.
    let mut next: Option<f64> = None;
    for (out, &v) in output.iter_mut().rev().zip(input.iter().rev()) {
        let c = clamp_unit(v);
        let d = match next {
            Some(n) if c > n => n,
            Some(_) | None => c,
        };
        *out = d;
        next = Some(d);
    }
    // Upward pass (`ccdf1`), averaged with the downward one.
    let mut prev: Option<f64> = None;
    for (out, &v) in output.iter_mut().zip(input) {
        let c = clamp_unit(v);
        let u = match prev {
            Some(p) if c < p => p,
            Some(_) | None => c,
        };
        prev = Some(u);
        *out = 0.5 * (u + *out);
    }
    Ok(())
}

/// Correct a **conditional pdf** over categories, as GSLIB's `ordrel`.
///
/// For a categorical variable (`ivtype = 0`), each value is clamped to [0, 1] and divided by their sum.
///
/// If every clamped value is 0 the sum is taken as 1, as GSLIB does, so the
/// output is all zeros: the caller decides what that means (D-073: an error
/// by default, unestimated under `OnEmptyPdf::GslibUnest`).
///
/// # Errors
/// [`Error::LengthMismatch`] if `output` differs in length from `input`;
/// [`Error::InvalidInput`] if a value is not finite.
pub fn correct_pdf(input: &[f64], output: &mut [f64]) -> Result<()> {
    check_lengths("pdf and its correction", input.len(), output.len())?;
    check_finite("pdf", input)?;
    let sum = input.iter().fold(0.0, |s, &v| s + clamp_unit(v));
    let sum = if sum <= 0.0 { 1.0 } else { sum };
    for (out, &v) in output.iter_mut().zip(input) {
        *out = clamp_unit(v) / sum;
    }
    Ok(())
}

/// Order-relation violations accumulated over many corrections.
///
/// Kept per threshold, as GSLIB reports them for each realization: a
/// threshold is
/// counted whenever its corrected value differs from the estimate, by the
/// absolute difference.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderViolations {
    count: Vec<usize>,
    total: Vec<f64>,
    max: Vec<f64>,
}

impl OrderViolations {
    /// No violations yet, for `thresholds` thresholds.
    #[must_use]
    pub fn new(thresholds: usize) -> Self {
        Self {
            count: vec![0; thresholds],
            total: vec![0.0; thresholds],
            max: vec![0.0; thresholds],
        }
    }

    /// Record one correction: `estimate` as kriged, `corrected` as returned
    /// by [`correct_cdf`] or [`correct_pdf`].
    ///
    /// # Errors
    /// [`Error::LengthMismatch`] unless both have one value per threshold.
    pub fn record(&mut self, estimate: &[f64], corrected: &[f64]) -> Result<()> {
        check_lengths("violations and estimate", self.count.len(), estimate.len())?;
        check_lengths("estimate and correction", estimate.len(), corrected.len())?;
        for (k, (&e, &c)) in estimate.iter().zip(corrected).enumerate() {
            // GSLIB counts any change at all (`ccdf(i).ne.ccdfo(i)`).
            if e.partial_cmp(&c) != Some(std::cmp::Ordering::Equal) {
                let violation = (e - c).abs();
                if let (Some(n), Some(sum), Some(max)) = (
                    self.count.get_mut(k),
                    self.total.get_mut(k),
                    self.max.get_mut(k),
                ) {
                    *n += 1;
                    *sum += violation;
                    if violation > *max {
                        *max = violation;
                    }
                }
            }
        }
        Ok(())
    }

    /// The number of thresholds.
    #[must_use]
    pub const fn thresholds(&self) -> usize {
        self.count.len()
    }

    /// How many corrections changed threshold `k` (0-based).
    #[must_use]
    pub fn count(&self, k: usize) -> Option<usize> {
        self.count.get(k).copied()
    }

    /// The total size of threshold `k`'s changes (0 if it never changed).
    #[must_use]
    pub fn total(&self, k: usize) -> Option<f64> {
        self.total.get(k).copied()
    }

    /// The mean size of threshold `k`'s changes, or `None` if it never
    /// changed (GSLIB reports 0).
    #[must_use]
    pub fn mean(&self, k: usize) -> Option<f64> {
        let n = *self.count.get(k)?;
        (n > 0).then(|| self.total.get(k).copied().unwrap_or(0.0) / to_f64(n))
    }

    /// The largest change of threshold `k`, or `None` if it never changed
    /// (GSLIB reports −1).
    #[must_use]
    pub fn max(&self, k: usize) -> Option<f64> {
        let n = *self.count.get(k)?;
        if n > 0 {
            self.max.get(k).copied()
        } else {
            None
        }
    }
}

/// Draw a category from a corrected pdf with the uniform `p`: the first
/// category with positive probability whose cumulative probability reaches
/// `p` (GSLIB's `beyond` for `ivtype = 0`, D-078).
///
/// A `p` above the total by at most `K·ε` (rounding, D-073) gives the last
/// category with positive probability.
///
/// # Errors
/// [`Error::InvalidInput`] if `p` is outside [0, 1], a probability is not
/// finite, or no category reaches `p` (an all-zero pdf, or a total short of
/// `p` beyond rounding).
pub fn draw_category(pdf: &[f64], p: f64) -> Result<usize> {
    check_probability(p)?;
    check_finite("pdf", pdf)?;
    let mut cum = 0.0;
    let mut last_positive = None;
    for (i, &q) in pdf.iter().enumerate() {
        cum += q;
        if q > 0.0 {
            last_positive = Some(i);
            if p <= cum {
                return Ok(i);
            }
        }
    }
    match last_positive {
        Some(i) if p - cum <= to_f64(pdf.len()) * f64::EPSILON => Ok(i),
        Some(_) | None => Err(Error::invalid(
            "pdf",
            format!("its total {cum} does not reach the draw {p}"),
        )),
    }
}

fn check_probability(p: f64) -> Result<()> {
    if (0.0..=1.0).contains(&p) {
        Ok(())
    } else {
        Err(Error::invalid(
            "probability",
            format!("must lie in [0, 1], got {p}"),
        ))
    }
}

/// A corrected conditional cdf: probabilities at strictly increasing
/// thresholds (a borrowed, validated view).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ccdf<'a> {
    thresholds: &'a [f64],
    probabilities: &'a [f64],
}

impl<'a> Ccdf<'a> {
    /// # Errors
    /// [`Error::InvalidInput`] unless there is at least one threshold, the
    /// thresholds are finite and strictly increasing, and the probabilities
    /// are finite, in [0, 1] and non-decreasing (as [`correct_cdf`] makes
    /// them); [`Error::LengthMismatch`] if the counts differ.
    pub fn new(thresholds: &'a [f64], probabilities: &'a [f64]) -> Result<Self> {
        check_lengths(
            "thresholds and probabilities",
            thresholds.len(),
            probabilities.len(),
        )?;
        if thresholds.is_empty() {
            return Err(Error::invalid("thresholds", "at least one is required"));
        }
        check_finite("thresholds", thresholds)?;
        check_finite("probabilities", probabilities)?;
        if thresholds.windows(2).any(|w| !matches!(w, [a, b] if a < b)) {
            return Err(Error::invalid("thresholds", "must be strictly increasing"));
        }
        if probabilities.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(Error::invalid("probabilities", "must lie in [0, 1]"));
        }
        if probabilities
            .windows(2)
            .any(|w| !matches!(w, [a, b] if a <= b))
        {
            return Err(Error::invalid("probabilities", "must not decrease"));
        }
        Ok(Self {
            thresholds,
            probabilities,
        })
    }

    /// The thresholds.
    #[must_use]
    pub const fn thresholds(&self) -> &'a [f64] {
        self.thresholds
    }

    /// The probabilities at the thresholds.
    #[must_use]
    pub const fn probabilities(&self) -> &'a [f64] {
        self.probabilities
    }
}

/// A tabulated reference distribution for the tabulated options (GSLIB's
/// `gcut`/`gcdf`, from its "file with tabulated values").
///
/// Values are sorted ascending, and each value's cdf is the midpoint of its
/// step: `(F(before) + F(after))/2` with `F` the cumulative weight over the
/// total weight, as `sisim`'s `readparm` (`SISIM.FOR` l. 386–429).
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceDistribution {
    values: Vec<f64>,
    cdf: Vec<f64>,
}

impl ReferenceDistribution {
    /// From values and optional weights (each 1 when `None`), already
    /// trimmed. Equal values keep their input order.
    ///
    /// TODO(parity-verify): GSLIB sorts with `sortem`, a quicksort, so the
    /// order of equal values with different weights may differ from input
    /// order (`docs/ROADMAP.md` §6).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if there are no values, a value or weight is
    /// not finite, a weight is negative, or the weights sum to 0;
    /// [`Error::LengthMismatch`] if the weights do not match the values.
    #[expect(
        clippy::suboptimal_flops,
        reason = "reproduce GSLIB's unfused arithmetic bit for bit"
    )]
    pub fn new(values: &[f64], weights: Option<&[f64]>) -> Result<Self> {
        if values.is_empty() {
            return Err(Error::invalid(
                "tabulated values",
                "at least one is required",
            ));
        }
        check_finite("tabulated values", values)?;
        let weights: Vec<f64> = match weights {
            Some(w) => {
                check_lengths("tabulated values and weights", values.len(), w.len())?;
                check_finite("tabulated weights", w)?;
                if w.iter().any(|&x| x < 0.0) {
                    return Err(Error::invalid("tabulated weights", "must not be negative"));
                }
                w.to_vec()
            }
            None => vec![1.0; values.len()],
        };
        // GSLIB sums the weights in file order, before sorting.
        let total = weights.iter().fold(0.0, |s, &w| s + w);
        if total <= 0.0 {
            return Err(Error::invalid("tabulated weights", "must not all be zero"));
        }
        let mut rows: Vec<(f64, f64)> = values.iter().copied().zip(weights).collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let inverse = 1.0 / total;
        let (mut cp, mut old) = (0.0, 0.0);
        let mut cdf = Vec::with_capacity(rows.len());
        for &(_, w) in &rows {
            cp += w * inverse;
            cdf.push((cp + old) * 0.5);
            old = cp;
        }
        Ok(Self {
            values: rows.into_iter().map(|(v, _)| v).collect(),
            cdf,
        })
    }

    /// The sorted values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Each value's cdf.
    #[must_use]
    pub fn cdf(&self) -> &[f64] {
        &self.cdf
    }
}

/// How the lower tail's tabulated option falls back (D-078, F-039).
///
/// The fallbacks apply when no table value lies strictly between the first threshold and the
/// table's extremes, or the rescaled probability is at or below the table's
/// first cdf value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LowerTabulated {
    /// Linear from `zmin` to the first threshold when the table has no usable
    /// value below it (option 1), and from `zmin` to the first table value
    /// with the rescaled probability below the table: monotone, and never
    /// above the first threshold.
    #[default]
    Scaled,
    /// GSLIB's arithmetic: both fallbacks interpolate from `zmin` to the
    /// table's first value with the raw probability, which is not monotone
    /// and can exceed the first threshold (legacy policy).
    GslibRawProbability,
}

/// How the upper tail's tabulated option continues past the table's last
/// cdf value (D-079, F-039).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UpperTabulated {
    /// Linear from the last table value (at its cdf) to `zmax` (at 1), the
    /// counterpart of [`LowerTabulated::Scaled`]: monotone.
    #[default]
    Scaled,
    /// GSLIB's arithmetic: restart a straight line from the last threshold
    /// to `zmax` with the raw probability, which is not monotone (legacy
    /// policy).
    GslibRestartAtThreshold,
}

/// The distribution below the first threshold (GSLIB `ltail`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LowerTail {
    /// Option 1: linear in z from `zmin` (probability 0) to the first
    /// threshold.
    Linear,
    /// Option 2: `F(z) = F₁·((z − zmin)/(z₁ − zmin))^ω`, ω > 0.
    Power {
        /// The exponent ω.
        omega: f64,
    },
    /// Option 3: the reference distribution's shape, rescaled to `F₁`.
    Tabulated(LowerTabulated),
}

/// The distribution between thresholds (GSLIB `middle`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Middle {
    /// Option 1: linear between the thresholds.
    Linear,
    /// Option 2: `F(z) = F_lo + (F_hi − F_lo)·((z − z_lo)/(z_hi − z_lo))^ω`,
    /// ω > 0.
    Power {
        /// The exponent ω.
        omega: f64,
    },
    /// Option 3: the reference distribution's shape, rescaled to the
    /// interval.
    Tabulated,
}

/// The distribution above the last threshold (GSLIB `utail`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UpperTail {
    /// Option 1: linear in z from the last threshold to `zmax`
    /// (probability 1).
    Linear,
    /// Option 2: `F(z) = F_K + (1 − F_K)·((z − z_K)/(zmax − z_K))^ω`, ω > 0.
    Power {
        /// The exponent ω.
        omega: f64,
    },
    /// Option 3: the reference distribution's shape, rescaled to `[F_K, 1]`.
    Tabulated(UpperTabulated),
    /// Option 4: `F(z) = 1 − λ/z^ω` with `λ = z_K^ω·(1 − F_K)`, ω > 0;
    /// needs `z_K > 0`.
    Hyperbolic {
        /// The exponent ω.
        omega: f64,
    },
}

/// Which part of the distribution a value or probability falls in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Lower,
    Middle,
    Upper,
}

/// How to interpolate within and extrapolate beyond a [`Ccdf`]: GSLIB's tail
/// and middle options, the bounds `zmin` and `zmax`, and the reference
/// distribution for the tabulated options.
#[derive(Debug, Clone, PartialEq)]
pub struct Tails {
    lower: LowerTail,
    middle: Middle,
    upper: UpperTail,
    zmin: f64,
    zmax: f64,
    table: Option<ReferenceDistribution>,
}

fn check_omega(what: &'static str, omega: f64) -> Result<()> {
    if omega.is_finite() && omega > 0.0 {
        Ok(())
    } else {
        Err(Error::invalid(
            what,
            format!("exponent must be finite and positive, got {omega}"),
        ))
    }
}

impl Tails {
    /// # Errors
    /// [`Error::InvalidInput`] unless `zmin < zmax` (both finite), every
    /// exponent is finite and positive, a table is given when a tabulated
    /// option is used, and its values lie in `[zmin, zmax]`.
    pub fn new(
        lower: LowerTail,
        middle: Middle,
        upper: UpperTail,
        zmin: f64,
        zmax: f64,
        table: Option<ReferenceDistribution>,
    ) -> Result<Self> {
        if !(zmin.is_finite() && zmax.is_finite() && zmin < zmax) {
            return Err(Error::invalid(
                "bounds",
                format!("need finite zmin < zmax, got {zmin} and {zmax}"),
            ));
        }
        if let LowerTail::Power { omega } = lower {
            check_omega("lower tail", omega)?;
        }
        if let Middle::Power { omega } = middle {
            check_omega("middle", omega)?;
        }
        if let UpperTail::Power { omega } | UpperTail::Hyperbolic { omega } = upper {
            check_omega("upper tail", omega)?;
        }
        let tabulated = matches!(lower, LowerTail::Tabulated(_))
            || matches!(middle, Middle::Tabulated)
            || matches!(upper, UpperTail::Tabulated(_));
        match &table {
            None if tabulated => {
                return Err(Error::invalid(
                    "tabulated values",
                    "a tabulated option needs a reference distribution",
                ));
            }
            Some(t) if t.values.iter().any(|v| !(zmin..=zmax).contains(v)) => {
                return Err(Error::invalid(
                    "tabulated values",
                    format!("must lie in [zmin, zmax] = [{zmin}, {zmax}]"),
                ));
            }
            None | Some(_) => {}
        }
        Ok(Self {
            lower,
            middle,
            upper,
            zmin,
            zmax,
            table,
        })
    }

    /// The bounds `(zmin, zmax)`.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (self.zmin, self.zmax)
    }

    /// The thresholds must lie within the bounds; a hyperbolic tail needs a
    /// positive last threshold. Returns `(z₁, F₁, z_K, F_K)`.
    fn ends(&self, ccdf: Ccdf<'_>) -> Result<(f64, f64, f64, f64)> {
        let (t, f) = (ccdf.thresholds, ccdf.probabilities);
        let k = t.len();
        let (t1, f1, tk, fk) = (at(t, 1), at(f, 1), at(t, k), at(f, k));
        if !(self.zmin <= t1 && tk <= self.zmax) {
            return Err(Error::invalid(
                "thresholds",
                format!(
                    "must lie in [zmin, zmax] = [{}, {}]; they span [{t1}, {tk}]",
                    self.zmin, self.zmax
                ),
            ));
        }
        if matches!(self.upper, UpperTail::Hyperbolic { .. }) && tk <= 0.0 {
            return Err(Error::invalid(
                "thresholds",
                format!("a hyperbolic upper tail needs a positive last threshold, got {tk}"),
            ));
        }
        Ok((t1, f1, tk, fk))
    }

    /// Check a ccdf's thresholds against the bounds and the hyperbolic
    /// tail, as every evaluation does.
    pub(crate) fn check(&self, ccdf: Ccdf<'_>) -> Result<()> {
        self.ends(ccdf).map(|_| ())
    }

    fn table(&self) -> Result<(&[f64], &[f64])> {
        self.table
            .as_ref()
            .map(|t| (t.values.as_slice(), t.cdf.as_slice()))
            .ok_or_else(|| Error::invalid("tabulated values", "no reference distribution"))
    }

    /// The value at cumulative probability `p` (GSLIB `beyond` with `cdfval`
    /// given), clamped to `[zmin, zmax]` as GSLIB.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if `p` is outside [0, 1], the thresholds lie
    /// outside the bounds, a hyperbolic tail meets a non-positive last
    /// threshold, or the result is not finite.
    pub fn quantile(&self, ccdf: Ccdf<'_>, p: f64) -> Result<f64> {
        check_probability(p)?;
        let (t1, f1, tk, fk) = self.ends(ccdf)?;
        let (t, f) = (ccdf.thresholds, ccdf.probabilities);
        let (zmin, zmax) = (self.zmin, self.zmax);
        // GSLIB tests the lower tail first, then the upper, so the upper wins
        // when both hold.
        let part = if p >= fk {
            Part::Upper
        } else if p <= f1 {
            Part::Lower
        } else {
            Part::Middle
        };
        let z = match part {
            Part::Lower => match self.lower {
                LowerTail::Linear => powint(0.0, f1, zmin, t1, p, 1.0),
                LowerTail::Power { omega } => powint(0.0, f1, zmin, t1, p, 1.0 / omega),
                LowerTail::Tabulated(rule) => {
                    let (cut, table_cdf) = self.table()?;
                    lower_tabulated(cut, table_cdf, zmin, t1, f1, p, rule)
                }
            },
            Part::Middle => {
                let lo = locate(f, p);
                let hi = lo + 1;
                let (flo, fhi, tlo, thi) = (at(f, lo), at(f, hi), at(t, lo), at(t, hi));
                match self.middle {
                    Middle::Linear => powint(flo, fhi, tlo, thi, p, 1.0),
                    Middle::Power { omega } => powint(flo, fhi, tlo, thi, p, 1.0 / omega),
                    Middle::Tabulated => {
                        let (cut, table_cdf) = self.table()?;
                        middle_tabulated(cut, table_cdf, (flo, fhi), (tlo, thi), p)
                    }
                }
            }
            Part::Upper => match self.upper {
                UpperTail::Linear => powint(fk, 1.0, tk, zmax, p, 1.0),
                UpperTail::Power { omega } => powint(fk, 1.0, tk, zmax, p, 1.0 / omega),
                UpperTail::Tabulated(rule) => {
                    let (cut, table_cdf) = self.table()?;
                    upper_tabulated(cut, table_cdf, (fk, tk), zmax, p, rule)
                }
                UpperTail::Hyperbolic { omega } => {
                    let lambda = tk.powf(omega) * (1.0 - fk);
                    (lambda / (1.0 - p)).powf(1.0 / omega)
                }
            },
        };
        // GSLIB's final clamp (`BEYOND.FOR` l. 357–358); NaN passes through.
        let z = if z < zmin {
            zmin
        } else if z > zmax {
            zmax
        } else {
            z
        };
        if z.is_finite() {
            Ok(z)
        } else {
            Err(Error::invalid(
                "quantile",
                format!("undefined at probability {p} for this ccdf"),
            ))
        }
    }

    /// The cumulative probability at `z` (GSLIB `beyond` with `zval` given),
    /// for options 1, 2 and 4.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if `z` is outside `[zmin, zmax]`, the
    /// thresholds lie outside the bounds, the part of the distribution `z`
    /// falls in uses a tabulated option (D-078: decided with `postik`), or
    /// the result is not finite.
    pub fn cdf(&self, ccdf: Ccdf<'_>, z: f64) -> Result<f64> {
        let (zmin, zmax) = (self.zmin, self.zmax);
        if !(zmin..=zmax).contains(&z) {
            return Err(Error::invalid(
                "value",
                format!("must lie in [zmin, zmax] = [{zmin}, {zmax}], got {z}"),
            ));
        }
        let (t1, f1, tk, fk) = self.ends(ccdf)?;
        let (t, f) = (ccdf.thresholds, ccdf.probabilities);
        let part = if z >= tk {
            Part::Upper
        } else if z <= t1 {
            Part::Lower
        } else {
            Part::Middle
        };
        let tabulated = || {
            Error::invalid(
                "tail option",
                "the tabulated options' forward direction is not available (D-078)",
            )
        };
        let p = match part {
            Part::Lower => match self.lower {
                LowerTail::Linear => powint(zmin, t1, 0.0, f1, z, 1.0),
                LowerTail::Power { omega } => powint(zmin, t1, 0.0, f1, z, omega),
                LowerTail::Tabulated(_) => return Err(tabulated()),
            },
            Part::Middle => {
                let lo = locate(t, z);
                let hi = lo + 1;
                let (flo, fhi, tlo, thi) = (at(f, lo), at(f, hi), at(t, lo), at(t, hi));
                match self.middle {
                    Middle::Linear => powint(tlo, thi, flo, fhi, z, 1.0),
                    Middle::Power { omega } => powint(tlo, thi, flo, fhi, z, omega),
                    Middle::Tabulated => return Err(tabulated()),
                }
            }
            Part::Upper => match self.upper {
                UpperTail::Linear => powint(tk, zmax, fk, 1.0, z, 1.0),
                UpperTail::Power { omega } => powint(tk, zmax, fk, 1.0, z, omega),
                UpperTail::Tabulated(_) => return Err(tabulated()),
                UpperTail::Hyperbolic { omega } => {
                    let lambda = tk.powf(omega) * (1.0 - fk);
                    1.0 - (lambda / z.powf(omega))
                }
            },
        };
        if p.is_finite() {
            Ok(p)
        } else {
            Err(Error::invalid(
                "cdf",
                format!("undefined at {z} for this ccdf"),
            ))
        }
    }
}

/// GSLIB lower tail option 3, inverse (`BEYOND.FOR` l. 109–147).
fn lower_tabulated(
    cut: &[f64],
    cdf: &[f64],
    zmin: f64,
    t1: f64,
    f1: f64,
    p: f64,
    rule: LowerTabulated,
) -> f64 {
    let ng = cut.len();
    let straight = |q: f64| powint(0.0, at(cdf, 1), zmin, at(cut, 1), q, 1.0);
    let iupp = locate(cut, t1);
    if iupp == 0 || iupp >= ng {
        // GSLIB interpolates towards the table's first value here, not the
        // threshold, despite its comment ("straight linear interpolation"):
        // F-039. The fix is option 1, as the middle and upper fallbacks.
        return match rule {
            LowerTabulated::Scaled => powint(0.0, f1, zmin, t1, p, 1.0),
            LowerTabulated::GslibRawProbability => straight(p),
        };
    }
    let temp = p * at(cdf, iupp) / f1;
    let idat = locate(cdf, temp);
    if idat == 0 || idat >= ng {
        match rule {
            LowerTabulated::Scaled => straight(temp),
            LowerTabulated::GslibRawProbability => straight(p),
        }
    } else {
        bracket(cut, cdf, idat, temp)
    }
}

/// GSLIB middle option 3, inverse (`BEYOND.FOR` l. 212–247), keeping the
/// guarded value (D-073).
fn middle_tabulated(
    cut: &[f64],
    cdf: &[f64],
    (flo, fhi): (f64, f64),
    (tlo, thi): (f64, f64),
    p: f64,
) -> f64 {
    let ng = cut.len();
    let straight = || powint(flo, fhi, tlo, thi, p, 1.0);
    let mut ilow = locate(cut, tlo);
    let mut iupp = locate(cut, thi);
    if at(cut, ilow) < tlo {
        ilow += 1;
    }
    if at(cut, iupp) > thi {
        iupp = iupp.saturating_sub(1);
    }
    let outside = |i: usize| i == 0 || i >= ng;
    if outside(ilow) || outside(iupp) || iupp <= ilow {
        return straight();
    }
    let temp = powint(flo, fhi, at(cdf, ilow), at(cdf, iupp), p, 1.0);
    let mut idat = locate(cdf, temp);
    if at(cut, idat) < tlo {
        idat += 1;
    }
    if outside(idat) || at(cut, idat + 1) > thi {
        straight()
    } else {
        bracket(cut, cdf, idat, temp)
    }
}

/// GSLIB upper tail option 3, inverse (`BEYOND.FOR` l. 317–336).
fn upper_tabulated(
    cut: &[f64],
    cdf: &[f64],
    (fk, tk): (f64, f64),
    zmax: f64,
    p: f64,
    rule: UpperTabulated,
) -> f64 {
    let ng = cut.len();
    let straight = || powint(fk, 1.0, tk, zmax, p, 1.0);
    let mut ilow = locate(cut, tk);
    if at(cut, ilow) < tk {
        ilow += 1;
    }
    if ilow == 0 || ilow >= ng {
        return straight();
    }
    let temp = powint(fk, 1.0, at(cdf, ilow), 1.0, p, 1.0);
    let mut idat = locate(cdf, temp);
    if at(cut, idat) < tk {
        idat += 1;
    }
    if idat >= ng {
        match rule {
            // Continue from the last table value to zmax (D-079).
            UpperTabulated::Scaled => powint(at(cdf, ng), 1.0, at(cut, ng), zmax, temp, 1.0),
            UpperTabulated::GslibRestartAtThreshold => straight(),
        }
    } else {
        bracket(cut, cdf, idat, temp)
    }
}

/// Interpolate a table probability `temp` between table rows `idat` and
/// `idat + 1` (1-based) to a value.
fn bracket(cut: &[f64], cdf: &[f64], idat: usize, temp: f64) -> f64 {
    powint(
        at(cdf, idat),
        at(cdf, idat + 1),
        at(cut, idat),
        at(cut, idat + 1),
        temp,
        1.0,
    )
}

/// Element `j` of a GSLIB array, 1-based. Index 0 reads −∞ (GSLIB reads
/// `cut(0)` out of bounds, D-078) and indices past the end read +∞; both
/// arise only where GSLIB's own guards make the value irrelevant or where
/// GSLIB's read is undefined.
fn at(xs: &[f64], j: usize) -> f64 {
    match j.checked_sub(1).and_then(|i| xs.get(i)) {
        Some(&v) => v,
        None if j == 0 => f64::NEG_INFINITY,
        None => f64::INFINITY,
    }
}

/// GSLIB's `locate` on the whole array, 1-based: `j` with
/// `xx(j) < x ≤ xx(j+1)`, 0 if `x ≤ xx(1)`, `n` if `x ≥ xx(n)` (F-039).
/// For a decreasing array the comparison is mirrored, as in GSLIB.
pub(crate) fn locate(xx: &[f64], x: f64) -> usize {
    let n = xx.len();
    if at(xx, n) <= x {
        return n;
    }
    let ascending = at(xx, n) > at(xx, 1);
    let (mut jl, mut ju) = (0_usize, n);
    while ju - jl > 1 {
        let jm = (ju + jl) >> 1;
        if ascending == (x > at(xx, jm)) {
            jl = jm;
        } else {
            ju = jm;
        }
    }
    jl
}

/// GSLIB's `powint`: power interpolation of `x` from `[xlow, xhigh]` to
/// `[ylow, yhigh]`; the midpoint of the y interval when the x interval is
/// shorter than `1e-20`.
#[expect(
    clippy::suboptimal_flops,
    clippy::manual_midpoint,
    reason = "reproduce GSLIB's unfused arithmetic bit for bit"
)]
pub(crate) fn powint(xlow: f64, xhigh: f64, ylow: f64, yhigh: f64, x: f64, pow: f64) -> f64 {
    if xhigh - xlow < EPSLON {
        (yhigh + ylow) / 2.0
    } else {
        ylow + (yhigh - ylow) * ((x - xlow) / (xhigh - xlow)).powf(pow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Exact equality (bit-level, with −0 = +0 as `total_cmp` does not):
    /// these tests check reproduced arithmetic, not approximations.
    fn same(a: f64, b: f64) -> bool {
        a.total_cmp(&b).is_eq() || (a == 0.0 && b == 0.0)
    }

    fn same_all(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| same(x, y))
    }

    fn corrected_cdf(input: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; input.len()];
        correct_cdf(input, &mut out).unwrap();
        out
    }

    #[test]
    fn locate_is_strict_below_as_gslib() {
        // F-039's probe: locate(2.5) = 1, locate(2.6) = 2.
        let xx = [1.5, 2.5, 3.5, 4.5, 5.5];
        assert_eq!(locate(&xx, 2.5), 1);
        assert_eq!(locate(&xx, 2.6), 2);
        assert_eq!(locate(&xx, 1.5), 0, "at the first value");
        assert_eq!(locate(&xx, 0.0), 0, "below");
        assert_eq!(locate(&xx, 5.5), 5, "at the last value");
        assert_eq!(locate(&xx, 9.0), 5, "above");
    }

    #[test]
    fn powint_matches_its_definition() {
        assert!(same(powint(0.0, 2.0, 10.0, 20.0, 1.0, 1.0), 15.0), "linear");
        assert!(same(powint(0.0, 2.0, 10.0, 20.0, 1.0, 2.0), 12.5), "power");
        assert!(
            same(powint(1.0, 1.0, 10.0, 20.0, 1.0, 1.0), 15.0),
            "degenerate"
        );
    }

    #[test]
    fn cdf_correction_by_hand() {
        // Clamping, then the mean of the upward and downward passes:
        // up [0, 0.5, 0.5, 1] and down [0, 0.3, 0.3, 1].
        assert_eq!(corrected_cdf(&[-0.1, 0.5, 0.3, 1.2]), [0.0, 0.4, 0.4, 1.0]);
        // Already valid: unchanged.
        assert_eq!(corrected_cdf(&[0.1, 0.2, 0.9]), [0.1, 0.2, 0.9]);
        // A dip in the middle: up [0.6, 0.6, 0.7], down [0.2, 0.2, 0.7].
        assert_eq!(corrected_cdf(&[0.6, 0.2, 0.7]), [0.4, 0.4, 0.7]);
    }

    #[test]
    fn pdf_correction_by_hand() {
        let mut out = [0.0; 3];
        correct_pdf(&[0.25, -0.1, 0.75], &mut out).unwrap();
        assert!(same_all(&out, &[0.25, 0.0, 0.75]), "{out:?}");
        correct_pdf(&[-0.2, 0.0, -1.0], &mut out).unwrap();
        assert!(
            same_all(&out, &[0.0, 0.0, 0.0]),
            "all zero: divided by 1, as GSLIB"
        );
        assert!(correct_pdf(&[0.2, f64::NAN, 0.1], &mut out).is_err());
        assert!(correct_pdf(&[0.2], &mut out).is_err(), "length");
    }

    #[test]
    fn violations_follow_gslib_definitions() {
        let mut v = OrderViolations::new(3);
        let estimate = [-0.1, 0.5, 0.3];
        let fixed = corrected_cdf(&estimate);
        v.record(&estimate, &fixed).unwrap();
        v.record(&[0.1, 0.2, 0.3], &[0.1, 0.2, 0.3]).unwrap();
        assert_eq!(v.thresholds(), 3);
        assert_eq!(v.count(0), Some(1));
        assert_eq!(v.max(0), Some(0.1));
        assert_eq!(v.count(1), Some(1));
        assert_eq!(v.count(2), Some(1));
        let mut w = OrderViolations::new(2);
        w.record(&[0.1, 0.6], &[0.1, 0.4]).unwrap();
        w.record(&[0.1, 0.5], &[0.1, 0.4]).unwrap();
        assert_eq!(w.count(0), Some(0));
        assert_eq!(w.mean(0), None);
        assert_eq!(w.max(0), None);
        assert!((w.mean(1).unwrap() - 0.15).abs() < 1e-15);
        assert!((w.max(1).unwrap() - 0.2).abs() < 1e-15);
        assert_eq!(w.count(5), None);
        assert!(w.record(&[0.1], &[0.1]).is_err(), "length");
        // −0 and +0 are equal, as Fortran's `.ne.`.
        w.record(&[-0.0, 0.4], &[0.0, 0.4]).unwrap();
        assert_eq!(w.count(0), Some(0));
    }

    #[test]
    fn categories_are_drawn_by_cumulative_probability() {
        let pdf = [0.25, 0.0, 0.5, 0.25];
        assert_eq!(draw_category(&pdf, 0.1).unwrap(), 0);
        assert_eq!(draw_category(&pdf, 0.25).unwrap(), 0, "at the boundary");
        assert_eq!(draw_category(&pdf, 0.26).unwrap(), 2);
        assert_eq!(draw_category(&pdf, 0.75).unwrap(), 2);
        assert_eq!(draw_category(&pdf, 0.9).unwrap(), 3);
        // p = 0 skips a leading zero-probability category (D-078).
        assert_eq!(draw_category(&[0.0, 1.0], 0.0).unwrap(), 1);
        // Rounding at the top: the last positive category.
        let short = [0.5, 0.5 - f64::EPSILON, 0.0];
        assert_eq!(draw_category(&short, 1.0).unwrap(), 1);
        assert!(draw_category(&[0.5, 0.4], 0.95).is_err(), "short of p");
        assert!(draw_category(&[0.0, 0.0], 0.5).is_err(), "all zero");
        assert!(draw_category(&pdf, 1.5).is_err(), "p outside [0, 1]");
    }

    #[test]
    fn ccdf_is_validated() {
        assert!(Ccdf::new(&[1.0, 2.0], &[0.2, 0.6]).is_ok());
        assert!(Ccdf::new(&[], &[]).is_err(), "empty");
        assert!(Ccdf::new(&[1.0], &[0.2, 0.3]).is_err(), "lengths");
        assert!(
            Ccdf::new(&[2.0, 1.0], &[0.2, 0.6]).is_err(),
            "decreasing thresholds"
        );
        assert!(
            Ccdf::new(&[1.0, 1.0], &[0.2, 0.6]).is_err(),
            "equal thresholds"
        );
        assert!(
            Ccdf::new(&[1.0, 2.0], &[0.6, 0.2]).is_err(),
            "decreasing cdf"
        );
        assert!(Ccdf::new(&[1.0, 2.0], &[0.2, 1.1]).is_err(), "above 1");
        assert!(Ccdf::new(&[1.0, f64::NAN], &[0.2, 0.6]).is_err(), "NaN");
    }

    #[test]
    fn reference_distribution_takes_step_midpoints() {
        let r = ReferenceDistribution::new(&[3.0, 1.0, 2.0], Some(&[1.0, 2.0, 1.0])).unwrap();
        assert_eq!(r.values(), [1.0, 2.0, 3.0]);
        // Steps 0.5, 0.25, 0.25: midpoints 0.25, 0.625, 0.875.
        assert_eq!(r.cdf(), [0.25, 0.625, 0.875]);
        let equal = ReferenceDistribution::new(&[1.0, 2.0], None).unwrap();
        assert_eq!(equal.cdf(), [0.25, 0.75]);
        assert!(ReferenceDistribution::new(&[], None).is_err());
        assert!(ReferenceDistribution::new(&[1.0], Some(&[-1.0])).is_err());
        assert!(ReferenceDistribution::new(&[1.0, 2.0], Some(&[0.0, 0.0])).is_err());
        assert!(ReferenceDistribution::new(&[1.0, 2.0], Some(&[1.0])).is_err());
    }

    fn linear() -> Tails {
        Tails::new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Linear,
            0.0,
            10.0,
            None,
        )
        .unwrap()
    }

    #[test]
    fn tails_are_validated() {
        let table = || Some(ReferenceDistribution::new(&[1.0, 2.0], None).unwrap());
        let new = |lower, middle, upper, zmin, zmax, reference| {
            Tails::new(lower, middle, upper, zmin, zmax, reference)
        };
        assert!(
            new(
                LowerTail::Linear,
                Middle::Linear,
                UpperTail::Linear,
                1.0,
                1.0,
                None
            )
            .is_err()
        );
        assert!(
            new(
                LowerTail::Power { omega: 0.0 },
                Middle::Linear,
                UpperTail::Linear,
                0.0,
                1.0,
                None
            )
            .is_err()
        );
        assert!(
            new(
                LowerTail::Linear,
                Middle::Linear,
                UpperTail::Hyperbolic { omega: -1.0 },
                0.0,
                1.0,
                None
            )
            .is_err()
        );
        assert!(
            new(
                LowerTail::Linear,
                Middle::Tabulated,
                UpperTail::Linear,
                0.0,
                10.0,
                None
            )
            .is_err(),
            "tabulated without a table"
        );
        assert!(
            new(
                LowerTail::Linear,
                Middle::Tabulated,
                UpperTail::Linear,
                1.5,
                10.0,
                table()
            )
            .is_err(),
            "table outside the bounds"
        );
        assert!(
            new(
                LowerTail::Linear,
                Middle::Tabulated,
                UpperTail::Linear,
                0.0,
                10.0,
                table()
            )
            .is_ok()
        );
        // Thresholds outside the bounds, and a hyperbolic tail at z_K ≤ 0.
        let ccdf_values = [0.2, 0.8];
        let outside = Ccdf::new(&[-1.0, 2.0], &ccdf_values).unwrap();
        assert!(linear().quantile(outside, 0.5).is_err());
        let hyper = new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Hyperbolic { omega: 1.5 },
            -5.0,
            10.0,
            None,
        )
        .unwrap();
        let negative = Ccdf::new(&[-2.0, -1.0], &ccdf_values).unwrap();
        assert!(hyper.quantile(negative, 0.5).is_err());
        assert!(
            linear()
                .quantile(Ccdf::new(&[1.0, 2.0], &ccdf_values).unwrap(), 1.1)
                .is_err()
        );
    }

    #[test]
    fn linear_options_by_hand() {
        let t = linear();
        let thresholds = [2.0, 4.0];
        let probs = [0.2, 0.6];
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() < 1e-14;
        assert!(
            close(t.quantile(c, 0.1).unwrap(), 1.0),
            "lower: zmin + (z1 − zmin)·p/F1"
        );
        assert!(close(t.quantile(c, 0.4).unwrap(), 3.0), "middle");
        assert!(
            close(t.quantile(c, 0.8).unwrap(), 7.0),
            "upper: z_K + (zmax − z_K)·(p − F_K)/(1 − F_K)"
        );
        assert!(close(t.quantile(c, 0.2).unwrap(), 2.0), "at F1: lower tail");
        assert!(
            close(t.quantile(c, 0.6).unwrap(), 4.0),
            "at F_K: upper tail"
        );
        assert!(close(t.cdf(c, 3.0).unwrap(), 0.4));
        assert!(t.cdf(c, 11.0).is_err(), "outside the bounds");
    }

    #[test]
    fn power_and_hyperbolic_by_hand() {
        let t = Tails::new(
            LowerTail::Power { omega: 2.0 },
            Middle::Power { omega: 0.5 },
            UpperTail::Hyperbolic { omega: 1.0 },
            0.0,
            100.0,
            None,
        )
        .unwrap();
        let thresholds = [2.0, 4.0];
        let probs = [0.2, 0.6];
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        // Lower: F = 0.2·(z/2)²; F(1) = 0.05.
        assert!((t.cdf(c, 1.0).unwrap() - 0.05).abs() < 1e-15);
        assert!((t.quantile(c, 0.05).unwrap() - 1.0).abs() < 1e-15);
        // Middle: F = 0.2 + 0.4·((z − 2)/2)^0.5; F(2.5) = 0.4.
        assert!((t.cdf(c, 2.5).unwrap() - 0.4).abs() < 1e-15);
        assert!((t.quantile(c, 0.4).unwrap() - 2.5).abs() < 1e-14);
        // Upper: λ = 4·0.4 = 1.6, F = 1 − 1.6/z; F(8) = 0.8.
        assert!((t.cdf(c, 8.0).unwrap() - 0.8).abs() < 1e-15);
        assert!((t.quantile(c, 0.8).unwrap() - 8.0).abs() < 1e-14);
        // Clamped to zmax as GSLIB: 1.6/(1 − p) > 100 for p > 0.984.
        assert!(same(t.quantile(c, 0.99).unwrap(), 100.0), "clamped to zmax");
    }

    /// F-039's lower-tail probe: threshold 3 with ccdf 0.5, table values
    /// 1, 2, 4, 5 with cdf 0.05, 0.10, 0.6, 0.9, `zmin = 0`, `zmax = 10`.
    fn lower_probe(rule: LowerTabulated) -> Vec<f64> {
        let table = ReferenceDistribution {
            values: vec![1.0, 2.0, 4.0, 5.0],
            cdf: vec![0.05, 0.10, 0.6, 0.9],
        };
        let t = Tails::new(
            LowerTail::Tabulated(rule),
            Middle::Linear,
            UpperTail::Linear,
            0.0,
            10.0,
            Some(table),
        )
        .unwrap();
        let (thresholds, probs) = ([3.0], [0.5]);
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        (1..=9)
            .map(|i| t.quantile(c, 0.05 * f64::from(i)).unwrap())
            .collect()
    }

    #[test]
    fn lower_tabulated_legacy_reproduces_gslib_probe() {
        // gfortran output (F-039): 1, 2, 3, 4, 5, 1.2, 1.4, 1.6, 1.8.
        let gslib = [1.0, 2.0, 3.0, 4.0, 5.0, 1.2, 1.4, 1.6, 1.8];
        for (z, g) in lower_probe(LowerTabulated::GslibRawProbability)
            .iter()
            .zip(gslib)
        {
            assert!((z - g).abs() < 1e-12, "{z} vs GSLIB {g}");
        }
    }

    #[test]
    fn lower_tabulated_fix_is_monotone_and_below_the_threshold() {
        let z = lower_probe(LowerTabulated::Scaled);
        assert!(z.windows(2).all(|w| w[0] <= w[1]), "monotone: {z:?}");
        assert!(z.iter().all(|&v| v <= 3.0), "in the lower tail: {z:?}");
        // From p = 0.30 on, both rules take the table bracket.
        assert!((z[5] - 1.2).abs() < 1e-12);
        // Below, the rescaled probability: p = 0.15 → temp 0.03 → 0.6.
        assert!((z[2] - 0.6).abs() < 1e-12);
    }

    #[test]
    fn lower_tabulated_without_table_values_below_the_threshold() {
        // F-039's third probe: threshold 0.5 (ccdf 0.345), one table value
        // 46.839 (cdf 0.5). GSLIB gives 13.114920 at p = 0.14, far above
        // the threshold; the fix is option 1, linear to the threshold.
        let table = ReferenceDistribution::new(&[46.839], None).unwrap();
        let tails = |rule| {
            Tails::new(
                LowerTail::Tabulated(rule),
                Middle::Linear,
                UpperTail::Linear,
                0.0,
                50.0,
                Some(table.clone()),
            )
            .unwrap()
        };
        let (thresholds, probs) = ([0.5], [0.345]);
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        let gslib = tails(LowerTabulated::GslibRawProbability)
            .quantile(c, 0.14)
            .unwrap();
        assert!((gslib - 13.114_92).abs() < 1e-6, "{gslib}");
        let fixed = tails(LowerTabulated::Scaled).quantile(c, 0.14).unwrap();
        assert!((fixed - 0.5 * 0.14 / 0.345).abs() < 1e-15, "{fixed}");
    }

    #[test]
    fn upper_tabulated_matches_gslib_probe() {
        // F-039: thresholds 1, 2 (ccdf 0.3, 0.6), table 1.5 … 5.5 with cdf
        // 0.1, 0.3, 0.35, 0.7, 0.9; GSLIB's inverse at p = 0.8 is 4.357142857142858.
        let table = ReferenceDistribution {
            values: vec![1.5, 2.5, 3.5, 4.5, 5.5],
            cdf: vec![0.1, 0.3, 0.35, 0.7, 0.9],
        };
        let t = Tails::new(
            LowerTail::Linear,
            Middle::Linear,
            UpperTail::Tabulated(UpperTabulated::Scaled),
            0.0,
            10.0,
            Some(table),
        )
        .unwrap();
        let (thresholds, probs) = ([1.0, 2.0], [0.3, 0.6]);
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        assert!((t.quantile(c, 0.8).unwrap() - 4.357_142_857_142_858).abs() < 1e-14);
        assert!(t.cdf(c, 3.0).is_err(), "tabulated forward deferred (D-078)");
    }

    #[test]
    fn upper_tabulated_past_the_table() {
        // The proptest case behind D-079: threshold 0.5 with ccdf 0, table
        // 34.60…, 48.92… with weights 0 and 1.37 (cdf 0, 0.5).
        let table = ReferenceDistribution::new(
            &[34.604_523_652_925_87, 48.921_239_261_285_8],
            Some(&[0.0, 1.367_644_137_802_501_5]),
        )
        .unwrap();
        let tails = |rule| {
            Tails::new(
                LowerTail::Linear,
                Middle::Linear,
                UpperTail::Tabulated(rule),
                0.0,
                50.0,
                Some(table.clone()),
            )
            .unwrap()
        };
        let (thresholds, probs) = ([0.5], [0.0]);
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        let gslib = tails(UpperTabulated::GslibRestartAtThreshold);
        let (low, high) = (
            gslib.quantile(c, 0.387).unwrap(),
            gslib.quantile(c, 0.82).unwrap(),
        );
        assert!(high < low, "GSLIB is not monotone: {low} then {high}");
        assert!(
            (high - 49.5_f64.mul_add(0.82, 0.5)).abs() < 1e-12,
            "restart at the threshold"
        );
        let fixed = tails(UpperTabulated::Scaled);
        let (inside, past) = (
            fixed.quantile(c, 0.387).unwrap(),
            fixed.quantile(c, 0.82).unwrap(),
        );
        assert!(same(inside, low), "same inside the table");
        // Past the table: linear from (0.5, 48.92…) to (1, 50).
        let last: f64 = 48.921_239_261_285_8;
        let expected = (50.0_f64 - last).mul_add((0.82 - 0.5) / 0.5, last);
        assert!((past - expected).abs() < 1e-12, "{past} vs {expected}");
        assert!(past > inside, "monotone");
    }

    #[test]
    fn a_threshold_below_the_table_reads_cut0_as_minus_infinity() {
        // First threshold 0.5 below the table's first value 1.0: ilow = 1.
        let table = ReferenceDistribution::new(&[1.0, 2.0, 3.0, 4.0], None).unwrap();
        let t = Tails::new(
            LowerTail::Linear,
            Middle::Tabulated,
            UpperTail::Linear,
            0.0,
            10.0,
            Some(table),
        )
        .unwrap();
        let (thresholds, probs) = ([0.5, 3.5], [0.1, 0.9]);
        let c = Ccdf::new(&thresholds, &probs).unwrap();
        // ilow = 1, iupp = 3: temp = 0.125 + (0.625 − 0.125)·(0.5 − 0.1)/0.8
        // = 0.375, table row 2's cdf → 2.0. With ilow = 0, as a `cut(0)`
        // read at or above 0.5 would give, it falls back to linear: 2.0 too,
        // so also check p = 0.3: temp 0.25, halfway between rows 1 and 2.
        assert!((t.quantile(c, 0.5).unwrap() - 2.0).abs() < 1e-14);
        assert!((t.quantile(c, 0.3).unwrap() - 1.5).abs() < 1e-14);
    }

    /// Every option, for property tests.
    fn all_tails(table: &ReferenceDistribution) -> Vec<Tails> {
        let lowers = [
            LowerTail::Linear,
            LowerTail::Power { omega: 2.5 },
            LowerTail::Tabulated(LowerTabulated::Scaled),
        ];
        let middles = [
            Middle::Linear,
            Middle::Power { omega: 0.7 },
            Middle::Tabulated,
        ];
        let uppers = [
            UpperTail::Linear,
            UpperTail::Power { omega: 1.5 },
            UpperTail::Tabulated(UpperTabulated::Scaled),
            UpperTail::Hyperbolic { omega: 1.5 },
        ];
        let mut out = Vec::new();
        for &l in &lowers {
            for &m in &middles {
                for &u in &uppers {
                    out.push(Tails::new(l, m, u, 0.0, 50.0, Some(table.clone())).unwrap());
                }
            }
        }
        out
    }

    /// A random ccdf with thresholds in (0.5, 40) and a random table in [0, 50].
    fn ccdf_and_table() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        (1_usize..6, 1_usize..30).prop_flat_map(|(k, n)| {
            (
                prop::collection::vec(0.5..40.0_f64, k),
                prop::collection::vec(0.0..1.0_f64, k),
                prop::collection::vec(0.0..50.0_f64, n),
                prop::collection::vec(0.0..2.0_f64, n),
            )
        })
    }

    fn prepare(mut t: Vec<f64>, mut f: Vec<f64>) -> Option<(Vec<f64>, Vec<f64>)> {
        t.sort_by(f64::total_cmp);
        t.dedup();
        f.truncate(t.len());
        f.sort_by(f64::total_cmp);
        (t.len() == f.len()).then_some((t, f))
    }

    proptest! {
        #[test]
        fn corrected_cdfs_are_valid(input in prop::collection::vec(-0.5..1.5_f64, 1..12)) {
            let out = corrected_cdf(&input);
            prop_assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
            prop_assert!(out.windows(2).all(|w| w[0] <= w[1]));
        }

        #[test]
        fn corrected_pdfs_sum_to_one(input in prop::collection::vec(-0.5..1.5_f64, 1..12)) {
            let mut out = vec![0.0; input.len()];
            correct_pdf(&input, &mut out).unwrap();
            let sum: f64 = out.iter().sum();
            let k = f64::from(u32::try_from(input.len()).unwrap());
            prop_assert!(input.iter().all(|&v| v <= 0.0) || (sum - 1.0).abs() <= k * f64::EPSILON);
        }

        #[test]
        fn quantiles_are_monotone_and_bounded(
            (t, f, values, weights) in ccdf_and_table(),
            mut ps in prop::collection::vec(0.0..1.0_f64, 2..20),
        ) {
            let Some((t, f)) = prepare(t, f) else { return Ok(()) };
            let Ok(table) = ReferenceDistribution::new(&values, Some(&weights)) else { return Ok(()) };
            let c = Ccdf::new(&t, &f).unwrap();
            ps.sort_by(f64::total_cmp);
            for tails in all_tails(&table) {
                let z: Vec<f64> = ps.iter().map(|&p| tails.quantile(c, p).unwrap()).collect();
                prop_assert!(z.iter().all(|v| (0.0..=50.0).contains(v)), "{tails:?}: {z:?}");
                prop_assert!(
                    z.windows(2).all(|w| w[0] <= w[1] + 1e-9),
                    "not monotone, {tails:?}: p {ps:?} z {z:?}"
                );
            }
        }

        #[test]
        fn analytic_options_invert(
            (t, f, _, _) in ccdf_and_table(),
            p in 0.0..1.0_f64,
        ) {
            let Some((t, f)) = prepare(t, f) else { return Ok(()) };
            let c = Ccdf::new(&t, &f).unwrap();
            let lowers = [LowerTail::Linear, LowerTail::Power { omega: 2.5 }];
            let middles = [Middle::Linear, Middle::Power { omega: 0.7 }];
            let uppers = [UpperTail::Linear, UpperTail::Power { omega: 1.5 }, UpperTail::Hyperbolic { omega: 1.5 }];
            for &l in &lowers { for &m in &middles { for &u in &uppers {
                let tails = Tails::new(l, m, u, 0.0, 50.0, None).unwrap();
                let z = tails.quantile(c, p).unwrap();
                // A clamped quantile (hyperbolic tail at zmax) does not round-trip.
                if z >= 50.0 { continue; }
                // z is the quantile to its own precision: p lies between the
                // cdf 4 ulps either side (1e-12 for the cdf's own rounding).
                // A fixed bound on p would fail where the cdf is steep (a
                // narrow interval with a large jump amplifies z's rounding),
                // and this also covers flat parts, where the quantile is
                // not unique.
                let (mut below, mut above) = (z, z);
                for _ in 0..4 {
                    below = below.next_down();
                    above = above.next_up();
                }
                let lo = tails.cdf(c, below.max(0.0)).unwrap();
                let hi = tails.cdf(c, above.min(50.0)).unwrap();
                prop_assert!(
                    lo - 1e-12 <= p && p <= hi + 1e-12,
                    "{tails:?}: p {p} → z {z}, cdf {lo} .. {hi}"
                );
            }}}
        }

        #[test]
        fn middle_overwrite_agrees_in_bounds(
            (t, f, values, weights) in ccdf_and_table(),
            p in 0.0..1.0_f64,
        ) {
            // F-039: GSLIB's unguarded overwrite equals the guarded value
            // whenever its indices are inside the table.
            let Some((t, f)) = prepare(t, f) else { return Ok(()) };
            let Ok(table) = ReferenceDistribution::new(&values, Some(&weights)) else { return Ok(()) };
            let (cut, cdf) = (table.values(), table.cdf());
            let lo = locate(&f, p);
            if lo == 0 || lo >= f.len() || p <= f[0] || p >= f[f.len() - 1] { return Ok(()) }
            let (flo, fhi, tlo, thi) = (at(&f, lo), at(&f, lo + 1), at(&t, lo), at(&t, lo + 1));
            let guarded = middle_tabulated(cut, cdf, (flo, fhi), (tlo, thi), p);
            let mut ilow = locate(cut, tlo);
            let mut iupp = locate(cut, thi);
            if at(cut, ilow) < tlo { ilow += 1; }
            if at(cut, iupp) > thi { iupp = iupp.saturating_sub(1); }
            let ng = cut.len();
            if ilow == 0 || ilow >= ng || iupp == 0 || iupp >= ng || iupp <= ilow { return Ok(()) }
            let temp = powint(flo, fhi, at(cdf, ilow), at(cdf, iupp), p, 1.0);
            let mut idat = locate(cdf, temp);
            if at(cut, idat) < tlo { idat += 1; }
            if idat == 0 || idat >= ng { return Ok(()) }
            let overwrite = bracket(cut, cdf, idat, temp);
            prop_assert!(same(guarded, overwrite), "{} vs {}", guarded, overwrite);
        }
    }
}
