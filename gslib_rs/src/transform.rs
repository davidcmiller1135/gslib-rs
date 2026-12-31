//! Normal-score transform and back-transform (GSLIB `nscore`, `backtr`).

use std::f64::consts::SQRT_2;

use statrs::function::erf::erfc_inv;

use crate::ccdf::{locate, powint};
use crate::error::{Error, Result, check_lengths};
use crate::sort::gslib_sortem;

/// Standard normal quantile Φ⁻¹(p) for 0 < p < 1 (statrs `erfc_inv`,
/// accurate to ~1e-16 relative).
fn normal_quantile(p: f64) -> f64 {
    -SQRT_2 * erfc_inv(2.0 * p)
}

/// Standard normal CDF Φ(y).
///
/// Uses `libm::erfc` (FreeBSD msun, < 1 ulp): statrs's `erfc` is only
/// accurate to ~5e-11 relative, which would leak into every back-transform.
fn normal_cdf(y: f64) -> f64 {
    0.5 * libm::erfc(-y / SQRT_2)
}

/// The standard normal quantile Φ⁻¹(p), to about 1e-16.
///
/// GSLIB's `gauinv` is a rational approximation accurate to about 1.5e-8
/// (F-007 in `docs/spec/decisions.md`); this is the exact function it
/// approximates.
///
/// # Errors
/// [`Error::InvalidInput`] unless `0 < p < 1`.
pub fn standard_normal_quantile(p: f64) -> Result<f64> {
    if p > 0.0 && p < 1.0 {
        Ok(normal_quantile(p))
    } else {
        Err(Error::invalid(
            "probability",
            format!("must be strictly between 0 and 1, got {p}"),
        ))
    }
}

/// The standard normal CDF Φ(y), to within an ulp or so.
///
/// GSLIB's `gcum` is a polynomial approximation accurate to about 7.5e-8
/// absolute (F-007); this is the exact function it approximates. NaN maps to
/// NaN.
#[must_use]
pub fn standard_normal_cdf(y: f64) -> f64 {
    normal_cdf(y)
}

/// The normal functions, and the back-transform's interpolation, of a
/// transform and a simulation (`docs/spec/sgsim.md` D-093, D-100).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormalArithmetic {
    /// Φ⁻¹ and Φ to about an ulp ([`standard_normal_quantile`],
    /// [`standard_normal_cdf`]), interpolation with fused multiply-adds.
    #[default]
    Exact,
    /// GSLIB's, for the exact-stream mode: [`gslib_gauinv`] and
    /// [`gslib_gcum`] (within 1.5e-8 and 7.5e-8 of the exact functions,
    /// F-007), and the back-transform by `backtr`'s `locate` and `powint`
    /// in their evaluation order, unfused, as the reference build is
    /// compiled (`BACKTR.FOR`). Rows are sorted by GSLIB's `sortem`
    /// ([`crate::sort::gslib_sortem`]), so tied rows with unequal weights
    /// take GSLIB's scores (D-102).
    Gslib,
}

impl NormalArithmetic {
    /// Φ⁻¹(p) in this arithmetic.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] unless `0 < p < 1` under
    /// [`NormalArithmetic::Exact`], or `0 ≤ p ≤ 1` under
    /// [`NormalArithmetic::Gslib`], whose [`gslib_gauinv`] gives `∓1e10`
    /// within `1e-10` of the ends, as GSLIB's `gauinv` (ACORN's uniforms are
    /// in [0, 1)). NaN is an error in both.
    pub fn quantile(self, p: f64) -> Result<f64> {
        match self {
            Self::Exact => standard_normal_quantile(p),
            Self::Gslib if (0.0..=1.0).contains(&p) => Ok(gslib_gauinv(p)),
            Self::Gslib => Err(Error::invalid(
                "probability",
                format!("{p} is not in [0, 1]"),
            )),
        }
    }

    /// Φ(y) in this arithmetic.
    #[must_use]
    pub fn cdf(self, y: f64) -> f64 {
        match self {
            Self::Exact => normal_cdf(y),
            Self::Gslib => gslib_gcum(y),
        }
    }
}

/// One row of a transformation table.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Entry {
    value: f64,
    score: f64,
    cdf: f64,
}

/// The mapping between original values and normal scores, sorted ascending:
/// values non-decreasing, scores strictly increasing.
///
/// [`normal_scores`] gives each distinct value one row, so its values are
/// strictly increasing. [`ScoreTransform`] keeps one row per datum, as GSLIB
/// `sgsim` does (D-092), so a run of tied values spans several rows, and
/// the back-transform of any score in the run's range is the tied value.
/// GSLIB's `backtr` reads such tables too: it rejects only decreasing
/// values or scores (`BACKTR.FOR` l. 148–155).
///
/// A table carries the [`NormalArithmetic`] it was built in, and its
/// back-transform ([`BackTransform`]) uses the same: only
/// [`ScoreTransform::with_arithmetic`] builds one in GSLIB's.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalScoreTable {
    entries: Vec<Entry>,
    arithmetic: NormalArithmetic,
}

impl NormalScoreTable {
    /// A table from `(value, score)` pairs, e.g. read back from a file.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if the table is empty, has non-finite entries,
    /// values that decrease, or scores that are not strictly increasing.
    pub fn from_pairs(pairs: &[(f64, f64)]) -> Result<Self> {
        if pairs.is_empty() {
            return Err(Error::invalid("transformation table", "is empty"));
        }
        if pairs
            .iter()
            .any(|&(v, s)| !(v.is_finite() && s.is_finite()))
        {
            return Err(Error::invalid(
                "transformation table",
                "has non-finite entries",
            ));
        }
        if pairs
            .windows(2)
            .any(|w| matches!(w, [(v0, s0), (v1, s1)] if !(v0 <= v1 && s0 < s1)))
        {
            return Err(Error::invalid(
                "transformation table",
                "values must not decrease and scores must be strictly increasing",
            ));
        }
        Ok(Self {
            entries: pairs
                .iter()
                .map(|&(value, score)| Entry {
                    value,
                    score,
                    cdf: normal_cdf(score),
                })
                .collect(),
            arithmetic: NormalArithmetic::Exact,
        })
    }

    /// The `(value, score)` rows, ascending.
    pub fn pairs(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.entries.iter().map(|e| (e.value, e.score))
    }

    /// The arithmetic the table was built in, and is back-transformed in.
    #[must_use]
    pub const fn arithmetic(&self) -> NormalArithmetic {
        self.arithmetic
    }
}

/// Result of [`normal_scores`].
#[derive(Debug, Clone, PartialEq)]
pub struct NormalScores {
    /// The score of each input value, in input order.
    pub scores: Vec<f64>,
    /// The transformation table, for back-transforming.
    pub table: NormalScoreTable,
}

/// Transform values to standard normal scores by rank (GSLIB `nscore`).
///
/// Each distinct value gets the normal quantile of the midpoint of its
/// cumulative weight interval. **Ties share one score** (the midpoint of their
/// combined interval) instead of being ranked arbitrarily. With `None`
/// weights, every value has weight 1.
///
/// # Errors
/// [`Error::InvalidInput`] if `values` is empty or contains non-finite values,
/// or a weight is not finite and positive; [`Error::LengthMismatch`] if
/// `weights` has the wrong length.
pub fn normal_scores(values: &[f64], weights: Option<&[f64]>) -> Result<NormalScores> {
    if values.is_empty() {
        return Err(Error::invalid(
            "values",
            "cannot normal-score an empty data set",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("values", "contain NaN or infinite entries"));
    }
    let weights: Vec<f64> = match weights {
        Some(w) => {
            check_lengths("values/weights", values.len(), w.len())?;
            if w.iter().any(|&x| !(x.is_finite() && x > 0.0)) {
                return Err(Error::invalid("weights", "must all be finite and positive"));
            }
            w.to_vec()
        }
        None => vec![1.0; values.len()],
    };
    let total: f64 = weights.iter().sum();

    let mut sorted: Vec<(usize, f64, f64)> = values
        .iter()
        .zip(&weights)
        .enumerate()
        .map(|(i, (&v, &w))| (i, v, w))
        .collect();
    sorted.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut cumulative = 0.0;
    let mut entries = Vec::new();
    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(values.len());
    for group in sorted.chunk_by(|a, b| a.1.total_cmp(&b.1).is_eq()) {
        let group_weight: f64 = group.iter().map(|g| g.2).sum();
        let cdf = group_weight.mul_add(0.5, cumulative) / total;
        let score = normal_quantile(cdf);
        cumulative += group_weight;
        scored.extend(group.iter().map(|g| (g.0, score)));
        if let Some(&(_, value, _)) = group.first() {
            entries.push(Entry { value, score, cdf });
        }
    }
    scored.sort_by_key(|&(i, _)| i);
    Ok(NormalScores {
        scores: scored.into_iter().map(|(_, s)| s).collect(),
        table: NormalScoreTable {
            entries,
            arithmetic: NormalArithmetic::Exact,
        },
    })
}

/// How to back-transform scores beyond the ends of the table (GSLIB
/// `backtr`'s tail options, `BACKTR.FOR`; D-092).
///
/// The probabilities are the exact Φ (F-007), or GSLIB's `gcum`
/// approximation ([`gslib_gcum`]) in a table built in
/// [`NormalArithmetic::Gslib`]. Every value stays within the tail's
/// bound, as GSLIB clamps its output to `[zmin, zmax]` (`SGSIM.FOR`
/// l. 1011–1012, `BACKTR.FOR` l. 215–216).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Tail {
    /// Return the nearest table value (no extrapolation; gslib-rs's own
    /// option).
    Clamp,
    /// Extrapolate linearly in probability to this bound, which is reached at
    /// probability 0 (lower tail) or 1 (upper tail). GSLIB tail option 1
    /// (verified against `BACKTR.FOR`; GSLIB computes the probabilities with
    /// its `gcum` approximation, F-007).
    Linear(f64),
    /// GSLIB tail option 2: a power model towards `bound`. Below the table,
    /// `z = zmin + (z₁ − zmin)·(p/p₁)^(1/ω)`; above it,
    /// `z = zₙ + (zmax − zₙ)·((p − pₙ)/(1 − pₙ))^(1/ω)`; ω = 1 is
    /// [`Tail::Linear`].
    Power {
        /// `zmin` (lower tail) or `zmax` (upper tail).
        bound: f64,
        /// The exponent ω, finite and positive.
        omega: f64,
    },
    /// GSLIB tail option 4, upper tail only: a hyperbolic model
    /// `z = (λ/(1 − p))^(1/ω)` with `λ = zₙ^ω·(1 − pₙ)`, capped at `max`
    /// (GSLIB's `zmax`). Needs `zₙ > 0` and `ω ≥ 1`, as GSLIB.
    Hyperbolic {
        /// The exponent ω, at least 1.
        omega: f64,
        /// The cap (`zmax`), at least the table's largest value.
        max: f64,
    },
}

/// A tail exponent: finite and positive.
fn check_tail_omega(what: &'static str, omega: f64) -> Result<()> {
    if omega.is_finite() && omega > 0.0 {
        Ok(())
    } else {
        Err(Error::invalid(
            what,
            format!("exponent must be finite and positive, got {omega}"),
        ))
    }
}

/// A validated back-transform: a table plus tail models.
#[derive(Debug, Clone, PartialEq)]
pub struct BackTransform {
    table: NormalScoreTable,
    /// The table's scores, for GSLIB's `locate`.
    scores: Vec<f64>,
    first: Entry,
    last: Entry,
    lower: Tail,
    upper: Tail,
}

impl BackTransform {
    /// # Errors
    /// [`Error::InvalidInput`] if a tail's bound is not finite or lies
    /// inside the table's value range (GSLIB: `zmin` at most the first
    /// value, `zmax` at least the last, `BACKTR.FOR` l. 168–179); a power
    /// exponent is not finite and positive; the lower tail is hyperbolic;
    /// or a hyperbolic tail has `ω < 1` or a table whose largest value is
    /// not positive (`SGSIM.FOR` l. 283, `BACKTR.FOR` l. 163); or a tail
    /// other than [`Tail::Clamp`] meets an end score whose probability is 0
    /// or 1 in `f64` (beyond about ±8.3 at the top, −38 at the bottom: only
    /// a table given by hand), where its formula is 0/0 or collapses.
    pub fn new(table: NormalScoreTable, lower: Tail, upper: Tail) -> Result<Self> {
        let (Some(&first), Some(&last)) = (table.entries.first(), table.entries.last()) else {
            return Err(Error::invalid("transformation table", "is empty"));
        };
        if lower != Tail::Clamp && first.cdf <= 0.0 {
            return Err(Error::invalid(
                "lower tail",
                format!("the first score {} has probability 0", first.score),
            ));
        }
        if upper != Tail::Clamp && last.cdf >= 1.0 {
            return Err(Error::invalid(
                "upper tail",
                format!("the last score {} has probability 1", last.score),
            ));
        }
        match lower {
            Tail::Hyperbolic { .. } => {
                return Err(Error::invalid(
                    "lower tail",
                    "the hyperbolic tail is an upper-tail option only",
                ));
            }
            Tail::Linear(zmin) | Tail::Power { bound: zmin, .. }
                if !(zmin.is_finite() && zmin <= first.value) =>
            {
                return Err(Error::invalid(
                    "lower tail bound",
                    format!("must be finite and <= the minimum value {}", first.value),
                ));
            }
            Tail::Power { omega, .. } => check_tail_omega("lower tail", omega)?,
            Tail::Clamp | Tail::Linear(_) => {}
        }
        match upper {
            Tail::Linear(zmax)
            | Tail::Power { bound: zmax, .. }
            | Tail::Hyperbolic { max: zmax, .. }
                if !(zmax.is_finite() && zmax >= last.value) =>
            {
                return Err(Error::invalid(
                    "upper tail bound",
                    format!("must be finite and >= the maximum value {}", last.value),
                ));
            }
            Tail::Power { omega, .. } => check_tail_omega("upper tail", omega)?,
            Tail::Hyperbolic { omega, .. } => {
                if !(omega.is_finite() && omega >= 1.0) {
                    return Err(Error::invalid(
                        "upper tail",
                        format!("a hyperbolic exponent must be finite and >= 1, got {omega}"),
                    ));
                }
                if last.value <= 0.0 {
                    return Err(Error::invalid(
                        "upper tail",
                        format!(
                            "a hyperbolic tail needs a positive largest value, got {}",
                            last.value
                        ),
                    ));
                }
            }
            Tail::Clamp | Tail::Linear(_) => {}
        }
        Ok(Self {
            scores: table.entries.iter().map(|e| e.score).collect(),
            table,
            first,
            last,
            lower,
            upper,
        })
    }

    /// Back-transform one normal score to the original scale.
    #[must_use]
    pub fn apply(&self, score: f64) -> f64 {
        if self.table.arithmetic == NormalArithmetic::Gslib {
            return self.apply_gslib(score);
        }
        let (first, last) = (&self.first, &self.last);
        if score <= first.score {
            return match self.lower {
                // `new` rejects a hyperbolic lower tail.
                Tail::Clamp | Tail::Hyperbolic { .. } => first.value,
                Tail::Linear(zmin) => {
                    (first.value - zmin).mul_add(normal_cdf(score) / first.cdf, zmin)
                }
                Tail::Power { bound, omega } => powint(
                    0.0,
                    first.cdf,
                    bound,
                    first.value,
                    normal_cdf(score),
                    1.0 / omega,
                ),
            };
        }
        if score >= last.score {
            return match self.upper {
                Tail::Clamp => last.value,
                Tail::Linear(zmax) => {
                    let frac = (normal_cdf(score) - last.cdf) / (1.0 - last.cdf);
                    (zmax - last.value).mul_add(frac, last.value)
                }
                Tail::Power { bound, omega } => powint(
                    last.cdf,
                    1.0,
                    last.value,
                    bound,
                    normal_cdf(score),
                    1.0 / omega,
                ),
                Tail::Hyperbolic { omega, max } => {
                    let lambda = last.value.powf(omega) * (1.0 - last.cdf);
                    // 1 − Φ(y) is 0 far out, giving +∞: the cap.
                    (lambda / (1.0 - normal_cdf(score)))
                        .powf(1.0 / omega)
                        .min(max)
                }
            };
        }
        // Interior: linear interpolation in score space between the
        // bracketing table rows, as GSLIB's `backtr` does (F-007).
        let entries = &self.table.entries;
        let above = entries.partition_point(|e| e.score <= score);
        match (
            above.checked_sub(1).and_then(|i| entries.get(i)),
            entries.get(above),
        ) {
            (Some(lo), Some(hi)) => {
                let frac = (score - lo.score) / (hi.score - lo.score);
                (hi.value - lo.value).mul_add(frac, lo.value)
            }
            _ => last.value,
        }
    }

    /// `backtr` itself (`BACKTR.FOR`), for [`NormalArithmetic::Gslib`]:
    /// `gcum` of the score against `gcum` of the end score (the entries'
    /// `cdf`), `powint` for the linear and power tails, and in the interior
    /// `locate` and `powint` between rows `j` and `j + 1`, so a score equal
    /// to row k's interpolates from row k − 1, as GSLIB. The hyperbolic tail
    /// is capped at its bound, as `sgsim` clamps (`SGSIM.FOR` l. 1011–1012);
    /// the other tails stay within theirs.
    fn apply_gslib(&self, score: f64) -> f64 {
        let (first, last) = (&self.first, &self.last);
        if score <= first.score {
            let cdf = gslib_gcum(score);
            return match self.lower {
                // `new` rejects a hyperbolic lower tail.
                Tail::Clamp | Tail::Hyperbolic { .. } => first.value,
                Tail::Linear(zmin) => powint(0.0, first.cdf, zmin, first.value, cdf, 1.0),
                Tail::Power { bound, omega } => {
                    powint(0.0, first.cdf, bound, first.value, cdf, 1.0 / omega)
                }
            };
        }
        if score >= last.score {
            let cdf = gslib_gcum(score);
            return match self.upper {
                Tail::Clamp => last.value,
                Tail::Linear(zmax) => powint(last.cdf, 1.0, last.value, zmax, cdf, 1.0),
                Tail::Power { bound, omega } => {
                    powint(last.cdf, 1.0, last.value, bound, cdf, 1.0 / omega)
                }
                Tail::Hyperbolic { omega, max } => {
                    let lambda = last.value.powf(omega) * (1.0 - last.cdf);
                    (lambda / (1.0 - cdf)).powf(1.0 / omega).min(max)
                }
            };
        }
        // GSLIB's 1-based `j = max(min(nt − 1, j), 1)`, then rows j, j + 1.
        let entries = &self.table.entries;
        let j = locate(&self.scores, score)
            .min(entries.len().saturating_sub(1))
            .max(1);
        match (
            j.checked_sub(1).and_then(|i| entries.get(i)),
            entries.get(j),
        ) {
            (Some(lo), Some(hi)) => powint(lo.score, hi.score, lo.value, hi.value, score, 1.0),
            _ => last.value,
        }
    }
}

/// How [`ScoreTransform::score`] scores a value equal to a run of tied rows
/// (D-092).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TieScore {
    /// Φ⁻¹ of the midpoint of the run's combined cumulative interval: a
    /// score inside the run's range, so the back-transform returns the tied
    /// value.
    #[default]
    Midpoint,
    /// GSLIB's `locate` and `powint` (`SGSIM.FOR` l. 497–503): the run's
    /// first row in the interior, the mean of the first two rows (or the
    /// last two) when the run is at an end of the table. Biased low in
    /// the interior.
    GslibLocate,
}

/// A reference row with a weight of 0 or less (D-092).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnNonPositiveWeight {
    /// Fail, naming the row.
    #[default]
    Error,
    /// GSLIB's behaviour: leave the row out of the table
    /// (`SGSIM.FOR` l. 381–385).
    Drop,
}

/// A value outside the table's range, possible with a reference
/// distribution (D-092).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutsideTable {
    /// Fail, naming the value.
    #[default]
    Error,
    /// GSLIB's behaviour: the score of the nearest end value. GSLIB clamps
    /// to the end scores (`SGSIM.FOR` l. 502–503), but above the table it
    /// takes `vrgtr(nd)`, a datum's index into the table's scores, which
    /// reads the wrong row or past the table (F-045): that defect is not
    /// reproduced.
    NearestEnd,
}

/// The policies of [`ScoreTransform`]. The defaults fail explicitly or fix
/// GSLIB's bias; [`ScorePolicies::gslib`] selects GSLIB's behaviour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScorePolicies {
    /// Values equal to a run of tied rows.
    pub ties: TieScore,
    /// Reference rows with a weight of 0 or less.
    pub weights: OnNonPositiveWeight,
    /// Values outside the table's range.
    pub outside: OutsideTable,
}

impl ScorePolicies {
    /// GSLIB's behaviour for every policy.
    #[must_use]
    pub const fn gslib() -> Self {
        Self {
            ties: TieScore::GslibLocate,
            weights: OnNonPositiveWeight::Drop,
            outside: OutsideTable::NearestEnd,
        }
    }
}

/// A run of tied rows: a distinct value of the table.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Run {
    value: f64,
    /// The run's first row.
    first: usize,
    /// Φ⁻¹ of the midpoint of the run's combined cumulative interval.
    midpoint: f64,
}

/// GSLIB `sgsim`'s normal-score transform (`SGSIM.FOR` l. 320–431, 496–505;
/// `docs/spec/sgsim.md` D-092).
///
/// The table has **one row per reference value** (the data, or a separate
/// reference distribution), sorted by value; row j's score is Φ⁻¹ of the
/// midpoint of its interval of cumulative weight, accumulated as GSLIB
/// does (`cp += w/Σw`, midpoint `(cp + old)/2`). A run of tied values so
/// spans a range of scores that the back-transform maps to the tied value,
/// which keeps the spike in the simulated histogram. Ties keep their input
/// order, or under [`NormalArithmetic::Gslib`] the order GSLIB's `sortem`
/// leaves them in (D-102): it matters only to the scores of tied rows with
/// unequal weights, never to a run's range. Equal values, `−0` and `+0`
/// included, form one run.
///
/// [`ScoreTransform::score`] scores any value in the table's range: a run's
/// value by [`TieScore`], a value between two rows by linear interpolation
/// between them, as GSLIB (the inverse of the back-transform there).
///
/// [`normal_scores`] (GSLIB `nscore`, one row per distinct value) is a
/// different transform and is unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreTransform {
    table: NormalScoreTable,
    runs: Vec<Run>,
    policies: ScorePolicies,
}

/// `(value, weight)` rows by value: a stable sort, so tied rows keep their
/// input order, or under [`NormalArithmetic::Gslib`] GSLIB's `sortem`
/// (`SGSIM.FOR` l. 408), whose order of tied rows is its own (D-102).
fn sorted_rows(mut rows: Vec<(f64, f64)>, arithmetic: NormalArithmetic) -> Result<Vec<(f64, f64)>> {
    match arithmetic {
        NormalArithmetic::Exact => {
            rows.sort_by(|a, b| a.0.total_cmp(&b.0));
            Ok(rows)
        }
        NormalArithmetic::Gslib => {
            let keys: Vec<f64> = rows.iter().map(|r| r.0).collect();
            Ok(gslib_sortem(&keys)?
                .into_iter()
                .filter_map(|i| rows.get(i).copied())
                .collect())
        }
    }
}

impl ScoreTransform {
    /// The transform of the `reference` values with their declustering
    /// `weights` (`None`: every weight 1).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if a value or weight is not finite, a weight
    /// is 0 or less under [`OnNonPositiveWeight::Error`], fewer than two
    /// rows remain (GSLIB stops: "too few data for transformation"), or the
    /// weights are so disparate that two rows' scores coincide;
    /// [`Error::LengthMismatch`] if `weights` has the wrong length.
    pub fn new(
        reference: &[f64],
        weights: Option<&[f64]>,
        policies: ScorePolicies,
    ) -> Result<Self> {
        Self::with_arithmetic(reference, weights, policies, NormalArithmetic::Exact)
    }

    /// [`ScoreTransform::new`] in `arithmetic`: under
    /// [`NormalArithmetic::Gslib`] the rows' and runs' scores are
    /// [`gslib_gauinv`] of their midpoints, and the table's back-transform
    /// is `backtr`'s ([`BackTransform`]), as the exact-stream mode needs
    /// (D-093).
    ///
    /// # Errors
    /// As [`ScoreTransform::new`].
    pub fn with_arithmetic(
        reference: &[f64],
        weights: Option<&[f64]>,
        policies: ScorePolicies,
        arithmetic: NormalArithmetic,
    ) -> Result<Self> {
        if let Some(row) = reference.iter().position(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "reference values",
                format!("row {} is not finite", row + 1),
            ));
        }
        let mut rows: Vec<(f64, f64)> = Vec::with_capacity(reference.len());
        match weights {
            None => rows.extend(reference.iter().map(|&v| (v, 1.0))),
            Some(w) => {
                check_lengths("reference values/weights", reference.len(), w.len())?;
                for (row, (&v, &wt)) in reference.iter().zip(w).enumerate() {
                    if !wt.is_finite() {
                        return Err(Error::invalid(
                            "reference weights",
                            format!("row {} has weight {wt}", row + 1),
                        ));
                    }
                    if wt > 0.0 {
                        rows.push((v, wt));
                    } else if policies.weights == OnNonPositiveWeight::Error {
                        return Err(Error::invalid(
                            "reference weights",
                            format!("row {} has weight {wt}, not positive", row + 1),
                        ));
                    }
                }
            }
        }
        if rows.len() < 2 {
            return Err(Error::invalid(
                "transformation table",
                format!("needs at least 2 rows, has {}", rows.len()),
            ));
        }
        // The total in input order, as GSLIB's `twt` (l. 386), then sorted.
        let total: f64 = rows.iter().map(|r| r.1).sum();
        let rows = sorted_rows(rows, arithmetic)?;
        // Cumulative weight at the top of each row's interval, as GSLIB.
        let mut tops = Vec::with_capacity(rows.len());
        let mut entries = Vec::with_capacity(rows.len());
        let mut cp = 0.0;
        for &(value, weight) in &rows {
            let old = cp;
            cp += weight / total;
            let mid = (cp + old) * 0.5;
            let score = arithmetic.quantile(mid)?;
            tops.push(cp);
            entries.push(Entry {
                value,
                score,
                cdf: arithmetic.cdf(score),
            });
        }
        if entries.windows(2).any(|w| match w {
            [a, b] => a.score >= b.score,
            _ => false,
        }) {
            return Err(Error::invalid(
                "reference weights",
                "so disparate that two rows share a score",
            ));
        }
        let mut runs = Vec::new();
        let mut first = 0;
        #[expect(
            clippy::float_cmp,
            reason = "a run is a set of equal values, -0 and +0 included"
        )]
        for group in entries.chunk_by(|a, b| a.value == b.value) {
            let last = first + group.len() - 1;
            let bottom = first
                .checked_sub(1)
                .and_then(|i| tops.get(i))
                .copied()
                .unwrap_or(0.0);
            let top = tops.get(last).copied().unwrap_or(1.0);
            if let Some(e) = group.first() {
                runs.push(Run {
                    value: e.value,
                    first,
                    midpoint: arithmetic.quantile((top + bottom) * 0.5)?,
                });
            }
            first = last + 1;
        }
        Ok(Self {
            table: NormalScoreTable {
                entries,
                arithmetic,
            },
            runs,
            policies,
        })
    }

    /// The table, one row per reference value, for the back-transform
    /// ([`BackTransform::new`]).
    #[must_use]
    pub const fn table(&self) -> &NormalScoreTable {
        &self.table
    }

    /// The policies.
    #[must_use]
    pub const fn policies(&self) -> ScorePolicies {
        self.policies
    }

    /// The normal score of `value` (a datum, or a local mean in the data's
    /// units, D-088).
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if `value` is not finite, or lies outside the
    /// table's range under [`OutsideTable::Error`].
    pub fn score(&self, value: f64) -> Result<f64> {
        let (Some(low), Some(high)) = (self.runs.first(), self.runs.last()) else {
            return Err(Error::invalid("transformation table", "is empty"));
        };
        if !value.is_finite() {
            return Err(Error::invalid(
                "value to transform",
                format!("{value} is not finite"),
            ));
        }
        let inside = if value < low.value {
            low.value
        } else if value > high.value {
            high.value
        } else {
            value
        };
        if inside.total_cmp(&value).is_ne() && self.policies.outside == OutsideTable::Error {
            return Err(Error::invalid(
                "value to transform",
                format!(
                    "{value} is outside the transformation table's range [{}, {}]",
                    low.value, high.value
                ),
            ));
        }
        Ok(match self.policies.ties {
            TieScore::Midpoint => self.midpoint_score(inside),
            TieScore::GslibLocate => self.gslib_score(inside),
        })
    }

    /// A run's midpoint score, or the interpolation between the rows on
    /// either side of `value` (within the table's range).
    fn midpoint_score(&self, value: f64) -> f64 {
        let entries = &self.table.entries;
        let at = self.runs.partition_point(|r| r.value < value);
        match self.runs.get(at) {
            #[expect(
                clippy::float_cmp,
                reason = "a run's value is equal to it, -0 and +0 included"
            )]
            Some(run) if run.value == value => run.midpoint,
            Some(run) => match (
                run.first.checked_sub(1).and_then(|i| entries.get(i)),
                entries.get(run.first),
            ) {
                (Some(lo), Some(hi)) => powint(lo.value, hi.value, lo.score, hi.score, value, 1.0),
                _ => run.midpoint,
            },
            None => self.runs.last().map_or(0.0, |r| r.midpoint),
        }
    }

    /// GSLIB's score: `locate` and `powint` (`SGSIM.FOR` l. 497–501), for a
    /// value within the table's range. GSLIB's clamp to the end scores
    /// (l. 502–503) matters only outside the range, which
    /// [`ScoreTransform::score`] maps to the nearest end value first: the
    /// result GSLIB's clamp gives, without its `vrgtr(nd)` defect.
    fn gslib_score(&self, value: f64) -> f64 {
        let entries = &self.table.entries;
        let values: Vec<f64> = entries.iter().map(|e| e.value).collect();
        // GSLIB's 1-based `j = min(max(1, j), ntr − 1)`, then rows j, j+1.
        let j = locate(&values, value)
            .max(1)
            .min(entries.len().saturating_sub(1));
        match (
            j.checked_sub(1).and_then(|i| entries.get(i)),
            entries.get(j),
        ) {
            (Some(lo), Some(hi)) => powint(lo.value, hi.value, lo.score, hi.score, value, 1.0),
            _ => 0.0,
        }
    }
}

/// The measured bound on `|gslib_gauinv(p) − Φ⁻¹(p)|` for
/// `1e-10 ≤ p ≤ 1 − 1e-10`: the worst error is 1.501e-8, near p = 0.033
/// (F-007, D-016; pinned by a test).
pub const GSLIB_GAUINV_MAX_ERROR: f64 = 2e-8;

/// GSLIB's `gauinv`, reproduced exactly (`vendor/gslib-2.0/src/GSLIB/GAUINV.FOR`;
/// `docs/spec/rng.md` RN6).
///
/// A rational approximation to Φ⁻¹ (Kennedy & Gentle 1980, as its comment
/// cites), within [`GSLIB_GAUINV_MAX_ERROR`] of
/// [`standard_normal_quantile`]. It exists for exact-stream parity, where
/// GSLIB's deviates must be reproduced bit for bit; use
/// [`standard_normal_quantile`] otherwise.
///
/// **GSLIB's contract, kept as is:** below `1e-10` it returns `−1e10`, above
/// `1 − 1e-10` it returns `1e10`, and exactly at 0.5 it returns 0. The
/// arithmetic follows the Fortran's evaluation order without fused
/// multiply-adds, as the reference build is compiled
/// (`-ffp-contract=off`).
#[must_use]
#[expect(
    clippy::suboptimal_flops,
    reason = "reproduce GSLIB's unfused arithmetic bit for bit"
)]
pub fn gslib_gauinv(p: f64) -> f64 {
    const LIM: f64 = 1.0e-10;
    let (p0, p1, p2, p3, p4) = (
        -0.322_232_431_088,
        -1.0,
        -0.342_242_088_547,
        -0.020_423_121_024_5,
        -0.000_045_364_221_014_8,
    );
    let (q0, q1, q2, q3, q4) = (
        0.099_348_462_606_0,
        0.588_581_570_495,
        0.531_103_462_366,
        0.103_537_752_850,
        0.003_856_070_063_4,
    );
    if p < LIM {
        return -1.0e10;
    }
    if p > 1.0 - LIM {
        return 1.0e10;
    }
    let pp = if p > 0.5 { 1.0 - p } else { p };
    if p.to_bits() == 0.5_f64.to_bits() {
        return 0.0;
    }
    let y = (1.0 / (pp * pp)).ln().sqrt();
    let xp = y
        + ((((y * p4 + p3) * y + p2) * y + p1) * y + p0)
            / ((((y * q4 + q3) * y + q2) * y + q1) * y + q0);
    // GSLIB: `if(real(p).eq.real(pp)) xp = -xp`.
    if p.to_bits() == pp.to_bits() { -xp } else { xp }
}

/// The measured bound on `|gslib_gcum(x) − Φ(x)|` for all x: the worst
/// error is 7.458e-8, near x = 0.717 (F-007; pinned by a test).
pub const GSLIB_GCUM_MAX_ERROR: f64 = 7.5e-8;

/// GSLIB's `gcum`, reproduced exactly (`vendor/gslib-2.0/src/GSLIB/GCUM.FOR`;
/// D-093).
///
/// A polynomial approximation to Φ, within [`GSLIB_GCUM_MAX_ERROR`] of
/// [`standard_normal_cdf`]. It exists for `sgsim`'s exact-stream mode, whose
/// back-transform must use GSLIB's probabilities; use
/// [`standard_normal_cdf`] otherwise.
///
/// **GSLIB's contract, kept as is:** for `|x| > 6` it returns exactly 0 or
/// exactly 1. The arithmetic follows the Fortran's evaluation order without
/// fused multiply-adds, as [`gslib_gauinv`].
#[must_use]
#[expect(
    clippy::suboptimal_flops,
    reason = "reproduce GSLIB's unfused arithmetic bit for bit"
)]
pub fn gslib_gcum(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.231_641_9 * z);
    let poly = t
        * (0.319_381_53
            + t * (-0.356_563_782
                + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    // "6 standard deviations out gets treated as infinity".
    let e2 = if z <= 6.0 {
        (-(z * z) / 2.0).exp() * 0.398_942_280_3
    } else {
        0.0
    };
    let g = 1.0 - e2 * poly;
    if x >= 0.0 { g } else { 1.0 - g }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    const EPS: f64 = 1e-12;

    #[test]
    fn quantile_and_cdf_are_inverse() {
        assert_abs_diff_eq!(normal_quantile(0.5), 0.0, epsilon = EPS);
        // Standard values to 16 digits; they agree within 4.4e-16 with
        // Python's statistics.NormalDist (CPython 3.13), an independent
        // implementation (F-007).
        assert_abs_diff_eq!(
            normal_quantile(0.975),
            1.959_963_984_540_054,
            epsilon = 1e-15
        );
        assert_abs_diff_eq!(
            normal_quantile(0.1),
            -1.281_551_565_544_600_4,
            epsilon = 1e-15
        );
        assert_abs_diff_eq!(
            normal_quantile(1e-10),
            -6.361_340_902_404_056,
            epsilon = 1e-14
        );
        assert_abs_diff_eq!(normal_cdf(-1.281_551_565_544_600_4), 0.1, epsilon = 1e-16);
        assert_abs_diff_eq!(normal_cdf(normal_quantile(0.1)), 0.1, epsilon = 1e-16);
    }

    #[test]
    fn public_quantile_rejects_out_of_range() {
        assert!(standard_normal_quantile(0.0).is_err(), "p = 0");
        assert!(standard_normal_quantile(1.0).is_err(), "p = 1");
        assert!(standard_normal_quantile(f64::NAN).is_err(), "NaN");
        assert_abs_diff_eq!(standard_normal_quantile(0.5).unwrap(), 0.0, epsilon = EPS);
        assert_abs_diff_eq!(standard_normal_cdf(0.0), 0.5, epsilon = EPS);
    }

    #[test]
    fn scores_are_symmetric_and_centered() {
        let out = normal_scores(&[3.0, 1.0, 2.0], None).unwrap();
        assert_abs_diff_eq!(out.scores[2], 0.0, epsilon = EPS);
        assert_abs_diff_eq!(out.scores[0], -out.scores[1], epsilon = EPS);
        assert_abs_diff_eq!(out.scores[0], normal_quantile(5.0 / 6.0), epsilon = EPS);
    }

    #[test]
    fn ties_share_a_score() {
        let out = normal_scores(&[1.0, 2.0, 2.0, 3.0], None).unwrap();
        assert_abs_diff_eq!(out.scores[1], out.scores[2]);
        assert_abs_diff_eq!(out.scores[1], 0.0, epsilon = EPS);
        assert_eq!(out.table.pairs().count(), 3);
    }

    #[test]
    fn weights_shift_quantiles() {
        // Weight 3 on the low value: its interval is [0, 0.75], midpoint 0.375.
        let out = normal_scores(&[1.0, 2.0], Some(&[3.0, 1.0])).unwrap();
        assert_abs_diff_eq!(out.scores[0], normal_quantile(0.375), epsilon = EPS);
        assert_abs_diff_eq!(out.scores[1], normal_quantile(0.875), epsilon = EPS);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(normal_scores(&[], None).is_err(), "empty");
        assert!(normal_scores(&[1.0, f64::NAN], None).is_err(), "NaN");
        assert!(
            normal_scores(&[1.0, 2.0], Some(&[1.0, 0.0])).is_err(),
            "zero weight"
        );
        assert!(normal_scores(&[1.0, 2.0], Some(&[1.0])).is_err(), "length");
    }

    #[test]
    fn back_transform_interior_and_clamped_tails() {
        let table =
            NormalScoreTable::from_pairs(&[(10.0, -1.0), (20.0, 0.0), (30.0, 1.0)]).unwrap();
        let bt = BackTransform::new(table, Tail::Clamp, Tail::Clamp).unwrap();
        assert_abs_diff_eq!(bt.apply(0.0), 20.0);
        assert_abs_diff_eq!(bt.apply(0.5), 25.0, epsilon = EPS);
        assert_abs_diff_eq!(bt.apply(-5.0), 10.0);
        assert_abs_diff_eq!(bt.apply(5.0), 30.0);
    }

    #[test]
    fn linear_tails_reach_bounds_at_extreme_probabilities() {
        let table = NormalScoreTable::from_pairs(&[(10.0, -1.0), (30.0, 1.0)]).unwrap();
        let bt = BackTransform::new(table, Tail::Linear(0.0), Tail::Linear(50.0)).unwrap();
        assert_abs_diff_eq!(bt.apply(-40.0), 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(bt.apply(40.0), 50.0, epsilon = 1e-9);
        assert_abs_diff_eq!(bt.apply(-1.0), 10.0, epsilon = EPS);
        let lower_mid = bt.apply(-1.5);
        assert!(lower_mid > 0.0 && lower_mid < 10.0, "{lower_mid}");
    }

    #[test]
    fn tail_bounds_must_lie_outside_data() {
        let table = NormalScoreTable::from_pairs(&[(10.0, -1.0), (30.0, 1.0)]).unwrap();
        assert!(
            BackTransform::new(table.clone(), Tail::Linear(15.0), Tail::Clamp).is_err(),
            "zmin inside"
        );
        assert!(
            BackTransform::new(table, Tail::Clamp, Tail::Linear(20.0)).is_err(),
            "zmax inside"
        );
    }

    #[test]
    fn table_values_may_repeat_but_not_decrease() {
        // D-092: a run of tied rows is allowed, as GSLIB's `backtr` reads
        // it; decreasing values and non-increasing scores are not.
        let tied = NormalScoreTable::from_pairs(&[(1.0, -1.0), (2.0, 0.0), (2.0, 0.5), (3.0, 1.0)])
            .unwrap();
        let bt = BackTransform::new(tied, Tail::Clamp, Tail::Clamp).unwrap();
        for y in [0.0, 0.1, 0.25, 0.4999, 0.5] {
            assert_eq!(
                bt.apply(y).to_bits(),
                2.0_f64.to_bits(),
                "score {y} in the run"
            );
        }
        assert!(
            NormalScoreTable::from_pairs(&[(2.0, 0.0), (1.0, 1.0)]).is_err(),
            "decreasing value"
        );
        assert!(
            NormalScoreTable::from_pairs(&[(1.0, 0.0), (2.0, 0.0)]).is_err(),
            "repeated score"
        );
        assert!(
            NormalScoreTable::from_pairs(&[(1.0, 1.0), (2.0, 0.0)]).is_err(),
            "decreasing score"
        );
    }

    proptest! {
        #[test]
        fn back_transform_inverts_scores(values in prop::collection::vec(-1e3..1e3_f64, 1..60)) {
            let out = normal_scores(&values, None).unwrap();
            let bt = BackTransform::new(out.table, Tail::Clamp, Tail::Clamp).unwrap();
            for (&v, &y) in values.iter().zip(&out.scores) {
                prop_assert!((bt.apply(y) - v).abs() <= 1e-9 * v.abs().max(1.0));
            }
        }

        #[test]
        fn scores_preserve_order(values in prop::collection::vec(-1e3..1e3_f64, 2..60)) {
            let out = normal_scores(&values, None).unwrap();
            for (i, (&a, &ya)) in values.iter().zip(&out.scores).enumerate() {
                for (&b, &yb) in values.iter().zip(&out.scores).skip(i + 1) {
                    prop_assert_eq!(a.total_cmp(&b), ya.total_cmp(&yb));
                }
            }
        }
    }

    /// Probabilities on a log grid from 1e-10 to 0.5 plus a linear grid,
    /// mirrored above 0.5.
    fn probabilities() -> Vec<f64> {
        let log = (0..=20_000).map(|k| 10_f64.powf(-10.0 + 10.0 * f64::from(k) / 20_000.0));
        let lin = (1..100_000).map(|k| f64::from(k) / 200_000.0);
        let lower: Vec<f64> = log
            .chain(lin)
            .filter(|&p| (1e-10..=0.5).contains(&p))
            .collect();
        let upper: Vec<f64> = lower.iter().map(|p| 1.0 - p).collect();
        lower.into_iter().chain(upper).collect()
    }

    #[test]
    fn gslib_gauinv_error_bound() {
        // RN6: the bound D-016 measured, pinned in both directions.
        let worst = probabilities()
            .into_iter()
            .map(|p| (gslib_gauinv(p) - standard_normal_quantile(p).unwrap()).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= GSLIB_GAUINV_MAX_ERROR,
            "error {worst:e} exceeds the bound"
        );
        assert!(
            worst > GSLIB_GAUINV_MAX_ERROR / 2.0,
            "bound is loose: {worst:e}"
        );
    }

    #[test]
    fn gslib_gauinv_keeps_gslibs_contract() {
        assert_eq!(gslib_gauinv(0.5).to_bits(), 0.0_f64.to_bits());
        assert_eq!(gslib_gauinv(0.0).to_bits(), (-1.0e10_f64).to_bits());
        assert_eq!(gslib_gauinv(1.0 - 1e-11).to_bits(), 1.0e10_f64.to_bits());
        assert!((gslib_gauinv(0.3) + gslib_gauinv(0.7)).abs() < 1e-15, "odd");
        assert!(gslib_gauinv(0.25) < 0.0 && gslib_gauinv(0.75) > 0.0);
    }

    #[test]
    fn gslib_gcum_error_bound() {
        // F-007: the bound D-016 measured, pinned in both directions.
        let worst = (0..=400_000)
            .map(|k| -8.0 + 16.0 * f64::from(k) / 400_000.0)
            .map(|x| (gslib_gcum(x) - standard_normal_cdf(x)).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= GSLIB_GCUM_MAX_ERROR,
            "error {worst:e} exceeds the bound"
        );
        assert!(
            worst > GSLIB_GCUM_MAX_ERROR / 2.0,
            "bound is loose: {worst:e}"
        );
    }

    #[test]
    fn gslib_gcum_keeps_gslibs_contract() {
        assert!(
            (gslib_gcum(1.3) + gslib_gcum(-1.3) - 1.0).abs() < 1e-15,
            "symmetric"
        );
        assert_eq!(gslib_gcum(6.5).to_bits(), 1.0_f64.to_bits(), "1 past 6");
        assert_eq!(gslib_gcum(-6.5).to_bits(), 0.0_f64.to_bits(), "0 past -6");
    }

    // --- sgsim's transform (D-092; docs/spec/sgsim.md SG24-SG28) --------

    fn q(p: f64) -> f64 {
        standard_normal_quantile(p).unwrap()
    }

    fn rows(t: &ScoreTransform) -> Vec<(f64, f64)> {
        t.table().pairs().collect()
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn one_row_per_reference_value() {
        // SG24: sorted 1 (w 2), 1.5 (0.5), 3 (1), 4 (1), 9 (0.5); total 5, so
        // the intervals end at 0.4, 0.5, 0.7, 0.9, 1 and their midpoints are
        // 0.2, 0.45, 0.6, 0.8, 0.95.
        let values = [3.0, 1.0, 4.0, 1.5, 9.0];
        let weights = [1.0, 2.0, 1.0, 0.5, 0.5];
        let t = ScoreTransform::new(&values, Some(&weights), ScorePolicies::default()).unwrap();
        let expected: [(f64, f64); 5] =
            [(1.0, 0.2), (1.5, 0.45), (3.0, 0.6), (4.0, 0.8), (9.0, 0.95)];
        let table = rows(&t);
        assert_eq!(table.len(), 5);
        for ((value, score), (v, p)) in table.iter().zip(expected) {
            assert_eq!(value.to_bits(), v.to_bits());
            assert!(close(*score, q(p), 1e-15), "{v}: {score} vs {}", q(p));
            // An untied datum's score is its row's.
            assert!(close(t.score(v).unwrap(), *score, 1e-15), "datum {v}");
        }
    }

    #[test]
    fn non_positive_weights_and_small_tables() {
        // SG24 and SG28: a weight <= 0 fails, or (GSLIB) drops its row; the
        // datum can still be scored in the table without it.
        let values = [3.0, 1.0, 4.0, 1.5, 9.0];
        let zero = [1.0, 2.0, 0.0, 0.5, 0.5];
        let err = ScoreTransform::new(&values, Some(&zero), ScorePolicies::default()).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("row 3"),
            "{err}"
        );
        let drop = ScorePolicies {
            weights: OnNonPositiveWeight::Drop,
            ..ScorePolicies::default()
        };
        let t = ScoreTransform::new(&values, Some(&zero), drop).unwrap();
        assert_eq!(
            rows(&t).iter().map(|r| r.0).collect::<Vec<_>>(),
            [1.0, 1.5, 3.0, 9.0]
        );
        let (s3, s9) = (rows(&t)[2].1, rows(&t)[3].1);
        let expected = (s9 - s3).mul_add(1.0 / 6.0, s3);
        assert!(
            close(t.score(4.0).unwrap(), expected, 1e-15),
            "interpolated"
        );

        let none = ScorePolicies::default();
        assert!(
            ScoreTransform::new(&[], None, none).is_err(),
            "no reference"
        );
        assert!(ScoreTransform::new(&[1.0], None, none).is_err(), "one row");
        assert!(
            ScoreTransform::new(&[1.0, 0.0], Some(&[1.0, -1.0]), drop).is_err(),
            "one left"
        );
        assert!(
            ScoreTransform::new(&[1.0, f64::NAN], None, none).is_err(),
            "NaN value"
        );
        assert!(
            ScoreTransform::new(&[1.0, 2.0], Some(&[1.0, f64::INFINITY]), drop).is_err(),
            "inf weight"
        );
        assert!(
            ScoreTransform::new(&[1.0, 2.0], Some(&[1.0]), none).is_err(),
            "length"
        );
    }

    /// 10 unit-weight data: runs 1 (rows 0-1, at the bottom), 2 (rows 2-4,
    /// interior) and 9 (rows 8-9, at the top); the intervals end at 0.1,
    /// 0.2, ..., 1.
    const TIED: [f64; 10] = [5.0, 2.0, 2.0, 2.0, 7.0, 9.0, 9.0, 1.0, 1.0, 4.0];

    #[test]
    fn tied_runs_take_their_midpoint() {
        // SG25: the run's combined interval: 1 in [0, 0.2], 2 in [0.2, 0.5],
        // 9 in [0.8, 1].
        let t = ScoreTransform::new(&TIED, None, ScorePolicies::default()).unwrap();
        let table = rows(&t);
        for (value, p, first, last) in [(1.0, 0.1, 0, 1), (2.0, 0.35, 2, 4), (9.0, 0.9, 8, 9)] {
            let score = t.score(value).unwrap();
            assert!(close(score, q(p), 1e-15), "{value}: {score} vs {}", q(p));
            assert!(
                score > table[first].1 && score < table[last].1,
                "{value} inside its run"
            );
        }
    }

    #[test]
    fn gslib_scores_ties_at_the_first_row_or_the_end_pair() {
        // SG25, legacy: locate/powint give the run's first row in the
        // interior and the mean of two rows at each end.
        let gslib = ScorePolicies {
            ties: TieScore::GslibLocate,
            ..ScorePolicies::default()
        };
        let t = ScoreTransform::new(&TIED, None, gslib).unwrap();
        let s: Vec<f64> = rows(&t).iter().map(|r| r.1).collect();
        assert!(
            close(t.score(2.0).unwrap(), s[2], 1e-15),
            "interior: first row"
        );
        assert!(
            close(t.score(1.0).unwrap(), f64::midpoint(s[0], s[1]), 1e-15),
            "bottom pair"
        );
        assert!(
            close(t.score(9.0).unwrap(), f64::midpoint(s[8], s[9]), 1e-15),
            "top pair"
        );
        assert!(close(t.score(4.0).unwrap(), s[5], 1e-15), "untied: its row");
        // The bias the midpoint fixes: GSLIB's score sits at the run's bottom.
        let midpoint = ScoreTransform::new(&TIED, None, ScorePolicies::default()).unwrap();
        assert!(t.score(2.0).unwrap() < midpoint.score(2.0).unwrap());
    }

    #[test]
    fn every_datum_round_trips() {
        // SG25: the back-transform of any datum's score is the datum, exactly
        // with clamped tails under the midpoint rule (GSLIB's `powint` lands
        // within an ulp or so of a row's score: within rounding); and every
        // score in a run's range gives the tied value.
        for policies in [ScorePolicies::default(), ScorePolicies::gslib()] {
            let t = ScoreTransform::new(&TIED, None, policies).unwrap();
            let back = BackTransform::new(t.table().clone(), Tail::Clamp, Tail::Clamp).unwrap();
            for v in TIED {
                let round_trip = back.apply(t.score(v).unwrap());
                if policies.ties == TieScore::Midpoint {
                    assert_eq!(round_trip.to_bits(), v.to_bits(), "{v}");
                } else {
                    assert!(
                        (round_trip - v).abs() <= 1e-9 * v.abs().max(1.0),
                        "{v}: {round_trip}"
                    );
                }
            }
            let s: Vec<f64> = rows(&t).iter().map(|r| r.1).collect();
            for k in 0..=10 {
                let y = (s[4] - s[2]).mul_add(f64::from(k) / 10.0, s[2]);
                assert_eq!(back.apply(y).to_bits(), 2.0_f64.to_bits(), "score {y}");
            }
        }
    }

    #[test]
    fn values_outside_the_table() {
        // SG26: an error naming the value, or (GSLIB) the nearest end's
        // score.
        let reference = [1.0, 2.0, 3.0, 4.0, 5.0];
        let strict = ScoreTransform::new(&reference, None, ScorePolicies::default()).unwrap();
        for v in [0.5, 5.5] {
            let err = strict.score(v).unwrap_err();
            assert!(err.to_string().contains(&v.to_string()), "{err}");
        }
        assert!(strict.score(f64::NAN).is_err(), "NaN");
        let near = ScorePolicies {
            outside: OutsideTable::NearestEnd,
            ..ScorePolicies::default()
        };
        let nearest = ScoreTransform::new(&reference, None, near).unwrap();
        let bits = |t: &ScoreTransform, v: f64| t.score(v).unwrap().to_bits();
        assert_eq!(bits(&nearest, -10.0), bits(&nearest, 1.0));
        assert_eq!(bits(&nearest, 10.0), bits(&nearest, 5.0));
        // GSLIB's own arithmetic past tied ends: the mean of the end pair,
        // which is GSLIB's score of the end value itself.
        let tied_ends =
            ScoreTransform::new(&[1.0, 1.0, 2.0, 3.0, 3.0], None, ScorePolicies::gslib()).unwrap();
        let tied: Vec<f64> = rows(&tied_ends).iter().map(|r| r.1).collect();
        let below = tied_ends.score(0.5).unwrap();
        assert!(
            close(below, f64::midpoint(tied[0], tied[1]), 1e-15),
            "below"
        );
        let above = tied_ends.score(3.5).unwrap();
        assert!(
            close(above, f64::midpoint(tied[3], tied[4]), 1e-15),
            "above"
        );
        // And past an untied end: the end row's score (not `vrgtr(nd)`).
        let gslib = ScoreTransform::new(&reference, None, ScorePolicies::gslib()).unwrap();
        let ends: Vec<f64> = rows(&gslib).iter().map(|r| r.1).collect();
        assert_eq!(bits(&gslib, 0.0), ends[0].to_bits(), "below");
        assert_eq!(bits(&gslib, 9.0), ends[4].to_bits(), "above");
    }

    #[test]
    fn values_between_rows_interpolate() {
        // A reference distribution with data between its rows: linear in
        // score between the neighbouring rows, as GSLIB, in both modes.
        for policies in [ScorePolicies::default(), ScorePolicies::gslib()] {
            let t = ScoreTransform::new(&[1.0, 3.0], None, policies).unwrap();
            // Rows at Φ⁻¹(0.25) and Φ⁻¹(0.75): their mean is 0.
            assert!(t.score(2.0).unwrap().abs() < 1e-15, "{policies:?}");
        }
    }

    /// A table with z₁ = 1 at score −1, z₃ = 4 at score 1.
    fn tails_table() -> NormalScoreTable {
        NormalScoreTable::from_pairs(&[(1.0, -1.0), (2.0, 0.0), (4.0, 1.0)]).unwrap()
    }

    #[test]
    fn power_and_hyperbolic_tails_follow_backtr() {
        // SG27: BACKTR.FOR's formulas with the exact Φ, at three scores each.
        let phi = standard_normal_cdf;
        let (p1, pn) = (phi(-1.0), phi(1.0));
        let lower = Tail::Power {
            bound: 0.0,
            omega: 2.0,
        };
        let upper = Tail::Power {
            bound: 10.0,
            omega: 0.5,
        };
        let power = BackTransform::new(tails_table(), lower, upper).unwrap();
        for y in [-1.5, -2.0, -3.0] {
            // zmin + (z₁ − zmin)·(p/p₁)^(1/ω), zmin = 0, z₁ = 1, ω = 2.
            let expected = (phi(y) / p1).sqrt();
            assert!(close(power.apply(y), expected, 1e-14), "lower power at {y}");
        }
        for y in [1.5, 2.0, 3.0] {
            // zₙ + (zmax − zₙ)·((p − pₙ)/(1 − pₙ))^(1/ω), ω = 0.5.
            let expected = 6.0f64.mul_add(((phi(y) - pn) / (1.0 - pn)).powi(2), 4.0);
            assert!(close(power.apply(y), expected, 1e-13), "upper power at {y}");
        }
        assert!(close(power.apply(-1.0), 1.0, 1e-15), "continuous below");
        assert!(close(power.apply(1.0), 4.0, 1e-15), "continuous above");

        let hyperbolic = Tail::Hyperbolic {
            omega: 1.5,
            max: 100.0,
        };
        let capped = BackTransform::new(tails_table(), Tail::Clamp, hyperbolic).unwrap();
        let lambda = 4.0f64.powf(1.5) * (1.0 - pn);
        for y in [1.5, 2.0, 3.0] {
            let expected = (lambda / (1.0 - phi(y))).powf(1.0 / 1.5);
            assert!(
                close(capped.apply(y), expected, 1e-12 * expected),
                "hyperbolic at {y}"
            );
            assert!(expected < 100.0, "below the cap");
        }
        assert!(close(capped.apply(1.0), 4.0, 1e-14), "continuous");
        // GSLIB clamps to zmax: far out, and where 1 − Φ(y) is 0.
        assert_eq!(capped.apply(6.0).to_bits(), 100.0_f64.to_bits(), "capped");
        assert_eq!(
            capped.apply(40.0).to_bits(),
            100.0_f64.to_bits(),
            "capped at infinity"
        );
    }

    #[test]
    fn tail_parameters_are_checked() {
        // SG27: bounds inside the table, exponents, the hyperbolic tail's
        // limits.
        let new = |lower, upper| BackTransform::new(tails_table(), lower, upper);
        let power = |bound, omega| Tail::Power { bound, omega };
        assert!(
            new(power(1.5, 2.0), Tail::Clamp).is_err(),
            "zmin above the minimum"
        );
        assert!(
            new(Tail::Clamp, power(3.0, 2.0)).is_err(),
            "zmax below the maximum"
        );
        for omega in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                new(power(0.0, omega), Tail::Clamp).is_err(),
                "lower ω {omega}"
            );
            assert!(
                new(Tail::Clamp, power(9.0, omega)).is_err(),
                "upper ω {omega}"
            );
        }
        let hyperbolic = |omega, max| Tail::Hyperbolic { omega, max };
        assert!(
            new(hyperbolic(2.0, 9.0), Tail::Clamp).is_err(),
            "lower hyperbolic"
        );
        assert!(new(Tail::Clamp, hyperbolic(0.9, 9.0)).is_err(), "ω < 1");
        assert!(
            new(Tail::Clamp, hyperbolic(1.0, 3.0)).is_err(),
            "cap below the maximum"
        );
        assert!(new(Tail::Clamp, hyperbolic(1.0, 9.0)).is_ok(), "ω = 1");
        // Regression: an end score with probability 0 or 1 made the linear
        // tail 0/0 (NaN) and the hyperbolic tail 0.
        let extreme = || NormalScoreTable::from_pairs(&[(1.0, -40.0), (4.0, 9.0)]).unwrap();
        let extreme_new = |lower, upper| BackTransform::new(extreme(), lower, upper);
        assert!(
            extreme_new(Tail::Linear(0.0), Tail::Clamp).is_err(),
            "Φ(-40) = 0"
        );
        assert!(
            extreme_new(power(0.0, 2.0), Tail::Clamp).is_err(),
            "Φ(-40) = 0, power"
        );
        assert!(
            extreme_new(Tail::Clamp, Tail::Linear(9.0)).is_err(),
            "Φ(9) = 1"
        );
        assert!(
            extreme_new(Tail::Clamp, power(9.0, 2.0)).is_err(),
            "Φ(9) = 1, power"
        );
        assert!(
            extreme_new(Tail::Clamp, hyperbolic(1.5, 9.0)).is_err(),
            "Φ(9) = 1, hyperbolic"
        );
        assert!(
            extreme_new(Tail::Clamp, Tail::Clamp).is_ok(),
            "clamped tails need no probability"
        );
        let negative = NormalScoreTable::from_pairs(&[(-3.0, -1.0), (-1.0, 1.0)]).unwrap();
        assert!(
            BackTransform::new(negative, Tail::Clamp, hyperbolic(1.5, 9.0)).is_err(),
            "largest value not positive"
        );
    }

    proptest! {
        #[test]
        fn tied_scores_round_trip_and_keep_order(
            data in prop::collection::vec((0..12_u8, 0.1..5.0_f64), 2..80),
            gslib in any::<bool>(),
        ) {
            // Values from 12 levels force ties; random weights.
            let values: Vec<f64> = data.iter().map(|d| f64::from(d.0) * 0.5).collect();
            let weights: Vec<f64> = data.iter().map(|d| d.1).collect();
            let policies = if gslib { ScorePolicies::gslib() } else { ScorePolicies::default() };
            let Ok(t) = ScoreTransform::new(&values, Some(&weights), policies) else {
                // Only one distinct row is impossible here (2+ rows, positive weights).
                return Err(TestCaseError::fail("table"));
            };
            let back = BackTransform::new(t.table().clone(), Tail::Clamp, Tail::Clamp).unwrap();
            for &v in &values {
                let round_trip = back.apply(t.score(v).unwrap());
                if gslib {
                    // GSLIB's `powint` lands within an ulp or so of a row's
                    // score, so its round trip holds within rounding.
                    prop_assert!((round_trip - v).abs() <= 1e-9 * v.abs().max(1.0), "{v}: {round_trip}");
                } else {
                    prop_assert_eq!(round_trip.to_bits(), v.to_bits());
                }
            }
            let mut levels = values;
            levels.sort_by(f64::total_cmp);
            levels.dedup();
            for w in levels.windows(2) {
                prop_assert!(t.score(w[0]).unwrap() < t.score(w[1]).unwrap(), "{:?}", w);
            }
        }
    }

    #[test]
    fn gslib_arithmetic_quantile_takes_the_closed_interval() {
        // D-100: GSLIB's gauinv at the ends, an error outside [0, 1].
        let g = NormalArithmetic::Gslib;
        assert_eq!(g.quantile(0.0).unwrap().to_bits(), (-1.0e10_f64).to_bits());
        assert_eq!(g.quantile(1.0).unwrap().to_bits(), 1.0e10_f64.to_bits());
        assert_eq!(
            g.quantile(0.3).unwrap().to_bits(),
            gslib_gauinv(0.3).to_bits()
        );
        for bad in [f64::NAN, -0.1, 1.5, f64::INFINITY] {
            assert!(g.quantile(bad).is_err(), "{bad}");
        }
        assert!(NormalArithmetic::Exact.quantile(0.0).is_err());
        assert_eq!(g.cdf(0.7).to_bits(), gslib_gcum(0.7).to_bits());
    }

    #[test]
    fn gslib_table_totals_in_input_order_and_scores_with_gauinv() {
        // D-100: GSLIB's `twt` sums the weights in file order (`SGSIM.FOR`
        // l. 386), then `cp = cp + w/twt`, `gauinv((cp + oldcp)·0.5)` in
        // sorted order (l. 420–429). Here the two orders' totals differ.
        let (values, weights): ([f64; 3], [f64; 3]) = ([3.0, 2.0, 1.0], [0.1, 0.2, 0.3]);
        let input_total = weights[0] + weights[1] + weights[2];
        let sorted_total = weights[2] + weights[1] + weights[0];
        assert_ne!(input_total.to_bits(), sorted_total.to_bits());
        let expected = |total: f64| {
            let mut cp = 0.0;
            [(1.0, 0.3), (2.0, 0.2), (3.0, 0.1)].map(|(v, w): (f64, f64)| {
                let old = cp;
                cp += w / total;
                (v, gslib_gauinv((cp + old) * 0.5))
            })
        };
        let t = ScoreTransform::with_arithmetic(
            &values,
            Some(&weights),
            ScorePolicies::gslib(),
            NormalArithmetic::Gslib,
        )
        .unwrap();
        assert_eq!(t.table().arithmetic(), NormalArithmetic::Gslib);
        let bits = |rows: &[(f64, f64)]| -> Vec<(u64, u64)> {
            rows.iter()
                .map(|r| (r.0.to_bits(), r.1.to_bits()))
                .collect()
        };
        assert_eq!(bits(&rows(&t)), bits(&expected(input_total)));
        assert_ne!(bits(&expected(input_total)), bits(&expected(sorted_total)));
        // The default arithmetic also totals in input order, with Φ⁻¹.
        let exact = ScoreTransform::new(&values, Some(&weights), ScorePolicies::default()).unwrap();
        assert_eq!(exact.table().arithmetic(), NormalArithmetic::Exact);
        let mut cp = 0.0;
        for ((_, score), w) in rows(&exact).into_iter().zip([0.3, 0.2, 0.1]) {
            let old = cp;
            cp += w / input_total;
            let mid = standard_normal_quantile((cp + old) * 0.5).unwrap();
            assert_eq!(score.to_bits(), mid.to_bits());
        }
    }

    #[test]
    fn gslib_arithmetic_orders_tied_rows_by_sortem() {
        // D-102: sortem leaves keys [2, 1, 2, 1, 2] as rows [1, 3, 4, 0, 2]
        // (F-048), so the tied rows' unequal weights take GSLIB's scores;
        // the stable sort keeps their input order instead.
        let values: [f64; 5] = [2.0, 1.0, 2.0, 1.0, 2.0];
        let weights = [1.0, 2.0, 3.0, 4.0, 5.0];
        let scored = |order: [usize; 5], quantile: fn(f64) -> f64| -> Vec<(u64, u64)> {
            let mut cp = 0.0;
            order
                .map(|i| {
                    let old = cp;
                    cp += weights[i] / 15.0;
                    (values[i].to_bits(), quantile((cp + old) * 0.5).to_bits())
                })
                .to_vec()
        };
        let bits = |t: &ScoreTransform| -> Vec<(u64, u64)> {
            rows(t)
                .iter()
                .map(|r| (r.0.to_bits(), r.1.to_bits()))
                .collect()
        };
        let gslib = ScoreTransform::with_arithmetic(
            &values,
            Some(&weights),
            ScorePolicies::gslib(),
            NormalArithmetic::Gslib,
        )
        .unwrap();
        assert_eq!(bits(&gslib), scored([1, 3, 4, 0, 2], gslib_gauinv));
        let exact = ScoreTransform::new(&values, Some(&weights), ScorePolicies::default()).unwrap();
        assert_eq!(bits(&exact), scored([1, 3, 0, 2, 4], q));
    }

    #[test]
    fn signed_zeros_form_one_run() {
        // Regression (D-102): −0 and +0 are one tied value, so both take
        // the run's midpoint score Φ⁻¹(1/4), not the first row's Φ⁻¹(1/8).
        let t =
            ScoreTransform::new(&[0.0, -0.0, 1.0, 2.0], None, ScorePolicies::default()).unwrap();
        for zero in [0.0, -0.0] {
            assert_eq!(
                t.score(zero).unwrap().to_bits(),
                q(0.25).to_bits(),
                "{zero}"
            );
        }
    }

    /// GSLIB's `backtr` (`BACKTR.FOR`) written out from the Fortran, with its
    /// 1-based `vr`, `vrg` as `v(j)`, `g(j)`: the oracle for the back-transform
    /// in [`NormalArithmetic::Gslib`].
    fn backtr(vrgs: f64, table: &[(f64, f64)], lower: Tail, upper: Tail) -> f64 {
        let nt = table.len();
        let v = |j: usize| table[j - 1].0;
        let g = |j: usize| table[j - 1].1;
        if vrgs <= g(1) {
            let (cdflo, cdfbt) = (gslib_gcum(g(1)), gslib_gcum(vrgs));
            return match lower {
                Tail::Linear(zmin) => powint(0.0, cdflo, zmin, v(1), cdfbt, 1.0),
                Tail::Power { bound, omega } => powint(0.0, cdflo, bound, v(1), cdfbt, 1.0 / omega),
                Tail::Clamp | Tail::Hyperbolic { .. } => v(1),
            };
        }
        if vrgs >= g(nt) {
            let (cdfhi, cdfbt) = (gslib_gcum(g(nt)), gslib_gcum(vrgs));
            return match upper {
                Tail::Linear(zmax) => powint(cdfhi, 1.0, v(nt), zmax, cdfbt, 1.0),
                Tail::Power { bound, omega } => {
                    powint(cdfhi, 1.0, v(nt), bound, cdfbt, 1.0 / omega)
                }
                // `sgsim` then clamps to zmax (`SGSIM.FOR` l. 1012).
                Tail::Hyperbolic { omega, max } => {
                    let lambda = v(nt).powf(omega) * (1.0 - gslib_gcum(g(nt)));
                    (lambda / (1.0 - gslib_gcum(vrgs)))
                        .powf(1.0 / omega)
                        .min(max)
                }
                Tail::Clamp => v(nt),
            };
        }
        let scores: Vec<f64> = table.iter().map(|r| r.1).collect();
        let j = locate(&scores, vrgs).min(nt - 1).max(1);
        powint(g(j), g(j + 1), v(j), v(j + 1), vrgs, 1.0)
    }

    #[test]
    fn gslib_back_transform_is_backtr() {
        // D-100: under GSLIB's arithmetic the back-transform is `backtr`
        // bit for bit, at every row's score (locate's `x(j) < x <= x(j+1)`),
        // between rows, at and beyond both ends, for each tail. In the
        // second table `0.7 + (2.9 − 0.7) ≠ 2.9`, so at 2.9's score
        // interpolating from the row below (GSLIB) and returning the row
        // differ: the convention is visible.
        let weighted: (&[f64], &[f64]) = (
            &[0.4, 0.4, 1.0, 1.7, 1.7, 1.7, 2.5, 3.1, 4.2, 4.2],
            &[1.0, 0.5, 2.0, 1.0, 1.0, 0.7, 1.2, 0.9, 1.1, 0.6],
        );
        let rounding: (&[f64], &[f64]) = (&[0.3, 0.7, 2.9, 3.6], &[1.0; 4]);
        assert_ne!((0.7_f64 + (2.9 - 0.7)).to_bits(), 2.9_f64.to_bits());
        let tails = [
            (Tail::Linear(0.0), Tail::Linear(6.0)),
            (
                Tail::Power {
                    bound: 0.1,
                    omega: 2.5,
                },
                Tail::Power {
                    bound: 9.0,
                    omega: 1.5,
                },
            ),
            (
                Tail::Linear(0.0),
                Tail::Hyperbolic {
                    omega: 1.5,
                    max: 5.0,
                },
            ),
        ];
        for (values, weights) in [weighted, rounding] {
            let scores = ScoreTransform::with_arithmetic(
                values,
                Some(weights),
                ScorePolicies::gslib(),
                NormalArithmetic::Gslib,
            )
            .unwrap();
            let table = rows(&scores);
            let mut probes: Vec<f64> = table.iter().map(|r| r.1).collect();
            probes.extend(table.windows(2).map(|w| f64::midpoint(w[0].1, w[1].1)));
            probes.extend([-9.0, -3.0, -2.2, 2.2, 3.0, 9.0, 40.0]);
            for (lower, upper) in tails {
                let bt = BackTransform::new(scores.table().clone(), lower, upper).unwrap();
                for &y in &probes {
                    let (ours, gslib) = (bt.apply(y), backtr(y, &table, lower, upper));
                    assert_eq!(
                        ours.to_bits(),
                        gslib.to_bits(),
                        "{y} with {lower:?}, {upper:?}"
                    );
                }
            }
            // The hyperbolic tail reaches its cap.
            let capped =
                BackTransform::new(scores.table().clone(), tails[2].0, tails[2].1).unwrap();
            assert_eq!(capped.apply(9.0).to_bits(), 5.0_f64.to_bits());
        }
    }
}
