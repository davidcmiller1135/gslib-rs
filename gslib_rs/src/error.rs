//! The crate's error type.

use std::path::PathBuf;

/// Everything that can go wrong in `gslib_rs`.
///
/// Library functions never panic on bad input; they return one of these.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Reading or writing a file failed.
    #[error("{path}: {source}")]
    Io {
        /// The file involved.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// A GSLIB file could not be parsed.
    #[error("line {line}: {message}")]
    Parse {
        /// 1-based line number.
        line: usize,
        /// What was wrong.
        message: String,
    },

    /// An argument was outside its valid domain (e.g. a negative range).
    #[error("invalid {what}: {reason}")]
    InvalidInput {
        /// Which argument.
        what: &'static str,
        /// Why it was rejected.
        reason: String,
    },

    /// A value is NaN or infinite where a finite one is required: in data
    /// whose extraction policy does not make it missing, or in a result
    /// being written.
    #[error("row {row}, column {column}: {value} is not finite")]
    NonFinite {
        /// 1-based data row (not counting the header).
        row: usize,
        /// 1-based column.
        column: usize,
        /// The offending value.
        value: f64,
    },

    /// A search found fewer data than it requires (GSLIB's `ndmin`).
    #[error("only {found} data within the search at {target:?}, {required} required")]
    TooFewData {
        /// The location searched from.
        target: crate::geometry::Point3,
        /// How many data the search kept.
        found: usize,
        /// The minimum it requires.
        required: usize,
    },

    /// Two inputs that must correspond element-by-element do not.
    #[error("{what}: lengths differ ({left} vs {right})")]
    LengthMismatch {
        /// Which inputs.
        what: &'static str,
        /// Length of the first input.
        left: usize,
        /// Length of the second input.
        right: usize,
    },

    /// A kriging system could not be solved, usually because two data share a
    /// location or the model is not positive definite for this configuration.
    #[error("{system} kriging system is singular or not positive definite")]
    SingularSystem {
        /// Which kind of system (e.g. "simple", "ordinary").
        system: &'static str,
    },

    /// A kriging variance is negative beyond rounding: below
    /// `−100·cond(A)·ε·scale` (D-063). The model is not positive definite for
    /// this configuration (e.g. an inconsistent cross-covariance), or the
    /// system is close to singular.
    #[error(
        "{system} kriging variance {variance} at {target:?} is below -{bound}; \
         the model is not positive definite for this configuration"
    )]
    NegativeVariance {
        /// Which kind of system (e.g. "simple", "ordinary").
        system: &'static str,
        /// The location estimated.
        target: crate::geometry::Point3,
        /// The computed variance.
        variance: f64,
        /// The rounding bound it fell below (a positive number).
        bound: f64,
    },

    /// The operation needs a covariance, but the model has no sill (power model).
    #[error("model has no finite sill, so it has no covariance; use ordinary kriging")]
    NoCovariance,

    /// An error while simulating one node of a grid, with where it happened
    /// (D-072). The cause is kept as is, so its kind can still be matched.
    #[error("node {node} at {location:?}{}: {source}", threshold_suffix(*.threshold))]
    AtNode {
        /// The node's index (x fastest).
        node: usize,
        /// The node's location.
        location: crate::geometry::Point3,
        /// The threshold or category (0-based), where one is concerned.
        threshold: Option<usize>,
        /// What went wrong.
        #[source]
        source: Box<Self>,
    },

    /// An error in one realization of a batch (`docs/spec/sisim.md` step
    /// 10), named so a failure can be reproduced from its stream alone
    /// (D-037). The cause is kept as is, so its kind can still be matched.
    #[error("realization {realization}: {source}")]
    InRealization {
        /// The realization's 0-based index (its stream).
        realization: usize,
        /// What went wrong.
        #[source]
        source: Box<Self>,
    },

    /// Rendering a plot failed.
    #[error("plotting failed: {0}")]
    Plot(String),
}

fn threshold_suffix(threshold: Option<usize>) -> String {
    threshold.map_or_else(String::new, |k| format!(", threshold {k}"))
}

/// `Result` specialised to [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// Shorthand for [`Error::InvalidInput`].
    pub(crate) fn invalid(what: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidInput {
            what,
            reason: reason.into(),
        }
    }
}

/// Fail with [`Error::LengthMismatch`] unless `left == right`.
pub(crate) const fn check_lengths(what: &'static str, left: usize, right: usize) -> Result<()> {
    if left == right {
        Ok(())
    } else {
        Err(Error::LengthMismatch { what, left, right })
    }
}
