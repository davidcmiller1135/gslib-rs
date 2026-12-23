//! GSLIB's normal-distribution approximations, re-exported from the
//! library.
//!
//! They exist here only to *justify* tolerances: the parity tests use the
//! bounds the library pins (F-007, D-016 in `docs/spec/decisions.md`).

/// GSLIB's `gauinv` and its error bound live in the library
/// (`docs/spec/rng.md` RN6), where the exact-stream mode uses them.
pub use gslib_rs::transform::{GSLIB_GAUINV_MAX_ERROR as GAUINV_MAX_ERROR, gslib_gauinv as gauinv};
/// GSLIB's `gcum` and its error bound live in the library
/// (`docs/spec/sgsim.md` D-093), where the exact-stream mode will use them.
pub use gslib_rs::transform::{GSLIB_GCUM_MAX_ERROR as GCUM_MAX_ERROR, gslib_gcum as gcum};
