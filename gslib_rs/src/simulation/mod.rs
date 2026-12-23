//! Stochastic simulation: sequential Gaussian (SGS), sequential indicator
//! (SIS), and simulated annealing (SASIM).
//!
//! Every simulation takes its random number generator as an argument; none
//! keeps hidden global state. Seed one (e.g. `rand_chacha::ChaCha8Rng`) for
//! reproducible runs, and give each thread its own.

mod gaussian;
mod grid;
mod indicator;
mod sasim;
mod sequential;
mod sis;
mod table;

pub use gaussian::{
    GaussianConditioning, GaussianConfig, GaussianKriging, GaussianPath, GaussianPlan,
    GaussianPolicies, GaussianRealization, GaussianSearch, GaussianSimulation, GaussianSingular,
    OnTwoDataAtNode,
};
pub use grid::{Axis, Grid};
pub use indicator::{
    Calibration, CategoryMatch, GriddedSecondary, IndicatorConfig, IndicatorKriging,
    IndicatorModels, IndicatorSingular, OnEmptyPdf, PDF_SUM_TOLERANCE, PriorMeans, Secondary,
    SisimPolicies, SoftAtHard, SoftData, SoftDraw, Variable,
};
pub use sasim::{
    Conditioning, CorrelationObjective, HistogramObjective, IndicatorVariogramObjective,
    Objectives, Schedule, VariogramObjective, sasim,
};
pub use sequential::{DataConditioning, Searches, sgsim, sisim};
pub use sis::{
    GSLIB_AT_NODE, IndicatorConditioning, IndicatorRealization, IndicatorSearch,
    IndicatorSimulation, PLAN_CHUNK, PlannedNode, RealizationPath,
};
pub use table::CovarianceTable;
