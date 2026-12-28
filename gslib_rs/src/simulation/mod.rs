//! Stochastic simulation: sequential Gaussian (SGS), sequential indicator
//! (SIS), and simulated annealing (SASIM).
//!
//! Every simulation takes its randomness as an argument, a generator or a
//! source of uniforms drawn from one; none keeps hidden global state. Seed
//! one (e.g. a realization's `random::Stream`) for reproducible runs, and
//! give each realization its own.

mod gaussian;
mod grid;
mod indicator;
mod sasim;
mod sis;
mod table;

pub use gaussian::{
    Collocated, CollocatedNothingFound, DriftVariance, ExternalDrift, GSLIB_FLAT_DRIFT_SPAN,
    GSLIB_ORDINARY_MIN_NEIGHBOURS, GaussianConditioning, GaussianConfig, GaussianKriging,
    GaussianPath, GaussianPlan, GaussianPolicies, GaussianRealization, GaussianReport,
    GaussianSearch, GaussianSimulation, GaussianSingular, GaussianTransform, GslibRealizations,
    LocalMean, LocalMeanUnits, NothingFoundVariance, OnTooFewGrids, OnTwoDataAtNode,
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
pub use sis::{
    GSLIB_AT_NODE, IndicatorConditioning, IndicatorRealization, IndicatorSearch,
    IndicatorSimulation, PLAN_CHUNK, PlannedNode, RealizationPath,
};
pub use table::CovarianceTable;
