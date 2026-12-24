//! `sisim`: GSLIB `sisim`, `sisim_gs` and `sisim_lm` on the command line
//! (`docs/spec/sisim.md` step 10, D-077).
//!
//! Two forms, mutually exclusive (a usage error):
//! - the **old form**, `--threshold T`: one continuous threshold whose cdf
//!   is the proportion of data at or below `T` (D-071's "from the data",
//!   implied by this form), the shared `--nugget`/`--structure` model and
//!   simple kriging. It writes `ind_i`: 1 where the simulated value is at or
//!   below `T`, else 0. The tails are linear with bounds `T ∓ (1 + |T|)`;
//!   the indicators do not depend on them.
//! - the **full form**: `--thresholds` with `--cdf` or `--cdf-from-data`,
//!   or `--categories` with `--pdf`; one model per threshold
//!   (`--indicator-model`, else the shared model at every threshold), or
//!   median IK (`--median-ik`); `--kriging`; point soft data (`--soft`),
//!   gridded secondary data (`--secondary` with `--calibration`, GSLIB
//!   `sisim_gs`) or prior means (`--prior-means`, GSLIB `sisim_lm`); the
//!   tails; multiple grids; and `--gslib-compat`. It writes `sim_i`, the
//!   simulated values, with `--unest` where a node is unestimated.
//!
//! Realization `i` runs on stream `i` of `--seed` (D-037), its path
//! positions planned in parallel (D-069); a failure names its realization
//! ([`gslib_rs::Error::InRealization`]). Soft values drawn once per run
//! (`--gslib-compat` with point soft data, D-074) come from stream
//! `u64::MAX`, which no realization uses.
//!
//! GSLIB `sisim`'s node search has no octants, so `--per-octant` limits only
//! the data search. The data, the tabulated values and the gridded
//! secondary values are trimmed by the same `--tmin`/`--tmax` (GSLIB's one
//! pair of limits), each behind the sentinel guard; a negative point soft
//! datum is missing at its threshold, as in GSLIB (F-044).

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use clap::{ArgGroup, Args, ValueEnum};
use gslib_rs::ccdf::{
    LowerTabulated, LowerTail, Middle, ReferenceDistribution, Tails, UpperTabulated, UpperTail,
};
use gslib_rs::io::{GslibData, MissingCode, read_calibration, read_gslib, write_gslib};
use gslib_rs::model::{CovarianceModel, VariogramModel};
use gslib_rs::parallel::{indicator_realization, realizations};
use gslib_rs::random::uniforms;
use gslib_rs::sample::Sample;
use gslib_rs::search::{OnSharedNode, OutsideGrid, TableExtent};
use gslib_rs::simulation::{
    Grid, GriddedSecondary, IndicatorConditioning, IndicatorConfig, IndicatorKriging,
    IndicatorModels, IndicatorSearch, IndicatorSimulation, PriorMeans, Secondary, SisimPolicies,
    SoftData, SoftDraw, Variable,
};

use crate::missing::MissingArgs;
use crate::{
    AppResult, Columns, ConditioningArgs, GridArgs, ModelArgs, RealizationArgs, SearchArgs,
    grid_table, read_present, realization_path, spec,
};

/// GSLIB `sisim`'s covariance-table limits (`SISIM.INC`: `MAXCTX = MAXCTY =
/// 71`, `MAXCTZ = 1`).
const GSLIB_TABLE: TableExtent = TableExtent::Gslib { max: [71, 71, 1] };

/// The stream of the soft values drawn once per run (D-074).
const SOFT_STREAM: u64 = u64::MAX;

/// Every flag of the full form ([`FullArgs`]), each refused with
/// `--threshold` by name.
const FULL_FORM: [&str; 28] = [
    "thresholds",
    "cdf",
    "cdf_from_data",
    "categories",
    "pdf",
    "indicator_models",
    "median_ik",
    "kriging",
    "zmin",
    "zmax",
    "lower_tail",
    "middle",
    "upper_tail",
    "table",
    "table_value_col",
    "table_weight_col",
    "soft",
    "soft_coords",
    "soft_cols",
    "markov_bayes",
    "max_soft_nodes",
    "secondary",
    "secondary_col",
    "calibration",
    "prior_means",
    "multiple_grid",
    "unest",
    "gslib_compat",
];

#[derive(Debug, Args)]
#[command(group(
    ArgGroup::new("form")
        .args(["threshold", "thresholds", "categories"])
        .required(true)
))]
pub(crate) struct SisimArgs {
    /// Conditioning data file (the old form needs one; without one the full
    /// form simulates unconditionally).
    #[arg(long)]
    data: Option<PathBuf>,
    #[command(flatten)]
    columns: Columns,
    #[command(flatten)]
    missing: MissingArgs,
    #[command(flatten)]
    grid: GridArgs,
    #[command(flatten)]
    conditioning: ConditioningArgs,
    /// Old form: one threshold; `ind_i` is 1 where the value is at or below it.
    #[arg(
        long,
        allow_negative_numbers = true,
        requires = "data",
        conflicts_with_all = FULL_FORM
    )]
    threshold: Option<f64>,
    /// Indicator variogram model: the old form's, or the full form's at
    /// every threshold unless --indicator-model is given.
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    search: SearchArgs,
    #[command(flatten)]
    realizations: RealizationArgs,
    #[command(flatten)]
    full: FullArgs,
}

/// The full form's flags (D-077).
#[derive(Debug, Args)]
#[command(next_help_heading = "Full form")]
#[command(group(ArgGroup::new("cdf_source").args(["cdf", "cdf_from_data"])))]
struct FullArgs {
    /// Continuous variable: thresholds `T1,T2,…`, increasing (GSLIB `thres`).
    #[arg(
        long,
        value_delimiter = ',',
        allow_negative_numbers = true,
        requires = "cdf_source",
        requires_all = ["zmin", "zmax"]
    )]
    thresholds: Option<Vec<f64>>,
    /// The global cdf at each threshold (GSLIB `cdf`).
    #[arg(long, value_delimiter = ',', requires = "thresholds")]
    cdf: Option<Vec<f64>>,
    /// The global cdf from the data: the proportion of data at or below each
    /// threshold, equally weighted.
    #[arg(long, requires_all = ["thresholds", "data"])]
    cdf_from_data: bool,
    /// Categorical variable: integer codes `C1,C2,…` (GSLIB `ivtype = 0`).
    #[arg(
        long,
        value_delimiter = ',',
        allow_negative_numbers = true,
        requires = "pdf"
    )]
    categories: Option<Vec<f64>>,
    /// The global pdf of the categories.
    #[arg(long, value_delimiter = ',', requires = "categories")]
    pdf: Option<Vec<f64>>,
    /// One model per threshold or category, in order:
    /// `NUGGET/STRUCTURE[/STRUCTURE…]`, each structure as --structure
    /// (default: --nugget/--structure at every threshold).
    #[arg(
        long = "indicator-model",
        value_parser = spec::parse_model,
        conflicts_with_all = ["nugget", "structures"]
    )]
    indicator_models: Vec<VariogramModel>,
    /// Median IK: krige every threshold with one system, using the model of
    /// the threshold nearest CUTOFF (GSLIB `mik = 1`, `cutmik`).
    #[arg(long, allow_negative_numbers = true)]
    median_ik: Option<f64>,
    /// Simple kriging around the global cdf, or ordinary kriging (GSLIB `ktype`).
    #[arg(long, value_enum, default_value_t = KrigingKind::Simple)]
    kriging: KrigingKind,
    /// Smallest value (GSLIB `zmin`; continuous only).
    #[arg(long, allow_negative_numbers = true, conflicts_with = "categories")]
    zmin: Option<f64>,
    /// Largest value (GSLIB `zmax`; continuous only).
    #[arg(long, allow_negative_numbers = true, conflicts_with = "categories")]
    zmax: Option<f64>,
    /// Below the first threshold: `linear`, `power:OMEGA` or `tabulated`
    /// (GSLIB `ltail ltpar`).
    #[arg(long, value_parser = parse_tail, default_value = "linear", conflicts_with = "categories")]
    lower_tail: TailSpec,
    /// Between thresholds: `linear`, `power:OMEGA` or `tabulated` (GSLIB
    /// `middle mpar`).
    #[arg(long, value_parser = parse_tail, default_value = "linear", conflicts_with = "categories")]
    middle: TailSpec,
    /// Above the last threshold: `linear`, `power:OMEGA`, `tabulated` or
    /// `hyperbolic:OMEGA` (GSLIB `utail utpar`).
    #[arg(long, value_parser = parse_tail, default_value = "linear", conflicts_with = "categories")]
    upper_tail: TailSpec,
    /// Tabulated values for the `tabulated` options (GSLIB `tabfl`), trimmed
    /// as the data.
    #[arg(long, conflicts_with = "categories")]
    table: Option<PathBuf>,
    /// Column of the tabulated values.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u16).range(1..), requires = "table")]
    table_value_col: u16,
    /// Column of their weights (default: equal weights).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..), requires = "table")]
    table_weight_col: Option<u16>,
    /// Point soft data (GSLIB `softfl`): a prior probability per threshold
    /// or category; a negative value is missing.
    #[arg(long, requires = "soft_cols")]
    soft: Option<PathBuf>,
    /// The soft data's coordinate columns `X,Y,Z`.
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 3,
        default_values_t = [1_u16, 2, 3],
        value_parser = clap::value_parser!(u16).range(1..),
        requires = "soft"
    )]
    soft_coords: Vec<u16>,
    /// The soft data's columns, one per threshold or category.
    #[arg(
        long,
        value_delimiter = ',',
        value_parser = clap::value_parser!(u16).range(1..),
        requires = "soft"
    )]
    soft_cols: Option<Vec<u16>>,
    /// Markov–Bayes calibration `B1,B2,…`, one per threshold (GSLIB
    /// `imbsim = 1`, `bz`); without it the soft data are prior
    /// probabilities.
    #[arg(
        long,
        value_delimiter = ',',
        allow_negative_numbers = true,
        requires = "soft"
    )]
    markov_bayes: Option<Vec<f64>>,
    /// Most previously simulated soft nodes per estimate (GSLIB `maxsec`).
    #[arg(long, default_value_t = 1, requires = "soft")]
    max_soft_nodes: usize,
    /// Gridded secondary data, one row per node, x fastest (GSLIB `sisim_gs`).
    #[arg(long, requires = "calibration", conflicts_with = "soft")]
    secondary: Option<PathBuf>,
    /// Column of the secondary variable.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..), requires = "secondary")]
    secondary_col: u16,
    /// Calibration table, as `bicalib` writes it (GSLIB `calfl`).
    #[arg(long, requires = "secondary")]
    calibration: Option<PathBuf>,
    /// Prior indicator means: one row per node, x fastest, one column per
    /// threshold or category (GSLIB `sisim_lm`, simple kriging only).
    #[arg(long, conflicts_with_all = ["soft", "secondary"])]
    prior_means: Option<PathBuf>,
    /// Multiple-grid simulation with N levels (GSLIB `mults = 1`, `nmult`).
    #[arg(long)]
    multiple_grid: Option<NonZeroUsize>,
    /// Code written where a node is unestimated (GSLIB's `UNEST`).
    #[arg(long, default_value_t = -99.0, allow_negative_numbers = true)]
    unest: f64,
    /// Every GSLIB legacy policy (D-077): rounded category matching, soft
    /// values drawn once per run, soft data at hard data dropped, empty pdfs
    /// unestimated, `ksol`'s singular test with probability 0, the
    /// tabulated tails' GSLIB rules, its node-table limits and, with
    /// --assign-data, the two-part search's (overriding --on-shared-node,
    /// --outside-grid and --node-table).
    #[arg(long)]
    gslib_compat: bool,
}

/// `--kriging`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum KrigingKind {
    /// Simple kriging around the global cdf or pdf.
    Simple,
    /// Ordinary kriging.
    Ordinary,
}

/// `--lower-tail`, `--middle`, `--upper-tail`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum TailSpec {
    Linear,
    Power(f64),
    Tabulated,
    Hyperbolic(f64),
}

pub(crate) fn parse_tail(spec: &str) -> Result<TailSpec, String> {
    let omega = |w: &str| {
        w.parse::<f64>()
            .map_err(|e| format!("{spec:?}: exponent {w:?}: {e}"))
    };
    match spec.split_once(':') {
        None if spec == "linear" => Ok(TailSpec::Linear),
        None if spec == "tabulated" => Ok(TailSpec::Tabulated),
        Some(("power", w)) => omega(w).map(TailSpec::Power),
        Some(("hyperbolic", w)) => omega(w).map(TailSpec::Hyperbolic),
        _ => Err(format!(
            "{spec:?}: expected linear, power:OMEGA, tabulated or hyperbolic:OMEGA"
        )),
    }
}

impl SisimArgs {
    /// The full form's combinations clap cannot express: a message naming
    /// the conflict. (clap has already kept the two forms apart.)
    ///
    /// # Errors
    /// The first conflicting combination of flags.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.threshold.is_some() {
            return Ok(());
        }
        let f = &self.full;
        let k = f
            .thresholds
            .as_ref()
            .or(f.categories.as_ref())
            .map_or(0, Vec::len);
        let one_each = |flag: &str, n: usize| {
            if n == k {
                Ok(())
            } else {
                Err(format!(
                    "{flag} has {n} entries for {k} thresholds or categories; give one each"
                ))
            }
        };
        if f.indicator_models.is_empty() {
            if !self.model.is_given() {
                return Err("give --indicator-model once per threshold or category, \
                            or --nugget/--structure for all of them"
                    .to_owned());
            }
        } else {
            one_each("--indicator-model", f.indicator_models.len())?;
        }
        if let Some(cols) = &f.soft_cols {
            one_each("--soft-cols", cols.len())?;
        }
        if let Some(b) = &f.markov_bayes {
            one_each("--markov-bayes", b.len())?;
        }
        if f.prior_means.is_some() && f.kriging == KrigingKind::Ordinary {
            return Err(
                "--prior-means krige simply around the priors (GSLIB sisim_lm), \
                 not with --kriging ordinary"
                    .to_owned(),
            );
        }
        if f.thresholds.is_some() {
            if matches!(f.lower_tail, TailSpec::Hyperbolic(_))
                || matches!(f.middle, TailSpec::Hyperbolic(_))
            {
                return Err("hyperbolic is an --upper-tail option only".to_owned());
            }
            let tabulated = [f.lower_tail, f.middle, f.upper_tail].contains(&TailSpec::Tabulated);
            if tabulated && f.table.is_none() {
                return Err("a tabulated tail or middle needs --table".to_owned());
            }
            if !tabulated && f.table.is_some() {
                return Err(
                    "--table is used only by a tabulated --lower-tail, --middle or --upper-tail"
                        .to_owned(),
                );
            }
        }
        Ok(())
    }

    /// The searches, with GSLIB's legacy policies under `compat`.
    fn indicator_search(&self, compat: bool) -> AppResult<IndicatorSearch> {
        let c = self.conditioning;
        let conditioning = if c.assign_data {
            let (shared, outside) = if compat {
                (OnSharedNode::KeepClosest, OutsideGrid::ClampToEdge)
            } else {
                c.two_part()
            };
            IndicatorConditioning::AssignToNodes { shared, outside }
        } else {
            IndicatorConditioning::Search(self.search.search()?)
        };
        Ok(IndicatorSearch {
            conditioning,
            nodes: self.search.ellipsoid()?,
            max_nodes: self.grid.max_nodes,
            max_soft_nodes: self.full.max_soft_nodes,
            extent: if compat { GSLIB_TABLE } else { c.extent() },
            multiple_grid: self.full.multiple_grid.map(NonZeroUsize::get),
        })
    }

    /// The data file's title and its present samples, or none.
    fn data(&self) -> AppResult<(String, Vec<Sample>)> {
        match &self.data {
            Some(path) => {
                let (file, present) = read_present(path, self.columns, &self.missing)?;
                Ok((file.title().to_owned(), present.into_samples()))
            }
            None => Ok(("sisim".to_owned(), Vec::new())),
        }
    }
}

pub(crate) fn run(args: &SisimArgs) -> AppResult {
    let (title, samples) = args.data()?;
    let grid = args.grid.grid()?;
    let table = grid_table(&title, &grid)?;
    if let Some(t) = args.threshold {
        let config = old_form(t, &samples, args.model.covariance()?)?;
        let search = args.indicator_search(false)?;
        simulate(args, &config, &samples, &grid, &search, |i, values| {
            let indicators = values
                .iter()
                .map(|v| v.map(|z| if z <= t { 1.0 } else { 0.0 }))
                .collect::<Option<Vec<f64>>>()
                .ok_or_else(|| gslib_rs::Error::InvalidInput {
                    what: "realization",
                    reason: "a node is unestimated".to_owned(),
                })?;
            table.with_column(format!("ind_{i}"), &indicators)
        })
    } else {
        let config = full_form(args, &samples)?;
        let search = args.indicator_search(args.full.gslib_compat)?;
        let code = MissingCode::new(args.full.unest)?;
        simulate(args, &config, &samples, &grid, &search, |i, values| {
            table.with_optional_column(format!("sim_{i}"), values, code)
        })
    }
}

/// The old form's configuration (SI25): one threshold `t`, its cdf the
/// proportion of data at or below it, linear tails over `t ∓ (1 + |t|)`,
/// `model`, simple kriging, default policies.
fn old_form(t: f64, samples: &[Sample], model: CovarianceModel) -> AppResult<IndicatorConfig> {
    let half_width = 1.0 + t.abs();
    let tails = Tails::new(
        LowerTail::Linear,
        Middle::Linear,
        UpperTail::Linear,
        t - half_width,
        t + half_width,
        None,
    )?;
    let variable = Variable::continuous(vec![t], proportions(samples, &[t]), tails)?;
    Ok(IndicatorConfig::new(
        variable,
        IndicatorModels::Full(vec![model]),
        IndicatorKriging::Simple,
        Secondary::None,
        SisimPolicies::default(),
    )?)
}

/// The proportion of `samples` at or below each threshold, equally weighted
/// (exact: the sums of ones are exact below 2^53).
fn proportions(samples: &[Sample], thresholds: &[f64]) -> Vec<f64> {
    let n: f64 = samples.iter().map(|_| 1.0).sum();
    thresholds
        .iter()
        .map(|&t| {
            let below: f64 = samples
                .iter()
                .map(|s| if s.value() <= t { 1.0 } else { 0.0 })
                .sum();
            below / n
        })
        .collect()
}

fn full_form(args: &SisimArgs, samples: &[Sample]) -> AppResult<IndicatorConfig> {
    let f = &args.full;
    let variable = variable(args, samples)?;
    let k = variable.len();
    let models: Vec<CovarianceModel> = if f.indicator_models.is_empty() {
        vec![args.model.covariance()?; k]
    } else {
        f.indicator_models
            .iter()
            .cloned()
            .map(CovarianceModel::try_from)
            .collect::<gslib_rs::Result<_>>()?
    };
    let models = match f.median_ik {
        Some(cutoff) => IndicatorModels::median_gslib(&models, variable.nearest_cutoff(cutoff))?,
        None => IndicatorModels::Full(models),
    };
    let kriging = match (&f.prior_means, f.kriging) {
        (Some(path), _) => IndicatorKriging::SimpleWithPrior(prior_means(path, k)?),
        (None, KrigingKind::Simple) => IndicatorKriging::Simple,
        (None, KrigingKind::Ordinary) => IndicatorKriging::Ordinary,
    };
    let secondary = secondary(args, k)?;
    let policies = if f.gslib_compat {
        SisimPolicies::gslib()
    } else {
        SisimPolicies::default()
    };
    Ok(IndicatorConfig::new(
        variable, models, kriging, secondary, policies,
    )?)
}

fn variable(args: &SisimArgs, samples: &[Sample]) -> AppResult<Variable> {
    let f = &args.full;
    if let Some(categories) = &f.categories {
        let pdf = f.pdf.clone().unwrap_or_default();
        return Ok(Variable::categorical(categories.clone(), pdf)?);
    }
    let thresholds = f.thresholds.clone().unwrap_or_default();
    let cdf = f
        .cdf
        .clone()
        .unwrap_or_else(|| proportions(samples, &thresholds));
    let legacy = f.gslib_compat;
    let lower = match f.lower_tail {
        TailSpec::Linear => LowerTail::Linear,
        TailSpec::Power(omega) => LowerTail::Power { omega },
        TailSpec::Tabulated if legacy => LowerTail::Tabulated(LowerTabulated::GslibRawProbability),
        TailSpec::Tabulated => LowerTail::Tabulated(LowerTabulated::Scaled),
        TailSpec::Hyperbolic(_) => return Err("hyperbolic is an --upper-tail option only".into()),
    };
    let middle = match f.middle {
        TailSpec::Linear => Middle::Linear,
        TailSpec::Power(omega) => Middle::Power { omega },
        TailSpec::Tabulated => Middle::Tabulated,
        TailSpec::Hyperbolic(_) => return Err("hyperbolic is an --upper-tail option only".into()),
    };
    let upper = match f.upper_tail {
        TailSpec::Linear => UpperTail::Linear,
        TailSpec::Power(omega) => UpperTail::Power { omega },
        TailSpec::Tabulated if legacy => {
            UpperTail::Tabulated(UpperTabulated::GslibRestartAtThreshold)
        }
        TailSpec::Tabulated => UpperTail::Tabulated(UpperTabulated::Scaled),
        TailSpec::Hyperbolic(omega) => UpperTail::Hyperbolic { omega },
    };
    let (Some(zmin), Some(zmax)) = (f.zmin, f.zmax) else {
        return Err("--thresholds needs --zmin and --zmax".into());
    };
    let table = match &f.table {
        Some(path) => Some(reference(path, f, &args.missing)?),
        None => None,
    };
    let tails = Tails::new(lower, middle, upper, zmin, zmax, table)?;
    Ok(Variable::continuous(thresholds, cdf, tails)?)
}

/// `path: message`, for errors that do not name their file.
fn at(path: &Path) -> impl Fn(String) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

/// The tabulated values, trimmed as the data (GSLIB trims them with
/// `tmin`/`tmax`, `SISIM.FOR` l. 383).
fn reference(path: &Path, f: &FullArgs, missing: &MissingArgs) -> AppResult<ReferenceDistribution> {
    let file = read_gslib(path)?;
    let column = Columns::zero_based(f.table_value_col);
    missing.guard(&file, column).map_err(at(path))?;
    let values = file
        .extract(column, &missing.extraction()?)
        .map_err(|e| at(path)(e.to_string()))?;
    let weights = match f.table_weight_col {
        Some(c) => file.column(Columns::zero_based(c))?,
        None => vec![1.0; file.nrows()],
    };
    let (values, weights): (Vec<f64>, Vec<f64>) = values
        .iter()
        .zip(&weights)
        .filter_map(|(v, &w)| v.map(|v| (v, w)))
        .unzip();
    ReferenceDistribution::new(&values, Some(&weights)).map_err(|e| at(path)(e.to_string()).into())
}

/// `sisim_lm`'s prior means: GSLIB requires exactly one column per
/// threshold (`SISIM_LM.FOR` l. 427).
fn prior_means(path: &Path, k: usize) -> AppResult<PriorMeans> {
    let file = read_gslib(path)?;
    if file.ncols() != k {
        return Err(at(path)(format!(
            "{} columns, but prior means need one per threshold or category ({k})",
            file.ncols()
        ))
        .into());
    }
    let values: Vec<Option<f64>> = file.rows().flatten().copied().map(Some).collect();
    PriorMeans::new(k, &values).map_err(|e| at(path)(e.to_string()).into())
}

fn secondary(args: &SisimArgs, k: usize) -> AppResult<Secondary> {
    let f = &args.full;
    if let (Some(path), Some(calibration)) = (&f.secondary, &f.calibration) {
        let file = read_gslib(path)?;
        let column = Columns::zero_based(f.secondary_col);
        args.missing.guard(&file, column).map_err(at(path))?;
        let values = file
            .extract(column, &args.missing.extraction()?)
            .map_err(|e| at(path)(e.to_string()))?;
        let calibration = read_calibration(calibration, k)?;
        return Ok(Secondary::Gridded(GriddedSecondary::new(
            values,
            calibration,
        )?));
    }
    if let (Some(path), Some(columns)) = (&f.soft, &f.soft_cols) {
        let file = read_gslib(path)?;
        let [cx, cy, cz] = <[u16; 3]>::try_from(f.soft_coords.as_slice())
            .map_err(|_| "--soft-coords needs three columns")?
            .map(Columns::zero_based);
        let locations = file.points(cx, cy, cz)?;
        let columns = columns
            .iter()
            .map(|&c| file.column(Columns::zero_based(c)))
            .collect::<gslib_rs::Result<Vec<_>>>()?;
        // A finite negative value is missing (F-044); NaN and infinities
        // are kept, for the soft data's own check to refuse.
        let indicators = (0..file.nrows())
            .flat_map(|row| {
                columns
                    .iter()
                    .map(move |c| c.get(row).copied().filter(|v| !(v.is_finite() && *v < 0.0)))
            })
            .collect();
        let soft = SoftData::new(locations, k, indicators, f.markov_bayes.clone())
            .map_err(|e| at(path)(e.to_string()))?;
        return Ok(Secondary::Soft(soft));
    }
    Ok(Secondary::None)
}

/// Run the realizations in parallel, realization `i` on stream `i` (D-037),
/// and write each with `output`.
fn simulate(
    args: &SisimArgs,
    config: &IndicatorConfig,
    samples: &[Sample],
    grid: &Grid,
    search: &IndicatorSearch,
    output: impl Fn(usize, &[Option<f64>]) -> gslib_rs::Result<GslibData> + Sync,
) -> AppResult {
    let seed = args.realizations.seed();
    let mut simulation = IndicatorSimulation::new(config, samples, grid, search)?;
    if config.policies().soft_draw == SoftDraw::OncePerRun
        && matches!(config.secondary(), Secondary::Soft(_))
    {
        let mut stream = seed.realization(SOFT_STREAM);
        simulation = simulation.with_soft_uniforms(&mut uniforms(&mut stream))?;
    }
    let prefix = &args.realizations.out_prefix;
    realizations(seed, args.realizations.nsim, |i, stream| {
        let realization =
            indicator_realization(&simulation, &mut uniforms(stream)).map_err(|e| {
                gslib_rs::Error::InRealization {
                    realization: i,
                    source: Box::new(e),
                }
            })?;
        write_gslib(
            realization_path(prefix, i),
            &output(i, &realization.values)?,
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory as _, Parser as _};
    use std::collections::BTreeSet;

    fn parse(args: &[&str]) -> SisimArgs {
        let fixed = [
            "gslib-rs",
            "sisim",
            "--grid-x",
            "4:0.5:1",
            "--out-prefix",
            "o",
        ];
        let cli = crate::Cli::try_parse_from(fixed.iter().chain(args)).unwrap();
        let crate::Command::Sisim(a) = cli.command else {
            panic!("not sisim");
        };
        *a
    }

    #[test]
    fn the_command_line_is_well_formed() {
        crate::Cli::command().debug_assert();
    }

    /// SI26: every full-form flag is refused with `--threshold`, by name, so
    /// a flag added to [`FullArgs`] cannot slip into the old form.
    #[test]
    fn every_full_form_flag_conflicts_with_the_threshold() {
        let ids: BTreeSet<String> = FullArgs::augment_args(clap::Command::new("t"))
            .get_arguments()
            .map(|a| a.get_id().to_string())
            .collect();
        let listed: BTreeSet<String> = FULL_FORM.iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(ids, listed);
    }

    #[test]
    fn tails_parse() {
        assert_eq!(parse_tail("linear"), Ok(TailSpec::Linear));
        assert_eq!(parse_tail("tabulated"), Ok(TailSpec::Tabulated));
        assert_eq!(parse_tail("power:2.5"), Ok(TailSpec::Power(2.5)));
        assert_eq!(parse_tail("hyperbolic:1.5"), Ok(TailSpec::Hyperbolic(1.5)));
        for bad in ["", "power", "power:x", "cubic:2", "linear:1"] {
            assert!(parse_tail(bad).is_err(), "{bad:?}");
        }
    }

    /// The combinations clap cannot express are refused before anything is
    /// read; the old form has none.
    #[test]
    fn validate_refuses_what_clap_cannot_express() {
        let continuous = [
            "--thresholds",
            "1,2",
            "--cdf",
            "0.3,0.6",
            "--zmin",
            "0",
            "--zmax",
            "5",
        ];
        let model = ["--structure", "sph:1:3"];
        let check = |extra: &[&str]| parse(&[continuous.as_slice(), extra].concat()).validate();
        let refused = |extra: &[&str], message: &str| {
            let e = check(extra).unwrap_err();
            assert!(e.contains(message), "{extra:?}: {e}");
        };
        refused(&[], "--nugget/--structure");
        refused(&["--indicator-model", "0/sph:1:3"], "1 entries for 2");
        let soft = [model.as_slice(), &["--soft", "s", "--soft-cols"]].concat();
        refused(&[soft.as_slice(), &["4"]].concat(), "--soft-cols has 1");
        refused(
            &[soft.as_slice(), &["4,5", "--markov-bayes", "0.5"]].concat(),
            "--markov-bayes has 1",
        );
        refused(
            &[
                model.as_slice(),
                &["--prior-means", "p", "--kriging", "ordinary"],
            ]
            .concat(),
            "--prior-means",
        );
        refused(
            &[model.as_slice(), &["--lower-tail", "hyperbolic:2"]].concat(),
            "hyperbolic",
        );
        refused(
            &[model.as_slice(), &["--middle", "hyperbolic:2"]].concat(),
            "hyperbolic",
        );
        refused(
            &[model.as_slice(), &["--middle", "tabulated"]].concat(),
            "needs --table",
        );
        refused(&[model.as_slice(), &["--table", "t"]].concat(), "used only");

        let fine = [
            "--indicator-model",
            "0/sph:1:3",
            "--indicator-model",
            "0.1/exp:1:3",
            "--upper-tail",
            "hyperbolic:2",
            "--prior-means",
            "p",
            "--kriging",
            "simple",
        ];
        assert_eq!(check(&fine), Ok(()));
        let old = parse(&["--threshold", "1", "--data", "d"]);
        assert_eq!(old.validate(), Ok(()), "the old form has nothing to check");
    }

    /// SI26, D-077: `--gslib-compat` selects every legacy policy, the node
    /// table's GSLIB limits and the two-part search's legacy policies, over
    /// their own flags; without it, the flags hold.
    #[test]
    fn gslib_compat_selects_d077s_policies() {
        let base = [
            "--thresholds",
            "1",
            "--cdf",
            "0.5",
            "--zmin",
            "0",
            "--zmax",
            "2",
            "--structure",
            "sph:1:3",
            "--assign-data",
            "--on-shared-node",
            "error",
            "--outside-grid",
            "error",
            "--node-table",
            "ellipsoid",
        ];
        let run = |compat: bool| {
            let args = parse(
                &[
                    base.as_slice(),
                    if compat { &["--gslib-compat"] } else { &[] },
                ]
                .concat(),
            );
            let config = full_form(&args, &[]).unwrap();
            let search = args.indicator_search(args.full.gslib_compat).unwrap();
            (config.policies(), search)
        };
        let (legacy, capped) = run(true);
        assert_eq!(legacy, SisimPolicies::gslib());
        assert_eq!(capped.extent, TableExtent::Gslib { max: [71, 71, 1] });
        assert!(matches!(
            capped.conditioning,
            IndicatorConditioning::AssignToNodes {
                shared: OnSharedNode::KeepClosest,
                outside: OutsideGrid::ClampToEdge,
            }
        ));
        let (ours, flagged) = run(false);
        assert_eq!(ours, SisimPolicies::default());
        assert_eq!(flagged.extent, TableExtent::Ellipsoid);
        assert!(matches!(
            flagged.conditioning,
            IndicatorConditioning::AssignToNodes {
                shared: OnSharedNode::Error,
                outside: OutsideGrid::Error,
            }
        ));
    }

    /// The old form's cdf counts a datum equal to the threshold as below it
    /// (`z ≤ t`, F-037).
    #[test]
    fn proportions_count_values_at_the_threshold() {
        let samples: Vec<Sample> = [1.0, 2.0, 2.0, 3.0]
            .iter()
            .map(|&v| Sample::new(gslib_rs::geometry::Point3::new(v, 0.0, 0.0), v).unwrap())
            .collect();
        assert_eq!(proportions(&samples, &[0.5, 2.0, 3.0]), [0.0, 0.75, 1.0]);
    }
}
