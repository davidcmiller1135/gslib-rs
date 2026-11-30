//! `krige`: GSLIB `kt3d` on the command line (`docs/spec/kt3d.md`, D-065).
//!
//! Four modes, as subcommands: `points` (targets from a file), `grid` (the
//! nodes of a grid, x fastest), `cross-validate` (every datum, left out) and
//! `jackknife` (the rows of another file). They share the estimator, model,
//! search and missing-value flags. `--gslib-compat` selects every legacy
//! policy at once (D-055 to D-063), so a GSLIB parameter file's results can
//! be reproduced.
//!
//! Combinations clap cannot express declaratively (`--drift` only with
//! `--kind trend|external-drift`, …) are checked by [`KrigeArgs::validate`]
//! before anything is read, and reported as usage errors.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};
use gslib_rs::geometry::Point3;
use gslib_rs::io::{GslibData, MissingCode, read_gslib, write_gslib};
use gslib_rs::kriging::kt3d::{
    CrossValidationExclusion, Estimation, JackknifeTarget, Validated, cross_validate_row,
    estimate_at_with, jackknife_target, summarize,
};
use gslib_rs::kriging::{
    BlockCoincidence, BlockSupport, Drift, DriftBasis, DriftDataRule, DriftFrame, DriftTerm,
    Estimate, Estimator, GslibSystem, Kriging, LocalMeanResiduals, OnMissingSecondary, OnSingular,
    Policies, Quantity, SingularTest, Support, TrendVariance, VarianceReport,
};
use gslib_rs::parallel::try_map;
use gslib_rs::sample::{Sample, mean_value};
use gslib_rs::search::{OnTooFewData, SuperBlock};
use gslib_rs::simulation::Grid;

use crate::missing::MissingArgs;
use crate::{AppResult, Columns, GridArgs, ModelArgs, SearchArgs, TARGET_COLUMNS, TooFew};

/// `krige`'s modes.
#[derive(Debug, Args)]
pub(crate) struct KrigeArgs {
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Debug, Subcommand)]
enum Mode {
    /// Estimate at target locations (x, y, z in columns 1-3 of --targets).
    Points(PointsArgs),
    /// Estimate every node of a grid, x fastest (GSLIB kt3d `koption = 0`).
    Grid(GridModeArgs),
    /// Leave-one-out cross-validation of the data (GSLIB `koption = 1`).
    CrossValidate(ValidateArgs),
    /// Estimate the rows of another file with known values (GSLIB `koption = 2`).
    Jackknife(JackknifeArgs),
}

/// `--kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Kind {
    /// Simple kriging with a known mean (`--mean`; default: the data mean).
    Simple,
    /// Simple kriging with a locally varying mean (GSLIB `ktype = 2`).
    LocalMean,
    /// Ordinary kriging (unknown constant mean).
    Ordinary,
    /// Kriging with a polynomial trend (`--drift`).
    Trend,
    /// Kriging with an external drift (GSLIB `ktype = 3`), optionally with `--drift`.
    ExternalDrift,
}

/// A polynomial drift term (`--drift`), in GSLIB's `idrif` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Term {
    X,
    Y,
    Z,
    Xx,
    Yy,
    Zz,
    Xy,
    Xz,
    Yz,
}

impl Term {
    const fn library(self) -> DriftTerm {
        match self {
            Self::X => DriftTerm::X,
            Self::Y => DriftTerm::Y,
            Self::Z => DriftTerm::Z,
            Self::Xx => DriftTerm::Xx,
            Self::Yy => DriftTerm::Yy,
            Self::Zz => DriftTerm::Zz,
            Self::Xy => DriftTerm::Xy,
            Self::Xz => DriftTerm::Xz,
            Self::Yz => DriftTerm::Yz,
        }
    }
}

/// The data, the estimator, the model, the search and the policies: what
/// every mode shares.
#[derive(Debug, Args)]
struct Common {
    /// Conditioning data file.
    #[arg(long)]
    data: PathBuf,
    #[command(flatten)]
    columns: Columns,
    #[command(flatten)]
    missing: MissingArgs,
    /// Column of the data's secondary variable: the local mean (`--kind
    /// local-mean`) or the external drift (`--kind external-drift`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    secondary_column: Option<u16>,
    /// Kriging type.
    #[arg(long, value_enum, default_value_t = Kind::Ordinary)]
    kind: Kind,
    /// Known mean for `--kind simple` (default: the data mean).
    #[arg(long, allow_negative_numbers = true)]
    mean: Option<f64>,
    /// Polynomial drift terms, comma separated (`--kind trend|external-drift`).
    #[arg(long, value_enum, value_delimiter = ',')]
    drift: Vec<Term>,
    /// Estimate the trend instead of the variable (GSLIB `itrend = 1`).
    #[arg(long)]
    estimate_trend: bool,
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    search: SearchArgs,
    /// What to do where a target has fewer than --min-samples data.
    #[arg(long, value_enum, default_value_t = TooFew::Error)]
    on_too_few: TooFew,
    /// Code written for unestimated targets and missing values (GSLIB's UNEST).
    #[arg(long, default_value_t = -999.0, allow_negative_numbers = true)]
    unest: f64,
    /// Every GSLIB legacy policy: its singular test, unestimated nodes, drift
    /// frame and data rule, residuals, trend variance, block and
    /// cross-validation rules, raw variances (D-055 to D-063).
    #[arg(long)]
    gslib_compat: bool,
    /// Cell size `SX,SY,SZ` for GSLIB's drift frame and pivot test
    /// (`--gslib-compat` with drift terms outside `grid`; GSLIB's `xsiz ysiz zsiz`).
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 3,
        allow_negative_numbers = true
    )]
    cell_size: Option<Vec<f64>>,
    /// Output file.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, Args)]
struct PointsArgs {
    #[command(flatten)]
    common: Common,
    /// Target locations file (x, y, z in columns 1-3).
    #[arg(long)]
    targets: PathBuf,
    /// Column of the targets' secondary value (local mean or external drift).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    targets_secondary_column: Option<u16>,
}

#[derive(Debug, Args)]
struct GridModeArgs {
    #[command(flatten)]
    common: Common,
    #[command(flatten)]
    grid: GridArgs,
    /// Block kriging: `NX,NY,NZ` discretisation points per cell (GSLIB
    /// `nxdis nydis nzdis`); `1,1,1` is point kriging, as in GSLIB.
    #[arg(long, value_delimiter = ',')]
    block: Option<Vec<NonZeroUsize>>,
    /// Gridded file of the secondary variable, one row per node, x fastest.
    #[arg(long)]
    secondary_grid: Option<PathBuf>,
    /// Its column.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..), requires = "secondary_grid")]
    secondary_grid_column: u16,
}

#[derive(Debug, Args)]
struct ValidateArgs {
    #[command(flatten)]
    common: Common,
}

#[derive(Debug, Args)]
struct JackknifeArgs {
    #[command(flatten)]
    common: Common,
    /// File of targets with known values, read with the data's column flags.
    #[arg(long)]
    jackknife: PathBuf,
}

impl KrigeArgs {
    const fn common(&self) -> &Common {
        match &self.mode {
            Mode::Points(a) => &a.common,
            Mode::Grid(a) => &a.common,
            Mode::CrossValidate(a) => &a.common,
            Mode::Jackknife(a) => &a.common,
        }
    }

    /// The combinations clap cannot express: a message naming the conflict.
    ///
    /// # Errors
    /// The first conflicting combination of flags.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let c = self.common();
        let drift_kind = matches!(c.kind, Kind::Trend | Kind::ExternalDrift);
        if !c.drift.is_empty() && !drift_kind {
            return Err("--drift needs --kind trend or --kind external-drift".to_owned());
        }
        if c.kind == Kind::Trend && c.drift.is_empty() {
            return Err("--kind trend needs --drift".to_owned());
        }
        if c.estimate_trend && matches!(c.kind, Kind::Simple | Kind::LocalMean) {
            return Err(
                "--estimate-trend needs --kind ordinary, trend or external-drift \
                 (the simple-kriging trend is the known mean)"
                    .to_owned(),
            );
        }
        if c.mean.is_some() && c.kind != Kind::Simple {
            return Err("--mean is only used by --kind simple".to_owned());
        }
        let secondary = matches!(c.kind, Kind::LocalMean | Kind::ExternalDrift);
        let needs_data_column =
            c.kind == Kind::ExternalDrift || (c.kind == Kind::LocalMean && !c.gslib_compat);
        if needs_data_column && c.secondary_column.is_none() {
            return Err(format!(
                "--kind {} needs --secondary-column (the data's {})",
                kind_name(c.kind),
                if c.kind == Kind::LocalMean {
                    "local means"
                } else {
                    "external drift"
                }
            ));
        }
        if c.secondary_column.is_some() && !secondary {
            return Err("--secondary-column needs --kind local-mean or external-drift".to_owned());
        }
        let target_source = match &self.mode {
            Mode::Points(a) => a.targets_secondary_column.is_some(),
            Mode::Grid(a) => a.secondary_grid.is_some(),
            Mode::CrossValidate(_) | Mode::Jackknife(_) => c.secondary_column.is_some(),
        };
        if secondary && !target_source {
            return Err(match &self.mode {
                Mode::Points(_) => "this --kind needs --targets-secondary-column",
                Mode::Grid(_) => "this --kind needs --secondary-grid",
                Mode::CrossValidate(_) | Mode::Jackknife(_) => {
                    "this --kind needs --secondary-column"
                }
            }
            .to_owned());
        }
        if !secondary && target_source {
            return Err(
                "--targets-secondary-column and --secondary-grid need --kind local-mean or external-drift"
                    .to_owned(),
            );
        }
        if let Some(size) = &c.cell_size
            && !(size.len() == 3 && size.iter().all(|s| s.is_finite() && *s > 0.0))
        {
            return Err("--cell-size must be three positive numbers SX,SY,SZ".to_owned());
        }
        if let Mode::Grid(g) = &self.mode
            && g.block.as_ref().is_some_and(|b| b.len() != 3)
        {
            return Err("--block must be three counts NX,NY,NZ".to_owned());
        }
        Ok(())
    }
}

const fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Simple => "simple",
        Kind::LocalMean => "local-mean",
        Kind::Ordinary => "ordinary",
        Kind::Trend => "trend",
        Kind::ExternalDrift => "external-drift",
    }
}

/// The data, their secondary values (aligned, all `None` without a column)
/// and their search index.
struct Data {
    samples: Vec<Sample>,
    secondary: Vec<Option<f64>>,
}

fn read_data(c: &Common) -> AppResult<Data> {
    let (file, present) = crate::read_present(&c.data, c.columns, &c.missing)?;
    let secondary = match c.secondary_column {
        None => vec![None; present.samples().len()],
        Some(col) => {
            let values = file.extract(Columns::zero_based(col), &c.missing.extraction()?)?;
            present
                .rows()
                .iter()
                .map(|&r| values.get(r).copied().flatten())
                .collect()
        }
    };
    Ok(Data {
        samples: present.into_samples(),
        secondary,
    })
}

/// The GSLIB-compatibility choices, or gslib-rs's defaults.
struct Choices {
    compat: bool,
    /// GSLIB's cell size, for its drift frame and pivot test.
    cell: Option<[f64; 3]>,
}

impl Choices {
    fn cell(&self, drift: bool) -> AppResult<[f64; 3]> {
        match (self.cell, drift) {
            (Some(cell), _) => Ok(cell),
            // Without drift terms GSLIB's matrix does not use the cell.
            (None, false) => Ok([1.0; 3]),
            (None, true) => Err(
                "--gslib-compat with drift terms needs --cell-size (GSLIB's xsiz ysiz zsiz)".into(),
            ),
        }
    }
}

/// The kriging configuration the flags describe.
fn kriging(
    c: &Common,
    samples: &[Sample],
    support: Support,
    choices: &Choices,
) -> AppResult<Kriging> {
    let compat = choices.compat;
    let terms: Vec<DriftTerm> = c.drift.iter().map(|t| t.library()).collect();
    let has_drift = !terms.is_empty();
    let frame = if compat {
        DriftFrame::GslibLocal {
            cell_size: choices.cell(has_drift)?,
        }
    } else {
        DriftFrame::Centred
    };
    let data_rule = if compat {
        DriftDataRule::GslibUnestimated
    } else {
        DriftDataRule::Solve
    };
    let on_missing = if compat {
        OnMissingSecondary::Unestimated
    } else {
        OnMissingSecondary::Error
    };
    let quantity = match (c.estimate_trend, compat) {
        (false, _) => Quantity::Value,
        (true, false) => Quantity::Trend(TrendVariance::Error),
        (true, true) => Quantity::Trend(TrendVariance::Gslib),
    };
    let drift = || -> AppResult<Drift> {
        Ok(Drift::new(DriftBasis::new(&terms), frame, data_rule)?.estimating(quantity))
    };
    let estimator = match c.kind {
        Kind::Simple => Estimator::Simple {
            mean: match c.mean {
                Some(m) => m,
                None => mean_value(samples).ok_or("no data to compute the mean from")?,
            },
            model: c.model.covariance()?,
        },
        Kind::LocalMean => Estimator::LocalMean {
            model: c.model.covariance()?,
            residuals: if compat {
                LocalMeanResiduals::GslibTargetMean
            } else {
                LocalMeanResiduals::DataMeans
            },
            on_missing,
        },
        Kind::Ordinary | Kind::Trend => Estimator::Ordinary {
            model: c.model.variogram()?,
            drift: drift()?,
        },
        Kind::ExternalDrift => Estimator::Ordinary {
            model: c.model.variogram()?,
            drift: drift()?.with_external(on_missing),
        },
    };
    let policies = if compat {
        if !c.search.radius.is_finite() {
            return Err("--gslib-compat needs a finite --radius (GSLIB's resc)".into());
        }
        Policies {
            on_singular: OnSingular::Unestimated,
            singular_test: SingularTest::GslibPivot(GslibSystem::new(
                choices.cell(has_drift)?,
                c.search.radius,
            )?),
            variance: VarianceReport::Raw,
        }
    } else {
        Policies::default()
    };
    Ok(Kriging::new(estimator, support, policies)?)
}

const fn on_too_few(c: &Common) -> OnTooFewData {
    match (c.gslib_compat, c.on_too_few) {
        (true, _) | (false, TooFew::Unestimated) => OnTooFewData::Unestimated,
        (false, TooFew::Error) => OnTooFewData::Error,
    }
}

const fn exclusion(c: &Common) -> CrossValidationExclusion {
    if c.gslib_compat {
        CrossValidationExclusion::GslibCoincident
    } else {
        CrossValidationExclusion::OwnRow
    }
}

/// Map `f` over `items` in parallel; the first error in item order names
/// its item (D-056: a singular system names its target).
fn map_targets<I: Sync, T: Send>(
    items: &[I],
    name: impl Fn(usize, &I) -> String + Sync,
    f: impl Fn(&I) -> gslib_rs::Result<T> + Sync,
) -> AppResult<Vec<T>> {
    let indexed: Vec<(usize, &I)> = items.iter().enumerate().collect();
    let results = try_map(&indexed, |&(i, item)| Ok(f(item).map_err(|e| (i, e))))?;
    results
        .into_iter()
        .map(|r| {
            r.map_err(|(i, e)| {
                let item = items.get(i).map_or_else(String::new, |it| name(i, it));
                format!("{item}: {e}").into()
            })
        })
        .collect()
}

fn point_name(i: usize, p: &Point3) -> String {
    format!("target {} at ({}, {}, {})", i + 1, p.x, p.y, p.z)
}

/// Run `krige`.
pub(crate) fn run(args: &KrigeArgs) -> AppResult {
    match &args.mode {
        Mode::Points(a) => points(a),
        Mode::Grid(a) => grid(a),
        Mode::CrossValidate(a) => cross_validate(a),
        Mode::Jackknife(a) => jackknife(a),
    }
}

fn columns_of(estimates: &[Option<Estimate>]) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    (
        estimates.iter().map(|e| e.map(|e| e.value)).collect(),
        estimates.iter().map(|e| e.map(|e| e.variance)).collect(),
    )
}

fn points(a: &PointsArgs) -> AppResult {
    let c = &a.common;
    let data = read_data(c)?;
    let index = SuperBlock::new(&data.samples);
    let targets_file = read_gslib(&a.targets)?;
    let targets = TARGET_COLUMNS.points(&targets_file)?;
    let target_secondary: Vec<Option<f64>> = match a.targets_secondary_column {
        None => vec![None; targets.len()],
        Some(col) => targets_file.extract(Columns::zero_based(col), &c.missing.extraction()?)?,
    };
    let choices = Choices {
        compat: c.gslib_compat,
        cell: cell_size(c),
    };
    let kriging = kriging(c, &data.samples, Support::Point, &choices)?;
    let search = c.search.search()?;
    let estimation = Estimation {
        kriging: &kriging,
        search: &search,
        on_too_few: on_too_few(c),
    };
    let pairs: Vec<(Point3, Option<f64>)> = targets.into_iter().zip(target_secondary).collect();
    let estimates = map_targets(
        &pairs,
        |i, (p, _)| point_name(i, p),
        |&(t, s)| estimate_at_with(estimation, &index, &data.secondary, t, s),
    )?;
    let code = MissingCode::new(c.unest)?;
    let (value, variance) = columns_of(&estimates);
    let out = targets_file
        .with_optional_column("estimate", &value, code)?
        .with_optional_column("variance", &variance, code)?;
    write_gslib(&c.out, &out)?;
    Ok(())
}

fn cell_size(c: &Common) -> Option<[f64; 3]> {
    c.cell_size
        .as_deref()
        .and_then(|v| <[f64; 3]>::try_from(v).ok())
}

fn grid(a: &GridModeArgs) -> AppResult {
    let c = &a.common;
    let data = read_data(c)?;
    let index = SuperBlock::new(&data.samples);
    let g: Grid = a.grid.grid()?;
    let spacing = [
        a.grid.grid_x.spacing,
        a.grid.grid_y.spacing,
        a.grid.grid_z.spacing,
    ];
    let coincidence = if c.gslib_compat {
        BlockCoincidence::Gslib
    } else {
        BlockCoincidence::Model
    };
    let support = match a.block.as_deref() {
        Some(&[nx, ny, nz]) if [nx, ny, nz].iter().any(|n| n.get() > 1) => {
            Support::Block(BlockSupport::new(spacing, [nx, ny, nz], coincidence)?)
        }
        // 1,1,1 is point kriging in GSLIB (docs/spec/kt3d.md, implementers' notes).
        _ => Support::Point,
    };
    let choices = Choices {
        compat: c.gslib_compat,
        cell: cell_size(c).or(Some(spacing)),
    };
    let kriging = kriging(c, &data.samples, support, &choices)?;
    let search = c.search.search()?;
    let estimation = Estimation {
        kriging: &kriging,
        search: &search,
        on_too_few: on_too_few(c),
    };
    let nodes = g.nodes();
    let node_secondary: Vec<Option<f64>> = match &a.secondary_grid {
        None => vec![None; nodes.len()],
        Some(path) => {
            let file = read_gslib(path)?;
            let values = file.extract(
                Columns::zero_based(a.secondary_grid_column),
                &c.missing.extraction()?,
            )?;
            if values.len() != nodes.len() {
                return Err(format!(
                    "{}: {} rows for a grid of {} nodes",
                    path.display(),
                    values.len(),
                    nodes.len()
                )
                .into());
            }
            values
        }
    };
    let pairs: Vec<(Point3, Option<f64>)> = nodes.into_iter().zip(node_secondary).collect();
    let estimates = map_targets(
        &pairs,
        |i, (p, _)| format!("node {} at ({}, {}, {})", i + 1, p.x, p.y, p.z),
        |&(t, s)| estimate_at_with(estimation, &index, &data.secondary, t, s),
    )?;
    let code = MissingCode::new(c.unest)?;
    let (value, variance) = columns_of(&estimates);
    let out = crate::grid_table("gslib-rs krige grid", &g)?
        .with_optional_column("estimate", &value, code)?
        .with_optional_column("variance", &variance, code)?;
    write_gslib(&c.out, &out)?;
    Ok(())
}

/// The validation table: X Y Z true estimate variance error.
fn validation_table(title: &str, results: &[Validated], code: MissingCode) -> AppResult<GslibData> {
    let coordinates = results
        .iter()
        .flat_map(|v| [v.location.x, v.location.y, v.location.z])
        .collect();
    let base = GslibData::new(
        title,
        vec!["X".to_owned(), "Y".to_owned(), "Z".to_owned()],
        coordinates,
    )?;
    let column = |f: &dyn Fn(&Validated) -> Option<f64>| -> Vec<Option<f64>> {
        results.iter().map(f).collect()
    };
    Ok(base
        .with_optional_column("true", &column(&|v| v.truth), code)?
        .with_optional_column("estimate", &column(&|v| v.estimate.map(|e| e.value)), code)?
        .with_optional_column(
            "variance",
            &column(&|v| v.estimate.map(|e| e.variance)),
            code,
        )?
        .with_optional_column("error", &column(&Validated::error), code)?)
}

/// Writes the summary (D-062) to stderr.
fn report(results: &[Validated]) -> AppResult {
    use std::io::Write as _;
    let mut err = std::io::stderr().lock();
    match summarize(results) {
        Some(s) => writeln!(
            err,
            "{} of {} targets with an error: mean error {}, mean absolute error {}, \
             mean squared error {}",
            s.count,
            results.len(),
            s.mean_error,
            s.mean_absolute_error,
            s.mean_squared_error
        )?,
        None => writeln!(err, "no target has both an estimate and a true value")?,
    }
    Ok(())
}

fn cross_validate(a: &ValidateArgs) -> AppResult {
    let c = &a.common;
    let data = read_data(c)?;
    let index = SuperBlock::new(&data.samples);
    let choices = Choices {
        compat: c.gslib_compat,
        cell: cell_size(c),
    };
    let kriging = kriging(c, &data.samples, Support::Point, &choices)?;
    let search = c.search.search()?;
    let estimation = Estimation {
        kriging: &kriging,
        search: &search,
        on_too_few: on_too_few(c),
    };
    let rows: Vec<usize> = (0..data.samples.len()).collect();
    let results = map_targets(
        &rows,
        |_, &r| {
            data.samples.get(r).map_or_else(String::new, |s| {
                format!("datum {} at {:?}", r + 1, s.location())
            })
        },
        |&r| cross_validate_row(estimation, &index, &data.secondary, r, exclusion(c)),
    )?;
    let code = MissingCode::new(c.unest)?;
    write_gslib(
        &c.out,
        &validation_table("gslib-rs krige cross-validate", &results, code)?,
    )?;
    report(&results)
}

fn jackknife(a: &JackknifeArgs) -> AppResult {
    let c = &a.common;
    let data = read_data(c)?;
    let index = SuperBlock::new(&data.samples);
    let file = read_gslib(&a.jackknife)?;
    let locations = c.columns.points(&file)?;
    let policy = c.missing.extraction()?;
    let truth = file.extract(Columns::zero_based(c.columns.value), &policy)?;
    let secondary: Vec<Option<f64>> = match c.secondary_column {
        None => vec![None; locations.len()],
        Some(col) => file.extract(Columns::zero_based(col), &policy)?,
    };
    let targets: Vec<JackknifeTarget> = locations
        .iter()
        .zip(truth)
        .zip(secondary)
        .map(|((&location, truth), secondary)| JackknifeTarget {
            location,
            truth,
            secondary,
        })
        .collect();
    let choices = Choices {
        compat: c.gslib_compat,
        cell: cell_size(c),
    };
    let kriging = kriging(c, &data.samples, Support::Point, &choices)?;
    let search = c.search.search()?;
    let estimation = Estimation {
        kriging: &kriging,
        search: &search,
        on_too_few: on_too_few(c),
    };
    let results = map_targets(
        &targets,
        |i, t| point_name(i, &t.location),
        |&t| jackknife_target(estimation, &index, &data.secondary, t, exclusion(c)),
    )?;
    let code = MissingCode::new(c.unest)?;
    write_gslib(
        &c.out,
        &validation_table("gslib-rs krige jackknife", &results, code)?,
    )?;
    report(&results)
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    fn parse(args: &[&str]) -> Result<crate::Cli, clap::Error> {
        crate::Cli::try_parse_from(["gslib-rs", "krige"].iter().chain(args).chain(&[
            "--data",
            "d",
            "--out",
            "o",
            "--structure",
            "sph:1:10",
        ]))
    }

    fn validate(args: &[&str]) -> Result<(), String> {
        let cli = parse(args).map_err(|e| e.to_string())?;
        match cli.command {
            crate::Command::Krige(k) => k.validate(),
            crate::Command::Variogram(_) | crate::Command::Sgsim(_) | crate::Command::Sisim(_) => {
                Err("not krige".to_owned())
            }
        }
    }

    /// K23 (D-065): the combinations the spec names are rejected.
    #[test]
    fn conflicting_flags_are_rejected() {
        let pts = ["points", "--targets", "t"];
        let with = |extra: &[&'static str]| [pts.as_slice(), extra].concat();
        assert!(
            validate(&with(&["--kind", "ordinary", "--drift", "x"])).is_err(),
            "drift with OK"
        );
        assert!(
            validate(&with(&["--kind", "trend"])).is_err(),
            "trend without drift"
        );
        assert!(
            validate(&with(&["--kind", "trend", "--drift", "x,y"])).is_ok(),
            "trend"
        );
        assert!(
            validate(&with(&["--kind", "simple", "--estimate-trend"])).is_err(),
            "trend of SK"
        );
        assert!(
            validate(&with(&[
                "--kind",
                "external-drift",
                "--secondary-column",
                "5"
            ]))
            .is_err(),
            "no target secondary"
        );
        assert!(
            validate(&with(&[
                "--kind",
                "external-drift",
                "--secondary-column",
                "5",
                "--targets-secondary-column",
                "4"
            ]))
            .is_ok(),
            "external drift at points"
        );
        assert!(validate(&with(&["--mean", "2"])).is_err(), "mean for OK");
        // --secondary-grid only exists for `grid`.
        assert!(
            parse(&with(&["--secondary-grid", "g"])).is_err(),
            "secondary grid at points"
        );
        assert!(
            parse(&["grid", "--grid-x", "3:0:1", "--secondary-grid", "g"]).is_ok(),
            "secondary grid for grid"
        );
        assert!(
            parse(&["cross-validate", "--block", "2,2,1"]).is_err(),
            "blocks only on a grid"
        );
    }
}
