//! `sgsim`: GSLIB `sgsim` on the command line (`docs/spec/sgsim.md` step 8,
//! D-095, D-098).
//!
//! - **Transform** (D-092): the data, in their own units, are turned into
//!   normal scores by GSLIB `sgsim`'s table, one row per datum weighted by
//!   `--weight-col` (GSLIB `iwt`), or per row of a reference distribution
//!   (`--reference`, GSLIB `ismooth = 1`). Each realization is
//!   back-transformed with the tails towards `--zmin` and `--zmax`
//!   (`--lower-tail`, `--upper-tail`); without a bound it is clamped to the
//!   table's end, gslib-rs's own option. `--write-table` writes the table.
//!   With `--no-transform` the data are normal scores, and so is the output.
//! - **Kriging** (GSLIB `ktype`): simple kriging around 0 (the default) or
//!   ordinary kriging (`--kriging`), a locally varying mean
//!   (`--local-mean`), an external drift (`--drift`) or collocated
//!   cokriging (`--secondary`, `--correlation`, `--varred`). Each grid file
//!   selects its kriging type, and is refused with `--kriging` or another
//!   grid (D-098).
//! - **Columns** (D-098): every value column read (the data's, a grid's,
//!   the data's drift and the reference distribution's) passes the
//!   sentinel guard, `--tmin`/`--tmax` and the non-finite policies, as the
//!   data's values always have; a value missing from a grid is then an
//!   error naming the node (GSLIB reads every grid value as a number). The
//!   weight columns are read as numbers, as GSLIB.
//! - **Policies:** `--gslib-compat` selects every GSLIB legacy policy of the
//!   kernel and the transform, GSLIB's node-table limits and, with
//!   `--assign-data`, the two-part search's (D-095, as `sisim`'s).
//!
//! Realization `i` runs on stream `i` of `--seed` (D-037), its path
//! positions planned in parallel (D-069); a failure names its realization.
//! It writes `sim_i`, with `--unest` where a node is unestimated (which only
//! the legacy too-few-data policy allows). Under ordinary kriging or an
//! external drift, each realization's count of nodes that GSLIB's rules
//! solved another way (D-087, D-090; SG39) is printed on standard output in
//! realization order.

use std::io::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};
use gslib_rs::io::{GslibData, MissingCode, read_gslib, write_gslib};
use gslib_rs::model::CovarianceModel;
use gslib_rs::parallel::{gaussian_realization, realizations};
use gslib_rs::random::open_uniforms;
use gslib_rs::sample::Sample;
use gslib_rs::search::{OnSharedNode, OutsideGrid, SearchOrder, TableExtent};
use gslib_rs::simulation::{
    Collocated, ExternalDrift, GSLIB_ORDINARY_MIN_NEIGHBOURS, GaussianConditioning, GaussianConfig,
    GaussianKriging, GaussianPolicies, GaussianReport, GaussianSearch, GaussianSimulation,
    GaussianTransform, Grid, LocalMean, LocalMeanUnits,
};
use gslib_rs::transform::{ScorePolicies, ScoreTransform, Tail};

use crate::missing::MissingArgs;
use crate::sisim::{TailSpec, parse_tail};
use crate::{
    AppResult, Columns, ConditioningArgs, GridArgs, ModelArgs, RealizationArgs, SearchArgs,
    grid_table, read_present, realization_path,
};

/// GSLIB `sgsim`'s covariance-table limits (`SGSIM.INC`: `MAXCTX = MAXCTY =
/// 71`, `MAXCTZ = 1`).
const GSLIB_TABLE: TableExtent = TableExtent::Gslib { max: [71, 71, 1] };

#[derive(Debug, Args)]
pub(crate) struct SgsimArgs {
    /// Conditioning data file, in the data's units (normal scores with
    /// --no-transform); without one the simulation is unconditional.
    #[arg(long)]
    data: Option<PathBuf>,
    #[command(flatten)]
    columns: Columns,
    /// Column of the data's declustering weights for the transformation
    /// table (GSLIB `iwt`; default: equal weights).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..), requires = "data")]
    weight_col: Option<u16>,
    #[command(flatten)]
    missing: MissingArgs,
    #[command(flatten)]
    grid: GridArgs,
    #[command(flatten)]
    conditioning: ConditioningArgs,
    /// Normal-score variogram model (its sill should be 1).
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    search: SearchArgs,
    #[command(flatten)]
    realizations: RealizationArgs,
    /// Multiple-grid simulation with N levels (GSLIB `mults = 1`, `nmult`).
    #[arg(long)]
    multiple_grid: Option<NonZeroUsize>,
    /// Code written where a node is unestimated (GSLIB's `UNEST`).
    #[arg(long, default_value_t = -99.0, allow_negative_numbers = true)]
    unest: f64,
    /// Every GSLIB legacy policy (D-095): two data at a node keep the later,
    /// `ksol`'s singular test with the prior, negative variances taken as
    /// 0, nodes with too few data unestimated, data outside the grid in the
    /// edge cell, external drift's variance without its multipliers, the
    /// last secondary grid reused, cokriging with nothing found ignoring the
    /// secondary, the transform's tie scores, dropped weights and end
    /// scores, GSLIB's node-table limits and, with --assign-data, the
    /// two-part search's (overriding --on-shared-node, --outside-grid and
    /// --node-table).
    #[arg(long)]
    gslib_compat: bool,
    #[command(flatten)]
    transform: TransformArgs,
    #[command(flatten)]
    krige: KrigingArgs,
}

/// The normal-score transform's flags (D-092).
#[derive(Debug, Args)]
#[command(next_help_heading = "Transform")]
struct TransformArgs {
    /// No normal-score transform: the data are normal scores, and so are
    /// the realizations.
    #[arg(
        long,
        conflicts_with_all = [
            "weight_col", "reference", "zmin", "zmax", "lower_tail", "upper_tail", "write_table",
        ]
    )]
    no_transform: bool,
    /// Reference distribution for the transformation table, in place of the
    /// data (GSLIB `ismooth = 1`, `smthfl`), trimmed as the data.
    #[arg(long, conflicts_with = "weight_col")]
    reference: Option<PathBuf>,
    /// Column of the reference values (GSLIB `isvr`).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u16).range(1..), requires = "reference")]
    reference_value_col: u16,
    /// Column of their weights (GSLIB `iswt`; default: equal weights).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..), requires = "reference")]
    reference_weight_col: Option<u16>,
    /// Lower bound of the back-transform (GSLIB `zmin`; default: clamp to
    /// the table's smallest value).
    #[arg(long, allow_negative_numbers = true)]
    zmin: Option<f64>,
    /// Upper bound of the back-transform (GSLIB `zmax`; default: clamp to
    /// the table's largest value).
    #[arg(long, allow_negative_numbers = true)]
    zmax: Option<f64>,
    /// Below the table, towards --zmin: `linear` (the default) or
    /// `power:OMEGA` (GSLIB `ltail ltpar`).
    #[arg(long, value_parser = parse_tail, requires = "zmin")]
    lower_tail: Option<TailSpec>,
    /// Above the table, towards --zmax: `linear` (the default),
    /// `power:OMEGA` or `hyperbolic:OMEGA` (GSLIB `utail utpar`).
    #[arg(long, value_parser = parse_tail, requires = "zmax")]
    upper_tail: Option<TailSpec>,
    /// Write the transformation table, a value and its normal score per
    /// row, to this file (GSLIB `transfl`).
    #[arg(long)]
    write_table: Option<PathBuf>,
}

/// The kriging's flags (GSLIB `ktype`, D-098).
#[derive(Debug, Args)]
#[command(next_help_heading = "Kriging")]
struct KrigingArgs {
    /// Simple kriging around 0 (the default) or ordinary kriging (GSLIB
    /// `ktype` 0, 1); --local-mean, --drift and --secondary select their
    /// own.
    #[arg(long, value_enum)]
    kriging: Option<KrigingKind>,
    /// Locally varying mean, one row per node, x fastest (GSLIB `ktype =
    /// 2`, `lvmfl`).
    #[arg(long, conflicts_with_all = ["kriging", "drift", "secondary"])]
    local_mean: Option<PathBuf>,
    /// Column of the local mean (GSLIB `icollvm`).
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..), requires = "local_mean")]
    local_mean_col: u16,
    /// The local mean's units.
    #[arg(long, value_enum, default_value_t = MeanUnits::Data, requires = "local_mean")]
    local_mean_units: MeanUnits,
    /// External drift, one row per node, x fastest (GSLIB `ktype = 3`,
    /// `lvmfl`).
    #[arg(long, conflicts_with_all = ["kriging", "secondary"])]
    drift: Option<PathBuf>,
    /// Column of the external drift (GSLIB `icollvm`).
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..), requires = "drift")]
    drift_col: u16,
    /// Column of the data file holding each datum's drift (GSLIB `isecvr`;
    /// default: its cell's).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..), requires_all = ["drift", "data"])]
    data_drift_col: Option<u16>,
    /// Secondary variable for collocated cokriging: one grid of one row per
    /// node, x fastest, or one grid per realization one after another
    /// (GSLIB `ktype = 4`, `lvmfl`).
    #[arg(long, conflicts_with = "kriging", requires = "correlation")]
    secondary: Option<PathBuf>,
    /// Column of the secondary variable (GSLIB `icollvm`).
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..), requires = "secondary")]
    secondary_col: u16,
    /// Correlation of the variable with the secondary's normal scores
    /// (GSLIB `colocorr`).
    #[arg(long, allow_negative_numbers = true, requires = "secondary")]
    correlation: Option<f64>,
    /// Variance reduction factor of the secondary's normal scores (GSLIB
    /// `varred`).
    #[arg(long, default_value_t = 1.0, requires = "secondary")]
    varred: f64,
}

/// `--kriging`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum KrigingKind {
    /// Simple kriging around 0, the normal scores' mean.
    Simple,
    /// Ordinary kriging, with GSLIB's simple kriging below 4 data and nodes.
    Ordinary,
}

/// `--local-mean-units`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum MeanUnits {
    /// The data's: scored like a datum (GSLIB).
    Data,
    /// Normal scores, used as they are.
    NormalScores,
}

impl SgsimArgs {
    /// The combinations clap cannot express: a message naming the conflict.
    ///
    /// # Errors
    /// The first conflicting combination of flags.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let t = &self.transform;
        if self.data.is_none() && !t.no_transform && t.reference.is_none() {
            return Err(
                "without --data there are no data for the transformation table: \
                 give --reference, or --no-transform"
                    .to_owned(),
            );
        }
        for (flag, tail) in [
            ("--lower-tail", t.lower_tail),
            ("--upper-tail", t.upper_tail),
        ] {
            if tail == Some(TailSpec::Tabulated) {
                return Err(format!(
                    "{flag}: sgsim's tails are linear, power and hyperbolic, not tabulated"
                ));
            }
        }
        if matches!(t.lower_tail, Some(TailSpec::Hyperbolic(_))) {
            return Err("hyperbolic is an --upper-tail option only".to_owned());
        }
        Ok(())
    }

    /// The kernel's policies: GSLIB's under `--gslib-compat`.
    fn policies(&self) -> GaussianPolicies {
        if self.gslib_compat {
            GaussianPolicies::gslib()
        } else {
            GaussianPolicies::default()
        }
    }

    /// The searches: the data search or the two-part search, and the node
    /// search with the data search's ellipsoid and octant limit, as in
    /// GSLIB; GSLIB's legacy policies under `--gslib-compat`.
    fn gaussian_search(&self) -> AppResult<GaussianSearch> {
        let c = self.conditioning;
        let compat = self.gslib_compat;
        let conditioning = if c.assign_data {
            let (shared, outside) = if compat {
                (OnSharedNode::KeepClosest, OutsideGrid::ClampToEdge)
            } else {
                c.two_part()
            };
            GaussianConditioning::AssignToNodes { shared, outside }
        } else {
            GaussianConditioning::Search(self.search.search()?)
        };
        Ok(GaussianSearch {
            conditioning,
            nodes: self.search.ellipsoid()?,
            max_nodes: self.grid.max_nodes,
            node_octants: self.search.per_octant,
            extent: if compat { GSLIB_TABLE } else { c.extent() },
            multiple_grid: self.multiple_grid.map(NonZeroUsize::get),
            order: SearchOrder::Total,
        })
    }
}

/// The data and the columns read with them, one entry per present sample.
#[derive(Debug)]
struct Data {
    title: String,
    samples: Vec<Sample>,
    /// The declustering weights (GSLIB `iwt`).
    weights: Option<Vec<f64>>,
    /// The external drift (GSLIB `isecvr`).
    drift: Option<Vec<Option<f64>>>,
}

impl Data {
    fn read(args: &SgsimArgs) -> AppResult<Self> {
        let Some(path) = &args.data else {
            return Ok(Self {
                title: "sgsim".to_owned(),
                samples: Vec::new(),
                weights: None,
                drift: None,
            });
        };
        let (file, present) = read_present(path, args.columns, &args.missing)?;
        let weights = match args.weight_col {
            Some(c) => Some(at_rows(
                &file.column(Columns::zero_based(c))?,
                present.rows(),
                path,
            )?),
            None => None,
        };
        let drift = match args.krige.data_drift_col {
            Some(c) => Some(at_rows(
                &column(&file, path, c, &args.missing)?,
                present.rows(),
                path,
            )?),
            None => None,
        };
        Ok(Self {
            title: file.title().to_owned(),
            samples: present.into_samples(),
            weights,
            drift,
        })
    }
}

/// `path: message`, for errors that do not name their file.
fn at(path: &Path) -> impl Fn(String) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

/// A library error, prefixed with the file it came from.
fn in_file(path: &Path) -> impl Fn(gslib_rs::Error) -> String + '_ {
    move |e| at(path)(e.to_string())
}

/// `column`'s entries at the given rows (the present samples').
fn at_rows<T: Copy>(column: &[T], rows: &[usize], path: &Path) -> AppResult<Vec<T>> {
    rows.iter()
        .map(|&row| column.get(row).copied())
        .collect::<Option<Vec<T>>>()
        .ok_or_else(|| at(path)("a sample's row is missing from its column".to_owned()).into())
}

/// A value column (1-based) behind the sentinel guard, trimmed and with the
/// non-finite policies, as the data's values (D-098).
fn column(
    file: &GslibData,
    path: &Path,
    col: u16,
    missing: &MissingArgs,
) -> AppResult<Vec<Option<f64>>> {
    let index = Columns::zero_based(col);
    missing.guard(file, index).map_err(at(path))?;
    Ok(file
        .extract(index, &missing.extraction()?)
        .map_err(in_file(path))?)
}

/// A grid file's column, one row per node.
fn grid_column(
    path: &Path,
    col: u16,
    missing: &MissingArgs,
    grid: &Grid,
) -> AppResult<Vec<Option<f64>>> {
    let values = column(&read_gslib(path)?, path, col, missing)?;
    if values.len() == grid.len() {
        Ok(values)
    } else {
        Err(at(path)(format!(
            "{} rows, but the grid has {} nodes; give one row per node, x fastest",
            values.len(),
            grid.len()
        ))
        .into())
    }
}

/// The secondary grids: the column cut into whole grids, one after
/// another. A partial grid is an error (GSLIB would mix it with the
/// previous grid, `SGSIM.FOR` l. 790).
fn secondary_grids(
    path: &Path,
    col: u16,
    missing: &MissingArgs,
    grid: &Grid,
) -> AppResult<Vec<Vec<Option<f64>>>> {
    let values = column(&read_gslib(path)?, path, col, missing)?;
    let nodes = grid.len();
    let whole = NonZeroUsize::new(nodes)
        .is_some_and(|n| values.chunks_exact(n.get()).remainder().is_empty());
    if values.is_empty() || !whole {
        return Err(at(path)(format!(
            "{} rows is not a whole number of grids of {nodes} nodes",
            values.len()
        ))
        .into());
    }
    Ok(values.chunks_exact(nodes).map(<[_]>::to_vec).collect())
}

/// The kriging the flags select, its grids read and checked.
fn kriging(args: &SgsimArgs, grid: &Grid, data: &Data) -> AppResult<GaussianKriging> {
    let k = &args.krige;
    if let Some(path) = &k.local_mean {
        let values = grid_column(path, k.local_mean_col, &args.missing, grid)?;
        let units = match k.local_mean_units {
            MeanUnits::Data => LocalMeanUnits::Data,
            MeanUnits::NormalScores => LocalMeanUnits::NormalScores,
        };
        return Ok(GaussianKriging::LocalMean(
            LocalMean::new(&values, units).map_err(in_file(path))?,
        ));
    }
    if let Some(path) = &k.drift {
        let values = grid_column(path, k.drift_col, &args.missing, grid)?;
        return Ok(GaussianKriging::ExternalDrift(
            ExternalDrift::new(&values, data.drift.as_deref()).map_err(in_file(path))?,
        ));
    }
    if let (Some(path), Some(correlation)) = (&k.secondary, k.correlation) {
        let grids = secondary_grids(path, k.secondary_col, &args.missing, grid)?;
        let collocated = Collocated::new(&grids, correlation, k.varred).map_err(in_file(path))?;
        // Every realization has its grid, checked before any runs.
        if let Some(last) = args.realizations.nsim.checked_sub(1) {
            collocated
                .grid_for(last, args.policies().too_few_grids)
                .map_err(in_file(path))?;
        }
        return Ok(GaussianKriging::Collocated(collocated));
    }
    Ok(match k.kriging {
        Some(KrigingKind::Ordinary) => GaussianKriging::Ordinary,
        Some(KrigingKind::Simple) | None => GaussianKriging::Simple,
    })
}

/// The normal-score transform, or none under `--no-transform`.
fn transform(args: &SgsimArgs, data: &Data) -> AppResult<Option<GaussianTransform>> {
    let t = &args.transform;
    if t.no_transform {
        return Ok(None);
    }
    let policies = if args.gslib_compat {
        ScorePolicies::gslib()
    } else {
        ScorePolicies::default()
    };
    let scores = if let Some(path) = &t.reference {
        let (values, weights) = reference(path, t, &args.missing)?;
        ScoreTransform::new(&values, weights.as_deref(), policies).map_err(in_file(path))?
    } else {
        let values: Vec<f64> = data.samples.iter().map(Sample::value).collect();
        let named = |e: gslib_rs::Error| {
            args.data
                .as_deref()
                .map_or_else(|| e.to_string(), |path| at(path)(e.to_string()))
        };
        ScoreTransform::new(&values, data.weights.as_deref(), policies).map_err(named)?
    };
    let lower = match (t.zmin, t.lower_tail) {
        (None, _) => Tail::Clamp,
        (Some(bound), None | Some(TailSpec::Linear)) => Tail::Linear(bound),
        (Some(bound), Some(TailSpec::Power(omega))) => Tail::Power { bound, omega },
        (Some(_), Some(TailSpec::Tabulated | TailSpec::Hyperbolic(_))) => {
            return Err("--lower-tail is linear or power:OMEGA".into());
        }
    };
    let upper = match (t.zmax, t.upper_tail) {
        (None, _) => Tail::Clamp,
        (Some(bound), None | Some(TailSpec::Linear)) => Tail::Linear(bound),
        (Some(bound), Some(TailSpec::Power(omega))) => Tail::Power { bound, omega },
        (Some(max), Some(TailSpec::Hyperbolic(omega))) => Tail::Hyperbolic { omega, max },
        (Some(_), Some(TailSpec::Tabulated)) => {
            return Err("--upper-tail is linear, power:OMEGA or hyperbolic:OMEGA".into());
        }
    };
    Ok(Some(GaussianTransform::new(scores, lower, upper)?))
}

/// The reference distribution's values, trimmed as the data (GSLIB trims
/// them with `tmin`/`tmax`, `SGSIM.FOR` l. 359), and their weights, read as
/// numbers (GSLIB `iswt`).
fn reference(
    path: &Path,
    t: &TransformArgs,
    missing: &MissingArgs,
) -> AppResult<(Vec<f64>, Option<Vec<f64>>)> {
    let file = read_gslib(path)?;
    let values = column(&file, path, t.reference_value_col, missing)?;
    let (rows, kept): (Vec<usize>, Vec<f64>) = values
        .iter()
        .enumerate()
        .filter_map(|(row, v)| v.map(|v| (row, v)))
        .unzip();
    let weights = match t.reference_weight_col {
        Some(c) => Some(at_rows(&file.column(Columns::zero_based(c))?, &rows, path)?),
        None => None,
    };
    Ok((kept, weights))
}

/// The configuration the flags document.
fn config(
    args: &SgsimArgs,
    model: CovarianceModel,
    grid: &Grid,
    data: &Data,
) -> AppResult<GaussianConfig> {
    let config = GaussianConfig::new(model, kriging(args, grid, data)?, args.policies());
    Ok(match transform(args, data)? {
        Some(t) => config.with_transform(t),
        None => config,
    })
}

/// The transformation table as a GSLIB file: a value and its normal score
/// per row, ascending (GSLIB's `transfl` has the same two columns, without
/// a header).
fn table_file(transform: &GaussianTransform) -> AppResult<GslibData> {
    let values = transform
        .scores()
        .table()
        .pairs()
        .flat_map(<[f64; 2]>::from)
        .collect();
    Ok(GslibData::new(
        "sgsim transformation table",
        vec!["value".to_owned(), "normal score".to_owned()],
        values,
    )?)
}

/// Each realization's count of nodes GSLIB's rules solved another way
/// (SG39), on standard output; nothing for kriging without such rules.
fn print_counts(kriging: &GaussianKriging, reports: &[GaussianReport]) -> AppResult {
    let (count, what): (fn(&GaussianReport) -> usize, String) =
        if matches!(kriging, GaussianKriging::Ordinary) {
            (
                |r| r.ordinary_as_simple,
                format!(
                    "solved by simple kriging (fewer than {GSLIB_ORDINARY_MIN_NEIGHBOURS} \
                     data and nodes)"
                ),
            )
        } else if matches!(kriging, GaussianKriging::ExternalDrift(_)) {
            (
                |r| r.without_drift,
                "solved without the drift (flat drift or no data and nodes)".to_owned(),
            )
        } else {
            return Ok(());
        };
    let mut out = std::io::stdout().lock();
    for (i, report) in reports.iter().enumerate() {
        writeln!(out, "realization {i}: {} nodes {what}", count(report))?;
    }
    Ok(())
}

pub(crate) fn run(args: &SgsimArgs) -> AppResult {
    let data = Data::read(args)?;
    let grid = args.grid.grid()?;
    let model = args.model.covariance()?;
    if (model.sill() - 1.0).abs() > 1e-6 {
        writeln!(
            std::io::stderr(),
            "warning: model sill is {} but sgsim works in normal-score units (sill 1)",
            model.sill()
        )
        .ok();
    }
    let config = config(args, model, &grid, &data)?;
    let search = args.gaussian_search()?;
    let simulation = GaussianSimulation::new(&config, &data.samples, &grid, &search)?;
    if let (Some(path), Some(t)) = (&args.transform.write_table, config.transform()) {
        write_gslib(path, &table_file(t)?)?;
    }
    let table = grid_table(&data.title, &grid)?;
    let code = MissingCode::new(args.unest)?;

    // Realizations run in parallel, each on its own stream (D-037), and
    // each writes its own file.
    let prefix = &args.realizations.out_prefix;
    let reports = realizations(
        args.realizations.seed(),
        args.realizations.nsim,
        |i, stream| {
            let realization = gaussian_realization(&simulation, i, &mut open_uniforms(stream))
                .map_err(|e| gslib_rs::Error::InRealization {
                    realization: i,
                    source: Box::new(e),
                })?;
            let out = table.with_optional_column(format!("sim_{i}"), &realization.values, code)?;
            write_gslib(realization_path(prefix, i), &out)?;
            Ok(realization.report)
        },
    )?;
    print_counts(config.kriging(), &reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    fn parse(args: &[&str]) -> SgsimArgs {
        let fixed = [
            "gslib-rs",
            "sgsim",
            "--grid-x",
            "4:0.5:1",
            "--out-prefix",
            "o",
        ];
        let cli = crate::Cli::try_parse_from(fixed.iter().chain(args)).unwrap();
        let crate::Command::Sgsim(a) = cli.command else {
            panic!("not sgsim");
        };
        *a
    }

    /// The combinations clap cannot express are refused before anything is
    /// read.
    #[test]
    fn validate_refuses_what_clap_cannot_express() {
        let refused = |args: &[&str], message: &str| {
            let e = parse(args).validate().unwrap_err();
            assert!(e.contains(message), "{args:?}: {e}");
        };
        refused(&[], "give --reference, or --no-transform");
        let data = ["--data", "d"];
        let tail = |flag: &'static str, spec: &'static str| {
            [data.as_slice(), &["--zmin", "0", "--zmax", "9", flag, spec]].concat()
        };
        refused(&tail("--lower-tail", "tabulated"), "not tabulated");
        refused(&tail("--upper-tail", "tabulated"), "not tabulated");
        refused(
            &tail("--lower-tail", "hyperbolic:2"),
            "--upper-tail option only",
        );

        for fine in [
            data.as_slice(),
            &["--no-transform"],
            &["--reference", "r"],
            &tail("--upper-tail", "hyperbolic:2"),
            &tail("--lower-tail", "power:0.5"),
        ] {
            assert_eq!(parse(fine).validate(), Ok(()), "{fine:?}");
        }
    }

    /// D-095: `--gslib-compat` selects every legacy policy of the kernel,
    /// the node table's GSLIB limits and the two-part search's legacy
    /// policies, over their own flags; without it, the flags hold.
    #[test]
    fn gslib_compat_selects_the_legacy_policies() {
        let base = [
            "--no-transform",
            "--structure",
            "sph:1:3",
            "--assign-data",
            "--on-shared-node",
            "error",
            "--outside-grid",
            "error",
            "--node-table",
            "ellipsoid",
            "--multiple-grid",
            "2",
        ];
        let run = |compat: bool| {
            let args = parse(
                &[
                    base.as_slice(),
                    if compat { &["--gslib-compat"] } else { &[] },
                ]
                .concat(),
            );
            (args.policies(), args.gaussian_search().unwrap())
        };
        let (legacy, capped) = run(true);
        assert_eq!(legacy, GaussianPolicies::gslib());
        assert_eq!(capped.extent, GSLIB_TABLE);
        assert_eq!(capped.multiple_grid, Some(2));
        assert!(matches!(
            capped.conditioning,
            GaussianConditioning::AssignToNodes {
                shared: OnSharedNode::KeepClosest,
                outside: OutsideGrid::ClampToEdge,
            }
        ));
        let (ours, flagged) = run(false);
        assert_eq!(ours, GaussianPolicies::default());
        assert_eq!(flagged.extent, TableExtent::Ellipsoid);
        assert!(matches!(
            flagged.conditioning,
            GaussianConditioning::AssignToNodes {
                shared: OnSharedNode::Error,
                outside: OutsideGrid::Error,
            }
        ));
    }
}
