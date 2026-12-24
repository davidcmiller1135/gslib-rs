//! `gslib-rs`: command-line front end for the `gslib_rs` library.
//!
//! This is the imperative shell: it parses arguments, reads and writes files,
//! and seeds the random number generator. All numerical work is done by pure
//! library functions.

mod krige;
mod missing;
mod sisim;
mod spec;
mod vario;

use std::error::Error;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::num::NonZeroUsize;

use gslib_rs::geometry::{Angles, Point3, Ranges};
use gslib_rs::io::{Extraction, GslibData, PresentSamples, read_gslib, write_gslib};
use gslib_rs::model::{CovarianceModel, Structure, VariogramModel};
use gslib_rs::parallel::{gaussian_realization, realizations};
use gslib_rs::random::{Seed, open_uniforms};
use gslib_rs::sample::Sample;
use gslib_rs::search::{DataSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, TableExtent};
use gslib_rs::simulation::{
    Axis, GaussianConditioning, GaussianConfig, GaussianKriging, GaussianPolicies, GaussianSearch,
    GaussianSimulation, Grid,
};
use gslib_rs::transform::{BackTransform, Tail, normal_scores};
use missing::MissingArgs;

pub(crate) type AppResult<T = ()> = Result<T, Box<dyn Error>>;

/// Variograms, kriging and simulation (a Rust port of GSLIB).
#[derive(Debug, Parser)]
#[command(name = "gslib-rs", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Experimental variogram, optionally plotted against a model (GSLIB `gamv`, `vargplt`).
    Variogram(vario::VariogramArgs),
    /// Kriging at points, on a grid, or validating against known values (GSLIB `kt3d`).
    Krige(krige::KrigeArgs),
    /// Sequential Gaussian simulation with normal-score transform (GSLIB `sgsim`).
    Sgsim(SgsimArgs),
    /// Sequential indicator simulation (GSLIB `sisim`, `sisim_gs`, `sisim_lm`).
    Sisim(Box<sisim::SisimArgs>),
}

/// Which columns hold coordinates and values (1-based, as in GSLIB).
#[derive(Debug, Clone, Copy, Args)]
struct Columns {
    /// Column of the x coordinate.
    #[arg(long = "x-col", default_value_t = 1, value_parser = clap::value_parser!(u16).range(1..))]
    x: u16,
    /// Column of the y coordinate.
    #[arg(long = "y-col", default_value_t = 2, value_parser = clap::value_parser!(u16).range(1..))]
    y: u16,
    /// Column of the z coordinate.
    #[arg(long = "z-col", default_value_t = 3, value_parser = clap::value_parser!(u16).range(1..))]
    z: u16,
    /// Column of the variable.
    #[arg(long = "value-col", default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..))]
    value: u16,
}

impl Columns {
    fn zero_based(c: u16) -> usize {
        usize::from(c.saturating_sub(1))
    }

    fn present(self, data: &GslibData, policy: &Extraction) -> gslib_rs::Result<PresentSamples> {
        data.samples(
            Self::zero_based(self.x),
            Self::zero_based(self.y),
            Self::zero_based(self.z),
            Self::zero_based(self.value),
            policy,
        )
    }

    fn points(self, data: &GslibData) -> AppResult<Vec<Point3>> {
        Ok(data.points(
            Self::zero_based(self.x),
            Self::zero_based(self.y),
            Self::zero_based(self.z),
        )?)
    }
}

/// A variogram model: nugget plus nested structures.
#[derive(Debug, Clone, Args)]
struct ModelArgs {
    /// Nugget effect c0.
    #[arg(long, default_value_t = 0.0)]
    nugget: f64,
    /// Nested structure, repeatable:
    /// `TYPE:CC:A_HMAX[:A_HMIN:A_VERT[:AZIMUTH:DIP:PLUNGE]]` with `TYPE` one
    /// of `sph`, `exp`, `gau`, `hol`; or `pow:CC:OMEGA`.
    #[arg(long = "structure", value_parser = spec::parse_structure)]
    structures: Vec<Structure>,
}

impl ModelArgs {
    fn is_given(&self) -> bool {
        self.nugget > 0.0 || !self.structures.is_empty()
    }

    fn variogram(&self) -> AppResult<VariogramModel> {
        Ok(VariogramModel::new(self.nugget, self.structures.clone())?)
    }

    fn covariance(&self) -> AppResult<CovarianceModel> {
        Ok(CovarianceModel::try_from(self.variogram()?)?)
    }
}

/// The search neighbourhood (GSLIB `ndmin ndmax`, `noct`, `radius radius1
/// radius2`, `sang1 sang2 sang3`).
#[derive(Debug, Clone, Copy, Args)]
struct SearchArgs {
    /// Fewest conditioning data per estimate (GSLIB `ndmin`).
    #[arg(long, default_value_t = 0)]
    min_samples: usize,
    /// Most conditioning data per estimate (GSLIB `ndmax`).
    #[arg(long, default_value_t = 24)]
    max_samples: usize,
    /// Most data per octant, and in sgsim simulated nodes too (GSLIB `noct`; default: no octant search).
    #[arg(long)]
    per_octant: Option<NonZeroUsize>,
    /// Search radius along the major axis (default: unlimited).
    #[arg(long, default_value_t = f64::INFINITY)]
    radius: f64,
    /// Radius along the minor horizontal axis (GSLIB `radius1`; default: --radius).
    #[arg(long)]
    radius_minor: Option<f64>,
    /// Radius along the vertical axis (GSLIB `radius2`; default: --radius).
    #[arg(long)]
    radius_vertical: Option<f64>,
    /// Orientation `AZIMUTH:DIP:PLUNGE` in degrees (GSLIB `sang1..3`).
    #[arg(long, value_parser = spec::parse_angles, allow_hyphen_values = true)]
    search_angles: Option<Angles>,
}

impl SearchArgs {
    /// The search ellipsoid: a sphere unless minor or vertical radii or
    /// angles are given, in which case every radius must be finite.
    fn ellipsoid(self) -> AppResult<SearchEllipsoid> {
        if self.radius_minor.is_none()
            && self.radius_vertical.is_none()
            && self.search_angles.is_none()
        {
            return Ok(SearchEllipsoid::isotropic(self.radius)?);
        }
        if !self.radius.is_finite() {
            return Err("an anisotropic search needs a finite --radius".into());
        }
        Ok(SearchEllipsoid::new(
            self.search_angles.unwrap_or_default(),
            Ranges {
                major: self.radius,
                minor: self.radius_minor.unwrap_or(self.radius),
                vertical: self.radius_vertical.unwrap_or(self.radius),
            },
        )?)
    }

    fn search(self) -> AppResult<DataSearch> {
        let search = DataSearch::new(self.ellipsoid()?, self.min_samples, self.max_samples)?;
        Ok(match self.per_octant {
            Some(n) => search.with_octants(n)?,
            None => search,
        })
    }
}

/// What `krige` writes where a target has too few data (GSLIB `ndmin`).
#[derive(Debug, Clone, Copy, ValueEnum)]
enum TooFew {
    /// Fail, naming the target.
    Error,
    /// Write the --unest code, as GSLIB kt3d does.
    Unestimated,
}

/// How simulation uses the data (GSLIB `sstrat`) and the node table.
#[derive(Debug, Clone, Copy, Args)]
struct ConditioningArgs {
    /// Move each datum to its nearest node and search only nodes (GSLIB sstrat = 1).
    #[arg(long)]
    assign_data: bool,
    /// With --assign-data: two data on one node.
    #[arg(long, value_enum, default_value_t = SharedNode::Error, requires = "assign_data")]
    on_shared_node: SharedNode,
    /// With --assign-data: a datum outside the grid.
    #[arg(long, value_enum, default_value_t = Outside::Error, requires = "assign_data")]
    outside_grid: Outside,
    /// Extent of the previously-simulated-node table.
    #[arg(long, value_enum, default_value_t = NodeTable::Ellipsoid)]
    node_table: NodeTable,
}

/// `--on-shared-node`.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum SharedNode {
    /// Fail, naming both data and the node.
    Error,
    /// Keep the datum closer to the node (GSLIB; the later on a tie).
    KeepClosest,
}

/// `--outside-grid`.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum Outside {
    /// Fail, naming the datum.
    Error,
    /// Move it to the nearest edge node (GSLIB).
    Clamp,
}

/// `--node-table`.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum NodeTable {
    /// The whole search ellipsoid.
    Ellipsoid,
    /// GSLIB sgsim's compile-time limits: +-35 nodes in x and y, none in z.
    Gslib,
}

impl ConditioningArgs {
    /// The two-part search's policies (`--on-shared-node`, `--outside-grid`).
    const fn two_part(self) -> (OnSharedNode, OutsideGrid) {
        (
            match self.on_shared_node {
                SharedNode::Error => OnSharedNode::Error,
                SharedNode::KeepClosest => OnSharedNode::KeepClosest,
            },
            match self.outside_grid {
                Outside::Error => OutsideGrid::Error,
                Outside::Clamp => OutsideGrid::ClampToEdge,
            },
        )
    }

    const fn extent(self) -> TableExtent {
        match self.node_table {
            NodeTable::Ellipsoid => TableExtent::Ellipsoid,
            // SGSIM.INC: MAXCTX = MAXCTY = 71, MAXCTZ = 1.
            NodeTable::Gslib => TableExtent::Gslib { max: [71, 71, 1] },
        }
    }
}

/// The simulation grid, as GSLIB's `nx xmn xsiz` lines.
#[derive(Debug, Clone, Copy, Args)]
struct GridArgs {
    /// X axis `NX:XMN:XSIZ`: NX nodes, the first at XMN, XSIZ apart.
    #[arg(long = "grid-x", value_parser = spec::parse_axis, allow_hyphen_values = true)]
    grid_x: Axis,
    /// Y axis `NY:YMN:YSIZ` (default: one node at 0).
    #[arg(long = "grid-y", value_parser = spec::parse_axis, allow_hyphen_values = true, default_value = "1:0:1")]
    grid_y: Axis,
    /// Z axis `NZ:ZMN:ZSIZ` (default: one node at 0).
    #[arg(long = "grid-z", value_parser = spec::parse_axis, allow_hyphen_values = true, default_value = "1:0:1")]
    grid_z: Axis,
    /// Most previously simulated nodes per estimate (GSLIB `nodmax`).
    #[arg(long, default_value_t = 12)]
    max_nodes: usize,
}

impl GridArgs {
    fn grid(self) -> AppResult<Grid> {
        Ok(Grid::new(self.grid_x, self.grid_y, self.grid_z)?)
    }
}

/// The grid's node coordinates as a GSLIB table with columns X, Y, Z.
fn grid_table(title: &str, grid: &Grid) -> AppResult<GslibData> {
    let values = (0..grid.len())
        .flat_map(|i| {
            let p = grid.node(i);
            [p.x, p.y, p.z]
        })
        .collect();
    Ok(GslibData::new(
        title,
        vec!["X".to_owned(), "Y".to_owned(), "Z".to_owned()],
        values,
    )?)
}

impl RealizationArgs {
    /// The master seed: realization `i` uses its stream `i` (D-037).
    const fn seed(&self) -> Seed {
        Seed(self.seed)
    }
}

/// Realizations and seeding.
#[derive(Debug, Clone, Args)]
struct RealizationArgs {
    /// Number of realizations.
    #[arg(long, default_value_t = 1)]
    nsim: usize,
    /// Master seed: realization i uses stream i of it (D-037). 69069 is GSLIB's
    /// example seed in SGSIM.PAR and SISIM.PAR (F-016).
    #[arg(long, default_value_t = 69069)]
    seed: u64,
    /// Output prefix: writes `PREFIX_0.gslib`, `PREFIX_1.gslib`, ...
    #[arg(long)]
    out_prefix: PathBuf,
}

#[derive(Debug, Args)]
struct SgsimArgs {
    /// Conditioning data file (original units; normal-scored internally).
    #[arg(long)]
    data: PathBuf,
    #[command(flatten)]
    columns: Columns,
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
    /// Lower tail bound for the back-transform (default: clamp to data minimum).
    #[arg(long)]
    zmin: Option<f64>,
    /// Upper tail bound for the back-transform (default: clamp to data maximum).
    #[arg(long)]
    zmax: Option<f64>,
}

impl SgsimArgs {
    /// The searches: the data search or the two-part search, and the node
    /// search with the data search's ellipsoid and octant limit, as in
    /// GSLIB.
    fn gaussian_search(&self) -> AppResult<GaussianSearch> {
        let c = self.conditioning;
        let conditioning = if c.assign_data {
            let (shared, outside) = c.two_part();
            GaussianConditioning::AssignToNodes { shared, outside }
        } else {
            GaussianConditioning::Search(self.search.search()?)
        };
        Ok(GaussianSearch {
            conditioning,
            nodes: self.search.ellipsoid()?,
            max_nodes: self.grid.max_nodes,
            node_octants: self.search.per_octant,
            extent: c.extent(),
            multiple_grid: None,
        })
    }
}

/// The x, y, z columns of a target file are always 1-3.
const TARGET_COLUMNS: Columns = Columns {
    x: 1,
    y: 2,
    z: 3,
    value: 4,
};

fn main() -> ExitCode {
    let cli = Cli::parse();
    let invalid = match &cli.command {
        Command::Krige(args) => args.validate().err(),
        Command::Sisim(args) => args.validate().err(),
        Command::Variogram(_) | Command::Sgsim(_) => None,
    };
    if let Some(message) = invalid {
        // Combinations clap cannot express declaratively: a usage error.
        <Cli as clap::CommandFactory>::command()
            .error(clap::error::ErrorKind::ArgumentConflict, message)
            .exit();
    }
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // Nothing more can be done if stderr itself is unwritable.
            writeln!(std::io::stderr(), "error: {e}").ok();
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> AppResult {
    match cli.command {
        Command::Variogram(args) => vario::run(&args),
        Command::Krige(args) => krige::run(&args),
        Command::Sgsim(args) => simulate_gaussian(&args),
        Command::Sisim(args) => sisim::run(&args),
    }
}

/// The data file's samples whose values are present, after the sentinel
/// guard (M6) and the trimming and non-finite policies.
fn read_samples(path: &Path, columns: Columns, missing: &MissingArgs) -> AppResult<Vec<Sample>> {
    Ok(read_present(path, columns, missing)?.1.into_samples())
}

/// The data file and its present samples (with their rows), after the
/// sentinel guard (M6) and the trimming and non-finite policies.
fn read_present(
    path: &Path,
    columns: Columns,
    missing: &MissingArgs,
) -> AppResult<(GslibData, PresentSamples)> {
    let at = |e: String| format!("{}: {e}", path.display());
    let data = read_gslib(path)?;
    missing
        .guard(&data, Columns::zero_based(columns.value))
        .map_err(at)?;
    let present = columns
        .present(&data, &missing.extraction()?)
        .map_err(|e| {
            let hint = if matches!(e, gslib_rs::Error::NonFinite { .. }) {
                "; use --nan missing or --inf missing|clamp to accept such values"
            } else {
                ""
            };
            at(format!("{e}{hint}"))
        })?;
    if present.samples().is_empty() {
        return Err(at(if present.total_rows() == 0 {
            "no data rows".to_owned()
        } else {
            format!(
                "all {} rows are missing after trimming",
                present.total_rows()
            )
        })
        .into());
    }
    Ok((data, present))
}

fn realization_path(prefix: &Path, i: usize) -> PathBuf {
    PathBuf::from(format!("{}_{i}.gslib", prefix.display()))
}

fn simulate_gaussian(args: &SgsimArgs) -> AppResult {
    let data_file = read_gslib(&args.data)?;
    let samples = read_samples(&args.data, args.columns, &args.missing)?;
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
    let table = grid_table(data_file.title(), &grid)?;

    // Normal-score transform; simulate with mean 0; back-transform.
    let values: Vec<f64> = samples.iter().map(Sample::value).collect();
    let ns = normal_scores(&values, None)?;
    let scored = samples
        .iter()
        .zip(&ns.scores)
        .map(|(s, &y)| Sample::new(s.location(), y))
        .collect::<Result<Vec<_>, _>>()?;
    let tail = |bound: Option<f64>| bound.map_or(Tail::Clamp, Tail::Linear);
    let back = BackTransform::new(ns.table, tail(args.zmin), tail(args.zmax))?;

    let config = GaussianConfig::new(model, GaussianKriging::Simple, GaussianPolicies::default());
    let searches = args.gaussian_search()?;
    let simulation = GaussianSimulation::new(&config, &scored, &grid, &searches)?;

    // Realizations run in parallel, each on its own stream (D-037), and
    // each writes its own file.
    let prefix = &args.realizations.out_prefix;
    realizations(
        args.realizations.seed(),
        args.realizations.nsim,
        |i, stream| {
            let in_realization = |e: gslib_rs::Error| gslib_rs::Error::InRealization {
                realization: i,
                source: Box::new(e),
            };
            let simulated = gaussian_realization(&simulation, i, &mut open_uniforms(stream))
                .map_err(in_realization)?;
            // The default policies leave no node unestimated.
            let original_units = simulated
                .values
                .iter()
                .enumerate()
                .map(|(node, y)| {
                    y.map(|y| back.apply(y)).ok_or_else(|| {
                        in_realization(gslib_rs::Error::InvalidInput {
                            what: "realization",
                            reason: format!("node {} was left unestimated", node + 1),
                        })
                    })
                })
                .collect::<gslib_rs::Result<Vec<f64>>>()?;
            let out = table.with_column(format!("sim_{i}"), &original_units)?;
            write_gslib(realization_path(prefix, i), &out)
        },
    )?;
    Ok(())
}
