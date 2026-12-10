//! `sisim` cases: typed parameters and the GSLIB parameter file.
//!
//! Layout from `vendor/gslib-2.0/src/SISIM/SISIM.FOR` (`readparm`, lines
//! 108–284) and `SISIM.PAR`. Generated: hard data only (the soft data file
//! never exists, so its three lines are skipped), no trimming, debugging
//! off, an isotropic search with angles 0, no octants.
//!
//! - **Without data** the data file does not exist and `sisim` warns and
//!   simulates unconditionally (lines 296–303); unlike `sgsim` it does not
//!   change `sstrat`. With a search radius below the node spacing nothing is
//!   found, and each node is drawn from the global distribution with one
//!   `acorni` (lines 786–793): the exact cases of `docs/spec/sisim.md`
//!   (D-076 A, SI22).
//! - **With data**, or a larger radius: the statistical cases (D-076 B).
//!
//! The stock build is 2-D (`MAXZ = 1`), at most 150 × 150 nodes and 11
//! thresholds (`SISIM.INC`), and refuses Gaussian structures (line 255).
//!
//! The same parameters describe the two variants (F-038), whose files differ
//! only in a few lines:
//! - **`sisim_gs`** (`SISIM_GS.FOR` `readparm`, l. 104–262; `[gridded]`):
//!   the soft data's four lines become the gridded secondary file, its
//!   column and the `bicalib` calibration file; `maxsec` is read but unused.
//!   Every node without a hard datum is soft, so there is no `[soft]`.
//! - **`sisim_lm`** (`SISIM_LM.FOR` `readparm`, l. 105–235; `[prior_means]`):
//!   the soft lines become the gridded prior-mean file, which must have one
//!   column per threshold (l. 426–431); there are no `maxsec` and `ktype`
//!   lines (SK only).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::vmodel::{MAX_STRUCTURES, Structure};

/// The realizations file the recipe asks `sisim` to write.
pub const OUTPUT_FILE: &str = "sisim.out";
/// The debugging file: at every debugging level `sisim` writes there, per
/// realization, the cdf it reproduced and its order-relation corrections
/// per threshold (`SISIM.FOR` l. 855–888).
pub const DEBUG_FILE: &str = "sisim.dbg";
/// A data file name that the case never provides (unconditional).
pub const NO_DATA_FILE: &str = "nodata.dat";
/// A soft data file name that the case never provides.
pub const NO_SOFT_FILE: &str = "nosoft.dat";
/// `MAXCUT` in `SISIM.INC`.
pub const MAX_THRESHOLDS: usize = 11;
/// `MAXX`, `MAXY` in `SISIM.INC`.
pub const MAX_NODES_PER_AXIS: u32 = 150;

/// One threshold's indicator model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndicatorModel {
    /// Nugget effect.
    #[serde(default)]
    pub nugget: f64,
    /// Nested structures (types 1, 2, 4 or 5; GSLIB refuses 3).
    pub structures: Vec<Structure>,
}

/// Point soft indicator data (`sisim`'s "file with soft indicator input").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoftParams {
    /// The soft data file.
    pub file: String,
    /// 1-based columns of x, y and z (0: not used).
    #[serde(default = "default_coordinates")]
    pub coordinate_columns: [u32; 3],
    /// 1-based column of each threshold's prior probability.
    pub indicator_columns: Vec<u32>,
    /// `B(z)` per threshold for Markov–Bayes (`imbsim = 1`); absent: off.
    #[serde(default)]
    pub markov_bayes: Option<Vec<f64>>,
    /// `maxsec`: at most this many soft nodes per system.
    #[serde(default = "default_max_soft")]
    pub max_soft_nodes: u32,
}

const fn default_max_soft() -> u32 {
    1
}

/// Gridded secondary data with a calibration table (`sisim_gs`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GriddedParams {
    /// The gridded secondary file, one row per node, x fastest.
    pub file: String,
    /// 1-based column of the secondary variable.
    pub column: u32,
    /// The calibration table (`bicalib`'s output format).
    pub calibration: String,
}

/// Gridded prior means (`sisim_lm`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorParams {
    /// The prior-mean file: one column per threshold, one row per node.
    pub file: String,
}

/// A tail or middle option and its parameter (`ltail ltpar`, …).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TailOption {
    /// The option (lower 1–3, middle 1–3, upper 1–4).
    pub option: u32,
    /// Its parameter (ω for options 2 and 4).
    #[serde(default = "one")]
    pub parameter: f64,
}

const fn one() -> f64 {
    1.0
}

/// Parameters of a `sisim` case (`[parameters]` in `case.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// `true`: categorical (`ivtype = 0`); `false`: continuous.
    #[serde(default)]
    pub categorical: bool,
    /// Thresholds or categories (`thres`).
    pub thresholds: Vec<f64>,
    /// The global cdf or pdf (`cdf`).
    pub global: Vec<f64>,
    /// Nodes along x, y and z.
    pub grid_counts: [u32; 3],
    /// The first node's coordinates.
    pub grid_origin: [f64; 3],
    /// Node spacing.
    pub grid_spacing: [f64; 3],
    /// Number of realizations (`nsim`).
    pub realizations: u32,
    /// ACORN seed, `0 < seed < 2³⁰`.
    pub seed: u32,
    /// The isotropic search radius (data and nodes).
    pub search_radius: f64,
    /// Multiple-grid levels (`mults = 1, nmult`); 0: off.
    #[serde(default)]
    pub multiple_grid: u32,
    /// Hard data; absent: unconditional.
    #[serde(default)]
    pub data: Option<String>,
    /// 1-based columns of x, y and z in the data (0: not used).
    #[serde(default = "default_coordinates")]
    pub coordinate_columns: [u32; 3],
    /// 1-based column of the variable in the data.
    #[serde(default = "default_variable")]
    pub variable_column: u32,
    /// `zmin`, `zmax`.
    #[serde(default = "default_bounds")]
    pub bounds: [f64; 2],
    /// Lower tail.
    #[serde(default = "linear")]
    pub lower: TailOption,
    /// Middle.
    #[serde(default = "linear")]
    pub middle: TailOption,
    /// Upper tail.
    #[serde(default = "linear")]
    pub upper: TailOption,
    /// The file with tabulated values, needed by any option 3.
    #[serde(default)]
    pub table: Option<String>,
    /// 1-based columns of the table's values and weights (0: no weights).
    #[serde(default = "default_table_columns")]
    pub table_columns: [u32; 2],
    /// `ndmax`.
    #[serde(default = "default_max")]
    pub max_data: u32,
    /// `nodmax`.
    #[serde(default = "default_max")]
    pub max_nodes: u32,
    /// `sstrat`: `true` assigns data to nodes.
    #[serde(default)]
    pub assign_to_nodes: bool,
    /// Median IK at this cutoff (`mik = 1, cutmik`); absent: full IK.
    #[serde(default)]
    pub median_ik: Option<f64>,
    /// Ordinary kriging (`ktype = 1`); default simple kriging.
    #[serde(default)]
    pub ordinary: bool,
    /// One model per threshold (default: spherical, sill 1, range 10).
    #[serde(default)]
    pub models: Vec<IndicatorModel>,
    /// Point soft data; absent: none (the soft file does not exist).
    #[serde(default)]
    pub soft: Option<SoftParams>,
    /// `sisim_gs` only: the gridded secondary data and calibration.
    #[serde(default)]
    pub gridded: Option<GriddedParams>,
    /// `sisim_lm` only: the gridded prior means.
    #[serde(default)]
    pub prior_means: Option<PriorParams>,
}

const fn default_coordinates() -> [u32; 3] {
    [1, 2, 0]
}
const fn default_variable() -> u32 {
    4
}
const fn default_bounds() -> [f64; 2] {
    [0.0, 30.0]
}
const fn linear() -> TailOption {
    TailOption {
        option: 1,
        parameter: 1.0,
    }
}
const fn default_table_columns() -> [u32; 2] {
    [4, 0]
}
const fn default_max() -> u32 {
    12
}

/// The default model of a threshold.
#[must_use]
pub fn default_model() -> IndicatorModel {
    IndicatorModel {
        nugget: 0.0,
        structures: vec![Structure {
            kind: 1,
            cc: 1.0,
            angles: [0.0; 3],
            ranges: [10.0; 3],
        }],
    }
}

impl Params {
    /// Read and check the parameters of a case.
    ///
    /// # Errors
    /// A message if the table does not fit the schema, or the case is not
    /// one this generator supports.
    pub fn from_table(table: &toml::Table) -> Result<Self, String> {
        let p: Self = toml::Value::Table(table.clone())
            .try_into()
            .map_err(|e: toml::de::Error| e.to_string())?;
        let k = p.thresholds.len();
        if k == 0 || k > MAX_THRESHOLDS || p.global.len() != k {
            return Err(format!(
                "need 1 to {MAX_THRESHOLDS} thresholds and one global value each"
            ));
        }
        if !p.models.is_empty() && p.models.len() != k {
            return Err("give no models (the default) or one per threshold".to_owned());
        }
        if p.grid_counts.contains(&0) || p.realizations == 0 {
            return Err("grid_counts and realizations must be at least 1".to_owned());
        }
        if p.grid_counts[0] > MAX_NODES_PER_AXIS || p.grid_counts[1] > MAX_NODES_PER_AXIS {
            return Err(format!(
                "the stock sisim holds at most {MAX_NODES_PER_AXIS} nodes per axis"
            ));
        }
        if p.grid_counts[2] != 1 {
            return Err("the stock sisim is 2-D only (MAXZ = 1)".to_owned());
        }
        if !p.grid_spacing.iter().all(|s| s.is_finite() && *s > 0.0)
            || !p.grid_origin.iter().all(|o| o.is_finite())
        {
            return Err("grid origin must be finite and spacing positive".to_owned());
        }
        if p.seed == 0 || p.seed >= 1 << 30 {
            return Err("seed must satisfy 0 < seed < 2^30 (ACORN)".to_owned());
        }
        if !(p.search_radius.is_finite() && p.search_radius > 0.0) {
            return Err("search_radius must be finite and positive".to_owned());
        }
        if p.max_data == 0 || p.max_nodes == 0 || p.max_nodes > 25 {
            return Err("need max_data >= 1 and 1 <= max_nodes <= 25 (MAXNOD)".to_owned());
        }
        let options = [p.lower.option, p.middle.option, p.upper.option];
        if !(1..=3).contains(&options[0])
            || !(1..=3).contains(&options[1])
            || !(1..=4).contains(&options[2])
        {
            return Err("tail options: lower 1-3, middle 1-3, upper 1-4".to_owned());
        }
        if options.contains(&3) && p.table.is_none() {
            return Err("an option 3 needs a table file".to_owned());
        }
        if let Some(soft) = &p.soft {
            if soft.indicator_columns.len() != k
                || soft.indicator_columns.contains(&0)
                || soft.markov_bayes.as_ref().is_some_and(|b| b.len() != k)
            {
                return Err(
                    "soft data need one indicator column (and one B) per threshold".to_owned(),
                );
            }
            if soft.file.trim().is_empty() || soft.file.len() > 40 {
                return Err(format!("{}: file names have 1 to 40 characters", soft.file));
            }
        }
        if p.gridded.as_ref().is_some_and(|g| g.column == 0) {
            return Err("the gridded secondary column is 1-based".to_owned());
        }
        let gridded = p
            .gridded
            .iter()
            .flat_map(|g| [g.file.clone(), g.calibration.clone()]);
        let prior = p.prior_means.iter().map(|m| m.file.clone());
        let names: Vec<String> = [&p.data, &p.table]
            .into_iter()
            .flatten()
            .cloned()
            .chain(gridded)
            .chain(prior)
            .collect();
        for name in &names {
            if name.trim().is_empty() || name.len() > 40 {
                return Err(format!("{name}: file names have 1 to 40 characters"));
            }
        }
        let models = p.models_or_default();
        if models.iter().any(|m| {
            !(m.nugget.is_finite() && m.nugget >= 0.0)
                || m.structures.is_empty()
                || m.structures.len() > MAX_STRUCTURES
                || m.structures.iter().any(|s| {
                    !(1..=5).contains(&s.kind)
                        || s.kind == 3
                        || s.cc < 0.0
                        || s.ranges.iter().any(|&a| !(a.is_finite() && a > 0.0))
                        || !s.angles.iter().all(|a| a.is_finite())
                })
        }) {
            return Err(format!(
                "each model needs a nugget >= 0 and 1 to {MAX_STRUCTURES} structures of \
                 type 1, 2, 4 or 5 (sisim refuses the Gaussian)"
            ));
        }
        Ok(p)
    }

    /// Check that the parameters suit `program`: `sisim` takes point soft
    /// data, `sisim_gs` requires `[gridded]`, `sisim_lm` requires
    /// `[prior_means]` and simple kriging; none takes another's section.
    ///
    /// # Errors
    /// A message naming the mismatch.
    pub fn check_program(&self, program: &str) -> Result<(), String> {
        let (soft, gridded, prior) = (
            self.soft.is_some(),
            self.gridded.is_some(),
            self.prior_means.is_some(),
        );
        match program {
            "sisim" if !gridded && !prior => Ok(()),
            "sisim_gs" if gridded && !soft && !prior => Ok(()),
            "sisim_lm" if prior && !soft && !gridded && !self.ordinary => Ok(()),
            "sisim" | "sisim_gs" | "sisim_lm" => Err(format!(
                "{program}: sisim takes [soft], sisim_gs needs [gridded], sisim_lm needs \
                 [prior_means] and simple kriging, and none takes another's section"
            )),
            other => Err(format!("{other} is not a sisim program")),
        }
    }

    /// The models, or the default one per threshold.
    #[must_use]
    pub fn models_or_default(&self) -> Vec<IndicatorModel> {
        if self.models.is_empty() {
            vec![default_model(); self.thresholds.len()]
        } else {
            self.models.clone()
        }
    }

    /// The lines after the data's columns: `sisim`'s four soft-data lines,
    /// `sisim_gs`'s three gridded lines, or `sisim_lm`'s prior file.
    fn secondary_lines(&self) -> String {
        if let Some(g) = &self.gridded {
            return format!(
                "{}   \\file with gridded soft indicator input\n\
                 {}   \\columns for secondary variable\n\
                 {}   \\file with calibration table",
                g.file, g.column, g.calibration
            );
        }
        if let Some(m) = &self.prior_means {
            return format!("{}   \\file with gridded indicator prior mean", m.file);
        }
        self.soft_lines()
    }

    /// The soft data's four lines: the file, its columns, `imbsim`, `B(z)`.
    /// Without soft data the file does not exist and `readparm` skips the
    /// other three lines.
    fn soft_lines(&self) -> String {
        let columns = |c: &[u32]| c.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
        self.soft.as_ref().map_or_else(
            || {
                format!(
                    "{NO_SOFT_FILE}   \\file with soft indicator input\n\
                     1 2 0 3   \\columns for X,Y,Z, and indicators\n\
                     0   \\Markov-Bayes simulation (0=no,1=yes)\n\
                     0.5   \\calibration B(z) values"
                )
            },
            |soft| {
                let b = soft.markov_bayes.as_ref().map_or_else(
                    || "0.5".to_owned(),
                    |b| {
                        b.iter()
                            .map(|v| format!("{v:?}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    },
                );
                format!(
                    "{}   \\file with soft indicator input\n\
                     {} {}   \\columns for X,Y,Z, and indicators\n\
                     {}   \\Markov-Bayes simulation (0=no,1=yes)\n\
                     {b}   \\calibration B(z) values",
                    soft.file,
                    columns(&soft.coordinate_columns),
                    columns(&soft.indicator_columns),
                    u8::from(soft.markov_bayes.is_some()),
                )
            },
        )
    }

    /// `zmin zmax`, the three options and the tabulated-values file.
    fn write_distribution(&self, par: &mut String) {
        // Writing to a String cannot fail.
        let mut line = |text: String| {
            let _ = writeln!(par, "{text}");
        };
        let [low, high] = self.bounds;
        line(format!(
            "{low:?} {high:?}   \\minimum and maximum data value"
        ));
        for (t, what) in [
            (self.lower, "lower tail"),
            (self.middle, "middle"),
            (self.upper, "upper tail"),
        ] {
            line(format!(
                "{} {:?}   \\{what} option and parameter",
                t.option, t.parameter
            ));
        }
        line(format!(
            "{}   \\file with tabulated values",
            self.table.as_deref().unwrap_or("notable.dat")
        ));
        let [tv, tw] = self.table_columns;
        line(format!("{tv} {tw}   \\columns for variable, weight"));
    }

    /// Each threshold's model: `nst c0`, then two lines per structure.
    fn write_models(&self, par: &mut String) {
        // Writing to a String cannot fail.
        let mut line = |text: String| {
            let _ = writeln!(par, "{text}");
        };
        for m in self.models_or_default() {
            line(format!(
                "{} {:?}   \\nst, nugget effect",
                m.structures.len(),
                m.nugget
            ));
            for st in &m.structures {
                let [a1, a2, a3] = st.angles;
                let [h1, h2, h3] = st.ranges;
                line(format!(
                    "{} {:?} {a1:?} {a2:?} {a3:?}   \\it,cc,ang1,ang2,ang3",
                    st.kind, st.cc
                ));
                line(format!("{h1:?} {h2:?} {h3:?}   \\a_hmax, a_hmin, a_vert"));
            }
        }
    }

    /// The GSLIB parameter file.
    #[must_use]
    pub fn to_par(&self) -> String {
        let [nx, ny, nz] = self.grid_counts;
        let [xmn, ymn, zmn] = self.grid_origin;
        let [xsiz, ysiz, zsiz] = self.grid_spacing;
        let r = self.search_radius;
        let (mults, nmult) = if self.multiple_grid > 0 {
            (1, self.multiple_grid)
        } else {
            (0, 1)
        };
        let list = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:?}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut par = String::new();
        // Writing to a String cannot fail.
        let mut line = |text: String| {
            let _ = writeln!(par, "{text}");
        };
        line("                  Parameters for SISIM".to_owned());
        line("                  ********************".to_owned());
        line(String::new());
        line("START OF PARAMETERS:".to_owned());
        line(format!(
            "{}   \\1=continuous(cdf), 0=categorical(pdf)",
            u8::from(!self.categorical)
        ));
        line(format!(
            "{}   \\number thresholds/categories",
            self.thresholds.len()
        ));
        line(format!(
            "{}   \\thresholds / categories",
            list(&self.thresholds)
        ));
        line(format!("{}   \\global cdf / pdf", list(&self.global)));
        line(format!(
            "{}   \\file with data",
            self.data.as_deref().unwrap_or(NO_DATA_FILE)
        ));
        let [cx, cy, cz] = self.coordinate_columns;
        line(format!(
            "{cx} {cy} {cz} {}   \\columns for X,Y,Z, and variable",
            self.variable_column
        ));
        line(self.secondary_lines());
        line("-1.0e21 1.0e21   \\trimming limits".to_owned());
        // The bounds, tail options and tabulated values.
        let mut tail = String::new();
        self.write_distribution(&mut tail);
        line(tail.trim_end().to_owned());
        line("0   \\debugging level: 0,1,2,3".to_owned());
        line(format!("{DEBUG_FILE}   \\file for debugging output"));
        line(format!("{OUTPUT_FILE}   \\file for simulation output"));
        line(format!("{}   \\number of realizations", self.realizations));
        line(format!("{nx} {xmn:?} {xsiz:?}   \\nx,xmn,xsiz"));
        line(format!("{ny} {ymn:?} {ysiz:?}   \\ny,ymn,ysiz"));
        line(format!("{nz} {zmn:?} {zsiz:?}   \\nz,zmn,zsiz"));
        line(format!("{}   \\random number seed", self.seed));
        line(format!(
            "{}   \\maximum original data for each kriging",
            self.max_data
        ));
        line(format!(
            "{}   \\maximum previous nodes for each kriging",
            self.max_nodes
        ));
        if self.prior_means.is_none() {
            line(format!(
                "{}   \\maximum soft indicator nodes for kriging",
                self.soft.as_ref().map_or(1, |s| s.max_soft_nodes)
            ));
        }
        line(format!(
            "{}   \\assign data to nodes? (0=no,1=yes)",
            u8::from(self.assign_to_nodes)
        ));
        line(format!(
            "{mults} {nmult}   \\multiple grid search? (0=no,1=yes),num"
        ));
        line("0   \\maximum per octant (0=not used)".to_owned());
        line(format!("{r:?} {r:?} {r:?}   \\maximum search radii"));
        line("0.0 0.0 0.0   \\angles for search ellipsoid".to_owned());
        line(self.median_ik.map_or_else(
            || "0 0.0   \\0=full IK, 1=median approx. (cutoff)".to_owned(),
            |c| format!("1 {c:?}   \\0=full IK, 1=median approx. (cutoff)"),
        ));
        if self.prior_means.is_none() {
            line(format!("{}   \\0=SK, 1=OK", u8::from(self.ordinary)));
        }
        self.write_models(&mut par);
        par
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMS: &str = "thresholds = [1.0, 2.5]\nglobal = [0.3, 0.7]\ngrid_counts = [12, 10, 1]\ngrid_origin = [0.5, 0.5, 0.5]\ngrid_spacing = [1.0, 1.0, 1.0]\nrealizations = 2\nseed = 69069\nsearch_radius = 0.5";

    fn parse(text: &str) -> Result<Params, String> {
        Params::from_table(&text.parse().map_err(|e: toml::de::Error| e.to_string())?)
    }

    #[test]
    fn par_layout_follows_readparm() {
        let par = parse(PARAMS).unwrap().to_par();
        let lines: Vec<&str> = par.lines().collect();
        assert!(lines[4].starts_with("1 "), "continuous: {par}");
        assert!(lines[5].starts_with("2 "), "{par}");
        assert!(lines[6].starts_with("1.0 2.5 "), "{par}");
        assert!(lines[7].starts_with("0.3 0.7 "), "{par}");
        assert!(lines[8].starts_with("nodata.dat "), "{par}");
        assert!(lines[10].starts_with("nosoft.dat "), "{par}");
        assert!(lines[15].starts_with("0.0 30.0 "), "zmin zmax: {par}");
        assert!(lines[16].starts_with("1 1.0 "), "lower tail: {par}");
        assert!(lines[24].starts_with("2 "), "nsim: {par}");
        assert!(lines[25].starts_with("12 0.5 1.0 "), "{par}");
        assert!(lines[28].starts_with("69069 "), "{par}");
        assert!(lines[32].starts_with("0 "), "sstrat: {par}");
        assert!(lines[33].starts_with("0 1 "), "no multiple grid: {par}");
        assert!(lines[35].starts_with("0.5 0.5 0.5 "), "{par}");
        assert!(lines[37].starts_with("0 0.0 "), "full IK: {par}");
        assert!(lines[38].starts_with("0 "), "SK: {par}");
        // Two thresholds, one structure each: three lines per model.
        assert_eq!(lines.len(), 39 + 2 * 3);
    }

    #[test]
    fn soft_data_lines() {
        let with_soft = PARAMS.to_owned()
            + "\n[soft]\nfile = \"soft.dat\"\ncoordinate_columns = [1, 2, 3]\nindicator_columns = [4, 5]\nmarkov_bayes = [0.6, 0.5]\nmax_soft_nodes = 4";
        let par = parse(&with_soft).unwrap().to_par();
        let lines: Vec<&str> = par.lines().collect();
        assert!(lines[10].starts_with("soft.dat "), "{par}");
        assert!(lines[11].starts_with("1 2 3 4 5 "), "{par}");
        assert!(lines[12].starts_with("1 "), "Markov-Bayes on: {par}");
        assert!(lines[13].starts_with("0.6 0.5 "), "{par}");
        assert!(lines[31].starts_with("4 "), "maxsec: {par}");
        assert_eq!(lines.len(), 39 + 2 * 3, "the same layout");
        let wrong = PARAMS.to_owned() + "\n[soft]\nfile = \"soft.dat\"\nindicator_columns = [4]";
        assert!(parse(&wrong).is_err(), "one column per threshold");
    }

    #[test]
    fn variant_layouts() {
        let gs = PARAMS.to_owned()
            + "\n[gridded]\nfile = \"sec.dat\"\ncolumn = 4\ncalibration = \"cal.cal\"";
        let p = parse(&gs).unwrap();
        assert!(p.check_program("sisim_gs").is_ok());
        assert!(p.check_program("sisim").is_err());
        assert!(p.check_program("sisim_lm").is_err());
        let par = p.to_par();
        let lines: Vec<&str> = par.lines().collect();
        assert!(lines[10].starts_with("sec.dat "), "{par}");
        assert!(lines[11].starts_with("4 "), "{par}");
        assert!(lines[12].starts_with("cal.cal "), "{par}");
        assert!(lines[13].starts_with("-1.0e21 "), "trimming: {par}");
        assert!(
            lines[30].starts_with("1 "),
            "maxsec, read and unused: {par}"
        );
        assert!(lines[37].starts_with("0 "), "SK: {par}");
        assert_eq!(lines.len(), 38 + 2 * 3, "one line fewer than sisim");
        let lm = PARAMS.to_owned() + "\n[prior_means]\nfile = \"prior.dat\"";
        let lm_params = parse(&lm).unwrap();
        assert!(lm_params.check_program("sisim_lm").is_ok());
        assert!(lm_params.check_program("sisim_gs").is_err());
        let lm_par = lm_params.to_par();
        let lm_lines: Vec<&str> = lm_par.lines().collect();
        assert!(lm_lines[10].starts_with("prior.dat "), "{lm_par}");
        assert!(lm_lines[11].starts_with("-1.0e21 "), "trimming: {lm_par}");
        assert!(lm_lines[27].starts_with("12 "), "nodmax: {lm_par}");
        assert!(
            lm_lines[28].starts_with("0 "),
            "sstrat, no maxsec: {lm_par}"
        );
        assert!(lm_lines[33].starts_with("0 0.0 "), "full IK: {lm_par}");
        assert!(
            lm_lines[34].starts_with("1 0.0 "),
            "no ktype, the first model: {lm_par}"
        );
        assert_eq!(lm_lines.len(), 34 + 2 * 3, "two lines fewer than sisim");
        let lm_ok = PARAMS.to_owned() + "\nordinary = true\n[prior_means]\nfile = \"prior.dat\"";
        assert!(
            parse(&lm_ok).unwrap().check_program("sisim_lm").is_err(),
            "SK only"
        );
    }

    #[test]
    fn rejects_unsupported_cases() {
        let bad = |from: &str, to: &str| parse(&PARAMS.replace(from, to)).is_err();
        assert!(bad("global = [0.3, 0.7]", "global = [0.3]"), "count");
        assert!(
            bad("grid_counts = [12, 10, 1]", "grid_counts = [12, 10, 2]"),
            "3-D"
        );
        assert!(
            bad("grid_counts = [12, 10, 1]", "grid_counts = [151, 10, 1]"),
            "MAXX"
        );
        assert!(bad("seed = 69069", "seed = 0"), "seed 0");
        assert!(bad("search_radius = 0.5", "search_radius = 0.0"), "radius");
        let tabulated = PARAMS.to_owned() + "\nupper = { option = 3 }";
        assert!(parse(&tabulated).is_err(), "option 3 without a table");
        let gaussian = PARAMS.to_owned()
            + "\n[[models]]\nstructures = [{ kind = 3, cc = 1.0, angles = [0.0, 0.0, 0.0], ranges = [5.0, 5.0, 5.0] }]\n[[models]]\nstructures = [{ kind = 1, cc = 1.0, angles = [0.0, 0.0, 0.0], ranges = [5.0, 5.0, 5.0] }]";
        assert!(parse(&gaussian).is_err(), "Gaussian");
        let options = parse(
            &(PARAMS.to_owned()
                + "\nmultiple_grid = 2\nmedian_ik = 2.5\nordinary = true\ncategorical = true"),
        )
        .unwrap()
        .to_par();
        let lines: Vec<&str> = options.lines().collect();
        assert!(lines[4].starts_with("0 "), "categorical: {options}");
        assert!(lines[33].starts_with("1 2 "), "{options}");
        assert!(lines[37].starts_with("1 2.5 "), "{options}");
        assert!(lines[38].starts_with("1 "), "{options}");
    }
}
