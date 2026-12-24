//! `sgsim` cases: typed parameters and the GSLIB parameter file.
//!
//! Layout from `vendor/gslib-2.0/src/SGSIM/SGSIM.FOR` (`readparm`,
//! l. 111–255) and `SGSIM.PAR`. By default: simple kriging (`ktype = 0`,
//! mean 0) with **no transform** (`itrans = 0`), so data, if any, are
//! normal scores already; `sstrat = 0` (data and node searches); no
//! octants; an isotropic search; no trimming; debugging off.
//!
//! D-094's cases add, each defaulting to the line above: the transform
//! (`itrans`, `transform`), from the data or a reference distribution
//! (`ismooth`, `reference`), with declustering weights (`iwt`,
//! `weight_column`; the reference's own columns), the tails and their
//! limits (`zmin`, `zmax`); the kriging type (`ktype`, `kriging`) with its
//! secondary grid file (`lvmfl`, `icollvm`), `colocorr` and `varred`
//! (`secondary`); the data's own external drift (`isecvr`,
//! `secondary_column`); `sstrat = 1` with data (`assign_to_nodes`); and
//! `noct` (`max_per_octant`).
//!
//! - **Without data** the data file does not exist, so `sgsim` resets
//!   `ndmin`, `ndmax` and `sstrat` (lines 307–316). With a search radius
//!   below the node spacing nothing is ever found, and each node is
//!   `gmean + 1·gauinv(p)` with `gmean = 0` (lines 939–958): the RNG spec's
//!   RN7 cases.
//! - **With data**, or a larger radius: the statistical-parity cases of
//!   harness step 8 (R8, D-011) and of D-094 (C).
//!
//! Without the transform `itrans` is written as 0 even without data: `sgsim`'s message for a
//! missing data file says it resets `itrans`, but the code does not (F-017).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::sisim::TailOption;
use crate::vmodel::{MAX_STRUCTURES, Structure};

/// The realizations file the recipe asks `sgsim` to write.
pub const OUTPUT_FILE: &str = "sgsim.out";
/// A data file name that the case never provides (unconditional).
pub const NO_DATA_FILE: &str = "nodata.dat";
/// The file name written for an unused reference or secondary file.
pub const NO_FILE: &str = "none.dat";

/// The kriging type (`ktype`, `SGSIM.FOR` l. 206–216).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kriging {
    /// Simple kriging around 0 (`ktype = 0`).
    #[default]
    Simple,
    /// Ordinary kriging (`ktype = 1`).
    Ordinary,
    /// A locally varying mean from the secondary grid (`ktype = 2`).
    LocalMean,
    /// External drift from the secondary grid (`ktype = 3`).
    ExternalDrift,
    /// Collocated cokriging with the secondary grid (`ktype = 4`).
    Collocated,
}

impl Kriging {
    /// GSLIB's `ktype`.
    #[must_use]
    pub const fn ktype(self) -> u32 {
        match self {
            Self::Simple => 0,
            Self::Ordinary => 1,
            Self::LocalMean => 2,
            Self::ExternalDrift => 3,
            Self::Collocated => 4,
        }
    }
}

/// The secondary grid file of a local mean, external drift or collocated
/// cokriging (`lvmfl`, `icollvm`, `colocorr`, `varred`).
///
/// One row per node, x fastest; for collocated cokriging, one grid per
/// realization after the first is read while the file lasts (`SGSIM.FOR`
/// l. 782–811).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondaryParams {
    /// The file.
    pub file: String,
    /// 1-based column of the value.
    #[serde(default = "default_secondary_column")]
    pub column: u32,
    /// Collocated cokriging only: the correlation `colocorr`.
    #[serde(default)]
    pub correlation: f64,
    /// Collocated cokriging only: the variance reduction factor `varred`.
    #[serde(default = "default_varred")]
    pub varred: f64,
}

/// Parameters of an `sgsim` case (`[parameters]` in `case.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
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
    /// Conditioning data in normal-score units; absent: unconditional.
    #[serde(default)]
    pub data: Option<String>,
    /// 1-based columns of x, y and z in the data (0: not used).
    #[serde(default = "default_coordinates")]
    pub coordinate_columns: [u32; 3],
    /// 1-based column of the variable in the data.
    #[serde(default = "default_variable")]
    pub variable_column: u32,
    /// `ndmin`.
    #[serde(default)]
    pub min_data: u32,
    /// `ndmax`.
    #[serde(default = "default_max_data")]
    pub max_data: u32,
    /// `nodmax`.
    #[serde(default = "default_max_nodes")]
    pub max_nodes: u32,
    /// 1-based column of the data's declustering weight (`iwt`; 0: none).
    #[serde(default)]
    pub weight_column: u32,
    /// 1-based column of the data's own external drift (`isecvr`; 0: each
    /// datum takes its cell's).
    #[serde(default)]
    pub secondary_column: u32,
    /// The normal-score transform (`itrans = 1`); the output is then in the
    /// data's units.
    #[serde(default)]
    pub transform: bool,
    /// A reference distribution for the transform (`ismooth = 1`); absent:
    /// the data's.
    #[serde(default)]
    pub reference: Option<String>,
    /// 1-based columns of the reference's value and weight (`isvr`,
    /// `iswt`; a weight column of 0: equal weights).
    #[serde(default = "default_reference_columns")]
    pub reference_columns: [u32; 2],
    /// `zmin`, `zmax`: the tails' limits.
    #[serde(default = "default_tail_limits")]
    pub tail_limits: [f64; 2],
    /// `ltail`, `ltpar` (1: linear, 2: power).
    #[serde(default = "default_lower_tail")]
    pub lower_tail: TailOption,
    /// `utail`, `utpar` (1: linear, 2: power, 4: hyperbolic).
    #[serde(default = "default_upper_tail")]
    pub upper_tail: TailOption,
    /// With data: move them to their nodes and search only nodes
    /// (`sstrat = 1`). Without data `sgsim` sets it itself.
    #[serde(default)]
    pub assign_to_nodes: bool,
    /// Most data per octant (`noct`; 0: not used).
    #[serde(default)]
    pub max_per_octant: u32,
    /// The kriging type.
    #[serde(default)]
    pub kriging: Kriging,
    /// The secondary grid of a local mean, external drift or collocated
    /// cokriging.
    #[serde(default)]
    pub secondary: Option<SecondaryParams>,
    /// Nugget effect of the normal-score model.
    #[serde(default)]
    pub nugget: f64,
    /// Nested structures of the normal-score model (default: one spherical
    /// structure, sill 1, range 10).
    #[serde(default = "default_structures")]
    pub structures: Vec<Structure>,
}

const fn default_coordinates() -> [u32; 3] {
    [1, 2, 0]
}
const fn default_variable() -> u32 {
    3
}
const fn default_max_data() -> u32 {
    8
}
const fn default_max_nodes() -> u32 {
    12
}
const fn default_secondary_column() -> u32 {
    4
}
const fn default_varred() -> f64 {
    1.0
}
const fn default_reference_columns() -> [u32; 2] {
    [1, 2]
}
const fn default_tail_limits() -> [f64; 2] {
    [0.0, 15.0]
}
const fn default_lower_tail() -> TailOption {
    TailOption {
        option: 1,
        parameter: 0.0,
    }
}
const fn default_upper_tail() -> TailOption {
    TailOption {
        option: 1,
        parameter: 15.0,
    }
}

/// A file name `sgsim` reads with `(a40)`.
fn check_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() || name.len() > 40 {
        return Err(format!("{name}: file names have 1 to 40 characters"));
    }
    Ok(())
}
fn default_structures() -> Vec<Structure> {
    vec![Structure {
        kind: 1,
        cc: 1.0,
        angles: [0.0; 3],
        ranges: [10.0; 3],
    }]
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
        if p.grid_counts.contains(&0) || p.realizations == 0 {
            return Err("grid_counts and realizations must be at least 1".to_owned());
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
        if p.grid_counts[2] != 1 {
            return Err("the stock sgsim is 2-D only (MAXZ = 1, F-017)".to_owned());
        }
        if p.max_data == 0 || p.min_data > p.max_data || p.max_nodes == 0 {
            return Err("need 0 <= min_data <= max_data, max_data and max_nodes >= 1".to_owned());
        }
        if let Some(d) = &p.data
            && (d.trim().is_empty() || d.len() > 40 || p.variable_column == 0)
        {
            return Err(
                "data must be a 1-40 character file name with a 1-based variable column".to_owned(),
            );
        }
        p.check_transform()?;
        p.check_kriging()?;
        if !(p.nugget.is_finite() && p.nugget >= 0.0)
            || p.structures.is_empty()
            || p.structures.len() > MAX_STRUCTURES
            || p.structures.iter().any(|s| {
                !(1..=5).contains(&s.kind)
                    || s.kind == 4
                    || s.cc < 0.0
                    || s.ranges.iter().any(|&a| !(a.is_finite() && a > 0.0))
                    || !s.angles.iter().all(|a| a.is_finite())
            })
        {
            return Err(format!(
                "need a nugget >= 0 and 1 to {MAX_STRUCTURES} structures of type 1, 2, 3 or 5"
            ));
        }
        Ok(p)
    }

    /// The transform's inputs, as `readparm` checks them (l. 273–298) and
    /// as `sgsim` needs them (l. 320–338).
    fn check_transform(&self) -> Result<(), String> {
        if let Some(r) = &self.reference {
            check_name(r)?;
            if !self.transform || self.reference_columns[0] == 0 {
                return Err(
                    "a reference distribution needs the transform and a value column".to_owned(),
                );
            }
        }
        if self.transform && self.data.is_none() && self.reference.is_none() {
            return Err("the transform needs data or a reference distribution".to_owned());
        }
        let [low, high] = self.tail_limits;
        let limits = low.is_finite() && high.is_finite() && low < high;
        let lower = match self.lower_tail {
            TailOption {
                option: 1,
                parameter,
            } => parameter.is_finite(),
            TailOption {
                option: 2,
                parameter,
            } => parameter.is_finite() && parameter > 0.0,
            _ => false,
        };
        let upper = match self.upper_tail {
            TailOption {
                option: 1,
                parameter,
            } => parameter.is_finite(),
            TailOption {
                option: 2,
                parameter,
            } => parameter.is_finite() && parameter > 0.0,
            TailOption {
                option: 4,
                parameter,
            } => parameter.is_finite() && parameter >= 1.0,
            _ => false,
        };
        if !(limits && lower && upper) {
            return Err(
                "need finite zmin < zmax, lower tail 1 or 2, upper tail 1, 2 or 4, a power \
                 omega > 0 and a hyperbolic omega >= 1"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// The kriging type and its secondary grid.
    fn check_kriging(&self) -> Result<(), String> {
        let needs_grid = matches!(
            self.kriging,
            Kriging::LocalMean | Kriging::ExternalDrift | Kriging::Collocated
        );
        match (&self.secondary, needs_grid) {
            (None, true) => {
                return Err(format!("{:?} kriging needs a secondary grid", self.kriging));
            }
            (Some(_), false) => {
                return Err(format!(
                    "{:?} kriging takes no secondary grid",
                    self.kriging
                ));
            }
            (Some(s), true) => {
                check_name(&s.file)?;
                let collocated = self.kriging == Kriging::Collocated;
                if s.column == 0
                    || !(-1.0..=1.0).contains(&s.correlation)
                    || !(s.varred.is_finite() && s.varred > 0.0)
                    || (!collocated
                        && (s.correlation.to_bits() != 0.0_f64.to_bits()
                            || s.varred.to_bits() != 1.0_f64.to_bits()))
                {
                    return Err(
                        "the secondary grid needs a 1-based column; a correlation in [-1, 1] \
                         and a positive varred, for collocated cokriging only"
                            .to_owned(),
                    );
                }
            }
            (None, false) => {}
        }
        if self.secondary_column > 0 && self.kriging != Kriging::ExternalDrift {
            return Err("the data's drift column is for external drift only".to_owned());
        }
        Ok(())
    }

    /// Every input file the case's parameters name.
    #[must_use]
    pub fn inputs(&self) -> Vec<&str> {
        [
            self.data.as_deref(),
            self.reference.as_deref(),
            self.secondary.as_ref().map(|s| s.file.as_str()),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// The parameter file's transform lines, from `itrans` to the upper
    /// tail.
    fn transform_lines(&self) -> [String; 8] {
        let [isvr, iswt] = self.reference_columns;
        let [low, high] = self.tail_limits;
        let (lower, upper) = (self.lower_tail, self.upper_tail);
        [
            format!(
                "{}   \\transform the data (0=no, 1=yes)",
                u8::from(self.transform)
            ),
            "sgsim.trn   \\file for output trans table".to_owned(),
            format!(
                "{}   \\consider ref. dist (0=no, 1=yes)",
                u8::from(self.reference.is_some())
            ),
            format!(
                "{}   \\file with ref. dist distribution",
                self.reference.as_deref().unwrap_or(NO_FILE)
            ),
            format!("{isvr} {iswt}   \\columns for vr and wt"),
            format!("{low:?} {high:?}   \\zmin,zmax(tail extrapolation)"),
            format!(
                "{} {:?}   \\lower tail option, parameter",
                lower.option, lower.parameter
            ),
            format!(
                "{} {:?}   \\upper tail option, parameter",
                upper.option, upper.parameter
            ),
        ]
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
        let mut par = String::new();
        // Writing to a String cannot fail.
        let mut line = |text: String| {
            let _ = writeln!(par, "{text}");
        };
        line("                  Parameters for SGSIM".to_owned());
        line("                  ********************".to_owned());
        line(String::new());
        line("START OF PARAMETERS:".to_owned());
        let [cx, cy, cz] = self.coordinate_columns;
        line(format!(
            "{}   \\file with data",
            self.data.as_deref().unwrap_or(NO_DATA_FILE)
        ));
        line(format!(
            "{cx} {cy} {cz} {} {} {}   \\columns for X,Y,Z,vr,wt,sec.var.",
            self.variable_column, self.weight_column, self.secondary_column
        ));
        line("-1.0e21 1.0e21   \\trimming limits".to_owned());
        for text in self.transform_lines() {
            line(text);
        }
        line("0   \\debugging level: 0,1,2,3".to_owned());
        line("sgsim.dbg   \\file for debugging output".to_owned());
        line(format!("{OUTPUT_FILE}   \\file for simulation output"));
        line(format!(
            "{}   \\number of realizations to generate",
            self.realizations
        ));
        line(format!("{nx} {xmn:?} {xsiz:?}   \\nx,xmn,xsiz"));
        line(format!("{ny} {ymn:?} {ysiz:?}   \\ny,ymn,ysiz"));
        line(format!("{nz} {zmn:?} {zsiz:?}   \\nz,zmn,zsiz"));
        line(format!("{}   \\random number seed", self.seed));
        line(format!(
            "{} {}   \\min and max original data for sim",
            self.min_data, self.max_data
        ));
        line(format!(
            "{}   \\number of simulated nodes to use",
            self.max_nodes
        ));
        // sstrat: without data sgsim forces 1 itself; with data, 0 (search
        // data and nodes) unless the case assigns them to nodes.
        line(format!(
            "{}   \\assign data to nodes (0=no, 1=yes)",
            u8::from(self.data.is_none() || self.assign_to_nodes)
        ));
        line(format!(
            "{mults} {nmult}   \\multiple grid search (0=no, 1=yes),num"
        ));
        line(format!(
            "{}   \\maximum data per octant (0=not used)",
            self.max_per_octant
        ));
        line(format!("{r:?} {r:?} {r:?}   \\maximum search radii"));
        line("0.0 0.0 0.0   \\angles for search ellipsoid".to_owned());
        let (file, column, correlation, varred) = self.secondary.as_ref().map_or(
            (NO_FILE, default_secondary_column(), 0.0, default_varred()),
            |s| (s.file.as_str(), s.column, s.correlation, s.varred),
        );
        line(format!(
            "{} {correlation:?} {varred:?}   \\ktype: 0=SK,1=OK,2=LVM,3=EXDR,4=COLC",
            self.kriging.ktype()
        ));
        line(format!("{file}   \\file with LVM, EXDR, or COLC variable"));
        line(format!("{column}   \\column for secondary variable"));
        line(format!(
            "{} {:?}   \\nst, nugget effect",
            self.structures.len(),
            self.nugget
        ));
        for st in &self.structures {
            let [a1, a2, a3] = st.angles;
            let [h1, h2, h3] = st.ranges;
            line(format!(
                "{} {:?} {a1:?} {a2:?} {a3:?}   \\it,cc,ang1,ang2,ang3",
                st.kind, st.cc
            ));
            line(format!("{h1:?} {h2:?} {h3:?}   \\a_hmax, a_hmin, a_vert"));
        }
        par
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMS: &str = "grid_counts = [12, 10, 1]\ngrid_origin = [0.5, 0.5, 0.5]\ngrid_spacing = [1.0, 1.0, 1.0]\nrealizations = 2\nseed = 69069\nsearch_radius = 0.5";

    #[test]
    fn par_layout() {
        let par = Params::from_table(&PARAMS.parse().unwrap())
            .unwrap()
            .to_par();
        let lines: Vec<&str> = par.lines().collect();
        assert!(lines[4].starts_with("nodata.dat "), "{par}");
        assert!(lines[7].starts_with("0 "), "no transform: {par}");
        assert!(lines[17].starts_with("sgsim.out "), "{par}");
        assert!(lines[18].starts_with("2 "), "{par}");
        assert!(lines[19].starts_with("12 0.5 1.0 "), "{par}");
        assert!(lines[22].starts_with("69069 "), "{par}");
        assert!(lines[26].starts_with("0 1 "), "no multiple grid: {par}");
        assert!(lines[28].starts_with("0.5 0.5 0.5 "), "{par}");
        assert!(lines[30].starts_with("0 "), "SK: {par}");
        assert_eq!(lines.len(), 36);
    }

    #[test]
    fn rejects_unsupported_cases() {
        let bad = |from: &str, to: &str| {
            Params::from_table(&PARAMS.replace(from, to).parse().unwrap()).is_err()
        };
        assert!(
            bad("search_radius = 0.5", "search_radius = 0.0"),
            "zero radius"
        );
        assert!(
            bad("grid_counts = [12, 10, 1]", "grid_counts = [12, 10, 2]"),
            "3-D"
        );
        assert!(bad("seed = 69069", "seed = 0"), "seed 0");
        assert!(bad("seed = 69069", "seed = 1073741824"), "seed 2^30");
        assert!(
            bad("realizations = 2", "realizations = 0"),
            "no realizations"
        );
        let multi =
            Params::from_table(&(PARAMS.to_owned() + "\nmultiple_grid = 2").parse().unwrap())
                .unwrap()
                .to_par();
        assert!(
            multi.lines().nth(26).unwrap().starts_with("1 2 "),
            "{multi}"
        );
        let with = |extra: &str| Params::from_table(&(PARAMS.to_owned() + extra).parse().unwrap());
        let refused = [
            "\ntransform = true",
            "\nreference = \"r.dat\"",
            "\ntransform = true\nreference = \"r.dat\"\nreference_columns = [0, 2]",
            "\ndata = \"d.dat\"\ntail_limits = [1.0, 1.0]",
            "\nlower_tail = { option = 4, parameter = 2.0 }",
            "\nupper_tail = { option = 3 }",
            "\nlower_tail = { option = 2, parameter = 0.0 }",
            "\nupper_tail = { option = 4, parameter = 0.5 }",
            "\nkriging = \"local_mean\"",
            "\nsecondary = { file = \"s.dat\" }",
            "\nkriging = \"external_drift\"\nsecondary = { file = \"s.dat\", column = 0 }",
            "\nkriging = \"external_drift\"\nsecondary = { file = \"s.dat\", correlation = 0.5 }",
            "\nkriging = \"collocated\"\nsecondary = { file = \"s.dat\", correlation = 1.5 }",
            "\nkriging = \"collocated\"\nsecondary = { file = \"s.dat\", varred = 0.0 }",
            "\nsecondary_column = 5",
            "\nkriging = \"kriging\"",
        ];
        for extra in refused {
            assert!(with(extra).is_err(), "{extra}");
        }
    }

    #[test]
    fn d094_parameters_reach_their_lines() {
        let case = "\ndata = \"d.dat\"\nweight_column = 5\nsecondary_column = 6\n\
                    transform = true\nreference = \"r.dat\"\nreference_columns = [1, 0]\n\
                    tail_limits = [0.25, 30.0]\nlower_tail = { option = 2, parameter = 2.5 }\n\
                    upper_tail = { option = 4, parameter = 1.5 }\nassign_to_nodes = true\n\
                    max_per_octant = 3\nmin_data = 1\nkriging = \"external_drift\"\n\
                    secondary = { file = \"s.dat\", column = 7 }";
        let p = Params::from_table(&(PARAMS.to_owned() + case).parse().unwrap()).unwrap();
        assert_eq!(p.inputs(), ["d.dat", "r.dat", "s.dat"]);
        let par = p.to_par();
        let lines: Vec<&str> = par.lines().collect();
        let starts = [
            (5, "1 2 0 3 5 6 "),
            (7, "1 "),
            (9, "1 "),
            (10, "r.dat "),
            (11, "1 0 "),
            (12, "0.25 30.0 "),
            (13, "2 2.5 "),
            (14, "4 1.5 "),
            (23, "1 8 "),
            (25, "1 "),
            (27, "3 "),
            (30, "3 0.0 1.0 "),
            (31, "s.dat "),
            (32, "7 "),
        ];
        for (n, start) in starts {
            assert!(lines[n].starts_with(start), "line {n}: {}", lines[n]);
        }
        let collocated = "\nkriging = \"collocated\"\n\
                          secondary = { file = \"s.dat\", correlation = -0.6, varred = 0.9 }";
        let collocated = Params::from_table(&(PARAMS.to_owned() + collocated).parse().unwrap())
            .unwrap()
            .to_par();
        assert!(
            collocated
                .lines()
                .nth(30)
                .unwrap()
                .starts_with("4 -0.6 0.9 "),
            "{collocated}"
        );
        let ordinary = Params::from_table(
            &(PARAMS.to_owned() + "\nkriging = \"ordinary\"")
                .parse()
                .unwrap(),
        )
        .unwrap()
        .to_par();
        assert!(ordinary.lines().nth(30).unwrap().starts_with("1 0.0 1.0 "));
    }

    /// The defaults write the parameter file every fixture before D-094
    /// was generated from (R3).
    #[test]
    fn defaults_write_the_old_lines() {
        let par = Params::from_table(&PARAMS.parse().unwrap())
            .unwrap()
            .to_par();
        let lines: Vec<&str> = par.lines().collect();
        let old = [
            (5, "1 2 0 3 0 0   \\columns for X,Y,Z,vr,wt,sec.var."),
            (7, "0   \\transform the data (0=no, 1=yes)"),
            (9, "0   \\consider ref. dist (0=no, 1=yes)"),
            (10, "none.dat   \\file with ref. dist distribution"),
            (11, "1 2   \\columns for vr and wt"),
            (12, "0.0 15.0   \\zmin,zmax(tail extrapolation)"),
            (13, "1 0.0   \\lower tail option, parameter"),
            (14, "1 15.0   \\upper tail option, parameter"),
            (25, "1   \\assign data to nodes (0=no, 1=yes)"),
            (27, "0   \\maximum data per octant (0=not used)"),
            (30, "0 0.0 1.0   \\ktype: 0=SK,1=OK,2=LVM,3=EXDR,4=COLC"),
            (31, "none.dat   \\file with LVM, EXDR, or COLC variable"),
            (32, "4   \\column for secondary variable"),
        ];
        for (n, text) in old {
            assert_eq!(lines[n], text, "line {n}");
        }
    }
}
