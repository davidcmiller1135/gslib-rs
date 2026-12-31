//! A statistical or exact `sgsim` case's inputs and gslib-rs's
//! configuration for it, shared by `sgsim.rs` and `sgsim_stats.rs`.

use std::path::Path;

use gslib_rs::geometry::Point3;
use gslib_rs::io::{GslibData, parse_gslib};
use gslib_rs::model::CovarianceModel;
use gslib_rs::sample::Sample;
use gslib_rs::search::{
    DataSearch, OnSharedNode, OutsideGrid, SearchEllipsoid, SearchOrder, TableExtent,
};
use gslib_rs::simulation::{
    Axis, Collocated, ExternalDrift, GaussianConditioning, GaussianConfig, GaussianKriging,
    GaussianPolicies, GaussianSearch, GaussianTransform, Grid, LocalMean, LocalMeanUnits,
};
use gslib_rs::transform::{NormalArithmetic, ScorePolicies, ScoreTransform, Tail};
use oracle_case::sgsim::{Kriging, Params};

/// The exact cases: nothing to search, as the search radius is below the
/// node spacing (D-094 A). The others are statistical (D-094 C).
pub(crate) fn exact(p: &Params) -> bool {
    let shortest = p.grid_spacing.iter().copied().fold(f64::INFINITY, f64::min);
    p.search_radius < shortest
}

/// The case's grid.
pub(crate) fn grid(p: &Params) -> Grid {
    let axis = |a: usize| Axis {
        count: usize::try_from(p.grid_counts[a]).unwrap(),
        first_center: p.grid_origin[a],
        spacing: p.grid_spacing[a],
    };
    Grid::new(axis(0), axis(1), axis(2)).unwrap()
}

/// A GSLIB file of the case's directory.
pub(crate) fn read(dir: &Path, file: &str) -> GslibData {
    parse_gslib(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap()
}

/// Column `c` (1-based) of a file.
pub(crate) fn column(file: &GslibData, c: u32) -> Vec<f64> {
    file.column(usize::try_from(c - 1).unwrap()).unwrap()
}

/// The conditioning data and, where the case names their columns, their
/// weights and their own external drift.
#[derive(Default)]
pub(crate) struct Data {
    pub(crate) samples: Vec<Sample>,
    pub(crate) weights: Option<Vec<f64>>,
    pub(crate) drift: Option<Vec<Option<f64>>>,
}

pub(crate) fn data(dir: &Path, p: &Params) -> Data {
    let Some(file) = &p.data else {
        return Data::default();
    };
    let d = read(dir, file);
    // GSLIB: a coordinate column of 0 puts every datum at the grid's
    // origin on that axis (`SGSIM.FOR` l. 468–482).
    let coordinate = |a: usize| match p.coordinate_columns[a] {
        0 => vec![p.grid_origin[a]; d.nrows()],
        c => column(&d, c),
    };
    let (xs, ys, zs) = (coordinate(0), coordinate(1), coordinate(2));
    let vs = column(&d, p.variable_column);
    Data {
        samples: (0..d.nrows())
            .map(|i| Sample::new(Point3::new(xs[i], ys[i], zs[i]), vs[i]).unwrap())
            .collect(),
        weights: (p.weight_column > 0).then(|| column(&d, p.weight_column)),
        drift: (p.secondary_column > 0).then(|| {
            column(&d, p.secondary_column)
                .into_iter()
                .map(Some)
                .collect()
        }),
    }
}

/// The secondary file's whole grids, one value per node.
pub(crate) fn secondary_grids(dir: &Path, p: &Params, g: &Grid) -> Vec<Vec<f64>> {
    let Some(s) = &p.secondary else {
        return Vec::new();
    };
    column(&read(dir, &s.file), s.column)
        .chunks_exact(g.len())
        .map(<[f64]>::to_vec)
        .collect()
}

/// The transform's distribution, if any: the reference's values and
/// weights, or the data's.
pub(crate) fn distribution(
    dir: &Path,
    p: &Params,
    data: &Data,
) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
    if !p.transform {
        return None;
    }
    let from_data = || {
        (
            data.samples.iter().map(Sample::value).collect(),
            data.weights.clone(),
        )
    };
    let from_reference = |file: &String| {
        let r = read(dir, file);
        let [cv, cw] = p.reference_columns;
        (column(&r, cv), (cw > 0).then(|| column(&r, cw)))
    };
    Some(p.reference.as_ref().map_or_else(from_data, from_reference))
}

/// gslib-rs's configuration for the case.
pub(crate) fn config(
    dir: &Path,
    p: &Params,
    g: &Grid,
    data: &Data,
    (policies, scores): (GaussianPolicies, ScorePolicies),
    arithmetic: NormalArithmetic,
) -> GaussianConfig {
    let model =
        CovarianceModel::try_from(harness::vmodel::model_from(p.nugget, &p.structures).unwrap())
            .unwrap();
    let grids: Vec<Vec<Option<f64>>> = secondary_grids(dir, p, g)
        .into_iter()
        .map(|grid| grid.into_iter().map(Some).collect())
        .collect();
    let kriging = match p.kriging {
        Kriging::Simple => GaussianKriging::Simple,
        Kriging::Ordinary => GaussianKriging::Ordinary,
        // Without the transform GSLIB uses the grid as is, whatever its
        // units (`SGSIM.FOR` l. 555).
        Kriging::LocalMean => {
            GaussianKriging::LocalMean(LocalMean::new(&grids[0], LocalMeanUnits::Data).unwrap())
        }
        Kriging::ExternalDrift => GaussianKriging::ExternalDrift(
            ExternalDrift::new(&grids[0], data.drift.as_deref()).unwrap(),
        ),
        Kriging::Collocated => {
            let s = p.secondary.as_ref().unwrap();
            GaussianKriging::Collocated(Collocated::new(&grids, s.correlation, s.varred).unwrap())
        }
    };
    let config = GaussianConfig::new(model, kriging, policies).with_arithmetic(arithmetic);
    let Some((values, weights)) = distribution(dir, p, data) else {
        return config;
    };
    let table =
        ScoreTransform::with_arithmetic(&values, weights.as_deref(), scores, arithmetic).unwrap();
    let [zmin, zmax] = p.tail_limits;
    let (lower, upper) = (p.lower_tail, p.upper_tail);
    let lower = match lower.option {
        1 => Tail::Linear(zmin),
        2 => Tail::Power {
            bound: zmin,
            omega: lower.parameter,
        },
        o => panic!("lower tail {o}"),
    };
    let upper = match upper.option {
        1 => Tail::Linear(zmax),
        2 => Tail::Power {
            bound: zmax,
            omega: upper.parameter,
        },
        4 => Tail::Hyperbolic {
            omega: upper.parameter,
            max: zmax,
        },
        o => panic!("upper tail {o}"),
    };
    config.with_transform(GaussianTransform::new(table, lower, upper).unwrap())
}

/// GSLIB's searches: the data search (up to `max_data`) or the two-part
/// search, the node search (up to `max_nodes`) with the same isotropic
/// ellipsoid, GSLIB's node-table limits.
pub(crate) fn searches(p: &Params) -> GaussianSearch {
    assert_eq!(p.max_per_octant, 0, "octants are not compared here");
    let ellipsoid = SearchEllipsoid::isotropic(p.search_radius).unwrap();
    let conditioning = if p.assign_to_nodes && p.data.is_some() {
        GaussianConditioning::AssignToNodes {
            shared: OnSharedNode::Error,
            outside: OutsideGrid::Error,
        }
    } else {
        GaussianConditioning::Search(
            DataSearch::new(
                ellipsoid,
                usize::try_from(p.min_data).unwrap(),
                usize::try_from(p.max_data).unwrap(),
            )
            .unwrap(),
        )
    };
    GaussianSearch {
        conditioning,
        nodes: ellipsoid,
        max_nodes: usize::try_from(p.max_nodes).unwrap(),
        node_octants: None,
        extent: TableExtent::Gslib { max: [71, 71, 1] },
        multiple_grid: (p.multiple_grid > 0).then(|| usize::try_from(p.multiple_grid).unwrap()),
        order: SearchOrder::Total,
    }
}
