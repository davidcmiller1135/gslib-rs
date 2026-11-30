//! gslib-rs's search and point kriging against GSLIB `kt3d` fixtures
//! (`docs/spec/search.md` step 3, harness step 7; F-012, F-014, D-027).
//!
//! Per grid node:
//! 1. **Search.** GSLIB's selection, read from `kt3d.dbg`, must equal
//!    gslib-rs's `DataSearch` over [`GslibSuperBlocks`] (gslib-rs's metric
//!    and rules, restricted to the super-blocks `picksup` lets GSLIB
//!    examine). Where that differs from gslib-rs's own (brute-force)
//!    selection, GSLIB skipped data inside its search ellipsoid; the case
//!    must declare the `picksup` deviation. Tied candidates at a cut are
//!    compared as a valid choice (D-024) when the case declares
//!    `search_ties`.
//! 2. **Kriging.** gslib-rs kriges GSLIB's own selection, in GSLIB's order,
//!    and must reproduce GSLIB's estimate, variance, weights and Lagrange
//!    multiplier within `K · cond(A) · ε` (D-010), with `cond(A)` the
//!    condition number of gslib-rs's system as solved (D-066, superseding
//!    D-035's larger-of-both). GSLIB's own cond(A) is printed as a
//!    diagnostic: its drift rows, uncentred and scaled by `resc`, inflate it
//!    by up to 10⁶ without affecting the compared quantities.
//! 3. **Special cases.** Too few data: GSLIB's UNEST where gslib-rs's
//!    search fails. One datum: GSLIB's shortcut (F-014), checked as an exact
//!    relation (point cases only: block cases keep `ndmin ≥ 2`).
//! 4. **GSLIB's UNEST pattern** (`docs/spec/kt3d.md` step 4). A second
//!    configuration with every GSLIB policy (`SingularTest::GslibPivot`,
//!    `DriftDataRule::GslibUnestimated`, its drift frame) predicts where
//!    `kt3d` writes UNEST for a singular system or `1 ≤ na ≤ mdt`. Where
//!    gslib-rs's defaults would estimate there, the case must declare
//!    `ok_single_datum` (one datum), `drift_data_rule` (more) or
//!    `singular_test`.
//! 5. **Drift.** Weights, estimates and variances do not depend on the
//!    drift frame for a translation-closed basis, so they are compared in
//!    gslib-rs's centred frame; an incomplete basis needs the declared
//!    `drift_frame` deviation (GSLIB's frame). Lagrange multipliers depend
//!    on the frame and are compared without drift only.
//! 6. **Blocks** (`docs/spec/kt3d.md` step 3, D-057). `nxdis·nydis·nzdis = 1`
//!    is point kriging in `kt3d`, so such cases use `Support::Point`; others
//!    use a block of the grid spacing. The nugget-removal rule is gslib-rs's
//!    default unless the case declares the `block_coincidence` deviation,
//!    which selects `BlockCoincidence::Gslib`; such a case must contain a
//!    system where the two rules differ.

#[cfg(test)]
mod kt3d {
    use std::num::NonZeroUsize;

    use gslib_rs::error::Error;
    use gslib_rs::geometry::Point3;
    use gslib_rs::io::{Extraction, GslibData, Trimming, parse_gslib};
    use gslib_rs::kriging::kt3d::{
        CrossValidationExclusion, Estimation, JackknifeTarget, cross_validate, jackknife,
    };
    use gslib_rs::kriging::{
        BlockCoincidence, BlockSupport, Drift, DriftBasis, DriftDataRule, DriftFrame, DriftTerm,
        Estimator, GslibSystem, Kriging, LocalMeanResiduals, OnMissingSecondary, OnSingular,
        Policies, Quantity, SingularTest, Solution, Support, TrendVariance, VarianceReport,
    };
    use gslib_rs::model::{CovarianceModel, VariogramModel};
    use gslib_rs::sample::Sample;
    use gslib_rs::search::{
        BruteForce, Candidate, DataSearch, OnTooFewData, SearchEllipsoid, SuperBlock,
    };
    use harness::compare::{Comparison, DIRECT, Tolerance};
    use harness::kt3d::{
        Block, GslibSuperBlocks, ellipsoid, model, node, parse_block_covariance, parse_debug,
        parse_output,
    };
    use nalgebra::DMatrix;
    use oracle_case::Fixture;
    use oracle_case::kt3d::{DEBUG_FILE, Kriging as Kriging3d, OUTPUT_FILE, Params, Targets};

    /// GSLIB's unestimated code (`KT3D.INC`).
    const UNEST: f64 = -999.0;
    /// `k` in the solver bound `k · cond(A) · ε` (D-010), calibrated on these
    /// fixtures: the worst observed `|Δ| / (cond·ε·scale)` is 10.4, so 100
    /// leaves a factor of about 10 (D-035); cond(A) is gslib-rs's (D-066).
    const K: f64 = 100.0;

    /// What one fixture's comparison needs.
    struct Setup {
        p: Params,
        samples: Vec<Sample>,
        covariance: CovarianceModel,
        search: DataSearch,
        ellipsoid: SearchEllipsoid,
        /// The case's kriging, with its support and nugget rule.
        kriging: Kriging,
        /// The same with the other block rule (blocks only): to find the
        /// systems where the rules differ.
        other_rule: Option<Kriging>,
        /// Every GSLIB policy: predicts kt3d's UNEST nodes.
        gslib: Kriging,
        /// With the other local-mean residuals (local-mean cases only): to
        /// find the systems where they differ.
        other_residuals: Option<Kriging>,
        /// With the other trend variance (trend cases only): D-061's
        /// relation between them is checked against kt3d's `cbb`.
        other_trend: Option<Kriging>,
        /// The data's secondary values, aligned with `samples` (all `None`
        /// without `secondary_column`).
        secondary: Vec<Option<f64>>,
        /// The gridded file's values per node (empty without one).
        grid_secondary: Vec<Option<f64>>,
        /// kt3d's `mdt`: OK's constraint plus the drift terms (0 for SK).
        mdt: usize,
    }

    impl Setup {
        /// Solve `k` on the data `rows` at node `index` (target `t`).
        fn run(
            &self,
            k: &Kriging,
            rows: &[usize],
            t: Point3,
            index: usize,
        ) -> Result<Option<Solution>, Error> {
            let data: Vec<Sample> = rows.iter().map(|&r| self.samples[r]).collect();
            let values: Vec<Option<f64>> = rows.iter().map(|&r| self.secondary[r]).collect();
            k.solve_with(&data, &values, t, self.target_secondary(index))
        }

        /// The gridded secondary value at node `index`, if the case has one.
        fn target_secondary(&self, index: usize) -> Option<f64> {
            self.grid_secondary.get(index).copied().flatten()
        }

        /// Whether the case reads a gridded secondary file.
        fn has_grid_secondary(&self) -> bool {
            !self.grid_secondary.is_empty()
        }

        /// Whether the drift basis is incomplete, so gslib-rs's default frame
        /// rejects it (K11).
        fn gslib_frame_required(&self) -> bool {
            let terms: Vec<DriftTerm> = DriftTerm::ALL
                .into_iter()
                .zip(self.p.drift_flags())
                .filter_map(|(t, on)| on.then_some(t))
                .collect();
            let centred = Drift::new(
                DriftBasis::new(&terms),
                DriftFrame::Centred,
                DriftDataRule::Solve,
            );
            centred.is_err()
        }
    }

    /// How a configuration departs from gslib-rs's defaults.
    #[derive(Clone, Copy)]
    struct Mode {
        rule: BlockCoincidence,
        /// The drift frame.
        frame: Choice,
        /// The local-mean residuals.
        residuals: Choice,
        /// The trend variance.
        trend: Choice,
        /// Everything else: the singular test, the data rule, UNEST for
        /// singular systems and missing secondary values, raw variances.
        rest: Choice,
    }

    /// gslib-rs's default or GSLIB's legacy policy, for one aspect of a case.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Choice {
        Ours,
        Gslib,
    }

    impl Choice {
        const fn from_declared(declared: bool) -> Self {
            if declared { Self::Gslib } else { Self::Ours }
        }

        const fn flipped(self) -> Self {
            match self {
                Self::Ours => Self::Gslib,
                Self::Gslib => Self::Ours,
            }
        }
    }

    impl Mode {
        /// Every GSLIB policy: predicts kt3d's UNEST nodes.
        const ALL_GSLIB: Self = Self {
            rule: BlockCoincidence::Gslib,
            frame: Choice::Gslib,
            residuals: Choice::Gslib,
            trend: Choice::Gslib,
            rest: Choice::Gslib,
        };
    }

    /// The case's kriging configuration in `mode`.
    fn kriging(
        p: &Params,
        variogram: &VariogramModel,
        covariance: &CovarianceModel,
        mode: Mode,
    ) -> Result<Kriging, Error> {
        let support = if p.is_point() {
            Support::Point
        } else {
            let counts = p
                .discretisation
                .map(|n| NonZeroUsize::new(usize::try_from(n).unwrap()).unwrap());
            Support::Block(BlockSupport::new(p.grid_spacing, counts, mode.rule)?)
        };
        let terms: Vec<DriftTerm> = DriftTerm::ALL
            .into_iter()
            .zip(p.drift_flags())
            .filter_map(|(t, on)| on.then_some(t))
            .collect();
        let frame = if mode.frame == Choice::Gslib {
            DriftFrame::GslibLocal {
                cell_size: p.grid_spacing,
            }
        } else {
            DriftFrame::Centred
        };
        let legacy = mode.rest == Choice::Gslib;
        let data_rule = if legacy {
            DriftDataRule::GslibUnestimated
        } else {
            DriftDataRule::Solve
        };
        let quantity = match (p.estimate_trend, mode.trend == Choice::Gslib) {
            (false, _) => Quantity::Value,
            (true, true) => Quantity::Trend(TrendVariance::Gslib),
            (true, false) => Quantity::Trend(TrendVariance::Error),
        };
        let on_missing = if legacy {
            OnMissingSecondary::Unestimated
        } else {
            OnMissingSecondary::Error
        };
        let estimator = match p.kriging {
            Kriging3d::Simple => Estimator::Simple {
                mean: p.sk_mean,
                model: covariance.clone(),
            },
            Kriging3d::Ordinary => Estimator::Ordinary {
                model: variogram.clone(),
                drift: Drift::new(DriftBasis::new(&terms), frame, data_rule)?.estimating(quantity),
            },
            Kriging3d::LocalMean => Estimator::LocalMean {
                model: covariance.clone(),
                residuals: if mode.residuals == Choice::Gslib {
                    LocalMeanResiduals::GslibTargetMean
                } else {
                    LocalMeanResiduals::DataMeans
                },
                on_missing,
            },
            Kriging3d::ExternalDrift => Estimator::Ordinary {
                model: variogram.clone(),
                drift: Drift::new(DriftBasis::new(&terms), frame, data_rule)?
                    .with_external(on_missing)
                    .estimating(quantity),
            },
        };
        let policies = if legacy {
            Policies {
                on_singular: OnSingular::Unestimated,
                singular_test: SingularTest::GslibPivot(GslibSystem::new(
                    p.grid_spacing,
                    p.search_radii[0],
                )?),
                variance: VarianceReport::Raw,
            }
        } else {
            Policies::default()
        };
        Kriging::new(estimator, support, policies)
    }

    /// The data's secondary column, trimmed as kt3d trims it (lines
    /// 306-312) and aligned with the kept rows, and the gridded file's values
    /// per node, trimmed by the case's limits (lines 657-667).
    fn read_secondary(
        f: &Fixture,
        p: &Params,
        data: &GslibData,
        kept: &[usize],
        trimming: Trimming,
    ) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
        let secondary: Vec<Option<f64>> = match p.secondary_column {
            0 => vec![None; kept.len()],
            c => {
                let col = data
                    .extract(usize::try_from(c - 1).unwrap(), &Extraction::new(trimming))
                    .unwrap();
                kept.iter().map(|&r| col[r]).collect()
            }
        };
        let grid_secondary: Vec<Option<f64>> =
            p.secondary_grid.as_ref().map_or_else(Vec::new, |file| {
                let grid =
                    parse_gslib(&std::fs::read_to_string(f.dir.join(file)).unwrap()).unwrap();
                grid.extract(
                    usize::try_from(p.secondary_grid_column - 1).unwrap(),
                    &Extraction::new(trimming),
                )
                .unwrap()
            });
        (secondary, grid_secondary)
    }

    fn setup(f: &Fixture) -> Setup {
        let p = Params::from_table(&f.case.parameters).unwrap();
        let data = parse_gslib(&std::fs::read_to_string(f.dir.join(&p.data)).unwrap()).unwrap();
        let trimming = p
            .trimming_limits
            .map_or(Trimming::NONE, |[lo, hi]| Trimming::limits(lo, hi).unwrap());
        let values = data
            .extract(
                usize::try_from(p.variable_column - 1).unwrap(),
                &Extraction::new(trimming),
            )
            .unwrap();
        // A coordinate column of 0 means the grid origin in kt3d (F-014).
        let coordinate = |axis: usize| -> Vec<f64> {
            match p.coordinate_columns[axis] {
                0 => vec![p.grid_origin[axis]; data.nrows()],
                c => data.column(usize::try_from(c - 1).unwrap()).unwrap(),
            }
        };
        let (xs, ys, zs) = (coordinate(0), coordinate(1), coordinate(2));
        let kept: Vec<usize> = (0..data.nrows()).filter(|&r| values[r].is_some()).collect();
        let samples = kept
            .iter()
            .map(|&r| Sample::new(Point3::new(xs[r], ys[r], zs[r]), values[r].unwrap()).unwrap())
            .collect();
        let (secondary, grid_secondary) = read_secondary(f, &p, &data, &kept, trimming);
        let variogram = model(p.nugget, &p.structures).unwrap();
        let covariance = CovarianceModel::try_from(variogram.clone()).unwrap();
        let ellipsoid = ellipsoid(&p).unwrap();
        let mut search = DataSearch::new(
            ellipsoid,
            usize::try_from(p.min_data).unwrap(),
            usize::try_from(p.max_data).unwrap(),
        )
        .unwrap();
        if let Some(n) = NonZeroUsize::new(usize::try_from(p.per_octant).unwrap()) {
            search = search.with_octants(n).unwrap();
        }
        let declared = |q: &str| f.case.expected_deviations.iter().any(|d| d.quantity == q);
        let (rule, other) = if declared("block_coincidence") {
            (BlockCoincidence::Gslib, BlockCoincidence::Model)
        } else {
            (BlockCoincidence::Model, BlockCoincidence::Gslib)
        };
        let ours_mode = Mode {
            rule,
            frame: Choice::from_declared(declared("drift_frame")),
            residuals: Choice::from_declared(declared("local_mean_residuals")),
            trend: Choice::from_declared(declared("trend_variance")),
            rest: Choice::Ours,
        };
        let build = |mode| kriging(&p, &variogram, &covariance, mode).unwrap();
        let ours = build(ours_mode);
        let other_trend = p.estimate_trend.then(|| {
            build(Mode {
                trend: ours_mode.trend.flipped(),
                ..ours_mode
            })
        });
        let other_residuals = (p.kriging == Kriging3d::LocalMean).then(|| {
            build(Mode {
                residuals: ours_mode.residuals.flipped(),
                ..ours_mode
            })
        });
        let other_rule = (!p.is_point()).then(|| {
            build(Mode {
                rule: other,
                ..ours_mode
            })
        });
        let gslib = build(Mode::ALL_GSLIB);
        let mdt = match p.kriging {
            Kriging3d::Simple | Kriging3d::LocalMean => 0,
            Kriging3d::Ordinary => 1 + p.drift_terms.len(),
            Kriging3d::ExternalDrift => 2 + p.drift_terms.len(),
        };
        Setup {
            p,
            samples,
            covariance,
            search,
            ellipsoid,
            kriging: ours,
            other_rule,
            gslib,
            other_residuals,
            other_trend,
            secondary,
            grid_secondary,
            mdt,
        }
    }

    /// The rows of GSLIB's selected data, matched by value (exact) and
    /// location (GSLIB's debug coordinates are `xa + xloc − xsiz/2`, so
    /// within rounding of the data file's).
    fn gslib_rows(block: &Block, samples: &[Sample]) -> Result<Vec<usize>, String> {
        let mut used = vec![false; samples.len()];
        block
            .data
            .iter()
            .map(|&[x, y, z, v, _]| {
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
                let row = (0..samples.len()).find(|&r| {
                    let s = samples[r];
                    let l = s.location();
                    !used[r]
                        && s.value().to_bits() == v.to_bits()
                        && close(x, l.x)
                        && close(y, l.y)
                        && close(z, l.z)
                });
                row.inspect(|&r| used[r] = true)
                    .ok_or_else(|| format!("no datum matches GSLIB's ({x}, {y}, {z}) = {v}"))
            })
            .collect()
    }

    /// Whether GSLIB's selection `g` is a valid choice for gslib-rs's `ours`
    /// under D-024: the same number of data at each distance, the same data
    /// strictly inside the farthest selected distance, and in order.
    fn valid_tie_choice(g: &[usize], ours: &[usize], q: &dyn Fn(usize) -> f64) -> bool {
        let bits = |rows: &[usize]| {
            let mut b: Vec<u64> = rows.iter().map(|&r| q(r).to_bits()).collect();
            b.sort_unstable();
            b
        };
        let ordered = g.windows(2).all(|w| q(w[0]) <= q(w[1]));
        let cut = ours.iter().map(|&r| q(r)).fold(0.0, f64::max);
        let inner = |rows: &[usize]| {
            let mut v: Vec<usize> = rows.iter().copied().filter(|&r| q(r) < cut).collect();
            v.sort_unstable();
            v
        };
        g.len() == ours.len() && ordered && bits(g) == bits(ours) && inner(g) == inner(ours)
    }

    /// The 2-norm condition number of a square matrix.
    fn condition(a: &DMatrix<f64>) -> f64 {
        let s = a.singular_values();
        let max = s.iter().copied().fold(0.0, f64::max);
        let min = s.iter().copied().fold(f64::INFINITY, f64::min);
        max / min
    }

    /// cond(A) for GSLIB's system (covariances, OK bordered by `unbias =
    /// C(0)`, drift rows at `x − xloc + xsiz/2` scaled by `resc`, `KT3D.FOR`
    /// lines 763–930), rebuilt here independently of the library: a
    /// diagnostic only since D-066.
    #[expect(
        clippy::suboptimal_flops,
        reason = "GSLIB is built with -ffp-contract=off: reproduce its unfused arithmetic"
    )]
    fn gslib_conditioning(s: &Setup, rows: &[usize], target: Point3, index: usize) -> f64 {
        let data: Vec<Sample> = rows.iter().map(|&r| s.samples[r]).collect();
        let count = data.len();
        let border = usize::from(matches!(
            s.p.kriging,
            Kriging3d::Ordinary | Kriging3d::ExternalDrift
        ));
        let terms: Vec<DriftTerm> = DriftTerm::ALL
            .into_iter()
            .zip(s.p.drift_flags())
            .filter_map(|(term, on)| on.then_some(term))
            .collect();
        let external = s.p.kriging == Kriging3d::ExternalDrift;
        let size = count + border + terms.len() + usize::from(external);
        let c0 = s.covariance.sill();
        let radius = s.p.search_radii[0];
        let resc = if radius * radius < 1.0 {
            2.0 * radius
        } else {
            4.0 * radius * radius
        } / c0.max(1e-4);
        // resce = covmax / max(extest, 0.0001) (line 669).
        let resce = c0 / s.target_secondary(index).unwrap_or(0.0).max(1e-4);
        let [sx, sy, sz] = s.p.grid_spacing;
        let local = |d: &Sample| {
            let l = d.location();
            [
                l.x - target.x + 0.5 * sx,
                l.y - target.y + 0.5 * sy,
                l.z - target.z + 0.5 * sz,
            ]
        };
        let extra = |i: usize, k: usize| {
            if k < border {
                c0
            } else if let Some(term) = terms.get(k - border) {
                term.eval(local(&data[i])) * resc
            } else {
                s.secondary[rows[i]].unwrap_or(f64::NAN) * resce
            }
        };
        let gslib = DMatrix::from_fn(size, size, |i, j| match (data.get(i), data.get(j)) {
            (Some(a), Some(b)) => s.covariance.covariance(a.location(), b.location()),
            (Some(_), None) => extra(i, j - count),
            (None, Some(_)) => extra(j, i - count),
            (None, None) => 0.0,
        });
        condition(&gslib)
    }

    /// The largest `|Δ| / (cond · ε · scale)` seen per quantity (calibration).
    #[derive(Default)]
    struct Calibration(Vec<(&'static str, f64)>);

    impl Calibration {
        fn note(&mut self, q: &'static str, ratio: f64) {
            match self.0.iter_mut().find(|(n, _)| *n == q) {
                Some((_, r)) => *r = r.max(ratio),
                None => self.0.push((q, ratio)),
            }
        }
    }

    fn solve(k: &Kriging, data: &[Sample], t: Point3) -> Solution {
        k.solve(data, t).unwrap().unwrap()
    }

    /// Compare a solved system: GSLIB's block against gslib-rs on GSLIB's
    /// selection.
    fn compare_block(
        cmp: &mut Comparison<'_>,
        cal: &mut Calibration,
        s: &Setup,
        block: &Block,
        rows: &[usize],
        (t, index): (Point3, usize),
        at: &dyn Fn() -> String,
    ) {
        let data: Vec<Sample> = rows.iter().map(|&r| s.samples[r]).collect();
        let ours = match s.run(&s.kriging, rows, t, index) {
            Ok(Some(ours)) => ours,
            other => {
                cmp.structure(false, || {
                    format!("{}: GSLIB solved, gslib-rs's defaults gave {other:?}", at())
                });
                return;
            }
        };
        // D-066: the bound uses gslib-rs's cond(A); GSLIB's is a diagnostic.
        let cond = ours.condition;
        cal.note("cond(A)", cond);
        cal.note("GSLIB cond(A)", gslib_conditioning(s, rows, t, index));
        let bound = cond * f64::EPSILON;
        let tolerance = Tolerance {
            relative: K * bound,
            absolute: 0.0,
        };
        let value_scale = data
            .iter()
            .map(|d| d.value().abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        let sill = s.covariance.sill();
        let mut check = |q: &'static str, o: f64, g: f64, scale: f64| {
            cal.note(q, (o - g).abs() / (bound * scale));
            cmp.value(q, o, g, scale, tolerance, at);
        };
        check("estimate", ours.estimate.value, block.estimate, value_scale);
        // Neither clamps the variance (D-063).
        check("variance", ours.estimate.variance, block.variance, sill);
        for (w, d) in ours.weights.iter().zip(&block.data) {
            check("weight", *w, d[4], 1.0);
        }
        if let (&[mu], Some(l)) = (ours.lagrange.as_slice(), block.lagrange) {
            // GSLIB prints s(na+1)·unbias, which is −μ of the variogram form;
            // estimating the trend (a zero data right-hand side) it is −μ − C(0).
            // With drift terms μ depends on the frame, so only without them.
            let expected = if s.p.estimate_trend { -mu - sill } else { -mu };
            check("lagrange", expected, l, sill);
        }
        // kt3d prints `s(na+1)` for every ktype but SK, even for the local
        // mean, whose system has no such row (a stale value): not compared.
        let ours_has = !ours.lagrange.is_empty();
        let gslib_has = block.lagrange.is_some() && s.p.kriging != Kriging3d::LocalMean;
        cmp.structure(ours_has == gslib_has, || {
            format!("{}: Lagrange multiplier present in one only", at())
        });
    }

    /// A target of a cross-validation or jackknife case, as `kt3d` reads it:
    /// every row of the file, untrimmed (`KT3D.FOR` lines 643–653).
    struct ValidationTarget {
        location: Point3,
        /// The raw value (`-999` included).
        truth: f64,
        /// The sample this row is, for cross-validation.
        sample: Option<usize>,
    }

    /// The targets `kt3d` reads: the data file (cross-validation) or the
    /// jackknife file, a coordinate column of 0 meaning the grid origin.
    fn validation_targets(fixture: &Fixture, setup: &Setup) -> Vec<ValidationTarget> {
        let p = &setup.p;
        let (file, [cx, cy, cz, cv, _]) = if p.targets == Targets::Jackknife {
            (p.jackknife_data.clone().unwrap(), p.jackknife_columns)
        } else {
            let [x, y, z] = p.coordinate_columns;
            (p.data.clone(), [x, y, z, p.variable_column, 0])
        };
        let data = parse_gslib(&std::fs::read_to_string(fixture.dir.join(file)).unwrap()).unwrap();
        let column = |c: u32, fallback: f64| -> Vec<f64> {
            match c {
                0 => vec![fallback; data.nrows()],
                c => data.column(usize::try_from(c - 1).unwrap()).unwrap(),
            }
        };
        let [x0, y0, z0] = p.grid_origin;
        let (xs, ys, zs, vs) = (
            column(cx, x0),
            column(cy, y0),
            column(cz, z0),
            column(cv, UNEST),
        );
        let mut next_sample = 0;
        (0..data.nrows())
            .map(|r| {
                let location = Point3::new(xs[r], ys[r], zs[r]);
                let sample = (p.targets == Targets::CrossValidation).then(|| {
                    let k = next_sample;
                    next_sample += 1;
                    k
                });
                ValidationTarget {
                    location,
                    truth: vs[r],
                    sample,
                }
            })
            .collect()
    }

    /// Compare a cross-validation or jackknife case (`docs/spec/kt3d.md` step
    /// 7, D-062): per target, kt3d's selection under its coincidence rule,
    /// its UNEST pattern, the solved systems (in file order), the output
    /// columns, and the library's `cross_validate`/`jackknife` end to end.
    #[expect(
        clippy::too_many_lines,
        reason = "one pass over the targets, case by case"
    )]
    fn check_validation(fixture: &Fixture, s: &Setup, name: &str) -> Vec<String> {
        let read = |file: &str| std::fs::read_to_string(fixture.dir.join(file)).unwrap();
        let out = parse_gslib(&read(OUTPUT_FILE)).unwrap();
        let blocks = parse_debug(&read(DEBUG_FILE)).unwrap();
        let gslib_blocks = GslibSuperBlocks::new(&s.p, &s.samples, &s.ellipsoid);
        let brute = BruteForce::new(&s.samples);
        let mut cmp = Comparison::new(&fixture.case);
        let mut cal = Calibration::default();
        let targets = validation_targets(fixture, s);
        cmp.structure(out.nrows() == targets.len() && out.ncols() == 7, || {
            format!(
                "{} x {} output, expected {} x 7",
                out.nrows(),
                out.ncols(),
                targets.len()
            )
        });
        if s.p.targets == Targets::CrossValidation {
            // gslib-rs cross-validates the extracted data only (D-062).
            cmp.structure(targets.len() == s.samples.len(), || {
                "cross-validation case with trimmed data rows: not compared".to_owned()
            });
        }
        let columns: Vec<Vec<f64>> = (0..7).map(|c| out.column(c).unwrap()).collect();
        let coincident = |t: Point3| {
            move |c: &Candidate| {
                let l = s.samples[c.row].location();
                (l.x - t.x).abs() + (l.y - t.y).abs() + (l.z - t.z).abs() < 1e-6
            }
        };
        // The library's drivers, end to end, with every GSLIB policy.
        let index = SuperBlock::new(&s.samples);
        let estimation = Estimation {
            kriging: &s.gslib,
            search: &s.search,
            on_too_few: OnTooFewData::Unestimated,
        };
        let driven = match s.p.targets {
            Targets::Jackknife => {
                let jk: Vec<JackknifeTarget> = targets
                    .iter()
                    .map(|t| JackknifeTarget {
                        location: t.location,
                        truth: (t.truth.to_bits() != UNEST.to_bits()).then_some(t.truth),
                        secondary: None,
                    })
                    .collect();
                jackknife(
                    estimation,
                    &index,
                    &s.secondary,
                    &jk,
                    CrossValidationExclusion::GslibCoincident,
                )
            }
            Targets::Grid | Targets::CrossValidation => cross_validate(
                estimation,
                &index,
                &s.secondary,
                CrossValidationExclusion::GslibCoincident,
            ),
        }
        .unwrap();
        let (mut solved, mut unestimated, mut differs) = (0, 0, 0);
        let mut next_block = blocks.iter();
        for (k, target) in targets.iter().enumerate() {
            let t = target.location;
            let at = || format!("target {k} at {t:?}");
            let row = |c: usize| columns[c][k];
            let (est, var, err) = (row(4), row(5), row(6));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
            cmp.structure(
                close(row(0), t.x) && close(row(1), t.y) && close(row(2), t.z),
                || format!("{}: kt3d wrote ({}, {}, {})", at(), row(0), row(1), row(2)),
            );
            cmp.structure(row(3).to_bits() == target.truth.to_bits(), || {
                format!(
                    "{}: true value {} written as {}",
                    at(),
                    target.truth,
                    row(3)
                )
            });
            let predicted = s.search.select_excluding(&gslib_blocks, t, coincident(t));
            let own = target.sample;
            let defaults = s.search.select_excluding(&brute, t, |c| own == Some(c.row));
            if predicted.as_ref().ok() != defaults.as_ref().ok() {
                differs += 1;
                cmp.structure(
                    cmp.is_expected_deviation("cross_validation_exclusion"),
                    || {
                        format!(
                            "{}: kt3d's coincidence rule drops other data, undeclared",
                            at()
                        )
                    },
                );
            }
            let gslib_unest = est.to_bits() == UNEST.to_bits();
            let lib = driven.get(k).and_then(|v| v.estimate);
            let solution = predicted.as_ref().ok().and_then(|rows| {
                s.run(&s.gslib, rows, t, usize::MAX)
                    .unwrap()
                    .map(|sol| (rows.clone(), sol))
            });
            let Some((rows, sol)) = solution else {
                unestimated += 1;
                cmp.structure(gslib_unest && var.to_bits() == UNEST.to_bits(), || {
                    format!("{}: GSLIB's rules say UNEST, kt3d wrote {est}, {var}", at())
                });
                cmp.structure(lib.is_none(), || {
                    format!("{}: the driver estimated {lib:?}", at())
                });
                continue;
            };
            solved += 1;
            cmp.structure(lib == Some(sol.estimate), || {
                format!("{}: driver {lib:?}, direct solve {:?}", at(), sol.estimate)
            });
            let Some(block) = next_block.next() else {
                cmp.structure(false, || {
                    format!("{}: no debug block for a solved system", at())
                });
                continue;
            };
            cmp.structure(block.estimate.to_bits() == est.to_bits(), || {
                format!("{}: kt3d.out and kt3d.dbg disagree", at())
            });
            let selected = match gslib_rows(block, &s.samples) {
                Ok(selected) => selected,
                Err(e) => {
                    cmp.structure(false, || format!("{}: {e}", at()));
                    continue;
                }
            };
            cmp.structure(selected == rows, || {
                format!("{}: kt3d selected {selected:?}, predicted {rows:?}", at())
            });
            compare_block(
                &mut cmp,
                &mut cal,
                s,
                block,
                &selected,
                (t, usize::MAX),
                &at,
            );
            let expected_err = if target.truth.to_bits() == UNEST.to_bits() {
                UNEST
            } else {
                est - target.truth
            };
            cmp.value("error", err, expected_err, 1.0, DIRECT, at);
        }
        cmp.structure(next_block.next().is_none(), || {
            "more debug blocks than solved systems".to_owned()
        });
        if cmp.is_expected_deviation("cross_validation_exclusion") {
            cmp.structure(differs > 0, || {
                "cross_validation_exclusion declared, but no target where the rules differ"
                    .to_owned()
            });
        }
        println!(
            "{name}: {} targets, {solved} solved, {unestimated} unestimated, \
             {differs} where kt3d's coincidence rule drops other data",
            targets.len()
        );
        for (quantity, r) in &cal.0 {
            if quantity.ends_with("cond(A)") {
                println!("{name}: largest {quantity} = {r:.3e}");
            } else {
                println!("{name}: worst {quantity} |Δ| / (cond·ε·scale) = {r:.3e}");
            }
        }
        cmp.failures()
            .iter()
            .map(|m| format!("{name}: {m}"))
            .collect()
    }

    /// Compare one fixture; returns its mismatches.
    #[expect(
        clippy::too_many_lines,
        reason = "one pass over the nodes, case by case"
    )]
    fn check(fixture: &Fixture) -> Vec<String> {
        let name = fixture
            .dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let s = setup(fixture);
        if s.p.targets != Targets::Grid {
            return check_validation(fixture, &s, &name);
        }
        let read = |file: &str| std::fs::read_to_string(fixture.dir.join(file)).unwrap();
        let out = parse_output(&read(OUTPUT_FILE)).unwrap();
        let blocks = parse_debug(&read(DEBUG_FILE)).unwrap();
        let cbb = parse_block_covariance(&read(DEBUG_FILE)).unwrap();
        let gslib_blocks = GslibSuperBlocks::new(&s.p, &s.samples, &s.ellipsoid);
        let brute = BruteForce::new(&s.samples);
        let mut cmp = Comparison::new(&fixture.case);
        let mut cal = Calibration::default();
        let nodes =
            s.p.grid_counts
                .iter()
                .map(|&n| usize::try_from(n).unwrap())
                .product::<usize>();
        cmp.structure(out.len() == nodes, || {
            format!("{} output rows, expected {nodes}", out.len())
        });
        let (mut misses, mut solved, mut unestimated, mut single, mut ties) = (0, 0, 0, 0, 0);
        let (mut rules_differ, mut singular, mut singular_both, mut few_for_drift) = (0, 0, 0, 0);
        let (mut residuals_differ, mut missing_target) = (0, 0);
        for (index, &(est, var)) in out.iter().enumerate().take(nodes) {
            let (ijk, t) = node(&s.p, index);
            let at = || format!("node {ijk:?}");
            let block = blocks.iter().find(|b| b.node == ijk);
            if s.has_grid_secondary() && s.target_secondary(index).is_none() {
                // kt3d tests the node's gridded value before searching
                // (lines 659-667): UNEST.
                missing_target += 1;
                cmp.structure(
                    est.to_bits() == UNEST.to_bits() && var.to_bits() == UNEST.to_bits(),
                    || {
                        format!(
                            "{}: trimmed secondary value, but kt3d wrote {est}, {var}",
                            at()
                        )
                    },
                );
                cmp.structure(block.is_none(), || {
                    format!("{}: unexpected debug block", at())
                });
                let defaults = s.run(&s.kriging, &[], t, index);
                let gslib = s.run(&s.gslib, &[], t, index);
                cmp.structure(matches!(gslib, Ok(None)), || {
                    format!("{}: GSLIB's policies gave {gslib:?}", at())
                });
                cmp.structure(
                    defaults.is_err() && cmp.is_expected_deviation("missing_secondary"),
                    || {
                        format!(
                            "{}: missing target value, defaults gave {defaults:?}, undeclared?",
                            at()
                        )
                    },
                );
                continue;
            }
            let predicted = s.search.select(&gslib_blocks, t);
            let ours = s.search.select(&brute, t);
            if predicted.as_ref().ok() != ours.as_ref().ok() {
                if misses == 0 {
                    let skipped: Vec<String> = ours
                        .iter()
                        .flatten()
                        .filter(|r| !predicted.as_ref().is_ok_and(|p| p.contains(r)))
                        .map(|&r| {
                            let d = s.samples[r];
                            format!(
                                "row {r} at {:?}, {:.3} of the radius",
                                d.location(),
                                s.ellipsoid.squared_distance(d.location(), t).sqrt()
                                    / s.ellipsoid.radius()
                            )
                        })
                        .collect();
                    println!(
                        "{name}: first skip at node {ijk:?} {t:?}: GSLIB wrote ({est}, {var}); \
                         skipped {skipped:?}"
                    );
                }
                misses += 1;
                cmp.structure(cmp.is_expected_deviation("picksup"), || {
                    format!(
                        "{}: GSLIB's super-blocks skip data gslib-rs selects, undeclared",
                        at()
                    )
                });
            }
            match predicted {
                Err(_) => {
                    unestimated += 1;
                    cmp.structure(
                        est.to_bits() == UNEST.to_bits() && var.to_bits() == UNEST.to_bits(),
                        || format!("{}: too few data, but GSLIB wrote {est}, {var}", at()),
                    );
                    cmp.structure(block.is_none(), || {
                        format!("{}: unexpected debug block", at())
                    });
                }
                Ok(rows) if rows.len() == 1 && s.p.kriging == Kriging3d::Simple => {
                    // F-014: kt3d returns the datum and 2(C(0) − C(h)).
                    single += 1;
                    cmp.structure(s.p.is_point(), || {
                        format!(
                            "{}: one datum in a block case, not compared (keep ndmin >= 2)",
                            at()
                        )
                    });
                    let d = s.samples[rows[0]];
                    let c0 = s.covariance.sill();
                    let ch = s.covariance.covariance(d.location(), t);
                    cmp.value(
                        "single_datum_value",
                        d.value(),
                        est,
                        d.value().abs().max(1.0),
                        DIRECT,
                        at,
                    );
                    cmp.value(
                        "single_datum_variance",
                        2.0 * (c0 - ch),
                        var,
                        c0,
                        DIRECT,
                        at,
                    );
                    cmp.structure(block.is_none(), || {
                        format!("{}: unexpected debug block", at())
                    });
                    let o = solve(&s.kriging, &[d], t).estimate;
                    let quantity = if s.p.kriging == Kriging3d::Simple {
                        "sk_single_datum"
                    } else {
                        "estimate"
                    };
                    cmp.value(quantity, o.value, est, d.value().abs().max(1.0), DIRECT, at);
                }
                Ok(rows) => {
                    if s.run(&s.gslib, &rows, t, index).unwrap().is_none() {
                        // GSLIB's own rules leave this node unestimated.
                        unestimated += 1;
                        cmp.structure(
                            est.to_bits() == UNEST.to_bits() && var.to_bits() == UNEST.to_bits(),
                            || {
                                format!(
                                    "{}: GSLIB's rules say UNEST, kt3d wrote {est}, {var}",
                                    at()
                                )
                            },
                        );
                        cmp.structure(block.is_none(), || {
                            format!("{}: unexpected debug block", at())
                        });
                        let defaults = s.run(&s.kriging, &rows, t, index);
                        let reason = if rows.len() > s.mdt {
                            singular += 1;
                            "singular_test"
                        } else if rows.len() == 1 {
                            single += 1;
                            "ok_single_datum"
                        } else {
                            few_for_drift += 1;
                            "drift_data_rule"
                        };
                        let both_singular = matches!(defaults, Err(Error::SingularSystem { .. }));
                        if both_singular {
                            singular_both += 1;
                        }
                        cmp.structure(both_singular || cmp.is_expected_deviation(reason), || {
                            format!(
                                "{}: kt3d writes UNEST ({reason}), gslib-rs's defaults give \
                                 {defaults:?}, undeclared",
                                at()
                            )
                        });
                        continue;
                    }
                    solved += 1;
                    let Some(block) = block else {
                        cmp.structure(false, || {
                            format!("{}: no debug block for a solved system", at())
                        });
                        continue;
                    };
                    cmp.value(
                        "node",
                        t.x,
                        block.location[0],
                        s.p.grid_spacing[0],
                        DIRECT,
                        at,
                    );
                    cmp.value(
                        "node",
                        t.y,
                        block.location[1],
                        s.p.grid_spacing[1],
                        DIRECT,
                        at,
                    );
                    cmp.value(
                        "node",
                        t.z,
                        block.location[2],
                        s.p.grid_spacing[2],
                        DIRECT,
                        at,
                    );
                    cmp.structure(est.to_bits() == block.estimate.to_bits(), || {
                        format!("{}: kt3d.out and kt3d.dbg disagree", at())
                    });
                    let selected = match gslib_rows(block, &s.samples) {
                        Ok(selected) => selected,
                        Err(e) => {
                            cmp.structure(false, || format!("{}: {e}", at()));
                            continue;
                        }
                    };
                    let distance =
                        |r: usize| s.ellipsoid.squared_distance(s.samples[r].location(), t);
                    if selected != rows {
                        ties += 1;
                        let ok = cmp.is_expected_deviation("search_ties")
                            && valid_tie_choice(&selected, &rows, &distance);
                        cmp.structure(ok, || {
                            format!(
                                "{}: GSLIB selected rows {selected:?}, predicted {rows:?}",
                                at()
                            )
                        });
                    }
                    compare_block(&mut cmp, &mut cal, &s, block, &selected, (t, index), &at);
                    if let Some(other) = &s.other_rule {
                        let a = s.run(&s.kriging, &selected, t, index).unwrap().unwrap();
                        let b = s.run(other, &selected, t, index).unwrap().unwrap();
                        if a.estimate != b.estimate {
                            rules_differ += 1;
                        }
                    }
                    if let Some(other) = &s.other_trend {
                        // D-061: GSLIB's trend variance is C̄(B, B) + wᵀCw,
                        // with kt3d's own cbb.
                        let a = s.run(&s.kriging, &selected, t, index).unwrap().unwrap();
                        let b = s.run(other, &selected, t, index).unwrap().unwrap();
                        let (gslib_v, error_v) = if cmp.is_expected_deviation("trend_variance") {
                            (a.estimate.variance, b.estimate.variance)
                        } else {
                            (b.estimate.variance, a.estimate.variance)
                        };
                        cmp.value(
                            "trend_variance_relation",
                            gslib_v - error_v,
                            cbb,
                            s.covariance.sill(),
                            DIRECT,
                            at,
                        );
                    }
                    if let Some(other) = &s.other_residuals {
                        let a = s.run(&s.kriging, &selected, t, index).unwrap().unwrap();
                        let b = s.run(other, &selected, t, index).unwrap().unwrap();
                        if a.estimate != b.estimate {
                            residuals_differ += 1;
                        }
                    }
                }
            }
        }
        cmp.structure(blocks.len() == solved, || {
            format!("{} debug blocks, {solved} solved systems", blocks.len())
        });
        if cmp.is_expected_deviation("block_coincidence") {
            cmp.structure(!s.p.is_point() && rules_differ > 0, || {
                "block_coincidence declared, but no system where the rules differ".to_owned()
            });
        }
        if cmp.is_expected_deviation("local_mean_residuals") {
            cmp.structure(residuals_differ > 0, || {
                "local_mean_residuals declared, but no system where the residuals differ".to_owned()
            });
        }
        if s.has_grid_secondary() {
            println!(
                "{name}: {missing_target} nodes with a trimmed secondary value; \
                 {residuals_differ} systems where the local-mean residuals differ"
            );
        }
        if s.gslib_frame_required() {
            cmp.structure(cmp.is_expected_deviation("drift_frame"), || {
                "incomplete drift basis without the drift_frame deviation".to_owned()
            });
        }
        println!(
            "{name}: {singular} singular for GSLIB's pivot test ({singular_both} also for \
             gslib-rs's rank test), {few_for_drift} with 2 <= na <= mdt"
        );
        if !s.p.is_point() {
            println!(
                "{name}: block {:?}; {rules_differ} systems where the nugget rules differ",
                s.p.discretisation
            );
        }
        println!(
            "{name}: {solved} solved, {single} single-datum, {unestimated} unestimated, \
             {misses} nodes where GSLIB's super-blocks skip in-range data, \
             {ties} where GSLIB chose other tied data"
        );
        for (quantity, r) in &cal.0 {
            if quantity.ends_with("cond(A)") {
                println!("{name}: largest {quantity} = {r:.3e}");
            } else {
                println!("{name}: worst {quantity} |Δ| / (cond·ε·scale) = {r:.3e}");
            }
        }
        cmp.failures()
            .iter()
            .map(|m| format!("{name}: {m}"))
            .collect()
    }

    #[test]
    fn point_kriging_matches_gslib() {
        let fixtures: Vec<_> = oracle_case::discover(&harness::fixture_root())
            .unwrap()
            .into_iter()
            .filter(|f| f.case.program == "kt3d")
            .collect();
        assert!(!fixtures.is_empty(), "no kt3d fixtures found");
        let failures: Vec<String> = fixtures.iter().flat_map(check).collect();
        assert!(
            failures.is_empty(),
            "{} mismatches:\n{}",
            failures.len(),
            failures
                .iter()
                .take(40)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}
