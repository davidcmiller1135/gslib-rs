//! gslib-rs's exact-stream mode against the exact `sgsim` fixtures
//! (`docs/spec/sgsim.md` SG30, SG34; `docs/spec/rng.md` RN7; D-094 A).
//!
//! Each exact case has nothing to search: its search radius is below the
//! node spacing, so each node is `gmean + 1·gauinv(p)` (`SGSIM.FOR`
//! l. 939–958), back-transformed where the case has a transform, and each
//! datum the back-transform of its score (l. 982–1012). Per realization,
//! from one ACORN stream: one draw per node builds the random path, then one
//! draw per simulated node in path order gives its deviate. GSLIB's output
//! must equal gslib-rs's, bit for bit, in two ways:
//!
//! - the kernel's exact mode ([`GaussianSimulation::gslib_stream`] with
//!   GSLIB's arithmetic and policies), for every exact case (SG30, SG34);
//! - a prediction from the stream's building blocks alone (ACORN, the path,
//!   `gauinv`), for the cases without data or a transform (RN7): a check of
//!   the kernel's use of the stream that shares none of its code.

#[cfg(test)]
#[path = "sgsim_case/mod.rs"]
mod case;

#[cfg(test)]
mod sgsim {
    use gslib_rs::io::parse_gslib;
    use gslib_rs::random::{Acorn, gslib_path};
    use gslib_rs::simulation::{GaussianPolicies, GaussianSimulation, Grid};
    use gslib_rs::transform::{NormalArithmetic, ScorePolicies, gslib_gauinv};
    use harness::compare::{Comparison, DIRECT};
    use oracle_case::Fixture;
    use oracle_case::sgsim::{OUTPUT_FILE, Params};

    use super::case::{self, data, exact, grid, searches};

    /// The realizations the stream's building blocks predict, for a case
    /// without data or a transform (RN7).
    fn predicted(p: &Params, grid: &Grid) -> Vec<Vec<f64>> {
        let mut acorn = Acorn::gslib(u64::from(p.seed)).unwrap();
        let levels = (p.multiple_grid > 0).then(|| usize::try_from(p.multiple_grid).unwrap());
        (0..p.realizations)
            .map(|_| {
                let path = gslib_path(&mut acorn, grid, levels).unwrap();
                let mut values = vec![f64::NAN; grid.len()];
                for node in path {
                    values[node] = gslib_gauinv(acorn.next_acorni());
                }
                values
            })
            .collect()
    }

    /// The kernel's realizations in its exact mode: GSLIB's arithmetic,
    /// its policies and one ACORN stream (D-093).
    fn kernel(fixture: &Fixture, p: &Params, g: &Grid) -> Vec<Vec<f64>> {
        let d = data(&fixture.dir, p);
        let policies = (GaussianPolicies::gslib(), ScorePolicies::gslib());
        let config = case::config(&fixture.dir, p, g, &d, policies, NormalArithmetic::Gslib);
        let simulation = GaussianSimulation::new(&config, &d.samples, g, &searches(p)).unwrap();
        simulation
            .gslib_stream(u64::from(p.seed))
            .unwrap()
            .take(usize::try_from(p.realizations).unwrap())
            .map(|r| r.unwrap().values.into_iter().map(Option::unwrap).collect())
            .collect()
    }

    /// `ours` against GSLIB's output, bit for bit, labelled `what`.
    fn compare(fixture: &Fixture, what: &str, ours: &[f64]) -> Vec<String> {
        let name = fixture
            .dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let p = Params::from_table(&fixture.case.parameters).unwrap();
        let nodes = grid(&p).len();
        let out =
            parse_gslib(&std::fs::read_to_string(fixture.dir.join(OUTPUT_FILE)).unwrap()).unwrap();
        let gslib = out.column(0).unwrap();
        let mut cmp = Comparison::new(&fixture.case);
        cmp.structure(out.names() == ["value"], || {
            format!("columns {:?}", out.names())
        });
        cmp.structure(gslib.len() == ours.len(), || {
            format!("{} values, expected {}", gslib.len(), ours.len())
        });
        let mut identical = 0;
        for (i, (&o, &v)) in ours.iter().zip(&gslib).enumerate() {
            let at = || {
                format!(
                    "realization {}, node {}",
                    i.div_euclid(nodes) + 1,
                    i % nodes + 1
                )
            };
            cmp.value("value", o, v, 1.0, DIRECT, at);
            cmp.structure(o.to_bits() == v.to_bits(), || {
                format!("{}: {o:e} is not bit-identical to {v:e}", at())
            });
            identical += usize::from(o.to_bits() == v.to_bits());
        }
        println!(
            "{name} ({what}): {identical} of {} values bit-identical",
            gslib.len()
        );
        cmp.failures()
            .iter()
            .map(|m| format!("{name} ({what}): {m}"))
            .collect()
    }

    fn exact_fixtures() -> Vec<Fixture> {
        let fixtures: Vec<_> = oracle_case::discover(&harness::fixture_root())
            .unwrap()
            .into_iter()
            .filter(|f| f.case.program == "sgsim")
            .filter(|f| exact(&Params::from_table(&f.case.parameters).unwrap()))
            .collect();
        assert!(!fixtures.is_empty(), "no exact sgsim fixtures found");
        fixtures
    }

    fn report(failures: &[String]) {
        assert!(
            failures.is_empty(),
            "{} mismatches:\n{}",
            failures.len(),
            failures
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    #[test]
    fn exact_mode_reproduces_gslib() {
        // SG30, SG34: every exact case through the kernel.
        let fixtures = exact_fixtures();
        let mut failures = Vec::new();
        for fixture in &fixtures {
            let p = Params::from_table(&fixture.case.parameters).unwrap();
            let g = grid(&p);
            failures.extend(compare(
                fixture,
                "kernel",
                &kernel(fixture, &p, &g).concat(),
            ));
        }
        report(&failures);
    }

    #[test]
    fn gslib_streams_are_reproduced() {
        // RN7: the cases without data or a transform, from the building blocks.
        let fixtures: Vec<_> = exact_fixtures()
            .into_iter()
            .filter(|f| {
                let p = Params::from_table(&f.case.parameters).unwrap();
                p.data.is_none() && !p.transform
            })
            .collect();
        assert!(!fixtures.is_empty(), "no RN7 fixtures found");
        let mut failures = Vec::new();
        for fixture in &fixtures {
            let p = Params::from_table(&fixture.case.parameters).unwrap();
            failures.extend(compare(
                fixture,
                "stream",
                &predicted(&p, &grid(&p)).concat(),
            ));
        }
        report(&failures);
    }
}
