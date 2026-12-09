//! Complementarity conditions (`Model::complementarity`) solved by the filter method's exact
//! penalty loop (docs/numerical/complementarity.md): a disjunction whose optimum is known in
//! closed form, a condition that cannot be met (reported, never a success), the copies a
//! transcription makes, and the interim method's refusal.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::{Model, Sense, Values};
use gekko_rs_core::transcribe::transcribe;
use gekko_rs_core::{CompiledModel, ErrorKind};
use gekko_rs_solvers::{solve, Algorithm, SolveOptions, SolveStatus};

fn run(m: Model, opts: &SolveOptions) -> gekko_rs_solvers::SolveReport {
    let p = m.parameter_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    solve(&d, &p, opts).unwrap()
}

/// min −x − 2y over x, y ∈ [0, 1] with x ⊥ y: the feasible set is the two edges x = 0 and
/// y = 0, and the optimum is (0, 1) with objective −2 (the other edge gives at best −1). Without
/// the condition the optimum would be (1, 1).
fn disjunction(scale: f64) -> Model {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.5, Some(0.0), Some(1.0));
    let y = b.variable("y", 0.5, Some(0.0), Some(1.0));
    let (xe, ye) = (b.var(x), b.var(y));
    b.complementarity("w", xe, ye, 0.25, origin("x ⊥ y", None));
    let two = b.num(2.0);
    let ty = b.mul(two, ye);
    let s = b.add(xe, ty);
    let k = b.num(-scale);
    let f = b.mul(k, s);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b.finish()
}

#[test]
fn disjunction_reaches_the_better_edge() {
    for scale in [1.0, 1e4] {
        let r = run(disjunction(scale), &SolveOptions::default());
        assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
        assert!(r.x[0].abs() < 1e-6, "x = {}", r.x[0]);
        assert!((r.x[1] - 1.0).abs() < 1e-6, "y = {}", r.x[1]);
        assert!((r.objective + 2.0 * scale).abs() < 1e-6 * scale);
        assert!(r.x[2].abs() <= 1e-8, "slot {}", r.x[2]);
        assert!(r.message.contains("penalty weight"), "{}", r.message);
    }
}

#[test]
fn a_condition_that_cannot_hold_is_reported() {
    // x = 1 and y = 1 by constraints: x · y = 1 at every penalty weight.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.5, Some(0.0), Some(2.0));
    let y = b.variable("y", 0.5, Some(0.0), Some(2.0));
    let (xe, ye) = (b.var(x), b.var(y));
    let one = b.num(1.0);
    b.equal(xe, one, origin("x = 1", None));
    b.equal(ye, one, origin("y = 1", None));
    b.complementarity("w", xe, ye, 0.25, origin("x ⊥ y", None));
    let r = run(b.finish(), &SolveOptions::default());
    assert_eq!(
        r.status,
        SolveStatus::ComplementarityFailed,
        "{}",
        r.message
    );
    assert!(!r.status.is_success());
    assert!(r.message.contains("not met"), "{}", r.message);
}

#[test]
fn transcription_keeps_a_slot_at_every_solved_node() {
    // One slot variable on a 3-point grid with NODES = 3: 2 intervals × 2 nodes after t_0.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.5, Some(0.0), Some(1.0));
    let y = b.variable("y", 0.5, Some(0.0), Some(1.0));
    b.set_variable_values(x, Values::Trajectory(vec![0.5; 3]));
    b.set_variable_values(y, Values::Trajectory(vec![0.5; 3]));
    let (xe, ye) = (b.var(x), b.var(y));
    let w = b.complementarity("w", xe, ye, 0.25, origin("x ⊥ y", None));
    b.set_variable_values(w, Values::Trajectory(vec![0.25; 3]));
    let t = transcribe(&b.finish(), &[0.0, 1.0, 2.0], 3).unwrap();
    let slots: Vec<_> = t.model.complementarity.iter().map(|c| c.slot).collect();
    assert_eq!(slots.len(), 4);
    assert_eq!(slots.as_slice(), &t.nodes[w.index()][1..]);
}

#[test]
fn the_interim_method_refuses_complementarity() {
    let m = disjunction(1.0);
    let p = m.parameter_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    let opts = SolveOptions {
        algorithm: Algorithm::Interim,
        ..Default::default()
    };
    let e = solve(&d, &p, &opts).unwrap_err();
    assert!(e
        .diagnostics
        .iter()
        .any(|d| d.kind == ErrorKind::UnsupportedFeature));
}
