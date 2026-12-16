//! Integer variables by branch and bound (`minlp::solve_minlp`, ADR-0017). Every expected
//! answer comes from enumerating the integer values by hand or by brute force in the test, not
//! from the solver.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::ids::VariableId;
use gekko_rs_core::model::{Model, PinTarget, Sense};
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::minlp::{solve_minlp, MinlpOptions, MinlpStats, MinlpStop};
use gekko_rs_solvers::{SolveOptions, SolveReport, SolveStatus};

fn run(m: Model, mo: &MinlpOptions) -> (SolveReport, MinlpStats) {
    let p = m.parameter_point().unwrap();
    let x0 = m.initial_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    solve_minlp(&d, &x0, &p, &SolveOptions::default(), mo).unwrap()
}

fn int(b: &mut ModelBuilder, name: &str, x0: f64, lo: f64, hi: f64) -> VariableId {
    let v = b.variable(name, x0, Some(lo), Some(hi));
    b.integer(PinTarget::Variable(v));
    v
}

/// min (k − t)² over whole k ∈ [0, 5].
fn nearest(t: f64) -> Model {
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.0, 0.0, 5.0);
    let ke = b.var(k);
    let c = b.num(t);
    let d = b.sub(ke, c);
    let two = b.num(2.0);
    let f = b.pow(d, two);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b.finish()
}

#[test]
fn nearest_whole_number() {
    for (t, k) in [
        (2.3, 2.0),
        (2.7, 3.0),
        (0.2, 0.0),
        (7.0, 5.0),
        (2.0005, 2.0),
    ] {
        let (r, s) = run(nearest(t), &MinlpOptions::default());
        assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
        assert_eq!(r.x[0], k, "t = {t}: {}", r.message);
        assert!((r.objective - (k - t) * (k - t)).abs() < 1e-8);
        assert_eq!(s.stop, MinlpStop::Finished);
        assert!(r.message.contains("integer solution"), "{}", r.message);
    }
}

#[test]
fn knapsack_matches_enumeration() {
    // max Σ v_i z_i s.t. Σ w_i z_i ≤ cap, z binary.
    let v = [10.0, 13.0, 7.0, 8.0, 4.0, 9.0];
    let w = [3.0, 4.0, 2.0, 3.0, 1.0, 4.0];
    let cap = 9.0;
    let mut best = f64::NEG_INFINITY;
    for mask in 0u32..(1 << v.len()) {
        let (mut vv, mut ww) = (0.0, 0.0);
        for i in 0..v.len() {
            if mask & (1 << i) != 0 {
                vv += v[i];
                ww += w[i];
            }
        }
        if ww <= cap {
            best = f64::max(best, vv);
        }
    }
    let mut b = ModelBuilder::new();
    let z: Vec<VariableId> = (0..v.len())
        .map(|i| int(&mut b, &format!("z{i}"), 0.0, 0.0, 1.0))
        .collect();
    let mut val = b.num(0.0);
    let mut wt = b.num(0.0);
    for i in 0..v.len() {
        let ze = b.var(z[i]);
        let cv = b.num(v[i]);
        let cw = b.num(w[i]);
        let tv = b.mul(cv, ze);
        let tw = b.mul(cw, ze);
        val = b.add(val, tv);
        wt = b.add(wt, tw);
    }
    let c = b.num(cap);
    b.less_equal(wt, c, origin("capacity", None));
    b.objective(val, Sense::Maximize, origin("value", None));
    let (r, s) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(
        (-r.objective - best).abs() < 1e-6,
        "{} vs {best}",
        -r.objective
    );
    assert!(r.x.iter().all(|&x| x == 0.0 || x == 1.0), "{:?}", r.x);
    assert!(s.nodes > 1);
}

#[test]
fn mixed_integer_and_continuous() {
    // min (x − 1.6)² + (k − x)² + 0.3 (y − k)² with k ∈ {0..4}, x, y continuous; for fixed k the
    // continuous optimum is x = (1.6 + k)/2, y = k, objective (k − 1.6)²/2: best k = 2.
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 4.0, 0.0, 4.0);
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 0.0, None, None);
    let (ke, xe, ye) = (b.var(k), b.var(x), b.var(y));
    let two = b.num(2.0);
    let c = b.num(1.6);
    let d1 = b.sub(xe, c);
    let t1 = b.pow(d1, two);
    let d2 = b.sub(ke, xe);
    let t2 = b.pow(d2, two);
    let d3 = b.sub(ye, ke);
    let s3 = b.pow(d3, two);
    let w = b.num(0.3);
    let t3 = b.mul(w, s3);
    let f = b.add(t1, t2);
    let f = b.add(f, t3);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (r, _) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(r.x[0], 2.0);
    assert!(
        (r.x[1] - 1.8).abs() < 1e-6 && (r.x[2] - 2.0).abs() < 1e-6,
        "{:?}",
        r.x
    );
    assert!((r.objective - 0.08).abs() < 1e-8);
}

#[test]
fn nonlinear_constraint_matches_enumeration() {
    // min (a − 3.4)² + (b − 1.2)² s.t. a² + b² ≤ 10, a, b whole in [−5, 5].
    let mut best = (f64::INFINITY, 0.0, 0.0);
    for a in -5..=5 {
        for bb in -5..=5 {
            let (a, bb) = (a as f64, bb as f64);
            if a * a + bb * bb <= 10.0 {
                let f = (a - 3.4f64).powi(2) + (bb - 1.2f64).powi(2);
                if f < best.0 {
                    best = (f, a, bb);
                }
            }
        }
    }
    let mut b = ModelBuilder::new();
    let a = int(&mut b, "a", 0.0, -5.0, 5.0);
    let bv = int(&mut b, "b", 0.0, -5.0, 5.0);
    let (ae, be) = (b.var(a), b.var(bv));
    let two = b.num(2.0);
    let a2 = b.pow(ae, two);
    let b2 = b.pow(be, two);
    let r2 = b.add(a2, b2);
    let ten = b.num(10.0);
    b.less_equal(r2, ten, origin("disc", None));
    let ca = b.num(3.4);
    let cb = b.num(1.2);
    let da = b.sub(ae, ca);
    let db = b.sub(be, cb);
    let fa = b.pow(da, two);
    let fb = b.pow(db, two);
    let f = b.add(fa, fb);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let (r, _) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!((r.x[0], r.x[1]), (best.1, best.2), "{}", r.message);
    assert!((r.objective - best.0).abs() < 1e-8);
}

#[test]
fn no_integer_solution_is_a_failure() {
    // 2 k = 3 has no whole solution; bounds with no whole number between them either.
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.0, 0.0, 5.0);
    let ke = b.var(k);
    let two = b.num(2.0);
    let lhs = b.mul(two, ke);
    let three = b.num(3.0);
    b.equal(lhs, three, origin("2k = 3", None));
    let (r, s) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::LocallyInfeasible, "{}", r.message);
    assert!(!r.status.is_success());
    assert!(r.message.contains("no integer solution"), "{}", r.message);
    assert_eq!(s.incumbent, None);

    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.6, 0.5, 0.7);
    let ke = b.var(k);
    b.objective(ke, Sense::Minimize, origin("objective", None));
    let (r, s) = run(b.finish(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::LocallyInfeasible, "{}", r.message);
    assert_eq!(s.nodes, 0);
}

#[test]
fn node_limit_without_a_solution_is_a_failure() {
    let mo = MinlpOptions {
        max_nodes: 1,
        ..Default::default()
    };
    let (r, s) = run(nearest(2.4), &mo);
    assert_eq!(s.stop, MinlpStop::NodeLimit);
    assert_eq!(r.status, SolveStatus::MaxIterations, "{}", r.message);
}

#[test]
fn relaxation_only_when_asked() {
    let mo = MinlpOptions {
        relax: true,
        ..Default::default()
    };
    let (r, s) = run(nearest(2.4), &mo);
    assert_eq!(s.stop, MinlpStop::Relaxed);
    assert!((r.x[0] - 2.4).abs() < 1e-6);
    assert!(r.message.contains("relaxed by request"), "{}", r.message);
}

#[test]
fn abs3_switch_rows() {
    // GEKKO abs3 with x = −2.5 fixed: (1 − b) x ≤ 0, −b x ≤ 0, y = (1 − b)(−x) + b x, b binary:
    // b = 0, y = 2.5. With b fixed the two switch rows are constant and one sits on its bound.
    for (x, b_want, y_want) in [(-2.5, 0.0, 2.5), (3.0, 1.0, 3.0)] {
        let mut b = ModelBuilder::new();
        let bv = int(&mut b, "b", 0.0, 0.0, 1.0);
        let y = b.variable("y", 0.0, None, None);
        let (be, ye) = (b.var(bv), b.var(y));
        let xe = b.num(x);
        let one = b.num(1.0);
        let zero = b.num(0.0);
        let omb = b.sub(one, be);
        let r1 = b.mul(omb, xe);
        b.less_equal(r1, zero, origin("r1", None));
        let nx = b.num(-x);
        let r2 = b.mul(be, nx);
        b.less_equal(r2, zero, origin("r2", None));
        let t1 = b.mul(omb, nx);
        let t2 = b.mul(be, xe);
        let rhs = b.add(t1, t2);
        b.equal(ye, rhs, origin("y", None));
        let (r, s) = run(b.finish(), &MinlpOptions::default());
        assert_eq!(
            r.status,
            SolveStatus::Converged,
            "x = {x}: {} {s:?}",
            r.message
        );
        assert_eq!(r.x[0], b_want);
        // y is exact only to the solve tolerance: the relaxation's b sits within O(tol) of its bound.
        assert!((r.x[1] - y_want).abs() < 1e-6);
    }
}

/// min (k − 1.3)² − 0.5 (y − 3)² with k whole in [0, 4] and y in [−5, 10], started at y = 5.
/// Concave in y: the minimum over y is at a bound, y = −5 (−32) beats y = 10 (−24.5), so the
/// answer is k = 1, y = −5, objective 0.09 − 32 (by hand). From y = 5 the root relaxation
/// descends to the local minimum y = 10.
fn concave_in_y() -> Model {
    let mut b = ModelBuilder::new();
    let k = int(&mut b, "k", 0.0, 0.0, 4.0);
    let y = b.variable("y", 5.0, Some(-5.0), Some(10.0));
    let (ke, ye) = (b.var(k), b.var(y));
    let two = b.num(2.0);
    let c1 = b.num(1.3);
    let d1 = b.sub(ke, c1);
    let t1 = b.pow(d1, two);
    let c3 = b.num(3.0);
    let d2 = b.sub(ye, c3);
    let s2 = b.pow(d2, two);
    let h = b.num(-0.5);
    let t2 = b.mul(h, s2);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b.finish()
}

#[test]
fn root_starts_escape_a_local_root_relaxation() {
    // Review N-07 (2026-12-15), A-50: one start finds the local answer, the default starts
    // (user's, middle of the box, seeded points) find the better one.
    let one = MinlpOptions {
        root_starts: 1,
        ..MinlpOptions::default()
    };
    let (r1, _) = run(concave_in_y(), &one);
    assert_eq!(r1.status, SolveStatus::Converged, "{}", r1.message);
    assert!((r1.x[1] - 10.0).abs() < 1e-5, "{:?}", r1.x);
    let (r, s) = run(concave_in_y(), &MinlpOptions::default());
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert_eq!(r.x[0], 1.0);
    assert!((r.x[1] + 5.0).abs() < 1e-5, "{:?}", r.x);
    assert!((r.objective - (0.09 - 32.0)).abs() < 1e-6);
    assert_eq!(s.stop, MinlpStop::Finished);
}

#[test]
fn root_starts_keep_the_convex_answer() {
    // A convex relaxation: every start reaches the same root, the search runs once from the
    // user's start and gives the same answer as one start.
    let one = MinlpOptions {
        root_starts: 1,
        ..MinlpOptions::default()
    };
    for t in [2.3, 2.7, 7.0] {
        let (r1, s1) = run(nearest(t), &one);
        let (r, s) = run(nearest(t), &MinlpOptions::default());
        assert_eq!(r.x, r1.x);
        assert_eq!(r.objective, r1.objective);
        assert_eq!(s.nodes, s1.nodes, "t = {t}");
        assert_eq!(s.nlp_solves, s1.nlp_solves + 3, "t = {t}");
    }
}
