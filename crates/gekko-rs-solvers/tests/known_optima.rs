//! Interior-point validation against problems with known solutions (spec §8, ADR-0007).
//!
//! Hock–Schittkowski problems are from W. Hock and K. Schittkowski, *Test Examples for
//! Nonlinear Programming Codes*, Lecture Notes in Economics and Mathematical Systems 187,
//! Springer 1981 (problem statements and optima are mathematical facts; no code copied).
//! Tolerance: solutions to 1e-5 (absolute/relative), objective to 1e-6 relative, final primal
//! infeasibility ≤ 1e-6, with the solver's default tolerance 1e-8 used here for headroom.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ExprId, Func};
use gekko_rs_solvers::{solve, SolveOptions, SolveStatus};

fn opts() -> SolveOptions {
    SolveOptions {
        tol: 1e-8,
        ..Default::default()
    }
}

fn run(b: ModelBuilder) -> gekko_rs_solvers::SolveReport {
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let p = d.compiled().model().parameter_point().unwrap();
    solve(&d, &p, &opts()).unwrap()
}

fn assert_solution(r: &gekko_rs_solvers::SolveReport, x: &[f64], f: f64) {
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    for (a, e) in r.x.iter().zip(x) {
        assert!(
            (a - e).abs() <= 1e-5 * e.abs().max(1.0),
            "x {:?} vs {x:?}",
            r.x
        );
    }
    assert!(
        (r.objective - f).abs() <= 1e-6 * f.abs().max(1.0),
        "f {} vs {f}",
        r.objective
    );
    assert!(
        r.primal_infeasibility <= 1e-6,
        "inf_pr {}",
        r.primal_infeasibility
    );
}

fn vars(b: &mut ModelBuilder, init: &[f64], lo: Option<f64>, hi: Option<f64>) -> Vec<ExprId> {
    init.iter()
        .enumerate()
        .map(|(i, &v)| {
            let id = b.variable(format!("x{}", i + 1), v, lo, hi);
            b.var(id)
        })
        .collect()
}

fn sq(b: &mut ModelBuilder, e: ExprId) -> ExprId {
    let two = b.num(2.0);
    b.pow(e, two)
}

#[test]
fn rosenbrock_unconstrained() {
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-1.2, 1.0], None, None);
    let one = b.num(1.0);
    let hundred = b.num(100.0);
    let t1 = b.sub(one, x[0]);
    let t1 = sq(&mut b, t1);
    let x2 = sq(&mut b, x[0]);
    let t2 = b.sub(x[1], x2);
    let t2 = sq(&mut b, t2);
    let t2 = b.mul(hundred, t2);
    let f = b.add(t1, t2);
    b.objective(f, Sense::Minimize, origin("objective", None));
    assert_solution(&run(b), &[1.0, 1.0], 0.0);
}

#[test]
fn hs006_equality() {
    // min (1-x1)^2  s.t. 10 (x2 - x1^2) = 0 ; x0 = (-1.2, 1) ; x* = (1, 1)
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-1.2, 1.0], None, None);
    let one = b.num(1.0);
    let ten = b.num(10.0);
    let t = b.sub(one, x[0]);
    let f = sq(&mut b, t);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let x1s = sq(&mut b, x[0]);
    let d = b.sub(x[1], x1s);
    let c = b.mul(ten, d);
    let z = b.num(0.0);
    b.equal(c, z, origin("equation 1", None));
    assert_solution(&run(b), &[1.0, 1.0], 0.0);
}

#[test]
fn hs021_bounds_and_inequality() {
    // min 0.01 x1^2 + x2^2 - 100 s.t. 10 x1 - x2 >= 10, 2<=x1<=50, -50<=x2<=50 ; x* = (2, 0)
    let mut b = ModelBuilder::new();
    let x1 = b.variable("x1", -1.0, Some(2.0), Some(50.0));
    let x2 = b.variable("x2", -1.0, Some(-50.0), Some(50.0));
    let (x1, x2) = (b.var(x1), b.var(x2));
    let c001 = b.num(0.01);
    let a = sq(&mut b, x1);
    let a = b.mul(c001, a);
    let bb = sq(&mut b, x2);
    let hundred = b.num(100.0);
    let f = b.add(a, bb);
    let f = b.sub(f, hundred);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let ten = b.num(10.0);
    let t = b.mul(ten, x1);
    let lhs = b.sub(t, x2);
    b.greater_equal(lhs, ten, origin("equation 1", None));
    assert_solution(&run(b), &[2.0, 0.0], -99.96);
}

#[test]
fn hs035_quadratic_with_linear_inequality() {
    // min 9 - 8x1 - 6x2 - 4x3 + 2x1^2 + 2x2^2 + x3^2 + 2x1x2 + 2x1x3
    // s.t. x1 + x2 + 2x3 <= 3, x >= 0 ; x* = (4/3, 7/9, 4/9), f* = 1/9
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[0.5, 0.5, 0.5], Some(0.0), None);
    let k = |b: &mut ModelBuilder, v: f64| b.num(v);
    let mut terms = vec![k(&mut b, 9.0)];
    for (c, i) in [(-8.0, 0), (-6.0, 1), (-4.0, 2)] {
        let cc = k(&mut b, c);
        terms.push(b.mul(cc, x[i]));
    }
    for (c, i) in [(2.0, 0), (2.0, 1), (1.0, 2)] {
        let cc = k(&mut b, c);
        let s = sq(&mut b, x[i]);
        terms.push(b.mul(cc, s));
    }
    for (i, j) in [(0, 1), (0, 2)] {
        let cc = k(&mut b, 2.0);
        let p = b.mul(x[i], x[j]);
        terms.push(b.mul(cc, p));
    }
    let mut f = terms[0];
    for t in &terms[1..] {
        f = b.add(f, *t);
    }
    b.objective(f, Sense::Minimize, origin("objective", None));
    let two = k(&mut b, 2.0);
    let t3 = b.mul(two, x[2]);
    let s = b.add(x[0], x[1]);
    let lhs = b.add(s, t3);
    let three = k(&mut b, 3.0);
    b.less_equal(lhs, three, origin("equation 1", None));
    assert_solution(&run(b), &[4.0 / 3.0, 7.0 / 9.0, 4.0 / 9.0], 1.0 / 9.0);
}

fn hs071() -> ModelBuilder {
    // min x1 x4 (x1+x2+x3) + x3 s.t. x1x2x3x4 >= 25, sum x^2 = 40, 1<=x<=5, x0 = (1,5,5,1)
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[1.0, 5.0, 5.0, 1.0], Some(1.0), Some(5.0));
    let s = b.add(x[0], x[1]);
    let s = b.add(s, x[2]);
    let p = b.mul(x[0], x[3]);
    let p = b.mul(p, s);
    let f = b.add(p, x[2]);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let mut prod = x[0];
    for v in &x[1..] {
        prod = b.mul(prod, *v);
    }
    let c25 = b.num(25.0);
    b.greater_equal(prod, c25, origin("equation 1", None));
    let mut ss = sq(&mut b, x[0]);
    for v in &x[1..] {
        let t = sq(&mut b, *v);
        ss = b.add(ss, t);
    }
    let c40 = b.num(40.0);
    b.equal(ss, c40, origin("equation 2", None));
    b
}

#[test]
fn hs071_mixed_constraints_and_bounds() {
    let r = run(hs071());
    assert_solution(
        &r,
        &[1.0, 4.742_999_4, 3.821_150_3, 1.379_408_2],
        17.014_017_3,
    );
    // Multipliers: KKT stationarity holds by convergence; check sign of the active lower bound.
    assert!(r.z_lower[0] > 0.0);
    assert!(r.iterations < 50, "{} iterations", r.iterations);
}

#[test]
fn square_system_is_newton() {
    // x^2 + y = 7, x - y = -1  (from (2,3) start the solution (2,3) is exact; start elsewhere)
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[1.0, 1.0], None, None);
    let x2 = sq(&mut b, x[0]);
    let l1 = b.add(x2, x[1]);
    let seven = b.num(7.0);
    b.equal(l1, seven, origin("equation 1", None));
    let l2 = b.sub(x[0], x[1]);
    let m1 = b.num(-1.0);
    b.equal(l2, m1, origin("equation 2", None));
    let r = run(b);
    assert_eq!(r.status, SolveStatus::Converged);
    // Roots of x^2 + x - 6 = 0: x = 2 or x = -3; Newton from (1,1) goes to x = 2.
    assert!(
        (r.x[0] - 2.0).abs() < 1e-8 && (r.x[1] - 3.0).abs() < 1e-8,
        "{:?}",
        r.x
    );
    assert!(r.iterations <= 10);
}

#[test]
fn maximize_and_fixed_variable() {
    // max -(x-1)^2 - (y-2)^2 with y fixed at 5 by lb = ub = 5 ; x* = 1, objective (min-form) = 9
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 5.0, Some(5.0), Some(5.0));
    let (x, y) = (b.var(x), b.var(y));
    let one = b.num(1.0);
    let two = b.num(2.0);
    let a = b.sub(x, one);
    let a = sq(&mut b, a);
    let c = b.sub(y, two);
    let c = sq(&mut b, c);
    let s = b.add(a, c);
    let f = b.neg(s);
    b.objective(f, Sense::Maximize, origin("objective", None));
    let r = run(b);
    assert_eq!(r.status, SolveStatus::Converged);
    assert!((r.x[0] - 1.0).abs() < 1e-7 && r.x[1] == 5.0);
    assert!((r.objective - 9.0).abs() < 1e-7, "{}", r.objective);
}

#[test]
fn infeasible_problem_is_never_reported_as_converged() {
    // x^2 + 1 = 0 has no real solution.
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[0.5], None, None);
    let x2 = sq(&mut b, x[0]);
    let one = b.num(1.0);
    let l = b.add(x2, one);
    let z = b.num(0.0);
    b.equal(l, z, origin("equation 1", None));
    let r = run(b);
    assert_ne!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(r.primal_infeasibility >= 0.99);
}

#[test]
fn max_iterations_status() {
    let mut b = hs071();
    let _ = &mut b;
    let d = DiffModel::new(CompiledModel::new(b.finish()).unwrap());
    let r = solve(
        &d,
        &[],
        &SolveOptions {
            max_iter: 2,
            ..opts()
        },
    )
    .unwrap();
    assert_eq!(r.status, SolveStatus::MaxIterations);
    assert_eq!(r.iterations, 2);
    assert_eq!(r.log.len(), 3);
}

#[test]
fn transcendental_with_parameter() {
    // min (exp(x) - p)^2 + 0.1 * sin(y)^2  s.t. 1 <= y <= 4 ; p = 3.
    // On [1, 4] the only zero of sin(y) is pi, so x* = ln 3, y* = pi, f* = 0.
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.0, None, None);
    let y = b.variable("y", 2.0, Some(1.0), Some(4.0));
    let p = b.parameter("p", 3.0, None, None);
    let (x, y, p) = (b.var(x), b.var(y), b.param(p));
    let ex = b.call(Func::Exp, x);
    let d = b.sub(ex, p);
    let a = sq(&mut b, d);
    let sy = b.call(Func::Sin, y);
    let s2 = sq(&mut b, sy);
    let c = b.num(0.1);
    let t = b.mul(c, s2);
    let f = b.add(a, t);
    b.objective(f, Sense::Minimize, origin("objective", None));
    assert_solution(&run(b), &[3f64.ln(), std::f64::consts::PI], 0.0);
}

#[test]
fn square_system_with_singular_jacobian_at_start() {
    // x^2 + y = 7, x - y = -1 from (-0.5, 0): J = [[2x, 1], [1, -1]] = [[-1, 1], [1, -1]] is
    // singular at the start, so plain Newton cannot take the first step; the δc regularization
    // (W&B 2006 §3.1) must. Solutions (2, 3) and (-3, -2).
    let mut b = ModelBuilder::new();
    let x = vars(&mut b, &[-0.5, 0.0], None, None);
    let x2 = sq(&mut b, x[0]);
    let l1 = b.add(x2, x[1]);
    let seven = b.num(7.0);
    b.equal(l1, seven, origin("equation 1", None));
    let l2 = b.sub(x[0], x[1]);
    let m1 = b.num(-1.0);
    b.equal(l2, m1, origin("equation 2", None));
    let r = run(b);
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    let ok = |a: f64, b: f64| (r.x[0] - a).abs() < 1e-8 && (r.x[1] - b).abs() < 1e-8;
    assert!(ok(2.0, 3.0) || ok(-3.0, -2.0), "{:?}", r.x);
}
