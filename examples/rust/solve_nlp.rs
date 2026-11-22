//! Pure-Rust milestone for Phase 3 (ADR-0014): build and solve a constrained NLP with no Python
//! and no GEKKO, then time the interim dense solver on a scalable problem.
//!
//! ```text
//! cargo run --release -p gekko-rs-solvers --example solve_nlp
//! ```
//!
//! Problem 1 is Hock–Schittkowski 71 (optimum f* = 17.0140173, x* = (1, 4.743, 3.8211, 1.3794)).
//! Problem 2 is the chained Rosenbrock function with the equality constraint Σ xᵢ² = n, whose
//! global solution is xᵢ = 1 (f* = 0):
//!
//! * from xᵢ = 0.5 with xᵢ ≥ 0 the iteration count stays flat as n grows, so the timings show
//!   the cost of the dense KKT factorization (O(n³) per iteration, ADR-0007);
//! * from the classical start (−1.2, 1, −1.2, …) the iterates must travel along a long curved
//!   valley and many iterations are needed for any Newton-type method (SciPy's exact-Hessian
//!   `trust-exact` needs ≈400 at n = 200, and this interim solver exceeds 1000 there); they may
//!   end at the known local minimizer f ≈ 3.9866.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, ExprId};
use gekko_rs_solvers::{solve, Algorithm, SolveOptions};
use std::time::Instant;

fn pow2(b: &mut ModelBuilder, e: ExprId) -> ExprId {
    let two = b.num(2.0);
    b.pow(e, two)
}

fn hs071() -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x: Vec<ExprId> = [1.0, 5.0, 5.0, 1.0]
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let id = b.variable(format!("x{}", i + 1), v, Some(1.0), Some(5.0));
            b.var(id)
        })
        .collect();
    let p01 = b.mul(x[0], x[1]);
    let p012 = b.mul(p01, x[2]);
    let prod = b.mul(p012, x[3]);
    let k25 = b.num(25.0);
    b.greater_equal(prod, k25, origin("equation 1", None));
    let mut ss = pow2(&mut b, x[0]);
    for &xi in &x[1..] {
        let t = pow2(&mut b, xi);
        ss = b.add(ss, t);
    }
    let k40 = b.num(40.0);
    b.equal(ss, k40, origin("equation 2", None));
    let s01 = b.add(x[0], x[1]);
    let s012 = b.add(s01, x[2]);
    let a = b.mul(x[0], x[3]);
    let a = b.mul(a, s012);
    let f = b.add(a, x[2]);
    b.objective(f, Sense::Minimize, origin("objective", None));
    b
}

fn chained_rosenbrock(n: usize, classical_start: bool) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    let x: Vec<ExprId> = (0..n)
        .map(|i| {
            let id = if classical_start {
                let v = if i % 2 == 0 { -1.2 } else { 1.0 };
                b.variable(format!("x{i}"), v, None, None)
            } else {
                b.variable(format!("x{i}"), 0.5, Some(0.0), None)
            };
            b.var(id)
        })
        .collect();
    let (one, hundred) = (b.num(1.0), b.num(100.0));
    let mut f = b.num(0.0);
    for i in 0..n - 1 {
        let xi2 = pow2(&mut b, x[i]);
        let d = b.sub(x[i + 1], xi2);
        let d2 = pow2(&mut b, d);
        let t1 = b.mul(hundred, d2);
        let e = b.sub(one, x[i]);
        let t2 = pow2(&mut b, e);
        let t = b.add(t1, t2);
        f = b.add(f, t);
    }
    b.objective(f, Sense::Minimize, origin("objective", None));
    let mut ss = b.num(0.0);
    for &xi in &x {
        let t = pow2(&mut b, xi);
        ss = b.add(ss, t);
    }
    let nn = b.num(n as f64);
    b.equal(ss, nn, origin("equation 1", None));
    b
}

fn run(name: &str, b: ModelBuilder, max_iter: usize, algorithm: Algorithm) {
    let t0 = Instant::now();
    let d = DiffModel::new(CompiledModel::new(b.finish()).expect("valid model"));
    let setup = t0.elapsed().as_secs_f64();
    let p = d
        .compiled()
        .model()
        .parameter_point()
        .expect("scalar parameters");
    let opts = SolveOptions {
        tol: 1e-8,
        max_iter,
        log: std::env::var("GKLOG").is_ok(),
        algorithm,
        ..Default::default()
    };
    let r = solve(&d, &p, &opts).expect("model evaluates");
    if std::env::var("GKLOG").is_ok() && !r.status.is_success() {
        for it in r.log.iter().take(60) {
            eprintln!("{it:?}");
        }
    }
    let xmax = r.x.iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
    println!(
        "{name:<28} {:>10} {:>5} it  f = {:<14.9} inf_pr {:.1e}  inf_du {:.1e}  max|x-1| {:.1e}  setup {:.3}s  solve {:.3}s",
        format!("{:?}", r.status),
        r.iterations,
        r.objective,
        r.primal_infeasibility,
        r.dual_infeasibility,
        xmax,
        setup,
        r.solve_time
    );
}

fn main() {
    let d = DiffModel::new(CompiledModel::new(hs071().finish()).expect("valid model"));
    let p = d
        .compiled()
        .model()
        .parameter_point()
        .expect("scalar parameters");
    let r = solve(&d, &p, &SolveOptions::default()).expect("model evaluates");
    println!(
        "HS071: status {:?} after {} iterations",
        r.status, r.iterations
    );
    println!("  x = {:?}", r.x);
    println!("  f = {:.10} (reference 17.0140173)", r.objective);
    println!();
    println!("Scaling (start 0.5, x >= 0):");
    for alg in [Algorithm::Filter, Algorithm::Interim] {
        for n in [100, 250, 500, 1000, 1500] {
            run(
                &format!("{alg:?} chained Rosenbrock n={n}"),
                chained_rosenbrock(n, false),
                250,
                alg,
            );
        }
    }
    println!("Classical start (-1.2, 1, ...):");
    for alg in [Algorithm::Filter, Algorithm::Interim] {
        for n in [10, 50, 200] {
            run(
                &format!("{alg:?} chained Rosenbrock n={n}"),
                chained_rosenbrock(n, true),
                1000,
                alg,
            );
        }
    }
}
