//! Timing of derivative evaluation on a banded test model (pure Rust, no Python).
//!
//! `cargo run --release -p gekko-rs-autodiff --example derivatives_bench [n]`
//!
//! Model: cᵢ = xᵢ² + sin(xᵢ₊₁)·xᵢ − exp(xᵢ₋₁/10), f = Σ (xᵢ − 1)². Not a benchmark suite (that is
//! roadmap §8); it gives before/after numbers for derivative changes.

use std::time::Instant;

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::model::Sense;
use gekko_rs_core::{CompiledModel, Func};

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(20_000);
    let t0 = Instant::now();
    let mut b = ModelBuilder::new();
    let xs: Vec<_> = (0..n)
        .map(|i| {
            let v = b.variable(format!("x{i}"), 0.5, None, None);
            b.var(v)
        })
        .collect();
    let (two, ten, one, zero) = (b.num(2.0), b.num(10.0), b.num(1.0), b.num(0.0));
    let mut obj = zero;
    for i in 0..n {
        let x2 = b.pow(xs[i], two);
        let s = b.call(Func::Sin, xs[(i + 1) % n]);
        let sx = b.mul(s, xs[i]);
        let q = b.div(xs[(i + n - 1) % n], ten);
        let e = b.call(Func::Exp, q);
        let a = b.add(x2, sx);
        let c = b.sub(a, e);
        b.equal(c, zero, origin(format!("equation {}", i + 1), None));
        let d = b.sub(xs[i], one);
        let d2 = b.pow(d, two);
        obj = b.add(obj, d2);
    }
    b.objective(obj, Sense::Minimize, origin("objective 1", None));
    let model = b.finish();
    let t_build = t0.elapsed();
    let t1 = Instant::now();
    let compiled = CompiledModel::new(model).unwrap();
    let t_compile = t1.elapsed();
    let t1 = Instant::now();
    let d = DiffModel::new(compiled);
    let t_analyze = t1.elapsed();
    // Two points, alternated, so that every call starts from a new point (the workspace skips
    // work repeated at the same point, which a solver never asks for twice).
    let xs = [vec![0.5; n], vec![0.6; n]];
    let mut k = 0;
    let lam = vec![0.3; n];
    let mut ws = d.workspace();
    let mut c = vec![0.0; n];
    let mut jac = vec![0.0; d.jacobian_pattern().nnz()];
    let mut g = vec![0.0; n];
    let mut h = vec![0.0; d.hessian_pattern().nnz()];
    let reps = 20;
    let time = |f: &mut dyn FnMut()| {
        f();
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        t.elapsed() / reps
    };
    let t_jac = time(&mut || {
        k += 1;
        d.jacobian_values(&xs[k % 2], &[], &mut ws, &mut c, &mut jac)
            .unwrap()
    });
    let t_grad = time(&mut || {
        k += 1;
        d.objective_gradient(&xs[k % 2], &[], &mut ws, &mut g)
            .unwrap();
    });
    let t_hess = time(&mut || {
        k += 1;
        d.hessian_values(&xs[k % 2], &[], 1.0, &lam, &mut ws, &mut h)
            .unwrap()
    });
    // What one interior-point iterate asks for: gradient, Jacobian and Hessian at one point.
    let t_iter = time(&mut || {
        k += 1;
        let x = &xs[k % 2];
        d.objective_gradient(x, &[], &mut ws, &mut g).unwrap();
        d.jacobian_values(x, &[], &mut ws, &mut c, &mut jac)
            .unwrap();
        d.hessian_values(x, &[], 1.0, &lam, &mut ws, &mut h)
            .unwrap()
    });
    println!("n = {n}, tape = {}", d.compiled().tape_len());
    println!(
        "jacobian nnz = {}, hessian nnz (lower) = {}, colors = {}",
        jac.len(),
        h.len(),
        d.hessian_colors()
    );
    println!("build {t_build:?}, compile {t_compile:?}, derivative analysis {t_analyze:?}");
    println!("jacobian {t_jac:?}, gradient {t_grad:?}, hessian {t_hess:?} (mean of {reps})");
    println!("gradient + jacobian + hessian at one point {t_iter:?} (mean of {reps})");
}
