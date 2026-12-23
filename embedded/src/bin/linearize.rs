//! Values and derivatives of the generated model, for `uno_r3/build_linear.py`.
//!
//! Each input line holds `x… u…` as decimal numbers. The reply is
//! `f fx fu c cx cu lx lu lxx lxu luu`, matrices by rows; `l` is the user's objective.
use gekko_rs_embedded::controller::{Model, NC, NU, NX};
use gekko_rs_micro::Problem;
use std::io::BufRead;

fn main() {
    let p = Model::P;
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("readable input");
        let v: Vec<f32> = line
            .split_whitespace()
            .map(|w| w.parse().expect("a number"))
            .collect();
        let x: [f32; NX] = v[..NX].try_into().expect("one value per state");
        let u: [f32; NU] = v[NX..].try_into().expect("one value per input");
        let (mut f, mut fx, mut fu) = ([0.0; NX], [[0.0; NX]; NX], [[0.0; NU]; NX]);
        Model::dynamics(&x, &u, &p, &mut f, &mut fx, &mut fu);
        let (mut c, mut cx, mut cu) = ([0.0; NC], [[0.0; NX]; NC], [[0.0; NU]; NC]);
        Model::outputs(&x, &u, &p, &mut c);
        Model::output_jacobians(&x, &u, &p, &mut cx, &mut cu);
        let (mut lx, mut lu) = ([0.0; NX], [0.0; NU]);
        Model::cost_gradient(&x, &u, &p, &mut lx, &mut lu);
        let (mut lxx, mut lxu, mut luu) = ([[0.0; NX]; NX], [[0.0; NU]; NX], [[0.0; NU]; NU]);
        let (nu, eta) = ([0.0; NX], [0.0; NC]);
        Model::hessian(&x, &u, &p, &nu, &eta, &mut lxx, &mut lxu, &mut luu);
        let mut out: Vec<f32> = Vec::new();
        out.extend(f);
        out.extend(fx.as_flattened());
        out.extend(fu.as_flattened());
        out.extend(c);
        out.extend(cx.as_flattened());
        out.extend(cu.as_flattened());
        out.extend(lx);
        out.extend(lu);
        out.extend(lxx.as_flattened());
        out.extend(lxu.as_flattened());
        out.extend(luu.as_flattened());
        let words: Vec<String> = out.iter().map(|a| format!("{a:e}")).collect();
        println!("{}", words.join(" "));
    }
}
