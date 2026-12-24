//! Values and derivatives of the generated model, for `uno_r3/build_small.py`.
//!
//! Each input line holds `x… u… nu… eta…` as decimal numbers. The reply is
//! `f fx fu c cx cu lx lu hxx hxu huu`, matrices by rows, where `l` is the user's objective and
//! `h` stands for the second derivatives of `l + nu·f + eta·c`.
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
        let u: [f32; NU] = v[NX..NX + NU].try_into().expect("one value per input");
        let nu: [f32; NX] = v[NX + NU..2 * NX + NU].try_into().expect("nu");
        let eta: [f32; NC] = v[2 * NX + NU..].try_into().expect("eta");
        let (mut f, mut fx, mut fu) = ([0.0; NX], [[0.0; NX]; NX], [[0.0; NU]; NX]);
        Model::dynamics(&x, &u, &p, &mut f, &mut fx, &mut fu);
        let (mut c, mut cx, mut cu) = ([0.0; NC], [[0.0; NX]; NC], [[0.0; NU]; NC]);
        Model::outputs(&x, &u, &p, &mut c);
        Model::output_jacobians(&x, &u, &p, &mut cx, &mut cu);
        let (mut lx, mut lu) = ([0.0; NX], [0.0; NU]);
        Model::cost_gradient(&x, &u, &p, &mut lx, &mut lu);
        let (mut hxx, mut hxu, mut huu) = ([[0.0; NX]; NX], [[0.0; NU]; NX], [[0.0; NU]; NU]);
        Model::hessian(&x, &u, &p, &nu, &eta, &mut hxx, &mut hxu, &mut huu);
        let mut out: Vec<f32> = Vec::new();
        out.extend(f);
        out.extend(fx.as_flattened());
        out.extend(fu.as_flattened());
        out.extend(c);
        out.extend(cx.as_flattened());
        out.extend(cu.as_flattened());
        out.extend(lx);
        out.extend(lu);
        out.extend(hxx.as_flattened());
        out.extend(hxu.as_flattened());
        out.extend(huu.as_flattened());
        let words: Vec<String> = out.iter().map(|a| format!("{a:e}")).collect();
        println!("{}", words.join(" "));
    }
}
