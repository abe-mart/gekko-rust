//! The controller on a hand-written linear problem (double integrator), against a dense
//! least-squares solution in double precision, and its behaviour on limits and bad input.
#![allow(clippy::needless_range_loop)]

use gekko_rs_micro::{Controller, Problem, Status};

const N: usize = 12;
const H: f64 = 0.5;
const W: f64 = 2.0;
const D: f64 = 0.3;

/// Position and velocity driven by a force; `LIMITED` adds limits on the velocity and on moves.
struct Cart<const LIMITED: bool>;

const fn pick(limited: bool, a: f32) -> f32 {
    if limited {
        a
    } else {
        f32::INFINITY
    }
}

impl<const LIMITED: bool> Problem<2, 1, 0, 1, 2, N> for Cart<LIMITED> {
    const H: [f32; N] = [H as f32; N];
    const U_MIN: [f32; 1] = [-pick(LIMITED, 1.0)];
    const U_MAX: [f32; 1] = [pick(LIMITED, 1.0)];
    const MOVE_DOWN: [f32; 1] = [pick(LIMITED, 0.6)];
    const MOVE_UP: [f32; 1] = [pick(LIMITED, 0.6)];
    const MOVE_ALLOWED: [[bool; 1]; N] = [[true]; N];
    const MOVE_WEIGHT: [[f32; 1]; N] = [[D as f32]; N];
    const U_COST: [f32; 1] = [0.0];
    const C_MIN: [f32; 2] = [f32::NEG_INFINITY; 2];
    const C_MAX: [f32; 2] = [f32::INFINITY, pick(LIMITED, 0.5)];
    const X0: [f32; 2] = [0.0; 2];
    const U0: [f32; 1] = [0.2];
    const P: [f32; 0] = [];
    const SP: [f32; 1] = [1.5];
    const CV_FEEDBACK: [bool; 1] = [true];
    const CV_RECENTER: [bool; 1] = [false];
    const CV_DECAY: [[f32; 1]; N] = [[0.0]; N];
    const CV_WEIGHT: [[f32; 1]; N] = [[W as f32]; N];
    const CV_COST: [[f32; 1]; N] = [[0.0]; N];

    fn dynamics(
        x: &[f32; 2],
        u: &[f32; 1],
        _: &[f32; 0],
        f: &mut [f32; 2],
        fx: &mut [[f32; 2]; 2],
        fu: &mut [[f32; 1]; 2],
    ) {
        *f = [x[1], u[0]];
        *fx = [[0.0, 1.0], [0.0, 0.0]];
        *fu = [[0.0], [1.0]];
    }
    fn outputs(x: &[f32; 2], _: &[f32; 1], _: &[f32; 0], c: &mut [f32; 2]) {
        *c = *x;
    }
    fn output_jacobians(
        _: &[f32; 2],
        _: &[f32; 1],
        _: &[f32; 0],
        cx: &mut [[f32; 2]; 2],
        cu: &mut [[f32; 1]; 2],
    ) {
        *cx = [[1.0, 0.0], [0.0, 1.0]];
        *cu = [[0.0]; 2];
    }
    fn cost(_: &[f32; 2], _: &[f32; 1], _: &[f32; 0]) -> f32 {
        0.0
    }
    fn cost_gradient(
        _: &[f32; 2],
        _: &[f32; 1],
        _: &[f32; 0],
        lx: &mut [f32; 2],
        lu: &mut [f32; 1],
    ) {
        *lx = [0.0; 2];
        *lu = [0.0];
    }
    fn hessian(
        _: &[f32; 2],
        _: &[f32; 1],
        _: &[f32; 0],
        _: &[f32; 2],
        _: &[f32; 2],
        hxx: &mut [[f32; 2]; 2],
        hxu: &mut [[f32; 1]; 2],
        huu: &mut [[f32; 1]; 1],
    ) {
        *hxx = [[0.0; 2]; 2];
        *hxu = [[0.0]; 2];
        *huu = [[0.0]];
    }
}

type Free = Controller<Cart<false>, 2, 1, 0, 1, 2, N>;
type Limited = Controller<Cart<true>, 2, 1, 0, 1, 2, N>;

/// Positions under `u` from rest, by the same implicit Euler rule.
fn positions(u: &[f64; N]) -> [f64; N] {
    let (mut p, mut v) = (0.0, 0.0);
    core::array::from_fn(|k| {
        v += H * u[k];
        p += H * v;
        p
    })
}

/// Minimizer of the unlimited problem from its normal equations (Gaussian elimination, f64).
fn least_squares() -> [f64; N] {
    let mut a = [[0.0; N + 1]; N];
    let columns: Vec<[f64; N]> = (0..N)
        .map(|j| positions(&core::array::from_fn(|k| f64::from(u8::from(k == j)))))
        .collect();
    for i in 0..N {
        for k in 0..N {
            for j in 0..N {
                a[i][j] += W * columns[i][k] * columns[j][k];
            }
            a[i][N] += W * columns[i][k] * 1.5;
        }
    }
    // Moves: d_k = u_k − u_{k−1}, with u_{−1} = 0.2.
    for k in 0..N {
        a[k][k] += D;
        if k == 0 {
            a[0][N] += D * f64::from(0.2f32);
        } else {
            a[k - 1][k - 1] += D;
            a[k][k - 1] -= D;
            a[k - 1][k] -= D;
        }
    }
    for k in 0..N {
        for i in k + 1..N {
            let l = a[i][k] / a[k][k];
            for j in k..=N {
                a[i][j] -= l * a[k][j];
            }
        }
    }
    let mut u = [0.0; N];
    for i in (0..N).rev() {
        let s: f64 = (i + 1..N).map(|j| a[i][j] * u[j]).sum();
        u[i] = (a[i][N] - s) / a[i][i];
    }
    u
}

#[test]
fn unlimited_linear_problem_matches_least_squares_in_one_step() {
    let mut c = Free::new();
    let r = c.solve();
    assert_eq!(r.status, Status::Converged);
    // Newton's method is exact on a quadratic: one step, and one to confirm it.
    assert!(r.iterations <= 2, "{r:?}");
    for (got, want) in c.plan().iter().zip(least_squares()) {
        assert!((f64::from(got[0]) - want).abs() < 2e-5, "{got:?} vs {want}");
    }
}

#[test]
fn limits_hold_and_bind() {
    let mut c = Limited::new();
    let r = c.solve();
    assert_eq!(r.status, Status::Converged, "{r:?}");
    let u: Vec<f32> = c.plan().iter().map(|u| u[0]).collect();
    let mut last = 0.2;
    for &v in &u {
        assert!(v.abs() <= 1.0);
        assert!((v - last).abs() <= 0.6 * (1.0 + 2e-4), "{u:?}");
        last = v;
    }
    let fastest = c.predicted().iter().map(|x| x[1]).fold(0.0, f32::max);
    assert!(
        (fastest - 0.5).abs() < 2e-4,
        "velocity limit binds: {fastest}"
    );
}

#[test]
fn feedback_removes_the_steady_offset_of_a_wrong_model() {
    // The real cart's position sensor reads 0.3 too high: the controller must still bring the
    // reading, not the model, to the set point.
    let mut c = Limited::new();
    let (mut p, mut v) = (0.0f32, 0.0f32);
    for _ in 0..60 {
        let r = c.step(&[p + 0.3]);
        assert!(r.status.has_solution());
        v += 0.5 * r.u[0];
        p += 0.5 * v;
    }
    assert!((p + 0.3 - 1.5).abs() < 1e-3, "{p}");
}

#[test]
fn bad_input_repeats_the_previous_input_and_recovers() {
    let mut c = Free::new();
    let good = c.step(&[0.0]);
    let bad = c.step(&[f32::NAN]);
    assert_eq!(bad.status, Status::InvalidInput);
    assert!(!bad.status.has_solution());
    assert_eq!(bad.u, good.u);
    assert!(bad.objective.is_nan());
    let next = c.step(&[0.1]);
    assert_eq!(next.status, Status::Converged);
}

#[test]
fn unreachable_limits_are_reported_not_hidden() {
    // Already at twice the velocity limit, and the move limit forbids stopping at once.
    let mut c = Limited::new();
    c.reset([0.0, 1.0], [0.0]);
    let r = c.solve();
    assert_ne!(r.status, Status::Converged);
    assert!(r.violation > 0.1, "{r:?}");
    assert!(
        (r.u[0] + 0.6).abs() < 1e-6,
        "brakes as hard as allowed: {r:?}"
    );
}
