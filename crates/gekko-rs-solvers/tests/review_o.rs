//! Regression tests for the second-opinion review of 2026-12-14 (O-01, O-02, O-05). Expected
//! values are derived by hand in the comments.

use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::builder::{origin, ModelBuilder};
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::model::Sense;
use gekko_rs_core::CompiledModel;
use gekko_rs_solvers::filter::solve_nlp;
use gekko_rs_solvers::{solve, MuStrategy, Nlp, SolveOptions, SolveStatus};

/// `f(x) = a (x − 1)² + x`, one unbounded variable, no constraints, minimizer `x* = 1 − 1/(2a)`.
/// With `stall > 0`, once an accepted point (one whose gradient was evaluated) is within
/// `stall` of `x*`, no point closer to `x*` can be evaluated: every later line search fails.
struct Quad {
    a: f64,
    stall: f64,
    last: f64,
    hess_factor: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl Quad {
    fn new(a: f64, stall: f64) -> Self {
        Self {
            a,
            stall,
            last: f64::INFINITY,
            hess_factor: 1.0,
            lo: vec![f64::NEG_INFINITY],
            hi: vec![f64::INFINITY],
        }
    }
    fn check(&self, x: f64) -> Result<(), ModelError> {
        let xs = 1.0 - 0.5 / self.a;
        let (d, dl) = ((x - xs).abs(), (self.last - xs).abs());
        if self.stall > 0.0 && dl < self.stall && d < dl {
            Err(Diagnostic::new(ErrorKind::DomainEvaluationError, "stall zone").into())
        } else {
            Ok(())
        }
    }
}

impl Nlp for Quad {
    fn n(&self) -> usize {
        1
    }
    fn m(&self) -> usize {
        0
    }
    fn lower(&self) -> &[f64] {
        &self.lo
    }
    fn upper(&self) -> &[f64] {
        &self.hi
    }
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
        self.check(z[0])?;
        Ok(self.a * (z[0] - 1.0).powi(2) + z[0])
    }
    fn gradient(&mut self, z: &[f64], g: &mut [f64]) -> Result<f64, ModelError> {
        g[0] = 2.0 * self.a * (z[0] - 1.0) + 1.0;
        let f = self.objective(z)?;
        self.last = z[0];
        Ok(f)
    }
    fn constraints(&mut self, _: &[f64], _: &mut [f64]) -> Result<(), ModelError> {
        Ok(())
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &[]
    }
    fn jacobian(&mut self, _: &[f64], _: &mut [f64], _: &mut [f64]) -> Result<(), ModelError> {
        Ok(())
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        &[(0, 0)]
    }
    fn hessian(&mut self, _: &[f64], s: f64, _: &[f64], v: &mut [f64]) -> Result<(), ModelError> {
        // An overestimated curvature (`hess_factor` > 1) gives linear convergence.
        v[0] = 2.0 * self.a * s * self.hess_factor;
        Ok(())
    }
}

/// O-01: with a = 1e12 the computed gradient 2a(x − 1) + 1 has a rounding floor of about
/// 2a·ε ≈ 4e-4 > tol, while the Newton steps are at the rounding level of x. Before, the run
/// took such tiny steps until MAX_ITER; now it stops as soon as μ is at its floor (μ goes
/// down freely here: there are no bounds) and reports a success with its own message.
#[test]
fn tiny_steps_at_the_barrier_floor_stop_the_run() {
    let mut q = Quad::new(1e12, 0.0);
    let o = SolveOptions {
        max_iter: 3000,
        ..SolveOptions::default()
    };
    let r = solve_nlp(&mut q, &[1.0], &o).unwrap();
    assert_eq!(r.status, SolveStatus::Acceptable);
    assert!(r.iterations <= 10, "{} iterations", r.iterations);
    assert!((r.z[0] - (1.0 - 0.5e-12)).abs() < 1e-14, "{}", r.z[0]);
}

/// O-02: a = 1, curvature overestimated 10×, so each step closes a tenth of the distance d to
/// x* = 0.5 (linear convergence). Once an accepted point is within 2e-5 of x* no closer point
/// can be evaluated, so the line search fails at a feasible point. The scaled error there,
/// |f'| = 2d, is between 3.6e-5 and 4e-5: above tol = 1e-6 but below the fallback level
/// 100·tol = 1e-4, so the run ends at that acceptable point instead of failing (before:
/// LineSearchFailed).
#[test]
fn a_late_failure_falls_back_to_the_acceptable_point() {
    let mut q = Quad::new(1.0, 2e-5);
    q.hess_factor = 10.0;
    let r = solve_nlp(&mut q, &[-3.0], &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Acceptable);
    assert!((r.z[0] - 0.5).abs() < 5e-5, "{}", r.z[0]);
}

/// O-05: min −(x + 2y) over [0, 1]² with x ⊥ y (optimum (0, 1)). The first penalty round
/// (ρ = 20) leaves the slot at the barrier floor of about 5e-9, above the early-stop margin, so
/// a second round runs at ρ = 200. Warm-started from the first round it takes a couple of
/// iterations; the old cold start at μ = 0.1 took six (19 in all). The scenario needs the
/// monotone barrier update; with the adaptive default the first round already suffices.
#[test]
fn a_second_penalty_round_is_warm_started() {
    let mut b = ModelBuilder::new();
    let x = b.variable("x", 0.5, Some(0.0), Some(1.0));
    let y = b.variable("y", 0.5, Some(0.0), Some(1.0));
    let (xe, ye) = (b.var(x), b.var(y));
    b.complementarity("w", xe, ye, 0.25, origin("x ⊥ y", None));
    let two = b.num(2.0);
    let ty = b.mul(two, ye);
    let s = b.add(xe, ty);
    let k = b.num(-1.0);
    let f = b.mul(k, s);
    b.objective(f, Sense::Minimize, origin("objective", None));
    let m = b.finish();
    let p = m.parameter_point().unwrap();
    let d = DiffModel::new(CompiledModel::new(m).unwrap());
    let monotone = SolveOptions {
        mu_strategy: MuStrategy::Monotone,
        ..SolveOptions::default()
    };
    let r = solve(&d, &p, &monotone).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(r.message.contains("penalty weight 2e2"), "{}", r.message);
    assert!(r.iterations <= 16, "{} iterations", r.iterations);
    assert!(
        r.x[0].abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6,
        "{:?}",
        r.x
    );
    // With the adaptive default (review N-14) the first round already meets the tolerance.
    let r = solve(&d, &p, &SolveOptions::default()).unwrap();
    assert_eq!(r.status, SolveStatus::Converged, "{}", r.message);
    assert!(
        r.x[0].abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6,
        "{:?}",
        r.x
    );
}
