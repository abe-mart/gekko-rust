//! # gekko-rs-micro
//!
//! A nonlinear model predictive controller small enough for a microcontroller with tens of
//! kilobytes of RAM: `no_std`, no heap, single precision, every array sized at compile time
//! (ADR-0018, docs/numerical/micro-mpc.md).
//!
//! The model is not built on the device. `gekko_rs_core::codegen` turns a dynamic optimization
//! model into Rust source that implements [`Problem`]: the ODE, the outputs, the user's
//! objective, their derivatives, and constant tables for the horizon, limits and weights.
//! [`Controller`] then solves the problem GEKKO-RS solves for `IMODE = 6`, `NODES = 2`,
//! `CV_TYPE = 2`, with `c = (y, g)` the outputs at `(x_k, u_k)`:
//!
//! ```text
//! minimize   Σ_k [ ℓ(x_k, u_k) + Σ_i w_ki (y_i,k + b_i − r_i,k)² + Σ_j d_kj (u_j,k − u_j,k−1)² + linear costs ]
//! subject to x_k = x_{k−1} + h_k f(x_k, u_k),   u_min ≤ u_k ≤ u_max,
//!            c_min ≤ c(x_k, u_k) ≤ c_max,       −d_max ≤ u_k − u_{k−1} ≤ d_max
//! ```
//!
//! Method: differential dynamic programming with exact second derivatives (Jacobson & Mayne,
//! *Differential Dynamic Programming*, 1970) and exact treatment of the input limits (Tassa,
//! Mansard & Todorov, *Control-limited differential dynamic programming*, ICRA 2014); limits on
//! outputs and on moves after the first by an augmented Lagrangian (Howell, Jackson &
//! Manchester, *ALTRO*, IROS 2019). Memory is linear in the horizon length.
#![no_std]
#![deny(missing_docs)]
// Matrix code reads best with explicit indices.
#![allow(clippy::needless_range_loop)]

pub mod math;
pub mod small;

use libm::fabsf;
use small::{box_qp, Lu};

/// `(∂x_k/∂x_{k−1}, ∂x_k/∂u_k)`.
type StepJacobians<const NX: usize, const NU: usize> = ([[f32; NX]; NX], [[f32; NU]; NX]);

/// A control problem with every size fixed: `NX` states, `NU` inputs, `NP` parameters, `NY`
/// controlled outputs, `NC ≥ NY` outputs in all (the controlled ones first, then those that
/// only have limits) and `N` steps. Implemented by generated code.
///
/// Tables indexed `[k]` describe step `k + 1`, from `t_k` to `t_{k+1}`. Derivative functions
/// write every entry of their outputs.
pub trait Problem<
    const NX: usize,
    const NU: usize,
    const NP: usize,
    const NY: usize,
    const NC: usize,
    const N: usize,
>
{
    /// Step lengths.
    const H: [f32; N];
    /// Lower input limits (`-inf` for none).
    const U_MIN: [f32; NU];
    /// Upper input limits (`+inf` for none).
    const U_MAX: [f32; NU];
    /// Largest decrease of an input over the first step; over step `k` it is scaled by
    /// `h_k / h_1` (`+inf` for none).
    const MOVE_DOWN: [f32; NU];
    /// Largest increase of an input, as [`Self::MOVE_DOWN`].
    const MOVE_UP: [f32; NU];
    /// Whether an input may move at a step (otherwise it keeps its previous value).
    const MOVE_ALLOWED: [[bool; NU]; N];
    /// Weights of the squared input moves.
    const MOVE_WEIGHT: [[f32; NU]; N];
    /// Linear costs of the inputs.
    const U_COST: [f32; NU];
    /// Lower output limits (`-inf` for none).
    const C_MIN: [f32; NC];
    /// Upper output limits (`+inf` for none).
    const C_MAX: [f32; NC];
    /// Initial states.
    const X0: [f32; NX];
    /// Inputs in effect before the first step.
    const U0: [f32; NU];
    /// Parameter values.
    const P: [f32; NP];
    /// Set points.
    const SP: [f32; NY];
    /// Whether measurements correct a controlled output through an output bias.
    const CV_FEEDBACK: [bool; NY];
    /// `true`: the reference trajectory starts at the (biased) value at `t_0` on every solve;
    /// `false`: it is the set point itself.
    const CV_RECENTER: [bool; NY];
    /// Implicit Euler decay of the reference trajectory over each step, `1 / (1 + h_k / τ)`.
    const CV_DECAY: [[f32; NY]; N];
    /// Weights of the squared set-point errors.
    const CV_WEIGHT: [[f32; NY]; N];
    /// Linear costs of the controlled outputs.
    const CV_COST: [[f32; NY]; N];

    /// Right-hand side `f(x, u, p)` with `fx = ∂f/∂x` and `fu = ∂f/∂u`.
    fn dynamics(
        x: &[f32; NX],
        u: &[f32; NU],
        p: &[f32; NP],
        f: &mut [f32; NX],
        fx: &mut [[f32; NX]; NX],
        fu: &mut [[f32; NU]; NX],
    );
    /// Outputs `c(x, u, p)`.
    fn outputs(x: &[f32; NX], u: &[f32; NU], p: &[f32; NP], c: &mut [f32; NC]);
    /// `cx = ∂c/∂x`, `cu = ∂c/∂u`.
    fn output_jacobians(
        x: &[f32; NX],
        u: &[f32; NU],
        p: &[f32; NP],
        cx: &mut [[f32; NX]; NC],
        cu: &mut [[f32; NU]; NC],
    );
    /// The user's objective `ℓ(x, u, p)`.
    fn cost(x: &[f32; NX], u: &[f32; NU], p: &[f32; NP]) -> f32;
    /// `lx = ∂ℓ/∂x`, `lu = ∂ℓ/∂u`.
    fn cost_gradient(
        x: &[f32; NX],
        u: &[f32; NU],
        p: &[f32; NP],
        lx: &mut [f32; NX],
        lu: &mut [f32; NU],
    );
    /// Second derivatives of `ℓ + νᵀf + ηᵀc`: `∂²/∂x²`, `∂²/∂x∂u` and `∂²/∂u²`.
    #[allow(clippy::too_many_arguments)]
    fn hessian(
        x: &[f32; NX],
        u: &[f32; NU],
        p: &[f32; NP],
        nu: &[f32; NX],
        eta: &[f32; NC],
        hxx: &mut [[f32; NX]; NX],
        hxu: &mut [[f32; NU]; NX],
        huu: &mut [[f32; NU]; NU],
    );
}

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    /// The last Newton step of every input was below [`Options::tol`] and every limit holds to
    /// [`Options::limit_tol`].
    Converged = 0,
    /// The iteration limit was reached. The inputs respect their limits and are the best found,
    /// but are not optimal to the tolerance.
    IterationLimit = 1,
    /// No step reduced the objective although the inputs are not optimal to the tolerance. The
    /// inputs respect their limits and are the best found.
    Stalled = 2,
    /// The inputs respect their limits, but a limit on an output or on a later move is violated
    /// by more than the tolerance: usually no input sequence can satisfy them all.
    LimitViolated = 3,
    /// The model could not be integrated (Newton's method failed or a value was not finite).
    /// The inputs are the previous ones, not a solution.
    ModelFailure = 4,
    /// A measurement, set point, state or parameter was not finite. The inputs are the previous
    /// ones, not a solution.
    InvalidInput = 5,
}

impl Status {
    /// Whether the returned inputs come from the optimizer (optimal or best found) rather than
    /// being a repeat of the previous ones.
    pub fn has_solution(self) -> bool {
        !matches!(self, Status::ModelFailure | Status::InvalidInput)
    }
}

/// Solver settings.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Convergence tolerance: largest Newton step of an input, relative to the input's range
    /// (to `max(1, |u|)` for an input without two finite limits).
    pub tol: f32,
    /// Tolerance on output limits and move limits, relative to the distance between the two
    /// limits (to `max(1, |limit|)` with only one).
    pub limit_tol: f32,
    /// Limit on the total number of iterations, which also bounds the solve time.
    pub max_iter: u16,
}

impl Options {
    /// The default settings.
    pub const DEFAULT: Self = Self {
        tol: 1e-4,
        limit_tol: 1e-4,
        max_iter: 60,
    };
}

impl Default for Options {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Result of one control cycle.
#[derive(Clone, Copy, Debug)]
pub struct Output<const NU: usize> {
    /// Inputs to apply now.
    pub u: [f32; NU],
    /// How the solve ended. Check it: only [`Status::has_solution`] means `u` is new.
    pub status: Status,
    /// Iterations used.
    pub iterations: u16,
    /// Objective at the returned trajectory (NaN without a solution).
    pub objective: f32,
    /// Largest relative Newton step at the last iteration (compare with [`Options::tol`]).
    pub step: f32,
    /// Largest relative violation of an output or move limit (compare with
    /// [`Options::limit_tol`]).
    pub violation: f32,
}

/// The controller: model state, warm start and solver memory. Its size is the solver's whole
/// static memory; the rest is a bounded amount of stack.
pub struct Controller<
    P,
    const NX: usize,
    const NU: usize,
    const NP: usize,
    const NY: usize,
    const NC: usize,
    const N: usize,
> {
    /// Solver settings.
    pub options: Options,
    x0: [f32; NX],
    u_prev: [f32; NU],
    p: [f32; NP],
    sp: [f32; NY],
    bias: [f32; NY],
    /// Targets `r − bias` for the controlled outputs at each step.
    target: [[f32; NY]; N],
    x: [[f32; NX]; N],
    u: [[f32; NU]; N],
    x_try: [[f32; NX]; N],
    u_try: [[f32; NU]; N],
    /// Feedforward steps and feedback gains on the state and on the previous input.
    k: [[f32; NU]; N],
    kx: [[[f32; NX]; NU]; N],
    kw: [[[f32; NU]; NU]; N],
    /// Multipliers of the output limits and of the move limits (positive at an upper limit).
    lam_c: [[f32; NC]; N],
    lam_u: [[f32; NU]; N],
    /// Penalty weight in units of the scaled limits.
    rho: f32,
    problem: core::marker::PhantomData<P>,
}

/// Newton iterations of one implicit Euler step.
const NEWTON_MAX: usize = 15;
/// Newton stops when no state moves by more than this, relative to `max(1, |x|)`.
const NEWTON_TOL: f32 = 2e-6;
/// How often one Newton step may be halved.
const HALVINGS_MAX: u8 = 12;
/// Close to a step matrix that is singular (an unstable model with long steps), rounding keeps
/// Newton's step above [`NEWTON_TOL`]. A step below this that no longer shrinks is accepted.
const NEWTON_NOISE: f32 = 1e-4;
/// Relative rounding noise of the objective (a sum of a few hundred `f32` terms).
const COST_NOISE: f32 = 4e-6;
/// Largest regularization, relative to the largest input curvature.
const MU_MAX: f32 = 1e6;
/// The penalty weight may grow this much within one solve (single precision limits it).
const RHO_GROWTH: f32 = 1e5;

fn finite<const M: usize>(v: &[f32; M]) -> bool {
    v.iter().all(|a| a.is_finite())
}

/// Length that a limit violation is measured in.
fn limit_scale(lo: f32, hi: f32) -> f32 {
    if lo.is_finite() && hi.is_finite() && hi > lo {
        hi - lo
    } else if hi.is_finite() {
        fabsf(hi).max(1.0)
    } else if lo.is_finite() {
        fabsf(lo).max(1.0)
    } else {
        1.0
    }
}

/// Augmented Lagrangian term of `lo ≤ v ≤ hi` with multiplier `lam` and weight `rho`: its value,
/// its derivative (which is also the next multiplier) and its curvature.
fn limit_term(v: f32, lo: f32, hi: f32, lam: f32, rho: f32) -> (f32, f32, f32) {
    let over = if hi.is_finite() {
        lam + rho * (v - hi)
    } else {
        0.0
    };
    let under = if lo.is_finite() {
        lam + rho * (v - lo)
    } else {
        0.0
    };
    let (z, curvature) = if over > 0.0 {
        (over, rho)
    } else if under < 0.0 {
        (under, rho)
    } else {
        (0.0, 0.0)
    };
    ((z * z - lam * lam) / (2.0 * rho), z, curvature)
}

/// Objective and merit function (objective plus augmented Lagrangian terms) of a trajectory.
#[derive(Clone, Copy)]
struct Value {
    objective: f32,
    merit: f32,
}

enum Inner {
    Converged,
    IterationLimit,
    Stalled,
}

impl<
        P,
        const NX: usize,
        const NU: usize,
        const NP: usize,
        const NY: usize,
        const NC: usize,
        const N: usize,
    > Default for Controller<P, NX, NU, NP, NY, NC, N>
where
    P: Problem<NX, NU, NP, NY, NC, N>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<
        P,
        const NX: usize,
        const NU: usize,
        const NP: usize,
        const NY: usize,
        const NC: usize,
        const N: usize,
    > Controller<P, NX, NU, NP, NY, NC, N>
where
    P: Problem<NX, NU, NP, NY, NC, N>,
{
    /// A controller at the model's initial values. `const`, so it can be a `static`.
    pub const fn new() -> Self {
        const { assert!(N > 0 && NX > 0 && NU > 0 && NC >= NY) };
        Self {
            options: Options::DEFAULT,
            x0: P::X0,
            u_prev: P::U0,
            p: P::P,
            sp: P::SP,
            bias: [0.0; NY],
            target: [[0.0; NY]; N],
            x: [P::X0; N],
            u: [P::U0; N],
            x_try: [[0.0; NX]; N],
            u_try: [[0.0; NU]; N],
            k: [[0.0; NU]; N],
            kx: [[[0.0; NX]; NU]; N],
            kw: [[[0.0; NU]; NU]; N],
            lam_c: [[0.0; NC]; N],
            lam_u: [[0.0; NU]; N],
            rho: 0.0,
            problem: core::marker::PhantomData,
        }
    }

    /// Restart from a known state and input: clears the bias and the warm start.
    pub fn reset(&mut self, x0: [f32; NX], u_prev: [f32; NU]) {
        self.x0 = x0;
        self.u_prev = u_prev;
        self.bias = [0.0; NY];
        self.clear_warm_start();
    }

    fn clear_warm_start(&mut self) {
        self.x = [self.x0; N];
        self.u = [self.u_prev; N];
        self.lam_c = [[0.0; NC]; N];
        self.lam_u = [[0.0; NU]; N];
        self.rho = 0.0;
        self.kx = [[[0.0; NX]; NU]; N];
        self.kw = [[[0.0; NU]; NU]; N];
    }

    /// Set points used from the next solve on.
    pub fn set_point(&mut self, sp: [f32; NY]) {
        self.sp = sp;
    }

    /// Parameters used from the next solve on.
    pub fn set_parameters(&mut self, p: [f32; NP]) {
        self.p = p;
    }

    /// The model's state estimate at the start of the next cycle.
    pub fn state(&self) -> &[f32; NX] {
        &self.x0
    }

    /// Output biases (measurement minus model) in use.
    pub fn bias(&self) -> &[f32; NY] {
        &self.bias
    }

    /// The planned inputs over the horizon after [`Self::solve`]. (After [`Self::step`] they are
    /// already shifted by one step, as the next cycle's starting point.)
    pub fn plan(&self) -> &[[f32; NU]; N] {
        &self.u
    }

    /// The planned states over the horizon, as [`Self::plan`].
    pub fn predicted(&self) -> &[[f32; NX]; N] {
        &self.x
    }

    /// One control cycle, to be called every `H[0]` time units: correct the model with the
    /// measurements `y` of the controlled outputs, solve, and advance the model by one step
    /// under the returned inputs.
    ///
    /// Feedback is GEKKO's: the bias `y − model` is added to the model's predictions, so a
    /// constant model error leaves no steady-state offset. Limits apply to the model's
    /// unbiased values, as in GEKKO.
    pub fn step(&mut self, y: &[f32; NY]) -> Output<NU> {
        if !finite(y) {
            return self.no_solution(Status::InvalidInput);
        }
        let mut c = [0.0; NC];
        P::outputs(&self.x0, &self.u_prev, &self.p, &mut c);
        for i in 0..NY {
            if P::CV_FEEDBACK[i] {
                self.bias[i] = y[i] - c[i];
            }
        }
        let out = self.solve();
        if out.status.has_solution() {
            self.advance();
        }
        out
    }

    /// Keep the previous inputs and move the model along with them if it can be integrated.
    fn no_solution(&mut self, status: Status) -> Output<NU> {
        let mut next = self.x0;
        if finite(&self.x0)
            && finite(&self.p)
            && Self::integrate(&self.x0, &self.u_prev, &self.p, P::H[0], &mut next)
        {
            self.x0 = next;
        }
        self.clear_warm_start();
        Output {
            u: self.u_prev,
            status,
            iterations: 0,
            objective: f32::NAN,
            step: f32::NAN,
            violation: f32::NAN,
        }
    }

    /// Move the model one step along the plan and shift the plan for a warm start.
    fn advance(&mut self) {
        self.x0 = self.x[0];
        self.u_prev = self.u[0];
        self.x.copy_within(1.., 0);
        self.u.copy_within(1.., 0);
        self.lam_c.copy_within(1.., 0);
        self.lam_u.copy_within(1.., 0);
        self.kx.copy_within(1.., 0);
        self.kw.copy_within(1.., 0);
        // An input that keeps its value over several steps can no longer be shifted freely:
        // `rollout` restores the pattern.
    }

    /// Solve from the current state without advancing the model.
    pub fn solve(&mut self) -> Output<NU> {
        if !(finite(&self.x0)
            && finite(&self.u_prev)
            && finite(&self.p)
            && finite(&self.sp)
            && finite(&self.bias))
        {
            return self.no_solution(Status::InvalidInput);
        }
        self.targets();
        // Roll the warm start out, with the last solve's feedback gains so that rounding errors
        // do not grow along the horizon of an unstable model. If the model cannot follow it,
        // hold the previous input, and if that fails too, go to the middle of the input limits
        // (a tank without inflow drains to a level where its model is singular, for example).
        let old_rho = self.rho;
        self.rho = old_rho.max(1e-3);
        let mut start = self.rollout(0.0);
        for middle in [false, true] {
            if start.is_some() {
                break;
            }
            self.clear_warm_start();
            if middle {
                self.u = [Self::middle_inputs(&self.u_prev); N];
            }
            self.rho = 1e-3;
            start = self.rollout(0.0);
        }
        let Some(first) = start else {
            return self.no_solution(Status::ModelFailure);
        };
        self.accept();
        // The weight a previous cycle ended with is a good start, relaxed a little.
        self.rho = (old_rho * 0.1)
            .max(fabsf(first.objective) / N as f32)
            .max(1e-3);
        let rho_max = self.rho * RHO_GROWTH;

        let mut iterations = 0;
        let mut step = f32::INFINITY;
        let mut last_residual = f32::INFINITY;
        let (status, value, violation) = loop {
            // The weight and the multipliers changed, so the merit function did.
            let Some(mut value) = self.evaluate() else {
                return self.no_solution(Status::ModelFailure);
            };
            let inner = self.minimize(&mut value, &mut iterations, &mut step);
            let (residual, violation) = self.limit_residual();
            let feasible = residual <= self.options.limit_tol;
            match inner {
                Inner::Converged if feasible => break (Status::Converged, value, violation),
                Inner::IterationLimit => break (Status::IterationLimit, value, violation),
                Inner::Stalled if feasible => break (Status::Stalled, value, violation),
                _ => {}
            }
            if residual > 0.25 * last_residual {
                if self.rho >= rho_max {
                    let status = if violation > self.options.limit_tol {
                        Status::LimitViolated
                    } else {
                        Status::Stalled
                    };
                    break (status, value, violation);
                }
                self.update_multipliers();
                self.rho = (self.rho * 10.0).min(rho_max);
            } else {
                self.update_multipliers();
            }
            last_residual = residual;
        };
        Output {
            u: self.u[0],
            status,
            iterations,
            objective: value.objective,
            step,
            violation,
        }
    }

    /// Minimize the merit function for fixed multipliers.
    fn minimize(&mut self, value: &mut Value, iterations: &mut u16, step: &mut f32) -> Inner {
        // Curvature of the model and the outputs is used until it makes a step fail; the
        // regularization `mu` grows after that.
        let mut mu = 0.0f32;
        let mut exact = true;
        if *iterations < self.options.max_iter {
            *step = f32::INFINITY; // the last one belongs to other multipliers
        }
        loop {
            if *iterations >= self.options.max_iter {
                return Inner::IterationLimit;
            }
            *iterations += 1;
            let mut accepted = false;
            if let Some((s, slope)) = self.backward(mu, exact) {
                // Regularization shortens the step by up to 1 + mu.
                *step = s * (1.0 + mu);
                // Line search on the closed-loop rollout. Near the solution the predicted
                // decrease is below the rounding noise of the objective, so that much increase
                // is allowed.
                let mut alpha = 1.0f32;
                while alpha > 1e-3 {
                    if let Some(v) = self.rollout(alpha) {
                        if v.merit
                            <= value.merit + 1e-4 * alpha * slope + COST_NOISE * fabsf(value.merit)
                        {
                            *value = v;
                            accepted = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }
            }
            if accepted {
                self.accept();
                if *step <= self.options.tol {
                    return Inner::Converged;
                }
                if mu > 1e-4 {
                    mu *= 0.1;
                } else {
                    mu = 0.0;
                    exact = true;
                }
            } else if *step <= self.options.tol {
                // The Newton step is within the tolerance and too small for the objective to
                // resolve it: this point is the solution as far as `f32` can tell.
                return Inner::Converged;
            } else if exact {
                exact = false;
            } else {
                mu = (mu * 10.0).max(1e-4);
                if mu > MU_MAX {
                    return Inner::Stalled;
                }
            }
        }
    }

    /// The middle between the input limits; the previous value of an input without two of them.
    fn middle_inputs(u_prev: &[f32; NU]) -> [f32; NU] {
        core::array::from_fn(|j| {
            let middle = 0.5 * (P::U_MIN[j] + P::U_MAX[j]);
            if middle.is_finite() {
                middle
            } else {
                u_prev[j]
            }
        })
    }

    /// Reference trajectories, in model units (bias subtracted).
    fn targets(&mut self) {
        let mut c = [0.0; NC];
        P::outputs(&self.x0, &self.u_prev, &self.p, &mut c);
        for i in 0..NY {
            let sp = self.sp[i] - self.bias[i];
            let mut r = if P::CV_RECENTER[i] { c[i] } else { sp };
            for s in 0..N {
                r = sp + (r - sp) * P::CV_DECAY[s][i];
                self.target[s][i] = r;
            }
        }
    }

    fn accept(&mut self) {
        self.x = self.x_try;
        self.u = self.u_try;
    }

    /// Penalty weight of output `i`.
    fn rho_c(&self, i: usize) -> f32 {
        let s = limit_scale(P::C_MIN[i], P::C_MAX[i]);
        self.rho / (s * s)
    }

    /// Limits of the move of input `j` at step `s` and the length its violation is measured in.
    fn move_limits(s: usize, j: usize) -> (f32, f32, f32) {
        let f = P::H[s] / P::H[0];
        let (lo, hi) = (-P::MOVE_DOWN[j] * f, P::MOVE_UP[j] * f);
        let mut scale = 0.0f32;
        for v in [P::MOVE_DOWN[j] * f, P::MOVE_UP[j] * f] {
            if v.is_finite() {
                scale = scale.max(v);
            }
        }
        (lo, hi, if scale > 0.0 { scale } else { 1.0 })
    }

    /// Limits that input `j` must respect at step `s` after the input `w`. The first move is
    /// limited exactly; later ones through [`limit_term`].
    fn input_limits(s: usize, j: usize, w: f32) -> (f32, f32) {
        let (mut lo, mut hi) = (P::U_MIN[j], P::U_MAX[j]);
        if s == 0 {
            // A start outside the limits goes to the nearer limit as fast as allowed.
            hi = hi.min(w + P::MOVE_UP[j]).max(w - P::MOVE_DOWN[j]);
            lo = lo.max(w - P::MOVE_DOWN[j]).min(hi);
        }
        (lo, hi)
    }

    /// Largest scaled residual of the limits' optimality conditions (violation or lack of
    /// complementarity) and largest scaled violation.
    fn limit_residual(&self) -> (f32, f32) {
        let (mut residual, mut violation) = (0.0f32, 0.0f32);
        let mut check = |v: f32, lo: f32, hi: f32, lam: f32, rho: f32, scale: f32| {
            let (_, z, _) = limit_term(v, lo, hi, lam, rho);
            residual = residual.max(fabsf(z - lam) / (rho * scale));
            violation = violation.max((v - hi) / scale).max((lo - v) / scale);
        };
        for s in 0..N {
            let mut c = [0.0; NC];
            P::outputs(&self.x[s], &self.u[s], &self.p, &mut c);
            for i in 0..NC {
                let (lo, hi) = (P::C_MIN[i], P::C_MAX[i]);
                check(
                    c[i],
                    lo,
                    hi,
                    self.lam_c[s][i],
                    self.rho_c(i),
                    limit_scale(lo, hi),
                );
            }
            if s > 0 {
                for j in 0..NU {
                    let (lo, hi, scale) = Self::move_limits(s, j);
                    let d = self.u[s][j] - self.u[s - 1][j];
                    let rho = self.rho / (scale * scale);
                    check(d, lo, hi, self.lam_u[s][j], rho, scale);
                }
            }
        }
        (residual, violation)
    }

    fn update_multipliers(&mut self) {
        for s in 0..N {
            let mut c = [0.0; NC];
            P::outputs(&self.x[s], &self.u[s], &self.p, &mut c);
            for i in 0..NC {
                let (lo, hi, rho) = (P::C_MIN[i], P::C_MAX[i], self.rho_c(i));
                self.lam_c[s][i] = limit_term(c[i], lo, hi, self.lam_c[s][i], rho).1;
            }
            if s > 0 {
                for j in 0..NU {
                    let (lo, hi, scale) = Self::move_limits(s, j);
                    let d = self.u[s][j] - self.u[s - 1][j];
                    let rho = self.rho / (scale * scale);
                    self.lam_u[s][j] = limit_term(d, lo, hi, self.lam_u[s][j], rho).1;
                }
            }
        }
    }

    /// One implicit Euler step `x = x_prev + h f(x, u, p)` by Newton's method from the guess in
    /// `x`. A step to a point where the model is not defined (the square root of a negative
    /// level, say) is halved until it is. `false` if it does not converge to a finite state.
    fn integrate(
        x_prev: &[f32; NX],
        u: &[f32; NU],
        p: &[f32; NP],
        h: f32,
        x: &mut [f32; NX],
    ) -> bool {
        let mut f = [0.0; NX];
        let mut fx = [[0.0; NX]; NX];
        let mut fu = [[0.0; NU]; NX];
        let mut last = f32::INFINITY;
        // The point before the last step, and that step; at first, from `x_prev` to the guess.
        let mut from = *x_prev;
        let mut step = [0.0; NX];
        for i in 0..NX {
            step[i] = x[i] - from[i];
        }
        for _ in 0..NEWTON_MAX {
            P::dynamics(x, u, p, &mut f, &mut fx, &mut fu);
            let mut halvings = 0;
            while !(finite(&f) && fx.iter().all(finite)) {
                halvings += 1;
                if halvings > HALVINGS_MAX {
                    return false;
                }
                for i in 0..NX {
                    step[i] *= 0.5;
                    x[i] = from[i] + step[i];
                }
                P::dynamics(x, u, p, &mut f, &mut fx, &mut fu);
            }
            let mut r = [0.0; NX];
            for i in 0..NX {
                r[i] = (x_prev[i] - x[i]) + h * f[i];
            }
            let Some(lu) = Lu::new(step_matrix(&fx, h)) else {
                return false;
            };
            lu.solve(&mut r);
            let mut size = 0.0f32;
            from = *x;
            step = r;
            for i in 0..NX {
                x[i] += r[i];
                size = size.max(fabsf(r[i]) / fabsf(x[i]).max(1.0));
            }
            if !finite(x) {
                return false;
            }
            // Before rounding dominates, each step is far less than half the one before.
            if size <= NEWTON_TOL || (size <= NEWTON_NOISE && size > 0.5 * last) {
                return true;
            }
            last = size;
        }
        false
    }

    /// `∂x_k/∂x_{k−1} = (I − h f_x)⁻¹` and `∂x_k/∂u_k = (I − h f_x)⁻¹ h f_u` at a converged step
    /// (implicit function theorem).
    fn sensitivities(
        x: &[f32; NX],
        u: &[f32; NU],
        p: &[f32; NP],
        h: f32,
    ) -> Option<StepJacobians<NX, NU>> {
        let mut f = [0.0; NX];
        let mut fx = [[0.0; NX]; NX];
        let mut fu = [[0.0; NU]; NX];
        P::dynamics(x, u, p, &mut f, &mut fx, &mut fu);
        let lu = Lu::new(step_matrix(&fx, h))?;
        let mut a = [[0.0; NX]; NX];
        for j in 0..NX {
            let mut c = [0.0; NX];
            c[j] = 1.0;
            lu.solve(&mut c);
            for i in 0..NX {
                a[i][j] = c[i];
            }
        }
        let mut b = [[0.0; NU]; NX];
        for j in 0..NU {
            let mut c = [0.0; NX];
            for i in 0..NX {
                c[i] = h * fu[i][j];
            }
            lu.solve(&mut c);
            for i in 0..NX {
                b[i][j] = c[i];
            }
        }
        Some((a, b))
    }

    /// Value of step `s` of a trajectory: `x`, `u` after the input `w`.
    fn stage_value(&self, s: usize, x: &[f32; NX], u: &[f32; NU], w: &[f32; NU]) -> Value {
        let mut c = [0.0; NC];
        P::outputs(x, u, &self.p, &mut c);
        let mut objective = P::cost(x, u, &self.p);
        let mut limits = 0.0;
        for i in 0..NY {
            let e = c[i] - self.target[s][i];
            objective += P::CV_WEIGHT[s][i] * e * e + P::CV_COST[s][i] * (c[i] + self.bias[i]);
        }
        for i in 0..NC {
            let (lo, hi, rho) = (P::C_MIN[i], P::C_MAX[i], self.rho_c(i));
            limits += limit_term(c[i], lo, hi, self.lam_c[s][i], rho).0;
        }
        for j in 0..NU {
            let d = u[j] - w[j];
            objective += P::MOVE_WEIGHT[s][j] * d * d + P::U_COST[j] * u[j];
            if s > 0 {
                let (lo, hi, scale) = Self::move_limits(s, j);
                let rho = self.rho / (scale * scale);
                limits += limit_term(d, lo, hi, self.lam_u[s][j], rho).0;
            }
        }
        Value {
            objective,
            merit: objective + limits,
        }
    }

    /// Value of the current trajectory.
    fn evaluate(&self) -> Option<Value> {
        let mut total = Value {
            objective: 0.0,
            merit: 0.0,
        };
        for s in 0..N {
            let w = if s == 0 { &self.u_prev } else { &self.u[s - 1] };
            let v = self.stage_value(s, &self.x[s], &self.u[s], w);
            total.objective += v.objective;
            total.merit += v.merit;
        }
        total.merit.is_finite().then_some(total)
    }

    /// Simulate `u + α k + K (deviation)` into `x_try`, `u_try` and return its value, or `None`
    /// if the model cannot be integrated.
    fn rollout(&mut self, alpha: f32) -> Option<Value> {
        let mut total = Value {
            objective: 0.0,
            merit: 0.0,
        };
        let mut x_prev = self.x0;
        let mut w = self.u_prev;
        for s in 0..N {
            let mut u = self.u[s];
            for j in 0..NU {
                if !P::MOVE_ALLOWED[s][j] {
                    u[j] = w[j];
                    continue;
                }
                let mut d = alpha * self.k[s][j];
                if s > 0 {
                    for i in 0..NX {
                        d += self.kx[s][j][i] * (x_prev[i] - self.x[s - 1][i]);
                    }
                    for i in 0..NU {
                        d += self.kw[s][j][i] * (w[i] - self.u[s - 1][i]);
                    }
                }
                let (lo, hi) = Self::input_limits(s, j, w[j]);
                u[j] = (u[j] + d).clamp(lo, hi);
            }
            let mut x = self.x[s];
            if !Self::integrate(&x_prev, &u, &self.p, P::H[s], &mut x) {
                return None;
            }
            let v = self.stage_value(s, &x, &u, &w);
            total.objective += v.objective;
            total.merit += v.merit;
            self.x_try[s] = x;
            self.u_try[s] = u;
            x_prev = x;
            w = u;
        }
        total.merit.is_finite().then_some(total)
    }

    /// Dynamic programming recursion on the augmented state `(x_{k−1}, w = u_{k−1})`. Fills the
    /// gains and returns the largest relative feedforward step and the predicted slope of the
    /// merit function. `None` if an input Hessian is not positive definite. `mu` regularizes it
    /// relative to its largest entry; `exact` includes the curvature of the model and of the
    /// outputs (Newton) or leaves it out (Gauss–Newton).
    fn backward(&mut self, mu: f32, exact: bool) -> Option<(f32, f32)> {
        // Value function of the steps after s: gradient (vx, vw), Hessian [vxx vxw; vxwᵀ vww].
        let mut vx = [0.0f32; NX];
        let mut vw = [0.0f32; NU];
        let mut vxx = [[0.0f32; NX]; NX];
        let mut vxw = [[0.0f32; NU]; NX];
        let mut vww = [[0.0f32; NU]; NU];
        let mut worst = 0.0f32;
        let mut slope = 0.0f32;
        for s in (0..N).rev() {
            let (x, u) = (&self.x[s], &self.u[s]);
            let w = if s == 0 { &self.u_prev } else { &self.u[s - 1] };
            let (a, b) = Self::sensitivities(x, u, &self.p, P::H[s])?;
            self.add_stage(s, exact, &a, &mut vx, &mut vw, &mut vxx, &mut vxw, &mut vww);
            // vxx·A, vxx·B + vxw
            let mut va = [[0.0f32; NX]; NX];
            let mut vb = vxw;
            for i in 0..NX {
                for l in 0..NX {
                    let v = vxx[i][l];
                    for j in 0..NX {
                        va[i][j] += v * a[l][j];
                    }
                    for j in 0..NU {
                        vb[i][j] += v * b[l][j];
                    }
                }
            }
            // Q = value of step s and after as a function of (x_{s-1}, w, u). `dm` and `gm` are
            // the curvature and gradient of the move terms, functions of u − w.
            let mut qu = vw;
            let mut quu = vww;
            let mut qux = [[0.0f32; NX]; NU];
            let mut dm = [0.0f32; NU];
            let mut gm = [0.0f32; NU];
            for j in 0..NU {
                let d = u[j] - w[j];
                dm[j] = 2.0 * P::MOVE_WEIGHT[s][j];
                gm[j] = dm[j] * d;
                if s > 0 {
                    let (lo, hi, scale) = Self::move_limits(s, j);
                    let rho = self.rho / (scale * scale);
                    let (_, z, c) = limit_term(d, lo, hi, self.lam_u[s][j], rho);
                    gm[j] += z;
                    dm[j] += c;
                }
                qu[j] += gm[j] + P::U_COST[j];
                quu[j][j] += dm[j];
                for l in 0..NX {
                    qu[j] += b[l][j] * vx[l];
                    for i in 0..NU {
                        // Bᵀ(vxx B + vxw) + vxwᵀ B
                        quu[j][i] += b[l][j] * vb[l][i] + vxw[l][j] * b[l][i];
                    }
                    for i in 0..NX {
                        qux[j][i] += b[l][j] * va[l][i] + vxw[l][j] * a[l][i];
                    }
                }
            }
            symmetrize(&mut quu);
            // The subproblem in u. An input that may not move follows w and is taken out.
            let allowed = &P::MOVE_ALLOWED[s];
            let scale = (0..NU).fold(1e-20f32, |m, j| m.max(fabsf(quu[j][j])));
            let mut h = quu;
            let mut g = qu;
            let mut lo = [0.0; NU];
            let mut hi = [0.0; NU];
            for j in 0..NU {
                h[j][j] += mu * scale;
                let (l, r) = Self::input_limits(s, j, w[j]);
                lo[j] = (l - u[j]).min(0.0);
                hi[j] = (r - u[j]).max(0.0);
                if !allowed[j] {
                    for i in 0..NU {
                        h[i][j] = 0.0;
                        h[j][i] = 0.0;
                    }
                    h[j][j] = 1.0;
                    g[j] = 0.0;
                }
            }
            let qp = box_qp(&h, &g, &lo, &hi)?;
            self.k[s] = qp.x;
            for j in 0..NU {
                let range = P::U_MAX[j] - P::U_MIN[j];
                let unit = if range.is_finite() && range > 0.0 {
                    range
                } else {
                    fabsf(u[j]).max(1.0)
                };
                worst = worst.max(fabsf(qp.x[j]) / unit);
                slope += qu[j] * qp.x[j];
            }
            // Gains: −H⁻¹ Q_ux and −H⁻¹ Q_uw on the free inputs, zero on the held ones and
            // du = dw on those that may not move.
            for i in 0..NX {
                let mut c = [0.0; NU];
                for j in 0..NU {
                    if qp.free[j] && allowed[j] {
                        c[j] = -qux[j][i];
                    }
                }
                qp.lu.solve(&mut c);
                for j in 0..NU {
                    self.kx[s][j][i] = c[j];
                }
            }
            for i in 0..NU {
                let mut c = [0.0; NU];
                for j in 0..NU {
                    if !allowed[j] {
                        c[j] = if i == j { 1.0 } else { 0.0 };
                    } else if qp.free[j] {
                        c[j] = if i == j {
                            dm[i]
                        } else if !allowed[i] {
                            -quu[j][i]
                        } else {
                            0.0
                        };
                    }
                }
                qp.lu.solve(&mut c);
                for j in 0..NU {
                    self.kw[s][j][i] = c[j];
                }
            }
            // Value function before step s: V = Q + KᵀQ_uu K + KᵀQ_u· + Q_u·ᵀK, which stays
            // valid with regularization and with held inputs.
            let (k, kx, kw) = (&self.k[s], &self.kx[s], &self.kw[s]);
            let mut t = [0.0f32; NU]; // Q_uu k + Q_u
            let mut tx = qux; // Q_uu Kx + Q_ux
            let mut tw = [[0.0f32; NU]; NU]; // Q_uu Kw + Q_uw
            for j in 0..NU {
                t[j] = qu[j];
                tw[j][j] = -dm[j];
                for l in 0..NU {
                    t[j] += quu[j][l] * k[l];
                    for i in 0..NX {
                        tx[j][i] += quu[j][l] * kx[l][i];
                    }
                    for i in 0..NU {
                        tw[j][i] += quu[j][l] * kw[l][i];
                    }
                }
            }
            let mut nx = [0.0f32; NX];
            let mut nxx = [[0.0f32; NX]; NX];
            let mut nxw = [[0.0f32; NU]; NX];
            for i in 0..NX {
                for l in 0..NX {
                    nx[i] += a[l][i] * vx[l];
                    for j in 0..NX {
                        nxx[i][j] += a[l][i] * va[l][j];
                    }
                }
                for l in 0..NU {
                    nx[i] += kx[l][i] * t[l] + qux[l][i] * k[l];
                    for j in 0..NX {
                        nxx[i][j] += kx[l][i] * tx[l][j] + qux[l][i] * kx[l][j];
                    }
                    for j in 0..NU {
                        nxw[i][j] += kx[l][i] * tw[l][j] + qux[l][i] * kw[l][j];
                    }
                }
            }
            let mut nw = [0.0f32; NU];
            let mut nww = [[0.0f32; NU]; NU];
            for i in 0..NU {
                nw[i] = -gm[i] - dm[i] * k[i];
                nww[i][i] = dm[i];
                for l in 0..NU {
                    nw[i] += kw[l][i] * t[l];
                    for j in 0..NU {
                        nww[i][j] += kw[l][i] * tw[l][j];
                    }
                }
                for j in 0..NU {
                    nww[i][j] -= dm[i] * kw[i][j];
                }
            }
            symmetrize(&mut nxx);
            symmetrize(&mut nww);
            (vx, vw, vxx, vxw, vww) = (nx, nw, nxx, nxw, nww);
        }
        (worst.is_finite() && slope.is_finite()).then_some((worst, slope))
    }

    /// Add the terms of step `s` that depend on `(x_s, u_s)` to the value function of the steps
    /// after it. `a` is `(I − h f_x)⁻¹`.
    ///
    /// Curvature of the step map: with `x = x_prev + h f(x, u)` and `W_x` the gradient of what
    /// follows, the second derivative of `W(x(x_prev, u), u)` is that of `W + νᵀ h f` taken
    /// along the first-order map, with `ν = (I − h f_x)⁻ᵀ W_x` (differentiate the step twice).
    #[allow(clippy::too_many_arguments)]
    fn add_stage(
        &self,
        s: usize,
        exact: bool,
        a: &[[f32; NX]; NX],
        vx: &mut [f32; NX],
        vw: &mut [f32; NU],
        vxx: &mut [[f32; NX]; NX],
        vxw: &mut [[f32; NU]; NX],
        vww: &mut [[f32; NU]; NU],
    ) {
        let (x, u) = (&self.x[s], &self.u[s]);
        let mut c = [0.0; NC];
        let mut cx = [[0.0; NX]; NC];
        let mut cu = [[0.0; NU]; NC];
        P::outputs(x, u, &self.p, &mut c);
        P::output_jacobians(x, u, &self.p, &mut cx, &mut cu);
        let mut lx = [0.0; NX];
        let mut lu = [0.0; NU];
        P::cost_gradient(x, u, &self.p, &mut lx, &mut lu);
        let mut eta = [0.0; NC];
        for i in 0..NC {
            let (lo, hi, rho) = (P::C_MIN[i], P::C_MAX[i], self.rho_c(i));
            let (_, mut g, mut h) = limit_term(c[i], lo, hi, self.lam_c[s][i], rho);
            if i < NY {
                g += 2.0 * P::CV_WEIGHT[s][i] * (c[i] - self.target[s][i]) + P::CV_COST[s][i];
                h += 2.0 * P::CV_WEIGHT[s][i];
            }
            eta[i] = g;
            for j in 0..NX {
                lx[j] += g * cx[i][j];
                for l in 0..NX {
                    vxx[j][l] += h * cx[i][j] * cx[i][l];
                }
                for l in 0..NU {
                    vxw[j][l] += h * cx[i][j] * cu[i][l];
                }
            }
            for j in 0..NU {
                lu[j] += g * cu[i][j];
                for l in 0..NU {
                    vww[j][l] += h * cu[i][j] * cu[i][l];
                }
            }
        }
        for j in 0..NX {
            vx[j] += lx[j];
        }
        for j in 0..NU {
            vw[j] += lu[j];
        }
        let mut nu = [0.0; NX];
        if exact {
            for i in 0..NX {
                for l in 0..NX {
                    nu[i] += P::H[s] * a[l][i] * vx[l];
                }
            }
        } else {
            eta = [0.0; NC];
        }
        let mut hxx = [[0.0; NX]; NX];
        let mut hxu = [[0.0; NU]; NX];
        let mut huu = [[0.0; NU]; NU];
        P::hessian(x, u, &self.p, &nu, &eta, &mut hxx, &mut hxu, &mut huu);
        for i in 0..NX {
            for j in 0..NX {
                vxx[i][j] += hxx[i][j];
            }
            for j in 0..NU {
                vxw[i][j] += hxu[i][j];
            }
        }
        for i in 0..NU {
            for j in 0..NU {
                vww[i][j] += huu[i][j];
            }
        }
    }
}

/// `I − h f_x`.
fn step_matrix<const NX: usize>(fx: &[[f32; NX]; NX], h: f32) -> [[f32; NX]; NX] {
    let mut m = [[0.0; NX]; NX];
    for i in 0..NX {
        for j in 0..NX {
            m[i][j] = -h * fx[i][j];
        }
        m[i][i] += 1.0;
    }
    m
}

fn symmetrize<const M: usize>(a: &mut [[f32; M]; M]) {
    for i in 0..M {
        for j in 0..i {
            let m = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = m;
            a[j][i] = m;
        }
    }
}
