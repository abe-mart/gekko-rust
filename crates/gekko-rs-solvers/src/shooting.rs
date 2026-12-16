//! Single and multiple shooting (docs/numerical/shooting.md §4–§5).
//!
//! Simulation (IMODE 7): single shooting integrates the horizon in one sweep. Multiple shooting
//! makes the differential states `s_k` at every grid point `t_k` unknowns, integrates every
//! interval from `s_{k−1}` on its own, and solves the continuity conditions
//! `r_k = s_k − Φ_k(s_{k−1}) = 0` by Newton's method with the interval sensitivities
//! `∂Φ_k/∂s_{k−1}` of [`crate::integrate`]. The Newton matrix is block lower bidiagonal with
//! identity diagonal blocks, so each Newton step is a forward substitution.
//!
//! Boundary value problems (IMODE 7 with pins, docs/numerical/shooting-pins.md §4): values
//! fixed after `t_0`, ties between time points and periodic objects add equations, and
//! `free_initial` adds unknowns. When they are as many, [`solve_bvp`] solves the square system
//! by Newton's method on the shooting NLP's rows ([`crate::shooting_ocp::ShootingOcp::new_square`]):
//! the classic shooting method for single shooting, and the continuity Newton above extended by
//! the unknowns and the rows for multiple shooting.
//!
//! Reference: H. G. Bock, K. J. Plitt, *A multiple shooting algorithm for direct solution of
//! optimal control problems*, IFAC 9th World Congress, 1984; M. Diehl et al., *Fast direct
//! multiple shooting algorithms for optimal robot control*, 2006 (structure of the continuity
//! conditions).

use crate::integrate::{integrate_interval, Dae, IntegrationError, IntegratorOptions, Simulation};

/// Shooting variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shooting {
    /// Integrate the whole horizon in one sweep.
    Single,
    /// Unknown states at every grid point, joined by continuity conditions.
    Multiple,
}

/// Result of a shooting simulation.
#[derive(Clone, Debug)]
pub struct ShootingResult {
    /// Values on the grid.
    pub simulation: Simulation,
    /// Newton iterations on the continuity conditions (0 for single shooting).
    pub newton_iterations: usize,
    /// Largest scaled continuity defect at the end (0 for single shooting).
    pub defect: f64,
}

/// Newton iterations allowed on the continuity conditions.
pub const MAX_NEWTON: usize = 50;

/// Simulate on `time` from the variable values `s0` at `time[0]`. `guess[k]` holds every
/// original variable at grid point `k` (the starting values of multiple shooting; unused by
/// single shooting); `inputs[p][k]` and `linear` are as in [`crate::integrate::simulate`].
#[allow(clippy::too_many_arguments)]
pub fn simulate_shooting(
    dae: &Dae,
    time: &[f64],
    s0: &[f64],
    guess: &[Vec<f64>],
    inputs: &[Vec<f64>],
    linear: &[bool],
    opts: &IntegratorOptions,
    shooting: Shooting,
) -> Result<ShootingResult, IntegrationError> {
    if shooting == Shooting::Single || time.len() == 2 {
        let simulation = crate::integrate::simulate(dae, time, s0, inputs, linear, opts)?;
        return Ok(ShootingResult {
            simulation,
            newton_iterations: 0,
            defect: 0.0,
        });
    }
    // Consistent start (t_0) from a one-interval simulation.
    let first =
        crate::integrate::simulate(dae, &time[..2], s0, &column(inputs, 0, 2), linear, opts)?;
    let r = &dae.residual;
    let nd = r.differential.len();
    let na = r.algebraic.len();
    let np = r.n_params;
    let n = time.len();
    let p_at = |k: usize| -> Vec<f64> { (0..np).map(|p| inputs[p][k]).collect() };
    let x_of = |s: &[f64]| -> Vec<f64> { r.differential.iter().map(|&i| s[i]).collect() };
    let z_of = |s: &[f64]| -> Vec<f64> { r.algebraic.iter().map(|&i| s[i]).collect() };
    let mut start_w = vec![0.0; nd + na];
    start_w[..nd].copy_from_slice(&first.rates[0]);
    start_w[nd..].copy_from_slice(&z_of(&first.values[0]));
    // Unknown states s_1 … s_N (s_0 is fixed) and the [ẋ, z] guesses at each grid point.
    let mut s: Vec<Vec<f64>> = (0..n)
        .map(|k| x_of(if k == 0 { &first.values[0] } else { &guess[k] }))
        .collect();
    let mut w: Vec<Vec<f64>> = (0..n)
        .map(|k| {
            let mut v = vec![0.0; nd + na];
            if k == 0 {
                v.copy_from_slice(&start_w);
            } else {
                v[nd..].copy_from_slice(&z_of(&guess[k]));
            }
            v
        })
        .collect();
    let nt = nd + 2 * np;
    let mut steps = 0;
    let mut rejected = 0;
    let mut defect = f64::INFINITY;
    for it in 0..MAX_NEWTON {
        // Integrate every interval from its own start (independent of each other).
        let mut ends: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut ws: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut jac: Vec<Vec<f64>> = Vec::with_capacity(n);
        let (mut it_steps, mut it_rej) = (0, 0);
        for k in 1..n {
            let iv = integrate_interval(
                dae,
                time[k - 1],
                time[k],
                &s[k - 1],
                &w[k - 1],
                time[k] - time[k - 1],
                &p_at(k - 1),
                &p_at(k),
                linear,
                opts,
                true,
            )?;
            it_steps += iv.steps;
            it_rej += iv.rejected;
            let (dx, _) = iv.sens.expect("asked for");
            // ∂Φ_k/∂s_{k−1}: the first nd columns of dx.
            let mut d = vec![0.0; nd * nd];
            for a in 0..nd {
                for b in 0..nd {
                    d[a * nd + b] = dx[a * nt + b];
                }
            }
            jac.push(d);
            ends.push(iv.x);
            ws.push(iv.w);
        }
        // Continuity defects r_k = s_k − Φ_k(s_{k−1}), scaled by the integrator tolerances.
        defect = 0.0;
        for k in 1..n {
            for l in 0..nd {
                let sc = opts.atol + opts.rtol * ends[k - 1][l].abs();
                defect = defect.max((s[k][l] - ends[k - 1][l]).abs() / sc);
            }
        }
        steps = it_steps;
        rejected = it_rej;
        w[1..n].clone_from_slice(&ws[..(n - 1)]);
        if defect <= 1.0 {
            // Converged: report the integrated end values (within tolerance of s_k).
            let mut values = vec![first.values[0].clone()];
            let mut rates = vec![first.rates[0].clone()];
            for k in 1..n {
                values.push(state(dae, &ends[k - 1], &ws[k - 1][nd..]));
                rates.push(ws[k - 1][..nd].to_vec());
            }
            return Ok(ShootingResult {
                simulation: Simulation {
                    values,
                    rates,
                    steps,
                    rejected,
                },
                newton_iterations: it,
                defect,
            });
        }
        // Newton step: Δs_k = −r_k + (∂Φ_k/∂s_{k−1}) Δs_{k−1}, Δs_0 = 0.
        let mut prev = vec![0.0; nd];
        for k in 1..n {
            let d = &jac[k - 1];
            let mut step = vec![0.0; nd];
            for a in 0..nd {
                let mut v = -(s[k][a] - ends[k - 1][a]);
                for b in 0..nd {
                    v += d[a * nd + b] * prev[b];
                }
                step[a] = v;
            }
            for a in 0..nd {
                s[k][a] += step[a];
            }
            prev = step;
        }
    }
    Err(IntegrationError {
        t: time[0],
        message: format!(
            "multiple shooting: the continuity conditions did not converge in {MAX_NEWTON} Newton iterations (scaled defect {defect:.3e}, {steps} steps, {rejected} rejected)"
        ),
    })
}

/// Result of [`solve_bvp`].
#[derive(Clone, Debug)]
pub struct BvpSolution {
    /// The unknowns at the solution (free values at `t_0`, multiple-shooting states).
    pub z: Vec<f64>,
    /// Newton iterations.
    pub iterations: usize,
    /// Largest residual at the end, scaled by the integrator tolerances.
    pub defect: f64,
}

/// Solve the square system `g(z) = 0` of an IMODE 7 boundary value problem by damped Newton
/// (halving the step while the scaled residual does not decrease). The residuals are scaled by
/// `atol + rtol · max(1, ‖z‖∞)`; the iteration stops when the scaled residual is below 10⁻³, or
/// below 1 (the integrator's own accuracy) once a step no longer halves it. A singular or very
/// ill-conditioned Newton matrix (estimated 1-norm condition above 10¹²: a fixed value the
/// freed ones cannot move) is an error, never regularized.
pub fn solve_bvp(
    ocp: &mut crate::shooting_ocp::ShootingOcp<'_>,
    opts: &IntegratorOptions,
) -> Result<BvpSolution, IntegrationError> {
    use crate::nlp::Nlp;
    let t0 = ocp.start_time();
    let fail = |message: String| IntegrationError { t: t0, message };
    let model_fail = |e: gekko_rs_core::diag::ModelError| fail(e.to_string());
    let n = ocp.n();
    if ocp.m() != n {
        return Err(fail(format!(
            "the boundary value problem is not square: {} unknowns, {} equations",
            n,
            ocp.m()
        )));
    }
    let mut z = ocp.initial().map_err(model_fail)?;
    let scaled = |g: &[f64], z: &[f64]| -> f64 {
        let zmax = z.iter().fold(1.0f64, |a, v| a.max(v.abs()));
        let sc = opts.atol + opts.rtol * zmax;
        g.iter().fold(0.0f64, |a, v| a.max(v.abs())) / sc
    };
    let mut defect = f64::INFINITY;
    let mut prev = f64::INFINITY;
    for it in 0..MAX_NEWTON {
        if opts
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err(fail(crate::integrate::TIME_LIMIT_MESSAGE.to_string()));
        }
        let (g, jac) = ocp.residual_jacobian(&z).map_err(model_fail)?;
        defect = scaled(&g, &z);
        if defect <= 1e-3 || (defect <= 1.0 && defect > 0.5 * prev) {
            return Ok(BvpSolution {
                z,
                iterations: it,
                defect,
            });
        }
        prev = defect;
        let mut a = gekko_rs_linalg::DenseMatrix::zeros(n);
        for r in 0..n {
            for c in 0..n {
                a.set(r, c, jac[r * n + c]);
            }
        }
        let singular = || {
            fail(format!(
                "the boundary value problem is singular at Newton iteration {it}: the freed values do not determine the fixed ones (an unreachable pin, or a tie that always holds)"
            ))
        };
        let lu = gekko_rs_linalg::DenseLu::factor(&a).map_err(|e| match e {
            // Review S-05: a size above the dense limit is not a singular problem.
            gekko_rs_linalg::LinalgError::ProblemTooLarge { n, limit } => fail(format!(
                "the boundary value problem has {n} unknowns, more than the dense solver's limit of {limit}"
            )),
            _ => singular(),
        })?;
        // 1-norm condition estimate ‖A‖₁ ‖A⁻¹‖₁, with ‖A⁻¹‖₁ estimated from a few solves
        // (Hager–Higham, review S-05) instead of the explicit inverse (n solves).
        let norm_a = (0..n)
            .map(|c| (0..n).map(|r| jac[r * n + c].abs()).sum::<f64>())
            .fold(0.0, f64::max);
        let cond = norm_a * lu.inverse_norm1_estimate().map_err(|_| singular())?;
        if cond.is_nan() || cond > 1e12 {
            return Err(fail(format!(
                "the boundary value problem is singular at Newton iteration {it} (condition estimate {cond:.3e}): the freed values do not determine the fixed ones"
            )));
        }
        let mut step: Vec<f64> = g.iter().map(|v| -v).collect();
        lu.solve(&mut step).map_err(|_| singular())?;
        // Damped step: halve while the residual does not decrease (or the integration fails).
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let trial: Vec<f64> = z.iter().zip(&step).map(|(a, b)| a + alpha * b).collect();
            if let Ok(gt) = ocp.residual(&trial) {
                if scaled(&gt, &trial) < defect {
                    z = trial;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted && defect <= 1.0 {
            // Already at the integrator's accuracy: the residual is noise from here on.
            return Ok(BvpSolution {
                z,
                iterations: it,
                defect,
            });
        }
        if !accepted {
            return Err(fail(format!(
                "the boundary value problem: Newton made no progress at iteration {it} (scaled residual {defect:.3e})"
            )));
        }
    }
    Err(fail(format!(
        "the boundary value problem did not converge in {MAX_NEWTON} Newton iterations (scaled residual {defect:.3e})"
    )))
}

/// Inputs on the first `len` grid points.
fn column(inputs: &[Vec<f64>], from: usize, len: usize) -> Vec<Vec<f64>> {
    inputs
        .iter()
        .map(|v| v[from..from + len].to_vec())
        .collect()
}

fn state(dae: &Dae, x: &[f64], z: &[f64]) -> Vec<f64> {
    let r = &dae.residual;
    let mut s = vec![0.0; r.n_vars];
    for (j, &i) in r.differential.iter().enumerate() {
        s[i] = x[j];
    }
    for (j, &i) in r.algebraic.iter().enumerate() {
        s[i] = z[j];
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrate::Method;
    use gekko_rs_core::builder::origin;
    use gekko_rs_core::model::Model;
    use gekko_rs_core::ModelBuilder;

    /// x1' = x2, x2' = −x1 (harmonic oscillator), y = x1² + x2² (= 1).
    fn oscillator() -> Model {
        let mut b = ModelBuilder::new();
        let x1 = b.variable("x1", 1.0, None, None);
        let x2 = b.variable("x2", 0.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let (d1, d2) = (b.deriv(x1), b.deriv(x2));
        let (e1, e2, ey) = (b.var(x1), b.var(x2), b.var(y));
        b.equal(d1, e2, origin("x1", None));
        let n1 = b.neg(e1);
        b.equal(d2, n1, origin("x2", None));
        let s1 = b.mul(e1, e1);
        let s2 = b.mul(e2, e2);
        let r = b.add(s1, s2);
        b.equal(ey, r, origin("y", None));
        b.finish()
    }

    #[test]
    fn single_and_multiple_shooting_agree_with_the_closed_form() {
        let dae = Dae::new(&oscillator()).unwrap();
        let time: Vec<f64> = (0..=10).map(|k| 0.7 * k as f64).collect();
        // A poor guess: everything zero at the grid points.
        let guess = vec![vec![0.0; 3]; time.len()];
        for method in [Method::Radau, Method::Rk45] {
            let opts = IntegratorOptions {
                method,
                ..IntegratorOptions::default()
            };
            for shooting in [Shooting::Single, Shooting::Multiple] {
                let r = simulate_shooting(
                    &dae,
                    &time,
                    &[1.0, 0.0, 0.0],
                    &guess,
                    &[],
                    &[],
                    &opts,
                    shooting,
                )
                .unwrap();
                for (k, t) in time.iter().enumerate() {
                    let v = &r.simulation.values[k];
                    assert!(
                        (v[0] - t.cos()).abs() < 1e-6,
                        "{method:?} {shooting:?} x1 {k}"
                    );
                    assert!(
                        (v[1] + t.sin()).abs() < 1e-6,
                        "{method:?} {shooting:?} x2 {k}"
                    );
                    assert!((v[2] - 1.0).abs() < 1e-6, "{method:?} {shooting:?} y {k}");
                }
                if shooting == Shooting::Multiple {
                    assert!(r.newton_iterations >= 1 && r.newton_iterations <= 12);
                }
            }
        }
    }

    // ---- IMODE 7 boundary value problems (shooting-pins.md §4, §9.1) ---------------------------

    use crate::shooting_ocp::{OcpLayout, ShootingOcp};
    use gekko_rs_autodiff::DiffModel;
    use gekko_rs_core::compile::CompiledModel;
    use gekko_rs_core::model::{HorizonPoint, Pin, PinTarget};
    use gekko_rs_core::transcribe::transcribe;

    /// Solve the square system of `src` on `time` and return the T point.
    fn bvp(
        src: &Model,
        time: &[f64],
        method: Method,
        shooting: Shooting,
    ) -> Result<Vec<f64>, IntegrationError> {
        let t = transcribe(src, time, 2).unwrap();
        let dae = Dae::new(src).unwrap();
        let lay = OcpLayout::new(src, &t, time, &dae.residual);
        let x0 = t.model.initial_point().unwrap();
        let p = t.model.parameter_point().unwrap();
        let d = DiffModel::new(CompiledModel::new(t.model).unwrap());
        let opts = IntegratorOptions {
            method,
            rtol: 1e-12,
            atol: 1e-14,
            ..IntegratorOptions::default()
        };
        let mut ocp = ShootingOcp::new_square(&d, &p, &x0, &dae, &lay, opts, shooting).unwrap();
        let sol = solve_bvp(&mut ocp, &opts)?;
        Ok(ocp.t_point(&sol.z).unwrap())
    }

    /// x' = −x, y = x² with x(0) freed and y fixed at t_2 (the probe's `mid_alg`).
    fn mid_alg() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 1.0, None, None);
        let (dx, ex, ey) = (b.deriv(x), b.var(x), b.var(y));
        let nx = b.neg(ex);
        b.equal(dx, nx, origin("x", None));
        let x2 = b.mul(ex, ex);
        b.equal(ey, x2, origin("y", None));
        b.pin(Pin::Free {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(0),
        });
        b.pin(Pin::Fix {
            target: PinTarget::Variable(y),
            at: HorizonPoint::Grid(2),
            value: Some(0.25),
        });
        b.finish()
    }

    #[test]
    fn bvp_free_initial_fix_algebraic() {
        // y(0.4) = 0.25 → x(0.4) = 0.5 → x(0) = 0.5 e^{0.4} (exact dynamics, Radau).
        let time: Vec<f64> = (0..=5).map(|k| 0.2 * k as f64).collect();
        let src = mid_alg();
        let t = transcribe(&src, &time, 2).unwrap();
        let xs: Vec<usize> = t.variables[0].iter().map(|v| v.index()).collect();
        let exact = 0.5 * 0.4f64.exp();
        assert!((exact - 0.745912).abs() < 1e-6);
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let x = bvp(&src, &time, Method::Radau, shooting).unwrap();
            assert!(
                (x[xs[0]] - exact).abs() < 1e-8,
                "{shooting:?} x0 = {}",
                x[xs[0]]
            );
            for (k, tk) in time.iter().enumerate() {
                assert!((x[xs[k]] - exact * (-tk).exp()).abs() < 1e-8);
            }
            // GEKKO's collocation step (NODES = 2) gives our IMODE 4: the simultaneous solve of
            // the same square transcription.
            let lob = bvp(&src, &time, Method::Collocation(2), shooting).unwrap();
            let p = t.model.parameter_point().unwrap();
            let d = DiffModel::new(CompiledModel::new(t.model.clone()).unwrap());
            let opts = crate::ipm::SolveOptions {
                tol: 1e-12,
                ..crate::ipm::SolveOptions::default()
            };
            let x0 = t.model.initial_point().unwrap();
            let sim = crate::filter::solve(&d, Some(&x0), &p, &opts).unwrap();
            assert!(sim.status.is_success());
            for (k, &i) in xs.iter().enumerate() {
                assert!(
                    (lob[i] - sim.x[i]).abs() < 1e-8,
                    "{shooting:?} lobatto x_{k}"
                );
            }
            // Implicit Euler from x(0.4) = 0.5 backwards: x_0 = 0.5 · 1.2².
            assert!((lob[xs[0]] - 0.72).abs() < 1e-9);
        }
    }

    #[test]
    fn bvp_dof_mismatch_is_not_square() {
        // fix_final without free_initial: no unknown, one equation.
        let time = [0.0, 0.5, 1.0];
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let (dx, ex) = (b.deriv(x), b.var(x));
        let nx = b.neg(ex);
        b.equal(dx, nx, origin("x", None));
        b.pin(Pin::Fix {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(2),
            value: Some(1.0),
        });
        let src = b.finish();
        let t = transcribe(&src, &time, 2).unwrap();
        let dae = Dae::new(&src).unwrap();
        let lay = OcpLayout::new(&src, &t, &time, &dae.residual);
        let x0 = t.model.initial_point().unwrap();
        let p = t.model.parameter_point().unwrap();
        let d = DiffModel::new(CompiledModel::new(t.model).unwrap());
        let opts = IntegratorOptions::default();
        use crate::nlp::Nlp;
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let mut ocp = ShootingOcp::new_square(&d, &p, &x0, &dae, &lay, opts, shooting).unwrap();
            // Multiple shooting: s_1 is a column, the pinned s_2 is not; two continuity rows.
            let expect = if shooting == Shooting::Multiple {
                (1, 2)
            } else {
                (0, 1)
            };
            assert_eq!((ocp.n(), ocp.m()), expect, "{shooting:?}");
            assert!(solve_bvp(&mut ocp, &opts).is_err());
        }
    }

    #[test]
    fn bvp_singular_is_reported() {
        // x' = −x, y' = −y: freeing x(0) cannot move y(1).
        let time = [0.0, 0.5, 1.0];
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 1.0, None, None);
        for v in [x, y] {
            let (dv, ev) = (b.deriv(v), b.var(v));
            let n = b.neg(ev);
            b.equal(dv, n, origin("ode", None));
        }
        b.pin(Pin::Free {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(0),
        });
        b.pin(Pin::Fix {
            target: PinTarget::Variable(y),
            at: HorizonPoint::Grid(2),
            value: Some(0.1),
        });
        let src = b.finish();
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let e = bvp(&src, &time, Method::Radau, shooting).unwrap_err();
            assert!(
                e.message.contains("singular"),
                "{shooting:?}: {}",
                e.message
            );
        }
    }

    #[test]
    fn bvp_periodic_with_free_start() {
        // x' = −x + sin(2πt) on [0, 1], periodic with x(0) free: x(1) = e^{−1} x(0) + I with
        // I = ∫₀¹ e^{−(1−s)} sin(ωs) ds, so x(0) = I / (1 − e^{−1}).
        let time: Vec<f64> = (0..=8).map(|k| 0.125 * k as f64).collect();
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let tt = b.variable("tt", 0.0, None, None);
        let (dx, ex, dt) = (b.deriv(x), b.var(x), b.deriv(tt));
        let one = b.num(1.0);
        b.equal(dt, one, origin("clock", None));
        let w = b.num(2.0 * std::f64::consts::PI);
        let et = b.var(tt);
        let arg = b.mul(w, et);
        let s = b.call(gekko_rs_core::expr::Func::Sin, arg);
        let nx = b.neg(ex);
        let rhs = b.add(nx, s);
        b.equal(dx, rhs, origin("x", None));
        b.pin(Pin::Free {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(0),
        });
        b.pin(Pin::Equal {
            a: (PinTarget::Variable(x), HorizonPoint::Grid(8)),
            b: (PinTarget::Variable(x), HorizonPoint::Grid(0)),
            origin: origin("periodic", None),
        });
        let src = b.finish();
        // ∫₀¹ e^{−(1−s)} sin(ωs) ds = e^{−1}·[e^{s}(sin ωs − ω cos ωs)/(1 + ω²)]₀¹ = (−ω + ω e^{−1})/(1 + ω²).
        let om = 2.0 * std::f64::consts::PI;
        let integral = (-om + om * (-1.0f64).exp()) / (1.0 + om * om);
        let exact = integral / (1.0 - (-1.0f64).exp());
        let t = transcribe(&src, &time, 2).unwrap();
        let x0i = t.variables[0][0].index();
        for shooting in [Shooting::Single, Shooting::Multiple] {
            let xs = bvp(&src, &time, Method::Radau, shooting).unwrap();
            assert!(
                (xs[x0i] - exact).abs() < 1e-8,
                "{shooting:?} {} vs {exact}",
                xs[x0i]
            );
        }
    }

    /// `x' = f(x)` built from `f`, with x(0) = 1.
    fn scalar_ode(
        f: impl Fn(&mut ModelBuilder, gekko_rs_core::ExprId) -> gekko_rs_core::ExprId,
    ) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let (dx, ex) = (b.deriv(x), b.var(x));
        let rhs = f(&mut b, ex);
        b.equal(dx, rhs, origin("ode", None));
        b.finish()
    }

    #[test]
    fn multiple_shooting_reports_a_finite_time_blow_up() {
        // x' = x², x(0) = 1: x(t) = 1/(1 − t) is 2.5 at t = 0.6. The first Newton update moves the
        // start of interval 2 to 2.5, which blows up at t = 0.6 + 1/2.5 = 1.0 < 1.2, inside
        // that interval, so the integration (and with it the shooting) fails there.
        let m = scalar_ode(|b, x| b.mul(x, x));
        let dae = Dae::new(&m).unwrap();
        let time = [0.0, 0.6, 1.2, 1.8];
        let guess = vec![vec![1.0]; 4];
        let e = simulate_shooting(
            &dae,
            &time,
            &[1.0],
            &guess,
            &[],
            &[],
            &IntegratorOptions::default(),
            Shooting::Multiple,
        )
        .expect_err("x' = x^2 blows up inside the second interval");
        assert!(e.t >= 0.6 && e.t <= 1.2, "t = {}", e.t);
    }

    #[test]
    fn bvp_with_a_nearly_singular_newton_matrix_is_rejected() {
        // x' = 0, y' = −29 y on [0, 1]; x(0) and y(0) free, x(1) = 1, y(1) = 1e-12. The Newton
        // matrix is diag(1, e^{−29}) with e^{−29} = 2.5e-13, so its 1-norm condition number is
        // e^{29} = 3.9e12 > 1e12.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 1.0, None, None);
        let (dx, dy, ey) = (b.deriv(x), b.deriv(y), b.var(y));
        let zero = b.num(0.0);
        b.equal(dx, zero, origin("x", None));
        let k = b.num(-29.0);
        let rhs = b.mul(k, ey);
        b.equal(dy, rhs, origin("y", None));
        for v in [x, y] {
            b.pin(Pin::Free {
                target: PinTarget::Variable(v),
                at: HorizonPoint::Grid(0),
            });
        }
        b.pin(Pin::Fix {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(2),
            value: Some(1.0),
        });
        b.pin(Pin::Fix {
            target: PinTarget::Variable(y),
            at: HorizonPoint::Grid(2),
            value: Some(1e-12),
        });
        let e = bvp(
            &b.finish(),
            &[0.0, 0.5, 1.0],
            Method::Radau,
            Shooting::Single,
        )
        .expect_err("condition estimate above 1e12");
        assert!(e.message.contains("condition estimate"), "{}", e.message);
    }

    #[test]
    fn bvp_newton_is_damped_when_the_full_step_increases_the_residual() {
        // x' = −x³ on [0, 1], x(0) free (start 10), x(1) = 0.7. Exact flow
        // x(T) = x0 / sqrt(1 + 2 x0² T), so x0 = 0.7 / sqrt(1 − 2·0.49) = 0.7/0.1414 = 4.9497.
        // From x0 = 10 the Newton step overshoots (g' = 201^{-1.5} is tiny), the full step raises
        // the residual and is halved.
        let mut m = scalar_ode(|b, x| {
            let x2 = b.mul(x, x);
            let x3 = b.mul(x2, x);
            b.neg(x3)
        });
        let x = m.variables.iter().next().unwrap().0;
        m.variables[x].initial = gekko_rs_core::model::Values::Scalar(10.0);
        m.pins.push(Pin::Free {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(0),
        });
        m.pins.push(Pin::Fix {
            target: PinTarget::Variable(x),
            at: HorizonPoint::Grid(2),
            value: Some(0.7),
        });
        let time = [0.0, 0.5, 1.0];
        let t = transcribe(&m, &time, 2).unwrap();
        let x0 =
            bvp(&m, &time, Method::Radau, Shooting::Single).unwrap()[t.variables[0][0].index()];
        let exact = 0.7 / (1.0f64 - 2.0 * 0.49).sqrt();
        assert!((x0 - exact).abs() < 1e-6, "{x0} vs {exact}");
    }
}
