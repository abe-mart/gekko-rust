//! Single and multiple shooting (docs/numerical/shooting.md §4–§5).
//!
//! Simulation (IMODE 7): single shooting integrates the horizon in one sweep. Multiple shooting
//! makes the differential states `s_k` at every grid point `t_k` unknowns, integrates every
//! interval from `s_{k−1}` on its own, and solves the continuity conditions
//! `r_k = s_k − Φ_k(s_{k−1}) = 0` by Newton's method with the interval sensitivities
//! `∂Φ_k/∂s_{k−1}` of [`crate::integrate`]. The Newton matrix is block lower bidiagonal with
//! identity diagonal blocks, so each Newton step is a forward substitution.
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
}
