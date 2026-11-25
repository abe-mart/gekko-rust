//! Sequential initialization of a dynamic model (GEKKO `COLDSTART = 2`, docs/numerical/estimation.md
//! "Cold start").
//!
//! APMonitor documents `COLDSTART = 2` as turning the degrees of freedom off and solving the
//! problem as a sequence of smaller blocks (global.rst, COLDSTART). This module does the
//! time-ordered version of that: interval `[t_{k−1}, t_k]` is transcribed and solved alone, from
//! the values the previous interval ended with, and its node values become the starting point of
//! the full simultaneous solve. It only changes where the full solve starts, never the problem it
//! solves, so the answer is checked by the full solve's own convergence test.

use crate::ipm::{solve, SolveOptions};
use gekko_rs_autodiff::DiffModel;
use gekko_rs_core::compile::CompiledModel;
use gekko_rs_core::diag::ModelError;
use gekko_rs_core::model::{Model, ParameterRole, Values};
use gekko_rs_core::transcribe::transcribe;
use std::collections::HashMap;

/// Outcome of [`sequential_start`].
#[derive(Clone, Debug)]
pub struct SequentialStart {
    /// Starting point for the full transcription of `src` on `time` (all its variables).
    pub x0: Vec<f64>,
    /// Intervals solved before stopping (all of them when `failed_at` is `None`).
    pub intervals: usize,
    /// The interval `k` whose subproblem did not converge; later intervals keep their values.
    pub failed_at: Option<usize>,
}

fn at(v: &Values, k: usize) -> f64 {
    match v {
        Values::Scalar(x) => *x,
        Values::Trajectory(xs) => xs.get(k).or(xs.last()).copied().unwrap_or(0.0),
    }
}

/// The full transcription's name for a one-interval copy named `name`: the grid suffix `[1]`
/// or `[1.j]` becomes `[k]` or `[k.j]`.
fn rename(name: &str, k: usize) -> Option<String> {
    let open = name.rfind('[')?;
    let inner = name[open + 1..].strip_suffix(']')?;
    let rest = inner.strip_prefix('1')?;
    if !(rest.is_empty() || rest.starts_with('.')) {
        return None;
    }
    Some(format!("{}[{k}{rest}]", &name[..open]))
}

/// Solve `src` one interval at a time on `time` with `nodes` collocation points (decisions held at
/// their given values, objectives, set points and measurements left out) and return the starting
/// point for `full`, the transcription of `src` on the whole grid. Pins are not supported here:
/// with any, `Ok(None)` is returned and the full solve starts from its own initial values.
pub fn sequential_start(
    src: &Model,
    time: &[f64],
    nodes: usize,
    full: &Model,
    opts: &SolveOptions,
) -> Result<Option<SequentialStart>, ModelError> {
    if !src.pins.is_empty() || time.len() < 2 {
        return Ok(None);
    }
    let index: HashMap<&str, usize> = full
        .variables
        .values()
        .enumerate()
        .map(|(i, v)| (v.name.as_str(), i))
        .collect();
    let mut x0: Vec<f64> = full
        .initial_point()
        .expect("transcribed variables are scalar");
    // Current value of every original variable at the start of the next interval.
    let mut cur: Vec<f64> = src.variables.values().map(|v| at(&v.initial, 0)).collect();
    let mut sub = src.clone();
    sub.objectives = Default::default();
    sub.controls.clear();
    sub.estimates.clear();
    for k in 1..time.len() {
        for (i, (id, _)) in src.variables.iter().enumerate() {
            sub.variables[id].initial = Values::Trajectory(vec![cur[i], cur[i]]);
        }
        for (id, q) in src.parameters.iter() {
            let p = &mut sub.parameters[id];
            p.values = match q.role {
                ParameterRole::Decision(d)
                    if d.kind == gekko_rs_core::model::DecisionKind::Constant =>
                {
                    Values::Scalar(at(&q.values, 0))
                }
                _ => Values::Trajectory(vec![at(&q.values, k - 1), at(&q.values, k)]),
            };
            p.role = ParameterRole::Fixed;
        }
        let t = transcribe(&sub, &time[k - 1..=k], nodes)?;
        let d = DiffModel::new(CompiledModel::new(t.model.clone())?);
        let p0 = t.model.parameter_point().expect("scalar parameters");
        let report = solve(&d, &p0, opts)?;
        if !report.status.is_success() {
            return Ok(Some(SequentialStart {
                x0,
                intervals: k - 1,
                failed_at: Some(k),
            }));
        }
        for (j, v) in t.model.variables.values().enumerate() {
            if let Some(i) = rename(&v.name, k).and_then(|n| index.get(n.as_str()).copied()) {
                if full.variables.as_slice()[i].lower < full.variables.as_slice()[i].upper {
                    x0[i] = report.x[j];
                }
            }
        }
        for (i, ids) in t.variables.iter().enumerate() {
            cur[i] = report.x[ids[1].index()];
        }
    }
    Ok(Some(SequentialStart {
        x0,
        intervals: time.len() - 1,
        failed_at: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gekko_rs_core::builder::origin;
    use gekko_rs_core::ModelBuilder;

    #[test]
    fn renames_interval_copies() {
        assert_eq!(rename("x[1]", 4).as_deref(), Some("x[4]"));
        assert_eq!(rename("$x[1.2]", 3).as_deref(), Some("$x[3.2]"));
        assert_eq!(rename("x[0]", 3), None);
        assert_eq!(rename("x[12]", 3), None);
    }

    #[test]
    fn sequential_start_is_the_implicit_euler_solution() {
        // x' = −x, x(0) = 1, NODES = 2 (implicit Euler): x_k = x_{k−1} / (1 + h).
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let xe = b.var(x);
        let rhs = b.neg(xe);
        b.equal(dx, rhs, origin("ode", None));
        let src = b.finish();
        let time = [0.0, 0.5, 1.0, 2.0];
        let t = transcribe(&src, &time, 2).unwrap();
        let s = sequential_start(&src, &time, 2, &t.model, &SolveOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(s.failed_at, None);
        let mut xk = 1.0;
        for k in 1..time.len() {
            xk /= 1.0 + (time[k] - time[k - 1]);
            assert!((s.x0[t.variables[0][k].index()] - xk).abs() < 1e-8);
        }
    }
}
