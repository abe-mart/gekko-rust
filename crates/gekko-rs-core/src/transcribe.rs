//! Simultaneous transcription of a dynamic model by orthogonal collocation on finite elements
//! (spec §9.2). Spec, assumptions and validation: `docs/numerical/collocation.md`.
//!
//! A dynamic [`Model`] (time derivatives as [`Node::Deriv`], values as [`Values::Trajectory`] or
//! scalars) and a time grid `t_0 < … < t_N` become one static [`Model`] that the steady-state
//! pipeline (compiler, derivatives, NLP solver) handles unchanged.
//!
//! The scheme is the one GEKKO/APMonitor document for `NODES = n` (contracts A-7; the GEKKO
//! example `hw_collocation.py` derives it): each interval `[t_{k-1}, t_k]` of length `h_k` holds
//! the Gauss–Lobatto points `τ_0 = 0 < τ_1 < … < τ_{n-1} = 1`. Every variable gets a copy at
//! `τ_1 … τ_{n-1}` (the last one is the grid point `t_k`), every differential variable also gets a
//! derivative copy there, and
//!
//! ```text
//! x(τ_j) − x(τ_0) = h_k Σ_l NC[j][l] ẋ(τ_l),   j, l = 1 … n−1
//! ```
//!
//! ties them together, where `x(τ_0)` is the value at the previous grid point. `NC` comes from the
//! degree-`n−1` polynomial through `x(τ_0)` whose derivative matches `ẋ` at `τ_1 … τ_{n−1}`.
//! `n = 2` is the implicit Euler method. The model equations hold at every `τ_j`, `j ≥ 1`; they
//! are not imposed at `t_0`, where every variable keeps its given value (differential states:
//! fixed initial condition, A-4; algebraic variables: A-15). A parameter is held: at the interior
//! nodes of interval `k` it keeps its value from `t_{k−1}`, and at the node `t_k` it takes its
//! value at `t_k` (A-15).
//!
//! References: L. T. Biegler, *Nonlinear Programming*, SIAM 2010, §10.2 (collocation on finite
//! elements); Gauss–Lobatto points: Abramowitz & Stegun 25.4.32.

use crate::builder::{origin, ModelBuilder};
use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::expr::Node;
use crate::ids::{ExprId, IntermediateId, ParameterId, VariableId};
use crate::model::{Model, Sense, Values, VariableKind};

/// Smallest and largest supported `NODES` (GEKKO's documented range).
pub const NODES_RANGE: (usize, usize) = (2, 6);

/// Gauss–Lobatto points on `[0, 1]` for `nodes` points, including both ends (closed forms, as
/// tabulated in GEKKO's `hw_collocation.py` and A&S 25.4.32).
pub fn lobatto_points(nodes: usize) -> Option<Vec<f64>> {
    let s = f64::sqrt;
    let inner: Vec<f64> = match nodes {
        2 => vec![],
        3 => vec![0.5],
        4 => vec![0.5 - s(5.0) / 10.0, 0.5 + s(5.0) / 10.0],
        5 => vec![0.5 - s(21.0) / 14.0, 0.5, 0.5 + s(21.0) / 14.0],
        6 => {
            let a = s((7.0 + 2.0 * s(7.0)) / 21.0) / 2.0;
            let b = s((7.0 - 2.0 * s(7.0)) / 21.0) / 2.0;
            vec![0.5 - a, 0.5 - b, 0.5 + b, 0.5 + a]
        }
        _ => return None,
    };
    let mut p = vec![0.0];
    p.extend(inner);
    p.push(1.0);
    Some(p)
}

/// The `(nodes−1) × (nodes−1)` collocation matrix `NC` on the unit interval: with
/// `x(τ) = x_0 + Σ_{k=1}^{n−1} a_k τ^k`, `x(τ_j) − x_0 = Σ_l NC[j][l] x'(τ_l)` for
/// `j, l = 1 … n−1`. Computed as `X D⁻¹` with `X_jk = τ_j^k`, `D_jk = k τ_j^{k−1}`.
#[allow(clippy::needless_range_loop)] // dense elimination on a ≤ 5×5 matrix reads clearer indexed
pub fn collocation_matrix(nodes: usize) -> Option<Vec<Vec<f64>>> {
    let tau = lobatto_points(nodes)?;
    let t = &tau[1..];
    let m = t.len();
    let x: Vec<Vec<f64>> = t
        .iter()
        .map(|&tj| (1..=m).map(|k| tj.powi(k as i32)).collect())
        .collect();
    let d: Vec<Vec<f64>> = t
        .iter()
        .map(|&tj| (1..=m).map(|k| k as f64 * tj.powi(k as i32 - 1)).collect())
        .collect();
    // NC = X D⁻¹  ⇔  Dᵀ NCᵀ = Xᵀ: solve column by column with Gaussian elimination.
    let mut nc = vec![vec![0.0; m]; m];
    for (j, xrow) in x.iter().enumerate() {
        // Row j of NC solves NC_j · D = X_j, i.e. Dᵀ NC_jᵀ = X_jᵀ.
        let mut a: Vec<Vec<f64>> = (0..m).map(|r| (0..m).map(|c| d[c][r]).collect()).collect();
        let mut b = xrow.clone();
        for col in 0..m {
            let piv = (col..m)
                .max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))
                .expect("non-empty");
            a.swap(col, piv);
            b.swap(col, piv);
            for r in col + 1..m {
                let f = a[r][col] / a[col][col];
                for c in col..m {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
        for col in (0..m).rev() {
            let s: f64 = (col + 1..m).map(|c| a[col][c] * nc[j][c]).sum();
            nc[j][col] = (b[col] - s) / a[col][col];
        }
    }
    Some(nc)
}

/// Where each original entity went in the transcribed model.
#[derive(Clone, Debug)]
pub struct Transcription {
    /// The static model.
    pub model: Model,
    /// For every original variable, its static variable at each grid point `t_0 … t_N`.
    pub variables: Vec<Vec<VariableId>>,
    /// For every original parameter, its static parameter at each grid point `t_0 … t_N`.
    pub parameters: Vec<Vec<ParameterId>>,
    /// For every original intermediate, its static intermediate at each grid point.
    pub intermediates: Vec<Vec<IntermediateId>>,
}

fn invalid(msg: impl Into<String>) -> ModelError {
    Diagnostic::new(ErrorKind::InvalidModel, msg).into()
}

fn value_at(v: &Values, k: usize, n_points: usize, what: &str) -> Result<f64, ModelError> {
    match v {
        Values::Scalar(x) => Ok(*x),
        Values::Trajectory(xs) if xs.len() == n_points => Ok(xs[k]),
        Values::Trajectory(xs) => Err(invalid(format!(
            "{what} has {} values but the time grid has {n_points} points",
            xs.len()
        ))),
    }
}

/// Substitution context: what `Var`, `Deriv` and `Param` leaves become at one node.
struct Leaves<'a> {
    var: &'a [VariableId],
    deriv: &'a [Option<VariableId>],
    param: &'a [ParameterId],
}

/// Rebuild every node of `src` marked in `keep` with the leaves of `ctx`.
fn map_nodes(
    src: &Model,
    keep: &[bool],
    ctx: &Leaves<'_>,
    b: &mut ModelBuilder,
) -> Result<Vec<Option<ExprId>>, ModelError> {
    let nodes = src.exprs.nodes();
    let mut out: Vec<Option<ExprId>> = vec![None; nodes.len()];
    let get = |out: &[Option<ExprId>], e: ExprId| out[e.index()].expect("child mapped first");
    for (i, node) in nodes.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        out[i] = Some(match *node {
            Node::Const(c) => b.num(c),
            Node::Var(v) => b.var(ctx.var[v.index()]),
            Node::Param(p) => b.param(ctx.param[p.index()]),
            Node::Deriv(v) => match ctx.deriv[v.index()] {
                Some(d) => b.var(d),
                None => {
                    return Err(invalid(format!(
                        "no derivative available for '{}'",
                        src.variables[v].name
                    )))
                }
            },
            Node::Unary(_, a) => {
                let a = get(&out, a);
                b.neg(a)
            }
            Node::Binary(op, x, y) => {
                let (x, y) = (get(&out, x), get(&out, y));
                b.binary(op, x, y)
            }
            Node::Call(f, a) => {
                let a = get(&out, a);
                b.call(f, a)
            }
        });
    }
    Ok(out)
}

/// Transcribe `src` on the grid `time` with `nodes` collocation points per interval.
pub fn transcribe(src: &Model, time: &[f64], nodes: usize) -> Result<Transcription, ModelError> {
    let nc = collocation_matrix(nodes).ok_or_else(|| {
        Diagnostic::new(
            ErrorKind::UnsupportedFeature,
            format!(
                "NODES={nodes} is outside the supported range {}..={}",
                NODES_RANGE.0, NODES_RANGE.1
            ),
        )
        .feature("option.nodes")
    })?;
    let np = time.len();
    if np < 2 {
        return Err(invalid(
            "a dynamic model needs a time grid with at least 2 points",
        ));
    }
    if time.iter().any(|t| !t.is_finite()) || time.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "the time grid must be finite and strictly increasing",
        ));
    }
    let m = nodes - 1; // nodes per interval after t_{k-1}
    let mut b = ModelBuilder::new();

    // ---- parameters: one copy per grid point ------------------------------------------------
    let mut params: Vec<Vec<ParameterId>> = Vec::new();
    for p in src.parameters.values() {
        let lo = p.lower.is_finite().then_some(p.lower);
        let hi = p.upper.is_finite().then_some(p.upper);
        let mut ids = Vec::with_capacity(np);
        for k in 0..np {
            let v = value_at(&p.values, k, np, &format!("parameter '{}'", p.name))?;
            ids.push(b.parameter(format!("{}[{k}]", p.name), v, lo, hi));
        }
        params.push(ids);
    }

    // ---- variables: t_0 copy (fixed), then (k, j) copies -------------------------------------
    // node_var[v][k][j]: k = 1..N (index k-1), j = 0..m-1 (τ_{j+1}).
    let nv = src.variables.len();
    let mut at_grid: Vec<Vec<VariableId>> = vec![Vec::with_capacity(np); nv];
    let mut node_var: Vec<Vec<Vec<VariableId>>> = vec![Vec::new(); nv];
    let mut node_der: Vec<Vec<Vec<Option<VariableId>>>> = vec![Vec::new(); nv];
    for (i, (_, v)) in src.variables.iter().enumerate() {
        let lo = v.lower.is_finite().then_some(v.lower);
        let hi = v.upper.is_finite().then_some(v.upper);
        let what = format!("variable '{}'", v.name);
        let v0 = value_at(&v.initial, 0, np, &what)?;
        at_grid[i].push(b.variable(format!("{}[0]", v.name), v0, Some(v0), Some(v0)));
        for k in 1..np {
            let h = time[k] - time[k - 1];
            let vk = value_at(&v.initial, k, np, &what)?;
            let vprev = value_at(&v.initial, k - 1, np, &what)?;
            let mut xs = Vec::with_capacity(m);
            let mut ds = Vec::with_capacity(m);
            for j in 0..m {
                let name = if j + 1 == m {
                    format!("{}[{k}]", v.name)
                } else {
                    format!("{}[{k}.{}]", v.name, j + 1)
                };
                xs.push(b.variable(name, vk, lo, hi));
                ds.push((v.kind == VariableKind::Differential).then(|| {
                    b.variable(
                        format!("${}[{k}.{}]", v.name, j + 1),
                        (vk - vprev) / h,
                        None,
                        None,
                    )
                }));
            }
            at_grid[i].push(xs[m - 1]);
            node_var[i].push(xs);
            node_der[i].push(ds);
        }
    }

    // ---- collocation equations ---------------------------------------------------------------
    for (i, (_, v)) in src.variables.iter().enumerate() {
        if v.kind != VariableKind::Differential {
            continue;
        }
        for k in 1..np {
            let h = time[k] - time[k - 1];
            let x0 = b.var(at_grid[i][k - 1]);
            for j in 0..m {
                let mut rhs = b.num(0.0);
                for (l, c) in nc[j].iter().enumerate() {
                    let d = node_der[i][k - 1][l].expect("differential");
                    let dv = b.var(d);
                    let coef = b.num(h * c);
                    let term = b.mul(coef, dv);
                    rhs = b.add(rhs, term);
                }
                let xj = b.var(node_var[i][k - 1][j]);
                let lhs = b.sub(xj, x0);
                b.equal(
                    lhs,
                    rhs,
                    origin(
                        format!("collocation {}[{k}.{}]", v.name, j + 1),
                        Some(&format!("NODES={nodes}")),
                    ),
                );
            }
        }
    }

    // ---- model equations, objectives and intermediates at each node --------------------------
    let roots: Vec<ExprId> = src
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(src.objectives.values().map(|o| o.expr))
        .chain(src.intermediates.values().map(|it| it.expr))
        .collect();
    let keep = src.exprs.reachable(&roots);
    let np_params = src.parameters.len();
    let mut inter: Vec<Vec<IntermediateId>> = vec![Vec::with_capacity(np); src.intermediates.len()];
    for k in 0..np {
        let js: Vec<usize> = if k == 0 { vec![0] } else { (0..m).collect() };
        for &j in &js {
            let var: Vec<VariableId> = (0..nv)
                .map(|i| {
                    if k == 0 {
                        at_grid[i][0]
                    } else {
                        node_var[i][k - 1][j]
                    }
                })
                .collect();
            // At t_0 a derivative (only reachable from intermediates) is taken at the first node.
            let deriv: Vec<Option<VariableId>> = (0..nv)
                .map(|i| {
                    node_der[i]
                        .first()
                        .and_then(|d| if k == 0 { d[0] } else { node_der[i][k - 1][j] })
                })
                .collect();
            // Zero-order hold (A-15, checked against APMonitor on exam_2015_2.py): inside interval
            // k a parameter keeps its value from t_{k-1}; the node at t_k takes the value at t_k.
            let kp = if k == 0 || j + 1 == m { k } else { k - 1 };
            let param: Vec<ParameterId> = (0..np_params).map(|p| params[p][kp]).collect();
            let mapped = map_nodes(
                src,
                &keep,
                &Leaves {
                    var: &var,
                    deriv: &deriv,
                    param: &param,
                },
                &mut b,
            )?;
            let at = |e: ExprId| mapped[e.index()].expect("reachable");
            let grid_point = k == 0 || j + 1 == m;
            let tag = if k == 0 || j + 1 == m {
                format!("[{k}]")
            } else {
                format!("[{k}.{}]", j + 1)
            };
            if k > 0 {
                for c in src.constraints.values() {
                    b.constrain(
                        at(c.expr),
                        c.lower,
                        c.upper,
                        origin(
                            format!("{} {tag}", c.origin.label),
                            c.origin.source.as_deref(),
                        ),
                    )?;
                }
                if grid_point {
                    // A-3: dynamic objectives are summed over the grid points t_1 … t_N.
                    for o in src.objectives.values() {
                        let sense: Sense = o.sense;
                        b.objective(
                            at(o.expr),
                            sense,
                            origin(
                                format!("{} {tag}", o.origin.label),
                                o.origin.source.as_deref(),
                            ),
                        );
                    }
                }
            }
            if grid_point {
                for (q, it) in src.intermediates.values().enumerate() {
                    inter[q].push(b.intermediate(format!("{}{tag}", it.name), at(it.expr)));
                }
            }
        }
    }
    Ok(Transcription {
        model: b.finish(),
        variables: at_grid,
        parameters: params,
        intermediates: inter,
    })
}

/// Reassemble trajectories from a static solution `x` (indexed like the transcribed model's
/// variables): one vector of length `N+1` per original variable.
pub fn trajectories(t: &Transcription, x: &[f64]) -> Vec<Vec<f64>> {
    t.variables
        .iter()
        .map(|ids| ids.iter().map(|v| x[v.index()]).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::CompiledModel;

    /// Legendre polynomial P_n and its derivative by the three-term recurrence.
    fn legendre_dp(n: usize, x: f64) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let (mut p0, mut p1) = (1.0, x);
        for k in 1..n {
            let p2 = ((2 * k + 1) as f64 * x * p1 - k as f64 * p0) / (k + 1) as f64;
            p0 = p1;
            p1 = p2;
        }
        // P'_n(x) = n (x P_n − P_{n−1}) / (x² − 1)
        n as f64 * (x * p1 - p0) / (x * x - 1.0)
    }

    #[test]
    fn lobatto_points_are_roots_of_legendre_derivative() {
        for n in 3..=6 {
            let p = lobatto_points(n).unwrap();
            assert_eq!(p.len(), n);
            for &t in &p[1..n - 1] {
                let r = legendre_dp(n - 1, 2.0 * t - 1.0);
                assert!(r.abs() < 1e-12, "n={n} t={t} P'={r}");
            }
        }
        assert!(lobatto_points(1).is_none() && lobatto_points(7).is_none());
    }

    #[test]
    fn collocation_matrix_matches_gekko_table() {
        // GEKKO's examples/hw_collocation.py, rounded to 3 significant digits there.
        let table: [(usize, &[&[f64]]); 5] = [
            (2, &[&[1.0]]),
            (3, &[&[0.75, -0.25], &[1.00, 0.00]]),
            (
                4,
                &[
                    &[0.436, -0.281, 0.121],
                    &[0.614, 0.064, 0.0461],
                    &[0.603, 0.230, 0.167],
                ],
            ),
            (
                5,
                &[
                    &[0.278, -0.202, 0.169, -0.071],
                    &[0.398, 0.069, 0.064, -0.031],
                    &[0.387, 0.234, 0.278, -0.071],
                    &[0.389, 0.222, 0.389, 0.000],
                ],
            ),
            (
                6,
                &[
                    &[0.191, -0.147, 0.139, -0.113, 0.047],
                    &[0.276, 0.059, 0.051, -0.050, 0.022],
                    &[0.267, 0.193, 0.252, -0.114, 0.045],
                    &[0.269, 0.178, 0.384, 0.032, 0.019],
                    &[0.269, 0.181, 0.374, 0.110, 0.067],
                ],
            ),
        ];
        for (n, rows) in table {
            let nc = collocation_matrix(n).unwrap();
            for (r, row) in rows.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    assert!(
                        (nc[r][c] - v).abs() <= 6e-4,
                        "n={n} [{r}][{c}] {} vs {v}",
                        nc[r][c]
                    );
                }
            }
        }
        // n = 2, 3 are exact rationals.
        assert_eq!(collocation_matrix(2).unwrap(), vec![vec![1.0]]);
        let nc3 = collocation_matrix(3).unwrap();
        assert!((nc3[0][0] - 0.75).abs() < 1e-15 && (nc3[0][1] + 0.25).abs() < 1e-15);
    }

    #[test]
    fn collocation_is_exact_for_polynomials() {
        // x(τ) = τ^k for k ≤ n−1: x(τ_j) − x(0) = Σ NC_jl · k τ_l^{k−1}.
        for n in 2..=6 {
            let tau = lobatto_points(n).unwrap();
            let nc = collocation_matrix(n).unwrap();
            for k in 1..n {
                for j in 0..n - 1 {
                    let lhs = tau[j + 1].powi(k as i32);
                    let rhs: f64 = (0..n - 1)
                        .map(|l| nc[j][l] * k as f64 * tau[l + 1].powi(k as i32 - 1))
                        .sum();
                    assert!((lhs - rhs).abs() < 1e-12, "n={n} k={k} j={j}");
                }
            }
        }
    }

    /// x' = −a x with a parameter, plus an algebraic y = 2x and an intermediate.
    fn decay() -> Model {
        let mut b = ModelBuilder::new();
        let a = b.parameter("a", 0.5, None, None);
        let x = b.variable("x", 2.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let dx = b.deriv(x);
        let pa = b.param(a);
        let xv = b.var(x);
        let rhs0 = b.mul(pa, xv);
        let rhs = b.neg(rhs0);
        b.equal(dx, rhs, origin("equation 1", None));
        let two = b.num(2.0);
        let yv = b.var(y);
        let tx = b.mul(two, xv);
        b.equal(yv, tx, origin("equation 2", None));
        b.intermediate("i", tx);
        b.finish()
    }

    #[test]
    fn implicit_euler_for_two_nodes() {
        let time = [0.0, 0.5, 1.5, 2.0];
        let t = transcribe(&decay(), &time, 2).unwrap();
        // Unknowns: x, y, ẋ at 3 grid points + fixed x[0], y[0].
        assert_eq!(t.model.variables.len(), 2 + 3 * 3);
        // Implicit Euler: x_k = x_{k-1} / (1 + a h).
        let mut x = vec![0.0; t.model.variables.len()];
        let mut xk = 2.0;
        x[t.variables[0][0].index()] = 2.0;
        x[t.variables[1][0].index()] = 0.0;
        for k in 1..time.len() {
            let h = time[k] - time[k - 1];
            let next = xk / (1.0 + 0.5 * h);
            x[t.variables[0][k].index()] = next;
            x[t.variables[1][k].index()] = 2.0 * next;
            // ẋ is the variable created right after x[k] (see transcribe)
            x[t.variables[0][k].index() + 1] = -0.5 * next;
            xk = next;
        }
        let c = CompiledModel::new(t.model.clone()).unwrap();
        let p = t.model.parameter_point().unwrap();
        let r = c.evaluate_constraints(&x, &p).unwrap();
        assert!(r.iter().all(|v| v.abs() < 1e-14), "{r:?}");
        let inter = c.evaluate_intermediates(&x, &p).unwrap();
        assert_eq!(inter.len(), time.len());
        assert!((inter[3] - 2.0 * xk).abs() < 1e-14);
        assert_eq!(trajectories(&t, &x)[0].len(), time.len());
    }

    #[test]
    fn rejects_bad_grids_and_nodes() {
        let m = decay();
        assert!(transcribe(&m, &[0.0], 2).is_err());
        assert!(transcribe(&m, &[0.0, 1.0, 1.0], 2).is_err());
        let e = transcribe(&m, &[0.0, 1.0], 7).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnsupportedFeature);
    }

    #[test]
    fn trajectory_values_must_match_grid() {
        let mut m = decay();
        let x = m.variables.iter().next().unwrap().0;
        m.variables[x].initial = Values::Trajectory(vec![1.0, 2.0]);
        assert!(transcribe(&m, &[0.0, 1.0, 2.0], 2).is_err());
        assert!(transcribe(&m, &[0.0, 1.0], 2).is_ok());
    }
}
