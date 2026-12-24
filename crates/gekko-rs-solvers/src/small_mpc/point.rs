//! The quadratic program next to one plan.

use super::plan::{inputs, Plan};
use super::{Layout, TOLERANCE};
use gekko_rs_core::codegen::{MicroProblem, PointValues};
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_linalg::{DenseLu, DenseMatrix, LinalgError};

type Rows = Vec<Vec<f64>>;

/// The problem at a state `x`, last inputs `w` and set points `sp`, linearized along a plan.
#[derive(Clone, Debug)]
pub(super) struct Point {
    x: Vec<f64>,
    w: Vec<f64>,
    sp: Vec<f64>,
    /// Planned free inputs.
    pub z: Vec<f64>,
    /// States after each step of the plan.
    pub path: Rows,
    /// State after the first step of the plan.
    pub x1: Vec<f64>,
    /// First step: change of the state by the state and by the inputs.
    pub a: Rows,
    /// See `a`.
    pub bu: Rows,
    /// Controlled outputs before the first step, with derivatives.
    pub y0: Vec<f64>,
    /// See `y0`.
    pub c: Rows,
    /// See `y0`.
    pub d: Rows,
    /// How far one unit of a row's multiplier moves the row.
    pub gain: Vec<f64>,
    /// What multiplier `j` does to row `i`: unit diagonal, entries in [−1, 1].
    pub gram: Rows,
    /// The rows without limits: `v0 + k (x, w, sp − its value here)`.
    pub k: Rows,
    /// See `k`.
    pub v0: Vec<f64>,
    /// Limits of the rows.
    pub lo: Vec<f64>,
    /// See `lo`.
    pub hi: Vec<f64>,
    /// Tolerances of the rows.
    pub tol: Vec<f64>,
    /// The inverse curvature of the objective by the free inputs that the tables contain.
    pub inverse: Rows,
    /// The rows by the free variables. The first ones are the inputs: not the identity with a
    /// feedback.
    pub rows: Rows,
}

/// The program before its dual is taken. Every quantity is an affine function of
/// `v = (z, x, w, sp − bias, 1)`: changes from the values here, and one.
struct Condensed {
    /// The objective is `vᵀQv / 2`.
    q: Rows,
    rows: Rows,
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(super) fn add_scaled(to: &mut [f64], factor: f64, v: &[f64]) {
    if factor != 0.0 {
        to.iter_mut().zip(v).for_each(|(t, v)| *t += factor * v);
    }
}

/// `m r` for a matrix stored by rows, `width` wide, and a list of rows.
pub(super) fn combine(m: &[f64], width: usize, r: &[Vec<f64>]) -> Rows {
    m.chunks(width.max(1))
        .map(|c| {
            let mut out = vec![0.0; r[0].len()];
            c.iter()
                .zip(r)
                .for_each(|(&c, r)| add_scaled(&mut out, c, r));
            out
        })
        .collect()
}

fn numeric(e: LinalgError) -> ModelError {
    Diagnostic::new(
        ErrorKind::InvalidModel,
        format!("the model cannot be linearized along its plan: {e:?}"),
    )
    .remedy("use shorter time steps")
    .into()
}

/// Eigenvalues (ascending) and eigenvectors (rows) of a symmetric matrix, by cyclic Jacobi
/// rotations (Golub & Van Loan, *Matrix Computations*, §8.5).
pub(super) fn eigen(a: &Rows) -> (Vec<f64>, Rows) {
    let n = a.len();
    let mut a = a.clone();
    let mut v: Rows = (0..n)
        .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
        .collect();
    let size: f64 = a.iter().map(|r| dot(r, r)).sum();
    for _ in 0..60 {
        let off: f64 = (0..n).map(|i| dot(&a[i][..i], &a[i][..i])).sum();
        if off <= 1e-30 * size {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for r in a.iter_mut() {
                    let (x, y) = (r[p], r[q]);
                    r[p] = c * x - s * y;
                    r[q] = s * x + c * y;
                }
                let (low, high) = a.split_at_mut(q);
                rotate(&mut low[p], &mut high[0], c, s);
                let (low, high) = v.split_at_mut(q);
                rotate(&mut low[p], &mut high[0], c, s);
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    (
        order.iter().map(|&i| a[i][i]).collect(),
        order.iter().map(|&i| v[i].clone()).collect(),
    )
}

fn rotate(p: &mut [f64], q: &mut [f64], c: f64, s: f64) {
    for (x, y) in p.iter_mut().zip(q) {
        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
    }
}

/// `Σ f(eᵢ) vᵢ vᵢᵀ`.
fn from_eigen(e: &[f64], v: &Rows, f: impl Fn(f64) -> f64) -> Rows {
    let mut out = vec![vec![0.0; e.len()]; e.len()];
    for (&e, v) in e.iter().zip(v) {
        let f = f(e);
        for (row, &x) in out.iter_mut().zip(v) {
            add_scaled(row, f * x, v);
        }
    }
    out
}

impl Point {
    /// `least` bounds the curvature of the objective from below, relative to the largest one.
    pub fn new(
        s: &MicroProblem,
        layout: &Layout,
        x: &[f64],
        w: &[f64],
        sp: &[f64],
        plan: &Plan,
        least: f64,
    ) -> Result<Self, ModelError> {
        let (nx, nu, ny) = (s.states.len(), s.inputs.len(), s.sp.len());
        let none = (vec![0.0; nx], vec![0.0; s.outputs.len()]);
        let now = s.evaluate(x, w, &none.0, &none.1)?;
        let first = s.evaluate(&plan.path[0], &plan.z[..nu], &none.0, &none.1)?;
        let a = step_inverse(&first, nx, s.h[0]).map_err(numeric)?;
        let fu: Rows = first.fu.chunks(nu).map(<[f64]>::to_vec).collect();
        let mut bu = combine(&a.concat(), nx, &fu);
        bu.iter_mut().flatten().for_each(|v| *v *= s.h[0]);
        let part = |m: &[f64], width: usize| -> Rows {
            m.chunks(width).take(ny).map(<[f64]>::to_vec).collect()
        };
        let mut p = Self {
            x: x.to_vec(),
            w: w.to_vec(),
            sp: sp.to_vec(),
            z: plan.z.clone(),
            path: plan.path.clone(),
            x1: plan.path[0].clone(),
            a,
            bu,
            y0: now.c[..ny].to_vec(),
            c: part(&now.cx, nx),
            d: part(&now.cu, nu),
            gain: Vec::new(),
            gram: Vec::new(),
            k: Vec::new(),
            v0: Vec::new(),
            lo: Vec::new(),
            hi: Vec::new(),
            tol: Vec::new(),
            inverse: Vec::new(),
            rows: Vec::new(),
        };
        // The curvature of the model itself is used if the reduced Hessian stays positive
        // definite with it; if not, only the convex part of the objective's.
        let nz = layout.z();
        let hessian =
            |c: &Condensed| -> Rows { c.q[..nz].iter().map(|r| r[..nz].to_vec()).collect() };
        // Compared by the inputs' ranges: their units must not matter.
        let scaled = |h: &Rows| -> Rows {
            (0..nz)
                .map(|i| {
                    (0..nz)
                        .map(|j| h[i][j] * layout.width[i] * layout.width[j])
                        .collect()
                })
                .collect()
        };
        let convex = condense(s, layout, (w, sp), plan, &now, false)?;
        let exact = condense(s, layout, (w, sp), plan, &now, true)?;
        let (convex_e, convex_v) = eigen(&scaled(&hessian(&convex)));
        let (e, v) = eigen(&scaled(&hessian(&exact)));
        if e[0] > 1e-3 * convex_e[0] && e[0] > 1e-7 * e[nz - 1] {
            p.dual(layout, &exact, &e, &v, least)?;
        } else {
            p.dual(layout, &convex, &convex_e, &convex_v, least)?;
        }
        Ok(p)
    }

    /// State, last inputs and set points, in the order of the columns of `k`.
    pub fn at(&self) -> Vec<f64> {
        [&self.x[..], &self.w, &self.sp].concat()
    }

    /// The first inputs without any limits, as a linear function of [`Point::at`]: rows of
    /// factors, and constants.
    pub fn law(&self, layout: &Layout) -> (Rows, Vec<f64>) {
        let rows: Rows = (0..layout.nu)
            .map(|j| self.k[j].iter().map(|k| k * self.gain[j]).collect())
            .collect();
        let value = (0..layout.nu)
            .map(|j| self.v0[j] * self.gain[j] + layout.offset[j])
            .collect();
        (rows, value)
    }

    /// The tables of the dual, from the eigenvalues and eigenvectors of the reduced Hessian for
    /// inputs relative to their range.
    fn dual(
        &mut self,
        layout: &Layout,
        c: &Condensed,
        e: &[f64],
        v: &Rows,
        least: f64,
    ) -> Result<(), ModelError> {
        let nz = layout.z();
        let largest = e[nz - 1];
        if largest.is_nan() || largest <= 0.0 {
            return Err(Diagnostic::new(
                ErrorKind::InvalidModel,
                "the inputs have no effect on the objective of the linearized model",
            )
            .remedy("give a CV a set point, or the inputs a DCOST")
            .into());
        }
        // Directions the objective does not see get a little curvature: the inverse must exist.
        let mut inverse = from_eigen(e, v, |e| 1.0 / e.max(least * largest));
        for (i, row) in inverse.iter_mut().enumerate() {
            for (j, b) in row.iter_mut().enumerate() {
                *b *= layout.width[i] * layout.width[j];
            }
        }
        let effect: Rows = c
            .rows
            .iter()
            .map(|r| inverse.iter().map(|i| dot(i, &r[..nz])).collect())
            .collect();
        let gram = |i: usize, j: usize| dot(&effect[i], &c.rows[j][..nz]);
        self.rows = c.rows.iter().map(|r| r[..nz].to_vec()).collect();
        let m = c.rows.len();
        let gain: Vec<f64> = (0..m).map(|i| gram(i, i).max(0.0).sqrt()).collect();
        // A quantity the inputs hardly move, such as an output one step ahead, has no limit here.
        let inert: Vec<bool> = (0..m).map(|i| gain[i] < 1e-6 * layout.width[i]).collect();
        self.gain = (0..m)
            .map(|i| if inert[i] { 1.0 } else { gain[i] })
            .collect();
        self.gram = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        if inert[i] || inert[j] {
                            0.0
                        } else {
                            gram(i, j) / (gain[i] * gain[j])
                        }
                    })
                    .collect()
            })
            .collect();
        let columns = c.rows[0].len() - nz;
        for i in 0..m {
            let mut free = c.rows[i][nz..].to_vec();
            for (e, q) in effect[i].iter().zip(&c.q) {
                add_scaled(&mut free, -e, &q[nz..]);
            }
            let g = self.gain[i];
            let usable = f64::from(!inert[i]);
            let at = free.pop().expect("the constant column") - layout.offset[i];
            self.v0.push(usable * at / g);
            debug_assert_eq!(free.len(), columns - 1);
            self.k.push(free.iter().map(|v| usable * v / g).collect());
            let limit = |v: f64, none: f64| {
                if inert[i] || !v.is_finite() {
                    none
                } else {
                    (v - layout.offset[i]) / g
                }
            };
            self.lo.push(limit(layout.lower[i], f64::NEG_INFINITY));
            self.hi.push(limit(layout.upper[i], f64::INFINITY));
            self.tol.push(TOLERANCE * layout.width[i] / g);
        }
        self.inverse = inverse;
        Ok(())
    }
}

/// Values of the rows for a plan and the path it takes from `x`, and the gradient of the objective
/// by the free variables.
pub(super) fn linearized(
    s: &MicroProblem,
    layout: &Layout,
    x: &[f64],
    w: &[f64],
    sp: &[f64],
    plan: &Plan,
) -> Result<(Vec<f64>, Vec<f64>), ModelError> {
    let none = (vec![0.0; x.len()], vec![0.0; s.outputs.len()]);
    let now = s.evaluate(x, w, &none.0, &none.1)?;
    let mut c = condense(s, layout, (w, sp), plan, &now, false)?;
    let mut g = c.q.pop().expect("a row for the constant");
    g.truncate(layout.z());
    let values = c.rows.iter().map(|r| r[r.len() - 1]).collect();
    Ok((values, g))
}

/// Eliminate the states.
fn condense(
    s: &MicroProblem,
    layout: &Layout,
    (w, sp): (&[f64], &[f64]),
    plan: &Plan,
    now: &PointValues,
    exact: bool,
) -> Result<Condensed, ModelError> {
    let (nx, nu, ny, nz) = (s.states.len(), s.inputs.len(), s.sp.len(), layout.z());
    let size = nz + nx + nu + ny + 1;
    let one = size - 1;
    let unit = |i: usize| -> Vec<f64> { (0..size).map(|j| f64::from(i == j)).collect() };
    // Added symmetrically: `weight row²`, and `weight row`.
    fn square(q: &mut Rows, weight: f64, row: &[f64]) {
        for (q, &r) in q.iter_mut().zip(row) {
            add_scaled(q, 2.0 * weight * r, row);
        }
    }
    fn linear(q: &mut Rows, weight: f64, row: &[f64]) {
        let one = row.len() - 1;
        add_scaled(&mut q[one], weight, row);
        q.iter_mut()
            .zip(row)
            .for_each(|(q, r)| q[one] += weight * r);
    }
    let mut q = vec![vec![0.0; size]; size];
    let none = (vec![0.0; nx], vec![0.0; s.outputs.len()]);

    // Before the first step: changes of the state and the inputs, and the values themselves.
    let mut dx: Rows = (0..nx).map(|i| unit(nz + i)).collect();
    let mut du: Rows = (0..nu).map(|j| unit(nz + nx + j)).collect();
    let affine = |m: &PointValues, dx: &Rows, du: &Rows, i: usize| -> Vec<f64> {
        let mut y = vec![0.0; size];
        (0..nx).for_each(|j| add_scaled(&mut y, m.cx[i * nx + j], &dx[j]));
        (0..nu).for_each(|j| add_scaled(&mut y, m.cu[i * nu + j], &du[j]));
        y[one] += m.c[i];
        y
    };
    let with = |mut row: Vec<f64>, constant: f64| -> Vec<f64> {
        row[one] += constant;
        row
    };
    let start: Rows = (0..ny).map(|i| affine(now, &dx, &du, i)).collect();
    let r: Rows = (0..ny)
        .map(|i| with(unit(nz + nx + nu + i), sp[i]))
        .collect();
    let mut before: Rows = (0..nu).map(|j| with(du[j].clone(), w[j])).collect();
    let mut distance = vec![1.0; ny];
    let mut outputs = Vec::new();
    let mut moves = Vec::new();
    let mut next = 0..nz;
    for (k, u_plan) in inputs(s, &plan.z).iter().enumerate() {
        for (j, du) in du.iter_mut().enumerate() {
            if !s.move_allowed[k][j] {
                continue;
            }
            *du = unit(next.next().expect("one index per free input"));
            // The free variable is what the feedback adds to; the state before the first step
            // is given.
            if let (Some(f), true) = (&layout.feedback, k > 0) {
                (0..nx).for_each(|i| add_scaled(du, f[j][i], &dx[i]));
            }
            moves.push(du.clone());
        }
        let weights = if exact { &plan.curvature[k] } else { &none };
        let m = s.evaluate(&plan.path[k], u_plan, &weights.0, &weights.1)?;
        let inverse = step_inverse(&m, nx, s.h[k]).map_err(numeric)?;
        let mut moved = combine(&m.fu, nu, &du);
        for (m, x) in moved.iter_mut().zip(&dx) {
            m.iter_mut().zip(x).for_each(|(m, x)| *m = x + s.h[k] * *m);
        }
        dx = combine(&inverse.concat(), nx, &moved);
        let u: Rows = (0..nu).map(|j| with(du[j].clone(), u_plan[j])).collect();
        for i in 0..ny {
            let y = affine(&m, &dx, &du, i);
            distance[i] *= s.cv_decay[k][i];
            let mut e = y.clone();
            add_scaled(&mut e, -1.0, &r[i]);
            if s.cv_recenter[i] {
                add_scaled(&mut e, -distance[i], &start[i]);
                add_scaled(&mut e, distance[i], &r[i]);
            }
            square(&mut q, s.cv_weight[k][i], &e);
            linear(&mut q, s.cv_cost[k][i], &y);
        }
        for j in 0..nu {
            let mut step = u[j].clone();
            add_scaled(&mut step, -1.0, &before[j]);
            square(&mut q, s.move_weight[k][j], &step);
            linear(&mut q, s.u_cost[j], &u[j]);
        }
        let both: Rows = dx.iter().chain(&du).cloned().collect();
        let mut second: Rows = (0..nx + nu)
            .map(|i| {
                (0..nx + nu)
                    .map(|j| match (i < nx, j < nx) {
                        (true, true) => (m.hxx[i * nx + j] + m.hxx[j * nx + i]) / 2.0,
                        (true, false) => m.hxu[i * nu + j - nx],
                        (false, true) => m.hxu[j * nu + i - nx],
                        (false, false) => {
                            let (i, j) = (i - nx, j - nx);
                            (m.huu[i * nu + j] + m.huu[j * nu + i]) / 2.0
                        }
                    })
                    .collect()
            })
            .collect();
        if !exact {
            let (e, v) = eigen(&second);
            second = from_eigen(&e, &v, |e| e.max(0.0));
        }
        for (row, curved) in both.iter().zip(combine(&second.concat(), nx + nu, &both)) {
            for (q, &r) in q.iter_mut().zip(row) {
                add_scaled(q, r, &curved);
            }
        }
        for (&g, row) in m.lx.iter().chain(&m.lu).zip(&both) {
            linear(&mut q, g, row);
        }
        outputs.extend(layout.limited.iter().map(|&i| affine(&m, &dx, &du, i)));
        before = u;
    }
    let mut rows: Rows = moves
        .into_iter()
        .zip(&plan.z)
        .map(|(row, &z)| with(row, z))
        .collect();
    if layout.moves {
        for i in nu..nz {
            let mut step = rows[i].clone();
            add_scaled(&mut step, -1.0, &rows[layout.before[i]]);
            rows.push(step);
        }
    }
    rows.extend(outputs);
    if layout.feedback.is_some() {
        rows.extend((0..nz).map(|i| with(unit(i), plan.z[i])));
    }
    Ok(Condensed { q, rows })
}

/// `(I − h fx)⁻¹`, by rows.
pub(super) fn step_inverse(m: &PointValues, nx: usize, h: f64) -> Result<Rows, LinalgError> {
    let mut a = DenseMatrix::zeros(nx);
    for i in 0..nx {
        for j in 0..nx {
            a.set(i, j, f64::from(i == j) - h * m.fx[i * nx + j]);
        }
    }
    let lu = DenseLu::factor(&a)?;
    // Rows of the inverse solve the transposed system.
    (0..nx)
        .map(|i| {
            let mut e: Vec<f64> = (0..nx).map(|j| f64::from(i == j)).collect();
            lu.solve_transpose(&mut e)?;
            Ok(e)
        })
        .collect()
}
