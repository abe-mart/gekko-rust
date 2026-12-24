//! The nonlinear control problem of a [`MicroProblem`] in full space (states, inputs, outputs and
//! moves are variables), solved by the filter method on the PC.

use super::Layout;
use crate::filter::solve_nlp;
use crate::nlp::Nlp;
use crate::SolveOptions;
use gekko_rs_core::codegen::MicroProblem;
use gekko_rs_core::diag::ModelError;
use gekko_rs_linalg::{DenseLu, DenseMatrix};

/// A solution of the control problem.
#[derive(Clone, Debug)]
pub(super) struct Plan {
    /// The free inputs, in the order of [`Layout::free`].
    pub z: Vec<f64>,
    /// States after each step.
    pub path: Vec<Vec<f64>>,
    /// Per step, the weights of `f` and `c` in the curvature of the Lagrangian: `h` times the
    /// costates, and the derivative of objective and multiplier terms by the outputs.
    pub curvature: Vec<(Vec<f64>, Vec<f64>)>,
}

impl Plan {
    /// This plan one step later, with the last row repeated. Where steps differ, the plan itself
    /// is the better guess.
    pub fn shifted(&self, layout: &Layout) -> Plan {
        let mut next = self.clone();
        if layout.shift {
            next.z.copy_within(layout.nu.., 0);
            let last = next.path.remove(0);
            next.path.push(self.path.last().unwrap_or(&last).clone());
        }
        next
    }
}

/// The inputs at every step for the free inputs `z`.
pub(super) fn inputs(s: &MicroProblem, z: &[f64]) -> Vec<Vec<f64>> {
    let mut u = vec![0.0; s.inputs.len()];
    let mut next = z.iter();
    s.move_allowed
        .iter()
        .map(|allowed| {
            for (u, _) in u.iter_mut().zip(allowed).filter(|(_, &a)| a) {
                *u = *next.next().expect("one value per free input");
            }
            u.clone()
        })
        .collect()
}

/// One implicit Euler step by Newton's method; `None` if it does not converge.
pub(super) fn euler(s: &MicroProblem, before: &[f64], u: &[f64], h: f64) -> Option<Vec<f64>> {
    let nx = before.len();
    let mut x = before.to_vec();
    let none = (vec![0.0; nx], vec![0.0; s.outputs.len()]);
    for _ in 0..50 {
        let m = s.evaluate(&x, u, &none.0, &none.1).ok()?;
        let mut a = DenseMatrix::zeros(nx);
        let mut step = vec![0.0; nx];
        for i in 0..nx {
            step[i] = before[i] - x[i] + h * m.f[i];
            for j in 0..nx {
                a.set(i, j, f64::from(i == j) - h * m.fx[i * nx + j]);
            }
        }
        DenseLu::factor(&a).ok()?.solve(&mut step).ok()?;
        let mut size = 0.0f64;
        for (x, d) in x.iter_mut().zip(&step) {
            *x += d;
            size = size.max(d.abs() / x.abs().max(1.0));
        }
        if !size.is_finite() {
            return None;
        }
        if size < 1e-9 {
            return Some(x);
        }
    }
    None
}

/// Plan from state `x`, last inputs `w` and set points `sp`; `None` if the solver finds no
/// solution. Tries the warm start first, then the last inputs held.
pub(super) fn plan(
    s: &MicroProblem,
    layout: &Layout,
    x: &[f64],
    w: &[f64],
    sp: &[f64],
    warm: Option<&Plan>,
) -> Result<Option<Plan>, ModelError> {
    if let Some(p) = warm {
        if let Some(p) = attempt(s, layout, x, w, sp, &p.z, &p.path)? {
            return Ok(Some(p));
        }
    }
    let z: Vec<f64> = layout.input.iter().map(|&j| w[j]).collect();
    let mut path: Vec<Vec<f64>> = Vec::new();
    let mut last = x.to_vec();
    for (u, &h) in inputs(s, &z).iter().zip(&s.h) {
        last = euler(s, &last, u, h).unwrap_or(last);
        path.push(last.clone());
    }
    if let Some(p) = attempt(s, layout, x, w, sp, &z, &path)? {
        return Ok(Some(p));
    }
    attempt(s, layout, x, w, sp, &z, &vec![x.to_vec(); s.h.len()])
}

fn attempt(
    s: &MicroProblem,
    layout: &Layout,
    x: &[f64],
    w: &[f64],
    sp: &[f64],
    z: &[f64],
    path: &[Vec<f64>],
) -> Result<Option<Plan>, ModelError> {
    // The start itself must be in the domain of the model; elsewhere the line search cares.
    let Ok(mut nlp) = PlanNlp::new(s, layout, x, w, sp) else {
        return Ok(None);
    };
    let Ok(start) = nlp.start(z, path) else {
        return Ok(None);
    };
    let opts = SolveOptions {
        tol: 1e-8,
        max_iter: 300,
        log: false,
        ..SolveOptions::default()
    };
    let r = solve_nlp(&mut nlp, &start, &opts)?;
    if !r.status.is_success() {
        return Ok(None);
    }
    let (nx, nz) = (s.states.len(), layout.z());
    let path: Vec<Vec<f64>> = r.z[nz..nz + s.h.len() * nx]
        .chunks(nx)
        .map(<[f64]>::to_vec)
        .collect();
    let us = inputs(s, &r.z[..nz]);
    let mut curvature = Vec::new();
    for (k, (x, u)) in path.iter().zip(&us).enumerate() {
        let nu: Vec<f64> = (0..nx)
            .map(|i| -s.h[k] * r.lambda[nlp.row_x(k) + i])
            .collect();
        let m = s.evaluate(x, u, &vec![0.0; nx], &vec![0.0; s.outputs.len()])?;
        let mut eta = nlp.output_gradient(k, &m.c);
        for (l, &i) in layout.limited.iter().enumerate() {
            eta[i] -= r.lambda[nlp.row_c(k) + l];
        }
        curvature.push((nu, eta));
    }
    Ok(Some(Plan {
        z: r.z[..nz].to_vec(),
        path,
        curvature,
    }))
}

/// Variables: free inputs, states per step, limited outputs per step, limited later moves.
pub(super) struct PlanNlp<'a> {
    s: &'a MicroProblem,
    layout: &'a Layout,
    x0: &'a [f64],
    w: &'a [f64],
    /// Set point or reference per step and controlled output.
    target: Vec<Vec<f64>>,
    /// Which free input holds at each step, per input.
    at: Vec<Vec<usize>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    jac: Vec<(usize, usize)>,
    hess: Vec<(usize, usize)>,
    scale: f64,
}

impl<'a> PlanNlp<'a> {
    pub fn new(
        s: &'a MicroProblem,
        layout: &'a Layout,
        x0: &'a [f64],
        w: &'a [f64],
        sp: &[f64],
    ) -> Result<Self, ModelError> {
        let (n, nx, nu, nz) = (s.h.len(), s.states.len(), s.inputs.len(), layout.z());
        let none = (vec![0.0; nx], vec![0.0; s.outputs.len()]);
        let now = s.evaluate(x0, w, &none.0, &none.1)?.c;
        let mut target = Vec::new();
        let mut distance = vec![1.0; sp.len()];
        for decay in &s.cv_decay {
            target.push(
                (0..sp.len())
                    .map(|i| {
                        distance[i] *= decay[i];
                        if s.cv_recenter[i] {
                            sp[i] + (now[i] - sp[i]) * distance[i]
                        } else {
                            sp[i]
                        }
                    })
                    .collect(),
            );
        }
        let mut at = Vec::new();
        let (mut held, mut next) = (vec![0; nu], 0..nz);
        for allowed in &s.move_allowed {
            for (h, _) in held.iter_mut().zip(allowed).filter(|(_, &a)| a) {
                *h = next.next().expect("one index per free input");
            }
            at.push(held.clone());
        }
        let mut lower: Vec<f64> = layout.input.iter().map(|&j| s.u_min[j]).collect();
        let mut upper: Vec<f64> = layout.input.iter().map(|&j| s.u_max[j]).collect();
        for j in 0..nu {
            let (down, up) = (w[j] - s.move_down[j], w[j] + s.move_up[j]);
            upper[j] = upper[j].min(up).max(down);
            lower[j] = lower[j].max(down).min(upper[j]);
        }
        lower.resize(nz + n * nx, f64::NEG_INFINITY);
        upper.resize(nz + n * nx, f64::INFINITY);
        for _ in 0..n {
            lower.extend(layout.limited.iter().map(|&i| s.c_min[i]));
            upper.extend(layout.limited.iter().map(|&i| s.c_max[i]));
        }
        if layout.moves {
            lower.extend(layout.down[nu..].iter().map(|v| -v));
            upper.extend(&layout.up[nu..]);
        }
        let mut nlp = Self {
            s,
            layout,
            x0,
            w,
            target,
            at,
            lower,
            upper,
            jac: Vec::new(),
            hess: Vec::new(),
            scale: 1.0,
        };
        nlp.structure();
        Ok(nlp)
    }

    fn col_x(&self, k: usize) -> usize {
        self.layout.z() + k * self.s.states.len()
    }
    fn col_c(&self, k: usize) -> usize {
        self.col_x(self.s.h.len()) + k * self.layout.limited.len()
    }
    fn row_x(&self, k: usize) -> usize {
        k * self.s.states.len()
    }
    fn row_c(&self, k: usize) -> usize {
        self.row_x(self.s.h.len()) + k * self.layout.limited.len()
    }

    fn structure(&mut self) {
        let (n, nx, nu) = (self.s.h.len(), self.s.states.len(), self.s.inputs.len());
        let (mut jac, mut hess) = (Vec::new(), Vec::new());
        for k in 0..n {
            for i in 0..nx {
                let row = self.row_x(k) + i;
                jac.extend((0..nx).map(|j| (row, self.col_x(k) + j)));
                jac.extend((0..nu).map(|j| (row, self.at[k][j])));
                if k > 0 {
                    jac.push((row, self.col_x(k - 1) + i));
                }
            }
            for l in 0..self.layout.limited.len() {
                let row = self.row_c(k) + l;
                jac.push((row, self.col_c(k) + l));
                jac.extend((0..nx).map(|j| (row, self.col_x(k) + j)));
                jac.extend((0..nu).map(|j| (row, self.at[k][j])));
            }
            // Columns of the inputs come before those of the states.
            for i in 0..nx {
                hess.extend((0..=i).map(|j| (self.col_x(k) + i, self.col_x(k) + j)));
                hess.extend((0..nu).map(|j| (self.col_x(k) + i, self.at[k][j])));
            }
            for i in 0..nu {
                hess.extend((0..=i).map(|j| {
                    let (a, b) = (self.at[k][i], self.at[k][j]);
                    (a.max(b), a.min(b))
                }));
            }
        }
        for i in 0..self.layout.z() {
            hess.push((i, i));
            if i >= nu {
                let b = self.layout.before[i];
                hess.extend([(b, b), (i, b)]);
            }
        }
        if self.layout.moves {
            let (row, col) = (self.row_c(n), self.col_c(n));
            for i in nu..self.layout.z() {
                jac.extend([
                    (row + i - nu, col + i - nu),
                    (row + i - nu, i),
                    (row + i - nu, self.layout.before[i]),
                ]);
            }
        }
        (self.jac, self.hess) = (jac, hess);
    }

    /// The starting point, with the scaling of the objective taken there.
    fn start(&mut self, z: &[f64], path: &[Vec<f64>]) -> Result<Vec<f64>, ModelError> {
        let mut v = z.to_vec();
        for x in path {
            v.extend(x);
        }
        let none = (vec![0.0; self.x0.len()], vec![0.0; self.s.outputs.len()]);
        for (x, u) in path.iter().zip(&inputs(self.s, z)) {
            let c = self.s.evaluate(x, u, &none.0, &none.1)?.c;
            v.extend(self.layout.limited.iter().map(|&i| c[i]));
        }
        if self.layout.moves {
            v.extend((self.layout.nu..z.len()).map(|i| z[i] - z[self.layout.before[i]]));
        }
        let mut g = vec![0.0; v.len()];
        self.gradient(&v, &mut g)?;
        let largest = g.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        self.scale = (100.0 / largest.max(1e-300)).min(1.0);
        Ok(v)
    }

    /// Derivative of the objective by the outputs at step `k`.
    fn output_gradient(&self, k: usize, c: &[f64]) -> Vec<f64> {
        let mut g = vec![0.0; c.len()];
        for (i, &t) in self.target[k].iter().enumerate() {
            g[i] = 2.0 * self.s.cv_weight[k][i] * (c[i] - t) + self.s.cv_cost[k][i];
        }
        g
    }

    /// Weight and size of the move of free input `i`, which acts at a step of its own.
    fn step_move(&self, z: &[f64], i: usize) -> (f64, f64) {
        let (k, j) = self.layout.free[i];
        let before = if i < self.layout.nu {
            self.w[j]
        } else {
            z[self.layout.before[i]]
        };
        (self.s.move_weight[k][j], z[i] - before)
    }

    fn value(&self, z: &[f64], mut grad: Option<&mut [f64]>) -> Result<f64, ModelError> {
        let (nx, nu) = (self.s.states.len(), self.s.inputs.len());
        let none = (vec![0.0; nx], vec![0.0; self.s.outputs.len()]);
        let mut sum = 0.0;
        if let Some(g) = grad.as_deref_mut() {
            g.fill(0.0);
        }
        for (k, u) in inputs(self.s, &z[..self.layout.z()]).iter().enumerate() {
            let x = &z[self.col_x(k)..][..nx];
            let m = self.s.evaluate(x, u, &none.0, &none.1)?;
            sum += m.l;
            for (i, &t) in self.target[k].iter().enumerate() {
                let e = m.c[i] - t;
                sum += self.s.cv_weight[k][i] * e * e + self.s.cv_cost[k][i] * m.c[i];
            }
            sum += (0..nu).map(|j| self.s.u_cost[j] * u[j]).sum::<f64>();
            if let Some(g) = grad.as_deref_mut() {
                let seeds = self.output_gradient(k, &m.c);
                let by = |jac: &[f64], width: usize, j: usize| -> f64 {
                    (0..seeds.len())
                        .map(|i| seeds[i] * jac[i * width + j])
                        .sum()
                };
                for j in 0..nx {
                    g[self.col_x(k) + j] += m.lx[j] + by(&m.cx, nx, j);
                }
                for j in 0..nu {
                    g[self.at[k][j]] += m.lu[j] + self.s.u_cost[j] + by(&m.cu, nu, j);
                }
            }
        }
        for i in 0..self.layout.z() {
            let (weight, d) = self.step_move(z, i);
            sum += weight * d * d;
            if let Some(g) = grad.as_deref_mut() {
                g[i] += 2.0 * weight * d;
                if i >= nu {
                    g[self.layout.before[i]] -= 2.0 * weight * d;
                }
            }
        }
        if let Some(g) = grad {
            g.iter_mut().for_each(|g| *g *= self.scale);
        }
        Ok(sum * self.scale)
    }
}

impl Nlp for PlanNlp<'_> {
    fn n(&self) -> usize {
        self.lower.len()
    }
    fn m(&self) -> usize {
        self.lower.len() - self.layout.z()
    }
    fn lower(&self) -> &[f64] {
        &self.lower
    }
    fn upper(&self) -> &[f64] {
        &self.upper
    }
    fn objective(&mut self, z: &[f64]) -> Result<f64, ModelError> {
        self.value(z, None)
    }
    fn gradient(&mut self, z: &[f64], grad: &mut [f64]) -> Result<f64, ModelError> {
        self.value(z, Some(grad))
    }
    fn constraints(&mut self, z: &[f64], g: &mut [f64]) -> Result<(), ModelError> {
        let mut vals = vec![0.0; self.jac.len()];
        self.jacobian(z, g, &mut vals)
    }
    fn jacobian_structure(&self) -> &[(usize, usize)] {
        &self.jac
    }
    fn jacobian(&mut self, z: &[f64], g: &mut [f64], vals: &mut [f64]) -> Result<(), ModelError> {
        let (n, nx, nu) = (self.s.h.len(), self.s.states.len(), self.s.inputs.len());
        let none = (vec![0.0; nx], vec![0.0; self.s.outputs.len()]);
        let mut out = vals.iter_mut();
        let mut put = |v: f64| *out.next().expect("as many values as in the structure") = v;
        for (k, u) in inputs(self.s, &z[..self.layout.z()]).iter().enumerate() {
            let x = &z[self.col_x(k)..][..nx];
            let before = if k == 0 {
                self.x0
            } else {
                &z[self.col_x(k - 1)..][..nx]
            };
            let h = self.s.h[k];
            let m = self.s.evaluate(x, u, &none.0, &none.1)?;
            for i in 0..nx {
                g[self.row_x(k) + i] = x[i] - before[i] - h * m.f[i];
                (0..nx).for_each(|j| put(f64::from(i == j) - h * m.fx[i * nx + j]));
                (0..nu).for_each(|j| put(-h * m.fu[i * nu + j]));
                if k > 0 {
                    put(-1.0);
                }
            }
            for (l, &i) in self.layout.limited.iter().enumerate() {
                g[self.row_c(k) + l] = z[self.col_c(k) + l] - m.c[i];
                put(1.0);
                (0..nx).for_each(|j| put(-m.cx[i * nx + j]));
                (0..nu).for_each(|j| put(-m.cu[i * nu + j]));
            }
        }
        if self.layout.moves {
            let (row, col) = (self.row_c(n), self.col_c(n));
            for i in nu..self.layout.z() {
                g[row + i - nu] = z[col + i - nu] - z[i] + z[self.layout.before[i]];
                [1.0, -1.0, 1.0].into_iter().for_each(&mut put);
            }
        }
        Ok(())
    }
    fn hessian_structure(&self) -> &[(usize, usize)] {
        &self.hess
    }
    fn hessian(
        &mut self,
        z: &[f64],
        sigma: f64,
        lambda: &[f64],
        vals: &mut [f64],
    ) -> Result<(), ModelError> {
        let (nx, nu, nc) = (
            self.s.states.len(),
            self.s.inputs.len(),
            self.s.outputs.len(),
        );
        let sigma = sigma * self.scale;
        let none = (vec![0.0; nx], vec![0.0; nc]);
        let mut out = vals.iter_mut();
        let mut put = |v: f64| *out.next().expect("as many values as in the structure") = v;
        for (k, u) in inputs(self.s, &z[..self.layout.z()]).iter().enumerate() {
            let x = &z[self.col_x(k)..][..nx];
            let c = self.s.evaluate(x, u, &none.0, &none.1)?.c;
            let by_f: Vec<f64> = (0..nx)
                .map(|i| -self.s.h[k] * lambda[self.row_x(k) + i])
                .collect();
            let mut by_c = self.output_gradient(k, &c);
            by_c.iter_mut().for_each(|v| *v *= sigma);
            for (l, &i) in self.layout.limited.iter().enumerate() {
                by_c[i] -= lambda[self.row_c(k) + l];
            }
            // The evaluator adds the user's objective with weight 1.
            let m = self.s.evaluate(x, u, &by_f, &by_c)?;
            let l = self.s.evaluate(x, u, &none.0, &none.1)?;
            let square = |a: &[f64], i: usize, wa: usize, b: &[f64], j: usize, wb: usize| -> f64 {
                self.s.cv_weight[k]
                    .iter()
                    .enumerate()
                    .map(|(c, w)| 2.0 * sigma * w * a[c * wa + i] * b[c * wb + j])
                    .sum()
            };
            let extra = sigma - 1.0;
            for i in 0..nx {
                for j in 0..=i {
                    let at = i * nx + j;
                    put(m.hxx[at] + extra * l.hxx[at] + square(&m.cx, i, nx, &m.cx, j, nx));
                }
                for j in 0..nu {
                    let at = i * nu + j;
                    put(m.hxu[at] + extra * l.hxu[at] + square(&m.cx, i, nx, &m.cu, j, nu));
                }
            }
            for i in 0..nu {
                for j in 0..=i {
                    let at = i * nu + j;
                    put(m.huu[at] + extra * l.huu[at] + square(&m.cu, i, nu, &m.cu, j, nu));
                }
            }
        }
        for i in 0..self.layout.z() {
            let weight = 2.0 * sigma * self.step_move(z, i).0;
            put(weight);
            if i >= nu {
                put(weight);
                put(-weight);
            }
        }
        Ok(())
    }
    fn objective_scale(&self) -> f64 {
        self.scale
    }
}
