//! Real-time iteration NMPC of `small_mpc.h`, in double precision: to choose its tables by what
//! they do in closed loop.

use super::plan::{euler, Plan};
use super::point::{add_scaled, dot, linearized, Point};
use super::select::{ascend, carry, limits};
use super::{Layout, SmallMpcOptions};
use gekko_rs_core::codegen::MicroProblem;
use gekko_rs_core::diag::ModelError;

/// Corrections of the first plan; as `LMPC_FIRST_ITERATIONS`.
const FIRST: u8 = 5;

/// What the inputs do in the runs, relative to the model.
const STRENGTHS: [f64; 3] = [1.0, 0.9, 1.1];
/// Steps per cycle in the runs with other strengths: the plan takes one, the process has none.
const STAGES: u8 = 4;

struct Follower<'a> {
    s: &'a MicroProblem,
    layout: &'a Layout,
    points: &'a [Point],
    near: Vec<f64>,
    corrections: u8,
    max_sweeps: u16,
    /// Steps in which the plant takes one of the model.
    stages: u8,
    /// The plan of the last cycle, one step later.
    plan: Option<Plan>,
    /// The state for which its first inputs are meant.
    seen: Vec<f64>,
    lam: Vec<f64>,
}

impl Follower<'_> {
    /// The state one cycle later.
    fn plant(&self, x: &[f64], u: &[f64]) -> Option<Vec<f64>> {
        let h = self.s.h[0] / f64::from(self.stages);
        (0..self.stages).try_fold(x.to_vec(), |x, _| euler(self.s, &x, u, h))
    }

    /// Simulate `plan` from `x`, around the path it has if it is a plan for a similar state.
    fn simulate(&self, x: &[f64], plan: &mut Plan) -> Option<()> {
        let l = self.layout;
        let mut off = vec![0.0; x.len()];
        let mut before = x.to_vec();
        let mut free = 0..plan.z.len();
        let mut u = vec![0.0; l.nu];
        for k in 0..self.s.h.len() {
            for j in (0..l.nu).filter(|&j| self.s.move_allowed[k][j]) {
                let i = free.next()?;
                if let Some(f) = &l.feedback {
                    let z = plan.z[i] + dot(&f[j], &off);
                    plan.z[i] = z.max(self.s.u_min[j]).min(self.s.u_max[j]);
                }
                u[j] = plan.z[i];
            }
            let next = euler(self.s, &before, &u, self.s.h[k])?;
            off = next.iter().zip(&plan.path[k]).map(|(a, b)| a - b).collect();
            plan.path[k].clone_from(&next);
            before = next;
        }
        Some(())
    }

    /// The inputs of one cycle; `None` if the model cannot follow the plan.
    fn step(&mut self, x: &[f64], w: &[f64], sp: &[f64]) -> Result<Option<Vec<f64>>, ModelError> {
        let (l, nz) = (self.layout, self.layout.z());
        let now: Vec<f64> = [x, w, sp].concat();
        let p = super::select::nearest(self.points, &self.near, &now);
        let (lo, hi) = limits(self.s, l, p, w);
        let mut corrections = self.corrections;
        if let (Some(plan), Some(f), true) = (&mut self.plan, &l.feedback, l.shift) {
            let off: Vec<f64> = x.iter().zip(&self.seen).map(|(a, b)| a - b).collect();
            for (j, f) in f.iter().enumerate() {
                let z = plan.z[j] + dot(f, &off);
                plan.z[j] = z.max(self.s.u_min[j]).min(self.s.u_max[j]);
            }
        }
        let mut plan = self.plan.take().unwrap_or_else(|| {
            corrections = corrections.max(FIRST);
            self.lam.fill(0.0);
            Plan {
                z: p.z.clone(),
                path: p.path.clone(),
                curvature: Vec::new(),
            }
        });
        let mut violation = 0.0;
        for _ in 0..corrections {
            if self.simulate(x, &mut plan).is_none() {
                return Ok(None);
            }
            let (values, mut g) = linearized(self.s, l, x, w, sp, &plan)?;
            let step: Vec<f64> = p.inverse.iter().map(|b| dot(b, &g)).collect();
            let mut v: Vec<f64> = (0..l.rows())
                .map(|r| {
                    (values[r] - dot(&p.rows[r], &step) - l.offset[r]) / p.gain[r]
                        - dot(&p.gram[r], &self.lam)
                })
                .collect();
            violation = ascend(p, &lo, &hi, self.max_sweeps, &mut v, &mut self.lam);
            for (r, &m) in self.lam.iter().enumerate().filter(|(_, m)| **m != 0.0) {
                add_scaled(&mut g, m / p.gain[r], &p.rows[r]);
            }
            let mut change = 0.0f64;
            for i in 0..nz {
                let j = l.input[i];
                let (mut low, mut high) = (self.s.u_min[j], self.s.u_max[j]);
                if i < l.nu {
                    low = low.max(lo[i] * p.gain[i] + l.offset[i]);
                    high = high.min(hi[i] * p.gain[i] + l.offset[i]);
                }
                let z = (plan.z[i] - dot(&p.inverse[i], &g)).max(low).min(high);
                change = change.max((z - plan.z[i]).abs() / l.width[i]);
                plan.z[i] = z;
            }
            if change <= super::TOLERANCE {
                break;
            }
        }
        let u = plan.z[..l.nu].to_vec();
        carry(l, &mut self.lam, violation);
        self.seen.clone_from(&plan.path[0]);
        self.plan = Some(plan.shifted(l));
        Ok(Some(u))
    }
}

/// Mean difference of the inputs, relative to their range, from those of the nonlinear controller
/// (`wanted`) when each drives its own model through the set points.
pub(super) fn difference(
    s: &MicroProblem,
    layout: &Layout,
    points: &[Point],
    corrections: u8,
    o: &SmallMpcOptions,
    set_points: &[Vec<f64>],
    wanted: &[Vec<f64>],
) -> Result<(f64, f64), ModelError> {
    let at: Vec<Vec<f64>> = points.iter().map(Point::at).collect();
    let mut b = Follower {
        s,
        layout,
        points,
        near: super::estimate::closeness(at.iter().map(|p| &p[..])),
        corrections,
        max_sweeps: o.max_sweeps,
        stages: 1,
        plan: None,
        seen: Vec::new(),
        lam: vec![0.0; layout.rows()],
    };
    let mut exact = 0.0;
    let cycles = wanted.len() / set_points.len();
    let mut worst = 0.0f64;
    // The model itself, then inputs that do less and more than it says.
    for strength in STRENGTHS {
        b.plan = None;
        b.stages = if strength == 1.0 { 1 } else { STAGES };
        let (mut x, mut w) = (s.x0.clone(), s.u0.clone());
        let mut sum = 0.0;
        for (k, wanted) in wanted.iter().enumerate() {
            w = b.step(&x, &w, &set_points[k / cycles])?.unwrap_or(w);
            let real: Vec<f64> = (0..layout.nu)
                .map(|j| layout.offset[j] + strength * (w[j] - layout.offset[j]))
                .collect();
            x = b.plant(&x, &real).unwrap_or(x);
            sum += (0..layout.nu)
                .map(|j| (w[j] - wanted[j]).abs() / layout.width[j])
                .fold(0.0, f64::max);
        }
        let mean = sum / wanted.len() as f64;
        if strength == 1.0 {
            exact = mean;
        }
        worst = worst.max(mean);
    }
    Ok((exact, worst))
}
