//! Chooses the operating points of the linear controller by running it against the nonlinear one.

use super::plan::{euler, plan, Plan};
use super::point::Point;
use super::{no_solution, write_header, Layout, Method, SmallMpcOptions, Tables, CURVATURE};
use gekko_rs_core::codegen::MicroProblem;
use gekko_rs_core::diag::ModelError;

/// Stop adding points when no first input is off by more than this, relative to its range.
const ENOUGH: f64 = 0.01;
const MAX_POINTS: usize = 12;

/// A situation the nonlinear controller met, and its answer.
struct Met {
    x: Vec<f64>,
    w: Vec<f64>,
    sp: Vec<f64>,
    plan: Plan,
}

/// What the nonlinear controller does when it drives its own model from the initial values through
/// the set points: the inputs of every cycle, and the cycles it could solve.
fn drive(
    s: &MicroProblem,
    layout: &Layout,
    set_points: &[Vec<f64>],
    cycles: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Met>), ModelError> {
    let (mut x, mut w) = (s.x0.clone(), s.u0.clone());
    let (mut inputs, mut met) = (Vec::new(), Vec::new());
    let mut warm: Option<Plan> = None;
    for sp in set_points {
        for _ in 0..cycles {
            let found = plan(s, layout, &x, &w, sp, warm.as_ref())?;
            if let Some(p) = found {
                let next = (p.path[0].clone(), p.z[..layout.nu].to_vec());
                warm = Some(p.shifted(layout));
                met.push(Met {
                    x: std::mem::replace(&mut x, next.0),
                    w: std::mem::replace(&mut w, next.1),
                    sp: sp.clone(),
                    plan: p,
                });
            } else if met.is_empty() {
                return Err(no_solution());
            } else if let Some(next) = euler(s, &x, &w, s.h[0]) {
                x = next;
            }
            inputs.push(w.clone());
        }
    }
    Ok((inputs, met))
}

/// `small_mpc.h` with linear models, in double precision.
pub(super) struct Board<'a> {
    s: &'a MicroProblem,
    layout: &'a Layout,
    points: &'a [Point],
    max_sweeps: u16,
    near: Vec<f64>,
    x: Vec<f64>,
    w: Vec<f64>,
    bias: Vec<f64>,
    lam: Vec<f64>,
}

impl<'a> Board<'a> {
    pub fn new(
        s: &'a MicroProblem,
        layout: &'a Layout,
        points: &'a [Point],
        max_sweeps: u16,
    ) -> Self {
        let at: Vec<Vec<f64>> = points.iter().map(Point::at).collect();
        let near = (0..at[0].len())
            .map(|i| {
                let lo = at.iter().map(|a| a[i]).fold(f64::INFINITY, f64::min);
                let hi = at.iter().map(|a| a[i]).fold(f64::NEG_INFINITY, f64::max);
                if hi > lo {
                    1.0 / (hi - lo)
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            s,
            layout,
            points,
            max_sweeps,
            near,
            x: s.x0.clone(),
            w: s.u0.clone(),
            bias: vec![0.0; s.sp.len()],
            lam: vec![0.0; layout.rows()],
        }
    }

    fn reset(&mut self, x: &[f64], w: &[f64]) {
        self.x = x.to_vec();
        self.w = w.to_vec();
        self.bias.fill(0.0);
        self.lam.fill(0.0);
    }

    /// State, last inputs, set points minus bias.
    fn now(&self, sp: &[f64]) -> Vec<f64> {
        let r = sp.iter().zip(&self.bias).map(|(r, b)| r - b);
        self.x.iter().chain(&self.w).copied().chain(r).collect()
    }

    fn nearest(&self, sp: &[f64]) -> &'a Point {
        let now = self.now(sp);
        let distance = |p: &Point| -> f64 {
            let at = p.at();
            (0..at.len())
                .map(|i| ((now[i] - at[i]) * self.near[i]).powi(2))
                .sum()
        };
        let mut best = (&self.points[0], f64::INFINITY);
        for p in self.points {
            let d = distance(p);
            if d < best.1 {
                best = (p, d);
            }
        }
        best.0
    }

    /// The first inputs of the plan, and the largest violation in tolerances.
    pub fn solve(&mut self, sp: &[f64]) -> (Vec<f64>, f64) {
        let p = self.nearest(sp);
        let (l, m, nu) = (self.layout, self.layout.rows(), self.layout.nu);
        let (mut lo, mut hi) = (p.lo.clone(), p.hi.clone());
        for j in 0..nu {
            let (down, up) = (
                self.w[j] - self.s.move_down[j],
                self.w[j] + self.s.move_up[j],
            );
            let high = self.s.u_max[j].min(up).max(down);
            let low = self.s.u_min[j].max(down).min(high);
            lo[j] = (low - l.offset[j]) / p.gain[j];
            hi[j] = (high - l.offset[j]) / p.gain[j];
        }
        let from: Vec<f64> = self
            .now(sp)
            .iter()
            .zip(p.at())
            .map(|(a, b)| a - b)
            .collect();
        let mut v: Vec<f64> = (0..m)
            .map(|r| {
                let k: f64 = p.k[r].iter().zip(&from).map(|(k, d)| k * d).sum();
                let g: f64 = p.gram[r].iter().zip(&self.lam).map(|(g, l)| g * l).sum();
                p.v0[r] + k - g
            })
            .collect();
        for _ in 0..self.max_sweeps {
            let mut busy = false;
            for r in 0..m {
                let lam = self.lam[r];
                let above = (lam + v[r] - hi[r]).max(0.0);
                let new = if above > 0.0 {
                    above
                } else {
                    (lam + v[r] - lo[r]).min(0.0)
                };
                let d = new - lam;
                if d != 0.0 {
                    self.lam[r] = new;
                    v.iter_mut().zip(&p.gram[r]).for_each(|(v, g)| *v -= d * g);
                    busy |= d.abs() > p.tol[r];
                }
            }
            if !busy {
                break;
            }
        }
        let violation = (nu..m)
            .map(|r| (v[r] - hi[r]).max(lo[r] - v[r]) / p.tol[r])
            .fold(0.0, f64::max);
        let u = (0..nu)
            .map(|j| {
                let u = v[j].min(hi[j]).max(lo[j]) * p.gain[j] + l.offset[j];
                u.min(self.s.u_max[j]).max(self.s.u_min[j])
            })
            .collect();
        (u, violation)
    }

    /// One control cycle with the state `x` measured and outputs `y`.
    fn step(&mut self, sp: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
        self.x = x.to_vec();
        let p = self.nearest(sp);
        let (nx, at) = (self.x.len(), p.at());
        for i in (0..sp.len()).filter(|&i| self.s.cv_feedback[i]) {
            let by_x = (0..nx).map(|j| p.c[i][j] * (self.x[j] - at[j]));
            let by_w = (0..self.w.len()).map(|j| p.d[i][j] * (self.w[j] - at[nx + j]));
            self.bias[i] = y[i] - (p.y0[i] + by_x.sum::<f64>() + by_w.sum::<f64>());
        }
        let (u, violation) = self.solve(sp);
        self.w = u.clone();
        if violation > 100.0 {
            self.lam.fill(0.0);
        }
        if self.layout.shift {
            let (nu, nz, ns) = (self.layout.nu, self.layout.z(), self.layout.limited.len());
            let moves = if self.layout.moves { nz - nu } else { 0 };
            for (range, by) in [
                (0..nz, nu),
                (nz..nz + moves, nu),
                (nz + moves..self.lam.len(), ns),
            ] {
                if range.len() > by {
                    self.lam
                        .copy_within(range.start + by..range.end, range.start);
                }
            }
        }
        u
    }
}

/// Points for which the closed loop gives the inputs of the nonlinear controller.
///
/// Starts with the state that one ends in, then adds the state where the first inputs planned are
/// off the most, until none is off by more than [`ENOUGH`] or the tables fill `budget` bytes. The
/// set with the least mean difference in closed loop wins: the first inputs alone do not show a
/// loop that switching destabilizes.
pub(super) fn choose(
    s: &MicroProblem,
    layout: &Layout,
    set_points: &[Vec<f64>],
    max_sweeps: u16,
    budget: usize,
    report: &mut Vec<String>,
) -> Result<Vec<Point>, ModelError> {
    let cycles = s.h.len().max(20);
    let (wanted, met) = drive(s, layout, set_points, cycles)?;
    let off = |a: &[f64], b: &[f64]| -> f64 {
        (0..layout.nu)
            .map(|j| (a[j] - b[j]).abs() / layout.width[j])
            .fold(0.0, f64::max)
    };
    let point = |m: &Met| Point::new(s, layout, &m.x, &m.w, &m.sp, &m.plan, CURVATURE.0);
    let mut chosen = vec![point(met.last().ok_or_else(no_solution)?)?];
    let mut best: Option<(f64, Vec<Point>)> = None;
    let mut tried = vec![false; met.len()];
    loop {
        let mut t = Tables::default();
        write_header(
            s,
            layout,
            &chosen,
            &SmallMpcOptions::new(Method::Linear),
            &[],
            &mut t,
        )?;
        if best.is_some() && t.bytes > budget {
            break;
        }
        let mut b = Board::new(s, layout, &chosen, max_sweeps);
        let errors: Vec<f64> = met
            .iter()
            .map(|m| {
                b.reset(&m.x, &m.w);
                off(&b.solve(&m.sp).0, &m.plan.z)
            })
            .collect();
        b.reset(&s.x0, &s.u0);
        let difference = closed_loop(s, &mut b, set_points, cycles)?
            .iter()
            .zip(&wanted)
            .map(|(a, b)| off(a, b))
            .sum::<f64>()
            / wanted.len() as f64;
        let largest = errors.iter().fold(0.0f64, |a, &e| a.max(e));
        report.push(format!(
            "{} operating point(s): first inputs off by {:.2} % on average, {:.2} % at most; {:.2} % on average in closed loop",
            chosen.len(),
            100.0 * errors.iter().sum::<f64>() / errors.len() as f64,
            100.0 * largest,
            100.0 * difference,
        ));
        if !matches!(&best, Some((d, _)) if *d <= difference) {
            best = Some((difference, chosen.clone()));
        }
        if largest <= ENOUGH || chosen.len() == MAX_POINTS {
            break;
        }
        let worst = (0..met.len())
            .filter(|&i| !tried[i])
            .max_by(|&i, &j| errors[i].total_cmp(&errors[j]));
        let Some(worst) = worst else { break };
        tried[worst] = true;
        chosen.push(point(&met[worst])?);
    }
    Ok(best.expect("the first set is always judged").1)
}

/// Inputs per cycle with the nonlinear model as the plant and its state measured. A plant that
/// cannot be simulated any further stays where it is.
fn closed_loop(
    s: &MicroProblem,
    b: &mut Board<'_>,
    set_points: &[Vec<f64>],
    cycles: usize,
) -> Result<Vec<Vec<f64>>, ModelError> {
    let (mut x, mut w) = (s.x0.clone(), s.u0.clone());
    let none = (vec![0.0; x.len()], vec![0.0; s.outputs.len()]);
    let mut out = Vec::new();
    for sp in set_points {
        for _ in 0..cycles {
            let y = s.evaluate(&x, &w, &none.0, &none.1)?.c;
            w = b.step(sp, &x, &y);
            x = euler(s, &x, &w, s.h[0]).unwrap_or(x);
            out.push(w.clone());
        }
    }
    Ok(out)
}
