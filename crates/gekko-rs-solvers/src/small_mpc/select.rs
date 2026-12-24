//! Chooses the operating points of the linear controller by running it against the nonlinear one.

use super::follow::difference;
use super::plan::{euler, plan, Plan};
use super::point::{add_scaled, dot, Point};
use super::{
    no_solution, write_header, Layout, Method, SmallMpcOptions, Tables, BUDGET_NONLINEAR, CURVATURE,
};
use gekko_rs_core::codegen::MicroProblem;
use gekko_rs_core::diag::ModelError;

/// Stop adding points when no first input is off by more than this, relative to its range.
const ENOUGH: f64 = 0.01;
const MAX_POINTS: usize = 12;
/// Corrections per cycle for RTI-NMPC to try.
const CORRECTIONS: [u8; 3] = [1, 3, 10];
/// Of how many states of the way through the set points it may store a correction, and how many.
const CANDIDATES: usize = 12;
const MAX_CORRECTORS: usize = 4;
/// States of that way at which the stability of the model is judged.
const JUDGED: usize = 120;

/// Cycles per set point of [`drive`].
pub(super) fn cycles(s: &MicroProblem) -> usize {
    s.h.len().max(20)
}

/// A situation the nonlinear controller met, and its answer.
pub(super) struct Met {
    pub x: Vec<f64>,
    pub w: Vec<f64>,
    pub sp: Vec<f64>,
    pub plan: Plan,
}

/// What the nonlinear controller does when it drives its own model from the initial values through
/// the set points: the inputs of every cycle, and the cycles it could solve.
pub(super) fn drive(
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
        nearest(self.points, &self.near, &self.now(sp))
    }

    /// The first inputs of the plan, and the largest violation in tolerances.
    pub fn solve(&mut self, sp: &[f64]) -> (Vec<f64>, f64) {
        let p = self.nearest(sp);
        let (l, m, nu) = (self.layout, self.layout.rows(), self.layout.nu);
        let (lo, hi) = limits(self.s, l, p, &self.w);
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
        let violation = ascend(p, &lo, &hi, self.max_sweeps, &mut v, &mut self.lam);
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
        carry(self.layout, &mut self.lam, violation);
        u
    }
}

/// The stored point for state, last inputs and set points `now`.
pub(super) fn nearest<'a>(points: &'a [Point], near: &[f64], now: &[f64]) -> &'a Point {
    let distance = |p: &Point| -> f64 {
        p.at()
            .iter()
            .zip(now)
            .zip(near)
            .map(|((a, b), n)| ((a - b) * n).powi(2))
            .sum()
    };
    let mut best = (&points[0], f64::INFINITY);
    for p in points {
        let d = distance(p);
        if d < best.1 {
            best = (p, d);
        }
    }
    best.0
}

/// Limits of the rows of a stored point when the inputs applied last are `w`.
pub(super) fn limits(s: &MicroProblem, l: &Layout, p: &Point, w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut lo, mut hi) = (p.lo.clone(), p.hi.clone());
    for j in 0..l.nu {
        let (down, up) = (w[j] - s.move_down[j], w[j] + s.move_up[j]);
        let high = s.u_max[j].min(up).max(down);
        let low = s.u_min[j].max(down).min(high);
        lo[j] = (low - l.offset[j]) / p.gain[j];
        hi[j] = (high - l.offset[j]) / p.gain[j];
    }
    (lo, hi)
}

/// Coordinate ascent on the dual, from rows `v` that include the effect of `lam`. Returns the
/// largest violation of a limit in tolerances.
pub(super) fn ascend(
    p: &Point,
    lo: &[f64],
    hi: &[f64],
    max_sweeps: u16,
    v: &mut [f64],
    lam: &mut [f64],
) -> f64 {
    let m = p.lo.len();
    for _ in 0..max_sweeps {
        let mut busy = false;
        for r in 0..m {
            let above = (lam[r] + v[r] - hi[r]).max(0.0);
            let new = if above > 0.0 {
                above
            } else {
                (lam[r] + v[r] - lo[r]).min(0.0)
            };
            let d = new - lam[r];
            if d != 0.0 {
                lam[r] = new;
                add_scaled(v, -d, &p.gram[r]);
                busy |= d.abs() > p.tol[r];
            }
        }
        if !busy {
            break;
        }
    }
    (0..m)
        .map(|r| (v[r] - hi[r]).max(lo[r] - v[r]) / p.tol[r])
        .fold(0.0, f64::max)
}

/// The multipliers the next cycle starts from.
pub(super) fn carry(l: &Layout, lam: &mut [f64], violation: f64) {
    if violation > 100.0 {
        lam.fill(0.0);
    }
    if !l.shift {
        return;
    }
    let (nz, ns) = (l.z(), l.limited.len());
    let moves = if l.moves { nz - l.nu } else { 0 };
    for (range, by) in [
        (0..nz, l.nu),
        (nz..nz + moves, l.nu),
        (nz + moves..l.limits(), ns),
    ] {
        if range.len() > by {
            lam.copy_within(range.start + by..range.end, range.start);
        }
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
    let cycles = cycles(s);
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
            None,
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

/// What [`choose_nonlinear`] chose.
pub(super) struct Chosen {
    pub points: Vec<Point>,
    pub corrections: u8,
    /// By which it was judged, and the part of it without wrong inputs.
    pub error: f64,
    /// See `error`.
    pub exact: f64,
    /// Size of the tables.
    pub bytes: usize,
    pub report: String,
}

/// Points, and corrections per cycle, for which RTI-NMPC does what the nonlinear controller does.
///
/// Each choice drives the model through the set points in [`super::follow`], and is judged by the
/// difference there plus the largest one with inputs of the wrong strength. Estimates of one
/// correction's error proved to be a poor guide: whether the loop works depends on the limits. The
/// best point comes first; others are added while they help and the tables stay within
/// [`BUDGET_NONLINEAR`] bytes.
pub(super) fn choose_nonlinear(
    s: &MicroProblem,
    layout: &Layout,
    (set_points, wanted, met): (&[Vec<f64>], &[Vec<f64>], &[Met]),
    least: f64,
    o: &SmallMpcOptions,
    size: impl Fn(&[Point]) -> Result<usize, ModelError>,
) -> Result<Chosen, ModelError> {
    let budget = if o.check_size {
        BUDGET_NONLINEAR
    } else {
        usize::MAX
    };
    let candidates: Vec<Point> = met
        .iter()
        .step_by(met.len().div_ceil(CANDIDATES))
        .filter_map(|m| Point::new(s, layout, &m.x, &m.w, &m.sp, &m.plan, least).ok())
        .collect();
    // The best addition to some points: its differences without and with wrong inputs, by whose sum
    // it is judged, and the points.
    let add = |kept: &[Point], n: u8| -> Result<(f64, f64, Vec<Point>), ModelError> {
        let mut best: Option<(f64, f64, Vec<Point>)> = None;
        for c in &candidates {
            let set = [kept, std::slice::from_ref(c)].concat();
            let (exact, worst) = difference(s, layout, &set, n, o, set_points, wanted)?;
            if !matches!(&best, Some((e, w, _)) if e + w <= exact + worst) {
                best = Some((exact, worst, set));
            }
        }
        best.ok_or_else(no_solution)
    };
    let given = o.iterations.map(|n| [n]);
    let counts = given.as_ref().map_or(&CORRECTIONS[..], |n| n);
    let mut corrections = counts[0];
    let (mut exact, mut worst, mut chosen) = add(&[], corrections)?;
    // More corrections, and more points, must be worth their time and flash.
    for &n in &counts[1..] {
        if exact <= ENOUGH {
            break;
        }
        let (e, w, set) = add(&[], n)?;
        if e + w < 0.8 * (exact + worst) {
            (exact, worst, chosen, corrections) = (e, w, set, n);
        }
    }
    while exact > ENOUGH && chosen.len() < MAX_CORRECTORS {
        let (e, w, set) = add(&chosen, corrections)?;
        if e + w >= 0.8 * (exact + worst) || size(&set)? > budget {
            break;
        }
        (exact, worst, chosen) = (e, w, set);
    }
    let report = format!(
        "{} stored correction(s), used up to {corrections} time(s) per cycle. In a simulated run \
         through the set points, the inputs differ from full NMPC by {:.1} % of their range on average",
        chosen.len(),
        100.0 * exact,
    );
    Ok(Chosen {
        bytes: size(&chosen)?,
        points: chosen,
        corrections,
        error: exact + worst,
        exact,
        report,
    })
}

/// A feedback to plan around, if the model is unstable enough for it to matter.
///
/// Over a long horizon an unstable model answers to the first inputs so much more than to the rest
/// that one stored inverse Hessian cannot correct both. In terms of changes on top of a stabilizing
/// feedback, all inputs matter about equally (Rossiter, Kouvaritakis & Rice, Automatica 34:65,
/// 1998). The feedback is the linear-quadratic one at the visited state that is the least stable.
pub(super) fn feedback(
    s: &MicroProblem,
    layout: &Layout,
    met: &[Met],
) -> Result<Option<Vec<Vec<f64>>>, ModelError> {
    use super::estimate::{inverse, product, settle, transpose, Rows};
    let (nx, nu, h) = (s.states.len(), s.inputs.len(), s.h[0]);
    let none = (vec![0.0; nx], vec![0.0; s.outputs.len()]);
    let mut worst: Option<(f64, Rows, Rows)> = None;
    let mut moved = vec![0.0f64; nx];
    for m in met.iter().step_by(met.len().div_ceil(JUDGED)) {
        let v = s.evaluate(&m.plan.path[0], &m.plan.z[..nu], &none.0, &none.1)?;
        let Ok(a) = super::point::step_inverse(&v, nx, h) else {
            continue;
        };
        let fu: Vec<Vec<f64>> = v.fu.chunks(nu).map(<[f64]>::to_vec).collect();
        let mut b = product(&a, &fu);
        b.iter_mut().flatten().for_each(|b| *b *= h);
        for (moved, b) in moved.iter_mut().zip(&b) {
            let by: f64 = b.iter().zip(&layout.width).map(|(b, w)| b.abs() * w).sum();
            *moved = moved.max(by);
        }
        // Growth over the horizon.
        let mut x = vec![1.0; nx];
        let mut growth = 0.0;
        for _ in 0..50 * nx {
            x = a.iter().map(|r| dot(r, &x)).collect();
            let size = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if size == 0.0 {
                break;
            }
            growth = size.ln();
            x.iter_mut().for_each(|v| *v /= size);
        }
        let growth = growth * s.h.iter().sum::<f64>() / h;
        if !matches!(&worst, Some((g, _, _)) if *g >= growth) {
            worst = Some((growth, a, b));
        }
    }
    let Some((growth, a, b)) = worst else {
        return Ok(None);
    };
    if growth < 1.0 || moved.contains(&0.0) {
        return Ok(None);
    }
    let gain = |p: &Vec<Vec<f64>>| -> Option<Vec<Vec<f64>>> {
        let bp = product(&transpose(&b), p);
        let mut r = product(&bp, &b);
        for (j, row) in r.iter_mut().enumerate() {
            row[j] += layout.width[j].powi(-2);
        }
        let mut k = product(&inverse(&r)?, &product(&bp, &a));
        k.iter_mut().flatten().for_each(|k| *k = -*k);
        Some(k)
    };
    let weight = |i: usize| 0.1 / moved[i].powi(2);
    let start = (0..nx)
        .map(|i| {
            (0..nx)
                .map(|j| if i == j { weight(i) } else { 0.0 })
                .collect()
        })
        .collect();
    let p = settle(start, |p| {
        let mut closed = product(&b, &gain(p)?);
        for (c, a) in closed.iter_mut().zip(&a) {
            c.iter_mut().zip(a).for_each(|(c, a)| *c += a);
        }
        let mut next = product(&transpose(&a), &product(p, &closed));
        for (i, row) in next.iter_mut().enumerate() {
            row[i] += weight(i);
        }
        Some(next)
    });
    Ok(p.and_then(|p| gain(&p)))
}
