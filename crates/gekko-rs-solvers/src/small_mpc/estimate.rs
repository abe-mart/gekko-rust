//! The state estimator of RTI-NMPC: a Kalman filter whose gains are computed here, at states
//! along the way through the set points, and blended on the board.
//!
//! The filter estimates the states and as many slowly changing unknowns as there are measured
//! outputs, so that a constant model error leaves no offset (Pannocchia & Rawlings, AIChE J.
//! 49:426, 2003; Simon, *Optimal State Estimation*, 2006, §7.3 for the steady-state gain). An
//! unknown is a parameter the user names, a constant added to the rate of a state, or one added to
//! an output (GEKKO's bias). The last cannot be told from a state that integrates, and predicts an
//! unstable model badly, so the choice among them is made by how well the outputs show them.

use super::point::{combine, dot, eigen, step_inverse};
use super::select::Met;
use super::{invalid, width};
use gekko_rs_core::codegen::MicroProblem;
use gekko_rs_core::diag::ModelError;

pub(super) type Rows = Vec<Vec<f64>>;

/// What the default sizes of noise and unknowns are relative to: how far the full range of the
/// inputs moves a quantity in one step.
const MODEL_NOISE: f64 = 0.02;
const RATE_CHANGE: f64 = 0.01;
const SENSOR_NOISE: f64 = 0.03;
/// Blended gains may make no estimate less accurate than this, relative to the best gains.
const ENOUGH: f64 = 1.1;
const MAX_SETS: usize = 4;

/// A slowly changing unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unknown {
    /// A model parameter.
    Parameter(usize),
    /// A constant added to the time derivative of a state.
    Rate(usize),
    /// A constant added to an output.
    Bias(usize),
}

/// Gains for a neighbourhood of a state.
pub(super) struct Gains {
    pub x: Vec<f64>,
    /// One row per state and unknown, one column per measured output.
    pub k: Rows,
}

pub(super) struct Estimator {
    /// Measured outputs.
    pub measured: Vec<usize>,
    pub unknowns: Vec<Unknown>,
    pub sets: Vec<Gains>,
}

/// The model linearized at a visited state, with the unknowns as states that stay as they are.
struct Linear {
    x: Vec<f64>,
    a: Rows,
    c: Rows,
}

pub(super) fn transpose(a: &Rows) -> Rows {
    (0..a[0].len())
        .map(|j| a.iter().map(|r| r[j]).collect())
        .collect()
}

pub(super) fn product(a: &Rows, b: &Rows) -> Rows {
    combine(&a.concat(), b.len(), b)
}

/// `a p aᵀ`.
pub(super) fn sandwich(a: &Rows, p: &Rows) -> Rows {
    product(&product(a, p), &transpose(a))
}

/// `s⁻¹` of a symmetric positive definite matrix.
pub(super) fn inverse(s: &Rows) -> Option<Rows> {
    let (e, v) = eigen(s);
    if e[0].is_nan() || e[0] <= 0.0 || !e[e.len() - 1].is_finite() {
        return None;
    }
    let scaled: Rows = v
        .iter()
        .zip(&e)
        .map(|(v, e)| v.iter().map(|v| v / e).collect())
        .collect();
    Some(product(&transpose(&v), &scaled))
}

/// Repeat `next` from `p` until it changes nothing; `None` if it never settles.
pub(super) fn settle(mut p: Rows, mut next: impl FnMut(&Rows) -> Option<Rows>) -> Option<Rows> {
    for _ in 0..20_000 {
        let q = next(&p)?;
        let mut change = 0.0f64;
        for i in 0..q.len() {
            if q[i][i].is_nan() || q[i][i] >= 1e12 {
                return None;
            }
            change = change.max((q[i][i] - p[i][i]).abs() / q[i][i].max(1e-30));
        }
        p = q;
        if change < 1e-9 {
            return Some(p);
        }
    }
    None
}

/// Squared sizes of model noise per step (states and unknowns) and of sensor noise.
struct Noise {
    q: Vec<f64>,
    r: Vec<f64>,
}

impl Linear {
    /// Covariance after a prediction from covariance `p`.
    fn predicted(&self, noise: &Noise, p: &Rows) -> Rows {
        let mut p = sandwich(&self.a, p);
        for (i, q) in noise.q.iter().enumerate() {
            p[i][i] += q;
        }
        p
    }

    /// The best gains for a covariance before the measurement.
    fn gain(&self, noise: &Noise, before: &Rows) -> Option<Rows> {
        let pc = product(before, &transpose(&self.c));
        let mut s = product(&self.c, &pc);
        for (i, r) in noise.r.iter().enumerate() {
            s[i][i] += r;
        }
        Some(product(&pc, &inverse(&s)?))
    }

    /// Covariance after a measurement with the gains `k` (Joseph's form).
    fn corrected(&self, noise: &Noise, k: &Rows, before: &Rows) -> Rows {
        let mut keep = product(k, &self.c);
        for (i, row) in keep.iter_mut().enumerate() {
            row.iter_mut().for_each(|v| *v = -*v);
            row[i] += 1.0;
        }
        let mut p = sandwich(&keep, before);
        for (i, a) in k.iter().enumerate() {
            for (j, b) in k.iter().enumerate() {
                p[i][j] += (0..noise.r.len())
                    .map(|m| a[m] * noise.r[m] * b[m])
                    .sum::<f64>();
            }
        }
        p
    }

    fn start(&self, noise: &Noise) -> Rows {
        let n = noise.q.len();
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { noise.q[i] } else { 0.0 })
                    .collect()
            })
            .collect()
    }

    /// The steady-state gains, and the variances they lead to.
    fn best(&self, noise: &Noise) -> Option<(Rows, Vec<f64>)> {
        let p = settle(self.start(noise), |p| {
            let before = self.predicted(noise, p);
            let k = self.gain(noise, &before)?;
            Some(self.corrected(noise, &k, &before))
        })?;
        let k = self.gain(noise, &self.predicted(noise, &p))?;
        Some((k, (0..p.len()).map(|i| p[i][i]).collect()))
    }

    /// The largest standard deviation with the gains `k`, relative to the best one.
    fn loss(&self, noise: &Noise, k: &Rows, best: &[f64]) -> f64 {
        let p = settle(self.start(noise), |p| {
            Some(self.corrected(noise, k, &self.predicted(noise, p)))
        });
        match p {
            Some(p) => (0..best.len())
                .map(|i| (p[i][i] / best[i].max(1e-30)).sqrt())
                .fold(0.0, f64::max),
            None => f64::INFINITY,
        }
    }
}

/// One over the range of every column of `at`; 0 where it does not vary.
pub(super) fn closeness<'a>(at: impl Iterator<Item = &'a [f64]> + Clone) -> Vec<f64> {
    let n = at.clone().next().map_or(0, <[f64]>::len);
    (0..n)
        .map(|i| {
            let (lo, hi) = at
                .clone()
                .fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v[i]), b.max(v[i])));
            if hi > lo {
                1.0 / (hi - lo)
            } else {
                0.0
            }
        })
        .collect()
}

/// What the board uses at `x`: the mean of all gains, weighted by the squared distance.
fn blend(sets: &[Gains], x: &[f64]) -> Rows {
    let near = closeness(sets.iter().map(|s| &s.x[..]));
    let weights: Vec<f64> = sets
        .iter()
        .map(|s| {
            let d: f64 = (0..x.len())
                .map(|i| ((x[i] - s.x[i]) * near[i]).powi(2))
                .sum();
            1.0 / (d + 1e-3)
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let mut k = vec![vec![0.0; sets[0].k[0].len()]; sets[0].k.len()];
    for (s, w) in sets.iter().zip(&weights) {
        for (to, from) in k.iter_mut().zip(&s.k) {
            to.iter_mut()
                .zip(from)
                .for_each(|(t, f)| *t += w / total * f);
        }
    }
    k
}

/// All ways to choose `k` of `items`.
fn choices(items: &[Unknown], k: usize) -> Vec<Vec<Unknown>> {
    if k == 0 {
        return vec![Vec::new()];
    }
    (0..items.len())
        .flat_map(|i| {
            choices(&items[i + 1..], k - 1)
                .into_iter()
                .map(move |mut c| {
                    c.insert(0, items[i]);
                    c
                })
        })
        .collect()
}

fn named(
    names: &[String],
    list: &[(String, f64)],
    what: &str,
) -> Result<Vec<(usize, f64)>, ModelError> {
    list.iter()
        .map(|(name, size)| {
            let i = names.iter().position(|n| n == name);
            match i {
                Some(i) if size.is_finite() && *size > 0.0 => Ok((i, *size)),
                Some(_) => Err(invalid(
                    format!("the size {size} given for {name} is not a positive number"),
                    "give a size in the units of the quantity",
                )),
                None => Err(invalid(
                    format!("{name:?} is not {what} of the controller"),
                    &format!("use one of: {}", names.join(", ")),
                )),
            }
        })
        .collect()
}

impl Estimator {
    /// `None`, with a note in `report`, if the outputs do not show enough of the state.
    pub fn new(
        s: &MicroProblem,
        met: &[Met],
        unknowns: &[(String, f64)],
        noise: &[(String, f64)],
        report: &mut Vec<String>,
    ) -> Result<Option<Self>, ModelError> {
        let (nx, nu, ny) = (s.states.len(), s.inputs.len(), s.sp.len());
        let measured: Vec<usize> = (0..ny).filter(|&i| s.cv_feedback[i]).collect();
        let nm = measured.len();
        let wanted = named(&s.parameters, unknowns, "a parameter")?;
        let given = named(&s.outputs[..ny], noise, "a controlled variable")?;
        if wanted.len() > nm {
            return Err(invalid(
                format!(
                    "{} unknowns cannot be told apart with {nm} measured outputs",
                    wanted.len()
                ),
                "choose at most as many unknowns as there are CVs with FSTATUS = 1",
            ));
        }
        if nm == 0 {
            return Ok(None);
        }

        // At most 40 of the visited states, linearized with every candidate unknown.
        let step = met.len().div_ceil(40);
        let mut candidates: Vec<Unknown> = wanted.iter().map(|w| Unknown::Parameter(w.0)).collect();
        candidates.extend((0..nx).map(Unknown::Rate));
        candidates.extend(measured.iter().map(|&i| Unknown::Bias(i)));
        let none = (vec![0.0; nx], vec![0.0; s.outputs.len()]);
        let mut visited = Vec::new();
        let mut moved = vec![0.0f64; nx];
        for m in met.iter().rev().step_by(step.max(1)) {
            let (x, u) = (&m.plan.path[0], &m.plan.z[..nu]);
            let v = s.evaluate(x, u, &none.0, &none.1)?;
            // The board's prediction: two stages of length γh (SDIRK2, see small_mpc.h). `a` is the
            // change of the next state by the state, `g` by a constant in its rate.
            let gamma = 1.0 - 0.5f64.sqrt();
            let on = 1.0 / gamma - 1.0;
            let Ok(stage) = step_inverse(&v, nx, gamma * s.h[0]) else {
                continue;
            };
            let twice = product(&stage, &stage);
            let add = |f: f64, by: f64| -> Rows {
                (0..nx)
                    .map(|i| {
                        (0..nx)
                            .map(|j| by * (f * stage[i][j] + on * twice[i][j]))
                            .collect()
                    })
                    .collect()
            };
            let (a, g) = (add(1.0 - on, 1.0), add(1.0, gamma * s.h[0]));
            for (i, moved) in moved.iter_mut().enumerate() {
                let by: f64 = (0..nu)
                    .map(|j| {
                        let b = (0..nx).map(|k| g[i][k] * v.fu[k * nu + j]).sum::<f64>();
                        b.abs() * width(s.u_min[j], s.u_max[j])
                    })
                    .sum();
                *moved = moved.max(by);
            }
            let mut effects = Vec::new();
            for &c in &candidates {
                effects.push(match c {
                    Unknown::Rate(i) => (g.iter().map(|r| r[i]).collect(), vec![0.0; nm]),
                    Unknown::Bias(i) => (
                        vec![0.0; nx],
                        measured.iter().map(|&k| f64::from(k == i)).collect(),
                    ),
                    Unknown::Parameter(i) => {
                        let at = |sign: f64| {
                            let mut p = s.p.clone();
                            let d = 1e-5 * p[i].abs().max(1e-3);
                            p[i] += sign * d;
                            s.evaluate_with(x, u, &p, &none.0, &none.1)
                                .map(|v| (v, 2.0 * d))
                        };
                        let ((hi, d), (lo, _)) = (at(1.0)?, at(-1.0)?);
                        let f: Vec<f64> = (0..nx).map(|k| (hi.f[k] - lo.f[k]) / d).collect();
                        let dx: Vec<f64> = g.iter().map(|r| dot(r, &f)).collect();
                        let dy = measured
                            .iter()
                            .map(|&k| (hi.c[k] - lo.c[k]) / d)
                            .collect::<Vec<f64>>();
                        (dx, dy)
                    }
                });
            }
            let c: Rows = measured
                .iter()
                .map(|&k| v.cx[k * nx..(k + 1) * nx].to_vec())
                .collect();
            visited.push((x.clone(), a, c, effects));
        }
        let undetectable = |report: &mut Vec<String>| {
            report.push(
                "no state estimator: the measured outputs do not show the whole state. Feedback only through an output bias; write measured states to x"
                    .into(),
            );
        };
        if visited.is_empty() {
            undetectable(report);
            return Ok(None);
        }
        // States that the inputs do not reach get the smallest size among the others.
        let least = moved
            .iter()
            .copied()
            .filter(|&v| v > 0.0)
            .fold(f64::INFINITY, f64::min);
        let least = if least.is_finite() { least } else { 1.0 };
        moved
            .iter_mut()
            .filter(|v| **v <= 0.0)
            .for_each(|v| *v = least);
        let shown: Vec<f64> = (0..nm)
            .map(|k| {
                let most = visited
                    .iter()
                    .map(|v| (0..nx).map(|i| v.2[k][i].abs() * moved[i]).sum::<f64>())
                    .fold(0.0, f64::max);
                if most > 0.0 {
                    most
                } else {
                    1.0
                }
            })
            .collect();
        let horizon: f64 = s.h.iter().sum();
        // Change per step.
        let change = |u: Unknown| match u {
            Unknown::Parameter(i) => {
                let size = wanted.iter().find(|w| w.0 == i).map_or(1.0, |w| w.1);
                size * (s.h[0] / horizon).sqrt()
            }
            Unknown::Rate(i) => RATE_CHANGE * moved[i] / s.h[0],
            Unknown::Bias(i) => {
                let k = measured.iter().position(|&m| m == i).unwrap_or(0);
                RATE_CHANGE * shown[k]
            }
        };
        let r: Vec<f64> = measured
            .iter()
            .zip(&shown)
            .map(|(i, size)| {
                given
                    .iter()
                    .find(|g| g.0 == *i)
                    .map_or(SENSOR_NOISE * size, |g| g.1)
                    .powi(2)
            })
            .collect();

        // The outputs show constant unknowns if [A − I, B; C, D] has full column rank: take the
        // set for which its smallest singular value, in units of the sizes above, is largest at the
        // worst of the visited states.
        let first = wanted.len();
        let rank = |set: &[Unknown]| -> f64 {
            visited
                .iter()
                .map(|(_, a, c, effects)| {
                    let mut rows: Rows = Vec::new();
                    let effect = |u: &Unknown| {
                        let at = candidates.iter().position(|c| c == u).unwrap_or(0);
                        (&effects[at], change(*u))
                    };
                    for i in 0..nx {
                        let mut row: Vec<f64> = (0..nx)
                            .map(|j| (a[i][j] - f64::from(i == j)) * moved[j] / moved[i])
                            .collect();
                        row.extend(set.iter().map(|u| {
                            let (e, size) = effect(u);
                            e.0[i] * size / RATE_CHANGE / moved[i]
                        }));
                        rows.push(row);
                    }
                    for k in 0..nm {
                        let mut row: Vec<f64> =
                            (0..nx).map(|j| c[k][j] * moved[j] / shown[k]).collect();
                        row.extend(set.iter().map(|u| {
                            let (e, size) = effect(u);
                            e.1[k] * size / RATE_CHANGE / shown[k]
                        }));
                        rows.push(row);
                    }
                    eigen(&product(&transpose(&rows), &rows)).0[0]
                        .max(0.0)
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let mut sets: Vec<(f64, Vec<Unknown>)> = choices(&candidates[first..], nm - first)
            .into_iter()
            .map(|c| [&candidates[..first], &c].concat())
            .map(|c| (rank(&c), c))
            .collect();
        sets.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (rank, chosen) in sets.into_iter().take(10) {
            if rank < 1e-6 {
                break;
            }
            let mut q: Vec<f64> = moved.iter().map(|m| (MODEL_NOISE * m).powi(2)).collect();
            q.extend(chosen.iter().map(|&u| change(u).powi(2)));
            let noise = Noise { q, r: r.clone() };
            let linear: Vec<Linear> = visited
                .iter()
                .map(|(x, a, c, effects)| {
                    let n = nx + nm;
                    let at: Vec<usize> = chosen
                        .iter()
                        .map(|u| candidates.iter().position(|c| c == u).unwrap_or(0))
                        .collect();
                    let row = |r: &[f64], e: &dyn Fn(usize) -> f64| -> Vec<f64> {
                        r.iter().copied().chain(at.iter().map(|&j| e(j))).collect()
                    };
                    let mut all: Rows = (0..nx).map(|i| row(&a[i], &|j| effects[j].0[i])).collect();
                    all.extend((nx..n).map(|i| (0..n).map(|j| f64::from(i == j)).collect()));
                    Linear {
                        x: x.clone(),
                        a: all,
                        c: (0..nm).map(|k| row(&c[k], &|j| effects[j].1[k])).collect(),
                    }
                })
                .collect();
            let best: Option<Vec<_>> = linear.iter().map(|l| l.best(&noise)).collect();
            let Some(best) = best else { continue };
            let gains = |i: usize| Gains {
                x: linear[i].x.clone(),
                k: best[i].0.clone(),
            };
            let mut sets = vec![gains(0)];
            loop {
                let losses: Vec<f64> = linear
                    .iter()
                    .zip(&best)
                    .map(|(l, b)| l.loss(&noise, &blend(&sets, &l.x), &b.1))
                    .collect();
                let worst = (0..losses.len())
                    .max_by(|&i, &j| losses[i].total_cmp(&losses[j]))
                    .unwrap_or(0);
                let done = losses[worst] <= ENOUGH || sets.len() == MAX_SETS;
                if done || sets.iter().any(|s| s.x == linear[worst].x) {
                    let what: Vec<String> = chosen
                        .iter()
                        .map(|u| match *u {
                            Unknown::Parameter(i) => s.parameters[i].clone(),
                            Unknown::Rate(i) => format!("a constant in d({})/dt", s.states[i]),
                            Unknown::Bias(i) => format!("a bias of {}", s.outputs[i]),
                        })
                        .collect();
                    report.push(format!(
                        "Estimated besides the states: {}; {} set(s) of gains, errors at most {:.0} % above the best",
                        what.join(", "),
                        sets.len(),
                        100.0 * (losses[worst] - 1.0),
                    ));
                    return Ok(Some(Self {
                        measured,
                        unknowns: chosen,
                        sets,
                    }));
                }
                sets.push(gains(worst));
            }
        }
        if first > 0 {
            return Err(invalid(
                "the measured outputs do not show the states and the unknowns to be tracked",
                "track fewer or other parameters, or measure more CVs (FSTATUS = 1)",
            ));
        }
        undetectable(report);
        Ok(None)
    }
}
