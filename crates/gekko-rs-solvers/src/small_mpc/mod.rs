//! Generates C controllers for chips too small for `gekko-rs-micro`, such as the Arduino Uno R3
//! (8 bits, 32 KB flash, 2 KB RAM): docs/numerical/small-mpc-uno-r3.md.
//!
//! The nonlinear problem ([`MicroProblem`]) is solved on the PC at one or more operating points
//! and linearized along the plan found. Eliminating the states leaves a quadratic program in the
//! free inputs, of which the tables hold the dual: how the multiplier of one limit moves every
//! limited quantity. The board then restores the limits by coordinate ascent (Hildreth 1957) in
//! integer arithmetic. `small_mpc.h` explains the two kinds of controller and the number format;
//! the generated header contains it, so that it needs nothing else.

mod estimate;
mod follow;
mod plan;
mod point;
mod select;

use estimate::{Estimator, Unknown};
use gekko_rs_core::codegen::MicroProblem;
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use point::Point;
use std::fmt::Write;

/// The board code, included in every generated header.
const RUNTIME: &str = include_str!("small_mpc.h");
/// Flash of an Uno R3 after its boot loader, in bytes.
pub const FLASH: usize = 32256;
/// RAM of an Uno R3, in bytes.
pub const RAM: usize = 2048;
/// Code besides the tables, and stack, below what any measured controller needs
/// (docs/numerical/small-mpc-uno-r3.md): `(linear, RTI-NMPC)`.
const CODE: (usize, usize) = (6000, 14000);
const STACK: (usize, usize) = (180, 330);
/// Flash for tables when the generator chooses the operating points.
const BUDGET: usize = 22000;
/// The same for RTI-NMPC. A single point may take more.
const BUDGET_NONLINEAR: usize = 11000;
/// Above this, a plan around a feedback must be needed.
const BUDGET_FEEDBACK: usize = 15000;
/// Tolerance on every limited quantity, relative to its range.
const TOLERANCE: f64 = 1e-4;
/// The integer solver keeps rows in units this much finer than multipliers.
const FINE: f64 = 128.0;
/// Least curvature relative to the largest. RTI-NMPC corrects the plan with the gradient of the
/// nonlinear problem, which an ill-conditioned matrix would amplify.
const CURVATURE: (f64, f64) = (1e-7, 1e-3);

/// The kind of controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Linear models at a few operating points; each cycle uses the nearest.
    Linear,
    /// The board simulates the nonlinear model and corrects the plan with a stored matrix.
    RtiNmpc,
}

/// Settings of [`generate`].
#[derive(Clone, Debug)]
pub struct SmallMpcOptions {
    /// The kind of controller.
    pub method: Method,
    /// Set points to expect, one row each (default: the model's). The stored points are chosen
    /// along the way through them.
    pub set_points: Vec<Vec<f64>>,
    /// Operating points `(state, last inputs, set points)` instead of those the generator chooses.
    pub points: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    /// Passes over all limits per solve.
    pub max_sweeps: u16,
    /// Most corrections of the plan per cycle (RTI-NMPC; default: by an estimate of the error).
    pub iterations: Option<u8>,
    /// Refuse a controller that cannot fit an Uno R3.
    pub check_size: bool,
    /// Whether RTI-NMPC estimates the states from the outputs, or only a bias of each output.
    pub estimate: bool,
    /// Parameters to track, each with how much it may change over one horizon.
    pub unknowns: Vec<(String, f64)>,
    /// Standard deviation of the noise of measured outputs (default: from the model).
    pub noise: Vec<(String, f64)>,
    /// Relative size of the last Newton step per time step of the simulated plan.
    pub simulation_tolerance: f64,
}

impl SmallMpcOptions {
    /// The default settings for a method.
    pub fn new(method: Method) -> Self {
        Self {
            method,
            set_points: Vec::new(),
            points: Vec::new(),
            max_sweeps: 40,
            iterations: None,
            check_size: true,
            estimate: true,
            unknowns: Vec::new(),
            noise: Vec::new(),
            simulation_tolerance: 1e-2,
        }
    }
}

/// Which limited quantities ("rows") there are: the free inputs, then the later moves if any is
/// limited, then the limited outputs step by step.
#[derive(Clone)]
struct Layout {
    nu: usize,
    /// Step and input of each free input.
    free: Vec<(usize, usize)>,
    input: Vec<usize>,
    /// The free input that a later one replaces.
    before: Vec<usize>,
    down: Vec<f64>,
    up: Vec<f64>,
    moves: bool,
    limited: Vec<usize>,
    /// Whether a plan can be shifted by one step: equal steps, and moves allowed at all of them.
    shift: bool,
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// Value and length that a row is measured from and against.
    offset: Vec<f64>,
    width: Vec<f64>,
    /// Feedback from the state one step before to the inputs (one row each) that the plan is made
    /// around; the free variables are then what is added to it, and get rows of their own at the end.
    feedback: Option<Vec<Vec<f64>>>,
}

fn invalid(message: impl Into<String>, remedy: &str) -> ModelError {
    Diagnostic::new(ErrorKind::InvalidModel, message)
        .remedy(remedy)
        .into()
}

fn width(lo: f64, hi: f64) -> f64 {
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) if hi > lo => hi - lo,
        (true, _) => lo.abs().max(1.0),
        (false, true) => hi.abs().max(1.0),
        (false, false) => 1.0,
    }
}

fn middle(lo: f64, hi: f64) -> f64 {
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => (lo + hi) / 2.0,
        (true, false) => lo,
        (false, true) => hi,
        (false, false) => 0.0,
    }
}

impl Layout {
    fn new(s: &MicroProblem) -> Result<Self, ModelError> {
        let nu = s.inputs.len();
        let n = s.h.len();
        let mut free = Vec::new();
        let mut before = Vec::new();
        let mut last = vec![0; nu];
        for (k, allowed) in s.move_allowed.iter().enumerate() {
            for j in (0..nu).filter(|&j| allowed[j]) {
                before.push(last[j]);
                last[j] = free.len();
                free.push((k, j));
            }
        }
        let input: Vec<usize> = free.iter().map(|f| f.1).collect();
        let scaled = |limit: &[f64]| -> Vec<f64> {
            free.iter()
                .map(|&(k, j)| limit[j] * (s.h[k] / s.h[0]))
                .collect()
        };
        let (down, up) = (scaled(&s.move_down), scaled(&s.move_up));
        let moves = down.iter().chain(&up).any(|v| v.is_finite());
        let limited: Vec<usize> = (0..s.outputs.len())
            .filter(|&i| s.c_min[i].is_finite() || s.c_max[i].is_finite())
            .collect();
        let mut l = Self {
            nu,
            shift: s.move_allowed.iter().flatten().all(|&a| a)
                && s.h.iter().all(|h| (h / s.h[0] - 1.0).abs() < 1e-5),
            lower: Vec::new(),
            upper: Vec::new(),
            offset: Vec::new(),
            width: Vec::new(),
            feedback: None,
            free,
            input,
            before,
            down,
            up,
            moves,
            limited,
        };
        for i in 0..l.z() {
            let (lo, hi) = (s.u_min[l.input[i]], s.u_max[l.input[i]]);
            // Without both limits, any middle will do.
            let both = lo.is_finite() && hi.is_finite();
            let offset = if both { middle(lo, hi) } else { 0.0 };
            l.row(lo, hi, offset, width(lo, hi));
        }
        if moves {
            for i in nu..l.z() {
                l.row(-l.down[i], l.up[i], 0.0, l.width[i]);
            }
        }
        for _ in 0..n {
            for c in 0..l.limited.len() {
                let (lo, hi) = (s.c_min[l.limited[c]], s.c_max[l.limited[c]]);
                l.row(lo, hi, middle(lo, hi), width(lo, hi));
            }
        }
        l.check(s)?;
        Ok(l)
    }

    fn check(&self, s: &MicroProblem) -> Result<(), ModelError> {
        let (rows, small) = (self.rows(), s.states.len().max(s.outputs.len()));
        if rows > 250 || small > 250 {
            return Err(invalid(
                format!(
                    "{rows} limited quantities over the horizon; this controller can handle at most 250"
                ),
                "use fewer time steps, MV_STEP_HOR, or fewer limits on variables",
            ));
        }
        Ok(())
    }

    /// The same rows for a plan around a feedback.
    fn with_feedback(mut self, f: Vec<Vec<f64>>) -> Self {
        self.feedback = Some(f);
        for i in 0..self.z() {
            self.row(
                f64::NEG_INFINITY,
                f64::INFINITY,
                self.offset[i],
                self.width[i],
            );
        }
        self
    }

    /// Rows that can have limits.
    fn limits(&self) -> usize {
        self.rows() - if self.feedback.is_some() { self.z() } else { 0 }
    }

    fn row(&mut self, lower: f64, upper: f64, offset: f64, width: f64) {
        self.lower.push(lower);
        self.upper.push(upper);
        self.offset.push(offset);
        self.width.push(width);
    }

    /// Number of free inputs.
    fn z(&self) -> usize {
        self.free.len()
    }

    fn rows(&self) -> usize {
        self.lower.len()
    }
}

/// A generated controller.
#[derive(Clone, Debug)]
pub struct SmallController {
    /// The C header, complete.
    pub header: String,
    /// Flash that the tables take, in bytes.
    pub table_bytes: usize,
    /// RAM of the controller without its stack, in bytes.
    pub ram_bytes: usize,
    /// How the operating points were chosen, one line per set tried.
    pub report: Vec<String>,
}

/// Generate the controller for a problem.
pub fn generate(s: &MicroProblem, o: &SmallMpcOptions) -> Result<SmallController, ModelError> {
    let ny = s.sp.len();
    let sizes = |x: &[f64], w: &[f64], sp: &[f64]| {
        x.len() == s.states.len() && w.len() == s.inputs.len() && sp.len() == ny
    };
    let (x0, u0) = (&s.x0[..], &s.u0[..]);
    let finite = |v: &[f64]| v.iter().all(|v| v.is_finite());
    if !o
        .set_points
        .iter()
        .all(|sp| sizes(x0, u0, sp) && finite(sp))
        || !o
            .points
            .iter()
            .all(|(x, w, sp)| sizes(x, w, sp) && finite(x) && finite(w) && finite(sp))
    {
        return Err(invalid(
            format!("every set point needs {ny} finite values, one per CV with STATUS = 1"),
            "list the values in the order in which the model creates its CVs",
        ));
    }
    let mut layout = Layout::new(s)?;
    let set_points = if o.set_points.is_empty() {
        vec![s.sp.clone()]
    } else {
        o.set_points.clone()
    };
    let nonlinear = o.method == Method::RtiNmpc;
    let least = if nonlinear { CURVATURE.1 } else { CURVATURE.0 };
    let mut report = Vec::new();
    // The way through the set points, where the nonlinear controller can go it.
    let (wanted, met) = if nonlinear {
        select::drive(s, &layout, &set_points, select::cycles(s))?
    } else {
        Default::default()
    };
    let feedback = if nonlinear {
        select::feedback(s, &layout, &met)?
    } else {
        None
    };
    let estimator = if nonlinear && o.estimate {
        Estimator::new(s, &met, &o.unknowns, &o.noise, &mut report)?
    } else {
        None
    };
    let estimator = estimator.as_ref();
    let mut iterations = o.iterations.unwrap_or(1);
    let choose = |layout: &Layout| {
        let size = |points: &[Point]| {
            let mut t = Tables::default();
            write_header(s, layout, points, estimator, o, &[], &mut t).map(|()| t.bytes)
        };
        select::choose_nonlinear(s, layout, (&set_points, &wanted, &met), least, o, size)
    };
    let mut chosen = None;
    if let Some(f) = feedback {
        let around = layout.clone().with_feedback(f);
        if around.check(s).is_ok() {
            // Some models only grow, or do as well without it: then the limits are easier to hold.
            let mut pays = true;
            if o.points.is_empty() {
                let with = choose(&around)?;
                let small = !o.check_size || with.bytes <= BUDGET_FEEDBACK;
                if !small || with.exact > 0.02 {
                    let without = choose(&layout)?;
                    pays = with.error < if small { 2.0 } else { 0.5 } * without.error;
                    chosen = Some(if pays { with } else { without });
                } else {
                    chosen = Some(with);
                }
            }
            if pays {
                report.push("Plans around a state feedback, because the model is unstable".into());
                layout = around;
            }
        }
    }
    let points = if !o.points.is_empty() {
        o.points
            .iter()
            .map(|(x, w, sp)| solved_point(s, &layout, x, w, sp, least))
            .collect::<Result<Vec<_>, _>>()?
    } else if nonlinear {
        let c = chosen.map_or_else(|| choose(&layout), Ok)?;
        report.push(c.report);
        iterations = c.corrections;
        c.points
    } else {
        select::choose(s, &layout, &set_points, o.max_sweeps, BUDGET, &mut report)?
    };
    let mut t = Tables::default();
    let o = &SmallMpcOptions {
        iterations: Some(iterations),
        ..o.clone()
    };
    write_header(s, &layout, &points, estimator, o, &report, &mut t)?;
    let ram = ram_bytes(s, &layout, nonlinear, estimator);
    if o.check_size {
        fits(t.bytes, ram, nonlinear)?;
    }
    Ok(SmallController {
        header: t.text,
        table_bytes: t.bytes,
        ram_bytes: ram,
        report,
    })
}

fn no_solution() -> ModelError {
    invalid(
        "the control problem has no solution that the solver can find from the model's initial values",
        "check that m.solve() solves the model with NODES = 2 first",
    )
}

fn solved_point(
    s: &MicroProblem,
    layout: &Layout,
    x: &[f64],
    w: &[f64],
    sp: &[f64],
    least: f64,
) -> Result<Point, ModelError> {
    let p = plan::plan(s, layout, x, w, sp, None)?.ok_or_else(no_solution)?;
    Point::new(s, layout, x, w, sp, &p, least)
}

/// Size of the controller's state, `lmpc_t`.
fn ram_bytes(s: &MicroProblem, l: &Layout, nonlinear: bool, e: Option<&Estimator>) -> usize {
    let (nx, nu) = (s.states.len(), s.inputs.len());
    let mut b = 4 * (nx + nu + biases(s, e) + rates(e).len());
    b += 4 * s.p.len() * usize::from(nonlinear);
    b += 4 * (l.rows() + l.limits()) + 8 * nu;
    if nonlinear {
        b += 4 * l.z() + 4 * s.h.len() * nx + 2;
        b += 4 * nx * usize::from(l.feedback.is_some());
    }
    b + 1 + 2 + 8
}

/// Number of output biases the board keeps: none if the estimator does not use them.
fn biases(s: &MicroProblem, e: Option<&Estimator>) -> usize {
    match e {
        Some(e) if !e.unknowns.iter().any(|u| matches!(u, Unknown::Bias(_))) => 0,
        _ => s.sp.len(),
    }
}

/// States with an estimated constant in their rate.
fn rates(e: Option<&Estimator>) -> Vec<usize> {
    let all = e.map_or(&[][..], |e| &e.unknowns);
    all.iter()
        .filter_map(|u| match u {
            Unknown::Rate(i) => Some(*i),
            _ => None,
        })
        .collect()
}

fn fits(tables: usize, ram: usize, nonlinear: bool) -> Result<(), ModelError> {
    let pick = |v: (usize, usize)| if nonlinear { v.1 } else { v.0 };
    let (code, stack) = (pick(CODE), pick(STACK));
    let mut e = Vec::new();
    let remedy = if nonlinear {
        "use fewer time steps, MV_STEP_HOR, fewer limits on variables, or method=\"linear\""
    } else {
        "use fewer time steps, MV_STEP_HOR, or fewer limits on variables"
    };
    if tables + code > FLASH {
        e.push(format!(
            "the controller does not fit: its tables take {tables} bytes and its code at least {code}, of {FLASH} bytes of flash"
        ));
    }
    if ram + stack > RAM {
        e.push(format!(
            "the controller does not fit: it needs {ram} bytes of RAM and a stack of at least {stack}, of {RAM} bytes"
        ));
    }
    if e.is_empty() {
        return Ok(());
    }
    Err(ModelError {
        diagnostics: e
            .into_iter()
            .map(|m| {
                Diagnostic::new(ErrorKind::UnsupportedFeature, m)
                    .feature("micro.size")
                    .remedy(remedy)
            })
            .collect(),
    })
}

/// C constants with their total size.
#[derive(Default)]
struct Tables {
    text: String,
    bytes: usize,
}

/// Element types of the tables.
trait Element: Copy {
    const TYPE: &'static str;
    const SIZE: usize;
    fn text(self) -> String;
}
impl Element for f64 {
    const TYPE: &'static str = "float";
    const SIZE: usize = 4;
    fn text(self) -> String {
        let f = self as f32;
        if f.is_infinite() {
            return if f > 0.0 { "INFINITY" } else { "-INFINITY" }.into();
        }
        format!("{f:e}f")
    }
}
macro_rules! integer_element {
    ($($t:ty, $name:literal, $size:literal;)*) => {$(
        impl Element for $t {
            const TYPE: &'static str = $name;
            const SIZE: usize = $size;
            fn text(self) -> String {
                self.to_string()
            }
        }
    )*};
}
integer_element!(u8, "uint8_t", 1; i16, "int16_t", 2; i32, "int32_t", 4;);

impl Tables {
    fn define(&mut self, name: &str, value: impl std::fmt::Display) {
        let _ = writeln!(self.text, "#define LMPC_{name} {value}");
    }

    /// A table of the given shape, stored by rows.
    fn put<T: Element>(&mut self, name: &str, shape: &[usize], v: &[T]) {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len(), "{name}");
        let dims: String = shape.iter().map(|d| format!("[{d}]")).collect();
        let (outer, inner) = shape.split_at(shape.len() - 1);
        let open = "{".repeat(outer.len());
        let close = "}".repeat(outer.len());
        let mut rows = Vec::new();
        for (i, r) in v.chunks(inner[0].max(1)).enumerate() {
            // Braces of the dimensions that begin or end with this row.
            let (mut begin, mut end) = (String::new(), String::new());
            let mut block = 1;
            for d in outer.iter().skip(1).rev() {
                block *= d;
                if i % block == 0 {
                    begin.push('{');
                }
                if (i + 1) % block == 0 {
                    end.push('}');
                }
            }
            let items: Vec<String> = r.iter().map(|v| v.text()).collect();
            rows.push(format!("{begin}{{{}}}{end}", items.join(", ")));
        }
        let body = rows.join(",\n");
        let (open, close) = if outer.is_empty() {
            (String::new(), String::new())
        } else {
            (open[..1].to_string() + "\n", close[..1].to_string())
        };
        let _ = writeln!(
            self.text,
            "static const {} LMPC_{name}{dims} PROGMEM = {open}{body}{close};",
            T::TYPE
        );
        self.bytes += T::SIZE * v.len();
    }
}

fn flags(v: &[bool]) -> Vec<u8> {
    v.iter().map(|&b| u8::from(b)).collect()
}

fn q15(v: f64) -> i16 {
    (v * 32768.0).round().clamp(-32767.0, 32767.0) as i16
}

/// Refuse numbers that single precision cannot hold.
fn single(values: &[f64]) -> Result<(), ModelError> {
    let bad = |v: &&f64| {
        let f = **v as f32;
        v.is_nan() || (v.is_finite() && !f.is_finite())
    };
    match values.iter().find(bad) {
        Some(v) => Err(invalid(
            format!("{v:e} does not fit in single precision"),
            "rescale the model's units",
        )),
        None => Ok(()),
    }
}

fn write_header(
    s: &MicroProblem,
    l: &Layout,
    points: &[Point],
    estimator: Option<&Estimator>,
    o: &SmallMpcOptions,
    notes: &[String],
    t: &mut Tables,
) -> Result<(), ModelError> {
    let nonlinear = o.method == Method::RtiNmpc;
    let (nx, nu, ny, nc) = (s.states.len(), s.inputs.len(), s.sp.len(), s.outputs.len());
    let (n, nz, m, np) = (s.h.len(), l.z(), l.rows(), points.len());
    let one_line = |v: &[String]| v.join(", ").replace("*/", "* /").replace(['\n', '\r'], " ");
    let kind = match o.method {
        Method::Linear => "linear models at the operating points below",
        Method::RtiNmpc => "RTI-NMPC: simulates the nonlinear model",
    };
    let _ = write!(
        t.text,
        "/* Model predictive controller for small chips, generated by gekko_rust.generate_controller\n \
         * (docs/numerical/small-mpc-uno-r3.md). Do not edit.\n \
         * Method: {kind}.\n \
         * States: {}\n * Inputs: {}\n * Controlled outputs: {}\n \
         * RAM: {} bytes in lmpc_t, and the stack.\n{} \
         * Use: lmpc_init once, then lmpc_step every {} time units of the model. */\n\
         #ifndef LMPC_CONTROLLER_H\n#define LMPC_CONTROLLER_H\n\
         #include <math.h>\n#include <stdint.h>\n\
         #ifdef __AVR__\n#include <avr/pgmspace.h>\n#else\n#define PROGMEM\n#endif\n",
        one_line(&s.states),
        one_line(&s.inputs),
        if ny == 0 {
            "none".into()
        } else {
            one_line(&s.outputs[..ny])
        },
        ram_bytes(s, l, nonlinear, estimator),
        notes.iter().map(|n| format!(" * {n}\n")).collect::<String>(),
        s.h[0],
    );

    // The unit of the rows: input limits within 2^24, and every value within 2^28.
    let largest = |v: &mut dyn Iterator<Item = f64>| {
        v.filter(|v| v.is_finite())
            .fold(0.0f64, |a, v| a.max(v.abs()))
    };
    let v0 = largest(&mut points.iter().flat_map(|p| p.v0.iter().copied()));
    let mut limit = largest(
        &mut points
            .iter()
            .flat_map(|p| p.lo[..nz].iter().chain(&p.hi[..nz]).copied()),
    );
    if limit == 0.0 {
        limit = v0 + 1.0;
    }
    let scale = f64::from((2f64.powi(24) / limit).min(2f64.powi(28) / v0.max(1e-30)) as f32);
    let fixed = |v: f64| -> i32 {
        if v.abs() * scale >= 2f64.powi(29) {
            if v > 0.0 {
                i32::MAX
            } else {
                -i32::MAX
            }
        } else {
            (v * scale).round() as i32
        }
    };

    for (name, v) in [
        ("NX", nx),
        ("NU", nu),
        ("NP", if nonlinear { s.p.len() } else { 0 }),
        ("NY", ny),
        ("NC", nc),
        ("N", n),
        ("NZ", nz),
        ("M", m),
        ("LIMITS", l.limits()),
        ("STABILIZED", l.feedback.is_some().into()),
        ("NS", l.limited.len()),
        ("MOVES", l.moves.into()),
        ("POINTS", np),
        ("SHIFT", l.shift.into()),
        ("NONLINEAR", nonlinear.into()),
        ("MAX_SWEEPS", o.max_sweeps.into()),
        ("ITERATIONS", o.iterations.unwrap_or(1).into()),
        ("BIASES", biases(s, estimator)),
        ("RATES", rates(estimator).len()),
        ("GAINS", estimator.map_or(0, |e| e.sets.len())),
        ("MEASURED", estimator.map_or(0, |e| e.measured.len())),
    ] {
        t.define(name, v);
    }
    t.define("SCALE", scale.text());

    let kept = if nonlinear { m } else { nu };
    let all = |f: &dyn Fn(&Point) -> Vec<f64>| -> Vec<f64> { points.iter().flat_map(f).collect() };
    let at = all(&|p| p.at());
    let width = nx + nu + ny;
    let near: Vec<f64> = (0..width)
        .map(|i| {
            let c = at.iter().skip(i).step_by(width);
            let (lo, hi) = c.fold((f64::MAX, f64::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            if hi > lo {
                1.0 / (hi - lo)
            } else {
                0.0
            }
        })
        .collect();
    let gain = all(&|p| p.gain[..kept].to_vec());
    for v in [&s.x0, &s.u0, &s.u_min, &s.u_max, &s.p, &at, &near, &gain] {
        single(v)?;
    }
    t.put("X0", &[nx], &s.x0);
    t.put("U0", &[nu], &s.u0);
    t.put("UMIN", &[nu], &s.u_min);
    t.put("UMAX", &[nu], &s.u_max);
    t.put("DOWN", &[nu], &s.move_down);
    t.put("UP", &[nu], &s.move_up);
    let bytes = |v: &[usize]| v.iter().map(|&v| v as u8).collect::<Vec<u8>>();
    t.put("INPUT", &[nz], &bytes(&l.input));
    t.put("AT", &[np, width], &at);
    t.put("NEAR", &[width], &near);
    let g: Vec<i16> = points
        .iter()
        .flat_map(|p| (0..m).flat_map(move |i| (0..=i).map(move |j| q15(p.gram[i][j]))))
        .collect();
    t.put("G", &[np, m * (m + 1) / 2], &g);
    let ints = |f: &dyn Fn(&Point) -> &[f64]| -> Vec<i32> {
        points
            .iter()
            .flat_map(|p| f(p).iter().map(|&v| fixed(v)))
            .collect()
    };
    t.put("LO", &[np, m], &ints(&|p| &p.lo));
    t.put("HI", &[np, m], &ints(&|p| &p.hi));
    let tol: Vec<i16> = all(&|p| p.tol.clone())
        .iter()
        .map(|v| (v * scale / FINE).clamp(1.0, 32767.0) as i16)
        .collect();
    t.put("TOL", &[np, m], &tol);
    t.put("GAIN", &[np, kept], &gain);
    t.put("OFFSET", &[np, kept], &all(&|_| l.offset[..kept].to_vec()));
    if ny > 0 {
        t.put("FEEDBACK", &[ny], &flags(&s.cv_feedback));
    }
    if let Some(e) = estimator {
        // Where the unknowns are in lmpc_t, counted in floats: x, w, bias, rate, p.
        let bias = nx + nu;
        let rate = bias + biases(s, estimator);
        let p = rate + rates(estimator).len();
        let mut at: Vec<usize> = (0..nx).collect();
        for u in &e.unknowns {
            at.push(match *u {
                Unknown::Bias(i) => bias + i,
                Unknown::Rate(_) => {
                    let before = at[nx..].iter().filter(|&&a| (rate..p).contains(&a));
                    rate + before.count()
                }
                Unknown::Parameter(i) => p + i,
            });
        }
        t.put("ESTIMATED", &[at.len()], &bytes(&at));
        t.put("SENSOR", &[e.measured.len()], &bytes(&e.measured));
        let x: Vec<f64> = e.sets.iter().flat_map(|g| g.x.clone()).collect();
        let k: Vec<f64> = e.sets.iter().flat_map(|g| g.k.concat()).collect();
        let close = estimate::closeness(e.sets.iter().map(|g| &g.x[..]));
        for v in [&x, &k, &close] {
            single(v)?;
        }
        if e.sets.len() > 1 {
            t.put("GAINS_AT", &[e.sets.len(), nx], &x);
            t.put("GAINS_NEAR", &[nx], &close);
        }
        t.put("KALMAN", &[e.sets.len(), at.len(), e.measured.len()], &k);
        let rates = rates(estimator);
        if !rates.is_empty() {
            t.put("RATE_OF", &[rates.len()], &bytes(&rates));
        }
    }
    if nonlinear {
        if let Some(f) = &l.feedback {
            let f = f.concat();
            single(&f)?;
            t.put("STATE_GAIN", &[nu, nx], &f);
            let path: Vec<f64> = points.iter().flat_map(|p| p.path.concat()).collect();
            t.put("PATH", &[np, n, nx], &path);
        }
        t.define("SIMULATION_TOLERANCE", o.simulation_tolerance.text());
        let laws: Vec<_> = points.iter().map(|p| p.law(l)).collect();
        let factors: Vec<f64> = laws.iter().flat_map(|l| l.0.concat()).collect();
        let values: Vec<f64> = laws.iter().flat_map(|l| l.1.clone()).collect();
        single(&factors)?;
        single(&values)?;
        t.put("LAW", &[np, nu, width], &factors);
        t.put("LAW0", &[np, nu], &values);
        if !s.p.is_empty() {
            t.put("P", &[s.p.len()], &s.p);
        }
        t.put("H", &[n], &s.h);
        t.put("ALLOWED", &[n, nu], &flags(&s.move_allowed.concat()));
        t.put("BEFORE", &[nz], &bytes(&l.before));
        let utol: Vec<f64> = (0..nu).map(|j| TOLERANCE * width_of(s, j)).collect();
        t.put("UTOL", &[nu], &utol);
        t.put("PLAN", &[np, nz], &all(&|p| p.z.clone()));
        t.put("UCOST", &[nu], &s.u_cost);
        t.put("MWEIGHT", &[n, nu], &s.move_weight.concat());
        // One column of zeros where there are no controlled outputs: C has no empty arrays.
        let some = ny.max(1);
        let padded = |rows: &[Vec<f64>]| -> Vec<f64> {
            if ny == 0 {
                vec![0.0; n]
            } else {
                rows.concat()
            }
        };
        let mut recenter = flags(&s.cv_recenter);
        recenter.resize(some, 0);
        t.put("RECENTER", &[some], &recenter);
        let mut decay = s.cv_decay.clone();
        for k in 1..n {
            let (done, rest) = decay.split_at_mut(k);
            rest[0]
                .iter_mut()
                .zip(&done[k - 1])
                .for_each(|(d, p)| *d *= p);
        }
        t.put("DECAY", &[n, some], &padded(&decay));
        t.put("WEIGHT", &[n, some], &padded(&s.cv_weight));
        t.put("CCOST", &[n, some], &padded(&s.cv_cost));
        if !l.limited.is_empty() {
            t.put("LIMITED", &[l.limited.len()], &bytes(&l.limited));
        }
        let _ = writeln!(
            t.text,
            "#define LMPC_PARAMETERS(c) {}",
            if s.p.is_empty() { "0" } else { "(c)->p" }
        );
        t.text.push_str(
            "static inline float lmpc_powi(float x, int8_t n) {\n    float y = 1;\n    \
             for (int8_t i = n < 0 ? -n : n; i > 0; i--) y *= x;\n    \
             return n < 0 ? 1 / y : y;\n}\n\
             static inline float lmpc_sigmoid(float x) { return 1 / (1 + expf(-x)); }\n",
        );
        t.text.push_str(&s.c_functions()?);
    } else {
        // Each column of K in 16 bits, relative to its largest entry.
        let size: Vec<f64> = points
            .iter()
            .flat_map(|p| {
                (0..width).map(move |i| p.k.iter().fold(1e-30f64, |a, r| a.max(r[i].abs())))
            })
            .collect();
        let k: Vec<i16> = points
            .iter()
            .zip(size.chunks(width))
            .flat_map(|(p, size)| {
                p.k.iter()
                    .flat_map(move |r| r.iter().zip(size).map(|(v, s)| q15(v / s)))
            })
            .collect();
        single(&size)?;
        t.put("K", &[np, m, width], &k);
        t.put("KSIZE", &[np, width], &size);
        t.put("V0", &[np, m], &ints(&|p| &p.v0));
        t.put("X1", &[np, nx], &all(&|p| p.x1.clone()));
        t.put("A", &[np, nx, nx], &all(&|p| p.a.concat()));
        t.put("BU", &[np, nx, nu], &all(&|p| p.bu.concat()));
        t.put("U1", &[np, nu], &all(&|p| p.z[..nu].to_vec()));
        if ny > 0 {
            t.put("Y0", &[np, ny], &all(&|p| p.y0.clone()));
            t.put("C", &[np, ny, nx], &all(&|p| p.c.concat()));
            t.put("D", &[np, ny, nu], &all(&|p| p.d.concat()));
        }
    }
    t.text.push_str(RUNTIME);
    t.text.push_str("\n#endif\n");
    Ok(())
}

fn width_of(s: &MicroProblem, j: usize) -> f64 {
    width(s.u_min[j], s.u_max[j])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlp::Nlp;
    use gekko_rs_core::builder::{origin, ModelBuilder};
    use gekko_rs_core::model::{ControlSpec, DecisionKind, DecisionSpec, ParameterRole};

    /// `ẋ = −x² + u`, `ẏ = x − y`, `y` controlled, `x ≤ 1.2`; move limits, a reference trajectory
    /// and `n` steps.
    fn problem(n: usize) -> MicroProblem {
        let mut b = ModelBuilder::new();
        let u = b.parameter("u", 0.2, Some(0.0), Some(2.0));
        b.set_parameter_role(
            u,
            ParameterRole::Decision(DecisionSpec {
                kind: DecisionKind::Piecewise,
                step: 1,
                move_cost: 0.1,
                move_cost_slope: 0.0,
                move_norm: 2,
                max_up: 0.5,
                max_down: 0.5,
                cost: 0.01,
                linear: false,
            }),
        );
        let x = b.variable("x", 0.4, None, Some(1.2));
        let y = b.variable("y", 0.3, None, None);
        b.set_control(
            y,
            ControlSpec {
                norm: 2,
                sp: 1.0,
                sphi: f64::INFINITY,
                splo: f64::NEG_INFINITY,
                wsp: 20.0,
                wsphi: 0.0,
                wsplo: 0.0,
                tau: 0.3,
                tr_init: 2,
                tr_open: 1.0,
                cost: 0.0,
                weight_start: 0,
                weight_slope: 0.0,
                bias: 0.0,
                tr_start: None,
            },
        );
        let (xe, ye, ue) = (b.var(x), b.var(y), b.param(u));
        let (dx, dy) = (b.deriv(x), b.deriv(y));
        let square = b.mul(xe, xe);
        let rhs = b.sub(ue, square);
        b.equal(dx, rhs, origin("equation 1", None));
        let rhs = b.sub(xe, ye);
        b.equal(dy, rhs, origin("equation 2", None));
        let time: Vec<f64> = (0..=n).map(|k| k as f64 * 0.2).collect();
        MicroProblem::new(&b.finish(), &time, &[true]).unwrap()
    }

    #[test]
    fn derivatives_of_the_planning_problem_match_finite_differences() {
        let s = problem(4);
        let l = Layout::new(&s).unwrap();
        let mut nlp = plan::PlanNlp::new(&s, &l, &s.x0, &s.u0, &s.sp).unwrap();
        let (n, m) = (nlp.n(), nlp.m());
        let z: Vec<f64> = (0..n).map(|i| 0.3 + 0.07 * (i as f64).sin()).collect();
        let lambda: Vec<f64> = (0..m).map(|i| (1.3 * i as f64).cos()).collect();
        let sigma = 0.7;
        // Gradient of the Lagrangian, and the constraints, from the first derivatives.
        let mut first = |z: &[f64]| {
            let (mut g, mut c) = (vec![0.0; n], vec![0.0; m]);
            nlp.gradient(z, &mut g).unwrap();
            let mut v = vec![0.0; nlp.jacobian_structure().len()];
            nlp.jacobian(z, &mut c, &mut v).unwrap();
            let mut total: Vec<f64> = g.iter().map(|g| sigma * g).collect();
            for (&(i, j), v) in nlp.jacobian_structure().iter().zip(&v) {
                total[j] += lambda[i] * v;
            }
            let value = sigma * nlp.objective(z).unwrap()
                + c.iter().zip(&lambda).map(|(c, l)| c * l).sum::<f64>();
            (value, total)
        };
        let h = 1e-6;
        let gradient = first(&z).1;
        let mut second = vec![vec![0.0; n]; n];
        for j in 0..n {
            let (mut a, mut b) = (z.clone(), z.clone());
            a[j] -= h;
            b[j] += h;
            let (a, b) = (first(&a), first(&b));
            let slope = (b.0 - a.0) / (2.0 * h);
            assert!((slope - gradient[j]).abs() < 1e-7, "{j}: {slope}");
            for (row, (a, b)) in second.iter_mut().zip(a.1.iter().zip(&b.1)) {
                row[j] = (b - a) / (2.0 * h);
            }
        }
        let mut v = vec![0.0; nlp.hessian_structure().len()];
        nlp.hessian(&z, sigma, &lambda, &mut v).unwrap();
        for (&(i, j), v) in nlp.hessian_structure().iter().zip(&v) {
            assert!(i >= j);
            second[i][j] -= v;
        }
        for (i, row) in second.iter().enumerate() {
            for (j, d) in row.iter().enumerate().take(i + 1) {
                assert!(d.abs() < 1e-7, "({i}, {j}): off by {d}");
            }
        }
    }

    #[test]
    fn eigenvalues_rebuild_the_matrix() {
        let a: Vec<Vec<f64>> = (0..7)
            .map(|i| {
                (0..7)
                    .map(|j| ((i * j) as f64).sin() + f64::from(i == j) * i as f64)
                    .collect()
            })
            .collect();
        let (e, v) = point::eigen(&a);
        assert!(e.windows(2).all(|w| w[0] <= w[1]));
        for i in 0..7 {
            for j in 0..7 {
                let (mut sum, mut unit) = (0.0, 0.0);
                for k in 0..7 {
                    sum += e[k] * v[k][i] * v[k][j];
                    unit += v[i][k] * v[j][k];
                }
                assert!((sum - a[i][j]).abs() < 1e-12);
                assert!((unit - f64::from(i == j)).abs() < 1e-12);
            }
        }
    }

    /// At the point it was linearized at, the program gives the plan it was linearized along.
    #[test]
    fn the_quadratic_program_reproduces_its_plan() {
        let s = problem(12);
        let l = Layout::new(&s).unwrap();
        let p = plan::plan(&s, &l, &s.x0, &s.u0, &s.sp, None)
            .unwrap()
            .unwrap();
        assert!(
            (p.z[0] - s.u0[0] - 0.5).abs() < 1e-5,
            "the move limit binds"
        );
        let points = [Point::new(&s, &l, &s.x0, &s.u0, &s.sp, &p, 1e-7).unwrap()];
        let (u, violation) = select::Board::new(&s, &l, &points, 1000).solve(&s.sp);
        assert!((u[0] - p.z[0]).abs() < 1e-3, "{u:?} {:?}", p.z);
        assert!(violation < 1.5, "{violation}");
    }

    #[test]
    fn both_kinds_are_generated_and_sizes_are_checked() {
        for method in [Method::Linear, Method::RtiNmpc] {
            let c = generate(&problem(12), &SmallMpcOptions::new(method)).unwrap();
            assert!(c.header.contains("#define LMPC_N 12\n"));
            assert!(c.header.contains("static uint8_t lmpc_step("));
            let e = generate(&problem(80), &SmallMpcOptions::new(method)).unwrap_err();
            assert!(e.to_string().contains("does not fit"), "{e}");
        }
        let mut o = SmallMpcOptions::new(Method::Linear);
        o.set_points = vec![vec![1.0, 2.0]];
        assert!(generate(&problem(12), &o).is_err());
    }
}
