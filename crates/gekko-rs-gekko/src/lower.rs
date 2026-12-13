//! Semantic lowering: `RawModel` (GEKKO-shaped) → `gekko_rs_core::Model` (GEKKO-independent).
//!
//! All GEKKO semantics live here so they are testable without Python. Every unsupported
//! feature is reported **before** any evaluation or solve (spec §1.2 item 8), with the entity
//! and the manifest feature id. Lowering collects as many diagnostics as it can instead of
//! stopping at the first one, so `gekko_rust.check(m)` can list everything at once.

use crate::lexer::Rel;
use crate::parser::{parse_equation, parse_expression, parse_objective, Ast, AstKind, ObjSense};
use crate::raw::{
    EntityClass, OptionValue, RawChange, RawEntity, RawModel, RawValue, RawWindow,
    RAW_SCHEMA_VERSION,
};
use gekko_rs_core::builder::origin;
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::grid_fit::smoothing_grid_spline;
use gekko_rs_core::ids::{ExprId, VariableId};
use gekko_rs_core::model::{
    ControlSpec, DecisionKind, DecisionSpec, EstimateSpec, HorizonPoint, ParameterRole, Pin,
    PinTarget, Recurrence, Sense, Values,
};
use gekko_rs_core::transcribe::{replicate, transcribe, Transcription};
use gekko_rs_core::{Func, Model, ModelBuilder, Table};
use gekko_rs_solvers::minlp::{BranchMethod, MinlpOptions};
use std::collections::{BTreeMap, HashMap};

/// Why the model is being lowered; some checks only matter for solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerPurpose {
    /// `compile_model` / evaluation only.
    Evaluate,
    /// A solve was requested (stricter: e.g. solver options must be understood).
    Solve,
}

/// IMODEs whose lowering is implemented so far: steady-state simulation and optimization,
/// simultaneous dynamic simulation (collocation, docs/numerical/collocation.md) and simultaneous
/// dynamic optimization (docs/numerical/mpc-option-semantics.md).
const SUPPORTED_IMODES: [i64; 6] = [1, 2, 3, 4, 5, 6];
/// Steady-state IMODEs (scalar values only).
const STEADY_IMODES: [i64; 3] = [1, 2, 3];

#[derive(Clone, Copy)]
enum Sym {
    Const(f64),
    Var(gekko_rs_core::VariableId),
    Param(gekko_rs_core::ParameterId),
    Inter(ExprId),
}

fn unsupported(msg: impl Into<String>, feature: &str) -> Diagnostic {
    Diagnostic::new(ErrorKind::UnsupportedFeature, msg).feature(feature)
}

/// Manifest feature id for a GEKKO 1.3.3 object type string (`gekko.py` `_objects.append`).
/// `abs`, `max`, `min`, `sign` are emitted by `abs2`, `max2`, `min2`, `sign2`; `lti` by
/// `state_space`. Anything else (e.g. the chemical library's `thermo_*`, `Feed`, `Mixer`) is
/// `obj.unknown`.
fn object_feature(ty: &str) -> &'static str {
    match ty {
        "sum" => "obj.sum",
        "vsum" => "obj.vsum",
        "periodic" => "obj.periodic",
        "abs" => "obj.abs2",
        "max" | "min" => "obj.max2_min2",
        "sign" => "obj.sign2_if2",
        "pwl" => "obj.pwl",
        "cspline" => "obj.cspline",
        "bspline" => "obj.bspline",
        "axb" => "obj.axb",
        "qobj" => "obj.qobj",
        "lti" => "obj.state_space",
        "arx" => "obj.arx",
        _ => "obj.unknown",
    }
}

/// One index of GEKKO's `p(i).n(j)` position: a number or `end`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PosIdx {
    End,
    At(usize),
}

/// A position `p(i).n(j)`: step `i` of the horizon, node `j` inside it.
type Pos = (PosIdx, PosIdx);

/// What `fix`, `free` and `Connection(x, value)` ask for (contracts A-20).
#[derive(Clone, Copy, Debug, PartialEq)]
enum PinAction {
    /// `x=value`: the value at that position.
    Value(f64),
    /// `x=fixed`: the solver may not change it.
    Fixed,
    /// `x=calculated`: the solver computes it.
    Calculated,
}

/// One string of `m._connections` (contracts §7).
#[derive(Clone, Debug, PartialEq)]
enum Conn {
    /// `a=b`: `Connection(a, b)`; `b` becomes an alias of `a` (A-14).
    Alias(String, String),
    /// Any connection that names an object attribute (`obj.attr`), with the objects it names.
    /// `port` is `(var, obj, attr)` for the plain form `var = obj.attr` that object ports use
    /// (`sum` objects: `x[i]` and `y`, contracts §8).
    Object {
        objects: Vec<String>,
        port: Option<(String, String, String)>,
    },
    /// `[p(i).n(j).]x = value | fixed | calculated` (`fix`, `free`, `Connection(x, value)`).
    Pin {
        name: String,
        pos: Option<Pos>,
        action: PinAction,
    },
    /// `a = b` with a position on at least one side (`Connection(a, b, pos1, pos2)`).
    Tie {
        a: (String, Option<Pos>),
        b: (String, Option<Pos>),
    },
    /// Not a form GEKKO 1.3.3 emits.
    Malformed,
}

fn is_name(t: &str) -> bool {
    !t.is_empty()
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !t.starts_with(|c: char| c.is_ascii_digit())
}

fn pos_idx(t: &str) -> Option<PosIdx> {
    match t.trim() {
        "end" => Some(PosIdx::End),
        n => n.parse::<usize>().ok().map(PosIdx::At),
    }
}

/// `name` or `p(i).n(j).name` (gekko.py `Connection`).
fn parse_side(t: &str) -> Option<(String, Option<Pos>)> {
    let t = t.trim();
    if is_name(t) {
        return Some((t.to_string(), None));
    }
    let rest = t.strip_prefix("p(")?;
    let (i, rest) = rest.split_once(")")?;
    let rest = rest.strip_prefix(".n(")?;
    let (j, rest) = rest.split_once(")")?;
    let name = rest.strip_prefix('.')?;
    let pos = (pos_idx(i)?, pos_idx(j)?);
    is_name(name).then(|| (name.to_string(), Some(pos)))
}

fn parse_connection(s: &str) -> Conn {
    let Some((l, r)) = s.split_once('=') else {
        return Conn::Malformed;
    };
    let (l, r) = (l.trim(), r.trim());
    let action = match r {
        "fixed" => Some(PinAction::Fixed),
        "calculated" => Some(PinAction::Calculated),
        _ => r.parse::<f64>().ok().map(PinAction::Value),
    };
    if l.starts_with("p(") || r.starts_with("p(") {
        return match (parse_side(l), action) {
            (Some((name, pos)), Some(action)) => Conn::Pin { name, pos, action },
            (Some(a), None) => match parse_side(r) {
                Some(b) => Conn::Tie { a, b },
                None => Conn::Malformed,
            },
            _ => Conn::Malformed,
        };
    }
    let object_of = |t: &str| t.split_once('.').map(|(o, _)| o.to_string());
    let objects: Vec<String> = [l, r].iter().filter_map(|t| object_of(t)).collect();
    if !objects.is_empty() && !(action.is_some() && object_of(l).is_none()) {
        if objects.iter().any(|o| !is_name(o)) {
            return Conn::Malformed;
        }
        let port = match (is_name(l), r.split_once('.')) {
            (true, Some((o, attr))) => Some((l.to_string(), o.to_string(), attr.to_string())),
            _ => None,
        };
        return Conn::Object { objects, port };
    }
    if let Some(action) = action {
        return if is_name(l) {
            Conn::Pin {
                name: l.to_string(),
                pos: None,
                action,
            }
        } else {
            Conn::Malformed
        };
    }
    if is_name(l) && is_name(r) {
        Conn::Alias(l.to_string(), r.to_string())
    } else {
        Conn::Malformed
    }
}

/// The horizon point of `p(i).n(j)` on a grid of `n + 1` points with `nodes` collocation points
/// per step: node 1 of step `i` is `t_{i−1}`, node `nodes` (`end`) is `t_i`, and `p(0).n(end)` is
/// `t_0` (e2e/benchmark_jennings_test.py, A-20).
fn horizon_point(pos: Pos, n: usize, nodes: usize) -> Result<HorizonPoint, String> {
    let i = match pos.0 {
        PosIdx::End => n,
        PosIdx::At(i) => i,
    };
    let j = match pos.1 {
        PosIdx::End => nodes,
        PosIdx::At(j) => j,
    };
    if i > n {
        return Err(format!(
            "step {i} is past the last step of the horizon ({n})"
        ));
    }
    if j == 0 || j > nodes {
        return Err(format!("node {j} is outside 1..={nodes} (NODES)"));
    }
    if j == nodes {
        Ok(HorizonPoint::Grid(i))
    } else if i == 0 {
        Err(format!("step 0 has only its end node (got node {j})"))
    } else if j == 1 {
        Ok(HorizonPoint::Grid(i - 1))
    } else {
        Ok(HorizonPoint::Interior {
            interval: i,
            node: j - 1,
        })
    }
}

/// The value array index that `Connection(x, value, pos1)` writes into GEKKO's csv
/// (`_override_csv` in gekko.py: `None` → 0, `end` → the last time point, `i` → `i`).
fn override_index(pos: Option<Pos>, n_time: usize) -> usize {
    match pos {
        None => 0,
        Some((PosIdx::End, _)) => n_time.saturating_sub(1),
        Some((PosIdx::At(i), _)) => i,
    }
}

/// `e` with the values that numeric connections write into GEKKO's csv (A-20).
fn with_overrides(e: &RawEntity, ov: &[(usize, f64)], dynamic: bool, n_time: usize) -> RawEntity {
    let mut e = e.clone();
    if ov.is_empty() {
        return e;
    }
    if !dynamic {
        if let Some(&(_, v)) = ov.iter().rev().find(|(i, _)| *i == 0) {
            e.value = RawValue::Scalar(v);
        }
        return e;
    }
    let mut a = match &e.value {
        RawValue::Scalar(v) => vec![*v; n_time],
        RawValue::Array(a) if a.len() == 1 => vec![a[0]; n_time],
        RawValue::Array(a) => a.clone(),
        RawValue::Symbolic(_) => return e,
    };
    for &(i, v) in ov {
        if let Some(x) = a.get_mut(i) {
            *x = v;
        }
    }
    e.value = RawValue::Array(a);
    e
}

/// Merged variables from `Connection(a, b)` between two `m.Var`s, as `(alias, target)` with
/// chains resolved to the first variable (A-14). Invalid connections are left to [`lower`].
pub fn connection_aliases(raw: &RawModel) -> Vec<(String, String)> {
    let is_var: std::collections::HashSet<&str> = raw
        .variables
        .iter()
        .filter(|v| v.class == EntityClass::Var)
        .map(|v| v.name.as_str())
        .collect();
    let mut parent: HashMap<String, String> = HashMap::new();
    let find = |parent: &HashMap<String, String>, mut n: String| {
        while let Some(p) = parent.get(&n) {
            n = p.clone();
        }
        n
    };
    for c in &raw.connections {
        if let Conn::Alias(a, b) = parse_connection(c) {
            if !is_var.contains(a.as_str()) || !is_var.contains(b.as_str()) {
                continue;
            }
            let (ra, rb) = (find(&parent, a), find(&parent, b));
            if ra != rb {
                parent.insert(rb, ra);
            }
        }
    }
    let mut out: Vec<(String, String)> = parent
        .keys()
        .map(|k| (k.clone(), find(&parent, k.clone())))
        .collect();
    out.sort();
    out
}

/// What `lower` derives from the model as a whole: the mode and the size of the horizon.
#[derive(Clone, Copy)]
struct Setting {
    imode: i64,
    dynamic: bool,
    first_solve: bool,
    n_time: usize,
    /// Whether entity values are arrays (dynamic modes and IMODE 2) and how many points they have.
    arrays: bool,
    n_pts: usize,
}

/// GEKKO objects (`raw.objects`) with the connections that bind their ports, and the
/// connection data the later stages need.
struct Objects<'a> {
    /// `sum` objects (y = Σ xᵢ) and their port bindings: x[1..n] and y.
    sums: Vec<(String, usize)>,
    ports: HashMap<String, (Vec<Vec<String>>, Vec<String>)>,
    /// `periodic` objects (x(t_N) = x(t_0), dynamic only) and the variables connected to them.
    periodic: BTreeMap<String, Vec<String>>,
    /// `lti` objects (m.state_space) with their (port, index, variable) connections.
    lti: BTreeMap<String, Vec<(char, usize, String)>>,
    /// `sign` objects (m.sign2) with their x and y connections.
    signs: BTreeMap<String, (Vec<String>, Vec<String>)>,
    /// `cspline`, `pwl` and `bspline` objects: attribute name → connected variables.
    splines: BTreeMap<String, (SplineKind, HashMap<String, Vec<String>>)>,
    /// `vsum`, `max`, `min` and `abs` objects (A-37): attribute name → connected variables.
    ported: BTreeMap<String, (PortKind, HashMap<String, Vec<String>>)>,
    /// `arx` objects (A-38): (port 'u' or 'y', index from 1, connected variable).
    arxs: BTreeMap<String, Vec<(char, usize, String)>>,
    /// `axb` and `qobj` objects (A-41): x[i] index from 1 → connected entity.
    linear: BTreeMap<String, (LinearKind, Vec<(usize, String)>)>,
    /// Values that `Connection(x, value)` writes, and parameters freed over the whole horizon.
    overrides: HashMap<String, Vec<(usize, f64)>>,
    freed: std::collections::HashSet<String>,
    conns: Vec<Conn>,
    var_class: HashMap<&'a str, EntityClass>,
    aliases: HashMap<String, String>,
}

/// The model being built, its symbol table and the diagnostics collected so far.
struct Lowering {
    b: ModelBuilder,
    syms: HashMap<String, Sym>,
    diags: Vec<Diagnostic>,
}

/// Add a name to the symbol table; a name used twice is a diagnostic.
fn define(
    syms: &mut HashMap<String, Sym>,
    diags: &mut Vec<Diagnostic>,
    name: &str,
    s: Sym,
    what: &str,
) {
    if syms.insert(name.to_string(), s).is_some() {
        diags.push(
            Diagnostic::new(
                ErrorKind::DuplicateName,
                format!("name '{name}' is used by more than one entity"),
            )
            .entity(format!("{what} {name}"))
            .remedy("give entities distinct name= arguments"),
        );
    }
}

/// Lower a raw GEKKO model to the IR.
///
/// The stages run in a fixed order, each adding to the model and the diagnostics: the order is
/// part of the result (entity ids, equation order), so it must not change (review R-23).
pub fn lower(raw: &RawModel, purpose: LowerPurpose) -> Result<Model, ModelError> {
    let mut diags: Vec<Diagnostic> = Vec::new();
    let s = model_checks(raw, &mut diags)?;
    let ob = collect_objects(raw, &s, &mut diags);
    if purpose == LowerPurpose::Solve && SHOOTING_IMODES.contains(&imode(raw)) {
        shooting_settings(raw, &mut diags);
    } else if purpose == LowerPurpose::Solve {
        // APOPT's minlp_* options drive the integer search (A-39); anything else is reported.
        minlp_settings(raw, &mut diags);
    }
    let mut lw = Lowering {
        b: ModelBuilder::new(),
        syms: HashMap::new(),
        diags,
    };
    define_entities(&mut lw, raw, &s, &ob);
    apply_connections(&mut lw, raw, &s, &ob);
    pin_periodic(&mut lw, &s, &ob);
    lower_intermediates(&mut lw, raw, &s);
    lower_equations(&mut lw, raw, &s);
    expand_sums(&mut lw, &ob);
    expand_state_space(&mut lw, raw, &ob);
    expand_signs(&mut lw, &s, &ob);
    expand_splines(&mut lw, raw, &s, &ob);
    expand_ported(&mut lw, &s, &ob);
    expand_arx(&mut lw, raw, &ob);
    expand_linear(&mut lw, raw, &ob);
    lower_objectives(&mut lw, raw, &s);
    let Lowering { b, diags, .. } = lw;
    if diags.is_empty() {
        Ok(b.finish())
    } else {
        Err(ModelError { diagnostics: diags })
    }
}

/// Model-level checks and the mode and horizon of the model.
fn model_checks(raw: &RawModel, diags: &mut Vec<Diagnostic>) -> Result<Setting, ModelError> {
    // ---- model-level checks ---------------------------------------------------------------
    if raw.schema_version != RAW_SCHEMA_VERSION {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "raw model schema '{}' is not '{RAW_SCHEMA_VERSION}'",
                raw.schema_version
            ),
        )
        .into());
    }
    if raw.remote {
        diags.push(
            unsupported(
                "GEKKO(remote=True) models are rejected: the GEKKO constructor already contacted the APMonitor server",
                "model.remote_true",
            )
            .remedy("create the model with GEKKO(remote=False)"),
        );
    }
    for (i, r) in raw.raw_apm.iter().enumerate() {
        diags.push(
            unsupported("raw APMonitor text (m.Raw) is never supported", "model.raw")
                .entity(format!("raw line {}", i + 1))
                .at(r.clone(), None),
        );
    }
    if !raw.compounds.is_empty() {
        diags.push(unsupported(
            "chemical compounds are not supported",
            "model.compounds",
        ));
    }
    let imode = raw
        .global_options
        .get("IMODE")
        .and_then(OptionValue::as_f64)
        .unwrap_or(3.0) as i64;
    // IMODE 7, 8 and 9 build the IMODE 4, 5 and 6 problems; the binding integrates them or
    // solves them by shooting instead of on the whole horizon at once (shooting.md, A-35, A-36).
    shooting_integer_check(raw, imode, diags);
    shooting_pin_check(raw, imode, diags);
    let imode = if SHOOTING_IMODES.contains(&imode) {
        imode - 3
    } else {
        imode
    };
    let dynamic = !STEADY_IMODES.contains(&imode);
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    let n_time = raw.time.as_ref().map_or(0, Vec::len);
    if dynamic && SUPPORTED_IMODES.contains(&imode) && n_time < 2 {
        diags.push(
            Diagnostic::new(
                ErrorKind::InvalidModel,
                format!("IMODE={imode} needs m.time with at least 2 points, got {n_time}"),
            )
            .entity("m.time"),
        );
    }
    // IMODE 2: one copy of the model per data row; arrays give one value per row (gk_write_files:
    // all arrays have one length, scalars apply to every row).
    let n_rows = if imode == 2 { data_rows(raw) } else { 0 };
    let (arrays, n_pts) = if dynamic {
        (true, n_time)
    } else {
        (imode == 2, n_rows)
    };
    estimation_options(raw, imode, diags);
    if !SUPPORTED_IMODES.contains(&imode) {
        diags.push(
            unsupported(
                format!("IMODE={imode} is not supported yet (supported: 1 to 9)"),
                &format!("imode.{imode}"),
            )
            .entity("m.options.IMODE"),
        );
    }
    // SENSITIVITY=1: the adapter writes APMonitor's sensitivity files after a steady-state solve
    // (A-44). APMonitor numbers the rows of IMODE 2 and the dynamic modes by its own
    // discretization, so those are rejected before solving.
    if global(raw, "SENSITIVITY").unwrap_or(0.0) != 0.0 && !matches!(imode, 1 | 3) {
        diags.push(
            unsupported(
                format!("SENSITIVITY=1 is supported only in IMODE 1 and 3, not IMODE {imode}"),
                "opt.sensitivity",
            )
            .entity("m.options.SENSITIVITY"),
        );
    }
    Ok(Setting {
        imode,
        dynamic,
        first_solve,
        n_time,
        arrays,
        n_pts,
    })
}

/// Objects and connections (contracts §7–§8): which objects exist and what their ports are
/// connected to.
fn collect_objects<'a>(raw: &'a RawModel, s: &Setting, diags: &mut Vec<Diagnostic>) -> Objects<'a> {
    let Setting {
        dynamic, n_time, ..
    } = *s;
    // ---- objects and connections (contracts §7–§8) ------------------------------------------
    // Supported: `sum` objects (y = Σ xᵢ) and `Connection(a, b)` between two m.Var (A-14).
    let mut sums: Vec<(String, usize)> = Vec::new();
    // `periodic` objects (x(t_N) = x(t_0), dynamic only) and the variables connected to them.
    let mut periodic: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    // `lti` objects (m.state_space) with their (port, index, variable) connections.
    let mut lti: std::collections::BTreeMap<String, Vec<(char, usize, String)>> =
        Default::default();
    // `sign` objects (m.sign2: y = sign(x) by complementarity) with their x and y connections.
    let mut signs: std::collections::BTreeMap<String, (Vec<String>, Vec<String>)> =
        Default::default();
    // `cspline` (y = S(x)), `pwl` (y = L(x)) and `bspline` (z = S(x, y)) objects with their
    // ports (A-29, A-32, A-30):
    // attribute name → connected variables.
    let mut splines: std::collections::BTreeMap<
        String,
        (SplineKind, HashMap<String, Vec<String>>),
    > = Default::default();
    // `vsum`, `max`, `min` and `abs` objects (m.vsum, m.max2, m.min2, m.abs2; A-37).
    let mut ported: std::collections::BTreeMap<String, (PortKind, HashMap<String, Vec<String>>)> =
        Default::default();
    // `arx` objects (m.arx; A-38) with their (port, index, variable) connections.
    let mut arxs: BTreeMap<String, Vec<(char, usize, String)>> = Default::default();
    // `axb` (A x = b, ≤, ≥) and `qobj` (½ xᵀA x + bᵀx) objects with their x[i] bindings (A-41).
    let mut linear: BTreeMap<String, (LinearKind, Vec<(usize, String)>)> = Default::default();
    let mut unsupported_objects: Vec<String> = Vec::new();
    for o in &raw.objects {
        let (name, ty) = o
            .split_once('=')
            .map(|(a, b)| (a.trim(), b.trim()))
            .unwrap_or((o.as_str(), "?"));
        let ty_base = ty.split('(').next().unwrap_or(ty).trim();
        let arg = ty
            .strip_prefix(ty_base)
            .map(str::trim)
            .and_then(|t| t.strip_prefix('('))
            .and_then(|t| t.strip_suffix(')'))
            .and_then(|t| t.trim().parse::<usize>().ok());
        match (ty_base, arg) {
            ("sum", Some(n)) => sums.push((name.to_string(), n)),
            ("lti", None) if dynamic => {
                lti.insert(name.to_string(), Vec::new());
            }
            ("sign", None) => {
                signs.insert(name.to_string(), (Vec::new(), Vec::new()));
            }
            ("periodic", None) if dynamic => {
                periodic.insert(name.to_string(), Vec::new());
            }
            ("cspline", None) => {
                splines.insert(name.to_string(), (SplineKind::Cubic, HashMap::new()));
            }
            ("bspline", None) => {
                splines.insert(name.to_string(), (SplineKind::BSpline, HashMap::new()));
            }
            ("pwl", None) => {
                splines.insert(name.to_string(), (SplineKind::Linear, HashMap::new()));
            }
            ("axb", None) => {
                linear.insert(name.to_string(), (LinearKind::Axb, Vec::new()));
            }
            ("qobj", None) => {
                linear.insert(name.to_string(), (LinearKind::Qobj, Vec::new()));
            }
            ("arx", None) if dynamic => {
                arxs.insert(name.to_string(), Vec::new());
            }
            ("arx", None) => {
                unsupported_objects.push(name.to_string());
                diags.push(
                    unsupported(
                        format!("GEKKO object '{name}' (arx) is a discrete-time model and needs a time horizon (IMODE 4 to 6)"),
                        "obj.arx",
                    )
                    .entity(format!("object {name}")),
                );
            }
            ("vsum", None) if dynamic => {
                unsupported_objects.push(name.to_string());
                diags.push(
                    unsupported(
                        format!("GEKKO object '{name}' (vsum) is supported only in IMODE 1, 2 and 3: a sum over the time horizon is not defined (APMonitor 1.0.3 itself stops on it in IMODE 4 to 7, A-37)"),
                        "obj.vsum",
                    )
                    .entity(format!("object {name}")),
                );
            }
            ("vsum", None) => {
                ported.insert(name.to_string(), (PortKind::VSum, HashMap::new()));
            }
            ("max", None) => {
                ported.insert(name.to_string(), (PortKind::Max, HashMap::new()));
            }
            ("min", None) => {
                ported.insert(name.to_string(), (PortKind::Min, HashMap::new()));
            }
            ("abs", None) => {
                ported.insert(name.to_string(), (PortKind::Abs, HashMap::new()));
            }
            _ => {
                unsupported_objects.push(name.to_string());
                diags.push(
                    unsupported(
                        format!("GEKKO object '{name}' of type '{ty_base}' is not supported yet"),
                        object_feature(ty_base),
                    )
                    .entity(format!("object {name}")),
                );
            }
        }
    }
    let var_class: HashMap<&str, EntityClass> = raw
        .variables
        .iter()
        .chain(&raw.parameters)
        .map(|e| (e.name.as_str(), e.class))
        .collect();
    let aliases: HashMap<String, String> = connection_aliases(raw).into_iter().collect();
    // Port bindings per sum object: x[1..n] and y.
    let mut ports: HashMap<String, (Vec<Vec<String>>, Vec<String>)> = sums
        .iter()
        .map(|(name, n)| (name.clone(), (vec![Vec::new(); *n], Vec::new())))
        .collect();
    let conns: Vec<Conn> = raw
        .connections
        .iter()
        .map(|c| parse_connection(c))
        .collect();
    // Values that `Connection(x, value)` writes into GEKKO's csv, and parameters freed over the
    // whole horizon (`m.free(p)`), which become variables (A-20).
    let mut overrides: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
    let mut freed: std::collections::HashSet<String> = std::collections::HashSet::new();
    for conn in &conns {
        if let Conn::Pin { name, pos, action } = conn {
            match action {
                PinAction::Value(v) => overrides
                    .entry(name.clone())
                    .or_default()
                    .push((override_index(*pos, n_time), *v)),
                PinAction::Calculated
                    if pos.is_none()
                        && var_class.get(name.as_str()) == Some(&EntityClass::Param) =>
                {
                    freed.insert(name.clone());
                }
                _ => {}
            }
        }
    }
    for (c, conn) in raw.connections.iter().zip(&conns) {
        let bad = |msg: String| {
            Diagnostic::new(ErrorKind::InvalidModel, msg)
                .entity("connection")
                .at(c.clone(), None)
        };
        match conn.clone() {
            Conn::Alias(a, b) => {
                let ca = var_class.get(a.as_str()).copied();
                let cb = var_class.get(b.as_str()).copied();
                match (ca, cb) {
                    (Some(EntityClass::Var), Some(EntityClass::Var)) => {}
                    (None, _) | (_, None) => {
                        let n = if ca.is_none() { &a } else { &b };
                        diags.push(
                            Diagnostic::new(
                                ErrorKind::UnknownName,
                                format!("connection refers to unknown variable '{n}'"),
                            )
                            .entity("connection")
                            .at(c.clone(), None),
                        );
                    }
                    _ => diags.push(
                        unsupported(
                            "Connection(a, b) is supported only between two m.Var (not parameters, FV/MV or SV/CV)",
                            "conn.alias",
                        )
                        .entity("connection")
                        .at(c.clone(), None),
                    ),
                }
            }
            Conn::Object { objects, port } => {
                if objects.iter().any(|o| unsupported_objects.contains(o)) {
                    continue; // the object itself is already reported as unsupported
                }
                if let [o] = objects.as_slice() {
                    if let Some(binds) = lti.get_mut(o) {
                        let parsed = port.as_ref().and_then(|(var, _, attr)| {
                            let (kind, rest) = attr.split_once('[')?;
                            let i = rest.strip_suffix(']')?.parse::<usize>().ok()?;
                            let kind = match kind {
                                "x" => 'x',
                                "u" => 'u',
                                "y" => 'y',
                                _ => return None,
                            };
                            Some((kind, i, var.clone()))
                        });
                        match parsed {
                            Some(b) => binds.push(b),
                            None => diags.push(bad(format!(
                                "state-space objects are connected only as 'v = {o}.x[i]', '{o}.u[i]' or '{o}.y[i]'"
                            ))),
                        }
                        continue;
                    }
                    if let Some((xs, ys)) = signs.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if attr == "x" => xs.push(var),
                            Some((var, _, attr)) if attr == "y" => ys.push(var),
                            _ => diags.push(bad(format!(
                                "sign objects are connected only as 'v = {o}.x' or 'v = {o}.y'"
                            ))),
                        }
                        continue;
                    }
                    if let Some((kind, binds)) = linear.get_mut(o) {
                        // 'v = o.x[i]' (gekko.py axb, qobj).
                        let parsed = port.as_ref().and_then(|(var, _, attr)| {
                            let i = attr
                                .strip_prefix("x[")?
                                .strip_suffix(']')?
                                .parse::<usize>()
                                .ok()?;
                            Some((i, var.clone()))
                        });
                        match parsed {
                            Some(b) => binds.push(b),
                            None => diags.push(bad(format!(
                                "{} objects are connected only as 'v = {o}.x[i]'",
                                kind.gekko()
                            ))),
                        }
                        continue;
                    }
                    if let Some(binds) = arxs.get_mut(o) {
                        // 'v = o.u', 'o.u[i]', 'o.y', 'o.y[i]' (gekko.py arx).
                        let parsed = port.as_ref().and_then(|(var, _, attr)| {
                            let (kind, rest) = attr.split_at(attr.len().min(1));
                            let kind = match kind {
                                "u" => 'u',
                                "y" => 'y',
                                _ => return None,
                            };
                            let i = if rest.is_empty() {
                                1
                            } else {
                                rest.strip_prefix('[')?
                                    .strip_suffix(']')?
                                    .parse::<usize>()
                                    .ok()?
                            };
                            Some((kind, i, var.clone()))
                        });
                        match parsed {
                            Some(b) => binds.push(b),
                            None => diags.push(bad(format!(
                                "arx objects are connected only as 'v = {o}.u[i]' or 'v = {o}.y[i]'"
                            ))),
                        }
                        continue;
                    }
                    if let Some((kind, binds)) = ported.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if kind.ports().contains(&attr.as_str()) => {
                                binds.entry(attr.clone()).or_default().push(var.clone())
                            }
                            _ => diags.push(bad(format!(
                                "{} objects are connected only as {}",
                                kind.gekko(),
                                kind.ports()
                                    .iter()
                                    .map(|a| format!("'v = {o}.{a}'"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))),
                        }
                        continue;
                    }
                    if let Some((kind, binds)) = splines.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if kind.ports().contains(&attr.as_str()) => {
                                binds.entry(attr.clone()).or_default().push(var.clone())
                            }
                            _ => diags.push(bad(format!(
                                "{} objects are connected only as {}",
                                kind.gekko(),
                                kind.ports()
                                    .iter()
                                    .map(|a| format!("'v = {o}.{a}'"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))),
                        }
                        continue;
                    }
                    if let Some(xs) = periodic.get_mut(o) {
                        match port {
                            Some((var, _, attr)) if attr == "x" => xs.push(var),
                            _ => diags.push(bad(format!(
                                "periodic objects are connected only as 'v = {o}.x'"
                            ))),
                        }
                        continue;
                    }
                }
                if let Some(o) = objects.iter().find(|o| !ports.contains_key(o.as_str())) {
                    diags.push(bad(format!("connection to unknown object '{o}'")));
                    continue;
                }
                let Some((var, obj, attr)) = port else {
                    diags.push(bad(
                        "sum objects are connected only as 'v = sum_k.x[i]' or 'v = sum_k.y'"
                            .into(),
                    ));
                    continue;
                };
                if !var_class.contains_key(var.as_str()) {
                    diags.push(
                        Diagnostic::new(
                            ErrorKind::UnknownName,
                            format!("connection refers to unknown variable '{var}'"),
                        )
                        .entity("connection")
                        .at(c.clone(), None),
                    );
                    continue;
                }
                let (xs, ys) = ports.get_mut(obj.as_str()).expect("checked above");
                let index = attr
                    .strip_prefix("x[")
                    .and_then(|t| t.strip_suffix(']'))
                    .and_then(|t| t.parse::<usize>().ok());
                match (attr.as_str(), index) {
                    ("y", _) => ys.push(var),
                    (_, Some(i)) if (1..=xs.len()).contains(&i) => xs[i - 1].push(var),
                    (_, Some(i)) => diags.push(bad(format!(
                        "object '{obj}' has inputs x[1]..x[{}], got x[{i}]",
                        xs.len()
                    ))),
                    _ => diags.push(bad(format!("sum object '{obj}' has no attribute '{attr}'"))),
                }
            }
            Conn::Pin { .. } | Conn::Tie { .. } => {} // after the symbol table
            Conn::Malformed => diags.push(bad("unrecognized connection string".into())),
        }
    }
    Objects {
        sums,
        ports,
        periodic,
        lti,
        signs,
        splines,
        ported,
        arxs,
        linear,
        overrides,
        freed,
        conns,
        var_class,
        aliases,
    }
}

/// Constants, parameters and variables, in declaration order, and the aliases of connected
/// variables.
fn define_entities(lw: &mut Lowering, raw: &RawModel, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        imode,
        dynamic,
        first_solve,
        n_time,
        arrays,
        n_pts,
        ..
    } = *s;
    let Objects {
        overrides,
        freed,
        aliases,
        ..
    } = ob;
    // ---- symbol table -----------------------------------------------------------------------

    for c in &raw.constants {
        let value = match &c.expr {
            None => c.value,
            Some(text) => {
                // A constant defined by an expression of earlier constants: fold it.
                let label = format!("constant {}", c.name);
                let folded = parse_expression(text)
                    .map_err(|d| d.entity(label.clone()))
                    .and_then(|(ast, root)| {
                        resolve(&ast, root, syms, b, text, &label, false)
                    })
                    .and_then(|e| match b.model().exprs.node(e) {
                        gekko_rs_core::Node::Const(v) => Ok(v),
                        _ => Err(Diagnostic::new(
                            ErrorKind::InvalidModel,
                            "a constant's value must be a number or an expression of earlier constants",
                        )
                        .entity(label.clone())
                        .at(text.clone(), None)),
                    });
                match folded {
                    Ok(v) => v,
                    Err(d) => {
                        diags.push(d);
                        0.0
                    }
                }
            }
        };
        b.constant(&c.name, value);
        define(syms, diags, &c.name, Sym::Const(value), "constant");
    }
    let no_overrides = Vec::new();
    for p in &raw.parameters {
        let ov = overrides.get(p.name.as_str()).unwrap_or(&no_overrides);
        let p = &with_overrides(
            &cycled(raw, p, imode, n_time, first_solve),
            ov,
            dynamic,
            n_time,
        );
        let value = entity_scalar(p, imode, diags);
        check_entity(p, imode, diags);
        if freed.contains(p.name.as_str()) {
            // m.free(p): the solver computes the parameter at every point (A-20).
            check_bounds(p, diags);
            let id = b.variable(&p.name, value, p.lower, p.upper);
            if let Some(t) = trajectory(p, arrays, n_pts, diags) {
                b.set_variable_values(id, t);
            }
            define(syms, diags, &p.name, Sym::Var(id), "parameter");
        } else if let Some(spec) = dynamic_decision(raw, p, imode) {
            // IMODE 6: an FV or MV with STATUS=1 is chosen by the optimizer.
            check_bounds(p, diags);
            let id = b.parameter(&p.name, value, p.lower, p.upper);
            if let Some(t) = trajectory(p, arrays, n_pts, diags) {
                b.set_parameter_values(id, t);
            }
            b.set_parameter_role(id, ParameterRole::Decision(spec));
            if p.integer {
                b.integer(PinTarget::Parameter(id));
            }
            define(syms, diags, &p.name, Sym::Param(id), "parameter");
        } else if is_decision_fv(p, imode) && cold_start(raw) == 0 {
            // IMODE 3: an FV or MV with STATUS=1 is a single decision value (contracts §13 A-11),
            // moved at most DMAX from its value (APMonitor probe 2026-12-11; DCOST and COST have
            // no effect in steady state; A-43).
            check_bounds(p, diags);
            let (mut lower, mut upper) = (p.lower, p.upper);
            if let Some(d) = opt(p, "DMAX").filter(|d| *d < 1e20) {
                let d = d.abs();
                lower = Some(lower.map_or(value - d, |l| l.max(value - d)));
                upper = Some(upper.map_or(value + d, |u| u.min(value + d)));
            }
            let id = b.variable(&p.name, value, lower, upper);
            if p.integer {
                b.integer(PinTarget::Variable(id));
            }
            define(syms, diags, &p.name, Sym::Var(id), "parameter");
        } else {
            let id = b.parameter(&p.name, value, p.lower, p.upper);
            let traj = trajectory(p, arrays, n_pts, diags);
            if imode == 5 && p.class == EntityClass::MV && dynamic {
                let vals = match &traj {
                    Some(Values::Trajectory(v)) => v.clone(),
                    _ => vec![value; n_pts],
                };
                let c = fixed_mv_move_cost(raw, p, &vals, imode);
                if c != 0.0 {
                    b.objective_constant(
                        c,
                        origin(format!("{} move cost (fixed)", p.name), Some("DCOST")),
                    );
                }
            }
            if let Some(t) = traj {
                b.set_parameter_values(id, t);
            }
            define(syms, diags, &p.name, Sym::Param(id), "parameter");
        }
    }
    for v in &raw.variables {
        let ov = overrides.get(v.name.as_str()).unwrap_or(&no_overrides);
        let v = &with_overrides(
            &cycled(raw, v, imode, n_time, first_solve),
            ov,
            dynamic,
            n_time,
        );
        let value = entity_scalar(v, imode, diags);
        check_entity(v, imode, diags);
        if aliases.contains_key(&v.name) {
            // Merged into its target by Connection (A-14): no variable of its own.
            continue;
        }
        if let (Some(l), Some(u)) = (v.lower, v.upper) {
            if l > u {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("lower bound {l} exceeds upper bound {u}"),
                    )
                    .entity(format!("variable {}", v.name)),
                );
            }
        }
        let id = b.variable(&v.name, value, v.lower, v.upper);
        if v.integer {
            b.integer(PinTarget::Variable(id));
        }
        if let Some(t) = trajectory(v, arrays, n_pts, diags) {
            b.set_variable_values(id, t);
        }
        if let (Some(spec), false) = (dynamic_control(raw, v, imode), dynamic) {
            // IMODE 3: a CV with STATUS=1 adds its set-point terms at the one point (A-45).
            steady_control(b, &v.name, id, &spec);
        } else if let Some(mut spec) = dynamic_control(raw, v, imode) {
            // IMODE 6: a CV with STATUS=1 adds set-point objective terms.
            spec.bias = cv_bias(v, first_solve);
            if spec.tr_init == 1 && !first_solve && cold_start(raw) == 0 {
                spec.tr_start = raw.reference_starts.get(&v.name).copied();
            }
            b.set_control(id, spec);
        }
        if let Some(spec) = estimate_spec(raw, v, imode) {
            // IMODE 2 and 5: a CV with FSTATUS=1 is fitted to its values (estimation.md).
            // The CV's values are both its measurements and the prior model values (A-24;
            // hw_HIV_test.py's APMonitor objective is (WMEAS + WMODEL) Σ (y − ŷ)²).
            match measurements(v, n_pts) {
                Some(prior) => {
                    let (window, prior) =
                        measurement_window(raw, v, prior, imode, first_solve, nodes_of(raw));
                    b.set_estimate(id, spec, window, prior)
                }
                None => diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!(
                            "the measurements of a CV need one value per {}",
                            if dynamic { "time point" } else { "data row" }
                        ),
                    )
                    .entity(format!("variable {}", v.name)),
                ),
            }
        }
        define(syms, diags, &v.name, Sym::Var(id), "variable");
    }
    for (alias, target) in aliases {
        if let Some(t) = syms.get(target).copied() {
            define(syms, diags, alias, t, "variable");
        }
    }
}

/// Fix, free and position connections (A-20).
fn apply_connections(lw: &mut Lowering, raw: &RawModel, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        imode,
        dynamic,
        n_time,
        ..
    } = *s;
    let Objects {
        conns, var_class, ..
    } = ob;
    // ---- fix / free / position connections (A-20) ---------------------------------------------
    let nodes = global(raw, "NODES").unwrap_or(2.0).max(0.0) as usize;
    let raw_entity: HashMap<&str, &RawEntity> = raw
        .variables
        .iter()
        .chain(&raw.parameters)
        .map(|e| (e.name.as_str(), e))
        .collect();
    for (c, conn) in raw.connections.iter().zip(conns) {
        let here = |d: Diagnostic| d.entity("connection").at(c.clone(), None);
        // The entity a connection names and the horizon point of its position.
        let side = |name: &str,
                    pos: Option<Pos>,
                    diags: &mut Vec<Diagnostic>|
         -> Option<(PinTarget, HorizonPoint)> {
            let t = match syms.get(name) {
                Some(Sym::Var(id)) => PinTarget::Variable(*id),
                Some(Sym::Param(id)) => PinTarget::Parameter(*id),
                Some(_) => {
                    diags.push(here(Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("'{name}' is not a parameter or variable"),
                    )));
                    return None;
                }
                None => {
                    diags.push(here(Diagnostic::new(
                        ErrorKind::UnknownName,
                        format!("connection refers to unknown variable '{name}'"),
                    )));
                    return None;
                }
            };
            let at = match pos {
                None => HorizonPoint::All,
                Some(_) if !dynamic => {
                    diags.push(here(unsupported(
                        format!("a position on '{name}' needs a time horizon (a dynamic IMODE)"),
                        "conn.position",
                    )));
                    return None;
                }
                Some(p) => match horizon_point(p, n_time.saturating_sub(1), nodes) {
                    Ok(h) => h,
                    Err(msg) => {
                        diags.push(here(Diagnostic::new(
                            ErrorKind::InvalidModel,
                            format!("'{name}': {msg}"),
                        )));
                        return None;
                    }
                },
            };
            Some((t, at))
        };
        if imode == 2 && matches!(conn, Conn::Pin { .. } | Conn::Tie { .. }) {
            diags.push(here(unsupported(
                "fix, free and position connections are not supported in IMODE 2",
                "conn.imode2",
            )));
            continue;
        }
        match conn {
            Conn::Pin { name, pos, action } => {
                let class = var_class.get(name.as_str()).copied();
                if *action == PinAction::Calculated
                    && pos.is_none()
                    && matches!(class, Some(EntityClass::FV | EntityClass::MV))
                {
                    diags.push(here(
                        unsupported(
                            format!("m.free on the FV/MV '{name}' over the whole horizon is not supported"),
                            "conn.free",
                        )
                        .remedy("set STATUS=1 to let the optimizer choose it"),
                    ));
                    continue;
                }
                let Some((target, at)) = side(name, *pos, diags) else {
                    continue;
                };
                let pin = match action {
                    PinAction::Value(v) => Pin::Fix {
                        target,
                        at,
                        value: Some(*v),
                    },
                    PinAction::Fixed => Pin::Fix {
                        target,
                        at,
                        value: None,
                    },
                    PinAction::Calculated => Pin::Free { target, at },
                };
                if dynamic {
                    b.pin(pin);
                } else {
                    static_pin(b, &pin, raw_entity.get(name.as_str()).copied());
                }
            }
            Conn::Tie { a, b: rhs } => {
                let mut ok = true;
                for (name, pos) in [a, rhs] {
                    let class = var_class.get(name.as_str()).copied();
                    if pos.is_none() && class.is_some() && class != Some(EntityClass::FV) {
                        diags.push(here(unsupported(
                            format!("'{name}' is tied to one point of the horizon without a position of its own; only an FV can be (gekko.py Connection)"),
                            "conn.position",
                        )));
                        ok = false;
                    }
                }
                let sa = side(&a.0, a.1, diags);
                let sb = side(&rhs.0, rhs.1, diags);
                if let (true, Some(sa), Some(sb)) = (ok, sa, sb) {
                    b.pin(Pin::Equal {
                        a: sa,
                        b: sb,
                        origin: origin(format!("connection {c}"), Some(c)),
                    });
                }
            }
            _ => {}
        }
    }
}

/// Periodic objects.
fn pin_periodic(lw: &mut Lowering, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting { n_time, .. } = *s;
    let Objects { periodic, .. } = ob;
    // ---- periodic objects: x(t_N) = x(t_0), the initial value staying as it is (gekko.py
    // `periodic`; periodic_test.py and Energy_Dispatch.ipynb end where they start) -------------
    for (name, xs) in periodic {
        let label = format!("object {name}");
        let target = match xs.as_slice() {
            [v] => match syms.get(v.as_str()) {
                Some(Sym::Var(id)) => Some(PinTarget::Variable(*id)),
                Some(Sym::Param(id)) => Some(PinTarget::Parameter(*id)),
                _ => None,
            },
            _ => None,
        };
        match target {
            Some(t) => b.pin(Pin::Equal {
                a: (t, HorizonPoint::Grid(n_time.saturating_sub(1))),
                b: (t, HorizonPoint::Grid(0)),
                origin: origin(label, Some(&format!("{}(end) = {}(0)", xs[0], xs[0]))),
            }),
            None => diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!(
                        "periodic object '{name}' must be connected to exactly one parameter or variable, found {}",
                        xs.len()
                    ),
                )
                .entity(label),
            ),
        }
    }
}

/// Intermediates.
fn lower_intermediates(lw: &mut Lowering, raw: &RawModel, s: &Setting) {
    let Lowering { b, syms, diags } = lw;
    let Setting { dynamic, .. } = *s;
    // ---- intermediates (in declaration order; may reference earlier ones) -------------------
    for it in &raw.intermediates {
        let label = format!("intermediate {}", it.name);
        match parse_expression(&it.expr) {
            Ok((ast, root)) => match resolve(&ast, root, syms, b, &it.expr, &label, dynamic) {
                Ok(e) => {
                    b.intermediate(&it.name, e);
                    define(syms, diags, &it.name, Sym::Inter(e), "intermediate");
                }
                Err(d) => diags.push(d),
            },
            Err(d) => diags.push(d.entity(label)),
        }
    }
}

/// Equations.
fn lower_equations(lw: &mut Lowering, raw: &RawModel, s: &Setting) {
    let Lowering { b, syms, diags } = lw;
    let Setting { dynamic, .. } = *s;
    // ---- equations ----------------------------------------------------------------------------
    for (k, src) in raw.equations.iter().enumerate() {
        let label = format!("equation {}", k + 1);
        let pe = match parse_equation(src) {
            Ok(pe) => pe,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let lhs = resolve(&pe.ast, pe.lhs, syms, b, src, &label, dynamic);
        let rhs = resolve(&pe.ast, pe.rhs, syms, b, src, &label, dynamic);
        match (lhs, rhs) {
            (Ok(l), Ok(r)) => {
                let o = origin(label.clone(), Some(src));
                // Strict inequalities are treated as non-strict (assumption A-1, ADR-0008).
                let upper = matches!(pe.rel, Rel::Le | Rel::Lt);
                if pe.rel != Rel::Eq && ELASTIC_IMODES.contains(&s.imode) {
                    if let Some((prod, up)) = product_row(b.model(), l, r, upper) {
                        let w = b.elastic_product(format!("{label}.elastic"), prod, up, o);
                        if s.arrays {
                            b.set_variable_values(w, Values::Trajectory(vec![0.0; s.n_pts]));
                        }
                        continue;
                    }
                }
                match pe.rel {
                    Rel::Eq => b.equal(l, r, o),
                    Rel::Le | Rel::Lt => b.less_equal(l, r, o),
                    Rel::Ge | Rel::Gt => b.greater_equal(l, r, o),
                };
            }
            (l, r) => {
                diags.extend(l.err());
                diags.extend(r.err());
            }
        }
    }
}

/// Modes where a product inequality `a · b ≤ 0` (or `≥ 0`) is solved in elastic form: the
/// dynamic optimization and estimation modes, simultaneous or by shooting
/// (docs/numerical/complementarity.md, "Product inequalities").
const ELASTIC_IMODES: [i64; 4] = [5, 6, 8, 9];

/// The inequality `l ≤ r` (`upper`) or `l ≥ r` as a product row: `Some((a · b, up))` when one
/// side is 0 and the other is a product `a · b` (or its negation) whose factors both depend on
/// something the solver moves (a variable, a derivative or a decision parameter) and on no
/// integer variable or parameter. `up` says whether the product is bounded above by 0. At a
/// point where both factors vanish the gradient of such a row is zero, so it has no bounded
/// multiplier; the elastic form gives it one.
fn product_row(m: &Model, l: ExprId, r: ExprId, upper: bool) -> Option<(ExprId, bool)> {
    use gekko_rs_core::expr::{BinaryOp, Node, UnaryOp};
    let is_zero = |e: ExprId| matches!(m.exprs.node(e), Node::Const(c) if c == 0.0);
    // `side ≤ 0` (up) or `side ≥ 0`.
    let (side, mut up) = if is_zero(r) {
        (l, upper)
    } else if is_zero(l) {
        (r, !upper)
    } else {
        return None;
    };
    let mut prod = side;
    if let Node::Unary(UnaryOp::Neg, inner) = m.exprs.node(side) {
        prod = inner;
        up = !up;
    }
    let Node::Binary(BinaryOp::Mul, a, b) = m.exprs.node(prod) else {
        return None;
    };
    let integer = |t: PinTarget| m.integers.contains(&t);
    let moves = |e: ExprId| {
        let mark = m.exprs.reachable(&[e]);
        let mut moved = false;
        for (i, node) in m.exprs.nodes().iter().enumerate() {
            if !mark[i] {
                continue;
            }
            match *node {
                Node::Var(v) | Node::Deriv(v) => {
                    if integer(PinTarget::Variable(v)) {
                        return false;
                    }
                    moved = true;
                }
                Node::Param(p) => {
                    if integer(PinTarget::Parameter(p)) {
                        return false;
                    }
                    if matches!(m.parameters[p].role, ParameterRole::Decision(_)) {
                        moved = true;
                    }
                }
                _ => {}
            }
        }
        moved
    };
    (moves(a) && moves(b)).then_some((prod, up))
}

/// Sum objects.
fn expand_sums(lw: &mut Lowering, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Objects { sums, ports, .. } = ob;
    // ---- sum objects: y = x[1] + ... + x[n] --------------------------------------------------
    for (name, _) in sums {
        let (xs, ys) = &ports[name.as_str()];
        let label = format!("object {name}");
        let one = |names: &[String], port: String, diags: &mut Vec<Diagnostic>| match names {
            [v] => Some(v.clone()),
            _ => {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!(
                            "port {port} of sum object '{name}' must be connected exactly once, found {}",
                            names.len()
                        ),
                    )
                    .entity(label.clone()),
                );
                None
            }
        };
        let y = one(ys, "y".into(), diags);
        let x: Vec<Option<String>> = xs
            .iter()
            .enumerate()
            .map(|(i, v)| one(v, format!("x[{}]", i + 1), diags))
            .collect();
        let (Some(y), Some(x)) = (y, x.into_iter().collect::<Option<Vec<String>>>()) else {
            continue;
        };
        let expr_of = |b: &mut ModelBuilder, n: &str| match syms.get(n) {
            Some(Sym::Var(id)) => Some(b.var(*id)),
            Some(Sym::Param(id)) => Some(b.param(*id)),
            Some(Sym::Const(v)) => Some(b.num(*v)),
            _ => None,
        };
        let mut total = b.num(0.0);
        let mut ok = true;
        for n in &x {
            match expr_of(b, n) {
                Some(e) => total = b.add(total, e),
                None => ok = false,
            }
        }
        match (ok, expr_of(b, &y)) {
            (true, Some(ye)) => {
                let src = format!("{y} = sum({})", x.join(", "));
                b.equal(ye, total, origin(label, Some(&src)));
            }
            _ => diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("sum object '{name}' is connected to something that is not a variable or parameter"),
                )
                .entity(label),
            ),
        }
    }
}

/// State-space objects.
fn expand_state_space(lw: &mut Lowering, raw: &RawModel, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Objects { lti, .. } = ob;
    // ---- state-space objects (m.state_space): E x' = A x + B u, y = C x + D u (ADR-0009) -----
    for (name, binds) in lti {
        let label = format!("object {name}");
        let err = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg).entity(label.clone());
        let ss = match StateSpace::read(name, &raw.object_files) {
            Ok(ss) => ss,
            Err(d) => {
                diags.push(d.entity(label.clone()));
                continue;
            }
        };
        if ss.discrete {
            diags.push(
                unsupported(
                    "discrete state-space objects (m.state_space(..., discrete=True)) are not supported yet",
                    "obj.state_space",
                )
                .entity(label.clone()),
            );
            continue;
        }
        // One connected entity per port.
        let mut port: HashMap<(char, usize), &str> = HashMap::new();
        let mut ok = true;
        for (kind, i, var) in binds {
            let size = match kind {
                'x' => ss.n,
                'u' => ss.m,
                _ => ss.p,
            };
            if *i == 0 || *i > size || port.insert((*kind, *i), var.as_str()).is_some() {
                diags.push(err(format!(
                    "port {kind}[{i}] is out of range 1..={size} or connected twice"
                )));
                ok = false;
            }
        }
        let expr_of = |b: &mut ModelBuilder, kind: char, i: usize| -> Option<ExprId> {
            match port.get(&(kind, i)).and_then(|v| syms.get(*v)) {
                Some(Sym::Var(id)) => Some(b.var(*id)),
                Some(Sym::Param(id)) if kind == 'u' => Some(b.param(*id)),
                Some(Sym::Const(v)) if kind == 'u' => Some(b.num(*v)),
                _ => None,
            }
        };
        let mut xs = Vec::new();
        let mut dxs = Vec::new();
        for i in 1..=ss.n {
            match port.get(&('x', i)).and_then(|v| syms.get(*v)) {
                Some(Sym::Var(id)) => {
                    xs.push(b.var(*id));
                    dxs.push(b.deriv(*id));
                }
                _ => ok = false,
            }
        }
        let us: Vec<Option<ExprId>> = (1..=ss.m).map(|i| expr_of(b, 'u', i)).collect();
        let ys: Vec<Option<ExprId>> = (1..=ss.p).map(|i| expr_of(b, 'y', i)).collect();
        let (Some(us), Some(ys), true) = (
            us.into_iter().collect::<Option<Vec<_>>>(),
            ys.into_iter().collect::<Option<Vec<_>>>(),
            ok,
        ) else {
            diags.push(err(format!(
                "state-space object '{name}' needs every x[i] connected to a variable, every u[i] to a parameter or variable and every y[i] to a variable"
            )));
            continue;
        };
        let lin = |b: &mut ModelBuilder, row: &[(usize, f64)], v: &[ExprId]| {
            let mut acc = b.num(0.0);
            for &(j, c) in row {
                let cj = b.num(c);
                let t = b.mul(cj, v[j]);
                acc = b.add(acc, t);
            }
            acc
        };
        for i in 0..ss.n {
            let lhs = match &ss.e {
                Some(e) => lin(b, &e[i], &dxs),
                None => dxs[i],
            };
            let ax = lin(b, &ss.a[i], &xs);
            let bu = lin(b, &ss.b[i], &us);
            let rhs = b.add(ax, bu);
            b.equal(
                lhs,
                rhs,
                origin(format!("{label} state {}", i + 1), Some("E x' = A x + B u")),
            );
        }
        for (l, &yl) in ys.iter().enumerate() {
            let cx = lin(b, &ss.c[l], &xs);
            let du = lin(b, &ss.d[l], &us);
            let rhs = b.add(cx, du);
            b.equal(
                yl,
                rhs,
                origin(format!("{label} output {}", l + 1), Some("y = C x + D u")),
            );
        }
    }
}

/// Sign objects.
fn expand_signs(lw: &mut Lowering, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        dynamic, n_time, ..
    } = *s;
    let Objects { signs, .. } = ob;
    // ---- sign objects (m.sign2): x = s_b − s_a, s_a, s_b ≥ 0, −1 ≤ y ≤ 1 and the complementarity
    // objective s_a (1 + y) + s_b (1 − y) (APMonitor's MPEC sign model, A-21) ---------------------
    for (name, (xs, ys)) in signs {
        let label = format!("object {name}");
        let one = |v: &[String]| match v {
            [n] => syms.get(n.as_str()).copied(),
            _ => None,
        };
        let (x, y) = match (one(xs), one(ys)) {
            (Some(x), Some(Sym::Var(y))) => (x, y),
            _ => {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("sign object '{name}' needs exactly one x (parameter or variable) and one y (variable)"),
                    )
                    .entity(label),
                );
                continue;
            }
        };
        let xe = match x {
            Sym::Var(id) => b.var(id),
            Sym::Param(id) => b.param(id),
            Sym::Const(v) => b.num(v),
            Sym::Inter(e) => e,
        };
        let yv = &b.model().variables[y];
        let (lo, hi) = (yv.lower.max(-1.0), yv.upper.min(1.0));
        b.set_variable_bounds(y, Some(lo), Some(hi));
        let sa = b.variable(format!("{name}.s_a"), 0.0, Some(0.0), None);
        let sb = b.variable(format!("{name}.s_b"), 0.0, Some(0.0), None);
        if dynamic {
            b.set_variable_values(sa, Values::Trajectory(vec![0.0; n_time]));
            b.set_variable_values(sb, Values::Trajectory(vec![0.0; n_time]));
        }
        let (ea, eb, ye) = (b.var(sa), b.var(sb), b.var(y));
        let diff = b.sub(eb, ea);
        b.equal(
            xe,
            diff,
            origin(label.clone(), Some(&format!("{} = s_b - s_a", xs[0]))),
        );
        let one_e = b.num(1.0);
        let up = b.add(one_e, ye);
        let dn = b.sub(one_e, ye);
        let ta = b.mul(ea, up);
        let tb = b.mul(eb, dn);
        let obj = b.add(ta, tb);
        b.objective(
            obj,
            Sense::Minimize,
            origin(label, Some("s_a*(1+y) + s_b*(1-y)")),
        );
    }
}

/// Spline objects.
fn expand_splines(lw: &mut Lowering, raw: &RawModel, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        dynamic, n_time, ..
    } = *s;
    let Objects { splines, .. } = ob;
    // ---- spline objects: y = S(x) (cspline A-29, pwl A-32), z = S(x, y) (bspline A-30; ADR-0015) -
    for (name, (kind, binds)) in splines {
        let label = format!("object {name}");
        let table = match kind.read(name, &raw.object_files, raw.natural_cspline) {
            Ok(t) => t,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let ports = kind.ports();
        let one = |a: &str| match binds.get(a).map(Vec::as_slice) {
            Some([n]) => syms.get(n.as_str()).copied().map(|s| (n.clone(), s)),
            _ => None,
        };
        let inputs: Vec<Option<(String, Sym)>> =
            ports[..ports.len() - 1].iter().map(|a| one(a)).collect();
        let output = one(ports[ports.len() - 1]);
        let (Some(inputs), Some((out_name, Sym::Var(out)))) =
            (inputs.into_iter().collect::<Option<Vec<_>>>(), output)
        else {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!(
                        "{} object '{name}' needs exactly one parameter or variable on each of {} and one variable on {}",
                        kind.gekko(),
                        ports[..ports.len() - 1].join(", "),
                        ports[ports.len() - 1]
                    ),
                )
                .entity(label),
            );
            continue;
        };
        let args: Vec<ExprId> = inputs
            .iter()
            .map(|(_, s)| match *s {
                Sym::Var(id) => b.var(id),
                Sym::Param(id) => b.param(id),
                Sym::Const(v) => b.num(v),
                Sym::Inter(e) => e,
            })
            .collect();
        // A pwl whose input the solver can move uses the segment form, exact at break points
        // (A-32); with a fixed input the interpolant is evaluated directly.
        if let (Table::PiecewiseLinear { x: xd, y: yd }, [(_, sx)]) = (&table, inputs.as_slice()) {
            let free = match *sx {
                Sym::Const(_) => false,
                Sym::Param(id) => b.model().parameters[id].role != ParameterRole::Fixed,
                Sym::Var(_) | Sym::Inter(_) => true,
            };
            if free {
                let x0 = match *sx {
                    Sym::Var(id) => first_value(&b.model().variables[id].initial),
                    Sym::Param(id) => first_value(&b.model().parameters[id].values),
                    _ => xd[0],
                };
                pwl_segments(
                    b,
                    name,
                    &label,
                    (xd, yd),
                    (args[0], &inputs[0].0, x0),
                    (out, &out_name),
                    dynamic.then_some(n_time),
                );
                continue;
            }
        }
        let t = b.add_table(table);
        let f = match args.as_slice() {
            [x] => b.table1(t, *x),
            [x, y] => b.table2(t, *x, *y),
            _ => unreachable!("spline ports have one or two inputs"),
        };
        let ye = b.var(out);
        let arg_names: Vec<&str> = inputs.iter().map(|(n, _)| n.as_str()).collect();
        b.equal(
            ye,
            f,
            origin(
                label,
                Some(&format!("{out_name} = {name}({})", arg_names.join(", "))),
            ),
        );
    }
}

/// First value of an entity (its initial guess).
fn first_value(v: &Values) -> f64 {
    match v {
        Values::Scalar(a) => *a,
        Values::Trajectory(t) => t.first().copied().unwrap_or(0.0),
    }
}

/// The segment form of `y = L(x)` for the pwl object `name` with data `(xd, yd)`, `n ≥ 2`
/// points, `K = n − 1` segments of length `L_k` and slope `m_k` (contracts A-32,
/// docs/numerical/complementarity.md):
///
/// ```text
/// x = x_0 + Σ L_k u_k,   y = y_0 + Σ m_k L_k u_k,
/// u_0 ≤ 1,  0 ≤ u_k ≤ 1 (0 < k < K−1),  u_{K−1} ≥ 0,
/// (1 − u_k) · u_{k+1} = 0  (k = 0 … K−2)
/// ```
///
/// The complementarity conditions fill the segments in order, so (x, y) is a point of the
/// interpolant; `u_0 < 0` and `u_{K−1} > 1` continue the first and last segments outside the
/// data, and a break point is a bound of `u`, not a kink. With one segment (two points) the
/// function is linear and needs no condition. `n_time`: give the new variables trajectories
/// (dynamic modes).
fn pwl_segments(
    b: &mut ModelBuilder,
    name: &str,
    label: &str,
    (xd, yd): (&[f64], &[f64]),
    (xe, x_name, x0): (ExprId, &str, f64),
    (out, out_name): (VariableId, &str),
    n_time: Option<usize>,
) {
    let k_seg = xd.len() - 1;
    let len: Vec<f64> = (0..k_seg).map(|k| xd[k + 1] - xd[k]).collect();
    let slope: Vec<f64> = (0..k_seg).map(|k| (yd[k + 1] - yd[k]) / len[k]).collect();
    let mut u = Vec::with_capacity(k_seg);
    let mut u0 = Vec::with_capacity(k_seg);
    for k in 0..k_seg {
        let lo = if k == 0 { None } else { Some(0.0) };
        let hi = if k + 1 == k_seg { None } else { Some(1.0) };
        // Start from the ordered decomposition of the input's initial value.
        let v = ((x0 - xd[k]) / len[k])
            .max(lo.unwrap_or(f64::NEG_INFINITY))
            .min(hi.unwrap_or(f64::INFINITY));
        let id = b.variable(format!("{name}.u{}", k + 1), v, lo, hi);
        if let Some(nt) = n_time {
            b.set_variable_values(id, Values::Trajectory(vec![v; nt]));
        }
        u.push(id);
        u0.push(v);
    }
    let ue: Vec<ExprId> = u.iter().map(|&v| b.var(v)).collect();
    let mut xs = b.num(xd[0]);
    let mut ys = b.num(yd[0]);
    for k in 0..k_seg {
        let cx = b.num(len[k]);
        let tx = b.mul(cx, ue[k]);
        xs = b.add(xs, tx);
        let cy = b.num(slope[k] * len[k]);
        let ty = b.mul(cy, ue[k]);
        ys = b.add(ys, ty);
    }
    b.equal(
        xe,
        xs,
        origin(label, Some(&format!("{x_name} = {name} segments"))),
    );
    let ye = b.var(out);
    b.equal(
        ye,
        ys,
        origin(label, Some(&format!("{out_name} = {name}({x_name})"))),
    );
    // Segments fill in order.
    let one = b.num(1.0);
    for k in 0..k_seg - 1 {
        let rest = b.sub(one, ue[k]);
        let w0 = (1.0 - u0[k]) * u0[k + 1];
        let w = b.complementarity(
            format!("{name}.w{}", k + 1),
            rest,
            ue[k + 1],
            w0,
            origin(label, Some("segments filled in order")),
        );
        if let Some(nt) = n_time {
            b.set_variable_values(w, Values::Trajectory(vec![w0; nt]));
        }
    }
}

/// Objectives.
fn lower_objectives(lw: &mut Lowering, raw: &RawModel, s: &Setting) {
    let Lowering { b, syms, diags } = lw;
    let Setting { dynamic, .. } = *s;
    // ---- objectives -----------------------------------------------------------------------------
    for (k, src) in raw.objectives.iter().enumerate() {
        let label = format!("objective {}", k + 1);
        match parse_objective(src) {
            Ok((sense, ast, root, _)) => match resolve(&ast, root, syms, b, src, &label, dynamic) {
                Ok(e) => {
                    let s = match sense {
                        ObjSense::Minimize => Sense::Minimize,
                        ObjSense::Maximize => Sense::Maximize,
                    };
                    b.objective(e, s, origin(label, Some(src)));
                }
                Err(d) => diags.push(d),
            },
            Err(d) => diags.push(d.entity(label)),
        }
    }
}

/// The data of a GEKKO `arx` object (gekko.py 1.3.3 `arx`): `<name>.txt` holds nu, ny, nb, na
/// (one per line, `!` comments); `<name>.alpha.txt` na rows of ny numbers; `<name>.beta.txt`
/// for each output nb rows of nu numbers; `<name>.gamma.txt` ny numbers (comma separated).
struct Arx {
    nu: usize,
    ny: usize,
    /// alpha[i][l]: output l, lag i + 1.
    alpha: Vec<Vec<f64>>,
    /// beta[l][j][q]: output l, input q, lag j + 1.
    beta: Vec<Vec<Vec<f64>>>,
    gamma: Vec<f64>,
}

impl Arx {
    fn read(name: &str, files: &BTreeMap<String, String>) -> Result<Self, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |suffix: &str| {
            files.get(&format!("{name}{suffix}")).ok_or_else(|| {
                bad(format!(
                    "the data of arx object '{name}' were not captured ({name}{suffix} is missing)"
                ))
            })
        };
        let rows = |suffix: &str| -> Result<Vec<Vec<f64>>, Diagnostic> {
            file(suffix)?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| {
                    l.split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|t| !t.is_empty())
                        .map(|t| {
                            t.parse::<f64>()
                                .ok()
                                .filter(|v| v.is_finite())
                                .ok_or_else(|| {
                                    bad(format!("{name}{suffix}: '{t}' is not a finite number"))
                                })
                        })
                        .collect()
                })
                .collect()
        };
        let sizes: Vec<usize> = file(".txt")?
            .lines()
            .filter_map(|l| l.split('!').next())
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<usize>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad(format!("{name}.txt: expected the numbers nu, ny, nb, na")))?;
        let [nu, ny, nb, na] = sizes[..] else {
            return Err(bad(format!(
                "{name}.txt: expected 4 sizes (nu, ny, nb, na), got {}",
                sizes.len()
            )));
        };
        if nu == 0 || ny == 0 {
            return Err(bad(format!(
                "{name}.txt: an arx model needs at least one input and one output"
            )));
        }
        let alpha = rows(".alpha.txt")?;
        if alpha.len() != na || alpha.iter().any(|r| r.len() != ny) {
            return Err(bad(format!(
                "{name}.alpha.txt: expected {na} rows of {ny} numbers"
            )));
        }
        let flat = rows(".beta.txt")?;
        if flat.len() != ny * nb || flat.iter().any(|r| r.len() != nu) {
            return Err(bad(format!(
                "{name}.beta.txt: expected {} rows of {nu} numbers",
                ny * nb
            )));
        }
        let beta: Vec<Vec<Vec<f64>>> = flat.chunks(nb.max(1)).map(|c| c.to_vec()).collect();
        let beta = if nb == 0 { vec![Vec::new(); ny] } else { beta };
        let gamma: Vec<f64> = rows(".gamma.txt")?.into_iter().flatten().collect();
        let gamma = match gamma.len() {
            0 => vec![0.0; ny],
            n if n == ny => gamma,
            n => {
                return Err(bad(format!(
                    "{name}.gamma.txt: expected {ny} numbers, got {n}"
                )))
            }
        };
        Ok(Arx {
            nu,
            ny,
            alpha,
            beta,
            gamma,
        })
    }
}

/// The branch-and-bound settings from APOPT's `minlp_*` and `nlp_maximum_iterations` strings in
/// `m.solver_options` (contracts A-39, ADR-0017), with the defaults of [`MinlpOptions`]. Any
/// other string is reported in `diags`: IPOPT/APOPT options are not forwarded.
pub fn minlp_settings(raw: &RawModel, diags: &mut Vec<Diagnostic>) -> MinlpOptions {
    let mut o = MinlpOptions::default();
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        let bad = |what: &str| {
            unsupported(
                format!("m.solver_options entry {opt:?}: {what}"),
                "model.solver_options",
            )
            .entity("m.solver_options")
            .remedy("the Rust solver reads only minlp_maximum_iterations, minlp_max_iter_with_int_sol, minlp_as_nlp, minlp_branch_method, minlp_integer_tol, minlp_gap_tol, minlp_print_level and nlp_maximum_iterations")
        };
        let count = |v: &str| {
            v.parse::<f64>()
                .ok()
                .filter(|x| *x >= 1.0 && x.fract() == 0.0)
        };
        let positive = |v: &str| v.parse::<f64>().ok().filter(|x| *x > 0.0 && x.is_finite());
        match words.as_slice() {
            ["minlp_maximum_iterations", v] => match count(v) {
                Some(x) => o.max_nodes = x as usize,
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["minlp_max_iter_with_int_sol", v] => match count(v) {
                Some(x) => o.max_nodes_with_incumbent = x as usize,
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["nlp_maximum_iterations", v] => match count(v) {
                Some(x) => o.nlp_max_iter = Some(x as usize),
                None => diags.push(bad("expected a whole number ≥ 1")),
            },
            ["minlp_as_nlp", v @ ("0" | "1")] => o.relax = *v == "1",
            ["minlp_branch_method", v] => match *v {
                "1" => o.branch = BranchMethod::DepthFirst,
                "2" => o.branch = BranchMethod::BreadthFirst,
                "3" => o.branch = BranchMethod::LowestLeaf,
                "4" => o.branch = BranchMethod::HighestLeaf,
                _ => diags.push(bad("expected 1 (depth first), 2 (breadth first), 3 (lowest leaf) or 4 (highest leaf)")),
            },
            ["minlp_integer_tol", v] => match positive(v) {
                Some(x) if x < 0.5 => o.integer_tol = x,
                _ => diags.push(bad("expected a number in (0, 0.5)")),
            },
            ["minlp_gap_tol", v] => match positive(v) {
                Some(x) => o.gap_tol = x,
                None => diags.push(bad("expected a positive number")),
            },
            // Display only.
            ["minlp_print_level", v] if v.parse::<i64>().is_ok() => {}
            _ => diags.push(bad("not an option the Rust solver reads")),
        }
    }
    o
}

/// `arx` objects (contracts A-38): for each output l at grid points k = 1 … N,
/// `y_l[k] = Σ_i α[i][l] y_l[k−i] + Σ_j Σ_q β[l][j][q] u_q[k−j] + γ_l`, zero before t_0.
fn expand_arx(lw: &mut Lowering, raw: &RawModel, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    for (name, binds) in &ob.arxs {
        let label = format!("object {name}");
        let arx = match Arx::read(name, &raw.object_files) {
            Ok(a) => a,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let err = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg).entity(label.clone());
        let mut port: HashMap<(char, usize), &str> = HashMap::new();
        let mut ok = true;
        for (kind, i, var) in binds {
            let size = if *kind == 'u' { arx.nu } else { arx.ny };
            if *i == 0 || *i > size || port.insert((*kind, *i), var.as_str()).is_some() {
                diags.push(err(format!(
                    "port {kind}[{i}] is out of range 1..={size} or connected twice"
                )));
                ok = false;
            }
        }
        let target = |kind: char, i: usize| -> Option<PinTarget> {
            match syms.get(*port.get(&(kind, i))?)? {
                Sym::Var(v) => Some(PinTarget::Variable(*v)),
                Sym::Param(p) if kind == 'u' => Some(PinTarget::Parameter(*p)),
                _ => None,
            }
        };
        let ys: Option<Vec<VariableId>> = (1..=arx.ny)
            .map(|l| match target('y', l) {
                Some(PinTarget::Variable(v)) => Some(v),
                _ => None,
            })
            .collect();
        let us: Option<Vec<PinTarget>> = (1..=arx.nu).map(|q| target('u', q)).collect();
        let (Some(ys), Some(us), true) = (ys, us, ok) else {
            if ok {
                diags.push(err(format!(
                    "arx object '{name}' needs every output y[1..={}] connected to a variable and every input u[1..={}] to a parameter or variable",
                    arx.ny, arx.nu
                )));
            }
            continue;
        };
        for (l, &y) in ys.iter().enumerate() {
            let mut terms = Vec::new();
            for (i, row) in arx.alpha.iter().enumerate() {
                if row[l] != 0.0 {
                    terms.push((row[l], i + 1, PinTarget::Variable(y)));
                }
            }
            for (j, row) in arx.beta[l].iter().enumerate() {
                for (q, &c) in row.iter().enumerate() {
                    if c != 0.0 {
                        terms.push((c, j + 1, us[q]));
                    }
                }
            }
            b.recurrence(Recurrence {
                output: y,
                terms,
                constant: arx.gamma[l],
                origin: origin(label.clone(), Some(&format!("arx output y[{}]", l + 1))),
            });
        }
    }
}

/// `axb` and `qobj` objects (gekko.py 1.3.3 `axb`, `qobj`; contracts A-41).
#[derive(Clone, Copy, Debug, PartialEq)]
enum LinearKind {
    /// Rows `A x = b`, `A x ≤ b` or `A x ≥ b`.
    Axb,
    /// Objective term `½ xᵀA x + bᵀx`, minimized or maximized.
    Qobj,
}

impl LinearKind {
    fn gekko(self) -> &'static str {
        match self {
            LinearKind::Axb => "axb",
            LinearKind::Qobj => "qobj",
        }
    }
}

/// Relation of an `axb` object's rows: GEKKO writes `Ax` + the first character of `etype` + `b`,
/// so `<` and `<=` are both `≤` (APMonitor gives the same answer for both; A-41).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Relation {
    Equal,
    Less,
    Greater,
}

/// Data of an `axb` or `qobj` object read from the files GEKKO wrote (ADR-0009).
#[derive(Debug, PartialEq)]
struct LinearData {
    /// Number of x entries.
    n: usize,
    /// Rows of A as (column from 0, value), m rows for axb and n for qobj (empty without A).
    a: Vec<Vec<(usize, f64)>>,
    /// The vector b (m entries for axb, n for qobj).
    b: Vec<f64>,
    relation: Relation,
    maximize: bool,
}

impl LinearData {
    /// Reads `{name}.txt` (header), `{name}.a.txt` and `{name}.b.txt`. Dense files hold
    /// comma-separated rows (np.savetxt); sparse files hold `row,col,value` and `row,value`
    /// lines with indices from 1. For qobj GEKKO stores Aᵀ, which gives the same ½ xᵀA x.
    fn read(
        name: &str,
        kind: LinearKind,
        files: &BTreeMap<String, String>,
    ) -> Result<Self, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |suffix: &str| files.get(&format!("{name}{suffix}"));
        let header = file(".txt").ok_or_else(|| {
            bad(format!(
                "the data of {} object '{name}' were not captured ({name}.txt is missing)",
                kind.gekko()
            ))
        })?;
        let mut lines = header.lines().map(str::trim).filter(|l| !l.is_empty());
        let first = lines.next().unwrap_or_default().to_ascii_lowercase();
        let (form, what) = first.split_once(',').unwrap_or((first.as_str(), ""));
        let sparse = match form.trim() {
            "sparse" => true,
            "dense" => false,
            other => return Err(bad(format!("{name}.txt: unknown storage '{other}'"))),
        };
        let what = what.trim();
        let mut size = || -> Result<usize, Diagnostic> {
            lines
                .next()
                .and_then(|l| l.split('!').next())
                .and_then(|t| t.trim().parse::<usize>().ok())
                .ok_or_else(|| bad(format!("{name}.txt: expected the problem sizes")))
        };
        let (relation, maximize, rows, n) = match kind {
            LinearKind::Axb => {
                let relation = match what {
                    "ax=b" => Relation::Equal,
                    "ax<b" => Relation::Less,
                    "ax>b" => Relation::Greater,
                    other => return Err(bad(format!("{name}.txt: unknown relation '{other}'"))),
                };
                let m = size()?;
                (relation, false, m, size()?)
            }
            LinearKind::Qobj => {
                let maximize = match what {
                    "minimize" => false,
                    "maximize" => true,
                    other => return Err(bad(format!("{name}.txt: unknown sense '{other}'"))),
                };
                let n = size()?;
                (Relation::Equal, maximize, n, n)
            }
        };
        let numbers = |suffix: &str, text: &str| -> Result<Vec<Vec<f64>>, Diagnostic> {
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| {
                    l.split(',')
                        .map(|t| {
                            t.trim().parse::<f64>().map_err(|_| {
                                bad(format!("{name}{suffix}: '{}' is not a number", t.trim()))
                            })
                        })
                        .collect()
                })
                .collect()
        };
        let index = |suffix: &str, v: f64, size: usize| -> Result<usize, Diagnostic> {
            if v.fract() == 0.0 && v >= 1.0 && v <= size as f64 {
                Ok(v as usize - 1)
            } else {
                Err(bad(format!(
                    "{name}{suffix}: index {v} is out of range 1..={size}"
                )))
            }
        };
        let mut a: Vec<Vec<(usize, f64)>> = vec![Vec::new(); rows];
        match file(".a.txt") {
            Some(text) => {
                let lines = numbers(".a.txt", text)?;
                if sparse {
                    for l in &lines {
                        let [r, c, v] = l[..] else {
                            return Err(bad(format!(
                                "{name}.a.txt: expected 'row,col,value' lines"
                            )));
                        };
                        a[index(".a.txt", r, rows)?].push((index(".a.txt", c, n)?, v));
                    }
                } else {
                    let vals = lines.concat();
                    if vals.len() != rows * n {
                        return Err(bad(format!(
                            "{name}.a.txt: expected {rows}x{n} values, got {}",
                            vals.len()
                        )));
                    }
                    for (i, row) in a.iter_mut().enumerate() {
                        for j in 0..n {
                            let v = vals[i * n + j];
                            if v != 0.0 {
                                row.push((j, v));
                            }
                        }
                    }
                }
            }
            None if kind == LinearKind::Axb => {
                return Err(bad(format!("{name}.a.txt is missing")));
            }
            None => {}
        }
        let text = file(".b.txt").ok_or_else(|| bad(format!("{name}.b.txt is missing")))?;
        let lines = numbers(".b.txt", text)?;
        let mut b = vec![0.0; rows];
        if sparse {
            for l in &lines {
                let [r, v] = l[..] else {
                    return Err(bad(format!("{name}.b.txt: expected 'row,value' lines")));
                };
                b[index(".b.txt", r, rows)?] += v;
            }
        } else {
            let vals = lines.concat();
            if vals.len() != rows {
                return Err(bad(format!(
                    "{name}.b.txt: expected {rows} values, got {}",
                    vals.len()
                )));
            }
            b = vals;
        }
        Ok(LinearData {
            n,
            a,
            b,
            relation,
            maximize,
        })
    }
}

/// `axb` objects: one row `Σ_j A_ij x_j (=, ≤, ≥) b_i` per row of A; `qobj` objects: the
/// objective term `½ Σ_ij A_ij x_i x_j + Σ_i b_i x_i` (contracts A-41). Like any equation or
/// objective they apply at every time point of a dynamic mode.
fn expand_linear(lw: &mut Lowering, raw: &RawModel, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    for (name, (kind, binds)) in &ob.linear {
        let label = format!("object {name}");
        let err = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg).entity(label.clone());
        let data = match LinearData::read(name, *kind, &raw.object_files) {
            Ok(d) => d,
            Err(d) => {
                diags.push(d.entity(label));
                continue;
            }
        };
        let mut port: HashMap<usize, &str> = HashMap::new();
        let mut ok = true;
        for (i, var) in binds {
            if *i == 0 || *i > data.n || port.insert(*i, var.as_str()).is_some() {
                diags.push(err(format!(
                    "port x[{i}] is out of range 1..={} or connected twice",
                    data.n
                )));
                ok = false;
            }
        }
        let xs: Option<Vec<ExprId>> = (1..=data.n)
            .map(|i| match port.get(&i).and_then(|v| syms.get(*v)) {
                Some(Sym::Var(id)) => Some(b.var(*id)),
                Some(Sym::Param(id)) => Some(b.param(*id)),
                Some(Sym::Const(v)) => Some(b.num(*v)),
                _ => None,
            })
            .collect();
        let (Some(xs), true) = (xs, ok) else {
            if ok {
                diags.push(err(format!(
                    "{} object '{name}' needs every x[1..={}] connected to a variable or parameter",
                    kind.gekko(),
                    data.n
                )));
            }
            continue;
        };
        let lin = |b: &mut ModelBuilder, row: &[(usize, f64)], scale: f64| {
            let mut acc = b.num(0.0);
            for &(j, c) in row {
                let cj = b.num(c * scale);
                let t = b.mul(cj, xs[j]);
                acc = b.add(acc, t);
            }
            acc
        };
        match kind {
            LinearKind::Axb => {
                for (i, row) in data.a.iter().enumerate() {
                    let lhs = lin(b, row, 1.0);
                    let rhs = b.num(data.b[i]);
                    let o = origin(format!("{label} row {}", i + 1), Some("A x (=, <=, >=) b"));
                    match data.relation {
                        Relation::Equal => b.equal(lhs, rhs, o),
                        Relation::Less => b.less_equal(lhs, rhs, o),
                        Relation::Greater => b.greater_equal(lhs, rhs, o),
                    };
                }
            }
            LinearKind::Qobj => {
                let mut acc = b.num(0.0);
                for (i, row) in data.a.iter().enumerate() {
                    if row.is_empty() {
                        continue;
                    }
                    let ax = lin(b, row, 0.5);
                    let t = b.mul(xs[i], ax);
                    acc = b.add(acc, t);
                }
                let bx: Vec<(usize, f64)> = data
                    .b
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(j, v)| (j, *v))
                    .collect();
                let lin_part = lin(b, &bx, 1.0);
                acc = b.add(acc, lin_part);
                let sense = if data.maximize {
                    Sense::Maximize
                } else {
                    Sense::Minimize
                };
                b.objective(
                    acc,
                    sense,
                    origin(label.clone(), Some("1/2 x^T A x + b^T x")),
                );
            }
        }
    }
}

/// GEKKO objects with ports and no data (gekko.py 1.3.3 `vsum`, `max2`, `min2`, `abs2`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum PortKind {
    /// `y = Σ x` over the data rows (IMODE 2), `y = x` in IMODE 1/3.
    VSum,
    /// `y = max(x[1], x[2])`.
    Max,
    /// `y = min(x[1], x[2])`.
    Min,
    /// `y = |x|`.
    Abs,
}

impl PortKind {
    fn gekko(self) -> &'static str {
        match self {
            PortKind::VSum => "vsum",
            PortKind::Max => "max",
            PortKind::Min => "min",
            PortKind::Abs => "abs",
        }
    }

    /// Connection attributes: the inputs, then the output.
    fn ports(self) -> &'static [&'static str] {
        match self {
            PortKind::VSum | PortKind::Abs => &["x", "y"],
            PortKind::Max | PortKind::Min => &["x[1]", "x[2]", "y"],
        }
    }
}

/// The value of a symbol at the start (its initial guess; 0 for an intermediate).
fn start_value(b: &ModelBuilder, s: Sym) -> f64 {
    match s {
        Sym::Const(v) => v,
        Sym::Var(id) => first_value(&b.model().variables[id].initial),
        Sym::Param(id) => first_value(&b.model().parameters[id].values),
        Sym::Inter(_) => 0.0,
    }
}

/// `vsum`, `max`, `min` and `abs` objects (contracts A-37, docs/numerical/complementarity.md):
///
/// ```text
/// vsum:  y = Σ_rows x                      (ModelBuilder::row_sum; y = x with one row)
/// max:   y − x1 = s1,  y − x2 = s2,  s1, s2 ≥ 0,  s1 · s2 = 0
/// min:   x1 − y = s1,  x2 − y = s2,  s1, s2 ≥ 0,  s1 · s2 = 0
/// abs:   x = s1 − s2,  y = s1 + s2,  s1, s2 ≥ 0,  s1 · s2 = 0
/// ```
///
/// The complementarity condition makes each form exact (one slack is zero, so y is the larger
/// input, the smaller one, or |x|), and the filter method enforces it by its exact penalty. A
/// kink of the function is a bound of a slack, so an optimum on the kink is an ordinary KKT
/// point.
fn expand_ported(lw: &mut Lowering, s: &Setting, ob: &Objects) {
    let Lowering { b, syms, diags } = lw;
    let Setting {
        dynamic, n_time, ..
    } = *s;
    for (name, (kind, binds)) in &ob.ported {
        let label = format!("object {name}");
        let get = |attr: &str| -> Option<(Sym, String)> {
            match binds.get(attr).map(Vec::as_slice) {
                Some([n]) => syms.get(n.as_str()).map(|s| (*s, n.clone())),
                _ => None,
            }
        };
        let ports: Vec<Option<(Sym, String)>> = kind.ports().iter().map(|a| get(a)).collect();
        let (inputs, out) = ports.split_at(ports.len() - 1);
        let (Some(Some((Sym::Var(y), y_name))), Some(inputs)) = (
            out.first().cloned(),
            inputs.iter().cloned().collect::<Option<Vec<_>>>(),
        ) else {
            let want: Vec<String> = kind.ports().iter().map(|a| format!("{name}.{a}")).collect();
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!(
                        "{} object '{name}' needs exactly one connection to each of {} (the output a variable)",
                        kind.gekko(),
                        want.join(", ")
                    ),
                )
                .entity(label),
            );
            continue;
        };
        let expr = |b: &mut ModelBuilder, s: Sym| match s {
            Sym::Var(id) => b.var(id),
            Sym::Param(id) => b.param(id),
            Sym::Const(v) => b.num(v),
            Sym::Inter(e) => e,
        };
        let names: Vec<&str> = inputs.iter().map(|(_, n)| n.as_str()).collect();
        let x0: Vec<f64> = inputs.iter().map(|(s, _)| start_value(b, *s)).collect();
        let xe: Vec<ExprId> = inputs.iter().map(|(s, _)| expr(b, *s)).collect();
        let ye = b.var(y);
        if *kind == PortKind::VSum {
            b.row_sum(
                y,
                xe[0],
                origin(label, Some(&format!("{y_name} = vsum({})", names[0]))),
            );
            continue;
        }
        // Inputs the solver cannot move: the closed form, exact also where both slacks would be
        // zero (equal inputs, abs of 0), which the complementarity form meets only to about
        // √μ (docs/numerical/complementarity.md).
        let fixed = inputs.iter().all(|(s, _)| match *s {
            Sym::Const(_) => true,
            Sym::Param(id) => b.model().parameters[id].role == ParameterRole::Fixed,
            Sym::Var(_) | Sym::Inter(_) => false,
        });
        if fixed {
            let f = match kind {
                PortKind::Max | PortKind::Min => {
                    // max = (a + b + |a − b|) / 2, min = (a + b − |a − b|) / 2
                    let sum = b.add(xe[0], xe[1]);
                    let d = b.sub(xe[0], xe[1]);
                    let ad = b.call(Func::Abs, d);
                    let t = if *kind == PortKind::Max {
                        b.add(sum, ad)
                    } else {
                        b.sub(sum, ad)
                    };
                    let half = b.num(0.5);
                    b.mul(half, t)
                }
                _ => b.call(Func::Abs, xe[0]),
            };
            let src = format!("{y_name} = {}({})", kind.gekko(), names.join(", "));
            b.equal(ye, f, origin(label, Some(&src)));
            continue;
        }
        // Start on the function: the output and the slacks of the inputs' initial values.
        let (y0, s10, s20) = match kind {
            PortKind::Max => {
                let y0 = x0[0].max(x0[1]);
                (y0, y0 - x0[0], y0 - x0[1])
            }
            PortKind::Min => {
                let y0 = x0[0].min(x0[1]);
                (y0, x0[0] - y0, x0[1] - y0)
            }
            _ => (x0[0].abs(), x0[0].max(0.0), (-x0[0]).max(0.0)),
        };
        let traj = |b: &mut ModelBuilder, v: VariableId, x: f64| {
            if dynamic {
                b.set_variable_values(v, Values::Trajectory(vec![x; n_time]));
            }
        };
        b.set_variable_values(y, Values::Scalar(y0));
        traj(b, y, y0);
        let s1 = b.variable(format!("{name}.s1"), s10, Some(0.0), None);
        let s2 = b.variable(format!("{name}.s2"), s20, Some(0.0), None);
        traj(b, s1, s10);
        traj(b, s2, s20);
        let (e1, e2) = (b.var(s1), b.var(s2));
        let src = match kind {
            PortKind::Max => format!("{y_name} = max({}, {})", names[0], names[1]),
            PortKind::Min => format!("{y_name} = min({}, {})", names[0], names[1]),
            _ => format!("{y_name} = abs({})", names[0]),
        };
        match kind {
            PortKind::Max | PortKind::Min => {
                for (k, &x) in xe.iter().enumerate() {
                    let si = if k == 0 { e1 } else { e2 };
                    let gap = if *kind == PortKind::Max {
                        b.sub(ye, x)
                    } else {
                        b.sub(x, ye)
                    };
                    b.equal(gap, si, origin(label.clone(), Some(&src)));
                }
            }
            _ => {
                let d = b.sub(e1, e2);
                b.equal(xe[0], d, origin(label.clone(), Some(&src)));
                let t = b.add(e1, e2);
                b.equal(ye, t, origin(label.clone(), Some(&src)));
            }
        }
        let w = b.complementarity(
            format!("{name}.w"),
            e1,
            e2,
            s10 * s20,
            origin(label, Some("one slack is zero")),
        );
        traj(b, w, s10 * s20);
    }
}

/// GEKKO spline objects (gekko.py 1.3.3 `cspline`, `pwl`, `bspline`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum SplineKind {
    Cubic,
    Linear,
    BSpline,
}

impl SplineKind {
    fn gekko(self) -> &'static str {
        match self {
            SplineKind::Cubic => "cspline",
            SplineKind::Linear => "pwl",
            SplineKind::BSpline => "bspline",
        }
    }

    /// Connection attributes: the inputs, then the output.
    fn ports(self) -> &'static [&'static str] {
        match self {
            SplineKind::Cubic => &["x_data", "y_data"],
            SplineKind::Linear => &["x", "y"],
            SplineKind::BSpline => &["x", "y", "z"],
        }
    }

    /// The table from the files the object wrote: `<name>.csv` (header `x_data,y_data`, then
    /// one point per line) for cspline; `<name>.txt` (`x,y` per line, no header) for pwl;
    /// `<name>_tx.csv`, `_ty.csv`, `_c.csv` (numbers) and
    /// `_info.csv` (kx, ky, sf) for a bspline built from knots and coefficients.
    fn read(
        self,
        name: &str,
        files: &BTreeMap<String, String>,
        natural_cspline: bool,
    ) -> Result<Table, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |f: String| {
            files.get(&f).ok_or_else(|| {
                bad(format!(
                    "the data of {} object '{name}' were not captured ({f} is missing)",
                    self.gekko()
                ))
            })
        };
        let numbers = |f: &str, text: &str| -> Result<Vec<f64>, Diagnostic> {
            text.split(|c: char| c == ',' || c.is_whitespace())
                .filter(|t| !t.is_empty())
                .map(|t| {
                    t.parse::<f64>()
                        .map_err(|_| bad(format!("{f}: '{t}' is not a number")))
                })
                .collect()
        };
        let as_model = |e: ModelError| {
            e.diagnostics
                .into_iter()
                .next()
                .unwrap_or_else(|| bad(format!("invalid data for '{name}'")))
        };
        let points = |f: &str, lines: &mut dyn Iterator<Item = &str>| {
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for l in lines {
                match numbers(f, l)?.as_slice() {
                    [a, b] => {
                        x.push(*a);
                        y.push(*b);
                    }
                    _ => return Err(bad(format!("{f}: expected 'x,y' per line, got '{l}'"))),
                }
            }
            Ok((x, y))
        };
        match self {
            SplineKind::Cubic => {
                let f = format!("{name}.csv");
                let text = file(f.clone())?;
                let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
                let header = lines.next().unwrap_or_default();
                if header.replace(' ', "") != "x_data,y_data" {
                    return Err(bad(format!("{f}: expected the header 'x_data,y_data'")));
                }
                let (x, y) = points(&f, &mut lines)?;
                // APMonitor's spline unless the natural one was asked for (contracts A-29).
                if natural_cspline {
                    Table::natural_cubic(x, y).map_err(as_model)
                } else {
                    Table::apmonitor_cubic(x, y).map_err(as_model)
                }
            }
            SplineKind::Linear => {
                let f = format!("{name}.txt");
                let text = file(f.clone())?;
                let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
                let (x, y) = points(&f, &mut lines)?;
                Table::piecewise_linear(x, y).map_err(as_model)
            }
            SplineKind::BSpline => {
                let read = |suffix: &str| -> Result<Vec<f64>, Diagnostic> {
                    let f = format!("{name}{suffix}");
                    numbers(&f, file(f.clone())?)
                };
                let info = read("_info.csv")?;
                let degree = |v: Option<&f64>, axis: &str| match v {
                    Some(&k) if k >= 1.0 && k == k.trunc() => Ok(k as usize),
                    _ => Err(bad(format!(
                        "{name}_info.csv: expected an integer degree in {axis}"
                    ))),
                };
                let (kx, ky) = (degree(info.first(), "x")?, degree(info.get(1), "y")?);
                if files.contains_key(&format!("{name}_x.csv")) {
                    // data=True: Dierckx's smoothing spline through the grid data with the
                    // smoothing factor sf from the third line of _info.csv (A-40).
                    let (x, y, z) = (read("_x.csv")?, read("_y.csv")?, read("_z.csv")?);
                    let sf = *info.get(2).ok_or_else(|| {
                        bad(format!("{name}_info.csv: expected the smoothing factor sf"))
                    })?;
                    let g = smoothing_grid_spline(&x, &y, &z, kx, ky, sf)
                        .map_err(as_model)
                        .map_err(|d| d.feature("obj.bspline"))?;
                    return Table::bspline2(g.tx, g.ty, g.c, kx, ky).map_err(as_model);
                }
                let (tx, ty, c) = (read("_tx.csv")?, read("_ty.csv")?, read("_c.csv")?);
                Table::bspline2(tx, ty, c, kx, ky).map_err(as_model)
            }
        }
    }
}

/// A state-space object read from the files `m.state_space` writes (gekko.py 1.3.3): the header
/// `<name>.txt` (`sparse|dense, continuous|discrete`, then the numbers of inputs, states and
/// outputs) and `<name>.a/.b/.c[/.d/.e].txt`, dense rows or sparse `row col value` lines (1-based).
/// Matrices are stored as rows of `(column, value)` pairs.
#[derive(Debug, PartialEq)]
struct StateSpace {
    discrete: bool,
    m: usize,
    n: usize,
    p: usize,
    a: Vec<Vec<(usize, f64)>>,
    b: Vec<Vec<(usize, f64)>>,
    c: Vec<Vec<(usize, f64)>>,
    d: Vec<Vec<(usize, f64)>>,
    e: Option<Vec<Vec<(usize, f64)>>>,
}

impl StateSpace {
    fn read(name: &str, files: &BTreeMap<String, String>) -> Result<Self, Diagnostic> {
        let bad = |msg: String| Diagnostic::new(ErrorKind::InvalidModel, msg);
        let file = |suffix: &str| files.get(&format!("{name}{suffix}"));
        let header = file(".txt").ok_or_else(|| {
            bad(format!(
                "the matrices of state-space object '{name}' were not captured ({name}.txt is missing)"
            ))
        })?;
        let mut lines = header.lines().map(str::trim).filter(|l| !l.is_empty());
        let kind = lines.next().unwrap_or_default().to_ascii_lowercase();
        let dense = kind.starts_with("dense");
        let discrete = kind.contains("discrete");
        let mut size = || -> Result<usize, Diagnostic> {
            lines
                .next()
                .and_then(|l| l.split('!').next())
                .and_then(|t| t.trim().parse::<usize>().ok())
                .ok_or_else(|| {
                    bad(format!(
                        "{name}.txt: expected the numbers of inputs, states and outputs"
                    ))
                })
        };
        let (m, n, p) = (size()?, size()?, size()?);
        let matrix = |suffix: &str, rows: usize, cols: usize, required: bool| {
            let Some(text) = file(suffix) else {
                return if required {
                    Err(bad(format!("{name}{suffix} is missing")))
                } else {
                    Ok(None)
                };
            };
            let mut out: Vec<Vec<(usize, f64)>> = vec![Vec::new(); rows];
            let nums = |l: &str| -> Result<Vec<f64>, Diagnostic> {
                l.split_whitespace()
                    .map(|t| {
                        t.parse::<f64>()
                            .map_err(|_| bad(format!("{name}{suffix}: '{t}' is not a number")))
                    })
                    .collect()
            };
            let body: Vec<&str> = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if dense {
                // np.savetxt writes one line per row (a single row or column may come out as one
                // value per line).
                let vals: Vec<f64> = body
                    .iter()
                    .map(|l| nums(l))
                    .collect::<Result<Vec<_>, _>>()?
                    .concat();
                if vals.len() != rows * cols {
                    return Err(bad(format!(
                        "{name}{suffix}: expected {rows}x{cols} values, got {}",
                        vals.len()
                    )));
                }
                for (k, v) in vals.into_iter().enumerate() {
                    if v != 0.0 {
                        out[k / cols].push((k % cols, v));
                    }
                }
            } else {
                // One `row col value` triple per line; a single nonzero may come out as one value
                // per line, so read the numbers as a flat list of triples.
                let vals: Vec<f64> = body
                    .iter()
                    .map(|l| nums(l))
                    .collect::<Result<Vec<_>, _>>()?
                    .concat();
                if vals.len() % 3 != 0 {
                    return Err(bad(format!(
                        "{name}{suffix}: sparse entries are 'row col value' triples"
                    )));
                }
                for t in vals.chunks(3) {
                    let (i, j) = (t[0], t[1]);
                    if i.fract() != 0.0
                        || j.fract() != 0.0
                        || i < 1.0
                        || j < 1.0
                        || i as usize > rows
                        || j as usize > cols
                    {
                        return Err(bad(format!(
                            "{name}{suffix}: entry ({i}, {j}) is outside {rows}x{cols}"
                        )));
                    }
                    out[i as usize - 1].push((j as usize - 1, t[2]));
                }
            }
            Ok(Some(out))
        };
        Ok(StateSpace {
            discrete,
            m,
            n,
            p,
            a: matrix(".a.txt", n, n, true)?.unwrap_or_default(),
            b: matrix(".b.txt", n, m, true)?.unwrap_or_default(),
            c: matrix(".c.txt", p, n, true)?.unwrap_or_default(),
            d: matrix(".d.txt", p, m, false)?.unwrap_or_else(|| vec![Vec::new(); p]),
            e: matrix(".e.txt", n, n, false)?,
        })
    }
}

/// Steady state: a pin over "all points" is the one value (A-20).
fn static_pin(b: &mut ModelBuilder, pin: &Pin, raw: Option<&RawEntity>) {
    match *pin {
        Pin::Fix {
            target: PinTarget::Variable(v),
            value,
            ..
        } => {
            let x = value.unwrap_or_else(|| {
                b.model().variables[v]
                    .initial
                    .scalar()
                    .expect("steady-state values are scalar")
            });
            b.set_variable_bounds(v, Some(x), Some(x));
            b.set_variable_values(v, Values::Scalar(x));
        }
        Pin::Fix {
            target: PinTarget::Parameter(p),
            value: Some(x),
            ..
        } => b.set_parameter_values(p, Values::Scalar(x)),
        Pin::Free {
            target: PinTarget::Variable(v),
            ..
        } => b.set_variable_bounds(v, raw.and_then(|e| e.lower), raw.and_then(|e| e.upper)),
        _ => {}
    }
}

/// IMODE 2: the number of data rows, the length of the array values (gk_write_files: all arrays
/// have one length, scalars apply to every row); 1 without arrays.
pub fn data_rows(raw: &RawModel) -> usize {
    let rows = |changed_only: bool| {
        raw.parameters
            .iter()
            .chain(&raw.variables)
            .filter(|e| !changed_only || e.change != RawChange::Unchanged)
            .filter_map(|e| match &e.value {
                RawValue::Array(a) if a.len() > 1 => Some(a.len()),
                _ => None,
            })
            .max()
    };
    // On a later solve GEKKO writes only the arrays changed since the last one, and the first of
    // them sets the number of rows (gk_write_files `_write_csv`; A-34).
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    let changed = if first_solve { None } else { rows(true) };
    changed.or_else(|| rows(false)).unwrap_or(1)
}

/// The sequential (shooting) modes (shooting.md).
pub const SHOOTING_IMODES: [i64; 3] = [7, 8, 9];

/// Integer variables in IMODE 8 and 9 are rejected: GEKKO 1.3.3 itself stops there with APMonitor,
/// so there is no behavior to match (A-39). IMODE 7 checks that the integrated integer variables
/// are whole numbers instead (the Python binding's `shoot`).
pub fn shooting_integer_check(raw: &RawModel, imode: i64, diags: &mut Vec<Diagnostic>) {
    if imode != 8 && imode != 9 {
        return;
    }
    for e in raw
        .variables
        .iter()
        .chain(&raw.parameters)
        .filter(|e| e.integer)
    {
        diags.push(
            unsupported(
                format!(
                    "integer variables are not supported in IMODE {imode} (GEKKO itself stops there with APMonitor; ADR-0017)"
                ),
                "entity.integer",
            )
            .entity(format!("variable {}", e.name)),
        );
    }
}

/// Pins at interior collocation nodes in IMODE 7, 8 and 9 are rejected (shooting-pins.md §7):
/// IMODE 8/9 build their problem with NODES = 2, which has no interior nodes, and an adaptive
/// integrator has no fixed nodes inside an interval. The positions are read with the model's own
/// `NODES`, before IMODE 8/9 replace it by 2.
pub fn shooting_pin_check(raw: &RawModel, imode: i64, diags: &mut Vec<Diagnostic>) {
    if !SHOOTING_IMODES.contains(&imode) {
        return;
    }
    let nodes = global(raw, "NODES").unwrap_or(2.0).max(0.0) as usize;
    let n = raw.time.as_ref().map_or(0, |t| t.len()).saturating_sub(1);
    for c in &raw.connections {
        let sides: Vec<(String, Option<Pos>)> = match parse_connection(c) {
            Conn::Pin { name, pos, .. } => vec![(name, pos)],
            Conn::Tie { a, b } => vec![a, b],
            _ => continue,
        };
        for (name, pos) in sides {
            let Some(pos) = pos else { continue };
            if let Ok(HorizonPoint::Interior { interval, node }) = horizon_point(pos, n, nodes) {
                diags.push(
                    unsupported(
                        format!(
                            "'{name}' is fixed or tied at interior node {} of step {interval} (NODES={nodes}); IMODE {imode} integrates between the grid points and has no interior nodes",
                            node + 1
                        ),
                        "shooting.interior_pin",
                    )
                    .entity("connection")
                    .at(c.clone(), None)
                    .remedy("fix or tie the value at a grid point (node 1 or the last node of a step), or use IMODE 4 to 6"),
                );
            }
        }
    }
}

/// How a sequential mode is solved: `m.solver_options` strings on the Rust path (shooting.md §6).
#[derive(Clone, Debug, PartialEq)]
pub struct ShootingSettings {
    /// Multiple shooting (`shooting multiple`) instead of single shooting.
    pub multiple: bool,
    /// `radau`, `rk45` or `lobatto` (GEKKO's collocation with NODES, one step per interval).
    pub integrator: String,
    /// Relative tolerance of the adaptive integrators.
    pub rtol: f64,
    /// Absolute tolerance of the adaptive integrators.
    pub atol: f64,
    /// IMODE 8/9: the Lagrangian Hessian (`hessian bfgs|bfgs-dense|fd`, or the default).
    pub hessian: ShootingHessian,
}

/// Lagrangian Hessian of the shooting NLP (shooting.md §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShootingHessian {
    /// No `hessian` option: as `hessian bfgs`.
    Default,
    /// `hessian bfgs` (the default): the structured Hessian with partitioned BFGS integration
    /// curvature in multiple shooting (shooting.md §5.3), the dense BFGS in single shooting.
    Bfgs,
    /// `hessian bfgs-dense`: damped BFGS dense on the nonlinear columns, in both methods.
    DenseBfgs,
    /// `hessian fd`: finite differences of the exact Lagrangian gradient (in multiple shooting,
    /// the structured form of §5.4: the remedy for singular arcs).
    FiniteDifference,
}

/// The shooting settings of a sequential mode, with their defaults (single shooting for
/// IMODE 7, multiple for 8 and 9; Radau IIA; rtol 1e-8, atol 1e-10). Strings that are not a
/// shooting option are reported in `diags`.
pub fn shooting_settings(raw: &RawModel, diags: &mut Vec<Diagnostic>) -> ShootingSettings {
    let mut s = ShootingSettings {
        multiple: imode(raw) != 7,
        integrator: "radau".into(),
        rtol: 1e-8,
        atol: 1e-10,
        hessian: ShootingHessian::Default,
    };
    for opt in &raw.solver_options {
        let words: Vec<&str> = opt.split_whitespace().collect();
        let bad = |what: &str| {
            unsupported(
                format!("m.solver_options entry {opt:?}: {what}"),
                "model.solver_options",
            )
            .entity("m.solver_options")
            .remedy("use 'shooting single|multiple', 'integrator radau|rk45|lobatto', 'hessian bfgs|bfgs-dense|fd', 'integrator_rtol <x>' or 'integrator_atol <x>'")
        };
        match words.as_slice() {
            ["shooting", "single"] => s.multiple = false,
            ["shooting", "multiple"] => s.multiple = true,
            ["integrator", m @ ("radau" | "rk45" | "lobatto")] => s.integrator = m.to_string(),
            ["hessian", "bfgs"] => s.hessian = ShootingHessian::Bfgs,
            ["hessian", "bfgs-dense"] => s.hessian = ShootingHessian::DenseBfgs,
            ["hessian", "fd"] => s.hessian = ShootingHessian::FiniteDifference,
            [key @ ("integrator_rtol" | "integrator_atol"), v] => match v.parse::<f64>() {
                Ok(x) if x > 0.0 && x.is_finite() => {
                    if *key == "integrator_rtol" {
                        s.rtol = x
                    } else {
                        s.atol = x
                    }
                }
                _ => diags.push(bad("the tolerance must be a positive number")),
            },
            _ => diags.push(bad("not an option of the Rust shooting methods")),
        }
    }
    s
}

/// The IMODE of a raw model (GEKKO's default is 3).
pub fn imode(raw: &RawModel) -> i64 {
    raw.global_options
        .get("IMODE")
        .and_then(OptionValue::as_f64)
        .unwrap_or(3.0) as i64
}

/// Lower a dynamic model (IMODE 4 to 6) and transcribe it on `m.time` with `NODES` collocation
/// points per interval (docs/numerical/collocation.md), or an IMODE 2 model and copy it once per
/// data row (docs/numerical/estimation.md).
pub fn lower_dynamic(raw: &RawModel, purpose: LowerPurpose) -> Result<Transcription, ModelError> {
    lower_dynamic_parts(raw, purpose).map(|(_, t)| t)
}

/// [`lower_dynamic`] that also returns the lowered model before transcription.
pub fn lower_dynamic_parts(
    raw: &RawModel,
    purpose: LowerPurpose,
) -> Result<(Model, Transcription), ModelError> {
    let model = lower(raw, purpose)?;
    if imode(raw) == 2 {
        let t = replicate(&model, data_rows(raw))?;
        return Ok((model, t));
    }
    let nodes = raw
        .global_options
        .get("NODES")
        .and_then(OptionValue::as_f64)
        .unwrap_or(2.0);
    if nodes.fract() != 0.0 || nodes < 0.0 {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!("NODES={nodes} is not a whole number"),
        )
        .entity("m.options.NODES")
        .into());
    }
    let time = raw.time.clone().unwrap_or_default();
    let t = transcribe(&model, &time, nodes as usize).map_err(|mut e| {
        for d in &mut e.diagnostics {
            if d.entity.is_none() {
                d.entity = Some("m.time / m.options.NODES".into());
            }
        }
        e
    })?;
    Ok((model, t))
}

/// Collect all diagnostics without producing a model (for `gekko_rust.check`).
pub fn check(raw: &RawModel, purpose: LowerPurpose) -> Vec<Diagnostic> {
    match lower(raw, purpose) {
        Ok(_) => Vec::new(),
        Err(e) => e.diagnostics,
    }
}

fn fv_status(e: &RawEntity) -> f64 {
    e.options
        .get("STATUS")
        .and_then(OptionValue::as_f64)
        .unwrap_or(0.0)
}

fn opt(e: &RawEntity, name: &str) -> Option<f64> {
    e.options.get(name).and_then(OptionValue::as_f64)
}

/// COLDSTART ≥ 1 turns every FV, MV and CV STATUS off for this solve (global.rst, COLDSTART;
/// A-25).
pub fn cold_start(raw: &RawModel) -> i64 {
    global(raw, "COLDSTART").unwrap_or(0.0).max(0.0) as i64
}

fn global(raw: &RawModel, name: &str) -> Option<f64> {
    raw.global_options.get(name).and_then(OptionValue::as_f64)
}

/// IMODE 6: the decision an FV/MV with `STATUS=1` becomes, with its documented option effects
/// (mpc-option-semantics.md part 2, assumption A-18). `None` for anything else.
fn dynamic_decision(raw: &RawModel, e: &RawEntity, imode: i64) -> Option<DecisionSpec> {
    if ![2, 5, 6].contains(&imode) || opt(e, "STATUS").unwrap_or(0.0) == 0.0 || cold_start(raw) >= 1
    {
        return None;
    }
    let kind = match e.class {
        EntityClass::FV => DecisionKind::Constant,
        EntityClass::MV => DecisionKind::Piecewise,
        _ => return None,
    };
    let big = |v: f64| {
        if v.abs() >= 1e20 {
            f64::INFINITY
        } else {
            v.abs()
        }
    };
    let dmax = opt(e, "DMAX").map_or(f64::INFINITY, big);
    let step = opt(e, "MV_STEP_HOR")
        .filter(|&v| v >= 1.0)
        .or_else(|| global(raw, "MV_STEP_HOR"))
        .unwrap_or(1.0)
        .max(1.0) as usize;
    Some(DecisionSpec {
        kind,
        step,
        // IMODE 2: rows are separate data sets, moves between them cost nothing (A-24).
        move_cost: if kind == DecisionKind::Piecewise && imode != 2 {
            opt(e, "DCOST").unwrap_or(DEFAULT_DCOST)
        } else {
            0.0
        },
        move_cost_slope: global(raw, "MV_DCOST_SLOPE").unwrap_or(0.1),
        // IMODE 5 measures moves with the estimation norm (EV_TYPE), IMODE 6 with CV_TYPE
        // (exam_2015_2.py's IMODE 5 reference: squared moves with EV_TYPE = 2, A-24).
        move_norm: move_norm(raw, imode),
        max_up: opt(e, "DMAXHI").map_or(dmax, big).min(dmax),
        max_down: opt(e, "DMAXLO").map_or(dmax, big).min(dmax),
        cost: opt(e, "COST").unwrap_or(0.0),
        linear: kind == DecisionKind::Piecewise
            && opt(e, "MV_TYPE")
                .or_else(|| global(raw, "MV_TYPE"))
                .unwrap_or(0.0)
                == 1.0,
    })
}

/// APMonitor's default SP, SPHI and SPLO of a CV (A-45): the value its model file declares, which
/// GEKKO writes only for a scalar VALUE (1, APMonitor's own default, for an array), frozen on the
/// first solve of the model. tuning_params.rst documents 0 and ±1e20 instead; neither reproduces
/// APMonitor 1.0.3 (`tools/reference/probes/cv_default_band_probe.py`).
fn default_set_point(raw: &RawModel, e: &RawEntity) -> f64 {
    if let Some(c) = raw.cv_set_points.get(&e.name) {
        return *c;
    }
    match &e.value {
        RawValue::Scalar(v) => *v,
        _ => 1.0,
    }
}

/// The dead band `[SPLO, SPHI]` of a CV with CV_TYPE = 1 (A-45). APMonitor uses both only when
/// both are set; on the first solve of a model with one of them unset it collapses the band to
/// the default set point, and on later solves the unset one takes that value.
fn set_point_band(raw: &RawModel, e: &RawEntity) -> (f64, f64) {
    let c = default_set_point(raw, e);
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    match (opt(e, "SPLO"), opt(e, "SPHI")) {
        (Some(lo), Some(hi)) => (lo, hi),
        (lo, hi) if !first_solve => (lo.unwrap_or(c), hi.unwrap_or(c)),
        _ => (c, c),
    }
}

/// IMODE 3 and 6: the set-point objective of a CV with `STATUS=1`, from its options with the
/// documented defaults (tuning_params.rst; mpc-option-semantics.md part 2) except the set points
/// (A-45). `None` for anything else, IMODE 1 included (a CV is a plain variable there).
fn dynamic_control(raw: &RawModel, e: &RawEntity, imode: i64) -> Option<ControlSpec> {
    if !(imode == 6 || imode == 3)
        || e.class != EntityClass::CV
        || opt(e, "STATUS").unwrap_or(0.0) == 0.0
        || cold_start(raw) >= 1
    {
        return None;
    }
    let inf = |v: f64| {
        if v >= 1e20 {
            f64::INFINITY
        } else if v <= -1e20 {
            f64::NEG_INFINITY
        } else {
            v
        }
    };
    Some(ControlSpec {
        norm: if global(raw, "CV_TYPE").unwrap_or(1.0) == 2.0 {
            2
        } else {
            1
        },
        sp: opt(e, "SP").unwrap_or_else(|| default_set_point(raw, e)),
        sphi: inf(set_point_band(raw, e).1),
        splo: inf(set_point_band(raw, e).0),
        wsp: opt(e, "WSP").unwrap_or(20.0),
        wsphi: opt(e, "WSPHI").unwrap_or(20.0),
        wsplo: opt(e, "WSPLO").unwrap_or(20.0),
        // tuning_params.rst documents 60, but APMonitor uses 1: hw_NMPC.py (TR_INIT = 1, TAU not
        // set) reproduces its objective 68.30637 with 1 (68.30640) and gives 8.19 with 60 (A-18).
        tau: opt(e, "TAU").unwrap_or(1.0),
        tr_init: opt(e, "TR_INIT").unwrap_or(0.0).clamp(0.0, 2.0) as u8,
        tr_open: opt(e, "TR_OPEN").unwrap_or(1.0),
        cost: opt(e, "COST").unwrap_or(0.0),
        weight_start: global(raw, "CV_WGT_START").unwrap_or(0.0).max(0.0) as usize,
        weight_slope: global(raw, "CV_WGT_SLOPE").unwrap_or(0.0),
        bias: 0.0,
        tr_start: None,
    })
}

/// IMODE 3: the set-point terms of a CV `y` with `STATUS=1` at its one point (A-45, measured on
/// APMonitor 1.0.3): `WSP·(y − SP)²` with CV_TYPE = 2, `WSPHI·max(0, y − SPHI) + WSPLO·max(0,
/// SPLO − y)` with CV_TYPE = 1 (each max an ℓ₁ slack `s ≥ 0`, `s ≥ gap`), and `COST·y`.
fn steady_control(b: &mut ModelBuilder, name: &str, id: VariableId, spec: &ControlSpec) {
    let y = b.var(id);
    let o = |what: &str, formula: &str| origin(format!("{name} {what}"), Some(formula));
    if spec.norm == 2 {
        if spec.wsp != 0.0 {
            let sp = b.num(spec.sp);
            let d = b.sub(y, sp);
            let two = b.num(2.0);
            let sq = b.pow(d, two);
            let w = b.num(spec.wsp);
            let t = b.mul(w, sq);
            b.objective(t, Sense::Minimize, o("set point", "WSP (y - SP)^2"));
        }
    } else {
        for (upper, bound, weight) in [
            (true, spec.sphi, spec.wsphi),
            (false, spec.splo, spec.wsplo),
        ] {
            if !bound.is_finite() || weight == 0.0 {
                continue;
            }
            let tag = if upper { "SPHI" } else { "SPLO" };
            let s = b.variable(
                format!("{name}.s_{}", tag.to_lowercase()),
                0.0,
                Some(0.0),
                None,
            );
            let sv = b.var(s);
            let bd = b.num(bound);
            let gap = if upper { b.sub(y, bd) } else { b.sub(bd, y) };
            b.greater_equal(sv, gap, o(&format!("{tag} slack"), "s >= gap"));
            let w = b.num(weight);
            let t = b.mul(w, sv);
            b.objective(
                t,
                Sense::Minimize,
                o(&format!("{tag} band"), "W max(0, gap)"),
            );
        }
    }
    if spec.cost != 0.0 {
        let c = b.num(spec.cost);
        let t = b.mul(c, y);
        b.objective(t, Sense::Minimize, o("cost", "COST y"));
    }
}

/// IMODE 6, TR_INIT = 1 (A-28): where a CV's reference trajectories `[SP, SPHI, SPLO]` start on
/// the next solve, given their values `refs` at the grid points of this one: their values at
/// `t_s`, TIME_SHIFT `s` steps on. APMonitor re-centers them at the measured value on a cold
/// start only, and the first solve counts as one for the next solve too: in `hw_NMPC.py` and
/// `mpc_nonlinear.py` the second solve starts at `y(t_0)` again and the later ones continue.
/// `None` when the next solve re-centers.
pub fn next_reference_start(
    raw: &RawModel,
    spec: &ControlSpec,
    refs: &[Vec<f64>; 3],
) -> Option<[f64; 3]> {
    let first_solve = global(raw, "CYCLECOUNT").unwrap_or(0.0) == 0.0;
    if spec.tr_init != 1 || first_solve || cold_start(raw) >= 1 {
        return None;
    }
    let at = |r: &Vec<f64>| r[time_shift(raw).min(r.len().saturating_sub(1))];
    Some([at(&refs[0]), at(&refs[1]), at(&refs[2])])
}

/// IMODE 2 and 5: the measurement objective of a CV with `FSTATUS=1` (imode.rst "Estimation";
/// defaults from CV_options.rst; docs/numerical/estimation.md). STATUS has no effect there.
fn estimate_spec(raw: &RawModel, e: &RawEntity, imode: i64) -> Option<EstimateSpec> {
    if ![2, 5].contains(&imode)
        || e.class != EntityClass::CV
        // tuning_params.rst documents FSTATUS default 1.0 (CV_options.rst says 0); the APMonitor
        // reference of exam_2015_2.py (IMODE 5) fits a CV that leaves FSTATUS unset (A-24).
        || opt(e, "FSTATUS").unwrap_or(1.0) == 0.0
        // A cold start is a simulation: hw_HIV.py's COLDSTART = 2 solve fits nothing (APMonitor
        // objective 0 with the CV's FSTATUS at its default 1; A-25).
        || cold_start(raw) >= 1
    {
        return None;
    }
    Some(EstimateSpec {
        norm: if global(raw, "EV_TYPE").unwrap_or(1.0) == 2.0 {
            2
        } else {
            1
        },
        weight: opt(e, "WMEAS").unwrap_or(20.0),
        // CV_options.rst lists 1.0e-3; tuning_params.rst says 1.0 (A-24).
        gap: opt(e, "MEAS_GAP").unwrap_or(1e-3),
        model_weight: opt(e, "WMODEL").unwrap_or(2.0),
        slope: global(raw, "EV_WGT_SLOPE").unwrap_or(0.0),
    })
}

/// A measured CV's values, one per row or time point (a scalar applies to all of them).
fn measurements(e: &RawEntity, n: usize) -> Option<Vec<f64>> {
    match &e.value {
        RawValue::Scalar(v) => Some(vec![*v; n]),
        RawValue::Array(a) if a.len() == 1 => Some(vec![a[0]; n]),
        RawValue::Array(a) if a.len() == n => Some(a.clone()),
        _ => None,
    }
}

/// NODES, collocation points per interval including both ends (default 2, as in transcription).
fn nodes_of(raw: &RawModel) -> usize {
    global(raw, "NODES").unwrap_or(2.0).max(0.0) as usize
}

/// TIME_SHIFT in time steps (default 1; global.rst).
fn time_shift(raw: &RawModel) -> usize {
    global(raw, "TIME_SHIFT").unwrap_or(1.0).max(0.0) as usize
}

/// FSTATUS with its default: 1 for FV, MV and CV (MV_options.rst, tuning_params.rst; A-24).
fn fstatus(e: &RawEntity) -> f64 {
    opt(e, "FSTATUS").unwrap_or(1.0)
}

/// Whether a measurement replaces the entity's values on this solve: APMonitor applies MEAS
/// only to an entity whose values the user did not set since the last solve (GEKKO's change
/// flag is False; mhe_example.py: `tc.VALUE = 300` wins over `tc.MEAS = 280` on the first
/// solve). Contracts A-26.
fn meas_applies(e: &RawEntity) -> Option<f64> {
    if e.change != RawChange::Unchanged || fstatus(e) == 0.0 {
        return None;
    }
    opt(e, "MEAS")
}

/// `a` moved `s` steps toward `t_0`, its last value repeated (TIME_SHIFT).
fn shifted(a: &[f64], s: usize) -> Vec<f64> {
    let n = a.len();
    (0..n).map(|k| a[(k + s).min(n - 1)]).collect()
}

/// Cycling (docs/numerical/estimation.md "Cycling", A-26): the entity as APMonitor sees it on
/// this solve of a dynamic mode.
///
/// - After the first solve, values the user did not set are the previous solution moved
///   TIME_SHIFT steps toward `t_0` (the last value repeated). APMonitor keeps that state; GEKKO
///   holds the same numbers in VALUE, rounded by APMonitor to about 9 digits. An FV/MV's
///   shifted values are clipped to its bounds (mpc_closedloop.py: `u[0]` = UPPER = 10 after
///   `u[1]` = 10.000000098). Listed changed indices keep the user's values.
/// - The MEAS of an FV or MV (when [`meas_applies`]) replaces its value over the whole horizon
///   in IMODE 4 and, with STATUS=0, in IMODE 6 (hw_MHEandMPC.py, mhe_example.py); in IMODE 5
///   only at `t_N`, the newest point of the estimation window (mhe_example.py), and for an MV
///   with STATUS=1 in IMODE 6 only at `t_0`, the value already applied.
fn cycled(
    raw: &RawModel,
    e: &RawEntity,
    imode: i64,
    n_time: usize,
    first_solve: bool,
) -> RawEntity {
    let mut e = e.clone();
    if imode == 2 && !first_solve && e.change == RawChange::Unchanged {
        // IMODE 2 solved again with a different number of rows (gekko brain.think after learn,
        // A-34): an unchanged array of the old length holds no data for the new rows. Equal
        // values (an FV's one value) apply to every row; a variable's values are only a guess, so
        // its first value is used and, for a CV, there are no measurements on this solve. A
        // parameter with differing values stays an error.
        let rows = data_rows(raw);
        if let RawValue::Array(a) = &e.value {
            if a.len() > 1 && a.len() != rows {
                let same = a.iter().all(|&v| v == a[0]);
                let is_var = matches!(
                    e.class,
                    EntityClass::Var | EntityClass::SV | EntityClass::CV
                );
                if same || is_var {
                    e.value = RawValue::Scalar(a[0]);
                }
                if is_var && !same {
                    e.options.insert("FSTATUS".into(), OptionValue::Float(0.0));
                }
            }
        }
        return e;
    }
    if STEADY_IMODES.contains(&imode) || n_time < 2 {
        return e;
    }
    let is_param = matches!(e.class, EntityClass::FV | EntityClass::MV);
    let clip = |v: f64| {
        if !is_param {
            return v;
        }
        let v = e.lower.map_or(v, |l| v.max(l));
        e.upper.map_or(v, |u| v.min(u))
    };
    let s = time_shift(raw);
    if !first_solve && s > 0 && e.change != RawChange::All {
        if let RawValue::Array(a) = &e.value {
            if a.len() == n_time {
                let mut out: Vec<f64> = shifted(a, s).into_iter().map(clip).collect();
                // IMODE 6: an MV decision that receives measurements (FSTATUS = 1, the default)
                // keeps its value at t_0, the last measured one (its value at the first solve
                // until a MEAS arrives): hw_NMPC.py's Tc(t_0) stays 300 on every recorded cycle.
                // With FSTATUS = 0 t_0 shifts like the rest (mpc_closedloop.py, hw_LMPC.py).
                if e.class == EntityClass::MV
                    && imode == 6
                    && fstatus(&e) != 0.0
                    && dynamic_decision(raw, &e, imode).is_some()
                {
                    out[0] = a[0];
                }
                if let RawChange::Indices(ix) = &e.change {
                    for &i in ix {
                        if let (Some(o), Some(&v)) = (out.get_mut(i), a.get(i)) {
                            *o = v;
                        }
                    }
                }
                e.value = RawValue::Array(out);
            }
        }
    }
    if !is_param {
        // IMODE 6: a measured CV without set-point terms (STATUS = 0) starts from its measurement
        // (hw_NMPC.py: Ca(t_0) = MEAS with BIAS 0 on every cycle, while the controlled T keeps
        // its shifted value and gets a BIAS; A-26).
        if e.class == EntityClass::CV
            && imode == 6
            && !first_solve
            && opt(&e, "STATUS").unwrap_or(0.0) == 0.0
        {
            if let Some(meas) = meas_applies(&e) {
                let mut a = match &e.value {
                    RawValue::Scalar(v) => vec![*v; n_time],
                    RawValue::Array(a) if a.len() == 1 => vec![a[0]; n_time],
                    RawValue::Array(a) if a.len() == n_time => a.clone(),
                    _ => return e,
                };
                a[0] = meas;
                e.value = RawValue::Array(a);
            }
        }
        return e;
    }
    let Some(meas) = meas_applies(&e) else {
        return e;
    };
    let mut a = match &e.value {
        RawValue::Scalar(v) => vec![*v; n_time],
        RawValue::Array(a) if a.len() == 1 => vec![a[0]; n_time],
        RawValue::Array(a) if a.len() == n_time => a.clone(),
        _ => return e,
    };
    let decision = dynamic_decision(raw, &e, imode).is_some();
    match (imode, decision) {
        (5, false) if e.class == EntityClass::MV => a[n_time - 1] = meas,
        (4, _) | (5, false) | (6, false) => a.iter_mut().for_each(|x| *x = meas),
        (6, true) if e.class == EntityClass::MV => a[0] = meas,
        _ => return e, // rejected by check_entity
    }
    e.value = RawValue::Array(a);
    e
}

/// IMODE 6: the bias of a CV, `MEAS − y(t_0)` when its measurement applies on this solve after
/// the first (mpc_closedloop.py call 2: BIAS = 0.939413102 − 0.957254666 = −0.017841564), the
/// given BIAS otherwise (the previous solve's, as GEKKO stores it; 0 by default, so a first
/// solve's MEAS has no effect, A-22, A-26). `y(t_0)` is the shifted value.
fn cv_bias(e: &RawEntity, first_solve: bool) -> f64 {
    let given = opt(e, "BIAS").unwrap_or(0.0);
    if first_solve {
        return given;
    }
    let y0 = match &e.value {
        RawValue::Scalar(v) => Some(*v),
        RawValue::Array(a) => a.first().copied(),
        RawValue::Symbolic(_) => None,
    };
    match (meas_applies(e), y0) {
        (Some(m), Some(y0)) => m - y0,
        _ => given,
    }
}

/// IMODE 5: the measurements a CV is fitted to on this solve and the prior model values, one
/// entry per collocation node (`t_0`, then each interval's interior nodes and end point), NaN
/// where a node has none (A-26, A-27). IMODE 2 uses the values as they are, one per row.
///
/// - On a first solve, or when the user set the CV's values, the grid points take those values
///   as measurements and priors and the interior nodes have neither. A MEAS set together with new
///   values never reaches APMonitor: GEKKO's `_write_csv` puts the text "measurement" in the cell
///   `t_{N − FDELAY}` and clears MEAS before writing measurements.dbs, so that node has neither a
///   measurement nor a prior (mhe_example.py call 1: APMonitor's objective 0.157532 is the
///   WMODEL terms at t_1..t_4 alone).
/// - After that, the previous solve's window ([`cycle_window`]); a MEAS that applies is the
///   newest measurement, at the grid point `t_{N − FDELAY}`.
fn measurement_window(
    raw: &RawModel,
    e: &RawEntity,
    values: Vec<f64>,
    imode: i64,
    first_solve: bool,
    nodes: usize,
) -> (Vec<f64>, Vec<f64>) {
    if imode != 5 {
        return (values.clone(), values);
    }
    let n = values.len();
    let m = nodes.max(2) - 1;
    let nn = 1 + n.saturating_sub(1) * m;
    let delay = opt(e, "FDELAY").unwrap_or(0.0).max(0.0) as usize;
    let newest = n.checked_sub(1 + delay).map(|k| k * m);
    let state = raw.measurement_windows.get(&e.name).filter(|w| {
        !first_solve
            && e.change == RawChange::Unchanged
            && [w.measurements.len(), w.prior.len(), w.solution.len()] == [nn; 3]
    });
    let (mut w, p) = match state {
        Some(st) => cycle_window(st, time_shift(raw), m),
        None => {
            let mut p = vec![f64::NAN; nn];
            for (k, v) in values.iter().enumerate() {
                p[k * m] = *v;
            }
            if e.change != RawChange::Unchanged && e.options.contains_key("MEAS") {
                if let Some(x) = newest.and_then(|i| p.get_mut(i)) {
                    *x = f64::NAN;
                }
            }
            (p.clone(), p)
        }
    };
    if let Some(meas) = meas_applies(e) {
        if let Some(x) = newest.and_then(|i| w.get_mut(i)) {
            *x = meas;
        }
    }
    (w, p)
}

/// The estimation window of the next solve from the previous one (`m` nodes per interval after
/// its start, TIME_SHIFT `s` intervals), as APMonitor keeps it: reproduces all 50 recorded
/// objectives of mhe_example.py (NODES = 3) at APMonitor's points to 3.5e-5 (A-27).
///
/// 1. A node that had a measurement or a prior takes the previous solution as its prior.
/// 2. Measurements and priors move `s · m` nodes toward `t_0`.
/// 3. In the new intervals, a grid point repeats the last measurement and takes the previous
///    solution at `t_N` as its prior; an interior node copies both from the grid point before it
///    (data are held over an interval like a parameter, A-15).
fn cycle_window(st: &RawWindow, s: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let nn = st.measurements.len();
    let prior: Vec<f64> = (0..nn)
        .map(|i| {
            if st.prior[i].is_nan() && st.measurements[i].is_nan() {
                f64::NAN
            } else {
                st.solution[i]
            }
        })
        .collect();
    let off = s * m;
    let (last_meas, last_sol) = (st.measurements[nn - 1], st.solution[nn - 1]);
    let mut w = vec![f64::NAN; nn];
    let mut p = vec![f64::NAN; nn];
    for i in 0..nn {
        if i + off < nn {
            w[i] = st.measurements[i + off];
            p[i] = prior[i + off];
        } else if i % m == 0 {
            w[i] = last_meas;
            p[i] = last_sol;
        } else {
            let g = i - i % m;
            w[i] = w[g];
            p[i] = p[g];
        }
    }
    (w, p)
}

/// Estimation options with no supported meaning yet are rejected before solving.
fn estimation_options(raw: &RawModel, imode: i64, diags: &mut Vec<Diagnostic>) {
    if ![2, 5].contains(&imode) {
        return;
    }
    let ev = global(raw, "EV_TYPE").unwrap_or(1.0);
    if ev != 1.0 && ev != 2.0 {
        diags.push(
            unsupported(
                format!("EV_TYPE={ev} is not supported (1: absolute error, 2: squared error)"),
                "opt.ev_type",
            )
            .entity("m.options.EV_TYPE"),
        );
    }
    for e in raw.variables.iter().chain(&raw.parameters) {
        let f = opt(e, "FSTATUS").unwrap_or(0.0);
        if f != 0.0 && f != 1.0 && matches!(e.class, EntityClass::CV) {
            diags.push(
                unsupported(
                    format!("FSTATUS={f} (a partial measurement update) is not supported"),
                    "cv.fstatus",
                )
                .entity(format!("variable {}", e.name)),
            );
        }
        if opt(e, "PSTATUS").is_some_and(|p| p != 1.0) {
            diags.push(
                unsupported(
                    "PSTATUS other than 1 (a bad instrument) is not supported",
                    "cv.pstatus",
                )
                .entity(format!("entity {}", e.name)),
            );
        }
    }
}

/// Norm of the MV move penalty: EV_TYPE in IMODE 5, CV_TYPE otherwise.
fn move_norm(raw: &RawModel, imode: i64) -> u8 {
    let key = if imode == 5 { "EV_TYPE" } else { "CV_TYPE" };
    if global(raw, key).unwrap_or(1.0) == 2.0 {
        2
    } else {
        1
    }
}

/// IMODE 5: the move penalty of an MV with STATUS=0, a constant of its given values
/// `DCOST Σ_k (1 + slope (k − 1)) |Δu_k|^norm` that APMonitor includes in the objective (the
/// exam_2015_2.py reference reports it: 402.37 of its 39721.74, A-24).
fn fixed_mv_move_cost(raw: &RawModel, e: &RawEntity, values: &[f64], imode: i64) -> f64 {
    let dcost = opt(e, "DCOST").unwrap_or(DEFAULT_DCOST);
    let slope = global(raw, "MV_DCOST_SLOPE").unwrap_or(0.1);
    let norm = move_norm(raw, imode);
    values
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let d = (w[1] - w[0]).abs();
            dcost * (1.0 + slope * i as f64) * if norm == 2 { d * d } else { d }
        })
        .sum()
}

/// APMonitor's default MV DCOST (tuning_params: "Default Value: 0.00001").
const DEFAULT_DCOST: f64 = 1e-5;

/// An FV with `STATUS=1` in IMODE 3 is a decision variable. In IMODE 1 (simulation) GEKKO/
/// APMonitor leave STATUS without effect, so the FV stays a fixed value (A-11).
fn is_decision_fv(e: &RawEntity, imode: i64) -> bool {
    matches!(e.class, EntityClass::FV | EntityClass::MV) && imode == 3 && fv_status(e) != 0.0
}

fn check_bounds(e: &RawEntity, diags: &mut Vec<Diagnostic>) {
    if let (Some(l), Some(u)) = (e.lower, e.upper) {
        if l > u {
            diags.push(
                Diagnostic::new(
                    ErrorKind::InvalidModel,
                    format!("lower bound {l} exceeds upper bound {u}"),
                )
                .entity(format!("parameter {}", e.name)),
            );
        }
    }
}

fn check_entity(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) {
    let what = match e.class {
        EntityClass::Param | EntityClass::FV | EntityClass::MV => "parameter",
        _ => "variable",
    };
    // Measurement feedback (MEAS with FSTATUS; cycling, A-26). Supported where the references
    // show its effect: an FV/MV in the dynamic modes (whole horizon, or t_N in IMODE 5, or t_0
    // for an IMODE 6 decision), a CV in IMODE 5 (measurement window) and IMODE 6 (BIAS; A-22 on
    // the first solve), and a CV in IMODE 4, where APMonitor reports it without using it.
    if e.options.contains_key("MEAS") && fstatus(e) != 0.0 {
        let dynamic = [4, 5, 6].contains(&imode);
        let status = opt(e, "STATUS").unwrap_or(0.0) != 0.0;
        let feature = match e.class {
            EntityClass::MV if !dynamic || (imode == 5 && status) => Some("mv.meas"),
            EntityClass::FV if !dynamic || (imode != 4 && status) => Some("fv.meas"),
            EntityClass::SV => Some("sv.meas"),
            EntityClass::CV if !dynamic => Some("cv.meas"),
            _ => None,
        };
        if let Some(feature) = feature {
            diags.push(
                unsupported(
                    format!(
                        "MEAS (measurement feedback) on this entity is not supported in IMODE {imode}"
                    ),
                    feature,
                )
                .entity(format!("{what} {}", e.name))
                .remedy(format!("set {}.VALUE instead of MEAS", e.name)),
            );
        }
        let f = fstatus(e);
        if f != 1.0 && matches!(e.class, EntityClass::FV | EntityClass::MV) {
            diags.push(
                unsupported(
                    format!("FSTATUS={f} (a partial measurement update) is not supported"),
                    "mv.fstatus",
                )
                .entity(format!("{what} {}", e.name)),
            );
        }
    }
    match e.class {
        EntityClass::Param | EntityClass::Var => {}
        EntityClass::FV => {
            // Simulation (IMODE 1 and 4) has no degrees of freedom: STATUS has no effect (A-11).
            if fv_status(e) != 0.0 && !SUPPORTED_IMODES.contains(&imode) {
                diags.push(
                    unsupported(
                        "FV with STATUS=1 is supported only in IMODE 3 (steady-state optimization)",
                        "fv.status",
                    )
                    .entity(format!("parameter {}", e.name)),
                );
            }
        }
        // IMODE 4 is simulation: an MV is an input trajectory, SV and CV are state variables, and
        // their tuning options have no effect (A-16).
        EntityClass::MV if [2, 4, 5, 6].contains(&imode) => {}
        // Estimation: SVs are state variables; a CV is one too, fitted to its values when
        // FSTATUS=1 (estimation.md).
        EntityClass::SV | EntityClass::CV if imode == 2 || imode == 5 => {}
        EntityClass::SV | EntityClass::CV if imode == 4 => {}
        EntityClass::SV if imode == 6 => {}
        // Steady state: an SV is a plain variable (APMonitor IMODE 1/3; probe 2026-12-11).
        EntityClass::SV if imode == 1 || imode == 3 => {}
        // Steady state: an MV is an FV (STATUS=1 a decision in IMODE 3, DMAX a move limit; A-43).
        EntityClass::MV if imode == 1 || imode == 3 => {}
        // A CV in IMODE 6 is a state variable; with STATUS=1 it also adds set-point terms. In
        // steady state it is a variable, with set-point terms in IMODE 3 only (A-45).
        EntityClass::CV if imode == 6 || imode == 1 || imode == 3 => {}
        EntityClass::MV => diags.push(
            unsupported(
                "MV is supported only in IMODE 4 (simulation) so far",
                "entity.mv",
            )
            .entity(format!("parameter {}", e.name)),
        ),
        EntityClass::SV => diags.push(
            unsupported(
                "SV is supported only in IMODE 4 (simulation) so far",
                "entity.sv",
            )
            .entity(format!("variable {}", e.name)),
        ),
        EntityClass::CV => diags.push(
            unsupported("CV is not supported in this IMODE", "entity.cv")
                .entity(format!("variable {}", e.name)),
        ),
    }
}

/// Steady-state value of an entity (GEKKO IMODE 1/3 allow scalars only).
/// Dynamic modes: an array value with one entry per time point becomes a trajectory. A scalar
/// (or one-element array) stays a scalar and is used at every time point.
fn trajectory(
    e: &RawEntity,
    dynamic: bool,
    n_time: usize,
    diags: &mut Vec<Diagnostic>,
) -> Option<Values> {
    match (&e.value, dynamic) {
        (RawValue::Array(a), true) if a.len() > 1 => {
            if a.len() == n_time {
                Some(Values::Trajectory(a.iter().map(|&v| clip(e, v)).collect()))
            } else {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!(
                            "{} values for a time grid of {n_time} points (m.time)",
                            a.len()
                        ),
                    )
                    .entity(format!("entity {}", e.name)),
                );
                None
            }
        }
        _ => None,
    }
}

/// A value outside `[LOWER, UPPER]` is moved to the nearer limit before solving (tuning_params.rst,
/// UPPER/LOWER: "If the variable guess value is above the upper limit, it is adjusted to the upper
/// limit"; A-19, checked on hw_MHEandMPC.py, where an FV given 10 with limits [1, 3] acts as 3).
fn clip(e: &RawEntity, v: f64) -> f64 {
    match (e.lower, e.upper) {
        (Some(l), Some(u)) if l > u => v, // reported as InvalidModel elsewhere
        (l, u) => v
            .max(l.unwrap_or(f64::NEG_INFINITY))
            .min(u.unwrap_or(f64::INFINITY)),
    }
}

fn entity_scalar(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) -> f64 {
    clip(e, entity_scalar_raw(e, imode, diags))
}

fn entity_scalar_raw(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) -> f64 {
    let what = format!("entity {}", e.name);
    match &e.value {
        RawValue::Scalar(v) => *v,
        RawValue::Array(a) if a.len() == 1 => a[0],
        RawValue::Array(a) => {
            if STEADY_IMODES.contains(&imode) && imode != 2 {
                diags.push(
                    Diagnostic::new(
                        ErrorKind::InvalidModel,
                        format!("steady-state IMODE={imode} allows only scalar values, got an array of length {}", a.len()),
                    )
                    .entity(what),
                );
            }
            a.first().copied().unwrap_or(0.0)
        }
        RawValue::Symbolic(s) => {
            diags.push(
                unsupported(
                    "symbolic (expression) initial values are not supported",
                    "entity.symbolic_value",
                )
                .entity(what)
                .at(s.clone(), None),
            );
            0.0
        }
    }
}

/// Resolve an AST sub-tree into IR expressions (iterative; AST children precede parents).
fn resolve(
    ast: &Ast,
    root: usize,
    syms: &HashMap<String, Sym>,
    b: &mut ModelBuilder,
    src: &str,
    label: &str,
    dynamic: bool,
) -> Result<ExprId, Diagnostic> {
    let mut ids: Vec<Option<ExprId>> = vec![None; root + 1];
    // Only nodes reachable from root (both sides of an equation share one arena).
    let mut need = vec![false; root + 1];
    need[root] = true;
    for i in (0..=root).rev() {
        if !need[i] {
            continue;
        }
        match ast.nodes[i].kind {
            AstKind::Neg(a) | AstKind::Call(_, a) => need[a] = true,
            AstKind::Binary(_, a, c) => {
                need[a] = true;
                need[c] = true;
            }
            _ => {}
        }
    }
    let get = |ids: &Vec<Option<ExprId>>, k: usize| ids[k].expect("child resolved before parent");
    for i in 0..=root {
        if !need[i] {
            continue;
        }
        let n = &ast.nodes[i];
        let e = match &n.kind {
            AstKind::Num(v) => b.num(*v),
            AstKind::Name(name) => match syms.get(name) {
                Some(Sym::Const(v)) => b.num(*v),
                Some(Sym::Var(v)) => b.var(*v),
                Some(Sym::Param(p)) => b.param(*p),
                Some(Sym::Inter(e)) => *e,
                None => {
                    return Err(Diagnostic::new(
                        ErrorKind::UnknownName,
                        format!("unknown name '{name}'"),
                    )
                    .entity(label)
                    .at(src, Some(n.span)))
                }
            },
            AstKind::Deriv(name) => {
                match syms.get(name) {
                    Some(Sym::Var(v)) if dynamic => {
                        ids[i] = Some(b.deriv(*v));
                        continue;
                    }
                    // Steady state (IMODE 1-3): APMonitor sets every time derivative to zero
                    // (A-48), so a differential equation becomes its steady-state balance.
                    Some(Sym::Var(_)) => b.num(0.0),
                    _ => {
                        return Err(Diagnostic::new(
                            ErrorKind::UnknownName,
                            format!("'${name}' does not refer to a variable"),
                        )
                        .entity(label)
                        .at(src, Some(n.span)))
                    }
                }
            }
            AstKind::Neg(a) => {
                let x = get(&ids, *a);
                b.neg(x)
            }
            AstKind::Binary(op, a, c) => {
                let (x, y) = (get(&ids, *a), get(&ids, *c));
                b.binary(*op, x, y)
            }
            AstKind::Call(f, a) => {
                let x = get(&ids, *a);
                b.call(*f, x)
            }
        };
        ids[i] = Some(e);
    }
    Ok(get(&ids, root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::{RawChange, RawConst, RawIntermediate};
    use gekko_rs_core::CompiledModel;
    use std::collections::BTreeMap;

    fn var(name: &str, v: f64) -> RawEntity {
        RawEntity {
            name: name.into(),
            class: EntityClass::Var,
            integer: false,
            value: RawValue::Scalar(v),
            change: RawChange::All,
            lower: None,
            upper: None,
            options: BTreeMap::new(),
        }
    }

    fn base() -> RawModel {
        RawModel {
            schema_version: RAW_SCHEMA_VERSION.into(),
            ..Default::default()
        }
    }

    #[test]
    fn acceptance_model() {
        let mut r = base();
        r.variables = vec![var("v1", 2.0), var("v2", 3.0)];
        r.equations = vec!["(((v1)^(2))+v2)=7".into()];
        let m = lower(&r, LowerPurpose::Evaluate).unwrap();
        let c = CompiledModel::new(m).unwrap();
        let x = c.model().initial_point().unwrap();
        let res = c.evaluate_constraints(&x, &[]).unwrap();
        assert!(res[0].abs() < 1e-10);
    }

    #[test]
    fn intermediates_constants_objectives() {
        let mut r = base();
        r.constants = vec![
            RawConst {
                name: "k".into(),
                value: 2.0,
                expr: None,
            },
            RawConst {
                name: "k2".into(),
                value: f64::NAN,
                expr: Some("((k)/(2))".into()),
            },
        ];
        r.variables = vec![var("x", 3.0)];
        r.intermediates = vec![
            RawIntermediate {
                name: "i0".into(),
                expr: "((k)*(x))".into(),
            },
            RawIntermediate {
                name: "i1".into(),
                expr: "(i0+1)".into(),
            },
        ];
        r.equations = vec!["i1<=10".into()];
        r.objectives = vec!["minimize i1".into(), "maximize (-i0)".into()];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        assert_eq!(
            c.evaluate_constraints(&[3.0], &[]).unwrap(),
            vec![7.0 - 10.0]
        );
        assert_eq!(c.evaluate_objective(&[3.0], &[]).unwrap(), 7.0 + 6.0);
        assert_eq!(
            c.evaluate_intermediates(&[3.0], &[]).unwrap(),
            vec![6.0, 7.0]
        );
        let con = &c.model().constraints.as_slice()[0];
        assert_eq!((con.lower, con.upper), (f64::NEG_INFINITY, 0.0));
    }

    #[test]
    fn symbolic_constants_fold() {
        let mut r = base();
        let k = |name: &str, value: f64, expr: Option<&str>| RawConst {
            name: name.into(),
            value,
            expr: expr.map(Into::into),
        };
        r.constants = vec![k("c0", 0.03, None), k("c1", f64::NAN, Some("((c0)/(2))"))];
        r.variables = vec![var("x", 0.0)];
        r.equations = vec!["x=c1".into()];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        assert_eq!(c.evaluate_constraints(&[0.0], &[]).unwrap(), vec![-0.015]);
        r.constants[1].expr = Some("((x)/(2))".into());
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.entity.as_deref() == Some("constant c1")));
    }

    #[test]
    fn steady_state_derivative_is_zero() {
        // A-48: in IMODE 1-3 APMonitor sets every time derivative to zero.
        let mut r = base();
        r.variables = vec![var("x", 0.3), var("y", 0.0)];
        r.equations = vec!["((0.5)*($x))=((-x)+2)".into(), "$y=x-((2)*(y))".into()];
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        // Residuals are lhs - rhs with $x = $y = 0.
        assert_eq!(
            c.evaluate_constraints(&[2.0, 1.0], &[]).unwrap(),
            vec![0.0, 0.0]
        );
        assert_eq!(
            c.evaluate_constraints(&[1.0, 0.0], &[]).unwrap(),
            vec![-1.0, -1.0]
        );
        // A derivative of something that is not a variable is still an error.
        r.equations = vec!["$q=1".into()];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.kind == ErrorKind::UnknownName));
    }

    #[test]
    fn collects_all_problems() {
        let mut r = base();
        r.remote = true;
        r.variables = vec![var("x", 1.0), var("x", 2.0)];
        r.equations = vec!["y=1".into(), "(x+".into(), "$x=1".into()];
        r.objects = vec!["mixer_1 = mixer".into()];
        // Attribute connections of an unsupported object are covered by the object's own
        // diagnostic (test_mixer.py in the corpus).
        r.connections = vec![
            "p(1).n(end).x = fixed".into(),
            "x = mixer_1.x".into(),
            "mixer_1.y=0".into(),
            "mixer_1.*=mixer_1.inlet[1].*".into(),
        ];
        r.raw_apm = vec!["Model\nEnd Model".into()];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        let kinds: Vec<_> = e
            .diagnostics
            .iter()
            .map(|d| (d.kind, d.feature.clone()))
            .collect();
        let has = |k: ErrorKind, f: Option<&str>| {
            kinds.iter().any(|(kk, ff)| *kk == k && ff.as_deref() == f)
        };
        assert!(has(
            ErrorKind::UnsupportedFeature,
            Some("model.remote_true")
        ));
        assert!(has(ErrorKind::UnsupportedFeature, Some("obj.unknown")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("conn.position")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("model.raw")));
        assert!(has(ErrorKind::DuplicateName, None));
        assert!(has(ErrorKind::UnknownName, None));
        assert!(has(ErrorKind::ParseError, None));
        assert!(!e.diagnostics.iter().any(
            |d| d.kind == ErrorKind::InvalidModel && d.entity.as_deref() == Some("connection")
        ));
    }

    #[test]
    fn sum_object_and_alias() {
        // y = sum(v1, v2, v3) with v3 merged into v2 by Connection(v2, v3).
        let mut r = base();
        r.variables = vec![
            var("v1", 1.0),
            var("v2", 2.0),
            var("v3", 9.0),
            var("y", 0.0),
        ];
        r.objects = vec!["sum_1 = sum(3)".into()];
        r.connections = vec![
            "v1 = sum_1.x[1]".into(),
            "v2 = sum_1.x[2]".into(),
            "v3 = sum_1.x[3]".into(),
            "y = sum_1.y".into(),
            "v2=v3".into(),
        ];
        assert_eq!(
            connection_aliases(&r),
            vec![("v3".to_string(), "v2".to_string())]
        );
        let c = CompiledModel::new(lower(&r, LowerPurpose::Evaluate).unwrap()).unwrap();
        // Variables v1, v2, y; the sum row is y - (v1 + v2 + v2) = 0.
        assert_eq!(c.model().variables.len(), 3);
        let res = c.evaluate_constraints(&[1.0, 2.0, 5.0], &[]).unwrap();
        assert_eq!(res.len(), 1);
        assert!((res[0].abs() - 0.0).abs() < 1e-12, "{res:?}");
        let res = c.evaluate_constraints(&[1.0, 2.0, 4.0], &[]).unwrap();
        assert!((res[0].abs() - 1.0).abs() < 1e-12, "{res:?}");
    }

    #[test]
    fn alias_chains_resolve_to_first() {
        let mut r = base();
        r.variables = vec![var("a", 0.0), var("b", 0.0), var("c", 0.0)];
        r.connections = vec!["b=c".into(), "a=b".into()];
        assert_eq!(
            connection_aliases(&r),
            vec![
                ("b".to_string(), "a".to_string()),
                ("c".to_string(), "a".to_string())
            ]
        );
    }

    #[test]
    fn position_connections_parse() {
        use PinAction::*;
        let pin = |name: &str, pos: Option<Pos>, action| Conn::Pin {
            name: name.into(),
            pos,
            action,
        };
        let at = |i: usize, j: usize| Some((PosIdx::At(i), PosIdx::At(j)));
        assert_eq!(
            parse_connection("p1=calculated"),
            pin("p1", None, Calculated)
        );
        assert_eq!(
            parse_connection("p(1).n(1).p1=0.9"),
            pin("p1", at(1, 1), Value(0.9))
        );
        assert_eq!(
            parse_connection("p(1).n(1).p1=fixed"),
            pin("p1", at(1, 1), Fixed)
        );
        assert_eq!(
            parse_connection("p(end).n(end).p1=1.0"),
            pin("p1", Some((PosIdx::End, PosIdx::End)), Value(1.0))
        );
        assert_eq!(parse_connection("x = 3"), pin("x", None, Value(3.0)));
        assert_eq!(
            parse_connection("p2=p(end).n(end).v2"),
            Conn::Tie {
                a: ("p2".into(), None),
                b: ("v2".into(), Some((PosIdx::End, PosIdx::End)))
            }
        );
        assert_eq!(parse_connection("p(x).n(1).v=1"), Conn::Malformed);
        assert_eq!(parse_connection("p(1).n(1).a.b=1"), Conn::Malformed);
    }

    #[test]
    fn horizon_points_follow_gekko_positions() {
        // N = 4 steps, NODES = 3: node 1 of step i is t_{i-1}, node 3 (end) is t_i.
        let hp = |i, j| horizon_point((i, j), 4, 3);
        let (e, at) = (PosIdx::End, PosIdx::At);
        assert_eq!(hp(at(1), at(1)), Ok(HorizonPoint::Grid(0)));
        assert_eq!(hp(at(0), e), Ok(HorizonPoint::Grid(0)));
        assert_eq!(hp(e, e), Ok(HorizonPoint::Grid(4)));
        assert_eq!(hp(at(2), e), Ok(HorizonPoint::Grid(2)));
        assert_eq!(
            hp(at(2), at(2)),
            Ok(HorizonPoint::Interior {
                interval: 2,
                node: 1
            })
        );
        assert!(hp(at(5), e).is_err());
        assert!(hp(at(0), at(1)).is_err());
        assert!(hp(at(1), at(4)).is_err());
        assert_eq!(override_index(None, 5), 0);
        assert_eq!(override_index(Some((e, e)), 5), 4);
        assert_eq!(override_index(Some((at(1), at(1))), 5), 1);
    }

    #[test]
    fn bad_connections_are_reported() {
        let mut r = base();
        let mut p = var("p", 0.0);
        p.class = EntityClass::Param;
        r.variables = vec![var("v1", 0.0), var("y", 0.0)];
        r.parameters = vec![p];
        r.objects = vec!["sum_1 = sum(2)".into()];
        r.connections = vec![
            "v1 = sum_1.x[3]".into(), // index out of range
            "y = sum_2.y".into(),     // unknown object
            "v1=p".into(),            // Var = Param
            "v1=zz".into(),           // unknown name
            "y = sum_1.y".into(),
        ];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        let has = |k: ErrorKind, f: Option<&str>, text: &str| {
            e.diagnostics
                .iter()
                .any(|d| d.kind == k && d.feature.as_deref() == f && d.message.contains(text))
        };
        assert!(has(ErrorKind::InvalidModel, None, "x[3]"));
        assert!(has(ErrorKind::InvalidModel, None, "unknown object 'sum_2'"));
        assert!(has(ErrorKind::UnsupportedFeature, Some("conn.alias"), ""));
        assert!(has(ErrorKind::UnknownName, None, "'zz'"));
        // sum_1.x[1] and x[2] are never bound
        assert!(has(ErrorKind::InvalidModel, None, "sum_1"));
    }

    #[test]
    fn imode_and_arrays() {
        let mut r = base();
        r.global_options
            .insert("IMODE".into(), OptionValue::Int(10));
        let mut v = var("x", 0.0);
        v.value = RawValue::Array(vec![1.0, 2.0]);
        r.variables = vec![v];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.feature.as_deref() == Some("imode.10")));
        r.global_options.insert("IMODE".into(), OptionValue::Int(1));
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
    }

    #[test]
    fn shooting_rejects_interior_node_pins() {
        // shooting-pins.md §7: IMODE 7–9 have no interior nodes; positions are read with the
        // model's NODES (3 here), so node 2 of step 2 is interior and node 1 / end are grid points.
        let mut r = base();
        r.time = Some(vec![0.0, 0.5, 1.0]);
        r.global_options.insert("NODES".into(), OptionValue::Int(3));
        r.variables = vec![var("x", 1.0), var("y", 1.0)];
        r.equations = vec!["$x=-x".into(), "y=x".into()];
        r.connections = vec!["p(2).n(2).x = p(2).n(3).y".into()];
        for mode in [7, 8, 9] {
            r.global_options
                .insert("IMODE".into(), OptionValue::Int(mode));
            let mut diags = Vec::new();
            shooting_pin_check(&r, mode, &mut diags);
            assert_eq!(diags.len(), 1, "IMODE {mode}");
            assert_eq!(diags[0].feature.as_deref(), Some("shooting.interior_pin"));
            assert!(diags[0].message.contains("'x'"), "{}", diags[0].message);
        }
        // Grid points are fine, and IMODE 4–6 keep interior nodes.
        r.connections = vec![
            "p(2).n(1).x = p(2).n(end).y".into(),
            "p(end).n(end).x = 0.5".into(),
        ];
        let mut diags = Vec::new();
        shooting_pin_check(&r, 9, &mut diags);
        assert!(diags.is_empty());
        r.connections = vec!["p(2).n(2).x = 0.5".into()];
        shooting_pin_check(&r, 6, &mut diags);
        assert!(diags.is_empty());
        // `lower` runs the check for IMODE 7.
        r.global_options.insert("IMODE".into(), OptionValue::Int(7));
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.feature.as_deref() == Some("shooting.interior_pin")));
    }

    #[test]
    fn measurements_where_specified() {
        // hw_MHEandMPC.py: `p.u.MEAS = 2.9` on an MV in IMODE 4 replaces its values over the
        // horizon (A-26); in a steady-state mode MEAS is rejected.
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(4));
        r.time = Some(vec![0.0, 0.5]);
        let mut u = var("u", 0.0);
        u.class = EntityClass::MV;
        u.change = RawChange::Unchanged;
        u.options.insert("MEAS".into(), OptionValue::Float(2.9));
        r.parameters = vec![u];
        r.variables = vec![var("y", 0.0)];
        r.equations = vec!["$y=u-y".into()];
        let m = lower(&r, LowerPurpose::Solve).unwrap();
        let p = m.parameters.iter().next().unwrap();
        assert_eq!(p.1.values, Values::Trajectory(vec![2.9, 2.9]));
        r.global_options.insert("IMODE".into(), OptionValue::Int(3));
        r.time = None;
        r.equations = vec!["y=u-y".into()];
        let e = lower(&r, LowerPurpose::Solve).unwrap_err();
        let d = &e.diagnostics[0];
        assert_eq!(d.feature.as_deref(), Some("mv.meas"));
        assert_eq!(d.entity.as_deref(), Some("parameter u"));
    }

    #[test]
    fn cycle_window_moves_node_slots_and_holds_data_in_the_new_interval() {
        // NODES = 3 (m = 2), 3 grid points: nodes t_0, t_1.1, t_1, t_2.1, t_2 (A-27).
        let nan = f64::NAN;
        let st = RawWindow {
            measurements: vec![1.0, nan, 2.0, nan, nan],
            prior: vec![1.0, nan, 2.0, nan, nan],
            solution: vec![10.0, 11.0, 12.0, 13.0, 14.0],
        };
        let (w, p) = cycle_window(&st, 1, 2);
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
        };
        // Moved by one interval (old t_2, without data, is now t_1, so no prior there); the new
        // interior node copies t_1, the new t_2 repeats the last measurement (none) and takes
        // the solution at old t_2 as its prior.
        assert!(same(&w, &[2.0, nan, nan, nan, nan]), "{w:?}");
        assert!(same(&p, &[12.0, nan, nan, nan, 14.0]), "{p:?}");
        // TIME_SHIFT = 0: nothing moves; priors become the solution where data existed.
        let (w0, p0) = cycle_window(&st, 0, 2);
        assert!(same(&w0, &st.measurements));
        assert!(same(&p0, &[10.0, nan, 12.0, nan, nan]), "{p0:?}");
    }
}
