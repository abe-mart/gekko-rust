//! Semantic lowering: `RawModel` (GEKKO-shaped) → `gekko_rs_core::Model` (GEKKO-independent).
//!
//! All GEKKO semantics live here so they are testable without Python. Every unsupported
//! feature is reported **before** any evaluation or solve (spec §1.2 item 8), with the entity
//! and the manifest feature id. Lowering collects as many diagnostics as it can instead of
//! stopping at the first one, so `gekko_rust.check(m)` can list everything at once.

use crate::lexer::Rel;
use crate::parser::{parse_equation, parse_expression, parse_objective, Ast, AstKind, ObjSense};
use crate::raw::{EntityClass, OptionValue, RawEntity, RawModel, RawValue, RAW_SCHEMA_VERSION};
use gekko_rs_core::builder::origin;
use gekko_rs_core::diag::{Diagnostic, ErrorKind, ModelError};
use gekko_rs_core::ids::ExprId;
use gekko_rs_core::model::{Sense, Values};
use gekko_rs_core::transcribe::{transcribe, Transcription};
use gekko_rs_core::{Model, ModelBuilder};
use std::collections::HashMap;

/// Why the model is being lowered; some checks only matter for solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerPurpose {
    /// `compile_model` / evaluation only.
    Evaluate,
    /// A solve was requested (stricter: e.g. solver options must be understood).
    Solve,
}

/// IMODEs whose lowering is implemented so far: steady-state simulation and optimization, and
/// simultaneous dynamic simulation (collocation, docs/numerical/collocation.md).
const SUPPORTED_IMODES: [i64; 3] = [1, 3, 4];
/// Steady-state IMODEs (scalar values only).
const STEADY_IMODES: [i64; 2] = [1, 3];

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
    /// Forms that need a time horizon or value pinning, with their manifest feature id.
    Other(&'static str),
    /// Not a form GEKKO 1.3.3 emits.
    Malformed,
}

fn is_name(t: &str) -> bool {
    !t.is_empty()
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !t.starts_with(|c: char| c.is_ascii_digit())
}

fn parse_connection(s: &str) -> Conn {
    let Some((l, r)) = s.split_once('=') else {
        return Conn::Malformed;
    };
    let (l, r) = (l.trim(), r.trim());
    if l.starts_with("p(") || r.starts_with("p(") {
        return Conn::Other("conn.position");
    }
    let object_of = |t: &str| t.split_once('.').map(|(o, _)| o.to_string());
    let objects: Vec<String> = [l, r].iter().filter_map(|t| object_of(t)).collect();
    if !objects.is_empty() {
        if objects.iter().any(|o| !is_name(o)) {
            return Conn::Malformed;
        }
        let port = match (is_name(l), r.split_once('.')) {
            (true, Some((o, attr))) => Some((l.to_string(), o.to_string(), attr.to_string())),
            _ => None,
        };
        return Conn::Object { objects, port };
    }
    if r == "fixed" || r.parse::<f64>().is_ok() {
        return Conn::Other("conn.fixed_value");
    }
    if r == "calculated" {
        return Conn::Other("conn.free");
    }
    if is_name(l) && is_name(r) {
        Conn::Alias(l.to_string(), r.to_string())
    } else {
        Conn::Malformed
    }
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

/// Lower a raw GEKKO model to the IR.
pub fn lower(raw: &RawModel, purpose: LowerPurpose) -> Result<Model, ModelError> {
    let mut diags: Vec<Diagnostic> = Vec::new();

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
    let dynamic = !STEADY_IMODES.contains(&imode);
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
    if !SUPPORTED_IMODES.contains(&imode) {
        diags.push(
            unsupported(
                format!("IMODE={imode} is not supported yet (supported: 1, 3)"),
                &format!("imode.{imode}"),
            )
            .entity("m.options.IMODE"),
        );
    }
    // ---- objects and connections (contracts §7–§8) ------------------------------------------
    // Supported: `sum` objects (y = Σ xᵢ) and `Connection(a, b)` between two m.Var (A-14).
    let mut sums: Vec<(String, usize)> = Vec::new();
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
    let mut ports: HashMap<&str, (Vec<Vec<String>>, Vec<String>)> = sums
        .iter()
        .map(|(name, n)| (name.as_str(), (vec![Vec::new(); *n], Vec::new())))
        .collect();
    for c in &raw.connections {
        let bad = |msg: String| {
            Diagnostic::new(ErrorKind::InvalidModel, msg)
                .entity("connection")
                .at(c.clone(), None)
        };
        match parse_connection(c) {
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
            Conn::Other(feature) => diags.push(
                unsupported(
                    "this connection form is not supported yet (it needs a time horizon or pins a value)",
                    feature,
                )
                .entity("connection")
                .at(c.clone(), None),
            ),
            Conn::Malformed => diags.push(bad("unrecognized connection string".into())),
        }
    }
    if purpose == LowerPurpose::Solve && !raw.solver_options.is_empty() {
        diags.push(
            unsupported("m.solver_options (APOPT/IPOPT option strings) are not forwarded to the Rust solvers", "model.solver_options")
                .remedy("remove m.solver_options"),
        );
    }

    // ---- symbol table -----------------------------------------------------------------------
    let mut b = ModelBuilder::new();
    let mut syms: HashMap<String, Sym> = HashMap::new();
    let define = |syms: &mut HashMap<String, Sym>,
                  diags: &mut Vec<Diagnostic>,
                  name: &str,
                  s: Sym,
                  what: &str| {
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
    };

    for c in &raw.constants {
        let value = match &c.expr {
            None => c.value,
            Some(text) => {
                // A constant defined by an expression of earlier constants: fold it.
                let label = format!("constant {}", c.name);
                let folded = parse_expression(text)
                    .map_err(|d| d.entity(label.clone()))
                    .and_then(|(ast, root)| {
                        resolve(&ast, root, &syms, &mut b, text, &label, false)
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
        define(
            &mut syms,
            &mut diags,
            &c.name,
            Sym::Const(value),
            "constant",
        );
    }
    for p in &raw.parameters {
        let value = entity_scalar(p, imode, &mut diags);
        check_entity(p, imode, &mut diags);
        if is_decision_fv(p, imode) {
            // IMODE 3: an FV with STATUS=1 is a single decision value (contracts §13 A-11).
            check_bounds(p, &mut diags);
            let id = b.variable(&p.name, value, p.lower, p.upper);
            define(&mut syms, &mut diags, &p.name, Sym::Var(id), "parameter");
        } else {
            let id = b.parameter(&p.name, value, p.lower, p.upper);
            if let Some(t) = trajectory(p, dynamic, n_time, &mut diags) {
                b.set_parameter_values(id, t);
            }
            define(&mut syms, &mut diags, &p.name, Sym::Param(id), "parameter");
        }
    }
    for v in &raw.variables {
        let value = entity_scalar(v, imode, &mut diags);
        check_entity(v, imode, &mut diags);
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
        if let Some(t) = trajectory(v, dynamic, n_time, &mut diags) {
            b.set_variable_values(id, t);
        }
        define(&mut syms, &mut diags, &v.name, Sym::Var(id), "variable");
    }
    for (alias, target) in &aliases {
        if let Some(t) = syms.get(target).copied() {
            define(&mut syms, &mut diags, alias, t, "variable");
        }
    }

    // ---- intermediates (in declaration order; may reference earlier ones) -------------------
    for it in &raw.intermediates {
        let label = format!("intermediate {}", it.name);
        match parse_expression(&it.expr) {
            Ok((ast, root)) => {
                match resolve(&ast, root, &syms, &mut b, &it.expr, &label, dynamic) {
                    Ok(e) => {
                        b.intermediate(&it.name, e);
                        define(
                            &mut syms,
                            &mut diags,
                            &it.name,
                            Sym::Inter(e),
                            "intermediate",
                        );
                    }
                    Err(d) => diags.push(d),
                }
            }
            Err(d) => diags.push(d.entity(label)),
        }
    }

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
        let lhs = resolve(&pe.ast, pe.lhs, &syms, &mut b, src, &label, dynamic);
        let rhs = resolve(&pe.ast, pe.rhs, &syms, &mut b, src, &label, dynamic);
        match (lhs, rhs) {
            (Ok(l), Ok(r)) => {
                let o = origin(label, Some(src));
                // Strict inequalities are treated as non-strict (assumption A-1, ADR-0008).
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

    // ---- sum objects: y = x[1] + ... + x[n] --------------------------------------------------
    for (name, _) in &sums {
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
        let y = one(ys, "y".into(), &mut diags);
        let x: Vec<Option<String>> = xs
            .iter()
            .enumerate()
            .map(|(i, v)| one(v, format!("x[{}]", i + 1), &mut diags))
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
            match expr_of(&mut b, n) {
                Some(e) => total = b.add(total, e),
                None => ok = false,
            }
        }
        match (ok, expr_of(&mut b, &y)) {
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

    // ---- objectives -----------------------------------------------------------------------------
    for (k, src) in raw.objectives.iter().enumerate() {
        let label = format!("objective {}", k + 1);
        match parse_objective(src) {
            Ok((sense, ast, root, _)) => {
                match resolve(&ast, root, &syms, &mut b, src, &label, dynamic) {
                    Ok(e) => {
                        let s = match sense {
                            ObjSense::Minimize => Sense::Minimize,
                            ObjSense::Maximize => Sense::Maximize,
                        };
                        b.objective(e, s, origin(label, Some(src)));
                    }
                    Err(d) => diags.push(d),
                }
            }
            Err(d) => diags.push(d.entity(label)),
        }
    }

    if diags.is_empty() {
        Ok(b.finish())
    } else {
        Err(ModelError { diagnostics: diags })
    }
}

/// The IMODE of a raw model (GEKKO's default is 3).
pub fn imode(raw: &RawModel) -> i64 {
    raw.global_options
        .get("IMODE")
        .and_then(OptionValue::as_f64)
        .unwrap_or(3.0) as i64
}

/// Lower a dynamic (IMODE 4) model and transcribe it on `m.time` with `NODES` collocation points
/// per interval (docs/numerical/collocation.md).
pub fn lower_dynamic(raw: &RawModel, purpose: LowerPurpose) -> Result<Transcription, ModelError> {
    let model = lower(raw, purpose)?;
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
    transcribe(&model, &time, nodes as usize).map_err(|mut e| {
        for d in &mut e.diagnostics {
            if d.entity.is_none() {
                d.entity = Some("m.time / m.options.NODES".into());
            }
        }
        e
    })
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

/// An FV with `STATUS=1` in IMODE 3 is a decision variable. In IMODE 1 (simulation) GEKKO/
/// APMonitor leave STATUS without effect, so the FV stays a fixed value (A-11).
fn is_decision_fv(e: &RawEntity, imode: i64) -> bool {
    e.class == EntityClass::FV && imode == 3 && fv_status(e) != 0.0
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
    if e.integer {
        diags.push(
            unsupported(
                "integer variables are not supported (they are never relaxed to continuous)",
                "entity.integer",
            )
            .entity(format!("{what} {}", e.name)),
        );
    }
    // A measurement feeds back into the model (APMonitor FSTATUS); its effect on the value is
    // not specified yet (contracts §4.4, OQ-3). hw_MHEandMPC.py shows an MV in IMODE 4 taking
    // its MEAS value over the whole horizon, so ignoring it would give a wrong answer.
    let meas_feature = match e.class {
        EntityClass::MV => Some("mv.meas"),
        EntityClass::FV => Some("fv.meas"),
        EntityClass::SV => Some("sv.meas"),
        EntityClass::CV => Some("cv.meas"),
        EntityClass::Param | EntityClass::Var => None,
    };
    if let (Some(feature), true) = (meas_feature, e.options.contains_key("MEAS")) {
        diags.push(
            unsupported("MEAS (measurement feedback) is not supported yet", feature)
                .entity(format!("{what} {}", e.name))
                .remedy(format!("set {}.VALUE instead of MEAS", e.name)),
        );
    }
    match e.class {
        EntityClass::Param | EntityClass::Var => {}
        EntityClass::FV => {
            // Simulation (IMODE 1 and 4) has no degrees of freedom: STATUS has no effect (A-11).
            if fv_status(e) != 0.0 && ![1, 3, 4].contains(&imode) {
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
        EntityClass::MV if imode == 4 => {}
        EntityClass::SV | EntityClass::CV if imode == 4 => {}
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
            unsupported(
                "CV is supported only in IMODE 4 (simulation) so far",
                "entity.cv",
            )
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
                Some(Values::Trajectory(a.clone()))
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

fn entity_scalar(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) -> f64 {
    let what = format!("entity {}", e.name);
    match &e.value {
        RawValue::Scalar(v) => *v,
        RawValue::Array(a) if a.len() == 1 => a[0],
        RawValue::Array(a) => {
            if STEADY_IMODES.contains(&imode) {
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
                if let (true, Some(Sym::Var(v))) = (dynamic, syms.get(name)) {
                    ids[i] = Some(b.deriv(*v));
                    continue;
                }
                return Err(match syms.get(name) {
                    Some(Sym::Var(_)) => unsupported(
                        format!("time derivative ${name} requires a dynamic IMODE (4-9), supported from Phase 5"),
                        "expr.derivative",
                    ),
                    _ => Diagnostic::new(ErrorKind::UnknownName, format!("'${name}' does not refer to a variable")),
                }
                .entity(label)
                .at(src, Some(n.span)));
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
    fn collects_all_problems() {
        let mut r = base();
        r.remote = true;
        let mut iv = var("int_b", 0.0);
        iv.integer = true;
        r.variables = vec![var("x", 1.0), var("x", 2.0), iv];
        r.equations = vec!["y=1".into(), "(x+".into(), "$x=1".into()];
        r.objects = vec!["pwl_1 = pwl".into()];
        // Attribute connections of an unsupported object are covered by the object's own
        // diagnostic (test_mixer.py, test_pwl.py in the corpus).
        r.connections = vec![
            "x = fixed".into(),
            "x = pwl_1.x".into(),
            "pwl_1.y=0".into(),
            "pwl_1.*=pwl_1.inlet[1].*".into(),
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
        assert!(has(ErrorKind::UnsupportedFeature, Some("entity.integer")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("obj.pwl")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("conn.fixed_value")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("model.raw")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("expr.derivative")));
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
        r.global_options.insert("IMODE".into(), OptionValue::Int(6));
        let mut v = var("x", 0.0);
        v.value = RawValue::Array(vec![1.0, 2.0]);
        r.variables = vec![v];
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert!(e
            .diagnostics
            .iter()
            .any(|d| d.feature.as_deref() == Some("imode.6")));
        r.global_options.insert("IMODE".into(), OptionValue::Int(1));
        let e = lower(&r, LowerPurpose::Evaluate).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
    }

    #[test]
    fn measurements_are_rejected() {
        // hw_MHEandMPC.py: `p.u.MEAS = 2.9` on an MV in IMODE 4.
        let mut r = base();
        r.global_options.insert("IMODE".into(), OptionValue::Int(4));
        r.time = Some(vec![0.0, 0.5]);
        let mut u = var("u", 0.0);
        u.class = EntityClass::MV;
        u.options.insert("MEAS".into(), OptionValue::Float(2.9));
        r.parameters = vec![u];
        r.variables = vec![var("y", 0.0)];
        r.equations = vec!["$y=u-y".into()];
        let e = lower(&r, LowerPurpose::Solve).unwrap_err();
        let d = &e.diagnostics[0];
        assert_eq!(d.feature.as_deref(), Some("mv.meas"));
        assert_eq!(d.entity.as_deref(), Some("parameter u"));
        r.parameters[0].options.clear();
        assert!(lower_dynamic(&r, LowerPurpose::Solve).is_ok());
    }
}
