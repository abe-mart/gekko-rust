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
use gekko_rs_core::model::Sense;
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

/// IMODEs whose lowering is implemented so far (steady-state simulation and optimization).
const SUPPORTED_IMODES: [i64; 2] = [1, 3];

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
    if !SUPPORTED_IMODES.contains(&imode) {
        diags.push(
            unsupported(
                format!("IMODE={imode} is not supported yet (supported: 1, 3)"),
                &format!("imode.{imode}"),
            )
            .entity("m.options.IMODE"),
        );
    }
    for c in &raw.connections {
        diags.push(
            unsupported("connections are not supported yet", "conn.alias")
                .entity("connection")
                .at(c.clone(), None),
        );
    }
    for o in &raw.objects {
        let (name, ty) = o
            .split_once('=')
            .map(|(a, b)| (a.trim(), b.trim()))
            .unwrap_or((o.as_str(), "?"));
        let ty_base = ty.split('(').next().unwrap_or(ty).trim();
        diags.push(
            unsupported(
                format!("GEKKO object '{name}' of type '{ty_base}' is not supported yet"),
                object_feature(ty_base),
            )
            .entity(format!("object {name}")),
        );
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
        b.constant(&c.name, c.value);
        define(
            &mut syms,
            &mut diags,
            &c.name,
            Sym::Const(c.value),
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
            define(&mut syms, &mut diags, &p.name, Sym::Param(id), "parameter");
        }
    }
    for v in &raw.variables {
        let value = entity_scalar(v, imode, &mut diags);
        check_entity(v, imode, &mut diags);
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
        define(&mut syms, &mut diags, &v.name, Sym::Var(id), "variable");
    }

    // ---- intermediates (in declaration order; may reference earlier ones) -------------------
    for it in &raw.intermediates {
        let label = format!("intermediate {}", it.name);
        match parse_expression(&it.expr) {
            Ok((ast, root)) => match resolve(&ast, root, &syms, &mut b, &it.expr, &label) {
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
            },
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
        let lhs = resolve(&pe.ast, pe.lhs, &syms, &mut b, src, &label);
        let rhs = resolve(&pe.ast, pe.rhs, &syms, &mut b, src, &label);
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

    // ---- objectives -----------------------------------------------------------------------------
    for (k, src) in raw.objectives.iter().enumerate() {
        let label = format!("objective {}", k + 1);
        match parse_objective(src) {
            Ok((sense, ast, root, _)) => match resolve(&ast, root, &syms, &mut b, src, &label) {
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

    if diags.is_empty() {
        Ok(b.finish())
    } else {
        Err(ModelError { diagnostics: diags })
    }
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
    match e.class {
        EntityClass::Param | EntityClass::Var => {}
        EntityClass::FV => {
            if fv_status(e) != 0.0 && imode != 3 && imode != 1 {
                diags.push(
                    unsupported(
                        "FV with STATUS=1 is supported only in IMODE 3 (steady-state optimization)",
                        "fv.status",
                    )
                    .entity(format!("parameter {}", e.name)),
                );
            }
        }
        EntityClass::MV => diags.push(
            unsupported("MV is not supported yet (Phase 6)", "entity.mv")
                .entity(format!("parameter {}", e.name)),
        ),
        EntityClass::SV => diags.push(
            unsupported("SV is not supported yet (Phase 5)", "entity.sv")
                .entity(format!("variable {}", e.name)),
        ),
        EntityClass::CV => diags.push(
            unsupported("CV is not supported yet (Phase 6)", "entity.cv")
                .entity(format!("variable {}", e.name)),
        ),
    }
}

/// Steady-state value of an entity (GEKKO IMODE 1/3 allow scalars only).
fn entity_scalar(e: &RawEntity, imode: i64, diags: &mut Vec<Diagnostic>) -> f64 {
    let what = format!("entity {}", e.name);
    match &e.value {
        RawValue::Scalar(v) => *v,
        RawValue::Array(a) if a.len() == 1 => a[0],
        RawValue::Array(a) => {
            if SUPPORTED_IMODES.contains(&imode) {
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
                    return Err(Diagnostic::new(ErrorKind::UnknownName, format!("unknown name '{name}'"))
                        .entity(label)
                        .at(src, Some(n.span)))
                }
            },
            AstKind::Deriv(name) => {
                return Err(match syms.get(name) {
                    Some(Sym::Var(_)) => unsupported(
                        format!("time derivative ${name} requires a dynamic IMODE (4-9), supported from Phase 5"),
                        "expr.derivative",
                    ),
                    _ => Diagnostic::new(ErrorKind::UnknownName, format!("'${name}' does not refer to a variable")),
                }
                .entity(label)
                .at(src, Some(n.span)))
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
        r.constants = vec![RawConst {
            name: "k".into(),
            value: 2.0,
        }];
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
    fn collects_all_problems() {
        let mut r = base();
        r.remote = true;
        let mut iv = var("int_b", 0.0);
        iv.integer = true;
        r.variables = vec![var("x", 1.0), var("x", 2.0), iv];
        r.equations = vec!["y=1".into(), "(x+".into(), "$x=1".into()];
        r.objects = vec!["sum_1 = sum(3)".into()];
        r.connections = vec!["v1 = sum_1.x[1]".into()];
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
        assert!(has(ErrorKind::UnsupportedFeature, Some("obj.sum")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("conn.alias")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("model.raw")));
        assert!(has(ErrorKind::UnsupportedFeature, Some("expr.derivative")));
        assert!(has(ErrorKind::DuplicateName, None));
        assert!(has(ErrorKind::UnknownName, None));
        assert!(has(ErrorKind::ParseError, None));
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
}
