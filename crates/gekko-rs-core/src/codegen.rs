//! Generates Rust source for `gekko-rs-micro`, the fixed-size model predictive controller for
//! microcontrollers (ADR-0018, docs/numerical/micro-mpc.md).
//!
//! Input: a dynamic optimization [`Model`] (decisions, controls, bounds) and its time grid.
//! Output: a source file that implements `gekko_rs_micro::Problem`. The steps are
//!
//! 1. solve the equations symbolically for the derivatives and the algebraic variables,
//! 2. differentiate the result symbolically (first and second derivatives; textbook rules,
//!    e.g. Griewank & Walther, *Evaluating Derivatives*, ch. 2–3, on the hash-consed graph, so
//!    common subexpressions are computed once),
//! 3. print straight-line single-precision code and the constant tables of the horizon.
//!
//! The generated problem is the one [`crate::transcribe`] builds with NODES = 2. A model that
//! `gekko-rs-micro` cannot represent is refused with every reason listed; nothing is dropped.
//!
//! [`MicroProblem`] is that problem as data: tables, and functions to evaluate here or print in
//! Rust or C. `gekko-rs-solvers` builds the controllers for smaller chips from it.

use crate::builder::ModelBuilder;
use crate::compile::CompiledModel;
use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::expr::{BinaryOp, Func, Node, UnaryOp};
use crate::ids::{ExprId, ParameterId, VariableId};
use crate::model::{DecisionKind, DecisionSpec, Model, ParameterRole, Sense, Values, VariableKind};
use std::collections::HashMap;
use std::fmt::Write;

/// A leaf to differentiate with respect to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Leaf {
    Var(VariableId),
    Param(ParameterId),
    Deriv(VariableId),
}

impl Leaf {
    fn is(self, n: Node) -> bool {
        match (self, n) {
            (Leaf::Var(a), Node::Var(b)) | (Leaf::Deriv(a), Node::Deriv(b)) => a == b,
            (Leaf::Param(a), Node::Param(b)) => a == b,
            _ => false,
        }
    }
}

fn unsupported(msg: impl Into<String>, feature: &str) -> Diagnostic {
    Diagnostic::new(ErrorKind::UnsupportedFeature, msg).feature(feature)
}

/// Symbolic differentiation on the graph of a [`ModelBuilder`]. `None` is a structural zero.
#[derive(Default)]
struct Differentiator {
    memo: HashMap<(ExprId, Leaf), Option<ExprId>>,
}

impl Differentiator {
    /// `∂root/∂leaf`. Iterative, in topological order.
    fn d(
        &mut self,
        b: &mut ModelBuilder,
        root: ExprId,
        leaf: Leaf,
    ) -> Result<Option<ExprId>, ModelError> {
        if let Some(r) = self.memo.get(&(root, leaf)) {
            return Ok(*r);
        }
        let mark = b.model().exprs.reachable(&[root]);
        for i in (0..=root.index()).filter(|&i| mark[i]) {
            let id = ExprId(i as u32);
            if self.memo.contains_key(&(id, leaf)) {
                continue;
            }
            let node = b.model().exprs.node(id);
            let d = if leaf.is(node) {
                Some(b.num(1.0))
            } else {
                self.rule(b, id, node, leaf)?
            };
            self.memo.insert((id, leaf), d);
        }
        Ok(self.memo[&(root, leaf)])
    }

    fn rule(
        &self,
        b: &mut ModelBuilder,
        id: ExprId,
        node: Node,
        leaf: Leaf,
    ) -> Result<Option<ExprId>, ModelError> {
        let of = |e: ExprId| self.memo[&(e, leaf)];
        Ok(match node {
            Node::Const(_) | Node::Var(_) | Node::Param(_) | Node::Deriv(_) => None,
            Node::Unary(UnaryOp::Neg, a) => of(a).map(|d| b.neg(d)),
            Node::Binary(op, x, y) => {
                let (dx, dy) = (of(x), of(y));
                match op {
                    BinaryOp::Add => add(b, dx, dy),
                    BinaryOp::Sub => {
                        let ny = dy.map(|d| b.neg(d));
                        match (dx, dy) {
                            (Some(p), Some(q)) => Some(b.sub(p, q)),
                            _ => dx.or(ny),
                        }
                    }
                    BinaryOp::Mul => {
                        let p = dx.map(|d| b.mul(d, y));
                        let q = dy.map(|d| b.mul(x, d));
                        add(b, p, q)
                    }
                    // (dx − (x/y) dy) / y
                    BinaryOp::Div => {
                        let q = dy.map(|d| {
                            let t = b.mul(id, d);
                            b.neg(t)
                        });
                        add(b, dx, q).map(|n| b.div(n, y))
                    }
                    BinaryOp::Pow => {
                        let p = dx.map(|d| {
                            let one = b.num(1.0);
                            let e = b.sub(y, one);
                            let r = b.pow(x, e);
                            let t = b.mul(y, r);
                            b.mul(t, d)
                        });
                        let q = dy.map(|d| {
                            let l = b.call(Func::Log, x);
                            let t = b.mul(id, l);
                            b.mul(t, d)
                        });
                        add(b, p, q)
                    }
                }
            }
            Node::Call(f, a) => match of(a) {
                None => None,
                Some(d) => {
                    let outer = func_derivative(b, f, a, id)?;
                    Some(b.mul(outer, d))
                }
            },
            Node::Table1(..) | Node::Table2(..) => return Err(unsupported(
                "splines and other data-defined functions are not available on a microcontroller",
                "micro.table",
            )
            .into()),
        })
    }
}

fn add(b: &mut ModelBuilder, x: Option<ExprId>, y: Option<ExprId>) -> Option<ExprId> {
    match (x, y) {
        (Some(p), Some(q)) => Some(b.add(p, q)),
        _ => x.or(y),
    }
}

/// `f'(a)`, with `value = f(a)` already in the graph.
fn func_derivative(
    b: &mut ModelBuilder,
    f: Func,
    a: ExprId,
    value: ExprId,
) -> Result<ExprId, ModelError> {
    let one = b.num(1.0);
    let two = b.num(2.0);
    Ok(match f {
        Func::Abs => {
            return Err(unsupported(
                "abs() has no derivative at 0, which the controller's Newton steps need",
                "micro.abs",
            )
            .into())
        }
        Func::Exp => value,
        Func::Log => b.div(one, a),
        Func::Log10 => {
            let c = b.num(std::f64::consts::LOG10_E);
            b.div(c, a)
        }
        Func::Sqrt => {
            let half = b.num(0.5);
            b.div(half, value)
        }
        Func::Sin => b.call(Func::Cos, a),
        Func::Cos => {
            let s = b.call(Func::Sin, a);
            b.neg(s)
        }
        Func::Tan => {
            let s = b.pow(value, two);
            b.add(one, s)
        }
        Func::Asin | Func::Acos => {
            let s = b.pow(a, two);
            let r = b.sub(one, s);
            let r = b.call(Func::Sqrt, r);
            let q = b.div(one, r);
            if f == Func::Asin {
                q
            } else {
                b.neg(q)
            }
        }
        Func::Atan => {
            let s = b.pow(a, two);
            let r = b.add(one, s);
            b.div(one, r)
        }
        Func::Sinh => b.call(Func::Cosh, a),
        Func::Cosh => b.call(Func::Sinh, a),
        Func::Tanh => {
            let s = b.pow(value, two);
            b.sub(one, s)
        }
        Func::Erf | Func::Erfc => {
            let s = b.pow(a, two);
            let s = b.neg(s);
            let e = b.call(Func::Exp, s);
            let c = b.num(if f == Func::Erf {
                std::f64::consts::FRAC_2_SQRT_PI
            } else {
                -std::f64::consts::FRAC_2_SQRT_PI
            });
            b.mul(c, e)
        }
        Func::Sigmoid => {
            let r = b.sub(one, value);
            b.mul(value, r)
        }
    })
}

/// Copy `root` with leaves replaced by `with`. A product with a zero that comes from the
/// replacement is dropped: the caller has checked that the other factor is what it divides by.
fn substitute(
    b: &mut ModelBuilder,
    root: ExprId,
    with: &HashMap<VariableId, ExprId>,
    derivs: &HashMap<VariableId, ExprId>,
) -> ExprId {
    let mark = b.model().exprs.reachable(&[root]);
    let mut out: Vec<Option<ExprId>> = vec![None; root.index() + 1];
    for i in (0..=root.index()).filter(|&i| mark[i]) {
        let id = ExprId(i as u32);
        let get = |e: ExprId| out[e.index()].expect("children come first");
        out[i] = Some(match b.model().exprs.node(id) {
            Node::Var(v) => with.get(&v).copied().unwrap_or(id),
            Node::Deriv(v) => derivs.get(&v).copied().unwrap_or(id),
            Node::Const(_) | Node::Param(_) => id,
            Node::Unary(_, a) => {
                let a = get(a);
                b.neg(a)
            }
            Node::Binary(op, x, y) => {
                let (x, y) = (get(x), get(y));
                let zero = |e: ExprId| b.model().exprs.node(e) == Node::Const(0.0);
                if op == BinaryOp::Mul && (zero(x) || zero(y)) {
                    b.num(0.0)
                } else {
                    b.binary(op, x, y)
                }
            }
            Node::Call(f, a) => {
                let a = get(a);
                b.call(f, a)
            }
            Node::Table1(t, a) => {
                let a = get(a);
                b.table1(t, a)
            }
            Node::Table2(t, x, y) => {
                let (x, y) = (get(x), get(y));
                b.table2(t, x, y)
            }
        });
    }
    out[root.index()].expect("root is reachable")
}

/// An unknown of the point equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Unknown {
    Rate(VariableId),
    Algebraic(VariableId),
}

/// The model in explicit form, symbolically.
struct Explicit {
    b: ModelBuilder,
    diff: Differentiator,
    states: Vec<VariableId>,
    inputs: Vec<(ParameterId, DecisionSpec)>,
    params: Vec<ParameterId>,
    /// `ẋ` per state, as functions of states, inputs and parameters.
    rates: Vec<ExprId>,
    /// Outputs: the controlled variables, then everything else with a limit.
    outputs: Vec<OutputVar>,
    /// The user's objective, to be minimized.
    cost: ExprId,
}

struct OutputVar {
    name: String,
    expr: ExprId,
    lower: f64,
    upper: f64,
}

/// Reasons the model does not fit, checked before any algebra.
fn restrictions(m: &Model, time: &[f64]) -> Vec<Diagnostic> {
    let mut e = Vec::new();
    if time.len() < 2
        || time.iter().any(|t| !t.is_finite())
        || time.windows(2).any(|w| w[1] <= w[0])
    {
        e.push(Diagnostic::new(
            ErrorKind::InvalidModel,
            "the controller needs a finite, strictly increasing time grid with at least 2 points",
        ));
    }
    for p in m.parameters.values() {
        let entity = |d: Diagnostic| d.entity(p.name.clone());
        match p.role {
            ParameterRole::Fixed => {
                if let Values::Trajectory(v) = &p.values {
                    if v.windows(2).any(|w| w[0] != w[1]) {
                        e.push(entity(unsupported(
                            "a parameter that changes over the horizon is not supported on a microcontroller",
                            "micro.parameter_trajectory",
                        )));
                    }
                }
            }
            ParameterRole::Decision(d) => {
                if d.kind == DecisionKind::Constant {
                    e.push(entity(
                        unsupported(
                            "one value chosen for the whole horizon (FV with STATUS=1) is not supported on a microcontroller",
                            "micro.fv_decision",
                        )
                        .remedy("use an MV, or an FV with STATUS=0 as a parameter"),
                    ));
                }
                if d.linear {
                    e.push(entity(unsupported(
                        "inputs that move linearly inside a step (MV_TYPE=1) are not supported on a microcontroller",
                        "micro.mv_type",
                    )));
                }
                if d.move_cost != 0.0 && d.move_norm != 2 {
                    e.push(entity(
                        unsupported(
                            "the absolute-value move penalty (DCOST with CV_TYPE=1) is not supported on a microcontroller",
                            "micro.move_norm",
                        )
                        .remedy("set m.options.CV_TYPE = 2"),
                    ));
                }
                if p.lower > p.upper {
                    e.push(entity(Diagnostic::new(
                        ErrorKind::InvalidModel,
                        "the lower limit is above the upper limit",
                    )));
                }
            }
        }
    }
    if !m
        .parameters
        .values()
        .any(|p| matches!(p.role, ParameterRole::Decision(_)))
    {
        e.push(
            Diagnostic::new(
                ErrorKind::InvalidModel,
                "the model has no input for the controller to choose",
            )
            .remedy("set STATUS = 1 on at least one MV"),
        );
    }
    for c in &m.controls {
        let entity = |d: Diagnostic| d.entity(m.variables[c.var].name.clone());
        if c.spec.norm != 2 {
            e.push(entity(
                unsupported(
                    "dead-band set points (CV_TYPE=1) are not supported on a microcontroller",
                    "micro.cv_type",
                )
                .remedy("set m.options.CV_TYPE = 2 and give the CV an SP"),
            ));
        }
        if c.spec.tr_init == 1 {
            e.push(entity(
                unsupported(
                    "a reference trajectory carried over between cycles (TR_INIT=1) is not supported on a microcontroller",
                    "micro.tr_init",
                )
                .remedy("use TR_INIT = 0 or 2"),
            ));
        }
    }
    let features = [
        (
            !m.tables.is_empty(),
            "splines and other data-defined functions",
            "micro.table",
        ),
        (
            !m.complementarity.is_empty(),
            "complementarity conditions",
            "micro.complementarity",
        ),
        (!m.integers.is_empty(), "integer variables", "micro.integer"),
        (
            !m.pins.is_empty(),
            "values fixed, freed or tied at points of the horizon",
            "micro.pin",
        ),
        (!m.estimates.is_empty(), "estimation", "micro.estimation"),
        (!m.row_sums.is_empty(), "sums over data rows", "micro.vsum"),
        (
            !m.recurrences.is_empty(),
            "discrete-time ARX models",
            "micro.arx",
        ),
        (
            !m.objective_constants.is_empty(),
            "constant objective terms added by the frontend",
            "micro.objective_constant",
        ),
    ];
    for (present, what, feature) in features {
        if present {
            e.push(unsupported(
                format!("{what} are not supported on a microcontroller"),
                feature,
            ));
        }
    }
    e
}

/// Solve the equations for the state derivatives and the algebraic variables, one at a time:
/// each step takes an equation with a single unknown left that enters linearly.
fn explicit(src: &Model) -> Result<Explicit, ModelError> {
    let mut b = ModelBuilder::from_model(src.clone());
    let mut diff = Differentiator::default();
    // A variable is a state if its derivative appears, as in the transcription.
    let mut is_state: Vec<bool> = src
        .variables
        .values()
        .map(|v| v.kind == VariableKind::Differential)
        .collect();
    for n in src.exprs.nodes() {
        if let Node::Deriv(v) = n {
            is_state[v.index()] = true;
        }
    }
    let states: Vec<VariableId> = src
        .variables
        .iter()
        .filter(|(v, _)| is_state[v.index()])
        .map(|(v, _)| v)
        .collect();
    let mut todo: Vec<(ExprId, String)> = src
        .constraints
        .values()
        .filter(|c| c.is_equality())
        .map(|c| {
            let e = if c.lower == 0.0 {
                c.expr
            } else {
                let l = b.num(c.lower);
                b.sub(c.expr, l)
            };
            let label = match &c.origin.source {
                Some(s) => format!("{} ({s})", c.origin.label),
                None => c.origin.label.clone(),
            };
            (e, label)
        })
        .collect();
    let mut algebraic: HashMap<VariableId, ExprId> = HashMap::new();
    let mut rates: HashMap<VariableId, ExprId> = HashMap::new();
    loop {
        let mut progress = false;
        let mut rest = Vec::new();
        for (eq, label) in todo {
            let eq = substitute(&mut b, eq, &algebraic, &rates);
            let mut unknowns = unknowns_in(b.model(), eq, &is_state);
            // A rate can be solved for only once every other unknown is known; an equation such
            // as ẋ = v with v algebraic waits for v.
            if unknowns.len() == 1 {
                let u = unknowns.pop().expect("one");
                let leaf = match u {
                    Unknown::Rate(v) => Leaf::Deriv(v),
                    Unknown::Algebraic(v) => Leaf::Var(v),
                };
                let slope = diff.d(&mut b, eq, leaf).map_err(|mut e| {
                    for d in &mut e.diagnostics {
                        d.entity.get_or_insert(label.clone());
                    }
                    e
                })?;
                if let Some(a) = slope {
                    if unknowns_in(b.model(), a, &is_state).is_empty() {
                        let zero = b.num(0.0);
                        let (mut vars, mut ders) = (HashMap::new(), HashMap::new());
                        match u {
                            Unknown::Rate(v) => ders.insert(v, zero),
                            Unknown::Algebraic(v) => vars.insert(v, zero),
                        };
                        // eq = a·unknown + r, so unknown = −r/a
                        let r = substitute(&mut b, eq, &vars, &ders);
                        let n = b.neg(r);
                        let value = b.div(n, a);
                        match u {
                            Unknown::Rate(v) => rates.insert(v, value),
                            Unknown::Algebraic(v) => algebraic.insert(v, value),
                        };
                        progress = true;
                        continue;
                    }
                }
            }
            rest.push((eq, label));
        }
        todo = rest;
        if todo.is_empty() || !progress {
            break;
        }
    }
    let mut errors: Vec<Diagnostic> = todo
        .iter()
        .map(|(_, label)| {
            unsupported(
                "this equation cannot be solved for one derivative or variable in closed form",
                "micro.implicit_equation",
            )
            .entity(label.clone())
            .remedy(
                "write each equation so that one derivative (or one algebraic variable) appears linearly in it, or replace algebraic variables by m.Intermediate",
            )
        })
        .collect();
    if errors.is_empty() {
        for (v, var) in src.variables.iter() {
            let known = if is_state[v.index()] {
                rates.contains_key(&v)
            } else {
                algebraic.contains_key(&v)
            };
            if !known {
                errors.push(
                    unsupported(
                        "no equation determines this variable",
                        "micro.free_variable",
                    )
                    .entity(var.name.clone())
                    .remedy("make it an MV with STATUS = 1 if the controller should choose it"),
                );
            }
        }
    }
    if states.is_empty() {
        errors.push(Diagnostic::new(
            ErrorKind::InvalidModel,
            "the model has no differential equation",
        ));
    }
    if !errors.is_empty() {
        return Err(ModelError {
            diagnostics: errors,
        });
    }
    // An algebraic variable may have been solved after a rate or variable that uses it.
    let resolve = |b: &mut ModelBuilder, mut e: ExprId| {
        while !unknowns_in(b.model(), e, &is_state).is_empty() {
            e = substitute(b, e, &algebraic, &rates);
        }
        e
    };
    let rate_exprs: Vec<ExprId> = states.iter().map(|v| resolve(&mut b, rates[v])).collect();

    let value_of = |b: &mut ModelBuilder, v: VariableId| {
        let e = b.var(v);
        resolve(b, e)
    };
    let mut outputs = Vec::new();
    for c in &src.controls {
        let v = &src.variables[c.var];
        outputs.push(OutputVar {
            name: v.name.clone(),
            expr: value_of(&mut b, c.var),
            lower: v.lower,
            upper: v.upper,
        });
    }
    for (id, v) in src.variables.iter() {
        let limited = v.lower.is_finite() || v.upper.is_finite();
        if limited && !src.controls.iter().any(|c| c.var == id) {
            outputs.push(OutputVar {
                name: v.name.clone(),
                expr: value_of(&mut b, id),
                lower: v.lower,
                upper: v.upper,
            });
        }
    }
    for c in src.constraints.values().filter(|c| !c.is_equality()) {
        let expr = resolve(&mut b, c.expr);
        outputs.push(OutputVar {
            name: c.origin.source.clone().unwrap_or(c.origin.label.clone()),
            expr,
            lower: c.lower,
            upper: c.upper,
        });
    }
    let mut cost = b.num(0.0);
    for o in src.objectives.values() {
        let e = resolve(&mut b, o.expr);
        cost = match o.sense {
            Sense::Minimize => b.add(cost, e),
            Sense::Maximize => b.sub(cost, e),
        };
    }
    let mut inputs = Vec::new();
    let mut params = Vec::new();
    for (id, p) in src.parameters.iter() {
        match p.role {
            ParameterRole::Decision(d) => inputs.push((id, d)),
            ParameterRole::Fixed => params.push(id),
        }
    }
    Ok(Explicit {
        b,
        diff,
        states,
        inputs,
        params,
        rates: rate_exprs,
        outputs,
        cost,
    })
}

fn unknowns_in(m: &Model, e: ExprId, is_state: &[bool]) -> Vec<Unknown> {
    let mark = m.exprs.reachable(&[e]);
    m.exprs
        .nodes()
        .iter()
        .zip(&mark)
        .filter(|(_, &k)| k)
        .filter_map(|(n, _)| match *n {
            Node::Deriv(v) => Some(Unknown::Rate(v)),
            Node::Var(v) if !is_state[v.index()] => Some(Unknown::Algebraic(v)),
            _ => None,
        })
        .collect()
}

/// Symbolic derivatives of an [`Explicit`] model: everything the generated code computes.
struct Derivatives {
    /// `ℓ + νᵀf + ηᵀc` is differentiated twice; these stand for ν and η.
    nu: Vec<ParameterId>,
    eta: Vec<ParameterId>,
    fx: Vec<Vec<Option<ExprId>>>,
    fu: Vec<Vec<Option<ExprId>>>,
    cx: Vec<Vec<Option<ExprId>>>,
    cu: Vec<Vec<Option<ExprId>>>,
    lx: Vec<Option<ExprId>>,
    lu: Vec<Option<ExprId>>,
    hxx: Vec<Vec<Option<ExprId>>>,
    hxu: Vec<Vec<Option<ExprId>>>,
    huu: Vec<Vec<Option<ExprId>>>,
}

fn differentiate(m: &mut Explicit) -> Result<Derivatives, ModelError> {
    let x: Vec<Leaf> = m.states.iter().map(|&v| Leaf::Var(v)).collect();
    let u: Vec<Leaf> = m.inputs.iter().map(|&(p, _)| Leaf::Param(p)).collect();
    let nu: Vec<ParameterId> = (0..x.len())
        .map(|i| m.b.parameter(format!("nu{i}"), 0.0, None, None))
        .collect();
    let eta: Vec<ParameterId> = (0..m.outputs.len())
        .map(|i| m.b.parameter(format!("eta{i}"), 0.0, None, None))
        .collect();
    let (b, diff) = (&mut m.b, &mut m.diff);
    let mut row = |b: &mut ModelBuilder, e: ExprId, by: &[Leaf]| {
        by.iter()
            .map(|&l| diff.d(b, e, l))
            .collect::<Result<Vec<_>, _>>()
    };
    let mut matrix = |b: &mut ModelBuilder, es: &[ExprId], by: &[Leaf]| {
        es.iter()
            .map(|&e| row(b, e, by))
            .collect::<Result<Vec<_>, _>>()
    };
    let out: Vec<ExprId> = m.outputs.iter().map(|o| o.expr).collect();
    let fx = matrix(b, &m.rates, &x)?;
    let fu = matrix(b, &m.rates, &u)?;
    let cx = matrix(b, &out, &x)?;
    let cu = matrix(b, &out, &u)?;
    let lx = matrix(b, &[m.cost], &x)?.remove(0);
    let lu = matrix(b, &[m.cost], &u)?.remove(0);
    // Gradient of ℓ + νᵀf + ηᵀc from the first derivatives, then its derivatives.
    let mut combine =
        |l: &[Option<ExprId>], f: &[Vec<Option<ExprId>>], c: &[Vec<Option<ExprId>>]| {
            l.iter()
                .enumerate()
                .map(|(j, &lj)| {
                    let mut g = lj;
                    let terms = nu.iter().zip(f).chain(eta.iter().zip(c));
                    for (&w, r) in terms {
                        if let Some(d) = r[j] {
                            let we = b.param(w);
                            let t = b.mul(we, d);
                            g = add(b, g, Some(t));
                        }
                    }
                    g.unwrap_or_else(|| b.num(0.0))
                })
                .collect::<Vec<_>>()
        };
    let gx = combine(&lx, &fx, &cx);
    let gu = combine(&lu, &fu, &cu);
    let hxx = matrix(b, &gx, &x)?;
    let hxu = matrix(b, &gx, &u)?;
    let huu = matrix(b, &gu, &u)?;
    Ok(Derivatives {
        nu,
        eta,
        fx,
        fu,
        cx,
        cu,
        lx,
        lu,
        hxx,
        hxu,
        huu,
    })
}

/// A finite value as an `f32` literal.
fn literal(v: f64, what: &str) -> Result<String, ModelError> {
    let f = single(v, what)?;
    Ok(if f == f32::INFINITY {
        "f32::INFINITY".into()
    } else if f == f32::NEG_INFINITY {
        "f32::NEG_INFINITY".into()
    } else {
        format!("{f:?}")
    })
}

/// `v` in single precision, if it fits.
fn single(v: f64, what: &str) -> Result<f32, ModelError> {
    let f = v as f32;
    if v.is_nan() || (v.is_finite() && !f.is_finite()) || (v != 0.0 && f == 0.0) {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!("{what} = {v:e} does not fit in single precision"),
        )
        .remedy("rescale the model's units")
        .into());
    }
    Ok(f)
}

/// Language of the printed functions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Language {
    /// With `gekko_rs_micro::math`.
    Rust,
    /// C99 single precision, with `lmpc_powi` and `lmpc_sigmoid`.
    C,
}

/// Prints graph nodes as one statement each.
struct Printer<'a> {
    m: &'a Model,
    leaves: HashMap<Leaf, String>,
    language: Language,
}

impl Printer<'_> {
    /// Statements computing `roots`, then `target = value;` for each.
    fn body(&self, roots: &[(String, Option<ExprId>)]) -> Result<String, ModelError> {
        let ids: Vec<ExprId> = roots.iter().filter_map(|r| r.1).collect();
        let mark = self.m.exprs.reachable(&ids);
        let mut names: HashMap<ExprId, String> = HashMap::new();
        let mut s = String::new();
        let c_text = self.language == Language::C;
        let indent = if c_text { "    " } else { "        " };
        for i in (0..mark.len()).filter(|&i| mark[i]) {
            let id = ExprId(i as u32);
            let n = |e: ExprId| names[&e].as_str();
            let value = match self.m.exprs.node(id) {
                Node::Const(c) => {
                    // An exponent or factor may be negative: parenthesize.
                    let mut l = literal(c, "a constant")?;
                    if c_text {
                        l.push('f');
                    }
                    names.insert(
                        id,
                        if l.starts_with('-') {
                            format!("({l})")
                        } else {
                            l
                        },
                    );
                    continue;
                }
                Node::Var(v) => {
                    names.insert(id, self.leaves[&Leaf::Var(v)].clone());
                    continue;
                }
                Node::Param(p) => {
                    names.insert(id, self.leaves[&Leaf::Param(p)].clone());
                    continue;
                }
                Node::Unary(UnaryOp::Neg, a) => format!("-{}", n(a)),
                Node::Binary(BinaryOp::Pow, a, e) => match self.m.exprs.node(e) {
                    Node::Const(2.0) => format!("{0} * {0}", n(a)),
                    Node::Const(c) if c.fract() == 0.0 && c.abs() <= 64.0 => {
                        let f = if c_text { "lmpc_powi" } else { "math::powi" };
                        format!("{f}({}, {})", n(a), c as i32)
                    }
                    _ if c_text => format!("powf({}, {})", n(a), n(e)),
                    _ => format!("math::powf({}, {})", n(a), n(e)),
                },
                Node::Binary(op, a, c) => format!("{} {} {}", n(a), op.symbol(), n(c)),
                Node::Call(Func::Sigmoid, a) if c_text => format!("lmpc_sigmoid({})", n(a)),
                Node::Call(f, _) if c_text && matches!(f, Func::Erf | Func::Erfc) => {
                    return Err(unsupported(
                        format!("{}() is not in the C library of this chip", f.name()),
                        "micro.function",
                    )
                    .into())
                }
                Node::Call(f, a) if c_text => format!("{}f({})", f.name(), n(a)),
                Node::Call(f, a) => {
                    let name = match f {
                        Func::Sigmoid => "sigmoid",
                        other => other.name(),
                    };
                    format!("math::{name}({})", n(a))
                }
                Node::Deriv(_) | Node::Table1(..) | Node::Table2(..) => {
                    return Err(Diagnostic::new(
                        ErrorKind::InternalError,
                        "unresolved node in generated code",
                    )
                    .into())
                }
            };
            let name = format!("t{i}");
            let declare = if c_text { "const float" } else { "let" };
            let _ = writeln!(s, "{indent}{declare} {name} = {value};");
            names.insert(id, name);
        }
        for (target, root) in roots {
            let v = root.map_or("0.0", |r| names[&r].as_str());
            let _ = writeln!(s, "{indent}{target}{v};");
        }
        Ok(s)
    }
}

fn array(v: &[f64], what: &str) -> Result<String, ModelError> {
    let items: Vec<String> = v
        .iter()
        .map(|&x| literal(x, what))
        .collect::<Result<_, _>>()?;
    Ok(format!("[{}]", items.join(", ")))
}

/// `rows` one per line; a table whose rows are all equal is written as a repeat expression.
fn table(rows: &[String]) -> String {
    if rows.windows(2).all(|w| w[0] == w[1]) {
        return format!("[{}; {}]", rows[0], rows.len());
    }
    let mut s = String::from("[\n");
    for r in rows {
        let _ = writeln!(s, "        {r},");
    }
    s.push_str("    ]");
    s
}

fn entries(name: &str, m: &[Vec<Option<ExprId>>]) -> Vec<(String, Option<ExprId>)> {
    m.iter()
        .enumerate()
        .flat_map(|(i, r)| {
            r.iter()
                .enumerate()
                .map(move |(j, &e)| (format!("{name}[{i}][{j}] = "), e))
        })
        .collect()
}

fn vector(name: &str, v: &[Option<ExprId>]) -> Vec<(String, Option<ExprId>)> {
    v.iter()
        .enumerate()
        .map(|(i, &e)| (format!("{name}[{i}] = "), e))
        .collect()
}

fn first(v: &Values) -> f64 {
    match v {
        Values::Scalar(x) => *x,
        Values::Trajectory(x) => x.first().copied().unwrap_or(f64::NAN),
    }
}

/// Rust source of the controller for `model` on the grid `time` (see the module docs).
///
/// `feedback[i]` says whether measurements of `model.controls[i]` correct the model through an
/// output bias. The source needs only the `gekko-rs-micro` crate; include it in a module of its
/// own.
pub fn micro_controller(
    model: &Model,
    time: &[f64],
    feedback: &[bool],
) -> Result<String, ModelError> {
    MicroProblem::new(model, time, feedback)?.rust()
}

/// The control problem of a small controller, with `ẋ = f(x, u, p)` stepped by implicit Euler:
/// the fields of `gekko_rs_micro::Problem`, which documents them. Tables have one row per step.
pub struct MicroProblem {
    /// Names of the states in the source model.
    pub states: Vec<String>,
    /// Names of the inputs.
    pub inputs: Vec<String>,
    /// Names of the parameters.
    pub parameters: Vec<String>,
    /// Names (or equations) of the outputs: the controlled ones first, then the limited ones.
    pub outputs: Vec<String>,
    /// Step lengths.
    pub h: Vec<f64>,
    /// Lower input limits.
    pub u_min: Vec<f64>,
    /// Upper input limits.
    pub u_max: Vec<f64>,
    /// Largest decrease of an input per move.
    pub move_down: Vec<f64>,
    /// Largest increase of an input per move.
    pub move_up: Vec<f64>,
    /// Whether an input may move at a step.
    pub move_allowed: Vec<Vec<bool>>,
    /// Weights of the squared moves.
    pub move_weight: Vec<Vec<f64>>,
    /// Linear costs of the inputs.
    pub u_cost: Vec<f64>,
    /// Lower output limits.
    pub c_min: Vec<f64>,
    /// Upper output limits.
    pub c_max: Vec<f64>,
    /// Initial states.
    pub x0: Vec<f64>,
    /// Initial inputs.
    pub u0: Vec<f64>,
    /// Parameter values.
    pub p: Vec<f64>,
    /// Set points of the controlled outputs.
    pub sp: Vec<f64>,
    /// Whether measurements correct a controlled output through a bias.
    pub cv_feedback: Vec<bool>,
    /// Whether the reference trajectory starts at the present output.
    pub cv_recenter: Vec<bool>,
    /// Factor per step on the distance between reference and set point.
    pub cv_decay: Vec<Vec<f64>>,
    /// Weights of the squared set-point errors.
    pub cv_weight: Vec<Vec<f64>>,
    /// Linear costs of the controlled outputs.
    pub cv_cost: Vec<Vec<f64>>,
    symbolic: Explicit,
    derivatives: Derivatives,
    /// Everything [`MicroProblem::evaluate`] returns, as the intermediates of one model.
    evaluator: CompiledModel,
}

/// Values and derivatives of the model at a point. Matrices are stored by rows.
#[derive(Clone, Debug, Default)]
pub struct PointValues {
    /// State derivatives.
    pub f: Vec<f64>,
    /// `∂f/∂x`.
    pub fx: Vec<f64>,
    /// `∂f/∂u`.
    pub fu: Vec<f64>,
    /// Outputs.
    pub c: Vec<f64>,
    /// `∂c/∂x`.
    pub cx: Vec<f64>,
    /// `∂c/∂u`.
    pub cu: Vec<f64>,
    /// The user's objective `ℓ` for this point.
    pub l: f64,
    /// `∂ℓ/∂x`.
    pub lx: Vec<f64>,
    /// `∂ℓ/∂u`.
    pub lu: Vec<f64>,
    /// `∂²/∂x²` of `ℓ + νᵀf + ηᵀc`.
    pub hxx: Vec<f64>,
    /// `∂²/∂x∂u` of the same.
    pub hxu: Vec<f64>,
    /// `∂²/∂u²` of the same.
    pub huu: Vec<f64>,
}

impl MicroProblem {
    /// The problem of `model` on the grid `time`; `feedback` as for [`micro_controller`].
    pub fn new(model: &Model, time: &[f64], feedback: &[bool]) -> Result<Self, ModelError> {
        let errors = restrictions(model, time);
        if !errors.is_empty() {
            return Err(ModelError {
                diagnostics: errors,
            });
        }
        if feedback.len() != model.controls.len() {
            return Err(Diagnostic::new(
                ErrorKind::DimensionMismatch,
                "one feedback flag per controlled variable is needed",
            )
            .into());
        }
        let mut m = explicit(model)?;
        let d = differentiate(&mut m)?;
        let evaluator = evaluator(&m, &d)?;

        let n = time.len() - 1;
        let h: Vec<f64> = time.windows(2).map(|w| w[1] - w[0]).collect();
        let pars = &model.parameters;
        let of_inputs = |f: &dyn Fn(ParameterId, &DecisionSpec) -> f64| -> Vec<f64> {
            m.inputs.iter().map(|(p, d)| f(*p, d)).collect()
        };
        let specs: Vec<_> = model.controls.iter().map(|c| c.spec).collect();
        // Reference trajectory τ r' + r = sp by implicit Euler, like the model (A-18).
        let decay = |k: usize| -> Vec<f64> {
            specs
                .iter()
                .map(|c| {
                    if c.tau > 0.0 {
                        1.0 / (1.0 + h[k] / c.tau)
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        // First penalized step and weight slope as in the transcription (A-18, A-42).
        let penalized = |c: &crate::model::ControlSpec, k: usize| {
            k + 1 >= c.weight_start.saturating_sub(1).max(1)
        };
        let weight = |k: usize| -> Vec<f64> {
            specs
                .iter()
                .map(|c| {
                    if penalized(c, k) {
                        c.wsp + c.weight_slope * crate::transcribe::slope_index(k + 1, n + 1)
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let cv_cost = |k: usize| -> Vec<f64> {
            specs
                .iter()
                .map(|c| if penalized(c, k) { c.cost } else { 0.0 })
                .collect()
        };
        let variables = &model.variables;
        Ok(Self {
            states: m
                .states
                .iter()
                .map(|&v| variables[v].name.clone())
                .collect(),
            inputs: m
                .inputs
                .iter()
                .map(|&(p, _)| pars[p].name.clone())
                .collect(),
            parameters: m.params.iter().map(|&p| pars[p].name.clone()).collect(),
            outputs: m.outputs.iter().map(|o| o.name.clone()).collect(),
            u_min: of_inputs(&|p, _| pars[p].lower),
            u_max: of_inputs(&|p, _| pars[p].upper),
            move_down: of_inputs(&|_, d| d.max_down),
            move_up: of_inputs(&|_, d| d.max_up),
            move_allowed: (0..n)
                .map(|k| {
                    m.inputs
                        .iter()
                        .map(|(_, d)| k % d.step.max(1) == 0)
                        .collect()
                })
                .collect(),
            move_weight: (0..n)
                .map(|k| of_inputs(&|_, d| d.move_cost * (1.0 + d.move_cost_slope * k as f64)))
                .collect(),
            u_cost: of_inputs(&|_, d| d.cost),
            c_min: m.outputs.iter().map(|o| o.lower).collect(),
            c_max: m.outputs.iter().map(|o| o.upper).collect(),
            x0: m
                .states
                .iter()
                .map(|&v| first(&variables[v].initial))
                .collect(),
            u0: of_inputs(&|p, _| first(&pars[p].values)),
            p: m.params.iter().map(|&p| first(&pars[p].values)).collect(),
            sp: specs.iter().map(|c| c.sp).collect(),
            cv_feedback: feedback.to_vec(),
            cv_recenter: specs.iter().map(|c| c.tr_init != 0).collect(),
            cv_decay: (0..n).map(decay).collect(),
            cv_weight: (0..n).map(weight).collect(),
            cv_cost: (0..n).map(cv_cost).collect(),
            h,
            symbolic: m,
            derivatives: d,
            evaluator,
        })
    }

    /// Evaluate the model and its derivatives, with `nu` and `eta` the weights of `f` and `c` in
    /// the second derivatives. Errors outside the domain of the model.
    pub fn evaluate(
        &self,
        x: &[f64],
        u: &[f64],
        nu: &[f64],
        eta: &[f64],
    ) -> Result<PointValues, ModelError> {
        self.evaluate_with(x, u, &self.p, nu, eta)
    }

    /// [`MicroProblem::evaluate`] with other parameter values.
    pub fn evaluate_with(
        &self,
        x: &[f64],
        u: &[f64],
        p: &[f64],
        nu: &[f64],
        eta: &[f64],
    ) -> Result<PointValues, ModelError> {
        let m = self.evaluator.model();
        let (s, d) = (&self.symbolic, &self.derivatives);
        // Algebraic variables are eliminated: their values are not used.
        let mut vars = vec![0.0; m.variables.len()];
        let mut pars = vec![0.0; m.parameters.len()];
        for (v, &value) in s.states.iter().zip(x) {
            vars[v.index()] = value;
        }
        let inputs = s.inputs.iter().map(|(p, _)| p);
        for (p, &value) in inputs
            .zip(u)
            .chain(s.params.iter().zip(p))
            .chain(d.nu.iter().zip(nu))
            .chain(d.eta.iter().zip(eta))
        {
            pars[p.index()] = value;
        }
        let mut v = self
            .evaluator
            .evaluate_intermediates(&vars, &pars)?
            .into_iter();
        let (nx, nu, nc) = (self.states.len(), self.inputs.len(), self.outputs.len());
        let mut take = |k: usize| v.by_ref().take(k).collect::<Vec<f64>>();
        Ok(PointValues {
            f: take(nx),
            fx: take(nx * nx),
            fu: take(nx * nu),
            c: take(nc),
            cx: take(nc * nx),
            cu: take(nc * nu),
            l: take(1)[0],
            lx: take(nx),
            lu: take(nu),
            hxx: take(nx * nx),
            hxu: take(nx * nu),
            huu: take(nu * nu),
        })
    }

    fn printer(&self, language: Language) -> Printer<'_> {
        let (m, d) = (&self.symbolic, &self.derivatives);
        let mut leaves = HashMap::new();
        for (i, &v) in m.states.iter().enumerate() {
            leaves.insert(Leaf::Var(v), format!("x[{i}]"));
        }
        let inputs: Vec<ParameterId> = m.inputs.iter().map(|&(p, _)| p).collect();
        let named = [
            ("u", &inputs),
            ("p", &m.params),
            ("nu", &d.nu),
            ("eta", &d.eta),
        ];
        for (name, ids) in named {
            for (i, &p) in ids.iter().enumerate() {
                leaves.insert(Leaf::Param(p), format!("{name}[{i}]"));
            }
        }
        Printer {
            m: m.b.model(),
            leaves,
            language,
        }
    }

    /// The functions of `small_mpc.h` (docs/numerical/small-mpc-uno-r3.md) in C.
    pub fn c_functions(&self) -> Result<String, ModelError> {
        let (m, d) = (&self.symbolic, &self.derivatives);
        let pr = self.printer(Language::C);
        let mut s = String::new();
        let mut function =
            |name: &str, args: &str, unused: &str, roots: &[(String, Option<ExprId>)]| {
                let body = pr.body(roots)?;
                let _ = write!(
                s,
                "static void __attribute__((noinline)) lmpc_{name}(const float *x, const float *u, \
                 const float *p, {args}) {{\n    (void)x, (void)u, (void)p, {unused};\n{body}}}\n"
            );
                Ok::<(), ModelError>(())
            };
        let mut roots = vector("f", &some(&m.rates));
        roots.extend(entries("fx", &d.fx));
        function(
            "dynamics",
            "float *f, float (*fx)[LMPC_NX]",
            "(void)f, (void)fx",
            &roots,
        )?;
        function(
            "input_jacobian",
            "float (*fu)[LMPC_NU]",
            "(void)fu",
            &entries("fu", &d.fu),
        )?;
        let out: Vec<ExprId> = m.outputs.iter().map(|o| o.expr).collect();
        function("outputs", "float *c", "(void)c", &vector("c", &some(&out)))?;
        let mut roots = entries("cx", &d.cx);
        roots.extend(entries("cu", &d.cu));
        function(
            "output_jacobians",
            "float (*cx)[LMPC_NX], float (*cu)[LMPC_NU]",
            "(void)cx, (void)cu",
            &roots,
        )?;
        let mut roots = vector("lx", &d.lx);
        roots.extend(vector("lu", &d.lu));
        function(
            "cost_gradient",
            "float *lx, float *lu",
            "(void)lx, (void)lu",
            &roots,
        )?;
        Ok(s)
    }

    /// The source text [`micro_controller`] returns.
    pub fn rust(&self) -> Result<String, ModelError> {
        let (m, d) = (&self.symbolic, &self.derivatives);
        let n = self.h.len();
        let (nx, nu, np) = (m.states.len(), m.inputs.len(), m.params.len());
        let (ny, nc) = (self.sp.len(), m.outputs.len());
        let dims = format!("{nx}, {nu}, {np}, {ny}, {nc}, {n}");
        let pr = self.printer(Language::Rust);

        let mut s = String::new();
        let (states, inputs) = (&self.states, &self.inputs);
        let (params, outputs) = (&self.parameters, &self.outputs);
        let _ = write!(
            s,
            "// Generated by gekko_rs_core::codegen (docs/numerical/micro-mpc.md). Do not edit.
#[allow(unused_imports)]
use gekko_rs_micro::{{math, Problem}};

/// States.
pub const NX: usize = {nx};
/// Inputs.
pub const NU: usize = {nu};
/// Parameters.
pub const NP: usize = {np};
/// Controlled outputs.
pub const NY: usize = {ny};
/// Outputs, controlled ones first, then those with limits only.
pub const NC: usize = {nc};
/// Steps in the horizon.
pub const N: usize = {n};
/// Names in the source model.
pub const STATES: [&str; NX] = {states:?};
/// Names in the source model.
pub const INPUTS: [&str; NU] = {inputs:?};
/// Names in the source model.
pub const PARAMETERS: [&str; NP] = {params:?};
/// Names (or equations) in the source model.
pub const OUTPUTS: [&str; NC] = {outputs:?};

/// The generated control problem.
pub struct Model;

/// The controller for [`Model`].
pub type Controller = gekko_rs_micro::Controller<Model, {dims}>;

#[allow(clippy::all, unused)]
impl Problem<{dims}> for Model {{
"
        );

        let mut constant = |name: &str, ty: String, value: String| {
            let _ = writeln!(s, "    const {name}: {ty} = {value};");
        };
        let vec_ty = |k: usize| format!("[f32; {k}]");
        let tab_ty = |k: usize| format!("[[f32; {k}]; {n}]");
        constant("H", vec_ty(n), array(&self.h, "a step length")?);
        let rows = |t: &[Vec<f64>], what: &str| -> Result<String, ModelError> {
            let r: Vec<String> = t.iter().map(|r| array(r, what)).collect::<Result<_, _>>()?;
            Ok(table(&r))
        };
        constant("U_MIN", vec_ty(nu), array(&self.u_min, "an input limit")?);
        constant("U_MAX", vec_ty(nu), array(&self.u_max, "an input limit")?);
        constant(
            "MOVE_DOWN",
            vec_ty(nu),
            array(&self.move_down, "a move limit")?,
        );
        constant("MOVE_UP", vec_ty(nu), array(&self.move_up, "a move limit")?);
        let allowed: Vec<String> = self.move_allowed.iter().map(|r| format!("{r:?}")).collect();
        constant(
            "MOVE_ALLOWED",
            format!("[[bool; {nu}]; {n}]"),
            table(&allowed),
        );
        constant(
            "MOVE_WEIGHT",
            tab_ty(nu),
            rows(&self.move_weight, "a move weight")?,
        );
        constant("U_COST", vec_ty(nu), array(&self.u_cost, "an input cost")?);
        constant("C_MIN", vec_ty(nc), array(&self.c_min, "an output limit")?);
        constant("C_MAX", vec_ty(nc), array(&self.c_max, "an output limit")?);
        constant("X0", vec_ty(nx), array(&self.x0, "an initial value")?);
        constant("U0", vec_ty(nu), array(&self.u0, "an initial value")?);
        constant("P", vec_ty(np), array(&self.p, "a parameter")?);
        constant("SP", vec_ty(ny), array(&self.sp, "a set point")?);
        constant(
            "CV_FEEDBACK",
            format!("[bool; {ny}]"),
            format!("{:?}", self.cv_feedback),
        );
        constant(
            "CV_RECENTER",
            format!("[bool; {ny}]"),
            format!("{:?}", self.cv_recenter),
        );
        constant(
            "CV_DECAY",
            tab_ty(ny),
            rows(&self.cv_decay, "a decay factor")?,
        );
        constant(
            "CV_WEIGHT",
            tab_ty(ny),
            rows(&self.cv_weight, "a set-point weight")?,
        );
        constant(
            "CV_COST",
            tab_ty(ny),
            rows(&self.cv_cost, "an output cost")?,
        );

        let args = format!("x: &[f32; {nx}], u: &[f32; {nu}], p: &[f32; {np}]");
        let mut function =
            |sig: String, roots: Vec<(String, Option<ExprId>)>| -> Result<(), ModelError> {
                let body = pr.body(&roots)?;
                let _ = write!(s, "\n    {sig} {{\n{body}    }}\n");
                Ok(())
            };
        let mut roots = vector("f", &some(&m.rates));
        roots.extend(entries("fx", &d.fx));
        roots.extend(entries("fu", &d.fu));
        function(
        format!("fn dynamics({args}, f: &mut [f32; {nx}], fx: &mut [[f32; {nx}]; {nx}], fu: &mut [[f32; {nu}]; {nx}])"),
        roots,
    )?;
        let out: Vec<ExprId> = m.outputs.iter().map(|o| o.expr).collect();
        function(
            format!("fn outputs({args}, c: &mut [f32; {nc}])"),
            vector("c", &some(&out)),
        )?;
        let mut roots = entries("cx", &d.cx);
        roots.extend(entries("cu", &d.cu));
        function(
        format!("fn output_jacobians({args}, cx: &mut [[f32; {nx}]; {nc}], cu: &mut [[f32; {nu}]; {nc}])"),
        roots,
    )?;
        function(
            format!("fn cost({args}) -> f32"),
            vec![("return ".into(), Some(m.cost))],
        )?;
        let mut roots = vector("lx", &d.lx);
        roots.extend(vector("lu", &d.lu));
        function(
            format!("fn cost_gradient({args}, lx: &mut [f32; {nx}], lu: &mut [f32; {nu}])"),
            roots,
        )?;
        let mut roots = entries("hxx", &d.hxx);
        roots.extend(entries("hxu", &d.hxu));
        roots.extend(entries("huu", &d.huu));
        function(
        format!("fn hessian({args}, nu: &[f32; {nx}], eta: &[f32; {nc}], hxx: &mut [[f32; {nx}]; {nx}], hxu: &mut [[f32; {nu}]; {nx}], huu: &mut [[f32; {nu}]; {nu}])"),
        roots,
    )?;
        s.push_str("}\n");
        Ok(s)
    }
}

fn some(v: &[ExprId]) -> Vec<Option<ExprId>> {
    v.iter().map(|&e| Some(e)).collect()
}

/// A model whose intermediates are the fields of [`PointValues`], in order.
fn evaluator(m: &Explicit, d: &Derivatives) -> Result<CompiledModel, ModelError> {
    let mut b = ModelBuilder::from_model(m.b.model().clone());
    let flat = |v: &[Vec<Option<ExprId>>]| v.concat();
    let out: Vec<ExprId> = m.outputs.iter().map(|o| o.expr).collect();
    let all = [
        some(&m.rates),
        flat(&d.fx),
        flat(&d.fu),
        some(&out),
        flat(&d.cx),
        flat(&d.cu),
        vec![Some(m.cost)],
        d.lx.clone(),
        d.lu.clone(),
        flat(&d.hxx),
        flat(&d.hxu),
        flat(&d.huu),
    ];
    let zero = b.num(0.0);
    let mut model = b.finish();
    // The equations still hold ẋ, and the model's own intermediates come first otherwise.
    model.constraints = Default::default();
    model.objectives = Default::default();
    model.intermediates = Default::default();
    let mut b = ModelBuilder::from_model(model);
    for (i, e) in all.concat().into_iter().enumerate() {
        b.intermediate(format!("value {i}"), e.unwrap_or(zero));
    }
    CompiledModel::new(b.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::origin;
    use crate::model::ControlSpec;

    fn spec() -> DecisionSpec {
        DecisionSpec {
            kind: DecisionKind::Piecewise,
            step: 1,
            move_cost: 0.1,
            move_cost_slope: 0.0,
            move_norm: 2,
            max_up: f64::INFINITY,
            max_down: f64::INFINITY,
            cost: 0.0,
            linear: false,
        }
    }

    fn control() -> ControlSpec {
        ControlSpec {
            norm: 2,
            sp: 1.0,
            sphi: f64::INFINITY,
            splo: f64::NEG_INFINITY,
            wsp: 20.0,
            wsphi: 0.0,
            wsplo: 0.0,
            tau: 0.0,
            tr_init: 0,
            tr_open: 1.0,
            cost: 0.0,
            weight_start: 0,
            weight_slope: 0.0,
            bias: 0.0,
            tr_start: None,
        }
    }

    /// `ẋ = u − x`, `x` controlled.
    fn simple() -> (ModelBuilder, VariableId, ParameterId) {
        let mut b = ModelBuilder::new();
        let u = b.parameter("u", 0.0, Some(-1.0), Some(1.0));
        b.set_parameter_role(u, ParameterRole::Decision(spec()));
        let x = b.variable("x", 0.0, None, None);
        b.set_control(x, control());
        let (dx, xe, ue) = (b.deriv(x), b.var(x), b.param(u));
        let rhs = b.sub(ue, xe);
        b.equal(dx, rhs, origin("equation 1", None));
        (b, x, u)
    }

    fn features(m: &Model, time: &[f64]) -> Vec<String> {
        let e = micro_controller(m, time, &vec![true; m.controls.len()]).unwrap_err();
        e.diagnostics
            .iter()
            .filter_map(|d| d.feature.clone().map(|f| f.to_string()))
            .collect()
    }

    /// First and second symbolic derivatives against central differences of the evaluator, for
    /// every operator and function.
    #[test]
    fn symbolic_derivatives_match_finite_differences() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 0.0, None, None);
        let xe = b.var(x);
        let mut cases = Vec::new();
        for f in Func::ALL.into_iter().filter(|&f| f != Func::Abs) {
            // Arguments inside every domain for x near 0.4, and not just x (chain rule).
            let half = b.num(0.5);
            let s = b.mul(half, xe);
            let quarter = b.num(0.25);
            let arg = b.add(s, quarter);
            cases.push(b.call(f, arg));
        }
        let (two, three, frac) = (b.num(2.0), b.num(3.0), b.num(1.7));
        let sq = b.mul(xe, xe);
        let den = b.add(sq, two);
        cases.push(b.div(three, den));
        cases.push(b.div(xe, den));
        cases.push(b.pow(den, frac));
        cases.push(b.pow(frac, xe));
        cases.push(b.pow(den, xe));
        cases.push(b.pow(xe, three));
        let d = b.sub(sq, xe);
        let d = b.neg(d);
        cases.push(b.mul(d, den));
        let mut diff = Differentiator::default();
        let mut all = Vec::new();
        for &e in &cases {
            let d1 = diff.d(&mut b, e, Leaf::Var(x)).unwrap().unwrap();
            let d2 = diff.d(&mut b, d1, Leaf::Var(x)).unwrap();
            let d2 = d2.unwrap_or_else(|| b.num(0.0));
            all.extend([e, d1, d2]);
        }
        for (i, &e) in all.iter().enumerate() {
            b.intermediate(format!("i{i}"), e);
        }
        let m = CompiledModel::new(b.finish()).unwrap();
        let eval = |x: f64| m.evaluate_intermediates(&[x], &[]).unwrap();
        let h = 1e-5;
        let (lo, mid, hi) = (eval(0.4 - h), eval(0.4), eval(0.4 + h));
        for c in 0..cases.len() {
            for order in 0..2 {
                let i = 3 * c + order;
                let fd = (hi[i] - lo[i]) / (2.0 * h);
                let exact = mid[i + 1];
                assert!(
                    (fd - exact).abs() < 1e-8 * exact.abs().max(1.0),
                    "case {c}, derivative {}: {exact} vs {fd}",
                    order + 1
                );
            }
        }
    }

    #[test]
    fn equations_are_solved_in_any_order_and_form() {
        // y = 2 z, 3 ẋ + z = u, z − x² = 0: the rate needs z, y needs z.
        let mut b = ModelBuilder::new();
        let u = b.parameter("u", 0.0, None, None);
        b.set_parameter_role(u, ParameterRole::Decision(spec()));
        let x = b.variable("x", 0.0, None, None);
        let y = b.variable("y", 0.0, None, Some(4.0));
        let z = b.variable("z", 0.0, None, None);
        b.set_control(y, control());
        let (xe, ye, ze, ue, dx) = (b.var(x), b.var(y), b.var(z), b.param(u), b.deriv(x));
        let (two, three) = (b.num(2.0), b.num(3.0));
        let t = b.mul(two, ze);
        b.equal(ye, t, origin("equation 1", None));
        let t = b.mul(three, dx);
        let t = b.add(t, ze);
        b.equal(t, ue, origin("equation 2", None));
        let t = b.mul(xe, xe);
        b.equal(ze, t, origin("equation 3", None));
        let m = b.finish();
        let mut e = explicit(&m).unwrap();
        let (f, out) = (e.rates[0], e.outputs[0].expr);
        assert_eq!(e.outputs.len(), 1);
        assert_eq!(e.outputs[0].upper, 4.0);
        e.b.intermediate("f", f);
        e.b.intermediate("y", out);
        let mut solved = e.b.finish();
        solved.constraints = Default::default(); // they still hold ẋ
        let v = CompiledModel::new(solved)
            .unwrap()
            .evaluate_intermediates(&[0.7, 0.0, 0.0], &[0.5])
            .unwrap();
        assert!((v[0] - (0.5 - 0.49) / 3.0).abs() < 1e-15);
        assert!((v[1] - 0.98).abs() < 1e-15);
        let text = micro_controller(&m, &[0.0, 1.0], &[true]).unwrap();
        assert!(text.contains("pub const NX: usize = 1;"), "{text}");
        assert!(text.contains("const C_MAX: [f32; 1] = [4.0];"), "{text}");
    }

    #[test]
    fn unsupported_parts_are_all_listed() {
        let (mut b, x, u) = simple();
        let mut c = control();
        c.norm = 1;
        c.tr_init = 1;
        b.set_control(x, c);
        let mut d = spec();
        d.move_norm = 1;
        d.linear = true;
        b.set_parameter_role(u, ParameterRole::Decision(d));
        let p = b.parameter("p", 0.0, None, None);
        b.set_parameter_values(p, Values::Trajectory(vec![0.0, 1.0]));
        let f = features(&b.finish(), &[0.0, 1.0]);
        for want in [
            "micro.cv_type",
            "micro.tr_init",
            "micro.move_norm",
            "micro.mv_type",
            "micro.parameter_trajectory",
        ] {
            assert!(f.iter().any(|g| g == want), "{want} not in {f:?}");
        }
    }

    #[test]
    fn implicit_and_missing_equations_are_refused() {
        // z + sin z = x has no closed form.
        let (mut b, x, _) = simple();
        let z = b.variable("z", 0.0, None, None);
        let (ze, xe) = (b.var(z), b.var(x));
        let s = b.call(Func::Sin, ze);
        let t = b.add(ze, s);
        b.equal(t, xe, origin("equation 2", None));
        let f = features(&b.finish(), &[0.0, 1.0]);
        assert_eq!(f, ["micro.implicit_equation"]);

        let (mut b, _, _) = simple();
        b.variable("free", 0.0, None, None);
        let f = features(&b.finish(), &[0.0, 1.0]);
        assert_eq!(f, ["micro.free_variable"]);
    }

    #[test]
    fn values_outside_single_precision_are_refused() {
        let (mut b, _, _) = simple();
        b.parameter("tiny", 1e-60, None, None);
        let m = b.finish();
        let e = micro_controller(&m, &[0.0, 1.0], &[true]).unwrap_err();
        assert!(e.to_string().contains("single precision"), "{e}");
        assert!(micro_controller(&m, &[0.0, 0.0], &[true]).is_err());
    }
}
