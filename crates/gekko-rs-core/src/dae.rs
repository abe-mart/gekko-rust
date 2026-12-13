//! The residual of a dynamic model at one time point, for integrators and shooting methods
//! (docs/numerical/shooting.md §2).
//!
//! A dynamic [`Model`] is the DAE `F(ẋ, x, z, p) = 0`. [`dae_residual`] turns it into a static
//! model whose variables are, in order,
//!
//! - `S`: every original variable that the equations determine (differential states x and
//!   algebraic variables z, in the original order; [`DaeResidual::var_of`] maps back),
//! - `D`: the time derivative of every differential variable, in the order of
//!   [`DaeResidual::differential`],
//! - `P`: every original parameter (fixed or decision), as a variable so that the Jacobian also
//!   gives `∂F/∂p` for sensitivities, followed by the *free variables*
//!   ([`DaeResidual::free`]): algebraic variables that no equality determines (a parameter freed
//!   with `m.free(p)`, a variable that only inequalities bound). They are inputs of the
//!   integration, chosen by the optimizer in IMODE 8/9 (shooting.md §8, A-47).
//!
//! and whose constraints are the original equalities (the DAE, in declaration order) followed by
//! the original inequalities (checked, not integrated). Objectives are left out; intermediates are
//! kept for reporting. The static model has no parameters.

use crate::builder::ModelBuilder;
use crate::diag::{Diagnostic, ErrorKind, ModelError};
use crate::expr::Node;
use crate::ids::{EquationId, ExprId, VariableId};
use crate::model::{Model, VariableKind};
use crate::transcribe::{map_nodes, Leaves, ParamLeaf};

/// The point residual of a dynamic model.
#[derive(Clone, Debug)]
pub struct DaeResidual {
    /// The static residual model (layout in the module docs).
    pub model: Model,
    /// Number of determined variables (block `S`).
    pub n_vars: usize,
    /// Original variable index of every `S` column (the identity when [`Self::free`] is empty).
    pub var_of: Vec<usize>,
    /// `S` indices of the differential variables (block `D` follows this order).
    pub differential: Vec<usize>,
    /// `S` indices of the algebraic variables the equations determine.
    pub algebraic: Vec<usize>,
    /// Number of inputs (block `P`): the original parameters, then the free variables.
    pub n_params: usize,
    /// Original indices of the free variables, in the order of their `P` columns after the
    /// original parameters.
    pub free: Vec<usize>,
    /// Number of equality rows (the DAE); the inequality rows follow them.
    pub n_equations: usize,
    /// The original constraint of every residual row.
    pub rows: Vec<EquationId>,
}

impl DaeResidual {
    /// Column of `S` variable `i`.
    pub fn var_col(&self, i: usize) -> usize {
        i
    }
    /// Column of the derivative of the `j`-th differential variable (block `D`).
    pub fn deriv_col(&self, j: usize) -> usize {
        self.n_vars + j
    }
    /// Column of original parameter `p` (block `P`).
    pub fn param_col(&self, p: usize) -> usize {
        self.n_vars + self.differential.len() + p
    }
    /// Total number of columns.
    pub fn n_cols(&self) -> usize {
        self.n_vars + self.differential.len() + self.n_params
    }
}

fn unsupported(msg: impl Into<String>, feature: &str) -> ModelError {
    Diagnostic::new(ErrorKind::UnsupportedFeature, msg)
        .feature(feature)
        .into()
}

/// Build the point residual of `src`. Fails when the model holds something a time-stepping
/// method cannot integrate: complementarity conditions other than elastic slots, more equalities than variables, or
/// equalities that do not determine every derivative and leave an equation unmatched. With
/// fewer equalities than variables, a maximum matching of equalities to derivatives and
/// algebraic variables decides which algebraic variables are free ([`free_variables`]). Pins (`Model::pins`) never enter the point residual: they act on
/// the copies of the transcription, which the shooting methods handle
/// (docs/numerical/shooting-pins.md); lowering rejects the ones they cannot (interior nodes).
pub fn dae_residual(src: &Model) -> Result<DaeResidual, ModelError> {
    // Elastic slots (product inequalities) are free variables like any other (A-47); the slots
    // of `w = a · b` conditions are not integrated.
    if src.complementarity.iter().any(|c| !c.elastic) {
        return Err(unsupported(
            "complementarity conditions (pwl of a free input) cannot be integrated",
            "shooting.complementarity",
        ));
    }
    if !src.recurrences.is_empty() {
        return Err(unsupported(
            "discrete-time ARX models (arx) are defined on the grid points, not integrated",
            "obj.arx",
        ));
    }
    if !src.row_sums.is_empty() {
        return Err(unsupported(
            "a sum over data rows (vsum) has no meaning on a time horizon",
            "obj.vsum",
        ));
    }
    let nv = src.variables.len();
    // A variable is differential if its derivative appears anywhere (also through an
    // intermediate), as the transcription decides.
    let mut is_diff = vec![false; nv];
    for v in src.variables.values().enumerate() {
        if v.1.kind == VariableKind::Differential {
            is_diff[v.0] = true;
        }
    }
    for node in src.exprs.nodes() {
        if let Node::Deriv(v) = *node {
            is_diff[v.index()] = true;
        }
    }
    let n_eq = src.constraints.values().filter(|c| c.is_equality()).count();
    if n_eq > nv {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "a model integrated through time needs as many equations as variables: {n_eq} equations, {nv} variables"
            ),
        )
        .into());
    }
    let free = if n_eq < nv {
        free_variables(src, &is_diff)?
    } else {
        Vec::new()
    };
    let mut is_free = vec![false; nv];
    for &i in &free {
        is_free[i] = true;
    }
    let var_of: Vec<usize> = (0..nv).filter(|&i| !is_free[i]).collect();
    let differential: Vec<usize> = (0..var_of.len()).filter(|&s| is_diff[var_of[s]]).collect();
    let algebraic: Vec<usize> = (0..var_of.len()).filter(|&s| !is_diff[var_of[s]]).collect();

    let mut b = ModelBuilder::new();
    for t in &src.tables {
        b.add_table(t.clone());
    }
    let first = |v: &crate::model::Values| match v {
        crate::model::Values::Scalar(x) => *x,
        crate::model::Values::Trajectory(xs) => xs.first().copied().unwrap_or(0.0),
    };
    let vars = src.variables.as_slice();
    let mut var: Vec<VariableId> = vec![VariableId(0); nv];
    for &i in &var_of {
        var[i] = b.variable(vars[i].name.clone(), first(&vars[i].initial), None, None);
    }
    let mut deriv: Vec<Option<VariableId>> = vec![None; nv];
    for &s in &differential {
        let i = var_of[s];
        deriv[i] = Some(b.variable(format!("$d({})", vars[i].name), 0.0, None, None));
    }
    let param: Vec<ParamLeaf> = src
        .parameters
        .values()
        .map(|p| {
            let v0 = match &p.values {
                crate::model::Values::Scalar(x) => *x,
                crate::model::Values::Trajectory(xs) => xs.first().copied().unwrap_or(0.0),
            };
            ParamLeaf::Decision(b.variable(p.name.clone(), v0, None, None))
        })
        .collect();
    for &i in &free {
        var[i] = b.variable(vars[i].name.clone(), first(&vars[i].initial), None, None);
    }
    let roots: Vec<ExprId> = src
        .constraints
        .values()
        .map(|c| c.expr)
        .chain(src.intermediates.values().map(|it| it.expr))
        .collect();
    let keep = src.exprs.reachable(&roots);
    let mapped = map_nodes(
        src,
        &keep,
        &Leaves {
            var: &var,
            deriv: &deriv,
            param: &param,
        },
        &mut b,
    )?;
    let at = |e: ExprId| mapped[e.index()].expect("reachable");
    let mut rows = Vec::with_capacity(src.constraints.len());
    for pass_equalities in [true, false] {
        for (id, c) in src.constraints.iter() {
            if c.is_equality() == pass_equalities {
                b.constrain(at(c.expr), c.lower, c.upper, c.origin.clone())?;
                rows.push(id);
            }
        }
    }
    for it in src.intermediates.values() {
        b.intermediate(it.name.clone(), at(it.expr));
    }
    Ok(DaeResidual {
        model: b.finish(),
        n_vars: var_of.len(),
        var_of,
        differential,
        algebraic,
        n_params: src.parameters.len() + free.len(),
        free,
        n_equations: n_eq,
        rows,
    })
}

/// The algebraic variables of `src` that its equalities leave free, in original order.
///
/// Unknowns of a point of the DAE are the derivatives of the differential variables and the
/// algebraic variables; an equality depends on those whose leaves it reaches (through
/// intermediates too). A maximum bipartite matching of equalities to unknowns by augmenting
/// paths (Duff 1981; Pantelides 1988 uses the same assignment for DAE structure), trying
/// derivatives first and then algebraic variables in declaration order, assigns each equality
/// the unknown it determines. Every equality and every derivative must be matched (otherwise
/// the system is structurally singular: a higher-index DAE or redundant equations); the
/// algebraic variables left unmatched are free.
pub fn free_variables(src: &Model, is_diff: &[bool]) -> Result<Vec<usize>, ModelError> {
    let nv = src.variables.len();
    let nodes = src.exprs.nodes();
    // Unknown u: derivative of v is u = v, algebraic v is u = v as well (a variable is one or
    // the other), so unknowns are indexed by variable.
    let eqs: Vec<ExprId> = src
        .constraints
        .values()
        .filter(|c| c.is_equality())
        .map(|c| c.expr)
        .collect();
    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(eqs.len());
    let mut stamp = vec![usize::MAX; nodes.len()];
    for (e, &root) in eqs.iter().enumerate() {
        let mut seen = vec![false; nv];
        let mut stack = vec![root];
        stamp[root.index()] = e;
        let mut cols = Vec::new();
        while let Some(x) = stack.pop() {
            let node = nodes[x.index()];
            let hit = match node {
                Node::Deriv(v) if is_diff[v.index()] => Some(v.index()),
                Node::Var(v) if !is_diff[v.index()] => Some(v.index()),
                _ => None,
            };
            if let Some(v) = hit {
                if !seen[v] {
                    seen[v] = true;
                    cols.push(v);
                }
            }
            for c in node.children().into_iter().flatten() {
                if stamp[c.index()] != e {
                    stamp[c.index()] = e;
                    stack.push(c);
                }
            }
        }
        cols.sort_unstable();
        adj.push(cols);
    }
    let mut col_adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (e, cols) in adj.iter().enumerate() {
        for &v in cols {
            col_adj[v].push(e);
        }
    }
    let mut eq_of: Vec<Option<usize>> = vec![None; nv];
    let mut col_of_eq: Vec<Option<usize>> = vec![None; eqs.len()];
    fn augment(
        v: usize,
        col_adj: &[Vec<usize>],
        eq_of: &mut [Option<usize>],
        col_of_eq: &mut [Option<usize>],
        visited: &mut [bool],
    ) -> bool {
        for &e in &col_adj[v] {
            if visited[e] {
                continue;
            }
            visited[e] = true;
            let free_eq = match col_of_eq[e] {
                None => true,
                Some(u) => augment(u, col_adj, eq_of, col_of_eq, visited),
            };
            if free_eq {
                col_of_eq[e] = Some(v);
                eq_of[v] = Some(e);
                return true;
            }
        }
        false
    }
    let order = (0..nv)
        .filter(|&v| is_diff[v])
        .chain((0..nv).filter(|&v| !is_diff[v]));
    for v in order {
        let mut visited = vec![false; eqs.len()];
        augment(v, &col_adj, &mut eq_of, &mut col_of_eq, &mut visited);
    }
    let name = |v: usize| src.variables.as_slice()[v].name.clone();
    if let Some(v) = (0..nv).find(|&v| is_diff[v] && eq_of[v].is_none()) {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "no equation determines the derivative of '{}' once the others are assigned: the model is not an index-1 DAE and cannot be integrated",
                name(v)
            ),
        )
        .entity(name(v))
        .into());
    }
    if let Some(e) = col_of_eq.iter().position(|c| c.is_none()) {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "equation {} determines no variable that the others leave open: the equations are structurally singular and cannot be integrated",
                e + 1
            ),
        )
        .into());
    }
    Ok((0..nv)
        .filter(|&v| !is_diff[v] && eq_of[v].is_none())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::origin;
    use crate::compile::CompiledModel;
    use crate::model::{PinTarget, Recurrence};
    use crate::table::Table;

    #[test]
    fn residual_layout_and_values() {
        // x' = -k x + u, y = x^2, with parameters k and u.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 0.0, None, Some(10.0));
        let k = b.parameter("k", 2.0, None, None);
        let u = b.parameter("u", 0.5, None, None);
        let dx = b.deriv(x);
        let (xe, ke, ue) = (b.var(x), b.param(k), b.param(u));
        let kx = b.mul(ke, xe);
        let nkx = b.neg(kx);
        let rhs = b.add(nkx, ue);
        b.equal(dx, rhs, origin("ode", None));
        let ye = b.var(y);
        let x2 = b.mul(xe, xe);
        b.equal(ye, x2, origin("alg", None));
        let two = b.num(2.0);
        b.less_equal(xe, two, origin("ineq", None));
        let src = b.finish();
        let r = dae_residual(&src).unwrap();
        assert_eq!((r.n_vars, r.n_params, r.n_equations), (2, 2, 2));
        assert_eq!(r.differential, vec![0]);
        assert_eq!(r.algebraic, vec![1]);
        assert_eq!(r.model.constraints.len(), 3);
        let c = CompiledModel::new(r.model.clone()).unwrap();
        // columns: x, y, x', k, u
        let z = [1.5, 2.0, 0.25, 2.0, 0.5];
        let f = c.evaluate_constraints(&z, &[]).unwrap();
        // x' - (-k x + u) = 0.25 + 3 - 0.5; y - x^2 = 2 - 2.25; x - 2
        assert!((f[0] - 2.75).abs() < 1e-14);
        assert!((f[1] + 0.25).abs() < 1e-14);
        assert!((f[2] + 0.5).abs() < 1e-14);
        assert_eq!(r.deriv_col(0), 2);
        assert_eq!(r.param_col(1), 4);
    }

    #[test]
    fn a_variable_no_equation_determines_is_a_free_input() {
        // x' = x + y with y in no equation: y is free, an input after the parameters.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 0.5, None, None);
        let k = b.parameter("k", 2.0, None, None);
        let dx = b.deriv(x);
        let (xe, ye, ke) = (b.var(x), b.var(y), b.param(k));
        let xy = b.add(xe, ye);
        let rhs = b.mul(ke, xy);
        b.equal(dx, rhs, origin("ode", None));
        let r = dae_residual(&b.finish()).unwrap();
        assert_eq!(r.free, vec![1]);
        assert_eq!(r.var_of, vec![0]);
        assert_eq!((r.n_vars, r.n_params), (1, 2));
        assert_eq!(r.differential, vec![0]);
        assert!(r.algebraic.is_empty());
        // columns: x, x', k, y
        let c = CompiledModel::new(r.model.clone()).unwrap();
        let f = c.evaluate_constraints(&[1.0, 4.0, 2.0, 0.5], &[]).unwrap();
        assert!((f[0] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn the_matching_frees_what_the_equations_leave_open() {
        // Energy_Dispatch storage model: s' = store - recover/0.7, a = s_out - s_in,
        // store = a + s_in, recover = s_out - a. Five unknowns (s', store, s_in, recover,
        // s_out) and four equations: the matching in declaration order leaves s_out free.
        let mut b = ModelBuilder::new();
        let s = b.variable("s", 0.0, None, None);
        let store = b.variable("store", 0.0, None, None);
        let s_in = b.variable("s_in", 0.0, Some(0.0), None);
        let recover = b.variable("recover", 0.0, None, None);
        let s_out = b.variable("s_out", 0.0, Some(0.0), None);
        let a = b.parameter("a", 1.0, None, None);
        let ds = b.deriv(s);
        let (st, si, re, so, ae) = (
            b.var(store),
            b.var(s_in),
            b.var(recover),
            b.var(s_out),
            b.param(a),
        );
        let eta = b.num(0.7);
        let rq = b.div(re, eta);
        let rhs = b.sub(st, rq);
        b.equal(ds, rhs, origin("s", None));
        let d = b.sub(so, si);
        b.equal(ae, d, origin("balance", None));
        let st_rhs = b.add(ae, si);
        b.equal(st, st_rhs, origin("store", None));
        let re_rhs = b.sub(so, ae);
        b.equal(re, re_rhs, origin("recover", None));
        let src = b.finish();
        let r = dae_residual(&src).unwrap();
        assert_eq!(r.free, vec![4]);
        assert_eq!(r.var_of, vec![0, 1, 2, 3]);
        assert_eq!(r.n_params, 2);
    }

    #[test]
    fn a_structurally_singular_model_is_rejected() {
        // x' = 1 and x' = 2 with y free: two equations for one derivative.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let _y = b.variable("y", 1.0, None, None);
        let _z = b.variable("z", 1.0, None, None);
        let dx = b.deriv(x);
        let (one, two) = (b.num(1.0), b.num(2.0));
        b.equal(dx, one, origin("a", None));
        b.equal(dx, two, origin("b", None));
        let e = dae_residual(&b.finish()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        // More equalities than variables stays an error.
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let (one, two) = (b.num(1.0), b.num(2.0));
        b.equal(dx, one, origin("a", None));
        b.equal(dx, two, origin("b", None));
        let e = dae_residual(&b.finish()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
    }

    fn unsupported_feature(m: &Model) -> (ErrorKind, Option<String>) {
        let e = dae_residual(m).unwrap_err();
        (e.kind(), e.diagnostics[0].feature.clone())
    }

    /// x' = -x plus an extra variable w with the given extra construct.
    fn decay_with(extra: impl FnOnce(&mut ModelBuilder, VariableId)) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let xe = b.var(x);
        let nx = b.neg(xe);
        b.equal(dx, nx, origin("ode", None));
        extra(&mut b, x);
        b.finish()
    }

    #[test]
    fn complementarity_recurrences_and_row_sums_cannot_be_integrated() {
        let m = decay_with(|b, x| {
            let (a, c) = (b.var(x), b.num(1.0));
            b.complementarity("w", a, c, 0.0, origin("c", None));
        });
        assert_eq!(
            unsupported_feature(&m),
            (
                ErrorKind::UnsupportedFeature,
                Some("shooting.complementarity".to_string())
            )
        );
        let m = decay_with(|b, x| {
            let y = b.variable("y", 0.0, None, None);
            b.recurrence(Recurrence {
                output: y,
                terms: vec![(0.5, 1, PinTarget::Variable(x))],
                constant: 0.0,
                origin: origin("arx", None),
            });
        });
        assert_eq!(
            unsupported_feature(&m),
            (ErrorKind::UnsupportedFeature, Some("obj.arx".to_string()))
        );
        let m = decay_with(|b, x| {
            let y = b.variable("y", 0.0, None, None);
            let xe = b.var(x);
            b.row_sum(y, xe, origin("vsum", None));
        });
        assert_eq!(
            unsupported_feature(&m),
            (ErrorKind::UnsupportedFeature, Some("obj.vsum".to_string()))
        );
    }

    /// Elastic slots (product inequalities) are ordinary free variables and do not block
    /// integration (A-47).
    #[test]
    fn elastic_product_slots_do_not_block_integration() {
        let m = decay_with(|b, x| {
            let (xe, one) = (b.var(x), b.num(1.0));
            let prod = b.mul(xe, one);
            b.elastic_product("w", prod, true, origin("elastic", None));
        });
        assert!(dae_residual(&m).is_ok());
    }

    /// x' = -table0(x): the residual model keeps the table and its value is x' + table0(x),
    /// compared with the table's own evaluation at x = 1.5 (line from (1,1) to (2,4): 2.5).
    #[test]
    fn tables_in_the_equations_are_carried_into_the_residual() {
        let table = Table::piecewise_linear(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0]).unwrap();
        let mut b = ModelBuilder::new();
        let t = b.add_table(table.clone());
        let x = b.variable("x", 1.0, None, None);
        let dx = b.deriv(x);
        let xe = b.var(x);
        let te = b.table1(t, xe);
        let nt = b.neg(te);
        b.equal(dx, nt, origin("ode", None));
        let r = dae_residual(&b.finish()).unwrap();
        assert_eq!(r.model.tables.len(), 1);
        let c = CompiledModel::new(r.model.clone()).unwrap();
        // columns: x, x'
        let f = c.evaluate_constraints(&[1.5, 0.25], &[]).unwrap();
        let want = 0.25 + table.eval1(1.5).0;
        assert!((table.eval1(1.5).0 - 2.5).abs() < 1e-14);
        assert!((f[0] - want).abs() < 1e-14, "{f:?}");
    }

    #[test]
    fn a_derivative_that_only_appears_in_an_inequality_is_not_an_index_1_dae() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let y = b.variable("y", 0.0, None, None);
        let dx = b.deriv(x);
        let one = b.num(1.0);
        b.less_equal(dx, one, origin("ineq", None));
        let (ye, two) = (b.var(y), b.num(2.0));
        b.equal(ye, two, origin("alg", None));
        let e = dae_residual(&b.finish()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
        assert_eq!(e.diagnostics[0].entity.as_deref(), Some("x"));
        assert!(e.to_string().contains("not an index-1 DAE"), "{e}");
    }
}
