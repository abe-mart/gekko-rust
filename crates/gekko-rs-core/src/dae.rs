//! The residual of a dynamic model at one time point, for integrators and shooting methods
//! (docs/numerical/shooting.md §2).
//!
//! A dynamic [`Model`] is the DAE `F(ẋ, x, z, p) = 0`. [`dae_residual`] turns it into a static
//! model whose variables are, in order,
//!
//! - `S`: every original variable (differential states x and algebraic variables z, in the
//!   original order),
//! - `D`: the time derivative of every differential variable, in the order of
//!   [`DaeResidual::differential`],
//! - `P`: every original parameter (fixed or decision), as a variable so that the Jacobian also
//!   gives `∂F/∂p` for sensitivities,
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
    /// Number of original variables (block `S`).
    pub n_vars: usize,
    /// Original indices of the differential variables (block `D` follows this order).
    pub differential: Vec<usize>,
    /// Original indices of the algebraic variables.
    pub algebraic: Vec<usize>,
    /// Number of original parameters (block `P`).
    pub n_params: usize,
    /// Number of equality rows (the DAE); the inequality rows follow them.
    pub n_equations: usize,
    /// The original constraint of every residual row.
    pub rows: Vec<EquationId>,
}

impl DaeResidual {
    /// Column of original variable `i` (block `S`).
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
/// method cannot integrate: values fixed or tied at time points, complementarity conditions, or
/// a DAE that is not square (as many equalities as variables).
pub fn dae_residual(src: &Model) -> Result<DaeResidual, ModelError> {
    if !src.pins.is_empty() {
        return Err(unsupported(
            "values fixed at a time point, connections between time points and periodic objects couple time steps and cannot be integrated",
            "shooting.pins",
        ));
    }
    if !src.complementarity.is_empty() {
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
    let differential: Vec<usize> = (0..nv).filter(|&i| is_diff[i]).collect();
    let algebraic: Vec<usize> = (0..nv).filter(|&i| !is_diff[i]).collect();
    let n_eq = src.constraints.values().filter(|c| c.is_equality()).count();
    if n_eq != nv {
        return Err(Diagnostic::new(
            ErrorKind::InvalidModel,
            format!(
                "a model integrated through time needs as many equations as variables: {n_eq} equations, {nv} variables"
            ),
        )
        .into());
    }

    let mut b = ModelBuilder::new();
    for t in &src.tables {
        b.add_table(t.clone());
    }
    let var: Vec<VariableId> = src
        .variables
        .values()
        .map(|v| {
            let x0 = match &v.initial {
                crate::model::Values::Scalar(x) => *x,
                crate::model::Values::Trajectory(xs) => xs.first().copied().unwrap_or(0.0),
            };
            b.variable(v.name.clone(), x0, None, None)
        })
        .collect();
    let mut deriv: Vec<Option<VariableId>> = vec![None; nv];
    for &i in &differential {
        deriv[i] = Some(b.variable(
            format!("$d({})", src.variables.as_slice()[i].name),
            0.0,
            None,
            None,
        ));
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
        n_vars: nv,
        differential,
        algebraic,
        n_params: src.parameters.len(),
        n_equations: n_eq,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::origin;
    use crate::compile::CompiledModel;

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
    fn a_non_square_model_is_rejected() {
        let mut b = ModelBuilder::new();
        let x = b.variable("x", 1.0, None, None);
        let _y = b.variable("y", 1.0, None, None);
        let dx = b.deriv(x);
        let xe = b.var(x);
        b.equal(dx, xe, origin("ode", None));
        let e = dae_residual(&b.finish()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidModel);
    }
}
