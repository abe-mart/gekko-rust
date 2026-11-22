//! Mathematical model IR, schema `ir/0` (see `docs/architecture/model-schema.md`).
//!
//! The IR is GEKKO-independent: it knows nothing about GEKKO names beyond display metadata,
//! APMonitor, or Python. Construct it with [`crate::ModelBuilder`].

use crate::expr::ExprArena;
use crate::ids::{
    ConstantId, EquationId, ExprId, IdVec, IntermediateId, ObjectiveId, ParameterId, VariableId,
};

/// Values attached to a variable or parameter.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Values {
    /// One value (steady state).
    Scalar(f64),
    /// One value per time point (dynamic modes, later phases).
    Trajectory(Vec<f64>),
}

impl Values {
    /// The scalar value, if scalar.
    pub fn scalar(&self) -> Option<f64> {
        match self {
            Values::Scalar(v) => Some(*v),
            Values::Trajectory(_) => None,
        }
    }
}

/// Whether a variable appears differentiated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VariableKind {
    /// No time derivative appears.
    Algebraic,
    /// `dx/dt` appears in some equation.
    Differential,
}

/// A decision or state variable.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Variable {
    /// Display name (frontend-provided).
    pub name: String,
    /// Algebraic or differential.
    pub kind: VariableKind,
    /// Lower bound (`-inf` if none).
    pub lower: f64,
    /// Upper bound (`+inf` if none).
    pub upper: f64,
    /// Initial guess / initial values.
    pub initial: Values,
}

/// Role of a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ParameterRole {
    /// Value supplied by the user; not changed by the solver.
    Fixed,
}

/// A parameter.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameter {
    /// Display name.
    pub name: String,
    /// Role.
    pub role: ParameterRole,
    /// Lower bound (`-inf` if none).
    pub lower: f64,
    /// Upper bound (`+inf` if none).
    pub upper: f64,
    /// Values.
    pub values: Values,
}

/// A named constant (its value is also inlined into expressions).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constant {
    /// Display name.
    pub name: String,
    /// Value.
    pub value: f64,
}

/// A named intermediate: an explicit definition inlined into the graph (ADR-0003).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Intermediate {
    /// Display name.
    pub name: String,
    /// Defining expression.
    pub expr: ExprId,
}

/// Where an IR item came from, for diagnostics.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Origin {
    /// Human-readable label such as `"equation 2"`.
    pub label: String,
    /// Source text, if any.
    pub source: Option<String>,
}

/// A constraint `lower <= expr <= upper` (ADR-0008).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Constraint {
    /// Residual expression (`lhs - rhs` for frontend relations).
    pub expr: ExprId,
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
    /// Provenance.
    pub origin: Origin,
}

impl Constraint {
    /// True for equality constraints.
    pub fn is_equality(&self) -> bool {
        self.lower == self.upper
    }
}

/// Optimization sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Sense {
    /// Minimize.
    Minimize,
    /// Maximize (contributes `-expr` to the total minimization objective).
    Maximize,
}

/// One objective term. Terms are summed (maximize terms negated).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Objective {
    /// Expression.
    pub expr: ExprId,
    /// Sense.
    pub sense: Sense,
    /// Provenance.
    pub origin: Origin,
}

/// The mathematical model.
#[derive(Clone, Debug, Default)]
pub struct Model {
    /// Expression arena shared by all items.
    pub exprs: ExprArena,
    /// Variables.
    pub variables: IdVec<VariableId, Variable>,
    /// Parameters.
    pub parameters: IdVec<ParameterId, Parameter>,
    /// Named constants (metadata; values are inlined).
    pub constants: IdVec<ConstantId, Constant>,
    /// Intermediates (metadata + their expression roots for value reporting).
    pub intermediates: IdVec<IntermediateId, Intermediate>,
    /// Constraints in declaration order.
    pub constraints: IdVec<EquationId, Constraint>,
    /// Objective terms in declaration order.
    pub objectives: IdVec<ObjectiveId, Objective>,
}

impl Model {
    /// Variable initial values as a dense vector (scalars only; `None` if any is a trajectory).
    pub fn initial_point(&self) -> Option<Vec<f64>> {
        self.variables
            .values()
            .map(|v| v.initial.scalar())
            .collect()
    }

    /// Parameter values as a dense vector (scalars only).
    pub fn parameter_point(&self) -> Option<Vec<f64>> {
        self.parameters
            .values()
            .map(|p| p.values.scalar())
            .collect()
    }
}
