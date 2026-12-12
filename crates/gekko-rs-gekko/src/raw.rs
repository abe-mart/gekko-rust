//! `RawModel` (`raw-gekko/0`): a faithful, uninterpreted capture of a GEKKO model
//! (see `docs/architecture/model-schema.md` §1 and ADR-0006).
//!
//! Produced by `python/gekko_rust/model_adapter.py`. Serializable with serde for fixtures and bug
//! reports; the Python binding builds it natively (no JSON in the hot path).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema identifier.
pub const RAW_SCHEMA_VERSION: &str = "raw-gekko/0";

/// GEKKO entity classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntityClass {
    /// `m.Param`
    Param,
    /// `m.FV`
    FV,
    /// `m.MV`
    MV,
    /// `m.Var`
    Var,
    /// `m.SV`
    SV,
    /// `m.CV`
    CV,
}

impl EntityClass {
    /// Parse GEKKO's `type` attribute (`None` → Param/Var depending on container).
    pub fn from_gekko(ty: Option<&str>, is_parameter: bool) -> Option<Self> {
        Some(match (ty, is_parameter) {
            (None, true) => EntityClass::Param,
            (None, false) => EntityClass::Var,
            (Some("FV"), true) => EntityClass::FV,
            (Some("MV"), true) => EntityClass::MV,
            (Some("SV"), false) => EntityClass::SV,
            (Some("CV"), false) => EntityClass::CV,
            _ => return None,
        })
    }
}

/// An entity value as stored in `GK_Value.value`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RawValue {
    /// Scalar.
    Scalar(f64),
    /// List / ndarray.
    Array(Vec<f64>),
    /// A GEKKO expression used as a value (symbolic initialization).
    Symbolic(String),
}

/// `GK_Value.change` state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RawChange {
    /// `False`
    Unchanged,
    /// `True`
    All,
    /// list of indices
    Indices(Vec<usize>),
}

/// An option value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OptionValue {
    /// Integer.
    Int(i64),
    /// Float.
    Float(f64),
    /// String.
    Str(String),
    /// Boolean.
    Bool(bool),
    /// Array of floats.
    Array(Vec<f64>),
}

impl OptionValue {
    /// Numeric view (ints, floats, bools).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            OptionValue::Int(i) => Some(*i as f64),
            OptionValue::Float(f) => Some(*f),
            OptionValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
}

/// A Param/FV/MV/Var/SV/CV.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawEntity {
    /// GEKKO name.
    pub name: String,
    /// Class.
    pub class: EntityClass,
    /// `integer=True` (or `int_` prefix).
    pub integer: bool,
    /// Value.
    pub value: RawValue,
    /// Change flag.
    pub change: RawChange,
    /// `LOWER`
    pub lower: Option<f64>,
    /// `UPPER`
    pub upper: Option<f64>,
    /// Non-`None` input/inout options other than VALUE/LOWER/UPPER.
    pub options: BTreeMap<String, OptionValue>,
}

/// A named constant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawConst {
    /// Name.
    pub name: String,
    /// Value (NaN when `expr` is set).
    pub value: f64,
    /// Symbolic value: GEKKO writes `const.value` as text, which may be an expression of earlier
    /// constants (`c[1].value = c[0] / 2`). Folded to a number during lowering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<String>,
}

/// A named intermediate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawIntermediate {
    /// Name.
    pub name: String,
    /// Defining expression string.
    pub expr: String,
}

/// Where the model came from.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawSource {
    /// `gekko.__version__`
    pub gekko_version: String,
    /// `gekko_rust` adapter version.
    pub adapter_version: String,
    /// `m._model_name`
    pub model_name: String,
}

/// The whole GEKKO model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawModel {
    /// Must equal [`RAW_SCHEMA_VERSION`].
    pub schema_version: String,
    /// Provenance.
    pub source: RawSource,
    /// `GEKKO(remote=...)`
    pub remote: bool,
    /// `m._constants`
    pub constants: Vec<RawConst>,
    /// `m._parameters`
    pub parameters: Vec<RawEntity>,
    /// `m._variables`
    pub variables: Vec<RawEntity>,
    /// `m._intermediates` + `m._inter_equations`
    pub intermediates: Vec<RawIntermediate>,
    /// `EquationObj.value` strings
    pub equations: Vec<String>,
    /// `m._objectives`
    pub objectives: Vec<String>,
    /// `m._connections`
    pub connections: Vec<String>,
    /// `m._objects`
    pub objects: Vec<String>,
    /// `m.time`
    pub time: Option<Vec<f64>>,
    /// `m._raw`
    pub raw_apm: Vec<String>,
    /// `m._compounds`
    pub compounds: Vec<String>,
    /// Global input/inout options.
    pub global_options: BTreeMap<String, OptionValue>,
    /// `m.solver_options` as strings.
    pub solver_options: Vec<String>,
    /// Data files that GEKKO's own object methods wrote to `m._path` and listed in
    /// `m._extra_files` (`state_space`: `<name>.txt`, `<name>.a.txt`, ...), file name → text
    /// (ADR-0009). Absent in captures made before it was added.
    #[serde(default)]
    pub object_files: BTreeMap<String, String>,
    /// IMODE 5 cycling: each measured CV's estimation window from the previous solve of this
    /// model, CV name → [`RawWindow`] (docs/numerical/estimation.md "Cycling"). Kept by the
    /// Python adapter between solves; empty on a first solve.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub measurement_windows: BTreeMap<String, RawWindow>,
    /// IMODE 6 cycling with TR_INIT = 1: where each CV's reference trajectories `[SP, SPHI,
    /// SPLO]` start on this solve, carried from the previous solve of this model (A-28). Kept by
    /// the Python adapter between solves; empty on a first solve and after a cold start.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reference_starts: BTreeMap<String, [f64; 3]>,
    /// APMonitor's default SP, SPHI and SPLO of each CV: the value its model file declared on
    /// the model's first solve (a scalar VALUE; 1 when VALUE was an array), kept by the Python
    /// adapter between solves (A-45). A CV missing here takes it from its current VALUE.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cv_set_points: BTreeMap<String, f64>,
    /// `m.cspline` builds the natural cubic spline instead of APMonitor's (A-29), when the user
    /// asked for it with `gekko_rust.set_cspline(m, "natural")`. False when absent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub natural_cspline: bool,
}

/// The IMODE 5 state APMonitor keeps for one measured CV between solves (A-26, A-27): one entry
/// per collocation node in time order (`t_0`, then each interval's interior nodes and end point),
/// NaN where there is none. Written by the adapter from the previous Rust solve.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RawWindow {
    /// The measurements that solve used.
    pub measurements: Vec<f64>,
    /// The prior model values that solve used.
    pub prior: Vec<f64>,
    /// The CV's solution at every node.
    pub solution: Vec<f64>,
}
