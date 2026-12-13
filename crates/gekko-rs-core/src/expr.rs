//! Arena-allocated, hash-consed expression graph (spec §5.1).
//!
//! Invariant: every child [`ExprId`] is strictly smaller than its parent's, because nodes can only
//! reference nodes that already exist. Arena order is therefore a valid topological order, which
//! lets every pass run iteratively (no recursion, so very deep GEKKO expressions cannot overflow
//! the stack).

use crate::ids::{ExprId, ParameterId, VariableId};
use crate::table::TableId;
use std::collections::HashMap;

/// Unary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnaryOp {
    /// Negation `-a`.
    Neg,
}

/// Binary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BinaryOp {
    /// `a + b`
    Add,
    /// `a - b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b`
    Div,
    /// `a ^ b`
    Pow,
}

impl BinaryOp {
    /// Operator symbol.
    pub fn symbol(self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::Div => "/",
            BinaryOp::Pow => "^",
        }
    }
}

/// Elementary functions. The set is closed; anything else is rejected by the frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Func {
    /// `|x|` (not differentiable at 0)
    Abs,
    /// `e^x`
    Exp,
    /// natural log, domain `x > 0`
    Log,
    /// base-10 log, domain `x > 0`
    Log10,
    /// square root, domain `x >= 0`
    Sqrt,
    /// sine
    Sin,
    /// cosine
    Cos,
    /// tangent
    Tan,
    /// arcsine, domain `[-1, 1]`
    Asin,
    /// arccosine, domain `[-1, 1]`
    Acos,
    /// arctangent
    Atan,
    /// hyperbolic sine
    Sinh,
    /// hyperbolic cosine
    Cosh,
    /// hyperbolic tangent
    Tanh,
    /// error function
    Erf,
    /// complementary error function
    Erfc,
    /// logistic sigmoid `1 / (1 + e^-x)` (GEKKO `sigmd`, assumption A-8)
    Sigmoid,
}

impl Func {
    /// All functions, for tables and tests.
    pub const ALL: [Func; 17] = [
        Func::Abs,
        Func::Exp,
        Func::Log,
        Func::Log10,
        Func::Sqrt,
        Func::Sin,
        Func::Cos,
        Func::Tan,
        Func::Asin,
        Func::Acos,
        Func::Atan,
        Func::Sinh,
        Func::Cosh,
        Func::Tanh,
        Func::Erf,
        Func::Erfc,
        Func::Sigmoid,
    ];

    /// Canonical lowercase name (matches GEKKO's emitted text; sigmoid is `sigmd`).
    pub fn name(self) -> &'static str {
        match self {
            Func::Abs => "abs",
            Func::Exp => "exp",
            Func::Log => "log",
            Func::Log10 => "log10",
            Func::Sqrt => "sqrt",
            Func::Sin => "sin",
            Func::Cos => "cos",
            Func::Tan => "tan",
            Func::Asin => "asin",
            Func::Acos => "acos",
            Func::Atan => "atan",
            Func::Sinh => "sinh",
            Func::Cosh => "cosh",
            Func::Tanh => "tanh",
            Func::Erf => "erf",
            Func::Erfc => "erfc",
            Func::Sigmoid => "sigmd",
        }
    }

    /// Look up by name.
    pub fn from_name(name: &str) -> Option<Func> {
        Func::ALL.iter().copied().find(|f| f.name() == name)
    }
}

/// An expression node.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Node {
    /// Numeric constant.
    Const(f64),
    /// Variable reference.
    Var(VariableId),
    /// Parameter reference.
    Param(ParameterId),
    /// Unary operation.
    Unary(UnaryOp, ExprId),
    /// Binary operation.
    Binary(BinaryOp, ExprId, ExprId),
    /// Function call.
    Call(Func, ExprId),
    /// Time derivative of a variable (only valid after dynamic transcription, Phase 5).
    Deriv(VariableId),
    /// One-argument data-defined function [`crate::Model::tables`]`[t](a)` (ADR-0015).
    Table1(TableId, ExprId),
    /// Two-argument data-defined function [`crate::Model::tables`]`[t](a, b)` (ADR-0015).
    Table2(TableId, ExprId, ExprId),
}

impl Node {
    /// Child expressions, in operand order.
    pub fn children(self) -> [Option<ExprId>; 2] {
        match self {
            Node::Const(_) | Node::Var(_) | Node::Param(_) | Node::Deriv(_) => [None, None],
            Node::Unary(_, a) | Node::Call(_, a) | Node::Table1(_, a) => [Some(a), None],
            Node::Binary(_, a, b) | Node::Table2(_, a, b) => [Some(a), Some(b)],
        }
    }
}

/// Hashable key for hash-consing (constants compared by bit pattern).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Const(u64),
    Var(VariableId),
    Param(ParameterId),
    Unary(UnaryOp, ExprId),
    Binary(BinaryOp, ExprId, ExprId),
    Call(Func, ExprId),
    Deriv(VariableId),
    Table1(TableId, ExprId),
    Table2(TableId, ExprId, ExprId),
}

impl From<Node> for Key {
    fn from(n: Node) -> Key {
        match n {
            Node::Const(c) => Key::Const(c.to_bits()),
            Node::Var(v) => Key::Var(v),
            Node::Param(p) => Key::Param(p),
            Node::Unary(o, a) => Key::Unary(o, a),
            Node::Binary(o, a, b) => Key::Binary(o, a, b),
            Node::Call(f, a) => Key::Call(f, a),
            Node::Deriv(v) => Key::Deriv(v),
            Node::Table1(t, a) => Key::Table1(t, a),
            Node::Table2(t, a, b) => Key::Table2(t, a, b),
        }
    }
}

/// Arena of expression nodes with structural sharing.
#[derive(Clone, Debug, Default)]
pub struct ExprArena {
    nodes: Vec<Node>,
    index: HashMap<Key, ExprId>,
}

impl ExprArena {
    /// Empty arena.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a node, returning the existing ID if an identical node exists.
    ///
    /// # Panics
    /// If a child ID does not refer to an existing node (programming error).
    pub fn intern(&mut self, node: Node) -> ExprId {
        let n = self.nodes.len() as u32;
        let check = |c: ExprId| assert!(c.0 < n, "child {c:?} does not exist");
        for c in node.children().into_iter().flatten() {
            check(c);
        }
        let key = Key::from(node);
        if let Some(&id) = self.index.get(&key) {
            return id;
        }
        let id = ExprId(n);
        self.nodes.push(node);
        self.index.insert(key, id);
        id
    }

    /// Node by ID.
    pub fn node(&self, id: ExprId) -> Node {
        self.nodes[id.index()]
    }

    /// Number of distinct nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// All nodes in topological (= arena) order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Mark every node reachable from `roots` (iterative; children precede parents).
    pub fn reachable(&self, roots: &[ExprId]) -> Vec<bool> {
        let mut mark = vec![false; self.nodes.len()];
        for r in roots {
            mark[r.index()] = true;
        }
        for i in (0..self.nodes.len()).rev() {
            if !mark[i] {
                continue;
            }
            for c in self.nodes[i].children().into_iter().flatten() {
                mark[c.index()] = true;
            }
        }
        mark
    }

    /// Fully parenthesized text of `root`, using `names` for leaves. Iterative.
    pub fn to_text(
        &self,
        root: ExprId,
        var_name: &dyn Fn(VariableId) -> String,
        par_name: &dyn Fn(ParameterId) -> String,
    ) -> String {
        let mark = self.reachable(&[root]);
        let mut text: Vec<Option<String>> = vec![None; root.index() + 1];
        for i in 0..=root.index() {
            if !mark[i] {
                continue;
            }
            let get = |t: &Vec<Option<String>>, c: ExprId| t[c.index()].clone().unwrap_or_default();
            let s = match self.nodes[i] {
                Node::Const(c) => format_const(c),
                Node::Var(v) => var_name(v),
                Node::Param(p) => par_name(p),
                Node::Deriv(v) => format!("${}", var_name(v)),
                Node::Unary(UnaryOp::Neg, a) => format!("(-{})", get(&text, a)),
                Node::Binary(op, a, b) => {
                    format!("({}{}{})", get(&text, a), op.symbol(), get(&text, b))
                }
                Node::Call(f, a) => format!("{}({})", f.name(), get(&text, a)),
                Node::Table1(t, a) => format!("table{}({})", t.0, get(&text, a)),
                Node::Table2(t, a, b) => {
                    format!("table{}({},{})", t.0, get(&text, a), get(&text, b))
                }
            };
            text[i] = Some(s);
        }
        text[root.index()].take().unwrap_or_default()
    }
}

/// Format a constant so that it re-parses to the same value.
pub fn format_const(c: f64) -> String {
    if c.is_nan() {
        "nan".into()
    } else if c.is_infinite() {
        if c > 0.0 {
            "inf".into()
        } else {
            "(-inf)".into()
        }
    } else if c < 0.0 || (c == 0.0 && c.is_sign_negative()) {
        format!("(-{:?})", -c)
    } else {
        format!("{c:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_consing_shares_identical_nodes() {
        let mut a = ExprArena::new();
        let x = a.intern(Node::Var(VariableId(0)));
        let two = a.intern(Node::Const(2.0));
        let p1 = a.intern(Node::Binary(BinaryOp::Pow, x, two));
        let p2 = a.intern(Node::Binary(BinaryOp::Pow, x, two));
        assert_eq!(p1, p2);
        assert_eq!(a.len(), 3);
        // -0.0 and 0.0 are distinct constants (bitwise), NaN is interned consistently.
        assert_ne!(a.intern(Node::Const(0.0)), a.intern(Node::Const(-0.0)));
        assert_eq!(
            a.intern(Node::Const(f64::NAN)),
            a.intern(Node::Const(f64::NAN))
        );
    }

    #[test]
    fn deep_chain_is_handled_iteratively() {
        let mut a = ExprArena::new();
        let x = a.intern(Node::Var(VariableId(0)));
        let mut acc = x;
        for i in 0..200_000 {
            let c = a.intern(Node::Const(i as f64));
            acc = a.intern(Node::Binary(BinaryOp::Add, acc, c));
        }
        let mark = a.reachable(&[acc]);
        assert!(mark.iter().all(|m| *m));
    }

    #[test]
    fn func_names_round_trip() {
        for f in Func::ALL {
            assert_eq!(Func::from_name(f.name()), Some(f));
        }
        assert_eq!(Func::from_name("system"), None);
    }

    #[test]
    fn is_empty_tracks_interned_nodes() {
        let mut a = ExprArena::default();
        assert!(a.is_empty());
        a.intern(Node::Const(1.0));
        assert!(!a.is_empty());
    }

    #[test]
    fn to_text_is_fully_parenthesised_with_leaf_names() {
        let mut a = ExprArena::new();
        let x = a.intern(Node::Var(VariableId(0)));
        let p = a.intern(Node::Param(ParameterId(0)));
        let dx = a.intern(Node::Deriv(VariableId(0)));
        let n = a.intern(Node::Unary(UnaryOp::Neg, x));
        let s = a.intern(Node::Binary(BinaryOp::Add, n, p));
        let c = a.intern(Node::Call(Func::Exp, s));
        let r = a.intern(Node::Binary(BinaryOp::Div, c, dx));
        let two = a.intern(Node::Const(2.0));
        let q = a.intern(Node::Binary(BinaryOp::Pow, r, two));
        let t1 = a.intern(Node::Table1(TableId(0), x));
        let t2 = a.intern(Node::Table2(TableId(1), x, p));
        let vn = |_v: VariableId| "x".to_string();
        let pn = |_p: ParameterId| "p".to_string();
        assert_eq!(a.to_text(q, &vn, &pn), "((exp(((-x)+p))/$x)^2.0)");
        assert_eq!(a.to_text(t1, &vn, &pn), "table0(x)");
        assert_eq!(a.to_text(t2, &vn, &pn), "table1(x,p)");
    }

    #[test]
    fn format_const_spells_special_values_so_they_reparse() {
        assert_eq!(format_const(f64::NAN), "nan");
        assert_eq!(format_const(f64::INFINITY), "inf");
        assert_eq!(format_const(f64::NEG_INFINITY), "(-inf)");
        assert_eq!(format_const(-2.5), "(-2.5)");
        assert_eq!(format_const(-0.0), "(-0.0)");
        assert_eq!(format_const(2.0), "2.0");
    }
}
