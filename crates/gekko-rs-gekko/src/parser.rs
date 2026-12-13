//! Iterative operator-precedence (shunting-yard) parser for GEKKO expression strings.
//!
//! Grammar (authoritative version: `docs/architecture/expression-grammar.md`):
//!
//! ```text
//! equation  := expr REL expr                    REL := '=' | '<' | '<=' | '>' | '>='
//! objective := ('minimize' | 'maximize') expr
//! expr      := prefix* operand (BINOP prefix* operand)*
//! operand   := NUMBER | NAME | '$' NAME | FUNC '(' expr ')' | '(' expr ')'
//! prefix    := '+' | '-'
//! ```
//!
//! Precedence (high → low): `^` (right-assoc) > unary `+ -` > `* /` > `+ -` (left-assoc).
//! So `-x^2 = -(x^2)` and `2^-x = 2^(-x)`, matching Python and conventional math.
//!
//! The parser never recurses on input structure, so deeply nested GEKKO strings (e.g. long
//! left-nested sums) cannot overflow the stack. Output is an [`Ast`] arena in which children
//! always precede parents.

use crate::lexer::{tokenize, Rel, Tok, Token};
use gekko_rs_core::diag::{Diagnostic, ErrorKind};
use gekko_rs_core::expr::{format_const, BinaryOp, Func};

/// AST node kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum AstKind {
    /// Number.
    Num(f64),
    /// Name reference.
    Name(String),
    /// `$name`
    Deriv(String),
    /// Negation (unary `+` is dropped at parse time).
    Neg(usize),
    /// Binary operation.
    Binary(BinaryOp, usize, usize),
    /// Function call.
    Call(Func, usize),
}

/// AST node with source span.
#[derive(Clone, Debug, PartialEq)]
pub struct AstNode {
    /// Kind.
    pub kind: AstKind,
    /// Byte span in the source.
    pub span: (usize, usize),
}

/// AST arena (children precede parents).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ast {
    /// Nodes.
    pub nodes: Vec<AstNode>,
}

impl Ast {
    fn push(&mut self, kind: AstKind, span: (usize, usize)) -> usize {
        self.nodes.push(AstNode { kind, span });
        self.nodes.len() - 1
    }

    /// Fully parenthesized text of the sub-tree at `root` (iterative).
    pub fn print(&self, root: usize) -> String {
        let mut s: Vec<String> = Vec::with_capacity(root + 1);
        for n in &self.nodes[..=root] {
            let t = match &n.kind {
                AstKind::Num(v) => format_const(*v),
                AstKind::Name(x) => x.clone(),
                AstKind::Deriv(x) => format!("${x}"),
                AstKind::Neg(a) => format!("(-{})", s[*a]),
                AstKind::Binary(op, a, b) => format!("({}{}{})", s[*a], op.symbol(), s[*b]),
                AstKind::Call(f, a) => format!("{}({})", f.name(), s[*a]),
            };
            s.push(t);
        }
        s.pop().unwrap_or_default()
    }
}

/// A parsed relation `lhs REL rhs`.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedEquation {
    /// AST arena.
    pub ast: Ast,
    /// Left root.
    pub lhs: usize,
    /// Relation.
    pub rel: Rel,
    /// Right root.
    pub rhs: usize,
}

#[derive(Clone, Copy, Debug)]
enum StackItem {
    Bin(BinaryOp, usize),
    Neg(usize),
    Pos,
    Paren(usize),
    Func(Func, usize),
}

fn prec(item: &StackItem) -> u8 {
    match item {
        StackItem::Bin(BinaryOp::Add | BinaryOp::Sub, _) => 1,
        StackItem::Bin(BinaryOp::Mul | BinaryOp::Div, _) => 2,
        StackItem::Neg(_) | StackItem::Pos => 3,
        StackItem::Bin(BinaryOp::Pow, _) => 4,
        StackItem::Paren(_) | StackItem::Func(..) => 0,
    }
}

struct Parser<'a> {
    src: &'a str,
    toks: Vec<Token>,
    pos: usize,
    ast: Ast,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: impl Into<String>, span: (usize, usize)) -> Diagnostic {
        Diagnostic::new(ErrorKind::ParseError, msg).at(self.src, Some(span))
    }

    fn eof_span(&self) -> (usize, usize) {
        (self.src.len(), self.src.len())
    }

    fn apply(&mut self, item: StackItem, out: &mut Vec<usize>) -> Result<(), Diagnostic> {
        match item {
            StackItem::Pos => Ok(()),
            StackItem::Neg(start) => {
                let a = out
                    .pop()
                    .ok_or_else(|| self.err("missing operand for '-'", (start, start + 1)))?;
                let end = self.ast.nodes[a].span.1;
                let id = self.ast.push(AstKind::Neg(a), (start, end));
                out.push(id);
                Ok(())
            }
            StackItem::Bin(op, at) => {
                let b = out.pop();
                let a = out.pop();
                let (Some(a), Some(b)) = (a, b) else {
                    return Err(self.err(
                        format!("missing operand for '{}'", op.symbol()),
                        (at, at + 1),
                    ));
                };
                let span = (self.ast.nodes[a].span.0, self.ast.nodes[b].span.1);
                let id = self.ast.push(AstKind::Binary(op, a, b), span);
                out.push(id);
                Ok(())
            }
            StackItem::Paren(at) | StackItem::Func(_, at) => {
                Err(self.err("unclosed '('", (at, at + 1)))
            }
        }
    }

    /// Parse one expression, stopping at a relational operator or end of input.
    fn expr(&mut self) -> Result<usize, Diagnostic> {
        let mut out: Vec<usize> = Vec::new();
        let mut ops: Vec<StackItem> = Vec::new();
        let mut expect_operand = true;
        while let Some(t) = self.toks.get(self.pos).cloned() {
            if expect_operand {
                match t.tok {
                    Tok::Num(v) => {
                        out.push(self.ast.push(AstKind::Num(v), t.span));
                        expect_operand = false;
                    }
                    Tok::Deriv(name) => {
                        out.push(self.ast.push(AstKind::Deriv(name), t.span));
                        expect_operand = false;
                    }
                    Tok::Ident(name) => {
                        let next_is_paren = matches!(
                            self.toks.get(self.pos + 1).map(|t| &t.tok),
                            Some(Tok::LParen)
                        );
                        if next_is_paren {
                            let f = Func::from_name(&name).ok_or_else(|| {
                                Diagnostic::new(
                                    ErrorKind::UnsupportedFeature,
                                    format!("unknown or unsupported function '{name}'"),
                                )
                                .at(self.src, Some(t.span))
                                .feature("fn.unknown")
                            })?;
                            ops.push(StackItem::Func(f, t.span.0));
                            self.pos += 1; // consume '(' as part of the call
                        } else {
                            out.push(self.ast.push(AstKind::Name(name), t.span));
                            expect_operand = false;
                        }
                    }
                    Tok::LParen => ops.push(StackItem::Paren(t.span.0)),
                    Tok::Op('-') => ops.push(StackItem::Neg(t.span.0)),
                    Tok::Op('+') => ops.push(StackItem::Pos),
                    _ => return Err(self.err("expected a number, name, function or '('", t.span)),
                }
                self.pos += 1;
            } else {
                match t.tok {
                    Tok::Op(c) => {
                        let op = match c {
                            '+' => BinaryOp::Add,
                            '-' => BinaryOp::Sub,
                            '*' => BinaryOp::Mul,
                            '/' => BinaryOp::Div,
                            _ => BinaryOp::Pow,
                        };
                        let incoming = StackItem::Bin(op, t.span.0);
                        let p_in = prec(&incoming);
                        let right_assoc = op == BinaryOp::Pow;
                        while let Some(top) = ops.last().copied() {
                            let p_top = prec(&top);
                            if p_top == 0 {
                                break;
                            }
                            if p_top > p_in || (p_top == p_in && !right_assoc) {
                                ops.pop();
                                self.apply(top, &mut out)?;
                            } else {
                                break;
                            }
                        }
                        ops.push(incoming);
                        expect_operand = true;
                        self.pos += 1;
                    }
                    Tok::RParen => {
                        loop {
                            match ops.pop() {
                                None => return Err(self.err("unmatched ')'", t.span)),
                                Some(StackItem::Paren(_)) => break,
                                Some(StackItem::Func(f, start)) => {
                                    let a = out
                                        .pop()
                                        .ok_or_else(|| self.err("empty function call", t.span))?;
                                    let id = self.ast.push(AstKind::Call(f, a), (start, t.span.1));
                                    out.push(id);
                                    break;
                                }
                                Some(item) => self.apply(item, &mut out)?,
                            }
                        }
                        self.pos += 1;
                    }
                    Tok::Rel(_) => break,
                    _ => return Err(self.err("expected an operator or ')'", t.span)),
                }
            }
        }
        if expect_operand {
            let span = self
                .toks
                .get(self.pos)
                .map(|t| t.span)
                .unwrap_or_else(|| self.eof_span());
            return Err(self.err("unexpected end of expression", span));
        }
        while let Some(item) = ops.pop() {
            self.apply(item, &mut out)?;
        }
        match out.as_slice() {
            [root] => Ok(*root),
            _ => Err(self.err("malformed expression", self.eof_span())),
        }
    }
}

fn new_parser(src: &str) -> Result<Parser<'_>, Diagnostic> {
    Ok(Parser {
        src,
        toks: tokenize(src)?,
        pos: 0,
        ast: Ast::default(),
    })
}

/// Parse a bare expression (e.g. an intermediate definition).
pub fn parse_expression(src: &str) -> Result<(Ast, usize), Diagnostic> {
    let mut p = new_parser(src)?;
    let root = p.expr()?;
    if let Some(t) = p.toks.get(p.pos) {
        return Err(p.err("unexpected relational operator in expression", t.span));
    }
    Ok((p.ast, root))
}

/// Parse an equation/inequality with exactly one top-level relational operator.
pub fn parse_equation(src: &str) -> Result<ParsedEquation, Diagnostic> {
    let mut p = new_parser(src)?;
    let lhs = p.expr()?;
    let rel = match p.toks.get(p.pos) {
        Some(Token {
            tok: Tok::Rel(r), ..
        }) => *r,
        _ => {
            return Err(p.err(
                "equation has no relational operator (=, <, <=, >, >=)",
                p.eof_span(),
            ))
        }
    };
    p.pos += 1;
    let rhs = p.expr()?;
    if let Some(t) = p.toks.get(p.pos) {
        return Err(p.err("more than one relational operator in equation", t.span));
    }
    Ok(ParsedEquation {
        ast: p.ast,
        lhs,
        rel,
        rhs,
    })
}

/// Objective sense from GEKKO's `minimize ` / `maximize ` prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjSense {
    /// `minimize`
    Minimize,
    /// `maximize`
    Maximize,
}

/// Parse a GEKKO objective string `"minimize <expr>"` / `"maximize <expr>"`.
/// Returns the sense, the AST, its root, and the byte offset of the expression in `src`.
pub fn parse_objective(src: &str) -> Result<(ObjSense, Ast, usize, usize), Diagnostic> {
    let (sense, rest, off) = if let Some(r) = src.strip_prefix("minimize ") {
        (ObjSense::Minimize, r, 9)
    } else if let Some(r) = src.strip_prefix("maximize ") {
        (ObjSense::Maximize, r, 9)
    } else {
        return Err(Diagnostic::new(
            ErrorKind::ParseError,
            "objective must start with 'minimize ' or 'maximize '",
        )
        .at(src, Some((0, src.len().min(8)))));
    };
    let (ast, root) = parse_expression(rest).map_err(|mut d| {
        d.source = Some(src.to_string());
        d.span = d.span.map(|(a, b)| (a + off, b + off));
        d
    })?;
    Ok((sense, ast, root, off))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> String {
        let (a, r) = parse_expression(s).unwrap();
        a.print(r)
    }

    #[test]
    fn precedence_and_associativity() {
        assert_eq!(p("1+2*3"), "(1.0+(2.0*3.0))");
        assert_eq!(p("1-2-3"), "((1.0-2.0)-3.0)");
        assert_eq!(p("2^3^2"), "(2.0^(3.0^2.0))");
        assert_eq!(p("-x^2"), "(-(x^2.0))");
        assert_eq!(p("2^-x"), "(2.0^(-x))");
        assert_eq!(p("a/b*c"), "((a/b)*c)");
        assert_eq!(p("0.5*log((1+z)/(1-z))"), "(0.5*log(((1.0+z)/(1.0-z))))");
    }

    #[test]
    fn sign_runs() {
        assert_eq!(p("(x--2)"), "(x-(-2.0))");
        assert_eq!(p("(x+-2)"), "(x+(-2.0))");
        assert_eq!(p("-(-x)"), "(-(-x))");
        assert_eq!(p("+x"), "x");
        assert_eq!(p("x*-y"), "(x*(-y))");
    }

    #[test]
    fn gekko_strings_from_probe() {
        let e = parse_equation("(((v1)^(2))+v2)=7").unwrap();
        assert_eq!(e.rel, Rel::Eq);
        assert_eq!(e.ast.print(e.lhs), "((v1^2.0)+v2)");
        let e = parse_equation("(x--2)>=((v2)*(1e-06))").unwrap();
        assert_eq!(e.rel, Rel::Ge);
        let (s, a, r, _) = parse_objective(
            "minimize ((((sigmd(x)+log(v2+sqrt((v2)^2-1)))+abs(x))+(2^x))-((x)/(3)))",
        )
        .unwrap();
        assert_eq!(s, ObjSense::Minimize);
        assert!(a.print(r).contains("sigmd(x)"));
        let e = parse_equation("$v1=((((-p1))*(v1))+p2)").unwrap();
        assert!(matches!(e.ast.nodes[e.lhs].kind, AstKind::Deriv(_)));
    }

    #[test]
    fn errors_have_spans() {
        for bad in [
            "(x+", "x+)", "x y", "()", "x=", "=x", "x=1=2", "foo(x)=1", "x<y<z", "", "sin x",
        ] {
            let r = parse_equation(bad);
            assert!(r.is_err(), "{bad:?} should fail");
        }
        let d = parse_equation("(x+1))=2").unwrap_err();
        assert_eq!(d.span, Some((5, 6)));
        let d = parse_equation("system(1)=0").unwrap_err();
        assert_eq!(d.kind, ErrorKind::UnsupportedFeature);
    }

    #[test]
    fn very_deep_nesting_does_not_overflow() {
        let n = 50_000;
        let mut s = "(".repeat(n);
        s.push('x');
        for _ in 0..n {
            s.push_str("+1)");
        }
        let (a, r) = parse_expression(&s).unwrap();
        assert_eq!(a.nodes.len(), 2 * n + 1);
        let _ = r;
    }

    #[test]
    fn print_round_trip() {
        for s in [
            "((v1)^(2))+v2",
            "0.5*log((1+z)/(1-z))",
            "-x^2*3-(-y)/2^-z",
            "exp(-(x*1e-06))",
        ] {
            let (a, r) = parse_expression(s).unwrap();
            let once = a.print(r);
            let (b, r2) = parse_expression(&once).unwrap();
            assert_eq!(b.print(r2), once);
        }
    }

    #[test]
    fn objective_needs_a_sense_prefix() {
        let d = parse_objective("x+1").unwrap_err();
        assert_eq!(d.kind, ErrorKind::ParseError);
        assert!(d
            .message
            .contains("objective must start with 'minimize ' or 'maximize '"));
        assert_eq!(d.source.as_deref(), Some("x+1"));
        assert_eq!(d.span, Some((0, 3)));
        // the span is capped at the length of the prefix being looked for
        let d = parse_objective("optimize something").unwrap_err();
        assert_eq!(d.span, Some((0, 8)));
    }

    #[test]
    fn objective_errors_are_reported_against_the_whole_string() {
        let inner = parse_expression("(x+").unwrap_err();
        let d = parse_objective("maximize (x+").unwrap_err();
        assert_eq!(d.kind, ErrorKind::ParseError);
        assert_eq!(d.source.as_deref(), Some("maximize (x+"));
        // spans of the expression are shifted by the 9 bytes of "maximize "
        let (a, b) = inner.span.expect("the expression error has a span");
        assert_eq!(d.span, Some((a + 9, b + 9)));
        let (s, ast, root, off) = parse_objective("maximize x+1").unwrap();
        assert_eq!((s, off), (ObjSense::Maximize, 9));
        assert_eq!(ast.print(root), "(x+1.0)");
    }
}
