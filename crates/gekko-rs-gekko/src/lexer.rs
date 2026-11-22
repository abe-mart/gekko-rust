//! Lexer for GEKKO 1.3.3 expression strings (contracts §2.2, grammar in
//! `docs/architecture/expression-grammar.md`).

use gekko_rs_core::diag::{Diagnostic, ErrorKind};

/// Token kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    /// Numeric literal (including `inf`, `nan` spellings produced by Python's `str()`).
    Num(f64),
    /// Identifier (entity name or function name).
    Ident(String),
    /// `$name`: time derivative of an entity.
    Deriv(String),
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `+ - * / ^`
    Op(char),
    /// `=`, `<`, `<=`, `>`, `>=`
    Rel(Rel),
}

/// Relational operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rel {
    /// `=` (GEKKO equality is a single `=`)
    Eq,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

/// A token with its byte span in the source.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    /// Kind.
    pub tok: Tok,
    /// `[start, end)` byte offsets.
    pub span: (usize, usize),
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c.is_alphabetic()
}

fn is_ident_continue(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

/// Tokenize `src`. Whitespace is skipped.
pub fn tokenize(src: &str) -> Result<Vec<Token>, Diagnostic> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = src.char_indices().collect();
    let end_of = |k: usize| chars.get(k).map(|(i, _)| *i).unwrap_or(src.len());
    let mut k = 0;
    while k < chars.len() {
        let (start, c) = chars[k];
        if c.is_whitespace() {
            k += 1;
            continue;
        }
        let single = |t: Tok| Token {
            tok: t,
            span: (start, start + c.len_utf8()),
        };
        match c {
            '(' => {
                out.push(single(Tok::LParen));
                k += 1;
            }
            ')' => {
                out.push(single(Tok::RParen));
                k += 1;
            }
            '+' | '-' | '*' | '/' | '^' => {
                out.push(single(Tok::Op(c)));
                k += 1;
            }
            '=' => {
                // Accept `==` defensively? No: GEKKO never emits it; reject to stay strict.
                if chars.get(k + 1).map(|p| p.1) == Some('=') {
                    return Err(err(
                        "'==' is not GEKKO syntax (equality is a single '=')",
                        src,
                        (start, start + 2),
                    ));
                }
                out.push(single(Tok::Rel(Rel::Eq)));
                k += 1;
            }
            '<' | '>' => {
                let eq = chars.get(k + 1).map(|p| p.1) == Some('=');
                let rel = match (c, eq) {
                    ('<', false) => Rel::Lt,
                    ('<', true) => Rel::Le,
                    ('>', false) => Rel::Gt,
                    _ => Rel::Ge,
                };
                let len = if eq { 2 } else { 1 };
                out.push(Token {
                    tok: Tok::Rel(rel),
                    span: (start, start + len),
                });
                k += len;
            }
            '$' => {
                let mut j = k + 1;
                if j >= chars.len() || !is_ident_start(chars[j].1) {
                    return Err(err(
                        "'$' must be followed by a variable name",
                        src,
                        (start, start + 1),
                    ));
                }
                while j < chars.len() && is_ident_continue(chars[j].1) {
                    j += 1;
                }
                let name = src[chars[k + 1].0..end_of(j)].to_string();
                out.push(Token {
                    tok: Tok::Deriv(name),
                    span: (start, end_of(j)),
                });
                k = j;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut j = k;
                while j < chars.len() && (chars[j].1.is_ascii_digit() || chars[j].1 == '.') {
                    j += 1;
                }
                // exponent: e[+-]?digits (only if digits follow)
                if j < chars.len() && (chars[j].1 == 'e' || chars[j].1 == 'E') {
                    let mut t = j + 1;
                    if t < chars.len() && (chars[t].1 == '+' || chars[t].1 == '-') {
                        t += 1;
                    }
                    if t < chars.len() && chars[t].1.is_ascii_digit() {
                        while t < chars.len() && chars[t].1.is_ascii_digit() {
                            t += 1;
                        }
                        j = t;
                    }
                }
                let text = &src[start..end_of(j)];
                if j < chars.len() && is_ident_continue(chars[j].1) {
                    return Err(err(
                        format!("malformed number '{text}{}'", chars[j].1),
                        src,
                        (start, end_of(j + 1)),
                    ));
                }
                let v: f64 = text.parse().map_err(|_| {
                    err(
                        format!("malformed number '{text}'"),
                        src,
                        (start, end_of(j)),
                    )
                })?;
                out.push(Token {
                    tok: Tok::Num(v),
                    span: (start, end_of(j)),
                });
                k = j;
            }
            c if is_ident_start(c) => {
                let mut j = k;
                while j < chars.len() && is_ident_continue(chars[j].1) {
                    j += 1;
                }
                let name = &src[start..end_of(j)];
                let tok = match name {
                    "inf" | "Infinity" => Tok::Num(f64::INFINITY),
                    "nan" | "NaN" => Tok::Num(f64::NAN),
                    _ => Tok::Ident(name.to_string()),
                };
                out.push(Token {
                    tok,
                    span: (start, end_of(j)),
                });
                k = j;
            }
            other => {
                return Err(err(
                    format!("unexpected character '{other}'"),
                    src,
                    (start, start + other.len_utf8()),
                ));
            }
        }
    }
    Ok(out)
}

fn err(msg: impl Into<String>, src: &str, span: (usize, usize)) -> Diagnostic {
    Diagnostic::new(ErrorKind::ParseError, msg).at(src, Some(span))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(s: &str) -> Vec<Tok> {
        tokenize(s).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn numbers_as_python_prints_them() {
        assert_eq!(kinds("1e-06"), vec![Tok::Num(1e-6)]);
        assert_eq!(kinds("1e+20"), vec![Tok::Num(1e20)]);
        assert_eq!(kinds("2.5"), vec![Tok::Num(2.5)]);
        assert_eq!(kinds("inf"), vec![Tok::Num(f64::INFINITY)]);
        assert!(matches!(kinds("nan")[0], Tok::Num(v) if v.is_nan()));
    }

    #[test]
    fn sign_runs_and_relations() {
        assert_eq!(
            kinds("(x--2)>=y"),
            vec![
                Tok::LParen,
                Tok::Ident("x".into()),
                Tok::Op('-'),
                Tok::Op('-'),
                Tok::Num(2.0),
                Tok::RParen,
                Tok::Rel(Rel::Ge),
                Tok::Ident("y".into())
            ]
        );
    }

    #[test]
    fn derivative_and_unicode_names() {
        assert_eq!(kinds("$v1"), vec![Tok::Deriv("v1".into())]);
        assert_eq!(kinds("température"), vec![Tok::Ident("température".into())]);
    }

    #[test]
    fn rejects_garbage() {
        assert!(tokenize("x == 2").is_err());
        assert!(tokenize("x ; y").is_err());
        assert!(tokenize("1.2.3").is_err());
        assert!(tokenize("2x").is_err());
        assert!(tokenize("$ ").is_err());
    }
}
