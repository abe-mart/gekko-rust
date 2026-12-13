//! Structured diagnostics (spec §18).
//!
//! Invalid inputs are returned as `Err(ModelError)`. Solver outcomes (later phases) are
//! termination states inside a report, not errors.

use std::fmt;

/// Error categories (spec §18). Only the categories used so far are present; more are added
/// as phases land, never repurposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ErrorKind {
    /// Malformed expression text.
    ParseError,
    /// A name that does not refer to any model entity.
    UnknownName,
    /// The same name is used by two entities.
    DuplicateName,
    /// A feature outside the supported scope (see the compatibility manifest).
    UnsupportedFeature,
    /// Structurally invalid model (e.g. wrong array length).
    InvalidModel,
    /// Input vector of the wrong size.
    DimensionMismatch,
    /// A function evaluated outside its domain or produced a non-finite value.
    DomainEvaluationError,
    /// A defect in GEKKO-RS itself.
    InternalError,
}

impl ErrorKind {
    /// Stable name, used as the Python exception discriminator.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::ParseError => "ParseError",
            ErrorKind::UnknownName => "UnknownName",
            ErrorKind::DuplicateName => "DuplicateName",
            ErrorKind::UnsupportedFeature => "UnsupportedFeature",
            ErrorKind::InvalidModel => "InvalidModel",
            ErrorKind::DimensionMismatch => "DimensionMismatch",
            ErrorKind::DomainEvaluationError => "DomainEvaluationError",
            ErrorKind::InternalError => "InternalError",
        }
    }
}

/// One diagnostic message with optional location information.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Diagnostic {
    /// Category.
    pub kind: ErrorKind,
    /// Human-readable explanation.
    pub message: String,
    /// The model entity concerned, e.g. `"equation 3"` or `"variable x"`.
    pub entity: Option<String>,
    /// The source text concerned (e.g. the GEKKO expression string).
    pub source: Option<String>,
    /// Byte span within `source`.
    pub span: Option<(usize, usize)>,
    /// Suggested remediation, only when reliable.
    pub remediation: Option<String>,
    /// Manifest feature id, for unsupported features.
    pub feature: Option<String>,
}

impl Diagnostic {
    /// New diagnostic with only kind and message.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            entity: None,
            source: None,
            span: None,
            remediation: None,
            feature: None,
        }
    }
    /// Attach the entity.
    pub fn entity(mut self, e: impl Into<String>) -> Self {
        self.entity = Some(e.into());
        self
    }
    /// Attach source text and span.
    pub fn at(mut self, source: impl Into<String>, span: Option<(usize, usize)>) -> Self {
        self.source = Some(source.into());
        self.span = span;
        self
    }
    /// Attach a remediation hint.
    pub fn remedy(mut self, r: impl Into<String>) -> Self {
        self.remediation = Some(r.into());
        self
    }
    /// Attach a manifest feature id.
    pub fn feature(mut self, f: impl Into<String>) -> Self {
        self.feature = Some(f.into());
        self
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.as_str(), self.message)?;
        if let Some(e) = &self.entity {
            write!(f, " [{e}]")?;
        }
        if let Some(s) = &self.source {
            write!(f, "\n  in: {s}")?;
            if let Some((a, b)) = self.span {
                let pre = s.get(..a).map(|p| p.chars().count()).unwrap_or(0);
                let len = s.get(a..b).map(|p| p.chars().count()).unwrap_or(1).max(1);
                write!(f, "\n      {}{}", " ".repeat(pre), "^".repeat(len))?;
            }
        }
        if let Some(r) = &self.remediation {
            write!(f, "\n  hint: {r}")?;
        }
        Ok(())
    }
}

/// One or more diagnostics that prevent compilation or evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelError {
    /// All diagnostics; the first is the primary one.
    pub diagnostics: Vec<Diagnostic>,
}

impl ModelError {
    /// The primary diagnostic's kind.
    pub fn kind(&self) -> ErrorKind {
        self.diagnostics
            .first()
            .map(|d| d.kind)
            .unwrap_or(ErrorKind::InternalError)
    }
}

impl From<Diagnostic> for ModelError {
    fn from(d: Diagnostic) -> Self {
        ModelError {
            diagnostics: vec![d],
        }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.diagnostics.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{d}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ModelError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names are the Python exception discriminators, so they are part of the contract.
    #[test]
    fn error_kind_names_are_the_stable_python_discriminators() {
        for (k, s) in [
            (ErrorKind::ParseError, "ParseError"),
            (ErrorKind::UnknownName, "UnknownName"),
            (ErrorKind::DuplicateName, "DuplicateName"),
            (ErrorKind::UnsupportedFeature, "UnsupportedFeature"),
            (ErrorKind::InvalidModel, "InvalidModel"),
            (ErrorKind::DimensionMismatch, "DimensionMismatch"),
            (ErrorKind::DomainEvaluationError, "DomainEvaluationError"),
            (ErrorKind::InternalError, "InternalError"),
        ] {
            assert_eq!(k.as_str(), s);
        }
    }

    #[test]
    fn display_shows_entity_source_caret_and_hint() {
        let d = Diagnostic::new(ErrorKind::ParseError, "unexpected '*'")
            .entity("equation 1")
            .at("1+*2", Some((2, 3)))
            .remedy("check operators");
        // Caret line: six spaces, then two spaces to reach byte 2, then one caret.
        assert_eq!(
            d.to_string(),
            "ParseError: unexpected '*' [equation 1]\n  in: 1+*2\n        ^\n  hint: check operators"
        );
    }

    #[test]
    fn caret_offset_counts_characters_not_bytes_and_tolerates_bad_spans() {
        // 'é' is two bytes: the span (3, 4) starts after two characters.
        let d = Diagnostic::new(ErrorKind::ParseError, "m").at("é+*", Some((3, 4)));
        assert!(d.to_string().ends_with("\n        ^"), "{d}");
        // A span that is not on character boundaries gives offset 0 and a single caret.
        let d = Diagnostic::new(ErrorKind::ParseError, "m").at("é+", Some((1, 2)));
        assert!(d.to_string().ends_with("\n      ^"), "{d}");
    }
}
