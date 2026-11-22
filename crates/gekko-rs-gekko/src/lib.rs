//! # gekko-rs-gekko
//!
//! GEKKO 1.3.3 compatibility layer (spec §2.1 layers 1–2 and 8, ADR-0010):
//!
//! * [`raw`] — `RawModel` (`raw-gekko/0`): a faithful capture of a GEKKO model's in-memory state.
//! * [`lexer`] / [`parser`] — a closed-grammar parser for GEKKO expression strings (ADR-0003,
//!   ADR-0013). No `eval`, no dynamic lookup, iterative (no recursion on input depth).
//! * [`lower`] — semantic interpretation of a `RawModel` into the GEKKO-independent IR.
//! * `python` (feature `python`) — PyO3 bindings exposed as `gekko_rust._native`.
//!
//! Knowledge of GEKKO lives here and in `python/gekko_rust/model_adapter.py` only.

// Diagnostics are rich (source text, spans, hints) and only built on the cold error path.
#![allow(clippy::result_large_err)]

pub mod lexer;
pub mod lower;
pub mod parser;
pub mod raw;

#[cfg(feature = "python")]
mod python;

pub use lower::{connection_aliases, lower, LowerPurpose};
pub use raw::RawModel;
