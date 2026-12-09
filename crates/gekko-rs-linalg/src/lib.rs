//! # gekko-rs-linalg
//!
//! Linear algebra for the solvers (spec §7, ADR-0007).
//!
//! **Interim track (Phase 3):** dense LU with partial pivoting and dense Bunch–Kaufman
//! `LDLᵀ` with inertia, both in-house from G. H. Golub and C. F. Van Loan, *Matrix
//! Computations*, 4th ed. (§3.4 for LU, §4.4.4 for Bunch–Kaufman, α = (1+√17)/8). Both enforce
//! [`MAX_DENSE_N`] and return [`LinalgError::ProblemTooLarge`] above it, never a silent slow path.
//! **Phase 5:** [`sparse::SparseLdlt`], a sparse `LDLᵀ` with minimum-degree ordering and
//! inertia and an opt-in threshold-pivoting fallback (ADR-0016), for interior-point KKT systems
//! with inertia correction.
//!
//! This crate depends on nothing in the workspace and must never depend on GEKKO or Python.

pub mod dense;
pub mod sparse;

pub use dense::{DenseLu, DenseMatrix, Inertia, Ldlt};
pub use sparse::{PivotPolicy, PivotStats, SparseLdlt, PIVOT_TOLERANCE};

/// Largest dimension accepted by the dense interim factorizations.
pub const MAX_DENSE_N: usize = 2000;

/// Linear algebra failures.
#[derive(Clone, Debug, PartialEq)]
pub enum LinalgError {
    /// The matrix is larger than [`MAX_DENSE_N`].
    ProblemTooLarge {
        /// Requested dimension.
        n: usize,
        /// Limit.
        limit: usize,
    },
    /// A pivot is zero or negligible (relative to the matrix scale): the matrix is singular to
    /// working precision.
    Singular {
        /// Elimination step at which it was detected.
        step: usize,
    },
    /// Input contains NaN or infinity.
    NonFinite,
    /// Dimensions do not match.
    Dimension(String),
}

impl std::fmt::Display for LinalgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinalgError::ProblemTooLarge { n, limit } => write!(
                f,
                "dense linear system of size {n} exceeds the interim limit {limit} (sparse solver arrives in Phase 4)"
            ),
            LinalgError::Singular { step } => write!(f, "matrix is singular (pivot {step})"),
            LinalgError::NonFinite => write!(f, "matrix contains NaN or infinity"),
            LinalgError::Dimension(s) => write!(f, "dimension mismatch: {s}"),
        }
    }
}

impl std::error::Error for LinalgError {}
