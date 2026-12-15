//! # gekko-rs-solvers
//!
//! Nonlinear solvers over a differentiated model ([`gekko_rs_autodiff::DiffModel`]).
//!
//! **Phase 3 (interim track, ADR-0007):** [`ipm::solve`] is a basic primal-dual interior-point
//! method for `min f(x)  s.t.  cL ≤ c(x) ≤ cU,  xL ≤ x ≤ xU` with dense KKT factorization
//! (Bunch–Kaufman with inertia correction). It serves IMODE 3 and IMODE 1: for a square system
//! with no objective and no bounds its step is exactly Newton's step (the KKT system reduces to
//! `J dx = −c`), damped by the line search. Numerical spec:
//! `docs/numerical/interior-point.md`.
//!
//! **Phase 4 (robust track):** [`filter`] is the default method: filter line search and
//! feasibility restoration over the [`Nlp`] interface (`docs/numerical/filter-line-search.md`).
//! The interim method stays selectable with [`Algorithm::Interim`] as an oracle.
//!
//! Later phases add sparse LDLᵀ, transcription,
//! integrators, MPC/MHE and runtime sessions as modules here. This crate must never depend on
//! GEKKO, APMonitor, or Python.

#![allow(clippy::result_large_err)] // ModelError is the cold error path.

pub mod filter;
pub mod integrate;
pub mod ipm;
mod kkt;
pub mod minlp;
pub mod nlp;
pub mod sequential;
pub mod shooting;
pub mod shooting_ocp;

pub use ipm::{
    solve, solve_from, Algorithm, IterationRecord, LinearSolver, MuStrategy, SolveOptions,
    SolveReport, SolveStatus,
};
pub use nlp::{ModelNlp, Nlp, RestorationNlp};
