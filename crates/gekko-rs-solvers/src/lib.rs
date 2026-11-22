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
//! Later phases add the robust IPM (filter, restoration, sparse LDLᵀ), transcription,
//! integrators, MPC/MHE and runtime sessions as modules here. This crate must never depend on
//! GEKKO, APMonitor, or Python.

#![allow(clippy::result_large_err)] // ModelError is the cold error path.

pub mod ipm;

pub use ipm::{solve, solve_from, IterationRecord, SolveOptions, SolveReport, SolveStatus};
