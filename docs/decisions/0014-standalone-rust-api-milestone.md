# ADR-0014: A pure-Rust standalone modeling milestone

- **Status:** Accepted
- **Date:** 2026-11-22
- **Spec refs:** §1 (architecturally independent of GEKKO), §2.1, §27, Rule 9

## Context
Independence from GEKKO is easy to promise and easy to erode. A real non-Python consumer keeps
the core honest.

## Decision
- Maintain `examples/rust/` with small programs that build models directly in Rust through a
  minimal builder API in `gekko-rs-core` (no GEKKO strings, no Python), compiled and run in CI.
- Milestones: Phase 1, build and evaluate the acceptance model (`x² + y = 7`) in Rust; Phase 3,
  solve an NLP (e.g. Rosenbrock with a constraint); Phase 5, simulate a DAE; Phase 6, run a
  closed-loop MPC.
- Each example is also a doc-test style acceptance check. If a feature can only be reached
  through the GEKKO frontend, that is a design bug to fix in the core.
- The builder API is explicitly unstable until 1.0; its stabilization is a later decision.
