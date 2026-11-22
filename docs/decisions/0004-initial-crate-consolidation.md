# ADR-0004: Start with four crates

- **Status:** Superseded by ADR-0010
- **Date:** 2026-11-22
- **Spec refs:** §3 ("Crates can be combined initially where justified"), §2.1, Rule 9

## Context
The spec lists 16 crates. Before any code exists, most would be empty shells, which costs build
time and review effort and invites premature interfaces.

## Decision
Phase 0–1 workspace: `gekko-rs-ir`, `gekko-rs-compiler`, `gekko-rs-frontend`, `gekko-rs-python`.
The mapping to the spec's crate names and the order in which further crates are added are in
`docs/architecture/overview.md` §3. Split a module into its own crate when it gains a second
consumer, needs different dependencies, or materially slows incremental builds.

Hard rules regardless of consolidation:
- `pyo3` is a dependency of `gekko-rs-python` only (enforced by `cargo deny` bans/`cargo tree`).
- Numerical crates never depend on `gekko-rs-frontend`.

## Consequences
Fewer, more cohesive crates now; later splits are mechanical moves within the workspace.
