# ADR-0006: Two-level versioned schema with native PyO3 transfer

- **Status:** Accepted
- **Date:** 2026-11-22
- **Spec refs:** §4.3

## Context
The spec wants native PyO3 extraction in production, a serializable versioned representation for
tests/diagnostics, no JSON in the hot path, and stable IDs independent of Python identity.

## Decision
- `RawModel` (`raw-gekko/0`): GEKKO-shaped capture, produced by the Python adapter as plain
  Python primitives and converted with PyO3 `FromPyObject` into Rust structs. Serde-serializable
  for fixtures and bug reports.
- `ir::Model` (`ir/0`): GEKKO-independent IR with dense typed IDs. Serde-serializable.
- All semantics live in Rust (`raw → ir`), so frontend logic is testable from Rust fixtures
  without Python.
- Details: `docs/architecture/model-schema.md`.

## Alternatives considered
- Rust reading GEKKO objects directly through PyO3 attribute access: couples Rust to GEKKO's
  private Python layout and makes version handling harder. Rejected; GEKKO-internal knowledge
  stays in one Python file.
- JSON transfer: simple but violates "no JSON in the hot path". Kept only for fixtures.
