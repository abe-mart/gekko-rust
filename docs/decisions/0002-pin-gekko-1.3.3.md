# ADR-0002: Pin GEKKO 1.3.3 as the reference frontend

- **Status:** Accepted
- **Date:** 2026-11-22
- **Spec refs:** header, §4.1, §22 Phase 0 task 1

## Context
The adapter depends on GEKKO internals (private lists, string formats, option tables) that are
not a stable API (see the integration contracts document).

## Decision
- Reference: `gekko==1.3.3`, wheel SHA-256
  `70552837864e2bf864322fe4ac5522f1e8ae20965c772dffc0ee545c386e183e`.
- `gekko_rust` checks `gekko.__version__` at import of the adapter. Unknown versions raise
  `UnsupportedGekkoVersion` unless the user sets `GEKKO_RUST_ALLOW_UNTESTED_GEKKO=1`, in which
  case a warning is emitted. Never silently proceed.
- New GEKKO versions are added by: re-running `tools/audit/gekko_1_3_3_probe.py` (renamed per
  version), writing a contracts delta document, and passing the contract tests C-01…C-14.

## Consequences
Users on other GEKKO versions get a clear message. Supporting a new version is an explicit,
reviewable change.

## Validation
Contract test suite `tests/compatibility/test_gekko_1_3_3_contracts.py`; version-gate unit test.
