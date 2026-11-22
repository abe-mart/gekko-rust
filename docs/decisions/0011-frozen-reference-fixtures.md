# ADR-0011: Freeze APMonitor reference results as fixtures

- **Status:** Accepted
- **Date:** 2026-11-22
- **Spec refs:** §1.2 (reference systems not required in production), §15.2, §21

## Context
Differential testing against GEKKO/APMonitor is essential, but APMonitor in CI would make CI
depend on a proprietary binary and on platform availability.

## Decision
- A separate, labeled script `tools/reference/run_reference.py` runs each test model and corpus
  model (P0-16) through stock GEKKO 1.3.3 + APMonitor on a developer machine and records the
  spec §15.2 fields (model name, GEKKO version, IMODE, inputs, options, solver and version,
  solution, objective, residuals, status, time) to `tests/fixtures/reference/<model>.json`.
- Fixtures are frozen **before Phase 3 starts** for all IMODE 1/3 models, and before Phases 5, 6
  and 7 for their modes. Each fixture records the APM version string, platform and date.
- CI compares Rust results to fixtures with tolerance rules from spec §16 (feasibility and KKT
  checks where optima are not unique). CI never runs APMonitor.
- Regenerating fixtures is a deliberate, reviewed change (diff shown in the PR).

## Implementation notes (P2-R, 2026-11-22)
- Layout deviates slightly from the decision text: one file per source script and backend,
  `tests/fixtures/reference/<backend>/<source>.json` (a multi-start notebook holds 65 models),
  plus `<backend>/index.json`. Backends: `local` (bundled `apm`, `remote=False`) and
  `remote` (GEKKO's public server, `remote=True`).
- The fixture keeps the raw model captured just before APMonitor ran, so the Rust side solves
  the identical problem (`tools/reference/compare_rust.py`), plus the solver and **linear solver
  read from the solver log**. On Windows the bundled APM 1.0.3 runs IPOPT 3.14.20 with MA27 only,
  not MUMPS; the public server runs the same IPOPT with MA57.
- Frozen after Phase 3 (owner decision), not before it. Both backends frozen on Windows 11
  (2026-11-22); remote uploads to the public server were approved by the owner. Report: [P2-R](../development/reports/p2-r.md).

## Consequences
CI stays APMonitor-free; reference drift is visible. Fixtures are outputs of a public program run,
not APMonitor code, so redistribution is not a licensing concern (to double-check in the Phase 9
license audit).
