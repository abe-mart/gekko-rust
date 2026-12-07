# ADR-0015: Data-defined functions (spline tables) in the expression IR

- **Status:** Accepted
- **Date:** 2026-12-07
- **Spec refs:** §5.1 (expression graph), §6 (derivatives), Rule 4, Rule 9; P0-15, ADR-0009

## Context
GEKKO's `m.cspline` and `m.bspline` link variables through a function given by data files, not
by an equation string. The function is smooth, so it can be part of the NLP if the evaluator and
the derivative passes can ask for its value and first and second partials. The closed set of
elementary functions (`Func`) cannot express it, and expanding a spline into piecewise
expressions would need conditionals the IR does not have.

## Decision
- `gekko_rs_core::table::Table` holds the data of one function: `NaturalCubic` (one argument)
  or `BSpline2` (tensor-product B-spline, two arguments). `Model::tables` stores them; a model
  is still self-contained and GEKKO-independent.
- Two expression nodes call a table: `Node::Table1(TableId, a)` and `Node::Table2(TableId, a, b)`,
  compiled to `TapeOp::Table1` / `TapeOp::Table2`. They behave like `Call` and `Bin` in every
  pass; the local partials come from `Table::eval1` / `Table::eval2`.
- Transcription (collocation and IMODE 2 rows) copies `src.tables` in order, so table ids are
  unchanged in the transcribed model.
- The builder folds a table call with constant arguments.
- The semantics GEKKO needs (natural end conditions and cubic extrapolation for `cspline`,
  FITPACK coefficient order and clamping for `bspline`) are assumptions A-29 and A-30 with
  tests against independent references (scipy) and APMonitor probes
  ([object-data.md](../numerical/object-data.md)).

## Consequences
- New derivative rules are validated by `table_calls_agree_with_finite_differences`
  (gekko-rs-autodiff) and the FD tests in `table.rs`.
- A B-spline is constant outside its knot span, so its derivative is discontinuous at the
  boundary; a solve that ends there is at a kink (the same holds for APMonitor).
- `pwl` is not a table: APMonitor models it with slack variables and adds objective terms, which
  is a modeling choice to reproduce separately, not a function evaluation.
