# ADR-0008: Normalize constraints to `l ≤ c(x,p) ≤ u`

- **Status:** Accepted
- **Date:** 2026-11-22
- **Spec refs:** §5.2, §8.1

## Decision
Every GEKKO relation `a REL b` becomes `c = a − b` with bounds: `=` → `[0, 0]`; `<`/`<=` →
`[−∞, 0]`; `>`/`>=` → `[0, +∞]`. Strict inequalities are treated as non-strict (Assumption A-1 in
the contracts doc). Direction is fixed at parse time and never re-derived from text. Residuals
reported to users are `a − b`.

## Consequences
One uniform NLP interface; range constraints from future frontends fit naturally.

## Validation
Phase 1 model 7; IR golden tests; A-1 differential test in Phase 3.
