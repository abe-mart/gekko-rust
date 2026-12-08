# ADR-0016: Threshold-pivoting fallback for the sparse `LDLᵀ`, opt-in

- **Status:** Accepted (as an option; whether it becomes the default is open)
- **Date:** 2026-12-07
- **Spec refs:** §7.3 (linear algebra), Rule 4, Rule 7; ADR-0007; review 2026-12 R-18

## Context
The sparse `LDLᵀ` (ADR-0007, Phase 5) factors in a static minimum-degree order with a diagonal
`D`. That is exact for quasi-definite matrices, which the inertia correction produces once
`δc > 0`, but the filter method starts with `δc = 0` and the constraint block of the KKT matrix
is then zero. A zero or tiny pivot met in the static order gives either a "singular" verdict
(more inertia-correction factorizations, a larger `δw`, shorter steps) or large multipliers and
an inaccurate step. The dense Bunch–Kaufman code pivots and does not have the problem: on
`bench_models.oc_luus` with 51 and 101 points the dense KKT converges in 4 iterations and the
sparse one in 25 and 28; at 401 points (too large for the dense code) the sparse one needs 182
(R-18 in [the 2026-12 review](../development/reviews/2026-12-review.md)).

## Decision
- `SparseLdlt` gets a pivot tolerance `u` (`set_pivot_tolerance`). With `u = 0`, the default,
  nothing changes: every pivot is taken in the static order.
- With `u > 0`, a static factorization that reports a zero pivot or a multiplier `|l| > 1/u` is
  redone by a right-looking elimination that takes candidates in the static order and
  - accepts a 1×1 pivot if `|d| ≥ u · max|column|` (and is not negligible),
  - otherwise a 2×2 pivot with a neighbour that passes the Duff–Reid test and whose row adds no
    structure outside the candidate's row,
  - otherwise delays the candidate until a neighbour has been eliminated
  (Duff and Reid, *ACM TOMS* 9 (1983) 302–325; Duff, Erisman and Reid, *Direct Methods for
  Sparse Matrices*, 2nd ed., §11).
- The fallback gives up, and the static result is used as before, when every remaining candidate
  is delayed (no forced pivots) or when the factor exceeds 4× the static fill or the elimination
  exceeds 8× the static work, or when the elimination overflows. The fallback therefore never
  makes a factorization fail that the static code completed.
- The filter method uses it with `LinearSolver::SparsePivoting` (Python
  `linear_solver="sparse-pivoting"`) at `u = 1e-4` (`PIVOT_TOLERANCE`, IPOPT's
  `ma27_pivtolmax`). `Auto` and `Sparse` keep the static code.

## Evidence (frozen reference corpus, 802 local and 324 remote solves)
Measured with the fallback enabled for every sparse factorization, against the committed solver:

| `u` | Result |
|---|---|
| 1e-8 (IPOPT's starting `ma27_pivtol`) | Bryson–Denham reaches its iteration limit |
| 1e-4 | 3 failing calls converge (hw_MHEandMPC call 27, hw_NMPC call 2, test_pwl_fit call 1); iterations over solves converged both ways 5931 → 5787 (63 fewer, 41 more). One regression: Energy_Dispatch #2858d03774f2 converged in 308 iterations before and does not converge within its MAX_ITER of 1000 |
| 3e-4 | Bryson–Denham, test_pwl_fit and Energy_Dispatch fail |
| 1e-3 | Bryson–Denham locally infeasible |
| 1e-2, 1e-1 | oc_luus 401 slows to 139–155 iterations; hw_NMPC fails |

At `u = 1e-4` mhe_example calls 43–50 change objective by up to 0.5% and mpc_nonlinear calls 55
and 60 at the 1e-5 level; every changed objective is still at or below APMonitor's reference.
oc_luus 401 converges in 4 iterations (0.03 s) instead of 182 (0.74 s).

Design alternatives that were measured and dropped: choosing the 2×2 partner by largest entry or
by minimum degree (2.6M nonzeros in `L` on oc_luus), pairing with the elimination-tree parent,
pivoting only on large multipliers (oc_luus 399 iterations), forced pivots when every candidate
is delayed (pend0 and pend1 diverge), and a fill budget without a work budget (single attempts
of 0.1–1.5 s on docs/gekko_examples and benchmark_jennings).

## Consequences
- Tests: `pivoting_matches_dense_inertia_with_tiny_constraint_block` (inertia against the dense
  Bunch–Kaufman code, 78 random KKT matrices), `two_by_two_pivot_and_zero_pivots`,
  `tiny_static_pivot_is_repaired` (gekko-rs-linalg); the Python `linear_solver` test.
- The default path is bit-identical to the solver before this change on all 1126 corpus solves.
- Making it the default needs the Energy_Dispatch #2858d03774f2 regression understood or
  accepted by the owner; until then it is opt-in. A pivoting factorization chosen from the
  start (rather than as a fallback) would need its own ordering and is not attempted.
