# Phase 7 report: estimation (IMODE 2, MHE), COLDSTART and cycling

**Date:** 2026-12-07 · **Status:** IMODE 2 and IMODE 5 solves, COLDSTART 1 and 2, and repeated
solves (cycling) of IMODE 4, 5 and 6 run in Rust through `m.solve()` with
`SOLVER_EXTENSION="RUST"`. Every semantic choice is an assumption checked against frozen local
APMonitor references, recorded as contracts A-23 to A-28 with tests. Spec:
[estimation.md](../../numerical/estimation.md); option table:
[mpc-option-semantics.md](../../numerical/mpc-option-semantics.md) part 3.
Known gap: the second solve of `hw_HIV` (an IMODE 5 fit with badly scaled variables) stalls; a
scaling fix is prototyped but not yet a supported option (see "Known gaps").

## What was added

| Area | Contract | Evidence |
|---|---|---|
| IMODE 2: one model copy per data row; STATUS=1 FV is one value for all rows, MV one per row | A-23 | `test_estimation.py` closed forms; `exam_2015_2`, `test_regression` references |
| Measurement objective (IMODE 2 and 5): WMEAS, WMODEL prior, MEAS_GAP/2 band for EV_TYPE 1, CV FSTATUS default 1, fixed-MV DCOST constant | A-24 | closed-form tests; `exam_2015_2` IMODE 5 |
| COLDSTART 1 and 2: decisions, set points and measurement terms off; COLDSTART 2 solves interval by interval (`gekko_rs_solvers::sequential`) | A-25 | `hw_HIV` call 1: objective 0 as APMonitor |
| Cycling: TIME_SHIFT, FV/MV MEAS, CV BIAS in IMODE 6, the IMODE 5 measurement window kept between solves (`m._gekko_rust_meas`) | A-26 | `mpc_closedloop`, `hw_MHEandMPC`, `mhe_example` chains |
| IMODE 5 window at every collocation node (NODES ≥ 3) | A-27 | `mhe_example` chain, see table |
| IMODE 6 TR_INIT = 1 on repeated solves: references restart at y(t_0)+BIAS on solves 1–2 and after COLDSTART, then continue from the previous solve's trajectory at t_s (`m._gekko_rust_tr`) | A-28 | fitted carry ratio 0.9048724 equals the NODES = 3 collocation step for h/τ = 0.1; `hw_NMPC` 10/10 |

OQ-3 (MEAS/FSTATUS/TIME_SHIFT on MHE cycling) is resolved by A-26 and A-27.

## Call-by-call agreement on recorded cycles

`tools/reference/chain_cycles.py` replays each recorded GEKKO call in order, carrying the Rust
measurement windows and reference starts from one call to the next, and compares each call's
objective and variables with the frozen local APMonitor answer (relative 1e-6, or as good or
better).

| Example | Mode | Calls that agree | Worst disagreement |
|---|---|---|---|
| hw_NMPC | IMODE 6 | 10/10 | — |
| mpc_nonlinear | IMODE 6 | 59/60 | one call |
| hw_LMPC | IMODE 6 | 60/60 | — |
| hw_MHEandMPC | IMODE 6 | 50/50 | — |
| hw_MHEandMPC | IMODE 5 | 48/50 | two calls |
| mpc_closedloop | IMODE 6 | 19/50 | relative 4.3e-5 |
| mhe_example | IMODE 5 | 46/50 | relative 3.5e-5 |
| hw_HIV | IMODE 5 | call 1 agrees; call 2 stalls | see "Known gaps" |

The mpc_closedloop and mhe_example differences are small (≤ 4.3e-5 relative) and grow from
calls where the two solvers stop at slightly different points of a flat optimum; they are not
semantic differences.

## Tests

- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo test --workspace`: 113 passed.
- `pytest tests/python`: 1207 passed (21 min); new tests in `test_cycling.py` (TR_INIT = 1 closed form
  for y' = −y, h = 0.5) and `test_estimation.py` (`test_coldstart_drops_measurement_terms`).

## Not re-measured in this phase

The steady-state drop-in rate (181/210) and steady-state reference agreement (182/212) were not
re-run: the drop-in runner (`tools/corpus/run_examples.py`) runs only on Linux, and Phase 7 did
not touch the steady-state path. The IMODE 4/6 single-solve agreement (18/22, 33/37) is also
carried over from Phase 6.

## Known gaps

1. **hw_HIV call 2.** Jacobian rows span 1e-7 to 1e8; the least-squares multiplier estimate
   fails, the first direction is huge, and the line search cuts steps to α ≈ 5e-7 for 1000
   iterations. From APMonitor's own point Rust converges in 11 iterations to 333.2728626
   (APMonitor 333.27286253), so the model is right and the start is the problem. A prototype
   combining GEKKO-style variable scaling (divide by |initial value| when > 1, as GEKKO's
   SCALING = 1 documents) and IPOPT gradient-based row scaling (max 100) reaches 333.2728626194
   in 79 iterations; neither alone does. Follow-up (same day, on main after 8d6ee82, whose
   least-squares multipliers now use the sparse factorization): the prototype made into an
   option tied to GEKKO's SCALING no longer solves hw_HIV call 2 (it ends locally infeasible
   after 273 iterations; row scaling alone fails in restoration, variable scaling alone hits
   the iteration limit), and turning it on by default lowers IMODE 6 agreement from 33/37 to
   32/37 and breaks recorded cycle chains (hw_NMPC IMODE 6 5/10, hw_MHEandMPC IMODE 5 22/50,
   mhe_example IMODE 5 27/50). The earlier success depended on the multiplier start, so it is
   not a fix; the option is shelved (patch kept outside the repository) and GEKKO's SCALING
   stays ignored.
2. The remote (MA57 server) multi-call capture is unusable (the server session is lost after
   call 1), so cycling is checked against local references only.
3. IMODE 2 references are mostly blocked by unsupported objects (`cspline`, `vsum`, `min2`,
   integer variables), carried over from P0-15.
4. Still open from earlier phases: P0-15 (remaining object parsers), P4-C, P5-M,
   CV_WGT_SLOPE.

## Close-out (2026-12-09)

Re-running every recorded cycle on main before Phase 8 turned up two fixes:

- **Square systems (filter-line-search.md §6, deviation 6, 7d7aae9).** When a simulation
  reached a feasible point and the line search then failed, it was reported as a failure.
  Now that case counts as converged if the system is square (n = m). Result: mhe_example
  IMODE 4 goes from 49/50 to 50/50 calls.
- **IMODE 2 with a new number of rows on a later solve (A-34, 55b5897).** The rows now come
  from the arrays that changed. Result: test_regression model 1 solves both calls.

Recorded cycles after the close-out (local APMonitor, `tools/reference/chain_cycles.py`):

| Example | Mode | Calls that agree |
|---|---|---|
| mhe_example | IMODE 4 | 50/50 |
| hw_MHEandMPC | IMODE 5 | 48/50 (1.2e-4) |
| mhe_example | IMODE 5 | 46/50 |
| mpc_closedloop | IMODE 6 | 19/50 (4.3e-5) |
| mpc_nonlinear | IMODE 6 | 58/60 |

Unchanged: hw_HIV and hw_HIV_test call 2 (known gap 1) and test_pwl_fit (A-32). Still blocked
by objects (Phase 9): if3_test and max_function (integer variables, `max2`/`min2`) and
test_vsum (`vsum`). On test_regression call 1 the Rust objective is 59.45 and APMonitor's is
5.25, a different local optimum. APMonitor's call 2 objective could not be reproduced
(A-34), so only the values are compared there.

Phase 7 is closed; the gaps listed above carry forward.

## Recommended next task

hw_HIV call 2 needs a robustness change other than scaling (for example a better multiplier
start or restoration from a badly scaled point). `pwl` was added after this report as the
exact interpolant without APMonitor's objective terms (A-32).
