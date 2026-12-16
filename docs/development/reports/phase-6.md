# Phase 6 report (in progress): dynamic optimization (IMODE 6) and solver robustness

**Date:** 2026-11-24 · **Status:** one IMODE 6 solve runs in Rust through `m.solve()` with
`SOLVER_EXTENSION="RUST"`: MV/FV decisions, move limits and costs, CV set-point and dead-band
objectives with reference trajectories (contracts A-18, A-19). The option semantics left open in
part 2 of [mpc-option-semantics.md](../../numerical/mpc-option-semantics.md) were settled against
frozen APMonitor references (part 3). Two solver changes came out of the failing cases: soft
restoration and objective scaling ([filter-line-search.md](../../numerical/filter-line-search.md) §4).
Second pass (owner's request "add those missing features"): `fix`/`free`/position connections
(A-20), `periodic` and `sign2` (A-21), CV `MEAS` before the first solve (A-22) and `state_space`
(ADR-0009 accepted: the adapter reads the data files GEKKO lists in `m._extra_files`). The newly
unblocked models exposed three A-18 corrections: an MV is held from the previous grid point inside
a step, CV terms count at every collocation node, and the default TAU is 1.
Open: MEAS on later cycles and cycling (Phase 7), CV_WGT_SLOPE, `sign2`'s APMonitor objective term.

## Headline

| Measure | After Phase 5 | Now |
|---|---|---|
| IMODE 6 models as good as or better than APMonitor, `local` / `remote` | blocked (imode.6) | **33/37 / 32/34** (first pass: 20/37 / 19/34) |
| IMODE 6 models blocked, `local` | 37 | 2 (`hw_flightcontrol`: its frozen capture predates `object_files`; the same model rebuilt from the example's matrices matches APMonitor in pytest) |
| Steady-state drop-in, KKT-verified (210) | 179 (127 strict) | **181 (129 strict)** (unchanged by the second pass) |
| Steady state as good as or better than APMonitor, `local` / `remote` (212) | 180 / 180 | **182 / 182** |
| IMODE 4 as good or better, `local` / `remote` (22) | 18 / 18 | 18 / 18 (unchanged) |

## The failing cases (owner's request)

Every steady-state model where Rust was worse than APMonitor was a start of
`Global_Optimization.ipynb`. IPOPT 3.14 (CasADi build, MUMPS, defaults) was run outside the
project as an independent oracle on all 65 starts:

- Start (0, 0, 0): IPOPT reaches f = 936, Rust stopped `locally_infeasible` at (0, 4, 0). The
  first two iterations were identical to IPOPT's; IPOPT then takes soft restoration steps where we
  started restoration at once. Added soft restoration (deviation 5); Rust now reaches 936 in 20
  iterations like IPOPT (APMonitor: 951). Regression test
  `soft_restoration_keeps_the_start_at_the_origin_out_of_the_infeasible_vertex` fails without it.
- Now Rust ends where IPOPT ends on 63 of 65 starts; on (9, 0, 6) it is lower (936 vs 951), on
  (6, 6, 0) higher (951 vs 936, where APMonitor agrees with Rust).
- Still worse than APMonitor (APOPT): 1 start locally ((6, 9, 3)) and 3 remotely end at the
  infeasible vertex (0, 4, 0), as IPOPT does; 1 start where APOPT finds 936 and Rust and IPOPT
  find 951. These are limits of a local interior-point method, not defects.

## Second pass: the features that blocked IMODE 6 models

| Feature | Models | Result |
|---|---|---|
| `fix`, `free`, `fix_initial`, `fix_final`, `free_initial`, `Connection(a, b, pos)` (A-20) | test_fix_free, benchmark_jennings, fishing_optimization, gekko_examples #091da6, gekko_18examples #8bb09f | all agree (jennings 50.0002 vs 50.0023, fishing −21381.6 vs −21381.62) |
| `periodic` (A-21) | periodic_test, Energy_Dispatch ×3 | all agree; #42627d also needed bounded move slacks (below) |
| `sign2` (A-21) | test_if2 | same trajectory (1e-6); APMonitor reports −0.0022 where the documented MPEC formulation gives ≈ 0, so it counts as "reference objective lower" |
| CV `MEAS` before the first solve (A-22) | hw_LMPC, hw_NMPC, mpc_closedloop, mpc_nonlinear | all agree after the corrections below |
| `state_space` (ADR-0009) | hw_flightcontrol, hw_flightcontrol_test | same control to 1e-4, objective 3.184576 vs 3.184559 (pytest `test_state_space_flight_control_matches_reference`) |

Corrections found on the way (A-18 revised; mpc-option-semantics.md part 3):

- **MV inside a step:** held from the previous grid point at interior nodes, like a parameter
  (A-15). fishing_optimization and gekko_examples #091da6 (NODES = 3) now match the MV trajectory
  to 2e-5 (0.18 before); mpc_closedloop's state matches to 4e-11 with the reference MV.
- **CV terms at every collocation node:** mpc_closedloop (NODES = 3) 108.885 vs APMonitor 108.885
  (54.20 at grid points only).
- **Default TAU = 1**, not the documented 60: hw_NMPC (TR_INIT = 1, TAU unset) 68.3064 vs 68.3064
  (8.19 with 60).
- **Bounded ℓ1 move slacks:** with DCOST 1e-5 and large CV weights the barrier drove the slacks
  to 3.5e4 and the scaled termination test passed anyway (Energy_Dispatch #42627d, objective 4.0
  too high, 592 iterations). Bounding them by min(UPPER − LOWER, DMAX), which never cuts the
  optimum, gives 210817.71 vs APMonitor 210817.75. Rescaling the slacks to objective units was
  tried first and made three models fail; it was reverted.

## Implemented

- **Core:** `ParameterRole::Decision(DecisionSpec)` (kind, step, move cost and slope, norm, move
  limits, cost, linear) and `Model.controls` with `ControlSpec` (norm, SP/SPHI/SPLO, weights, TAU,
  TR_INIT, TR_OPEN, cost, weight start). `transcribe` creates decision variables, move limits,
  ℓ1 (slacks) or squared move costs, MV_TYPE = 1 interpolation, CV terms with the reference
  trajectory discretized by the model's own collocation step (`decay_factor`), and sums user
  objectives over every node after t_0 (A-3, revised).
- **Lowering:** IMODE 6 accepted; FV/MV with STATUS = 1 become decisions, CV with STATUS = 1 a
  control, with documented defaults; values outside [LOWER, UPPER] are clipped (A-19);
  CV_WGT_SLOPE ≠ 0 rejected (`opt.cv_wgt_slope`).
- **Solver:** soft restoration (IPOPT's documented `soft_resto_*` options) and gradient-based
  objective scaling with termination on the unscaled problem.
- **Python:** decision trajectories written back (`trajectory_decisions`).
- **Reference tooling:** IMODE 6 fixtures frozen local and remote (with `entity_outputs` and the
  GUI turned off in the harness); `compare_rust.py` writes a "Dynamic optimization (IMODE 6)"
  section.

## Validation (independent of the implementation)

- Second pass, closed forms (`test_dynamic.py`): free_initial + fix_final, fix at p(0), FV tied
  to x(T), freed parameter as decision, steady-state fix/free, periodic FV and MV, sign2 switch,
  CV MEAS before/after the first solve, state space with an E matrix (sparse and dense); Rust:
  `position_connections_parse`, `horizon_points_follow_gekko_positions`, interior nodes of the
  reference trajectory in `reference_trajectory_step_is_the_collocation_step`.
- Closed forms: bang-then-hold (objective 0.875), FV decay rate a = 1, move blocking, DMAX and
  ℓ1 DCOST, CV squared error and dead band, reference trajectory (implicit Euler recursion),
  CV_WGT_START, TR_OPEN (`test_dynamic.py`, `optimal_control.rs`).
- Collocation step of the reference trajectory: 1/(1 + z) at NODES = 2 and local order n checked
  numerically for NODES 3–6 (`reference_trajectory_step_is_the_collocation_step`).
- Against APMonitor: `hw_cruisecontrol.py` objective 2862.0130 and MV trajectory to 1.3e-8; the
  20 agreeing models in reference-agreement.md; five of them run in pytest
  (`test_imode6_reaches_the_reference_objective`).
- Against IPOPT: the 65 `Global_Optimization.ipynb` starts above.

## Tests executed (this container, 2026-11-24)

```text
cargo fmt --check                                        -> ok
cargo clippy --workspace --all-targets -- -D warnings    -> ok (also gekko-rs-gekko --features python)
cargo test --workspace --release                         -> 110 passed, 0 failed, 2 ignored
maturin develop --release && pytest -q tests/python      -> 1168 passed
ruff check . && ruff format --check .                    -> ok
python -I tools/corpus/run_examples.py <clone>           -> drop-in: 181/210 verified (129 strict)
python -I tools/reference/compare_rust.py                -> local imode6 {'match': 18, 'same objective, other point': 14,
                                                            'rust objective lower': 1, 'reference objective lower': 2,
                                                            'blocked by unsupported feature': 2}
                                                            remote imode6 {'match': 17, 'same objective, other point': 13,
                                                            'rust objective lower': 2, 'reference objective lower': 2}
                                                            steady state 182/212 as good or better (both), IMODE 4 18/22
```

## Limitations

- One solve of the horizon: no cycling, `MEAS`/`FSTATUS`, `TIME_SHIFT`, bias updates (Phase 7).
- CV_WGT_SLOPE is rejected; TR_INIT 1 and 2 behave the same on a single solve.
- `Energy_Dispatch.ipynb` #942643: same trajectory as the reference (1.3e-5) but APMonitor
  reports an objective 1.0e-3 lower than that trajectory's value under A-18; not explained yet.
- Only the objective is scaled; constraints are not, and GEKKO's `SCALING` option is ignored.
- `sign2`: APMonitor's objective for its `sign` object is not the documented MPEC one (test_if2).
- A periodic MV whose start value sits on a bound with the objective pushing against it is
  degenerate (bound and equality both active); the IPM diverges there (found while writing tests,
  not in any reference).
- `state_space(..., discrete=True)` is rejected; `pwl`, `cspline`, `bspline`, `arx`, `axb`,
  `qobj` still have no parsers (ADR-0009).
- The two `hw_flightcontrol` fixtures were frozen before `object_files` existed; re-freezing them
  needs the reference environment.

## Recommended next task

Phase 7 (MHE, MEAS feedback on later cycles, cycling), and the ADR-0009 parsers for `pwl` and
`cspline`, which block steady-state models. Re-freezing the two `hw_flightcontrol` references (in
the reference environment, with Abe's approval) would let the comparison tool count them.
