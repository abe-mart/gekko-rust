# Phase 7 status (work in progress, 2026-11-25)

Not committed. Stopped early at the owner's request.

## Done
- IMODE 2 (one model copy per data row) and IMODE 5 (MHE) solves; estimation objective with
  WMEAS, WMODEL prior, MEAS_GAP/2 band, CV FSTATUS default 1, fixed-MV DCOST constant (A-23, A-24).
- COLDSTART 1 and 2 (interval-by-interval start, `gekko_rs_solvers::sequential`) (A-25).
- Cycling (A-26): TIME_SHIFT, FV/MV MEAS, CV BIAS in IMODE 6, IMODE 5 measurement window kept by
  the adapter in `m._gekko_rust_meas`, GEKKO's csv "measurement" placeholder (MEAS dropped when
  values were also set). Spec: docs/numerical/estimation.md.
- New tests: tests/python/test_cycling.py (9, closed forms); test_estimation.py updated for WMODEL.
- Checked against local references: mpc_closedloop (IMODE 4/6) and hw_MHEandMPC (IMODE 4/5/6)
  match over the cycles checked (calls 1-4); mhe_example IMODE 5 calls 1-2 match.

## Test status
- cargo fmt, clippy -D warnings, cargo test: pass.
- pytest: 1192 passed, 3 failed: test_dynamic.py::test_cv_measurement_before_first_solve_has_no_effect
  (not investigated) and two test_manifest.py checks (the manifest still names the renamed test
  test_imode2_without_fstatus_is_a_simulation_per_row for imode.2 and cv.fstatus).
  (one stale test in test_dynamic.py was updated: MV MEAS is now supported, SV MEAS is rejected).

## Open
- mhe_example IMODE 5 from call 3 on: Rust objective lower than APMonitor's (411.2 vs 481.0 at
  call 3) with the same estimate at call 4, so APMonitor adds terms not modelled yet.
- Full call-by-call comparison of all recorded cycles (script idea: chain each call's raw model
  with the previous Rust solve's measurement windows).
- Manifest entries for mv/fv/cv.meas, cv.bias, opt.time_shift, imode.5 still say "rejected"/"one
  solve"; roadmap, CLAUDE.md current-phase line and the phase report are not written.
- IMODE 2 references all blocked by unsupported objects (cspline, vsum, min2, integer).
