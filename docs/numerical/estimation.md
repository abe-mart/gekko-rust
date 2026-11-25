# Estimation (IMODE 2 and 5) and cold start: math spec

**Status:** Phase 7 (2026-11-25), revised against the frozen IMODE 2/5 and multi-solve references. Written from GEKKO's docs (gekko 1.3.3
`docs/imode.rst` "Estimation", `CV_options.rst`, `MV_options.rst`, `tuning_params.rst`,
`global.rst`). Where they are silent or contradict each other, the choice is an assumption (A-23 to
A-25 in the contracts table), each with a test. The frozen IMODE 2/5 references
(`tests/fixtures/reference/<backend>/imode2456-calls/`, approved 2026-11-25) will confirm or revise
them. Cycling (MEAS, TIME_SHIFT, BIAS and the measurement window over repeated solves) is in the
last part, assumption A-26.

## Documented facts

- **IMODE 2 (MPU)**: "the same model instance is used for all data point sets that are rows in the
  data file" (imode.rst). FVs are "the same across all instances"; FV `STATUS=1` adds one degree of
  freedom. MVs "can change with each data row", and `STATUS=1` adds one degree of freedom per row.
  `STATUS` on a CV is ignored.
- **IMODE 5 (MHE)**: the horizon is `m.time`. An FV with `STATUS=1` is one value over the horizon;
  an MV with `STATUS=1` has one value per time point. `STATUS` on a CV is ignored.
- **CV measurement objective** (both modes): with `FSTATUS=1`, "an objective function is added to
  minimize the model prediction to the measurements", "squared or absolute depending on
  `EV_TYPE` 2 or 1". With `EV_TYPE=1`, `MEAS_GAP` is "a dead-band of size v around the
  measurement". `WMEAS` weights the measurement error (default 20), `WMODEL` the deviation from
  the *prior* model prediction (default 2).
- **Data**: GEKKO writes a CV's value array as the measurement column (`gk_write_files._write_csv`);
  in IMODE 2 all arrays have one length (the number of rows) and scalars apply to every row.
- **Defaults**: CV `FSTATUS = 0` per CV_options.rst but 1.0 per tuning_params.rst (the references
  side with 1.0, A-24), FV/MV `FSTATUS = 1` (MV_options.rst),
  `EV_TYPE = 1` (global.rst), `ICD_CALC = 0`: values at `t_0` stay fixed in MHE (global.rst).
- **COLDSTART** (global.rst): `1` turns every FV, MV and CV `STATUS` off for the solve ("a
  feasible, yet suboptimal solution"); `2` also solves the problem as a sequence of blocks. After a
  successful cold start, COLDSTART is reset to 0.

## The problem we build

Notation: measured CV `y`, measurement `ŷ`, weight `w = WMEAS`, gap `g = MEAS_GAP`.

Per measurement point the objective gets

- `EV_TYPE = 2`: `w (y − ŷ)² + w_m (y − y_p)²`,
- `EV_TYPE = 1`: `w (e⁺ + e⁻) + w_m |y − y_p|` with `e⁺ ≥ y − ŷ − g/2`, `e⁻ ≥ ŷ − g/2 − y`,
  `e⁺, e⁻ ≥ 0`,

where `w_m = WMODEL` and the prior `y_p` is the CV's value array (on a first solve the same numbers
as the measurements; on later cycles the shifted previous solution). A point without a measurement
(NaN, see Cycling) adds no term. In IMODE 5 an MV's move penalty uses EV_TYPE for its norm, and an MV
with `STATUS=0` adds its DCOST move cost `DCOST Σ (1 + slope (k−1)) |Δu_k|^norm` as a constant.

**IMODE 2** (`transcribe::replicate`): the steady-state model is copied once per row. Variables,
intermediates, equations and `m.Obj` terms exist in every row; a parameter takes its row's value.
An FV with `STATUS=1` is one variable shared by all rows (DMAX limits its change from the given
value); an MV with `STATUS=1` is one free variable per row; `COST` adds `cost · u` per distinct
value. Measurement terms are added in every row. Results go back as one value per row.

**IMODE 5**: the IMODE 6 transcription (collocation, decisions as in mpc-option-semantics.md part
3, including DCOST and DMAX) with measurement terms at the grid points `t_1 … t_N` instead of
set-point terms.

## Assumptions

| ID | Choice | Why | Test |
|---|---|---|---|
| A-23 | IMODE 2: rows are independent copies; MV moves between rows cost nothing (no DCOST); a CV is fitted with `FSTATUS=1` (default 1, A-24); fix/free/position connections are rejected | imode.rst describes rows as separate data sets | `test_imode2_regression_matches_least_squares`, `test_imode2_mv_per_row` |
| A-24 | Measurement terms as above, CV `FSTATUS` default 1; `MEAS_GAP` default `1e-3` (CV_options.rst; tuning_params.rst says 1.0); IMODE 5 penalizes `t_1 … t_N` (`t_0` is fixed, its term would be a constant) | Docs leave the weight placement, band width and points open; the references settle them (below) | `test_imode5_decay_rate_l2`, `test_imode5_l1_dead_band`, references |
| A-26 | Cycling as in the last part | Reproduces the recorded cycles below | `tests/python/test_cycling.py`, references |
| A-25 | `COLDSTART ≥ 1` turns FV/MV decisions and CV set points off for that solve and is reset to 0 after success; `COLDSTART = 2` also starts the full solve from an interval-by-interval solve (`gekko_rs_solvers::sequential`), which changes only the starting point | global.rst | `test_coldstart_turns_decisions_off`, `sequential_start_is_the_implicit_euler_solution` |

## Evidence (frozen local references, `imode2456-calls`)

- **WMODEL and the prior**: hw_HIV_test.py's second solve (EV_TYPE 2) has reference objective
  333.27286 = 22 · SSE at its own point, so both WMEAS = 20 and WMODEL = 2 weigh the same values.
- **CV FSTATUS default 1**: exam_2015_2.py fits a CV with FSTATUS unset in IMODE 5; with the default
  1 our objective is 39721.738391 against APMonitor's 39721.738381 (the parameter matches exactly),
  of which 402.37 is the fixed MV's DCOST move cost.
- **Band half-width MEAS_GAP/2**: hw_MHEandMPC.py (IMODE 5, EV_TYPE 1, MEAS_GAP 0.25) matches in
  each of its recorded cycles checked (calls 1–4: 9.6476, 21.7385, 40.0930, 57.5581).
- test_3rd_order_ODE.py (IMODE 5, NODES 3): 3.0904889 against 3.0904791 (3e-6 relative).
- The earlier hw_HIV observation (an optimum of the formulation without WMODEL) also holds with
  WMODEL, because there the prior equals the measurements.

## Cycling (A-26)

GEKKO's APMonitor path writes only the values a user changed (`value.change`) to the csv; APMonitor
keeps everything else from its previous solve. The Rust path reproduces that state from GEKKO's own
VALUE arrays, which hold the previous solution, plus one piece of state the adapter keeps (the IMODE
5 measurement windows, `m._gekko_rust_meas`). On a solve with `CYCLECOUNT ≥ 1` in a dynamic mode:

1. **TIME_SHIFT** (default 1): an entity whose values were not set is its previous solution moved
   `s` steps toward `t_0`, the last value repeated. FV/MV values are clipped to their bounds
   (mpc_closedloop.py: `u[0] = 10` = UPPER after `u[1] = 10.000000098`). APMonitor rounds the
   carried values to about 9 digits; the Rust path does not.
2. **MEAS applies only when the change flag is False.** With values set, GEKKO's `_write_csv` writes
   the text "measurement" into one csv cell (`t_{N−FDELAY}` for a CV in IMODE 5, `t_0` otherwise) and
   clears MEAS before writing measurements.dbs, so APMonitor never sees that MEAS (mhe_example.py
   call 1: `tc.VALUE = 300` wins over `tc.MEAS = 280`). The adapter clears MEAS the same way.
3. **FV/MV MEAS**: whole horizon in IMODE 4 and for STATUS=0 in IMODE 6 (hw_MHEandMPC.py,
   mhe_example.py); only `t_N`, the newest point, for a STATUS=0 MV in IMODE 5 (mhe_example.py:
   `tc = [300, 300, 300, 300, 300, 280]`); `t_0` for an IMODE 6 MV decision.
4. **CV in IMODE 6**: `BIAS = MEAS − y(t_0)` after the shift; the set-point terms see `y + BIAS`
   (including the TR_INIT start); reported values are the unbiased model and GEKKO's `BIAS` is
   updated. Without a measurement the given BIAS is kept (mpc_closedloop.py call 2: BIAS
   −0.017841564, objective 34.920160 against 34.920145; hw_MHEandMPC.py call 2: BIAS −2.9, 22.339843
   against 22.339833).
5. **CV in IMODE 5**: the window is the previous window shifted, with MEAS at `t_{N−FDELAY}`; the
   prior is the shifted solution. On a first solve, or when the user set the values, the window is
   the values. The csv cell GEKKO left as "measurement" has neither a measurement nor a prior:
   mhe_example.py call 1 (CV values and MEAS set together) has APMonitor objective 0.157532, which is
   the WMODEL terms at `t_1 … t_4` alone (0.157521 at its point); call 2 matches with that empty
   point carried to `t_4` (331.606691 against 331.606701).
6. A CV MEAS in IMODE 4 is ignored (APMonitor reports it without using it).

**Open**: mhe_example.py from call 3 on. The Rust objective is lower than APMonitor's (411.2 against
481.0 in call 3, 336.4 against 431.0 in call 4) while the estimated UA agrees at call 4 (5e-5), so
APMonitor adds terms we do not model, probably at the window point GEKKO left empty in call 1. The
call-by-call comparison of all recorded cycles is in the phase 7 report.

## Not supported yet (rejected before solving)

`EV_TYPE = 3`, fractional `FSTATUS`, `PSTATUS ≠ 1`, MEAS in steady-state modes, on an SV, on an FV
decision or on an IMODE 5 MV decision, and IMODE 7–9.
