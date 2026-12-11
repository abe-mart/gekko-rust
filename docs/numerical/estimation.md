# Estimation (IMODE 2 and 5) and cold start: math spec

**Status:** Phase 7 (2026-11-25), revised against the frozen IMODE 2/5 and multi-solve references. Written from GEKKO's docs (gekko 1.3.3
`docs/imode.rst` "Estimation", `CV_options.rst`, `MV_options.rst`, `tuning_params.rst`,
`global.rst`). Where they are silent or contradict each other, the choice is an assumption (A-23 to
A-25 in the contracts table), each with a test. The frozen IMODE 2/5 references
(`tests/fixtures/reference/<backend>/imode2456-calls/`, approved 2026-11-25) will confirm or revise
them. Cycling (MEAS, TIME_SHIFT, BIAS and the measurement window over repeated solves) is in the
last part, assumptions A-26 and A-27.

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
3, including DCOST and DMAX) with measurement terms at the collocation nodes after `t_0` instead of
set-point terms (the grid points `t_1 … t_N` on a first solve; interior nodes join on later cycles,
A-27).

## Assumptions

| ID | Choice | Why | Test |
|---|---|---|---|
| A-23 | IMODE 2: rows are independent copies; MV moves between rows cost nothing (no DCOST); a CV is fitted with `FSTATUS=1` (default 1, A-24); fix/free/position connections are rejected | imode.rst describes rows as separate data sets | `test_imode2_regression_matches_least_squares`, `test_imode2_mv_per_row` |
| A-24 | Measurement terms as above, CV `FSTATUS` default 1; `MEAS_GAP` default `1e-3` (CV_options.rst; tuning_params.rst says 1.0); IMODE 5 penalizes `t_1 … t_N` (`t_0` is fixed, its term would be a constant) | Docs leave the weight placement, band width and points open; the references settle them (below) | `test_imode5_decay_rate_l2`, `test_imode5_l1_dead_band`, references |
| A-26 | Cycling as in the last part | Reproduces the recorded cycles below | `tests/python/test_cycling.py`, references |
| A-27 | Estimation window at every collocation node, as in "Interior collocation nodes" | mhe_example.py's 50 recorded cycles | `test_mhe_window_at_interior_nodes`, `tools/reference/chain_cycles.py` |
| A-28 | TR_INIT = 1 continues the reference trajectories after the second solve (Cycling item 9) | hw_NMPC.py and mpc_nonlinear.py recorded cycles | `test_reference_trajectory_continues_with_tr_init_1`, `tools/reference/chain_cycles.py` |
| A-25 | `COLDSTART ≥ 1` turns FV/MV decisions, CV set points and measurement terms off for that solve (hw_HIV.py: APMonitor objective 0) and is reset to 0 after success; `COLDSTART = 2` also starts the full solve from an interval-by-interval solve (`gekko_rs_solvers::sequential`), which changes only the starting point | global.rst | `test_coldstart_turns_decisions_off`, `test_coldstart_drops_measurement_terms`, `sequential_start_is_the_implicit_euler_solution` |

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
VALUE arrays, which hold the previous solution, plus the state the adapter keeps (the IMODE 5
measurement windows, `m._gekko_rust_meas`, and the IMODE 6 TR_INIT = 1 trajectory starts,
`m._gekko_rust_tr`). On a solve with `CYCLECOUNT ≥ 1` in a dynamic mode:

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
7. **IMODE 6, CV without set-point terms** (STATUS = 0): its MEAS becomes its value at `t_0`, with
   BIAS 0 (hw_NMPC.py: Ca(t_0) equals each cycle's MEAS in APMonitor's solution, while the
   controlled T keeps its shifted value and gets a BIAS).
8. **IMODE 6, MV decision with FSTATUS = 1** (the default): `u(t_0)` is not shifted; it keeps the
   last measured value, which is its value at the first solve until a MEAS arrives (hw_NMPC.py:
   Tc(t_0) = 300 = LSTVAL on every cycle). With FSTATUS = 0, `t_0` shifts like the other points
   (mpc_closedloop.py, hw_LMPC.py, mpc_nonlinear.py set FSTATUS = 0).
9. **IMODE 6, TR_INIT = 1** (A-28): the reference trajectories of SP, SPHI and SPLO start at
   `y(t_0) + BIAS` on the first two solves and after a cold start (COLDSTART ≥ 1), as TR_INIT = 2
   does on every solve. On later solves they continue from where the previous solve's
   trajectories were at the new `t_0` (their values at `t_s`, TIME_SHIFT `s`, in the same
   collocation discretization; the adapter keeps them in `m._gekko_rust_tr`). See the evidence
   below this list.

**TR_INIT = 1 evidence (A-28).** Re-centering at the measured value on every solve reproduced only
the first two of hw_NMPC.py's ten recorded IMODE 6 cycles (call 3: 58.11 against APMonitor's 12.55).
Holding everything else fixed and solving for the trajectory start that reproduces each recorded
objective gave starts that follow `r_{k+1}(t_0) − 310 = 0.9048724 (r_k(t_0) − 310)` from call 3 to
call 10 (ratios 0.9048722 to 0.9048726). 0.9048724 is the NODES = 3 collocation step of
`τ r' + r = target` for `h/τ = 0.1` that the Rust path already uses inside a horizon (A-18); the
exact exponential (0.9048374) misses by 7e-4 to 6e-3. mpc_nonlinear.py (NODES = 2) confirms both
the step (call 4: 13.767681 against 13.767690 with implicit Euler, 14.45 with the exponential) and
the second solve's restart. Call by call (`tools/reference/chain_cycles.py`), hw_NMPC.py now agrees
on 10 of 10 calls (worst 7.1e-6) and mpc_nonlinear.py on 59 of 60 (one call at 1.7e-5 on an
objective of about 1e-4, where APMonitor's own value is slightly negative). Why APMonitor also
re-centers on the second solve is not documented; both references show it.

### Interior collocation nodes (A-27)

With NODES ≥ 3 the window lives at every collocation node, not only at the grid points, and the
measurement and prior terms are summed over every node after `t_0` (like the IMODE 6 set-point
terms, mpc-option-semantics.md part 3). Each node has a measurement slot and a prior slot (either
may be empty):

1. A first solve, or one after the user set the CV's values, has data at the grid points only: the
   values as measurements and priors (item 5 above for the "measurement" cell). Interior nodes are
   empty, which is why single-solve references (test_3rd_order_ODE.py, NODES = 3) match with grid
   terms alone.
2. After a solve, every slot that had a measurement or a prior takes the solution at that node as
   its prior. The adapter keeps measurements, priors and the solution at every node
   (`m._gekko_rust_meas`).
3. The next solve moves all slots TIME_SHIFT intervals toward `t_0`. In each new interval the grid
   point repeats the last measurement and takes the previous solution at `t_N` as its prior; an
   interior node copies the measurement and prior of the grid point before it (data are held over
   an interval like a parameter, A-15). A MEAS that applies then replaces the measurement at
   `t_{N−FDELAY}`.

This was found from mhe_example.py (NODES = 3, EV_TYPE = 1, 50 cycles): with only one decision (UA)
the recorded trajectory is a function of UA, so the interior node values at APMonitor's point
follow from a Rust simulation at APMonitor's UA (grid points agree to 2e-7). Evaluated at those
points, the rule above gives every recorded objective to 3.5e-5 relative; grid-only terms miss by
up to 219 (call 6), and the steady phase (calls 7–50) also fixed the interior measurement as the
value held from `t_{k−1}` (5e-6 against 61 for the value at `t_k`). The empty first-solve cell
explains calls 2–6: it carries no prior into the interval after it as it moves toward `t_0`.
Solved call by call (`tools/reference/chain_cycles.py`), all 50 calls agree with APMonitor
(objective within 3.4e-5, UA within 1.5e-7). Not covered by a reference: a cycle without a new MEAS
(the last measurement is repeated, as before).

## IMODE 2 with a new number of rows (A-34)

`gekko.brain` learns with IMODE 2 on the training rows, then `think` solves again on new inputs with
every weight's STATUS set to 0. GEKKO writes only the changed arrays (the new input), so the weights
and the output keep the training length. The Rust path takes the rows from the changed arrays; an
unchanged array of another length gives an FV its one value on every row and a variable its first
value as a guess, and a CV gets no measurements. With APMonitor's own weights the 100 predictions
of `test_regression.py` call 2 equal the network evaluated in numpy and APMonitor's PRED. APMonitor
still reports an objective (12.42) whose formula we could not find from the stored rows; the
Rust objective is 0 (no measurement terms), so that call is compared on values only.

## Not supported yet (rejected before solving)

`EV_TYPE = 3`, fractional `FSTATUS`, `PSTATUS ≠ 1`, MEAS in steady-state modes, on an SV, on an FV
decision or on an IMODE 5 MV decision, and IMODE 7–9 by shooting ([shooting.md](shooting.md)).
