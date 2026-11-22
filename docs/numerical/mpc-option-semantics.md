# MV / CV / FV and horizon option semantics (math spec)

**Status:** Skeleton. Part 1 is roadmap task P1-18, part 2 is P2-S. Validated in Phase 6/7.
**Spec refs:** §10.5, §10.6, §11.2, §11.3, §12, Rule 8

## Why this exists early

Most GEKKO control options change the optimization problem itself (spec §11.2). Writing the math
down before Phase 6 forces the `ir/0` schema to represent setpoint objectives, move suppression,
rate limits, measurement handling and horizon shifting now, while changing the schema is cheap.

## Rules for this document

- Each row gives the **mathematical effect** (objective term, constraint, bound, or state update
  between solves), the IMODEs where it applies, its default when `None`, and the **evidence level**:
  - `documented`: stated in public GEKKO/APMonitor documentation (cite URL and section),
  - `assumed`: our reading, with assumption ID `A-n` in the contracts doc and a validation test,
  - `unknown`: not yet determined; Phase 6/7 cannot claim support while any row it needs is unknown.
- Never fill a row from APMonitor binaries or reverse engineering (spec §19.4). Behavioral
  comparison against frozen reference fixtures (ADR-0011) is allowed.
- Notation: horizon points `t_0 … t_N`, MV `u`, CV `y`, setpoint `sp`, dead band `[splo, sphi]`,
  `Δu_k = u_k − u_{k−1}`.

## Global options

| Option | IMODEs | Effect (math) | Default if unset | Evidence | IR representation | Test ID |
|---|---|---|---|---|---|---|
| `IMODE` | all | Selects problem class | 3 (Python default) | documented | `Mode` | |
| `NODES` | 4–9 | Collocation points per element (A-7) | 2 (Python default) | assumed | `TimeGrid.nodes` | |
| `CV_TYPE` | 5, 6, 8, 9 | 1 = ℓ₁ dead-band objective, 2 = squared error | 1 | to document | | |
| `EV_TYPE` | 5, 8 | Estimation objective form (ℓ₁ / squared) | 1 | to document | | |
| `TIME_SHIFT` | dynamic | Shift of the horizon between successive solves | 1 | to document | runtime | |
| `CTRL_HOR`, `CTRL_TIME`, `PRED_HOR`, `PRED_TIME` | 6, 9 | Horizon lengths when `m.time` is not given | 1, 60, 1.0, 60.0 | to document | | |
| `MV_STEP_HOR` | 6, 9 | MV held constant over blocks of steps | 1 | to document | | |
| `CV_WGT_START`, `CV_WGT_SLOPE` | 6, 9 | Time-varying CV weights | 0, 0.0 | to document | | |
| `MV_DCOST_SLOPE` | 6, 9 | Time-varying move-suppression weight | 0.1 | to document | | |
| `EV_WGT_SLOPE` | 5, 8 | Time-varying measurement weights | 0.0 | to document | | |

## MV options

| Option | Effect (math) | Default | Evidence | IR | Test |
|---|---|---|---|---|---|
| `STATUS` | 1: `u_k` are decision variables; 0: fixed at current values | | to document | | |
| `FSTATUS` | Feedback status: weight of `MEAS` vs model value when updating `u_0` | | to document | | |
| `MEAS` | Measured value used for `u_0` (consumed once, contracts §4.4) | | to document | | |
| `LOWER`, `UPPER` | `LOWER ≤ u_k ≤ UPPER` | ±∞ | documented in Python (`lb`/`ub`) | bounds | |
| `DMAX` | `|Δu_k| ≤ DMAX` | | to document | | |
| `DMAXHI`, `DMAXLO` | `DMAXLO ≤ Δu_k ≤ DMAXHI` (asymmetric) | | to document | | |
| `DCOST` | Objective term `DCOST · Σ |Δu_k|` or squared (depends on `CV_TYPE`?) | | unknown | | |
| `COST` | Objective term `COST · Σ u_k` | | to document | | |
| `MV_STEP_HOR` | Per-MV override of global blocking | | to document | | |
| `NEWVAL`, `NXTVAL`, `PRED` | Outputs: new value to implement, next value, predicted trajectory | | to document | result fields | |

## CV options

| Option | Effect (math) | Default | Evidence | IR | Test |
|---|---|---|---|---|---|
| `STATUS` | 1: CV contributes setpoint/dead-band objective | | to document | | |
| `FSTATUS` | Measurement feedback fraction for bias update | | to document | | |
| `MEAS` | Measurement; for IMODE 5/8 placed at end of horizon minus `FDELAY` (contracts §4.4) | | partly documented in Python | | |
| `SP` | Target (CV_TYPE 2: squared error to `SP`) | | to document | | |
| `SPHI`, `SPLO` | Dead band (CV_TYPE 1: penalize excursion above `SPHI` / below `SPLO`) | | to document | | |
| `WSP`, `WSPHI`, `WSPLO` | Weights for the above | | to document | | |
| `TAU` | Time constant of the reference trajectory | | to document | | |
| `TR_INIT` | Reference trajectory initialization mode (0, 1, 2) | 0 (Python default) | to document | | |
| `TR_OPEN` | Opening of the trajectory funnel at the start | | to document | | |
| `MEAS_GAP` | Dead band around measurement in estimation | | to document | | |
| `WMEAS`, `WMODEL` | Estimation weights on measurement and on model change | | to document | | |
| `FDELAY` | Measurement delay in steps | 0 (Python default) | partly documented in Python | | |
| `BIAS` | Additive model bias updated from measurements | | to document | | |
| `PRED`, `MODEL` | Outputs: prediction trajectory, model value | | to document | result fields | |

## FV options (estimation focus)

| Option | Effect (math) | Default | Evidence | IR | Test |
|---|---|---|---|---|---|
| `STATUS` | 1: single decision variable over the horizon | | to document | | |
| `FSTATUS`, `MEAS` | Measurement feedback for FVs | | to document | | |
| `DMAX` | Limit change from previous cycle's value | | to document | | |
| `LOWER`, `UPPER` | Bounds | ±∞ | documented | bounds | |
| `NEWVAL` | Output | | to document | | |

## Between-solve state updates (runtime)

To specify in part 2: horizon shift under `TIME_SHIFT`, which values carry over vs come from user
changes (`value.change`, contracts §4.2/§10), `MEAS` consumption, bias update, `CYCLECOUNT`.
