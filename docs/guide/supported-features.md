# Supported features

This page lists which GEKKO 1.3.3 features run on the Rust path (`m.options.SOLVER_EXTENSION = 'RUST'`), and what happens to the ones that do not. The Rust backend never starts APMonitor, so a feature either runs in Rust, is accepted and ignored on purpose, or is rejected before any solving starts.

The complete machine-readable list is [`manifest.toml`](../compatibility/manifest.toml). It has 170 entries, each with an id, a status, a note and the tests that back it. This page is a readable summary of it. The `feature` field of every diagnostic from `gekko_rust.check` is one of these ids.

## What the statuses mean

The manifest uses five statuses. This page uses plain words for them.

| Manifest status | Plain words on this page | Meaning |
|---|---|---|
| `supported` | Supported | Implemented, and its acceptance tests pass. |
| `supported-limited` | Supported with limits | Implemented and tested, with a stated limit (a mode, a missing sub-feature, or a known difference from APMonitor). |
| `unsupported` | Rejected before solving | The model is refused up front with `UnsupportedFeatureError`. Nothing is solved and nothing is silently approximated. |
| `not-applicable` | Not applicable | Meaningless for this backend (web interface, CSV and database file options). Setting it does no harm and has no effect. |
| `experimental` | (unused) | Reserved for opt-in features with incomplete tests. No entry uses it today. |

Almost every entry in the manifest is "supported with limits", because the limit is often just "this is the Rust interior-point method, not APOPT or IPOPT", or "a local optimum". Read the one-line limit, not only the status.

## Entities and variable types

| Feature | Status | Limit |
|---|---|---|
| `m.Const`, `m.Param`, `m.Var`, `m.Intermediate`, `m.Array` | Supported with limits | Scalar values and bounds only. A symbolic or array bound (`lb`/`ub`) is rejected as invalid. Bounds are strict: iterates stay inside them. |
| `m.FV` | Supported with limits | With `STATUS=1`, one decision value (over the whole horizon in the dynamic modes) in IMODE 2, 3, 5, 6, 8 and 9. A fixed value in IMODE 1, 4 and 7. |
| `m.MV` | Supported with limits | IMODE 1 and 3: an FV (a decision when `STATUS=1`; `DMAX` is a move limit; `DCOST`/`COST` have no effect). IMODE 4 and 7: an input trajectory. IMODE 5, 6, 8 and 9: a decision trajectory when `STATUS=1`. |
| `m.SV` | Supported with limits | A plain variable in IMODE 1 and 3, a state variable in IMODE 2 and 4 to 6. |
| `m.CV` | Supported with limits | IMODE 3 and 6: set-point terms when `STATUS=1`. IMODE 2 and 5: fitted to measurements when `FSTATUS=1`. IMODE 4: a state variable. |
| Integer variables (`integer=True`, `int_` prefix) | Supported with limits | IMODE 1 to 6 by branch and bound (a local answer when the relaxation is nonconvex). IMODE 7 checks the integrated values are whole numbers. IMODE 8 and 9 are rejected, because GEKKO itself stops there. Never relaxed, whatever `SOLVER` says. |
| `m.Raw` (raw APMonitor text) | Rejected before solving | Never supported. |
| GEKKO's chemical library (`gekko.chemical`: compounds, thermodynamic properties, flowsheet objects) | Rejected before solving | |
| `GEKKO(remote=True)` | Rejected before solving | The constructor already contacts the APMonitor server. Create the model with `remote=False`. |

## Equations and objectives

| Feature | Status | Limit |
|---|---|---|
| `m.Equation`, `m.Equations` | Supported with limits | Equality and inequality. Strict `<` and `>` are treated as `<=` and `>=` ([A-1](../compatibility/gekko-1.3.3-integration-contracts.md)). |
| `m.Minimize`, `m.Maximize`, `m.Obj` | Supported with limits | Several objectives are summed; maximize terms are negated. |
| `x.dt()` (the `$x` derivative) | Supported with limits | Zero in IMODE 1 to 3, as APMonitor treats it ([A-48](../compatibility/gekko-1.3.3-integration-contracts.md)). Differential in IMODE 4 to 9. |
| `m.integral`, `m.periodic` | Supported | `periodic` is for dynamic modes only. |

## Functions and operators

| Feature | Status | Limit |
|---|---|---|
| `+ - * / ^`, unary `-` and `+` | Supported with limits | Domain errors (`log(0)`, `sqrt(-1)`, division by zero) are reported, never replaced by zero. |
| `exp`, `log`, `log10`, `sqrt` | Supported with limits | As above. |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh` | Supported with limits | |
| `m.acosh`, `m.asinh`, `m.atanh` | Supported with limits | GEKKO expands these to `log`/`sqrt` text; no special handling. |
| `erf`, `erfc`, `sigmd` | Supported with limits | `sigmd` is the logistic function. |
| `abs()` | Supported with limits | Not differentiable at 0 (derivative taken as 0 there); use `m.abs2` or `m.abs3` for a guaranteed treatment. |

## GEKKO objects

| Object | Status | Limit |
|---|---|---|
| `m.sum` | Supported with limits | Lowered to the equation `y = x[1] + ... + x[n]`. |
| `m.vsum` | Supported with limits | IMODE 1 to 3 only. On a time horizon it is rejected, where APMonitor 1.0.3 also stops ([A-37](../compatibility/gekko-1.3.3-integration-contracts.md)). |
| `m.max2`, `m.min2`, `m.abs2` | Supported with limits | Solved as exact complementarity conditions, not APMonitor's penalty form. The answer is exact to about the square root of the barrier parameter when inputs are free. Not available in IMODE 7 to 9. See [complementarity](../numerical/complementarity.md). |
| `m.sign2`, `m.if2` | Supported with limits | APMonitor adds an objective term for `sign` that is not reproduced, so `OBJFCNVAL` can differ while the trajectory agrees. |
| `m.abs3`, `m.max3`, `m.min3`, `m.sign3`, `m.if3`, `m.sos1` | Supported with limits | GEKKO builds these from binary variables, so they follow the integer-variable limits (IMODE 1 to 7). |
| `m.pwl` | Supported with limits | Exact piecewise-linear function. APMonitor's added objective terms are not reproduced, so `OBJFCNVAL` differs. With a free input, the segment form can give local optima. Not in IMODE 7 to 9 with a free input. |
| `m.cspline` | Supported with limits | APMonitor's cubic spline, continued by its end pieces outside the data. `gekko_rust.set_cspline(m, 'natural')` selects the natural C2 spline instead. Repeated x values are rejected. |
| `m.bspline` | Supported with limits | Clamped outside the knot span. With `data=True` it uses Dierckx's smoothing fit (equal to SciPy's `RectBivariateSpline` on the same knots). APMonitor ignores the smoothing factor and can crash on many grids, so answers can differ from APMonitor when the factor asks for interior knots. |
| `m.axb`, `m.qobj` | Supported with limits | Checked against APMonitor in IMODE 3. In dynamic modes the rows or term apply at every time point; that is not checked against a reference. |
| `m.state_space` | Supported with limits | Continuous time only (`discrete=True` is rejected). Dynamic modes only. |
| `m.arx`, `m.delay` | Supported with limits | IMODE 4 to 6 with `NODES=2` (APMonitor needs the same). Not in IMODE 7 to 9 or steady state. History before `t_0` is zero. |
| `Connection(a, b)` between two `m.Var` | Supported with limits | Steady state: the second variable becomes an alias of the first and keeps its own bounds. Parameters, FV, MV, SV and CV connections stay unsupported. |
| `Connection(a, value)`, `fix_initial`, `free_initial`, `fix_final`, `free_final` | Supported | |
| Connections by position (`p(i).n(j).x`), `m.free` | Supported with limits | Dynamic modes only. A tie with a position on one side needs an FV on the other. `m.free` over the horizon on an FV or MV is rejected. In IMODE 2 fix, free and position connections are rejected. |
| `m.sysid`, `gekko.ML`, and other object types (for example the chemical library's `Feed`, `Mixer`, `thermo_*`) | Rejected before solving | Rejected by name. |

## Modes

Every IMODE from 1 to 9 runs on the Rust path. Any other value is rejected (`IMODE=<n> is not supported yet (supported: 1 to 9)`). How each mode is solved, with its options and limits, is on the [modes](modes.md) page.

| IMODE | Name | Status |
|---|---|---|
| 1 | Steady-state simulation | Supported with limits |
| 2 | Steady-state estimation (parameter update) | Supported with limits |
| 3 | Steady-state optimization | Supported with limits |
| 4 | Dynamic simulation | Supported with limits |
| 5 | Dynamic estimation (MHE) | Supported with limits |
| 6 | Dynamic control (MPC) | Supported with limits |
| 7 | Sequential dynamic simulation | Supported with limits |
| 8 | Sequential dynamic estimation | Supported with limits |
| 9 | Sequential dynamic control | Supported with limits |

## Options

Option names below are the `m.options.*` attributes.

| Option | Status | Limit |
|---|---|---|
| `IMODE` | Supported with limits | 1 to 9 (see above). Must be a number, not text. |
| `NODES` | Supported with limits | 2 to 6 collocation points per interval (default 2). |
| `TIME_SHIFT` | Supported with limits | Repeated solves of dynamic modes: values you did not set move `TIME_SHIFT` steps toward `t_0`. APMonitor rounds the carried values to about 9 digits; Rust does not. |
| `CTRL_HOR`, `CTRL_TIME`, `PRED_HOR`, `PRED_TIME` | Supported with limits | No effect. `m.time` sets the horizon, as in APMonitor. |
| `CV_TYPE`, `MV_TYPE`, `MV_STEP_HOR`, `MV_DCOST_SLOPE`, `CV_WGT_SLOPE`, `EV_WGT_SLOPE` | Supported | IMODE 6 (and 5 for `EV_WGT_SLOPE`). `CV_WGT_SLOPE` and `EV_WGT_SLOPE` were measured from APMonitor ([A-42](../compatibility/gekko-1.3.3-integration-contracts.md)). |
| `CV_WGT_START` | Supported with limits | IMODE 6. No reference model sets it; checked against a closed form only. |
| `EV_TYPE` | Supported with limits | 1 (absolute error with `MEAS_GAP` dead band) and 2 (squared error). 3 is rejected. |
| `MAX_ITER` | Supported | Reaching the limit is a failure. |
| `MAX_TIME` | Supported with limits | Wall-clock seconds, checked once per iteration. |
| `RTOL`, `OTOL` | Supported with limits | The solver stops when the scaled KKT error is below `min(RTOL, OTOL)`. This is not APMonitor's exact definition. |
| `COLDSTART` | Supported with limits | 1 or 2 turns decisions, set points and measurement terms off for one solve and resets to 0 after success. 2 also starts from an interval-by-interval solve. |
| `SOLVER` | Not applicable | Ignored. There is one built-in NLP solver. A numeric `SOLVER` does not raise. |
| `SOLVER_EXTENSION` | Supported | `'RUST'` (case-insensitive), through the patch or `gekko_rust.install_extension()`. There is no fallback to APMonitor. |
| `SENSITIVITY` | Supported with limits | `SENSITIVITY=1` in IMODE 1 and 3 writes `sensitivity.txt`, `apm_sens_fv.txt`, `apm_sens_mv.txt` and `apm_sens_obj.txt` to `m.path`. `sensitivity.htm` and `apm_sens_A_matrix.txt` are not written. Other modes are rejected. |
| `SCALING`, `REDUCE`, `SEQUENTIAL` | Supported with limits | Accepted, no effect. The solver scales only the objective internally and performs no presolve. IMODE 7 to 9 are the sequential modes. |
| `DIAGLEVEL` | Supported with limits | Accepted. APMonitor diagnostic files are not written. |
| `WEB`, `WEB_MENU`, `WEB_REFRESH`, `WEB_PLOT_FREQ`, `CSV_READ`, `CSV_WRITE`, `DBS_READ`, `DBS_WRITE`, `DBS_LEVEL`, `WSL_EXE`, `SPECS`, `STREAM_LEVEL` | Not applicable | APMonitor file, web and platform options. |
| `APPSTATUS`, `SOLVESTATUS`, `OBJFCNVAL`, `ITERATIONS`, `SOLVETIME` | Supported | Written after the solve. Status is 1 on success and 0 on failure. `SOLVETIME` is time in the Rust solver only. `CYCLECOUNT` is incremented on success. |
| `m.solver_options` | Supported with limits | Only APOPT's `minlp_*` keys and `nlp_maximum_iterations` (IMODE 1 to 6), and the shooting keys (IMODE 7 to 9). Any other string is rejected by name. IPOPT options such as `linear_solver` are not forwarded. See [modes](modes.md) and [options](options.md). |

Per-variable options (MV, CV and FV attributes):

| Group | Status | Limit |
|---|---|---|
| MV: `STATUS`, `LOWER`, `UPPER`, `DMAX`, `DMAXHI`, `DMAXLO`, `DCOST`, `COST`, `MV_STEP_HOR` | Supported | `DMAX` is also an IMODE 3 move limit measured from the MV value. |
| CV: `STATUS`, `SP`, `SPHI`, `SPLO`, `TAU`, `WSP`, `WSPHI`, `WSPLO`, `WMODEL` | Supported | IMODE 3 and 6. If `SP` is unset it defaults to the CV's declared value, as in APMonitor. `SPLO`/`SPHI` are used as a band only when both are set. `TAU` gives the reference trajectory `tau*r' + r = SP`. |
| CV: `TR_INIT`, `TR_OPEN`, `FSTATUS`, `FDELAY`, `BIAS`, `WMEAS`, `MEAS_GAP`, `MEAS` | Supported with limits | `TR_OPEN` is checked against a closed form only. `FSTATUS` must be 0 or 1; a fraction (partial measurement update) is rejected. `MEAS` semantics depend on the mode (see [modes](modes.md#cycling-and-repeated-solves)). `WMEAS` defaults to 20 and `MEAS_GAP` to 1e-3. |
| FV: `STATUS`, `FSTATUS`, `MEAS`, `DMAX`, `LOWER`, `UPPER` | Supported with limits | Same `FSTATUS` and `MEAS` rules. `MEAS` on an FV decision (`STATUS=1`) is rejected outside IMODE 4. |
| MV: `FSTATUS`, `MEAS` | Supported with limits | Same rules. |
| `SV.MEAS` | Rejected before solving | |
| Output attributes `MV.NEWVAL`, `FV.NEWVAL`, `MV.NXTVAL`, `MV.PRED`, `CV.PRED`, `CV.MODEL` | Not written | They keep the value GEKKO gave them (`NEWVAL` stays `None`). Read the solution from `.value` instead, for example `u.value[1]` for the first MV move. |

## Not supported yet

These raise `gekko_rust.UnsupportedFeatureError` (or `ModelError` for an invalid model) before the solver starts. The message begins with the error kind and names the feature, with a hint when one is known, for example:

```text
UnsupportedFeature: raw APMonitor text (m.Raw) is never supported [raw line 1]
```

`gekko_rust.check(m, purpose="solve")` lists every such problem without solving. Each item carries a `feature` field with the manifest id.

| What you use | Error text starts with | What to do |
|---|---|---|
| `m.Raw(...)` | `raw APMonitor text (m.Raw) is never supported` | Rewrite with `m.Equation`. |
| Compounds | `chemical compounds are not supported` | None. |
| `GEKKO(remote=True)` | `GEKKO(remote=True) models are rejected ...` | Use `GEKKO(remote=False)`. |
| `IMODE` outside 1 to 9 | `IMODE=<n> is not supported yet (supported: 1 to 9)` | |
| Integer variables in IMODE 8 or 9 | `integer variables are not supported in IMODE <n> (GEKKO itself stops there with APMonitor ...)` | Use IMODE 6 (or 5), or fix the integers. |
| `MEAS` on an SV, in steady-state modes, or where it has no meaning | `MEAS (measurement feedback) on this entity is not supported in IMODE <n>` | Set values instead. |
| Fractional `FSTATUS` | `FSTATUS=<f> (a partial measurement update) is not supported` | Use 0 or 1. |
| `EV_TYPE=3` | `EV_TYPE=3 is not supported (1: absolute error, 2: squared error)` | Use 1 or 2. |
| `m.state_space(..., discrete=True)` | `discrete state-space objects (m.state_space(..., discrete=True)) are not supported yet` | Use continuous time. |
| `m.arx` / `m.delay` outside IMODE 4 to 6 | `... (arx) is a discrete-time model and needs a time horizon (IMODE 4 to 6)` | |
| `m.vsum` on a time horizon | rejected in dynamic modes | Use `m.sum` or an explicit sum. |
| Fix, free or position connections in IMODE 2 | `fix, free and position connections are not supported in IMODE 2` | |
| `SENSITIVITY=1` outside IMODE 1 and 3 | rejected before solving | |
| `m.solver_options` entries the Rust path does not read | `m.solver_options entry "<text>": ...` with a hint listing the accepted keys | See [modes](modes.md#choosing-the-integrator-and-shooting-method). |
| Pins at interior collocation nodes in IMODE 7 to 9 | feature `shooting.interior_pin` | Pin at grid points only. |
| IMODE 7 with unequal numbers of freed and fixed values | feature `shooting.pins_dof` | Balance the counts. |
| IMODE 7 with a variable no equation determines | feature `shooting.free_variable` | Add the missing equation. |
| `m.max2`/`min2`/`abs2`, or `m.pwl` of a free input, in IMODE 7 to 9 | feature `shooting.complementarity` | Use IMODE 4 to 6. |
| Other GEKKO objects (`Feed`, `Mixer`, `thermo_*`, `m.sysid`, `gekko.ML`) | rejected by name | |

## Compatibility metrics

Two measurements track how well the Rust path replaces GEKKO. They answer different questions.

**Drop-in rate** ([drop-in.md](../compatibility/drop-in.md)). Of the public GEKKO example scripts in scope, how many solve in Rust with an independent check passing. The check verifies a KKT point (feasibility and first-order stationarity with finite-difference derivatives), not that Rust reproduces GEKKO's number. A different local optimum of a nonconvex model still counts. APMonitor is never run for this measurement.

**Reference agreement** ([reference-agreement.md](../compatibility/reference-agreement.md)). How close Rust gets to results frozen from real APMonitor runs (objective within 1e-5 relative and every decision variable within 1e-4 relative). "As good or better" also counts a KKT-verified Rust answer that is at least as good as APMonitor's, for example when APMonitor fails or stops at a worse point.

Latest numbers (a corpus run over every IMODE, December 2026; GEKKO's public examples at upstream commit `b18dcb72`; APMonitor references frozen on 2026-11-21 with GEKKO 1.3.3 and APMonitor 1.0.3):

| Measure | Result |
|---|---|
| Drop-in, steady state (IMODE 1 and 3), setup options stripped | 197 of 210 (94%) |
| Drop-in, strict (no change to the script needed) | 145 of 210 (69%) |
| Drop-in, all IMODEs, first solve of each model | 270 of 291 |
| Agreement with APMonitor, steady state (local references) | 175 of 212 (83%) |
| As good or better than APMonitor, steady state | 199 of 212 (94%) |
| As good or better, IMODE 4 | 22 of 22 |
| As good or better, IMODE 6 | 35 of 37 |

"Setup stripped" means scripts that need `GEKKO(remote=False)` or carry APOPT/IPOPT option strings were solved with those removed. Details, including which models are blocked and why, are in the two linked reports. The two reports are generated by the test tools, so they are authoritative if they have moved on from the numbers above.
