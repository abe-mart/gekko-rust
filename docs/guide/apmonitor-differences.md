# Differences from APMonitor

`gekko_rust` is a drop-in backend for GEKKO 1.3.3: you keep your GEKKO model and set
`m.options.SOLVER_EXTENSION = "RUST"`. The model is solved in Rust and the results are written
back into the same GEKKO objects. APMonitor is never started and no server is contacted. This
page lists what is the same, what differs, how agreement is measured, and the known limitations.

## What is the same

- **Model semantics.** Your model, equations, objectives, options and objects mean what they mean
  in GEKKO. The option semantics, defaults and object formulas were taken from GEKKO and APMonitor
  documentation and checked against recorded APMonitor runs (frozen reference results).
  Where an APMonitor behaviour had to be inferred, the
  [integration contracts](../compatibility/gekko-1.3.3-integration-contracts.md) (section 13) say
  how.
- **Results are written back the same way.** After a successful solve every variable, parameter and
  intermediate has `VALUE` as a list (one value per time point in dynamic modes), as GEKKO's own
  `load_results` writes it. `m.options` holds `APPSTATUS`, `SOLVESTATUS`, `OBJFCNVAL`,
  `ITERATIONS` and `SOLVETIME`, and `CYCLECOUNT` is incremented, so repeated solves (MPC and MHE
  loops) work as before. Details of failures are in
  [diagnostics](diagnostics.md).
- **No files are written.** No model, data or result files (`.apm`, `.csv`, `.info`, `.dbs` and the like) are created, and nothing is read back from disk by the solve itself. The only
  files `gekko_rust` writes are the sensitivity files for `m.options.SENSITIVITY = 1`
  (`sensitivity.txt`, `apm_sens_fv.txt`, `apm_sens_mv.txt` and `apm_sens_obj.txt`), in `m.path`,
  in IMODE 1 and 3. `sensitivity.htm` and `apm_sens_A_matrix.txt` are not written.
- **Same tolerances and limits.** `RTOL`, `OTOL`, `MAX_ITER` and `MAX_TIME` are honoured. The
  Rust solver uses one tolerance, `min(RTOL, OTOL)`, on its scaled optimality error (A-12).
- **Supported modes.** IMODE 1 to 9, including `COLDSTART` 1 and 2 and cycling of IMODE 4 to 6
  through repeated `m.solve()` calls. The feature-by-feature status is in the
  [manifest](../compatibility/manifest.toml).

## What differs

| Topic | APMonitor | `gekko_rust` |
|---|---|---|
| NLP solver | APOPT, BPOPT or IPOPT, chosen by `SOLVER` | One built-in solver: a primal-dual interior-point method with filter line search and feasibility restoration ([filter-line-search.md](../numerical/filter-line-search.md)). `m.options.SOLVER` is ignored and does not raise |
| `SOLVER` / solver option strings | Passed to the solver | Only the strings the Rust solver reads are accepted (`minlp_*`, `nlp_maximum_iterations`, and in IMODE 7 to 9 the shooting and integrator options). Anything else raises `UnsupportedFeatureError` before solving, with the accepted list in `remediation` |
| Integer variables | APOPT branch and bound, or a relaxation with some solvers | Branch and bound in Rust in IMODE 1 to 6, whatever `SOLVER` says ([minlp.md](../numerical/minlp.md), ADR-0017). The search is local for nonconvex relaxations. In IMODE 7 the integrated values must come out whole. IMODE 8 and 9 reject integer variables. Search diagnostics are in `m._rust_result.minlp` |
| IMODE 7, 8 and 9 integrator | Collocation, one step per interval | By default an adaptive integrator (Radau IIA, or RK45) that gives the ODE solution, so numbers differ from APMonitor's by APMonitor's collocation error. `m.solver_options = ['integrator lobatto']` uses GEKKO's collocation with `NODES` and reproduces APMonitor's values ([shooting.md](../numerical/shooting.md)) |
| IMODE 8 and 9 objective | Summed as in IMODE 5/6 | Built from the IMODE 5/6 problem with `NODES = 2`, so objective, set-point and measurement terms are on the grid points only, not on interior collocation nodes |
| Multipliers | Reported | Reported in `m._rust_result` (`lambda_`, `z_lower`, `z_upper`). In IMODE 8 and 9 they are those of the equivalent IMODE 5/6 problem; in IMODE 7 they are zeros. IMODE 8 and 9 also report costates in `m._rust_result.costates` ([shooting-pins.md](../numerical/shooting-pins.md)) |
| `m.cspline` | APMonitor's spline | `set_cspline(m, "apmonitor")` (the default) builds the spline APMonitor 1.0.3 builds, so results match. With unequally spaced data its first derivative jumps at the data points. `gekko_rust.set_cspline(m, "natural")` selects the textbook natural cubic spline with continuous first and second derivatives, which is what GEKKO's docstring describes. For equally spaced data the two are identical (A-29, [object-data.md](../numerical/object-data.md)) |
| `m.pwl` | Adds objective terms `Σ|x - x_i|` over the interior break points | The exact piecewise-linear function with no added terms. Values agree; the reported objective differs by APMonitor's extra terms (A-32) |
| `m.bspline(..., data=True)` | A least-squares polynomial patch whatever `sf` is, and crashes on many grids | The documented Dierckx smoothing fit (scipy `RectBivariateSpline`); equal to APMonitor where the documented fit is that patch (A-40) |
| `m.vsum` | Accepted in steady state; stops on a time horizon | Accepted in IMODE 1 to 3 only; rejected on a time horizon, where local APMonitor 1.0.3 also stops (A-37) |
| `m.sign2` | Its own internal objective | The documented MPEC form. The trajectory agrees, the objective value differs (A-21, `test_if2.py`) |
| `GEKKO(remote=True)` | Solves on the APMonitor server | Rejected before solving: the constructor has already contacted the server |
| `m.Raw`, chemical compounds, other object types, `m.sysid`, `gekko.ML` | Supported | Rejected before solving by name |
| `SCALING` | Variable scaling | Ignored. Only the objective is scaled internally, so scale badly conditioned models yourself |
| IMODE 4 start | Solves the model from GEKKO's starting point | Same, but if that ends `locally_infeasible` the solve is repeated once from the interval-by-interval start of `COLDSTART = 2`, never changing the problem (A-31). The retry is reported in the log and in `m._rust_result.retry` |
| Square systems | n/a | A simulation whose line search fails after reaching a feasible point counts as converged when the system has as many unknowns as equations ([filter-line-search.md](../numerical/filter-line-search.md) section 6) |
| Initial values outside bounds | Moved to the nearer bound | The same (A-19) |
| Strict inequalities (`<`, `>`) | n/a | Treated as `<=` and `>=` (A-1) |
| Time derivatives in IMODE 1 to 3 | `$x` is zero in steady state | The same (A-48) |
| Web and file options | `WEB`, `CSV_READ`, `DBS_WRITE`, `SPECS`, `STREAM_LEVEL` and similar | Not applicable: no files or web interface exist, so these have no effect |

The Rust solver is a different algorithm from APOPT and IPOPT. For convex problems and problems
with a unique optimum it ends at the same point. For nonconvex problems it can end in a different
local optimum, as APOPT and IPOPT also differ from each other (about 1e-5 on one test problem).

## How agreement with APMonitor is measured

Agreement is measured against frozen results from real APMonitor runs, never against a live
APMonitor: the references were captured once, on Windows with GEKKO 1.3.3 and APM 1.0.3, with the
local solver (APOPT and IPOPT) and with the remote server (IPOPT with MA57) (ADR-0011). The corpus
is the set of public GEKKO example scripts.

**Match.** A solve matches when the objective is within `1e-5 * (1 + |f_ref|)` and every decision
variable is within `1e-4 * (1 + |x_ref|)` of the reference (A-13). For dynamic modes, every variable
at every time point is within `1e-4 * (1 + |ref|)`.

**The pass rule.** An answer that is as good as or better than APMonitor's counts as a pass. Only a
worse answer is a failure. "As good or better" means a match, or a Rust answer that passes an
independent optimality check (feasibility and first-order stationarity computed with finite
differences) and is at least as good: a lower local optimum, a lower objective where the reference
point fails that check, a feasible answer where the reference failed, or, for IMODE 4, a trajectory
that violates the model equations less. Both counts are reported: *agree* and *as good or better*.

**Multi-start problems.** Scripts that solve the same problem from several starting points and keep
the lowest objective are compared on that selection, not start by start. The best answer is what
counts. For example, `Global_Optimization.ipynb` has 64 starts: Rust solved 54 and APMonitor's local
run solved 55 (remote 57), and the best objective found is 936 for all three.

**Drop-in rate.** A separate measure of whether a model runs and passes an independent optimality
check, not of agreement ([drop-in.md](../compatibility/drop-in.md)).

### Latest numbers

Corpus of upstream GEKKO examples, as of the latest runs recorded in the repository (Windows). Sources:
[drop-in.md](../compatibility/drop-in.md), [reference-agreement.md](../compatibility/reference-agreement.md)
and the roadmap summary.

| Measure | Result |
|---|---|
| Steady state (IMODE 1 and 3): drop-in, setup stripped | 197 of 210 models (94%), strict (no setup changes) 145 of 210 (69%), 3 blocked by unsupported features, 10 not converged |
| Steady state: agree with local APMonitor | 175 of 212 (83%) (170 match, 5 same objective at another point) |
| Steady state: as good or better, local / remote | 199 of 212 (94%) / 199 of 212 (94%) |
| All modes, first solve of each model, verified optimal | 270 of 291 |
| IMODE 4 (22 models): agree local / remote | 19 of 22 / 17 of 22 |
| IMODE 4: as good or better, local / remote | 22 of 22 / 22 of 22 |
| IMODE 6 (37 local, 34 remote models): agree local / remote | 34 of 37 / 30 of 34 |
| IMODE 6: as good or better, local / remote | 35 of 37 / 32 of 34 |

IMODE 2 and 5 have fewer models and are in the all-modes row.
Recorded cycling runs (repeated solves of IMODE 4, 5 and 6, compared call by call with local
APMonitor) agree on most calls: for example 60 of 60 for `hw_LMPC`, 50 of 50 for `mhe_example` in
IMODE 4 and 19 of 50 for `mpc_closedloop` (worst relative difference 4.3e-5; see the
[phase 7 report](../development/reports/phase-7.md)).

When Rust and APMonitor end at different points with the same objective, the problem generally does
not have a unique optimum (bang-bang or singular controls, flat directions). That is counted as
"same objective, other point".

## Performance

GEKKO-RS is usually much faster end to end, because it writes no files and starts no process,
and its solver is faster on the models measured. Full numbers and method: [Performance](performance.md).

The exception is shooting. IMODE 7 to 9 integrate the model and its sensitivities repeatedly, so
they are typically 10 to 20 times slower than the IMODE 4 to 6 solve of the same model (on a
41-point control example: 0.03 s for IMODE 6, 0.30 s for IMODE 9 by single shooting and 0.63 s by
multiple shooting), and hard shooting problems can take minutes. If you only need a dynamic
simulation or optimization, IMODE 4 to 6 are the fast path.

## Known limitations

Written from the latest phase reports and the roadmap's open items. Where a list in an older report
is out of date it is omitted.

**Modes and features**

- Not supported, rejected before solving: `m.Raw`, chemical compounds, other object types (the
  chemical library), `m.sysid`, `gekko.ML`, `GEKKO(remote=True)`, and `SV.MEAS`.
- The output attributes `MV.NEWVAL`, `FV.NEWVAL`, `MV.NXTVAL`, `MV.PRED`, `CV.PRED` and `CV.MODEL`
  are not written; read the solution from `.value` (for example `u.value[1]` for the first move).
- `m.vsum` on a time horizon (IMODE 4 to 9) is rejected. Integer variables in IMODE 8 and 9 are
  rejected.
- `MEAS` where no APMonitor behaviour could be measured stays rejected (steady state, SV, some
  decision cases); the diagnostic says `set <name>.VALUE instead of MEAS`.
- Sensitivity output (`SENSITIVITY = 1`) works in IMODE 1 and 3 only.
- `state_space(..., discrete=True)` is rejected (continuous time only), and `state_space` is for dynamic modes only.
- Pins (fixed values at a grid point) at an interior collocation node are rejected under shooting
  (IMODE 7 to 9, `NODES > 2`).

**Solver behaviour**

- There is no global optimization. Nonconvex problems end in a local optimum that can differ from
  APMonitor's; use several starts and keep the best.
- Integer problems: the search is exhaustive only for convex relaxations; `unresolved` in
  `m._rust_result.minlp` tells you if nodes were left unresolved.
- GEKKO's `SCALING` is ignored. A badly scaled problem can stall: the second solve of `hw_HIV` (an
  IMODE 5 fit whose Jacobian rows span 1e-7 to 1e8) does not converge from its start, although it
  converges in 11 iterations from APMonitor's own point. Scaling variants were tried and shelved.
- A tolerance well below 1e-6 may not be reachable on badly scaled models.
- A periodic MV that starts on a bound with the objective pushing against it can make the
  interior-point method diverge.
- Some shooting problems do not converge (examples in the
  [shooting reports](../development/reports/shooting-block-hessian.md): a fishing-optimization
  problem and two of the Energy Dispatch problems, `max_iterations` or `line_search_failed`).
  RK45 rejects many steps at the start of each interval in IMODE 8 sensitivities (correct results,
  wasted work).
- Ctrl-C does not interrupt a running Rust solve; it takes effect when the solve returns. Set
  `m.options.MAX_TIME` to bound a long solve.

**Differences you may see in the numbers**

- Different local optimum or different point at the same objective (see above).
- `pwl` and `sign2` objective values differ from APMonitor's (the points agree).
- Energy_Dispatch (IMODE 6) has one model where APMonitor's reported objective is lower by
  about 1e-3 than the value of the trajectory both solvers found; not explained yet.
- `hw_reservoirs` (IMODE 4) differs from APMonitor only in a variable defined by `v12^2 = 0`, where
  both solvers stop within tolerance of zero and Rust's equation residual is smaller.
- On a recorded IMODE 5 call sequence, APMonitor's objective on the second `test_regression` call
  could not be reproduced, so only the values are compared there.

**Platform and packaging**

- GEKKO-RS has been built, tested and measured on Windows and Linux. The CI workflow covers
  Linux, Windows and macOS but has not yet run on GitHub, so macOS is unverified, and there are
  no published wheels.
- Only GEKKO 1.3.3 is supported; other versions raise `UnsupportedGekkoVersion` unless
  `GEKKO_RUST_ALLOW_UNTESTED_GEKKO=1` is set.
