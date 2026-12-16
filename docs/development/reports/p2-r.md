# P2-R report: APMonitor reference fixtures and first agreement check

**Date:** 2026-11-22 · **Status:** both reference backends frozen and compared: `local`
(bundled `apm.exe`, `remote=False`) and `remote` (GEKKO's public APMonitor server,
`remote=True`, run with the owner's approval). Machine: Windows 11 x86-64, Python 3.12,
GEKKO 1.3.3.

## Headline

- **Local reference backend is APMonitor 1.0.3 with APOPT 1.0 and IPOPT 3.14.20 using
  MA27, not MUMPS.** IPOPT's own banner says `running with linear solver ma27`, and when a
  script asks for `linear_solver ma97` it lists `ma27` and `custom` as the only valid
  settings. So on Windows the bundled `apm.exe` offers no MUMPS. Each fixture records the
  linear solver from the log; it is never assumed.
- **Remote reference backend is APMonitor 1.0.3 with APOPT 1.0 and IPOPT 3.14.20 using MA57**
  (HSL). It rejects `linear_solver ma97` too, so neither backend has MA97.
- **Both linear solvers give the same answers.** Every IPOPT model agrees between MA27 (local)
  and MA57 (remote) within A-13. The only local-vs-remote differences are 4 APOPT runs on the
  nonconvex multi-start models (2 solve remotely but fail locally, 1 lands on 936 instead of 951,
  1 on 0 instead of 3.9866), so the APOPT builds differ slightly.
- **Drop-in rate: 152/212 (72%) against local, 154/212 (73%) against remote** of in-scope corpus models match
  (roadmap §6 definition, A-13 tolerances). [Full table](../../compatibility/reference-agreement.md).
- **All 22 test models that the reference solves match**, and the 2 infeasible ones fail on
  both sides. That covers HS071/6/21/35, Rosenbrock, the IMODE 1 square systems (A-10), the
  FV STATUS cases (A-11) and a maximized objective, each with APOPT and IPOPT.
- Outside the two multi-start files, every model Rust compiles agrees with the reference or
  beats it: 22 match; 2 solve in Rust where local IPOPT refuses the script's `ma97` option;
  1 nonconvex model where Rust finds a lower local optimum (−1.0 vs −0.25).

## What disagrees, and why

Counts are against `local`; the remote column is in the
[full table](../../compatibility/reference-agreement.md) and differs only in the multi-start rows.

| Verdict | Models | Where | Reading |
|---|---|---|---|
| match | 148 | all | |
| same objective, other point | 4 | rosenbrock_ndim | APOPT stops at f ≈ 5e-8, x ≈ 1.2e-4 from (1,…,1); Rust reaches f ≈ 1e-16. Only the point tolerance fails |
| reference point fails KKT | 12 | rosenbrock_ndim | APOPT reports success at f ≈ 3.98662, near the known non-global minimum of the n-dimensional Rosenbrock function close to x₁ = −1, but the independent check measures relative stationarity 8e-4 to 1.3e-2 there (limit 1e-4). Rust converges to the global minimum f = 0 from the same starts |
| different local optimum (Rust lower) | 8 | Global_Optimization 6, rosenbrock_ndim 1, Optimization_Introduction 1 | nonconvex; both points pass the KKT check |
| different local optimum (reference lower) | 2 | Global_Optimization | nonconvex; APOPT finds 936, Rust 951 |
| Rust fails, reference solves | 5 | Global_Optimization | `line_search_failed` / `max_iterations` from poor starts: the Phase 4 restoration acceptance set |
| both fail | 9 | Global_Optimization | APOPT also fails from these starts |
| Rust solves, reference fails | 2 | the HS071 cell of the two "18 examples" notebooks | script sets `linear_solver ma97`, which the local IPOPT rejects; written for the remote server |
| blocked in Rust | 22 | | `conn.alias` 10, `entity.integer` 10, `obj.sum` 4, others ([table](../../compatibility/reference-agreement.md)) |

Under the roadmap rule a model that disagrees counts as a failure, so the 22 non-matching
models where Rust found an equal or lower objective (12 + 8 + 2) are **not** in the 72%.

## Finding: the Phase 3 corpus harness undercounts models

`tools/corpus/harness.py` counts solves per model with `id(self)`. CPython reuses the id of a
collected model, so a new model built in a loop looks like a second solve of the previous one
and is dropped. The reference harness uses a serial number instead and finds **212** in-scope
models where the Phase 3 run found **107** (for example `rosenbrock_ndim.py`: 100 vs 7, capped by
`MAX_SOLVES = 100`). The agreement numbers above use the corrected set. `harness.py` itself
is not changed here: its runner needs Linux (`resource`, `unshare`), so `drop-in.md` could not be
regenerated on this machine.

## Implemented

- `tools/reference/run_reference.py` and `ref_harness.py`: the separately labelled
  reference environment of ADR-0011. Every model runs through stock GEKKO with
  `remote=False` (only the bundled `apm` executable may start, sockets blocked) or
  `remote=True` (subprocesses blocked). `GEKKO.solve` is wrapped, not replaced:
  `gekko_rust.inspect` captures the raw model just before APMonitor solves it, so Rust later
  solves the identical problem. GEKKO leaves `APPSTATUS = 1` and `OBJFCNVAL = 0` in place when a
  solve never produces results; the harness clears them first, and a success also needs
  APMonitor's own `Successful solution` line in that solve's log.
- Remote robustness, all found during the run:
  - GEKKO's remote `cmd` only prints the server's solver stream when `disp=True`, so the
    harness captures that thread's prints.
  - The server keys a session by client IP and model name. Concurrent uploads from the threaded
    multi-start notebook mixed models: the logs showed "Duplicate found: v3", and results were
    loaded from another model while GEKKO reported success. So remote solves are serialized and
    each attempt gets a fresh session name.
  - Transport and server-session errors ("server unreachable", "Insufficient Model",
    "Duplicate Names") are retried up to 4 times; solver outcomes never are. In the final run,
    13 of 236 solves needed a second attempt (recorded per model as `attempts`).
- `tools/reference/test_models.py`: 12 test-suite models × {APOPT, IPOPT}.
- `tools/reference/compare_rust.py` → `docs/compatibility/reference-agreement.md` and
  `tests/fixtures/reference/rust-agreement.json`. It never runs APMonitor.
- `tests/fixtures/reference/{local,remote}/`: 28 fixture files each plus `index.json` with the spec §15.2
  fields: model, GEKKO and APM versions, IMODE, raw model (initial values, parameters and
  options), solver options, solver and linear solver, every entity value, objective,
  status, iterations, solve and wall time, and IPOPT's unscaled KKT measures when IPOPT ran.
  Each fixture also has an independent feasibility and stationarity check of the reference
  point, evaluated by the Rust frontend with finite differences and labelled as such.
- `tests/python/test_reference_agreement.py`: fixture well-formedness, test models must
  match, corpus agreement must not regress. No APMonitor.
- `tests/python/test_solve.py`: `patch --binary`. Git for Windows' `patch` stripped the CRLF
  context lines of the GEKKO patch, so the two patch tests errored on Windows.

## Tests executed (Windows 11, real output)

```
$ cargo fmt --all -- --check && cargo clippy --workspace --all-targets -q -- -D warnings
(clean)
$ cargo test --workspace -q
2 + 8 + 13 + 14 + 2 + 6 + 11 passed, 0 failed
$ python -m pytest tests/python -q
883 passed, 3 warnings in 7.32s
$ ruff check --select E4,E7,E9,F python tests tools
All checks passed!
```

The venv has ruff 0.17.6, whose larger default rule set flags about 40 existing issues across
the repository, so the check above uses the earlier default rules. `ruff format --check` wants
one existing line in `tools/corpus/scan_static.py` changed; that file was left alone.

## Fixture size

4.8 MB in total for both backends. `test_summations.py` (5,000 intermediates, 1.1 MB) and `rosenbrock_ndim.py`
(0.5 MB) are written as compact JSON; files below 200 kB are indented for review.

## Open

1. Regenerate `drop-in.md` on Linux with the id fix applied to `tools/corpus/harness.py`.
2. A-12 (RTOL/OTOL) is still unresolved. The comparison shows APOPT stopping looser than
   its stated 1e-6 on rosenbrock_ndim, so APMonitor's tolerance is not on the same scaled KKT
   error.
