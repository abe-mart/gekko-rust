# Performance

This page reports measured timings of GEKKO-RS against GEKKO's default backend, APMonitor, and
explains what the numbers include. All figures come from the benchmark of 2026-12-13 (repository
commit `02931a5`), the latest run at the time of writing.

## Setup

| | |
|---|---|
| Machine | AMD Ryzen 7 5700X (8 cores, 16 threads), 32 GB RAM, Windows 11, Python 3.12.4 |
| GEKKO-RS | Release build (`lto = "thin"`), default settings: `m.solve()` with `SOLVER_EXTENSION = "RUST"` |
| APMonitor | gekko 1.3.3, `remote=False`, bundled APMonitor 1.0.3 with IPOPT 3.14 and the MA27 linear solver, `SOLVER = 3` |
| Repeats | One untimed warm-up solve, then 5 timed solves on a freshly built model each time; medians reported |

Both backends run on the same machine. GEKKO-RS is single-threaded.

## What is timed

**End to end** is the `m.solve()` call, everything a user waits for:

- **APMonitor:** writing the model, data and option files, starting the `apm` process, solving,
  and reading the result files back into GEKKO.
- **GEKKO-RS:** reading the model from GEKKO's Python objects, parsing and compiling it, solving,
  and writing the values back.

**Solver only** compares APMonitor's own reported `SOLVETIME` with the time of the Rust solve
call. It isolates the numerical work, but the two do not measure exactly the same steps, and
APMonitor reports `SOLVETIME` with millisecond resolution, which flatters neither side on the
smallest models.

## Curated models

Fifteen models chosen to cover the modes and a range of sizes. Median end-to-end time in
milliseconds; iterations are GEKKO-RS / IPOPT.

| Model | Mode | GEKKO-RS ms | APMonitor ms | Speedup | Iterations |
|---|---|---:|---:|---:|---|
| hs71 | steady state | 0.49 | 54.5 | 111× | 8 / 6 |
| rosenbrock, n = 10 | steady state | 0.73 | 57.7 | 79× | 26 / 26 |
| rosenbrock, n = 100 | steady state | 11.1 | 154 | 14× | 158 / 158 |
| bratu, n = 100 | IMODE 1 | 1.77 | 91.4 | 52× | 2 / 1 |
| bratu, n = 1000 | IMODE 1 | 13.4 | 407 | 30× | 0 / 0 |
| constrained, n = 100 | steady state | 5.95 | 163 | 27× | 15 / 22 |
| constrained, n = 1000 | steady state | 55.9 | 1,286 | 23× | 16 / 19 |
| van der Pol, 101 points | IMODE 4 | 28.2 | 140 | 5.0× | 24 / 24 |
| van der Pol, 501 points | IMODE 4 | 143 | 486 | 3.4× | 24 / 24 |
| van der Pol over [0, 20], 201 points | IMODE 4 | 191 | 558 | 2.9× | 27 / 115 |
| CSTR, 201 points | IMODE 4 | 14.9 | 109 | 7.3× | 3 / 3 |
| CSTR, 1001 points | IMODE 4 | 77.1 | 524 | 6.8× | 3 / 3 |
| Luus optimal control, 51 points | IMODE 6 | 4.31 | 83.3 | 19× | 4 / 12 |
| Luus optimal control, 401 points | IMODE 6 | 34.0 | 378 | 11× | 4 / 13 |
| tank MPC, 41 points | IMODE 6 | 3.34 | 73.2 | 22× | 12 / 11 |
| tank MPC, 201 points | IMODE 6 | 15.2 | 201 | 13× | 12 / 17 |

Objectives agree with APMonitor's to 6 or more significant figures on every model. A
sixteenth model, rosenbrock with n = 1000, is left out: both backends stop at the 250-iteration
limit.

## Whole reference corpus

Every model in the frozen APMonitor reference set (GEKKO's public examples) that both backends
solve. GEKKO-RS was run 3 times per model (median). APMonitor's side is the single wall time
recorded when the references were frozen on the same PC, so it is noisier.

| Model group | Models | End-to-end speedup (geometric mean) | Median | Solver-only speedup (geometric mean) | Total time GEKKO-RS / APMonitor |
|---|---:|---:|---:|---:|---:|
| Steady state (IMODE 1, 3) | 216 | 945× | 766× | 116× | 0.10 s / 72 s |
| Dynamic simulation (IMODE 4) | 20 | 49× | 51× | 6.6× | 0.22 s / 1.8 s |
| Optimal control and MPC (IMODE 6) | 35 | 14× | 14× | 5.2× | 1.7 s / 15 s |

- End to end, GEKKO-RS is faster on every one of these 271 models.
- Solver only, it is faster on all steady-state and IMODE 4 models, and slower on 2 of the 35
  IMODE 6 models.
- The steady-state corpus is mostly small models, where APMonitor's fixed cost of files and
  process start-up (about 50–100 ms) dominates and GEKKO-RS finishes in well under a millisecond.

## What to expect on your models

- **Small and medium models, any mode:** expect GEKKO-RS to be 10–100× faster end to end, mostly
  because nothing is written to disk and no process is started. This matters most in loops such
  as MPC, MHE, multi-start and parameter sweeps.
- **Larger models:** the advantage shrinks toward the solver-only ratio, a few times faster on
  the dynamic models measured here. Very large optimal-control problems have not been
  benchmarked recently.
- **Iteration counts** are usually close to IPOPT's, since both are interior-point methods with a
  filter line search. Individual models can differ in either direction.
- **IMODE 7–9 (shooting)** are much slower than the simultaneous IMODE 4–6 solves of the same
  model, because they integrate the model and compute sensitivities repeatedly with dense
  matrices: typically seconds where collocation takes milliseconds, and minutes on hard
  problems. Prefer IMODE 4–6 unless you need integration. See [Modes](modes.md).
- **Linear solver:** `gekko_rust.solve(m, linear_solver=...)` chooses dense or sparse
  factorization. The default switches automatically and is the right choice for nearly all
  models ([Python API](python-api.md#solve)).

## History

Geometric-mean end-to-end speedup on the models every round solved:

| Benchmark round | Commit | Steady state (203 models) | IMODE 4 (20) | IMODE 6 (34) |
|---|---|---:|---:|---:|
| 2026-12-07 | `78840ce` | 827× | 50× | 11.6× |
| 2026-12-08 | `7fb92c9` | 1011× | 36× | 10.4× |
| 2026-12-13 | `02931a5` | 1022× | 49× | 13.7× |

## Reproducing

The benchmark scripts (`run_bench.py` for the curated models, `corpus_timing.py` for the corpus)
are kept outside the repository because they need a working APMonitor installation, which this
project never installs or runs in CI. The corpus models and the frozen APMonitor results they
are compared against are in `tests/fixtures/reference/`. To time your own model, compare:

```python
import time

t = time.perf_counter()
m.solve(disp=False)                 # with and without m.options.SOLVER_EXTENSION = "RUST"
print(time.perf_counter() - t, m.options.SOLVETIME)
```

on a freshly built model each time, after one warm-up solve.

The chart in the README is drawn by [`tools/docs/make_readme_charts.py`](../../tools/docs/make_readme_charts.py).
