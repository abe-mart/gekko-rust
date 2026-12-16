# Phase 5 report: dynamic simulation (IMODE 4) and the sparse backend

**Date:** 2026-11-24 · **Status:** IMODE 4 models solve in Rust through `m.solve()` with
`SOLVER_EXTENSION="RUST"`, by simultaneous Gauss–Lobatto collocation
([collocation.md](../../numerical/collocation.md)). The sparse KKT backend is an in-house `LDLᵀ`
chosen by measurement (ADR-0007). Open: P5-M (`MEAS`).

## Headline

| Measure | After Phase 4 | Phase 5 |
|---|---|---|
| IMODE 4 upstream models matching frozen APMonitor trajectories (22 in scope), `local` | blocked (imode.4) | **15** |
| same, `remote` | blocked | **14** (exam_2015_2 failed in the remote reference) |
| Steady-state drop-in, KKT-verified (210 in scope) | 179 (85%) | **179 (85%)**, strict 127 (was 126) |
| Steady-state agreement with APMonitor, `local` / `remote` (212) | 158 / 160 | **159 / 161** |
| Steady state as good as or better than APMonitor, `local` / `remote` (212) | (not counted) | **180 / 180** |
| IMODE 4 as good as or better than APMonitor, `local` / `remote` (22) | blocked | **18 / 18** |
| Largest KKT solved in a test | n + m = 1501 (dense) | **64 002** (sparse, 0.26 s full solve) |

IMODE 4 verdicts (local): 15 match (largest relative difference 5.1e-7, `pend0`), 1 Rust solves
and APMonitor fails (`pend1`), 2 `rust more accurate` (`hw_reservoirs`, `hw_reservoirs_test`:
the reference trajectory violates the model equations by 8.1e-7, Rust's by 3.0e-7), 4 blocked
before solving (3 `mv.meas`, 1 `obj.arx`).

**Owner's rule (2026-11-24):** a better answer than APMonitor's is fine; only a worse one is a
problem. `compare_rust.py` now reports *as good or better* next to *agree* (roadmap §6, A-13).
Steady state: the 21 extra models are 7 lower local optima, 12 `rosenbrock_ndim.py` starts where
the reference point fails the KKT check at f ≈ 3.99 and Rust reaches f ≈ 0, and 2 models the
reference failed. The models where Rust is worse: 3 `Global_Optimization.ipynb` starts
(`locally_infeasible`, P4-R) and 1 start where the reference reached a lower local optimum. The tolerance is
the steady-state point rule, 1e-4·(1+|ref|) for every variable at every time point.

## Implemented

- **Transcription** (`gekko_rs_core::transcribe`): Lobatto points, `NC = X D⁻¹`, one static
  model per dynamic model with copies `x[k]`, `x[k.j]`, `$x[k.j]`; values at `t_0` fixed;
  parameters held over each interval; `trajectories()` maps a solution back to the grid.
- **Lowering** (`gekko_rs_gekko::lower`): IMODE 4 accepted; `$x` becomes a time derivative;
  array values become trajectories (length checked against `m.time`); MV/SV/CV accepted in
  IMODE 4; `NODES` read (default 2); symbolic constants folded (A-17); `MEAS` rejected in every
  mode, with the class-specific feature id.
- **Sparse LDLᵀ** (`gekko_rs_linalg::SparseLdlt`): minimum degree, elimination tree, up-looking
  numeric factorization without pivoting, inertia from D, iterative refinement. Both backends sit
  behind the private `Kkt` type; `SolveOptions.linear_solver` = `Auto` | `Dense` | `Sparse`.
- **Filter method, deviation 4 (roundoff stall):** at a feasible point, a step rejected only
  because θ and φ show rounding noise (relative primal step ≤ 1e-12) is taken. Found on
  `test_cstr_sim.py`, which stopped with `line_search_failed` at complementarity 1.5e-4; it now
  matches the reference to 4.6e-9. Regression test `stiff_cstr_simulation` (fails without the
  rule). The same change made the steady-state `test_summations.py` model converge (agreement +1).
- **Python:** `RustSolveResult.time` and `.trajectories`; dynamic write-back sets `VALUE` to one
  value per time point for variables, parameters and intermediates; the adapter reads a
  constant's lowercase `value` (A-17).
- **Reference tooling:** `run_reference.py --imodes 4 --files …`; IMODE 4 fixtures frozen on the
  owner's PC, local and remote (`tests/fixtures/reference/{local,remote}/imode4/`);
  `compare_rust.py` writes a "Dynamic simulation (IMODE 4)" section.

## Validation (independent of the implementation)

- Discretization: `NC` against GEKKO's own table; exactness on polynomials; measured global
  order 0.99, 1.97, 2.98, 3.98, 5.00 for NODES 2…6; closed-form implicit Euler on a nonuniform
  grid and on `hw_collocation.py` ((−5 + √41)/2); harmonic oscillator and its energy to 1e-6 on
  both backends; an index-1 algebraic constraint with a held input against the quadrature formula.
- Against APMonitor: the 15 matching upstream models above, frozen from GEKKO 1.3.3 runs.
- `pend1.py` (APMonitor fails, local and remote): our trajectory converges to an independent
  DOP853 integration (rtol 1e-12) as NODES grows: max |x − x_ref| = 2.6e-1, 1.1e-2, 2.5e-4,
  2.2e-6, 1.1e-7 for NODES 2…6, so the Rust answer is the correct discrete solution.
- Sparse backend: same inertia and solution as the dense code on constructed matrices; all 33
  known-optima cases with `Sparse` forced.

## Tests executed (this container, 2026-11-24)

```text
cargo fmt --check                                        -> ok
cargo clippy --workspace --all-targets -- -D warnings    -> ok (also gekko-rs-gekko --features python)
cargo test --workspace --release                         -> all test binaries ok (collocation: 6 passed, 2 ignored measurements)
maturin develop --release && pytest -q tests/python      -> 1101 passed
ruff check . && ruff format --check .                    -> ok
python -I tools/corpus/run_examples.py <clone>           -> drop-in: 179/210 verified (127 strict)
python -I tools/reference/compare_rust.py                -> local imode4 {'match': 15, 'rust solves, reference fails': 1, 'blocked by unsupported feature': 4, 'trajectories differ': 2}
```

## Files changed

New: `crates/gekko-rs-core/src/transcribe.rs`, `crates/gekko-rs-linalg/src/sparse.rs`,
`crates/gekko-rs-solvers/src/kkt.rs`, `crates/gekko-rs-solvers/tests/collocation.rs`,
`tests/python/test_dynamic.py`, `docs/numerical/collocation.md`, this report, IMODE 4 fixtures.
Changed: core `builder.rs`, `lib.rs`; linalg `lib.rs`; solvers `filter.rs`, `ipm.rs`, `lib.rs`,
`tests/known_optima.rs`; gekko `lower.rs`, `raw.rs`, `python.rs`; `python/gekko_rust/{solve,
model_adapter}.py`; `tests/python/test_corpus_upstream.py` (independent evaluator limited to
steady-state models); `tools/reference/{compare_rust,ref_harness,run_reference}.py`; manifest,
contracts (A-4, A-7 validated; A-15, A-16, A-17; OQ-3), model-schema, filter-line-search
(deviation 4), ADR-0007, roadmap, CLAUDE.md, generated corpus and agreement pages.

## Limitations

- IMODE 4 only; IMODE 2 and 5–9 are rejected. Objects with time behaviour (`arx`, `delay`, …)
  are rejected.
- `MEAS` is rejected: the two references that use it disagree on its effect (P5-M, with OQ-3).
- A tolerance below the residual noise of a badly scaled model cannot be met (e.g. the CSTR at
  tol 1e-10: residuals stay near 2e-9); GEKKO's default 1e-6 works.
- The sparse factorization does not pivot; it relies on inertia correction making the matrix
  quasi-definite (ADR-0007). `faer` is the first alternative to measure if that ever fails.

## Follow-ups

- **P5-F (done 2026-11-24):** `hw_reservoirs.py` and `e2e/hw_reservoirs_test.py` IMODE 4
  references re-frozen on the owner's PC, local and remote, with the A-17 adapter fix (constants
  now 0.03, i0/2, 2·i0, 0). Every variable matches to 1.6e-5 except `v12` (4.2e-4 local, 4.3e-4
  remote). The model has `v12² = c₃² h` with `c₃ = 0`, whose only solution is `v12 = 0`; both
  solvers stop within tolerance of it (APMonitor |v12| ≤ 9.0e-4, Rust ≤ 5.5e-4, residuals 8e-7 and
  3e-7), and the small v12 feeds into V4 and h4 (1.6e-5). Rust is the closer of the two, and the
  report says so (`rust more accurate`, from the equation violation of both trajectories).
- **P5-M:** specify `MEAS` / `FSTATUS` for MVs in simulation from APMonitor documentation and
  reference runs.

## Recommended next task

Phase 6 starts with P2-S (MPC option math, differential tests), then IMODE 6 on the same
transcription.
