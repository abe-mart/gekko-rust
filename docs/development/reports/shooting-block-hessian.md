# Report: structured Hessian for multiple shooting

Branch `shooting-block-hessian`, based on `shooting-decisions` (not merged). The specification is
in [shooting.md](../../numerical/shooting.md) §5.3.

## Profile (before)

Release build, `benchmark_jennings` as IMODE 9, Radau, multiple shooting, dense BFGS. Times come
from the counters this branch adds to `m._rust_result.integrator`:

| Quantity | Value |
|---|---|
| columns (`n_cols`) | 4001 |
| nonlinear columns (`n_nonlinear`) | 1999 |
| Hessian entries (`hess_nnz`, lower triangle) | 1,999,000 |
| Jacobian entries | 14,486 |
| total | 359.7 s (12 iterations) |
| integration and sensitivities | 0.47 s |
| BFGS update | 0.2 s |
| interior-point method (KKT assembly, factorization, line search) | ≈ 359 s |

The dense BFGS block made the KKT factorization the whole cost, so the planned fix stood.

## Design

In multiple shooting, `∇²L = Jᵀ∇²Φ J + Σ μ_e ∇²x_e + Σ λ_j ∇²Φ_j`.

- **Model curvature `Jᵀ∇²Φ J`** is computed exactly, from the AD Hessian of `T` and the
  sensitivities.
- **Integration curvature** is a partitioned damped BFGS (Griewank–Toint), with one element per
  interval on its columns θ_k.

Global columns (FVs, a free x₀, inputs held across a boundary) need no shared block. They belong
to the θ_k of every interval they act on. The elements are summed, and the model's own coupling
through those columns is in the exact term.

`hessian bfgs` (default) picks the structured Hessian in multiple shooting and the dense BFGS in
single shooting. `hessian bfgs-dense` keeps the dense one for comparison, and `hessian fd` is
unchanged.

The structured Hessian departs from the brief in one way: the model's curvature is computed
exactly rather than learned by BFGS. This is cheap, about `nnz(∇²Φ)·|θ_k|²`, and it is why the
iteration counts drop.

## Timings (release build; IMODE 9, NODES = 2, multiple shooting)

| Model | IMODE 6 | dense BFGS | structured | agreement |
|---|---|---|---|---|
| 41-point control (recreated, see below), lobatto | 84.30360907 (0.01 s) | 84.30360902, 0.21 s, 47 it. | 84.30360907, 0.03 s, 32 it. | = IMODE 6 |
| same, Radau | — | 79.81503075, 0.33 s, 46 it. | 79.81503075, 0.10 s, 32 it. | dense = structured |
| test_fix_free, lobatto / Radau | 5.31600080 | 12 it. | 8 it. | = IMODE 6 |
| Energy_Dispatch #1, lobatto | 1022.61232796 | 1022.61231980, 1.63 s, 71 it. | 1022.61231987, 0.06 s, 26 it. | 8e-9 rel. |
| Energy_Dispatch #1, Radau | — | 1.97 s, 70 it. | 0.19 s, 26 it. | same value |
| Energy_Dispatch #2, lobatto | 210817.752794 | max_iter (73 s) | max_iter (1.2 s) | open |
| Energy_Dispatch #2, Radau | — | max_iter (101 s) | 210043.77181525, 3.35 s, 250 it. | converged on the last iteration; Radau's own discretization, below IMODE 6 |
| Energy_Dispatch #3, lobatto | 1003.47421718 (0.69 s) | line search failed (132 s) | 1003.47422384, 6.6 s, 661 it. | 7e-9 rel. |
| Energy_Dispatch #3, Radau | — | line search failed (77 s) | line search failed (9.9 s) | open |
| jennings, lobatto | 50.00020007 | 50.00020403, 442 s, 12 it. | 50.00020005, 0.54 s, 13 it. | 4e-10 rel. |
| jennings, Radau | — | 50.00020403, 503 s (360 s in the profiling rerun) | 50.00020005, 0.77 s, 13 it. | same value |
| fishing, lobatto | −10680.96811113 | max_iter (9.6 s) | max_iter (0.9 s) | open |
| fishing, Radau | — | step-size underflow at t = 8.33 | same | open (integrator) |

The Phase 8 41-point script was not kept, so I recreated a model of the same kind: two nonlinear
states, a CV with a dead band and TAU, and an MV with DMAX and DCOST. Its numbers are not the Phase
8 table's. The Energy #2 and jennings "dense" timings come from the release run made before this
change; the other dense timings come from the same build with `hessian bfgs-dense`.

The structured Hessian was never slower. Every model that converged with the dense BFGS converges
with it to the same objective, and Energy_Dispatch #2 (Radau) and #3 (lobatto) now converge where
the dense one failed.

## Tests

- Rust, new in `shooting_ocp.rs`:
  - `structured_hessian_is_exact_without_integration_curvature`: equals the FD Hessian to 1e-5.
  - `partitioned_bfgs_elements_are_positive_definite`.
  - `structured_pattern_grows_linearly_with_the_horizon`.
  - `structured_hessian_solves_in_fewer_iterations`: same optimum as the dense BFGS.
- Every existing shooting test now runs on the default (structured) Hessian. The collocation test
  loops over dense, structured and FD.
- Python:
  - `test_imode9_lobatto_is_the_imode6_solution` now runs bfgs, bfgs-dense and fd, in single and
    multiple shooting.
  - New: `test_imode9_reports_its_hessian_and_profile`.

Three existing Python comparisons failed at first. They were
`test_single_equals_multiple_with_pins[fv_tie, term_mv]` and
`test_imode8_freed_parameter_lobatto_is_imode5`. Each compares two solves that stop at the
solver's default 1e-6, along directions the objective barely constrains: u in fv_tie and
term_mv, and k on late intervals. The dense BFGS took 100 or more iterations and landed within
4e-6 of the reference. The structured Hessian stops after 10 to 15 iterations, 1e-4 away in u or
k, which is still within the stopping tolerance. Solved to RTOL = OTOL = 1e-10, both Hessians
agree with the reference to between 5e-9 and 6e-11, and the structured one needs fewer
iterations (23 vs 106 for the rate). The tests now solve to 1e-10, and the pin comparison also
integrates with `integrator_rtol 1e-11` so that this tolerance can be reached. Each test states
why.

Results:
- `cargo test --workspace`: 185 passed, 0 failed, 2 ignored.
- `test_sequential.py`: 81 passed.
- fmt, clippy (`--workspace` and with the `python` feature) and ruff are clean.
- Full pytest: 1565 passed in 352.87 s.

## Open items

- Energy_Dispatch #2 (lobatto) and fishing (lobatto, multiple) stop at max_iter. Energy #3 Radau
  ends in a line-search failure. All three failed with the dense BFGS as well, so they are not
  regressions. They look like barrier-method or scaling problems, not Hessian problems.
- fishing with Radau hits a step-size underflow at t = 8.33. That is an integrator problem.
- Single shooting still uses the dense BFGS, since it has no interval structure.
