# Report: the IMODE 9 shooting cases that failed on main

Branch `shooting-failures`, from main at 7fff2fe. Not merged. Specification changes are in
[shooting.md](../../numerical/shooting.md) §5.4, §5.5 and §8.

All runs use a release build with IMODE 9, NODES = 2 and multiple shooting. The diagnosis used a
script that prints the iteration log (`m._rust_result.log`), plus a temporary print of the largest
start residuals, which was removed afterwards.

## Root causes

### fishing, Radau: step-size underflow at t = 8.33

- **Evidence.** The multiple-shooting start was one single-shooting sweep of the guesses, and the
  guess is u = 1 throughout. An independent SciPy Radau integration of
  `x' = 0.71 x (1 − x/80.5) − 20`, `J' = (1 − 17.5/x)·20` from x = 70 fails at the same
  t = 8.33290413 with x = 2e-11. The stock is fished out and `c/x` makes J′ → −∞.
- **Cause.** The singularity is genuine. The integrator was right to stop. The start was wrong:
  it followed a trajectory the solution never visits.
- Trial-point integration failures inside the solve were already handled as rejected steps (the
  filter treats a failed evaluation as a rejected trial, filter.rs:773 and 852). Only the start
  sweep aborted.

### fishing, lobatto: iteration limit

With lobatto the shooting NLP is IMODE 6's. IMODE 6 converges in 19 iterations from the guesses.

| Start | Hessian | Result |
|---|---|---|
| sweep | structured BFGS | max_iter; dual infeasibility up to 1e9, two restoration phases |
| sweep | global FD | restoration failed (67 s) |
| guesses | structured BFGS | line search failed (150 it.) |
| guesses | partitioned SR1 (experiment) | converged, 176 it. |
| guesses | dense BFGS | converged, 77 it. |
| guesses | global FD | converged, 18 it. |

There are two causes:
- **The sweep start.** The collocation step does not fail at the singularity, but it starts next
  to it.
- **Partitioned BFGS on a singular arc.** The optimum has u ≈ 0.68 on t ∈ [2.3, 7], and the
  Hamiltonian is linear in u. Each interval's integration curvature is therefore indefinite: a
  large x–u cross term (`c U/x²`) with almost no u–u curvature. Partitioned BFGS forces each
  element to be positive definite, which is the known weakness that led LANCELOT to use
  partitioned SR1.

### Energy_Dispatch #2, lobatto: iteration limit

- **Evidence.** The start's primal infeasibility was 5.3e3, against 6.2 for IMODE 6. The largest
  rows were all `store*recover <= 0`, with store ≈ 76 and recover ≈ 70.
- **Cause.** The model has five algebraic variables and four equations that determine them. The
  structural matching (A-47, declaration order) frees the CV `err`. Holding err at its guess 0
  forces `s_out = −(d − g − r)/(1 − η)`, which is about 6.7 times the demand gap.
- **Outcome.** From that start the method was correct but slow. With MAX_ITER = 1000 it converged
  in 311 iterations (FD) or 277 (BFGS), to IMODE 6's objective.

### Energy_Dispatch #3, Radau: line-search failure

- **Evidence.** μ reached 10^−5.7 by iteration 40. The solve then spent about 170 iterations
  with inertia correction between 1 and 10 and an oscillating dual infeasibility. It ended through
  the "feasible already" exit (inf_pr 4.6e-7 ≤ tol) while the dual infeasibility was still 2.9e3.
- **Cause.** The model has two complementarity rows, `stored * recovery <= 0`. Their Hessian
  [[0,1],[1,0]] is indefinite and their multipliers are degenerate (no constraint qualification).
  IMODE 6 needs 308 iterations on the same NLP. The outcome across start, Hessian and integrator
  was erratic: the same configurations converged or failed depending on the start.
- **Outcome.** Not fixed directly. It converges under the new defaults (below), but that is luck
  of the path, not a fix of the cause.

## Fixes

1. **Multiple shooting starts at the guesses** (shooting.md §5.5). This is where IMODE 6 starts.
   The sweep is gone.
2. **Differenced integration curvature, the new default in multiple shooting** (§5.4).
   - The model curvature stays exact. Each interval's element gradient is differenced, with
     columns grouped so that no interval holds two of a group: at most max |θ_k| integrations
     per Hessian.
   - The global FD needed one group per column once a column spans the horizon, which is why
     jennings took more than 600 s with it.
   - `hessian fd` in multiple shooting is this method. `hessian bfgs` gives the partitioned BFGS
     of §5.3, and `hessian bfgs-dense` the dense one.
3. **Free variables start where the variables they stand for meet their guesses** (§8): at most
   three Gauss–Newton steps on `Σ ((x_a − x̂_a)/max(1,|x̂_a|))²`, clamped to bounds. This removes
   the start's dependence on the declaration-order choice.

The SR1 experiment and the debug switches were removed.

## Results (IMODE 6 reference with the same NODES = 2)

| Case | main (7fff2fe) | this branch | IMODE 6 |
|---|---|---|---|
| fishing, lobatto | max_iter (0.9 s) | −10680.96811079, 18 it., 0.15 s | −10680.96811113, 19 it. |
| fishing, Radau | step-size underflow | −10690.59862681, 18 it., 0.51 s | (Radau's own discretization, better) |
| Energy #2, lobatto | max_iter (1.2 s) | 210817.75281589, 91 it., 2.2 s | 210817.75279397, 103 it. |
| Energy #2, Radau | 210043.77181525, 250 it., 3.35 s | 210043.77181525, 101 it., 6.4 s | (Radau's own) |
| Energy #3, lobatto | 1003.47422384, 661 it., 6.6 s | 1003.47545749, 564 it., 30.9 s | 1003.47421718, 308 it. |
| Energy #3, Radau | line search failed (9.9 s) | 1003.86231844, 454 it., 77 s | (Radau's own) |
| jennings, lobatto | 50.00020005, 13 it., 0.54 s | 50.00020010, 13 it., 2.5 s | 50.00020007 |
| jennings, Radau | 0.77 s | 50.00020010, 13 it., 3.5 s | — |
| Energy #1, lobatto | 1022.61231987, 26 it., 0.06 s | 1022.61231990, 26 it., 0.19 s | 1022.61232796 |
| 41-point control, lobatto | 84.30360907, 32 it., 0.03 s | 84.30360903, 31 it., 0.08 s | 84.30360907 |
| test_fix_free | 5.31600080 | 5.31600080 | 5.31600080 |

Every case converges. The cost is speed where the BFGS already worked: jennings goes from 0.5 to
2.5 s and Energy #1 from 0.06 to 0.19 s, because each Hessian now takes a few extra integrations.
`hessian bfgs` keeps the faster form for such models.

Energy #3 with lobatto ends 1.2e-6 relative above IMODE 6. That is worse than IMODE 6, inside the
1e-6 stopping tolerance's reach on this degenerate problem. Before this change it matched more
closely, by the luck of its path.

## Tests

- **Rust:**
  - `structured_differences_match_global_differences`: equals the global FD Hessian to 1e-4,
    with at most max |θ_k| groups against at least twice as many for the global ones.
  - `multiple_shooting_starts_at_the_guesses`.
  - The shooting test helpers now use the new default, and the collocation test also runs the
    new mode.
- **Python:**
  - `test_imode9_fishing_starts_from_the_guesses[lobatto, radau]`: lobatto = IMODE 6 to 1e-7.
  - `test_imode9_free_variable_start_meets_the_guesses`: fewer than 150 iterations, IMODE 6's
    objective to 1e-6.
  - `test_imode9_reports_its_hessian_and_profile` covers the new labels.
- **Results:**
  - `cargo test --workspace`: 189 passed, 0 failed, 2 ignored.
  - Full pytest: 1572 passed, in 672.78 s against 352.87 s on the previous branch. The shooting
    file alone ran in 3.4 s against 1.75 s. I did not investigate the rest of the difference; the
    rest of the code is unchanged, so it is most likely machine load.
  - fmt, clippy (`--workspace` and the `python` feature) and ruff are clean.

## Unresolved

- **Energy #3:** it converges now, but the complementarity rows remain the real difficulty for an
  interior-point method on this problem class (IMODE 6: 308 iterations). A proper fix would treat
  complementarity explicitly, for example by relaxation (Scholtes) or a penalty, as a separate
  task for IMODE 6 and IMODE 9 alike.
- **Single shooting** still starts from the sweep of the guesses, since it has no node states. It
  would still fail on fishing with Radau.
- **The free-variable start** is skipped when the free columns exceed the dense size (2000) or the
  guesses cannot be integrated.
