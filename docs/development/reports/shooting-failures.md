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

1. **Start from the guesses with the differences** (shooting.md §5.5). `hessian fd` starts every
   column at its guess, which is where IMODE 6 starts. The BFGS forms keep the sweep: from the
   guesses the BFGS took 43 iterations on jennings against 13, and it failed on fishing and on
   Energy #3.
2. **Differenced integration curvature** (§5.4).
   - The model curvature stays exact. Each interval's element gradient is differenced, with
     columns grouped so that no interval holds two of a group: at most max |θ_k| integrations
     per Hessian.
   - The global FD needed one group per column once a column spans the horizon, which is why
     jennings took more than 600 s with it.
   - `hessian fd` in multiple shooting is this method.
3. **The default retries a failed BFGS solve with the differences** (§5.6). The partitioned BFGS
   runs first, from the sweep. If it ends in anything but success, or the sweep cannot be
   integrated, the solve restarts from the guesses with `hessian fd`.
   - The integrator dict reports `hessian`, `switched`, `first_iterations` and `first_secs`, and
     the message names the retry.
   - `hessian bfgs` never retries, and `hessian fd` always differences.
4. **Free variables start where the variables they stand for meet their guesses** (§8): at most
   three Gauss–Newton steps on `Σ ((x_a − x̂_a)/max(1,|x̂_a|))²`, clamped to bounds. This removes
   the start's dependence on the declaration-order choice and fixes Energy #2 with either Hessian.

The SR1 experiment and the debug switches were removed.

### Why a retry and why this trigger

I chose a retry from scratch over a switch in place.
- The failed runs end where the iterate itself is the problem. Fishing ends next to its singular
  start. Energy #3 ends with μ at 1e-6 and a dual infeasibility of 3e3.
- The differences need the other start, which a switch cannot change.
- A retry reuses two complete solves and adds no state to the filter method.

The trigger is the BFGS solve's own failure status. On these models, every run that converges
does so with the BFGS, and every failure ends in a failure status (iteration limit, line-search
failure, or an integration error at the start). A stall heuristic, such as a window of slow
progress or many damped updates, would have to be tuned against Energy #3 with lobatto: it is
healthy, takes 483 iterations, and makes slow progress for long stretches. It would risk firing
there. The price of the plain trigger is the time of the failed solve, listed below.

## Results

IMODE 9, NODES = 2, multiple shooting, release build. "auto" is the default. IMODE 6 is given
where the integrator is lobatto, since then the NLP is the same. Times are wall-clock for one
run. Repeated runs vary by about 20 % (jennings with lobatto measured 0.59–0.67 s on three
repeats, for either auto or BFGS).

| Model, integrator | Hessian | Path | It. | Time | Objective |
|---|---|---|---|---|---|
| fishing, lobatto (IMODE 6: −10680.96811113, 19 it.) | auto | BFGS max_iter (250) → FD | 18 | 1.26 s | −10680.96811079 |
| | bfgs | | 250 | 1.07 s | max_iter |
| | fd | | 18 | 0.17 s | −10680.96811079 |
| fishing, Radau | auto | sweep fails at t = 8.33 → FD | 18 | 0.59 s | −10690.59862681 |
| | bfgs | | — | 0.03 s | step-size underflow |
| | fd | | 18 | 0.59 s | −10690.59862681 |
| Energy #2, lobatto (IMODE 6: 210817.75279397, 103 it.) | auto | BFGS | 121 | 0.86 s | 210817.75282098 |
| | fd | | 91 | 2.5 s | 210817.75281589 |
| Energy #2, Radau | auto | BFGS | 110 | 2.1 s | 210043.77189463 |
| | fd | | 101 | 8.3 s | 210043.77181525 |
| Energy #3, lobatto (IMODE 6: 1003.47421718, 308 it.) | auto | BFGS | 483 | 6.9 s | 1003.48738714 |
| | fd | | 564 | 33 s | 1003.47545749 |
| Energy #3, Radau | auto | BFGS line search failed (450, 15 s) → FD | 454 | 122 s | 1003.86231844 |
| | bfgs | | 450 | 14.5 s | line search failed |
| | fd | | 454 | 132 s | 1003.86231844 |
| jennings, lobatto (IMODE 6: 50.00020007) | auto | BFGS | 13 | 0.61 s | 50.00020005 |
| | fd | | 13 | 2.3–3.9 s | 50.00020010 |
| jennings, Radau | auto | BFGS | 13 | 0.88 s | 50.00020005 |
| | fd | | 13 | 4.7–6.1 s | 50.00020010 |
| Energy #1, lobatto (IMODE 6: 1022.61232796) | auto | BFGS | 26 | 0.06–0.13 s | 1022.61231987 |
| | fd | | 26 | 0.16 s | 1022.61231990 |
| 41-point control, lobatto (IMODE 6: 84.30360907) | auto | BFGS | 32 | 0.04 s | 84.30360907 |
| | fd | | 31 | 0.10 s | 84.30360903 |
| test_fix_free, lobatto (5.31600080) | auto | BFGS | 8 | < 0.01 s | 5.31600080 |

Rows without a "bfgs" line have the same path as auto, with the same iterations and objective.

On main (7fff2fe), fishing failed with both integrators, Energy #2 lobatto failed, and Energy #3
Radau failed. All four now converge by default. The retry fired on fishing (both integrators) and
Energy #3 Radau only. It did not fire on jennings, Energy #1, the 41-point control, test_fix_free,
Energy #2, or Energy #3 with lobatto. Jennings is back to its main timing (0.54/0.77 s there).

Energy #3 with lobatto converges with the BFGS to 1003.48739, 1.3e-5 relative above IMODE 6. That
is a worse answer: this degenerate problem has converged points that differ at that level. On
main the same path gave 1003.47422. The free-variable start changed its path.
`hessian fd` gives 1003.47546 (1.2e-6 relative). See Unresolved.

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
  - `test_imode9_fishing_starts_from_the_guesses[lobatto, radau] × [fd, default]`: the default
    retries (switched, `hessian` = fd) and `hessian fd` does not.
  - `test_imode9_reports_its_hessian_and_profile` covers the labels and checks that the default
    does not retry on the probe's control model.
- **Rust:** `adaptive_hessian_retries_only_when_bfgs_fails`: no retry when the BFGS converges, a
  reported retry when it is cut to one iteration.
- **Results:**
  - `cargo test --workspace`: 190 passed, 0 failed, 2 ignored.
  - Full pytest: 1574 passed in 388.80 s.
  - fmt, clippy (`--workspace` and the `python` feature) and ruff are clean.

## Unresolved

- **Energy #3 with lobatto** converges by default to an objective 1.3e-5 relative worse than
  IMODE 6. The retry does not fire, because the BFGS solve reports success. `hessian fd` gets to
  1.2e-6.
- **Energy #3 in general:** it converges now, but the complementarity rows remain the real difficulty for an
  interior-point method on this problem class (IMODE 6: 308 iterations). A proper fix would treat
  complementarity explicitly, for example by relaxation (Scholtes) or a penalty, as a separate
  task for IMODE 6 and IMODE 9 alike.
- **Single shooting** has no node states and no retry. It would still fail on fishing with
  Radau.
- **The retry's cost:** a failure costs the time of the BFGS solve before the differences start,
  for example 15 s of 122 s on Energy #3 with Radau.
- **The free-variable start** is skipped when the free columns exceed the dense size (2000) or the
  guesses cannot be integrated.
