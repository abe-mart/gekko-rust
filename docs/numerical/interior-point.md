# Interim interior-point method (IMODE 1 and 3)

Status: implemented in Phase 3 (`crates/gekko-rs-solvers/src/ipm.rs`), interim track of
ADR-0007. This page is the specification the code and its tests are checked against (CLAUDE.md
step 2). **Since Phase 4 this method is no longer the default:** `m.solve()` uses the filter
method of [filter-line-search.md](filter-line-search.md), which shares §2–3 below. This method
is kept as an oracle and runs only when selected (`Algorithm::Interim`,
`gekko_rust.solve(m, algorithm="interim")`).

**Reference.** A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter
line-search algorithm for large-scale nonlinear programming", *Math. Program.* 106 (2006) 25–57
("W&B" below). The ℓ₁ merit function follows J. Nocedal and S. Wright, *Numerical
Optimization*, 2nd ed., §15.5 and §19.4. No code was copied from IPOPT or any other solver.

## 1. Problem

The compiled model (`gekko-rs-core`) gives

    minimize   f(x)                     (minimize terms minus maximize terms)
    subject to lᵣ ≤ cᵣ(x) ≤ uᵣ          (one row per GEKKO equation, lhs − rhs)
               xℓ ≤ x ≤ xᵤ              (GEKKO lb/ub, ±∞ when absent)

with exact first and second derivatives from `gekko-rs-autodiff` (Lagrangian Hessian
`σ∇²f + Σ λᵣ∇²cᵣ`, σ = 1).

**Internal form.** A variable with `xℓ = xᵤ` is fixed and removed. Each inequality row (lᵣ < uᵣ)
gets a slack sᵣ with bounds lᵣ ≤ sᵣ ≤ uᵣ and the equality `cᵣ(x) − sᵣ = 0`; an equality row
(lᵣ = uᵣ) becomes `cᵣ(x) − lᵣ = 0`. The unknowns are `z = (free x, s)` with bounds on z only, and
`g(z) = 0` collects all rows. Multipliers: λ for g, v_L, v_U ≥ 0 for the finite bounds of z.

## 2. Barrier subproblem and step (W&B §2)

For barrier parameter μ, minimize φ_μ(z) = f − μ Σ ln(z − z_L) − μ Σ ln(z_U − z) subject to
g(z) = 0. The primal-dual step solves the symmetric indefinite system

    [ W + Σ + δ_w I    Jᵀ     ] [ dz ]     [ ∇φ_μ + Jᵀλ ]
    [ J               −δ_c I  ] [ dλ ] = − [ g          ]

with Σ = V_L (Z − Z_L)⁻¹ + V_U (Z_U − Z)⁻¹, followed by
dv_L = μ (Z − Z_L)⁻¹e − v_L − Σ_L dz and the analogous dv_U (W&B eq. 11, 12).

**Linear algebra.** Dense Bunch–Kaufman LDLᵀ (`gekko_rs_linalg::Ldlt`, α = (1+√17)/8) with
inertia; pivots below 1e-14·max|K| count as zero. Hard limit n_z + m ≤ 2000
(`MAX_DENSE_N`): a larger model ends with `linear_solver_failed` naming the limit, never a slow
silent path.

## 3. Inertia correction (W&B §3.1)

The step is used only if the inertia is exactly (n_z, m, 0). Otherwise:

- zero eigenvalues and m > 0: δ_c = 1e-8 μ^¼ on the first occurrence; **deviation:** δ_c is
  multiplied by 100 (capped at 1) on each further attempt with zero pivots, because a fixed tiny
  δ_c falls below the relative pivot tolerance once δ_w is large;
- δ_w: first trial 1e-4, or max(1e-20, δ_w^last/3) if a previous iteration needed one; then ×100
  (no previous δ_w) or ×8; give up above 1e40 → `regularization_failed`.

## 4. Step acceptance

- **Fraction to boundary** (W&B eq. 15): τ = max(0.99, 1 − μ) for both primal and bound-
  multiplier steps; α_max from z, α_z from v_L, v_U.
- **ℓ₁ merit** (deviation from the filter): ψ(z) = φ_μ(z) + ν ‖g(z)‖₁ with ν ≥ ‖λ + dλ‖∞ + 1,
  raised further if needed so that the directional derivative ∇φ_μᵀdz − ν‖g‖₁ is negative; ν
  never decreases.
- **Armijo backtracking:** accept α if ψ(z + α dz) ≤ ψ(z) + 1e-4 α Dψ; halve α otherwise; stop
  below α = 1e-12 → `line_search_failed`. A step that changes ψ only at round-off level is
  accepted near a solution.
- **Second-order correction** (W&B §2.4, eqs. 26–28): if the first trial (α = α_max) is rejected
  and increased ‖g‖₁, solve the same factorized system with right-hand side
  `c_soc = α g(z) + g(z + α dz)` for at most 4 corrections, stopping early if ‖g‖₁ does not drop
  by 1 %. A corrected point must pass the same Armijo test. This removes the Maratos effect on
  curved constraints.
- **Multipliers:** λ ← λ + α dλ (W&B eq. 14c; IPOPT `alpha_for_y = primal`). A full step
  (`alpha_for_y = full`) was measured during Phase 3: fewer iterations on the chained
  Rosenbrock benchmark (70 vs 222 at n = 10) but 73 instead of 75 verified models on the same
  stored upstream corpus set (104 models at the time), so the standard rule is kept. v ← v + α_z dv, then clipped to
  [μ/(κ_Σ s), κ_Σ μ/s], κ_Σ = 1e10 (W&B eq. 16).
- **Least-squares multipliers** (W&B §3.6, eq. 36): `λ = argmin ‖∇f + Jᵀλ − v_L + v_U‖₂`,
  solved as `[[I, Jᵀ], [J, −1e-10 I]]` so that rank-deficient J factors. Used for λ₀ (discarded if
  ‖λ₀‖∞ > 1e3) and, as a **deviation**, to reset λ when ‖λ‖∞ > 1e6 after a step, if the estimate is
  smaller. A step through a singular Jacobian regularized by a tiny δ_c gives λ of order ‖g‖/δ_c,
  which otherwise poisons the Lagrangian Hessian (regression test
  `square_system_with_singular_jacobian_at_start`).

## 5. Initialization (W&B §3.6)

x₀ = the GEKKO values (or the caller's `x0`); slacks s₀ = c(x₀); then every component is pushed
inside its bounds by κ₁ = κ₂ = 1e-2 (relative, capped at κ₂ of the interval width). v_L = v_U = 1
on finite bounds, λ₀ as in §4, μ₀ = 0.1.

## 6. Barrier update and termination

**Optimality error** (W&B eq. 5):
E_μ = max(‖∇f + Jᵀλ − v_L + v_U‖∞ / s_d, ‖g‖∞, ‖(Z − Z_L)v_L − μ‖∞ / s_c, …) with
s_d, s_c ≥ 1 from s_max = 100 (W&B eq. 6).

**Monotone μ update** (W&B eq. 7): while E_μ ≤ 10 μ, μ ← max(tol/10, min(0.2 μ, μ^1.5)).

**Termination**, checked at the top of every iteration in this order:

| Status | Condition | Success |
|---|---|---|
| `converged` | E₀ ≤ tol | yes |
| `max_iterations` | iteration count = `max_iter` (`MAX_ITER`, default 250) | no |
| `time_limit` | wall clock > `max_time` (`MAX_TIME`, default 1e20 s) | no |
| `diverged` | ‖z‖∞ > 1e20 | no |
| `regularization_failed` | §3 gave up | no |
| `line_search_failed` | §4 gave up (often local infeasibility; no restoration phase) | no |
| `linear_solver_failed` | size limit exceeded or factorization error | no |

`tol = min(RTOL, OTOL)` (assumption A-12). Only `converged` is a success; every report carries
the final primal/dual infeasibility, complementarity, iteration log and solve time, and the
Python result exposes λ and the bound multipliers.

## 7. IMODE 1

IMODE 1 models (no objective) are solved by the same method (assumption A-10). For a square
system without bounds and a nonsingular J, the second block row gives J dz = −g, so dz = −J⁻¹g is
the Newton step whatever W is, and the merit line search makes it a damped Newton method. Bounds
and inequalities in IMODE 1 models are handled without a second code path, and a singular J at
the start is handled by δ_c (§3).

## 8. Known limitations (interim track)

- **No feasibility restoration** (Phase 4): from a poor starting point the line search can fail
  where IPOPT would enter restoration. In the upstream corpus all failures come from one
  multi-start notebook (a grid of starting points on one nonconvex problem); see
  `docs/compatibility/drop-in.md`.
- Dense O((n+m)³) work per iteration and the n_z + m ≤ 2000 limit.
- Local optimality only; nonconvex models may stop at a different local optimum than APOPT/IPOPT.
- No scaling of the problem (`SCALING` unsupported).
- Long curved valleys need many iterations, like any Newton-type method: the chained Rosenbrock
  function with Σxᵢ² = n from (−1.2, 1, …) takes 222 iterations at n = 10 and over 1000 at
  n = 200 (SciPy's exact-Hessian `trust-exact` needs 399 at n = 200 without the constraint).

## 9. Validation

| Check | Where |
|---|---|
| HS 6, 21, 35, 71 and Rosenbrock to 1e-5 (x) / 1e-6 (f) against published optima | `crates/gekko-rs-solvers/tests/known_optima.rs` |
| Bound multiplier sign/activity (HS071 x₁ at its bound) | same, and `tests/python/test_solve.py` |
| Singular Jacobian at the start; square systems as Newton | same |
| Failures never reported as success (infeasible, iteration limit) | same, and `test_solve.py` |
| Independent KKT check of every converged corpus model (finite differences + sign-constrained least-squares multipliers, not the solver's own numbers) | `tools/corpus/kkt_check.py`, `tests/python/test_corpus_drop_in.py` |
| Dense LDLᵀ inertia/residual on random indefinite and KKT matrices | `crates/gekko-rs-linalg` tests |

Benchmark (`cargo run --release -p gekko-rs-solvers --example solve_nlp`): chained Rosenbrock
with Σxᵢ² = n from xᵢ = 0.5, x ≥ 0: 10–13 iterations for n = 100…1500, 0.59 s at n = 1500.
