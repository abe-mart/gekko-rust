# Sequential modes by shooting (IMODE 7, 8, 9) — specification

Status: **Phase 8 in progress** (2026-12-10). Done: integrators (§3) and IMODE 7 (§4, contracts
A-35). Open: IMODE 8 and 9 (§5). Owner's decision (2026-12-09): IMODE 7–9 are shooting
methods, not collocation; support both single and multiple shooting.

## 1. What GEKKO and APMonitor document

imode.rst lists IMODE 7, 8 and 9 as the sequential counterparts of simulation (4), estimation (5)
and control (6): the model is integrated through time instead of solved on the whole horizon at
once. It names no integrator. A probe of local APMonitor
(`tools/reference/probes/probe_sequential_modes.py`, frozen as
`tests/fixtures/reference/local/probes/sequential-modes.json`) shows:

- IMODE 7 returns IMODE 4's values to every printed digit for NODES 2, 3 and 4, a slow and a stiff
  decay: APMonitor steps through the horizon with the same Gauss–Lobatto collocation, one interval
  at a time (a fixed-step Lobatto IIIA implicit Runge–Kutta method).
- IMODE 8 gives IMODE 5's estimate to 5e-6.
- IMODE 9 ends at its iteration limit with objective 33.16, against IMODE 6's 31.64.

## 2. The problem

The lowered model (before transcription) is a DAE

```text
F(ẋ, x, z, p(t), u(t)) = 0,   x(t_0) = x_0
```

with differential variables x (those under `dt()`), algebraic variables z, fixed parameters p and
decisions u (FV/MV with STATUS = 1 in IMODE 8/9). Requirements: F is square in (ẋ, z) and
∂F/∂(ẋ, z) is nonsingular along the solution (index 1). A singular iteration matrix is reported
as `integrator_failed` with the time it happened, not worked around.

Inputs are piecewise as in the simultaneous path (A-15): on [t_{k−1}, t_k] a parameter holds its
value from t_{k−1} inside the interval and an MV is constant over the interval with its value at
t_k (GEKKO's zero-order hold, A-18). Initial algebraic values come from a consistent-initialization
solve of F at t_0 with x fixed.

## 3. Integrators (`gekko_rs_solvers::integrate`)

One residual F compiled once (the model with `Deriv(v)` replaced by a variable `v'`), with exact
Jacobians ∂F/∂ẋ, ∂F/∂x, ∂F/∂z from the existing tape (no finite differences).

| Name | Method | Steps | Use |
|---|---|---|---|
| `radau` (default) | Radau IIA, 3 stages, order 5, stiffly accurate, L-stable | adaptive (embedded error estimate) | stiff ODEs and index-1 DAEs |
| `rk45` | Dormand–Prince 5(4), explicit; each stage solves F for (ẋ, z) by Newton | adaptive | non-stiff models |
| `lobatto` | Lobatto IIIA with NODES stages, one step per grid interval | fixed (the grid) | reproduces APMonitor's IMODE 7 values exactly |

Error control: weighted RMS norm, `rtol = 1e-8`, `atol = 1e-10` by default (an option). Steps land
on every grid point t_k (output points and input switch points). Newton on the stage equations
uses the exact Jacobian, refactored when convergence is slow (Hairer & Wanner, *Solving ODEs II*,
§IV.8). Variable bounds and inequality equations are not enforced inside the integrator: they are
checked at the grid points, and a violation beyond tolerance is reported (IMODE 7) or becomes an
NLP constraint (IMODE 8/9, §5).

References: E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II*, Springer 1996
(Radau IIA, §IV.5–IV.8; DAEs §VI); J. R. Dormand, P. J. Prince, J. Comput. Appl. Math. 6 (1980)
19–26; Lobatto IIIA tableau: Hairer & Wanner II, §IV.5.

## 4. IMODE 7 (simulation)

- **Single shooting** (default): integrate from t_0 to t_N; the values at the grid points are the
  answer.
- **Multiple shooting**: the states at every grid point are unknowns s_k; each interval is
  integrated from s_{k−1} independently and the continuity conditions s_k − Φ_k(s_{k−1}) = 0 are
  solved by Newton with the interval sensitivities. Same answer to tolerance; more robust for
  unstable dynamics.

## 5. IMODE 8 and 9 (estimation and control)

The objective, set-point, move-cost, measurement and bound terms are those of IMODE 5/6
(estimation.md, mpc-option-semantics.md), written on the grid-point values.

- **Single shooting**: NLP variables are the decisions u (and the objective's own slacks, such as
  CV_TYPE = 1 dead-band slacks); grid values y(u) come from one integration; variable bounds on y
  become inequality constraints.
- **Multiple shooting** (default for IMODE 8/9): NLP variables are u and the states s_k at every
  grid point, with continuity constraints s_k = Φ_k(s_{k−1}, u_k); the constraint Jacobian is
  block-sparse.

Derivatives: forward sensitivities of the discretized integrator (internal numerical
differentiation; Bock 1981), i.e. the exact derivatives of the computed map, checked against
finite differences. Hessian: damped BFGS of the Lagrangian (Nocedal & Wright §18.3), a new
Hessian option of the filter method; the method is otherwise unchanged.

## 6. Selection and disclosure

`m.solver_options` accepts these Rust-path options (any other string stays rejected):

- `shooting single` or `shooting multiple`;
- `integrator radau|rk45|lobatto`;
- `integrator_rtol <x>` and `integrator_atol <x>`.

The method, the integrator, its step count and rejected steps are written to the solve log and to
`m._rust_result`.

## 7. Acceptance tests

1. Integrators: closed forms (linear decay, harmonic oscillator, a time-varying input), observed
   order of convergence (5 for Radau IIA, 5 for DP45), a stiff problem (Robertson) against
   published values, and an index-1 DAE with a known solution.
2. `lobatto` reproduces APMonitor's IMODE 7 values (frozen probe) to 1e-8.
3. IMODE 7 `radau` agrees with the closed form to rtol; single and multiple shooting agree.
4. Sensitivities against central finite differences.
5. IMODE 8/9: on the probe models and the corpus IMODE 5/6 models, the objective is as good as
   or better than APMonitor's IMODE 8/9 and matches IMODE 5/6 within the discretization
   difference; single and multiple shooting agree.
6. Unsupported (rejected before solving): pins, periodic objects, connections between time
   points; index-2 or higher systems report `integrator_failed`.
