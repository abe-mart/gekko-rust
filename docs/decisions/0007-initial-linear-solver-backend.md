# ADR-0007: Interim solvers first, robust solvers second

- **Status:** Accepted (strategy); robust IPM implemented in Phase 4; sparse backend choice moved to the start of Phase 5 (see Phase 4 notes)
- **Date:** 2026-11-22
- **Spec refs:** §2.2, §7.1 to §7.3, §8.2, §8.3

## Context
The spec wants a working vertical slice early (§2.2) and allows "a temporary simple, correct
implementation" for small problems (§7.2). Building a robust sparse IPM with a custom LDLᵀ before
the first end-to-end solve would delay feedback on the IR, frontend and result write-back by months.

## Decision
Two tracks behind the same traits (`LinearSolver` in `gekko-rs-linalg`, `NlpSolver` /
`NonlinearSystemSolver` in `gekko-rs-solvers`):

**Interim track (Phase 3, reaches IMODE 1/3 fast)**
- Dense LU and dense Bunch–Kaufman LDLᵀ with inertia, written in-house from textbook algorithms
  (Golub & Van Loan) and tested against residual/inertia oracles. Hard size limit (initially
  n ≤ 2000) enforced with an explicit `ProblemTooLarge` error, never a silent slow path.
- Damped Newton with backtracking on ‖F‖² for IMODE 1.
- Basic primal-dual IPM (log barrier, fraction-to-boundary, ℓ₂ merit backtracking, simple
  inertia correction) for IMODE 3, documented as "basic" in the manifest (`supported-limited`).
- Optional: evaluate wrapping `faer` dense/sparse factorizations or Clarabel's LDL behind the same
  trait if that is faster to make correct; license and capability findings recorded here first.

**Robust track (Phase 4 onward)**
- Filter line-search IPM with feasibility restoration and inertia correction, then the sparse
  symmetric indefinite LDLᵀ of spec §7.3 (or a verified third-party backend).
- The interim solvers stay as test oracles and small-problem fallbacks **only when explicitly
  selected**, never as silent fallbacks (Rule 2).

## Consequences
The Phase 3 milestone becomes reachable without the hardest numerical work; the manifest must
label interim-solver support honestly (size limits, "basic globalization").

## Validation
Linear: residual ≤ 1e-10 (scaled) and exact inertia on constructed KKT matrices. NLP: Hock and
Schittkowski subset with known optima (license check), KKT residual ≤ 1e-5 scaled.

## Implementation notes (Phase 3)
Recorded deviations from the plan above; details and constants in
[docs/numerical/interior-point.md](../numerical/interior-point.md).

- **IMODE 1 uses the IPM, not a separate damped Newton on ‖F‖².** With no objective and no bounds
  the primal-dual step *is* the Newton step and the ℓ₁ merit line search is a damped Newton
  method; bounds and inequalities in IMODE 1 models then work without a second code path
  (assumption A-10).
- **ℓ₁ merit, not ℓ₂**, with Armijo backtracking (the exact-penalty merit of Nocedal & Wright
  §15.5), plus the second-order correction of W&B 2006 §2.4 against the Maratos effect.
- **Least-squares multipliers** (W&B §3.6) at the start, and as a reset when λ blows up after a
  step through a singular Jacobian; δc grows while zero pivots persist. Both were added after a
  regression test with a singular Jacobian at the starting point.
- **No traits yet.** `gekko_rs_solvers::solve` and `gekko_rs_linalg::{DenseLu, Ldlt}` are plain
  functions/types; the `LinearSolver` / `NlpSolver` traits are introduced in Phase 4 when there is
  a second implementation to abstract over (no premature abstraction, CLAUDE.md step 3).
- Validation as planned: HS 6, 21, 35, 71 and Rosenbrock to 1e-5 (`known_optima.rs`); drop-in
  rate on the upstream examples with an independent KKT check (`docs/compatibility/drop-in.md`).

## Implementation notes (Phase 4, robust track)
Spec, constants and deviations: [docs/numerical/filter-line-search.md](../numerical/filter-line-search.md).

- **Filter line-search IPM with feasibility restoration** (`gekko_rs_solvers::filter`) is the
  default. It runs over the new `Nlp` trait (`nlp.rs`); the restoration phase is the same method
  applied to `RestorationNlp`. New failure statuses `locally_infeasible` and
  `restoration_failed`.
- **The interim method is an oracle only**, selected with `Algorithm::Interim` (Rust) or
  `gekko_rust.solve(m, algorithm="interim")`. There is no automatic switch between the two.
- **Deviations found on the corpus** (each with a regression test): δc kept at ≥ 1e-10 δw, Ruiz
  equilibration of the KKT matrix when the unscaled one shows zero pivots, and a watchdog whose
  failure resets λ to its least-squares estimate.
- **Traits:** `Nlp` is the solver-facing problem interface. A `LinearSolver` trait is still not
  introduced: the KKT factorization is a private type of `filter.rs` until a second (sparse)
  backend exists.

### Sparse factorization: deferred to Phase 5 (decision by measurement)
The plan put the sparse LDLᵀ backend choice at the start of Phase 4. Measured on 2026-11-22:

| Evidence | Value |
|---|---|
| Largest steady-state corpus model (IMODE 1/3, 189 compiled models) | n + m = 22 |
| Rust solve time, all 189 models together (filter method, release build) | 0.06 s |
| Dense filter method, chained Rosenbrock n = 1500 (KKT 1501) | 20 iterations, 0.8 s |

Every steady-state model in the corpus is two orders of magnitude below the dense limit, so a
sparse backend would change no result and no user-visible time today. KKT size grows with the
time grid only in the dynamic modes, so the backend is chosen at the start of **Phase 5** (DAE
transcription), with candidates (in-house multifrontal LDLᵀ per spec §7.3, `faer`'s sparse
LDLᵀ under MIT, others) compared on transcribed corpus models for inertia correctness, speed and
license. Until then n + m > 2000 stays an explicit `linear_solver_failed`, never a silent slow
path. This is a sequencing change, not a scope cut; the owner may pull it back into Phase 4.
