# ADR-0007: Interim solvers first, robust solvers second

- **Status:** Accepted (strategy); robust IPM implemented in Phase 4; sparse backend chosen in Phase 5: in-house `SparseLdlt` (see Phase 5 notes)
- **Date:** 2026-11-22 (Phase 5 update 2026-11-24)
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

## Implementation notes (Phase 5): sparse backend

**Decision:** an in-house sparse `LDLᵀ` (`gekko_rs_linalg::SparseLdlt`) with minimum-degree
ordering, an elimination tree and Davis's up-looking factorization (T. A. Davis, *Direct Methods
for Sparse Linear Systems*, SIAM 2006, ch. 4), **without numerical pivoting**. It and the dense
Bunch–Kaufman code sit behind one private `Kkt` type (`gekko-rs-solvers/src/kkt.rs`) selected by
`SolveOptions.linear_solver`: `Auto` (default: dense when n + m ≤ 2000, sparse above; lowered to 50 on 2026-12-06, see the amendment below), `Dense`,
`Sparse`. There is no switch on failure (Rule 2).

**Why no pivoting is enough here.** Inertia correction makes the KKT matrix quasi-definite
(H + Σ + δw I positive definite, −δc I negative definite once δc > 0), and a quasi-definite matrix
has an `LDLᵀ` factorization for every symmetric permutation (Vanderbei, SIAM J. Optim. 5 (1995)
100–113). Before that, a zero or wrong-sign pivot is exactly what inertia correction needs to see:
a pivot with |d| ≤ 1e-14·max|K| counts as zero, and the inertia is read from the signs of D. Ruiz
equilibration on zero pivots (Phase 4 deviation 2) applies to both backends. Solves use 3 steps
of iterative refinement.

**Measured** (release build, this container, `collocation.rs::measure_dense_vs_sparse`: harmonic
oscillator on [0, 10], NODES 3, full solve):

| Intervals | n + m | Dense | Sparse |
|---|---|---|---|
| 50 | 802 | 0.085 s | 0.011 s |
| 100 | 1602 | 0.710 s | 0.083 s |
| 200 | 3202 | (over the dense limit) | 0.007 s |
| 1000 | 16002 | | 0.043 s |
| 4000 | 64002 | | 0.259 s |

Both backends give the same trajectories (x(10) error 1.1e-2 and 2.5e-3 for both at 50 and 100
intervals). All 33 known-optima cases pass with `Sparse` forced (`known_optima.rs::filter_sparse`);
the collocation tests run on both backends. Accuracy: on exponential decay at NODES 6 the sparse
path reproduces the discrete solution to 2.5e-10 (dense 4.6e-11) at tol 1e-10.

**Alternatives considered.** `faer` 0.24 (MIT) has a supernodal sparse Bunch–Kaufman (intranode
LBLᵀ) and would bring pivoting within supernodes, at the cost of about 68 crates without default
features. It was not benchmarked: the in-house code already meets every Phase 5 test and the
dynamic corpus models, adds no dependency, and gives exact control of the zero-pivot rule the
inertia correction relies on. If a later phase (IMODE 5–9, large MPC horizons) hits pivot failures
the quasi-definite argument does not cover, `faer` is the first candidate to measure behind the
same `Kkt` type. Spec §7.3's multifrontal method remains the long-term target for very large
models; the up-looking code is simpler and fast enough at the sizes above.

## Amendment (2026-12-06): `Auto` cutoff lowered from 2000 to 50

**Measured** on Abe's PC (Ryzen 7 5700X, release build of `2f50d09` plus the fix below): every
reference-corpus model (steady state, IMODE 4, IMODE 6) and the curated benchmark models with
n + m ≤ 2000, each solved with `Dense` and with `Sparse` (best of 3 full solves). 266 models;
ratio = sparse time / dense time, geometric mean per band:

| n + m | models | sparse / dense | total dense | total sparse |
|---|---:|---:|---:|---:|
| < 10 | 157 | 1.19 | 14.6 ms | 16.8 ms |
| 10–24 | 62 | 0.99 | 34.3 ms | 33.3 ms |
| 25–99 | 6 | 0.85 | 2.8 ms | 2.0 ms |
| 100–199 | 3 | 0.30 | 38 ms | 22 ms |
| 200–399 | 13 | 0.06 | 0.87 s | 0.03 s |
| 400–799 | 5 | 0.01 | 7.8 s | 0.07 s |
| 800–2000 | 20 | 0.01 | 114 s | 0.78 s |

The solve status was the same with both backends on all 266 models. Iteration counts differed on
29 (mostly 1 vs 2 iterations; the largest gaps are Bryson–Denham 47 vs 113 and a Luus optimal
control problem 4 vs 25, both still faster sparse). `Auto` is now dense only for n + m ≤ 50
(`kkt::AUTO_DENSE_MAX`), where the two are equally fast and the pivoting dense code is kept.
`Dense` still accepts up to `MAX_DENSE_N` = 2000.

**Fix in the same change:** the least-squares multiplier estimate (`filter.rs`, `ls_multipliers`)
built a dense n + m matrix whenever n + m ≤ 2000 regardless of `linear_solver`; it now follows
the same backend choice as the KKT factorization. Before, a square 1000-equation model took
0.9 s for zero iterations with `linear_solver="sparse"`; after, 3 ms.

Benchmark scripts and data: `bench/` (untracked) and the 2026-12-06 timing report.
