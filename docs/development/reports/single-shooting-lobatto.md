# Report: single shooting with lobatto on Energy_Dispatch #3

Branch `single-shooting-lobatto`, from main at the energy-dispatch-lobatto merge. Not merged.

## Before and after the elastic form (unchanged defaults: dense BFGS)

| Code | Result | Time |
|---|---|---|
| Before the elastic form (fccdf6c) | line search failed at 1004.4855, 882 it. | 150 s |
| After it (main) | max_iter (1000) at 1007.57, not finished | > 12 min (stopped) |
| This branch | max_iter (1000) at 1007.5652 | 305 s |
| This branch, `hessian fd` | converged, 1003.47422409 (= IMODE 6), 112 it. | 162 s |

Single shooting with the dense BFGS never solved this model; the elastic form made it much slower.

## Where the time went (py-spy, release build)

1. **Setup, about 20 s, before and after.** `ShootingOcp::build` filled a `BTreeSet` of Hessian
   pairs for every eliminated variable. In single shooting a late interval depends on every
   earlier decision, so each insertion set is quadratic in the columns. The dense BFGS needs only
   which columns are nonlinear, and the column groups only serve the global finite differences.
   Now the pairs are built only when the Hessian form needs them, each interval's dependency set
   is added once, and the groups are computed only for `hessian fd`.
2. **Sparse ordering, about 8 s.** `minimum_degree` formed each clique with `d²` set insertions;
   the KKT pattern here has a dense 500 × 500 Hessian block. Up to order 16384 it now runs on a
   bit matrix (`n²/8` bytes): the same graph, degrees and heap, so the same ordering
   (`minimum_degree_bitset_equals_the_set_version` checks this on random patterns, including
   the word boundaries).
3. **The elastic slots as integration inputs.** Free variables are integration inputs (A-47), so
   the 200 slot copies became columns that every later interval "depends" on: 500 instead of 300
   nonlinear columns, 204k instead of 123k Jacobian entries. No DAE equality reads a slot.
   `Dae::inputs_used` now marks the inputs that a DAE equality reads structurally, and only those
   enter `θ_k`. The others cannot move the integrated values, so this changes no value or
   derivative; in multiple shooting it shrinks the BFGS elements (Energy #3 lobatto: 65 → 74
   iterations, same objective 1003.4742241).

10 iterations: 28.4 s → 2.5 s. Factorization now takes nearly all of the remaining time (about
0.3 s per iteration).

## Convergence (not changed)

The dense BFGS on 300 nonlinear columns does not converge on this degenerate problem (before
the elastic form it failed its line search; now it reaches the iteration limit). `hessian fd`
converges to IMODE 6's answer in 112 iterations, but each Hessian costs about 300 integrations
(105 of its 162 s). Multiple shooting, the default, solves it in 0.7 s. Possible follow-up: give
single shooting the retry of shooting.md §5.6 (dense BFGS, then differences); here that would
cost the 305 s of the failed BFGS solve first.

## Tests

- New: `minimum_degree_bitset_equals_the_set_version` (linalg),
  `inputs_no_equality_reads_are_not_integration_inputs` (shooting_ocp).
- `cargo test --workspace --release`: 196 passed, 0 failed, 2 ignored. fmt and clippy
  (`--workspace --all-targets`, and `-p gekko-rs-gekko --features python`) clean.
- Full pytest: 1580 passed, 0 failed (306 s). ruff on python/ and tests/ clean.
