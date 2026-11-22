# ADR-0012: Seek a generic external-backend hook upstream instead of a fork

- **Status:** Accepted (strategy)
- **Date:** 2026-11-22
- **Amends:** ADR-0005 (item 4)
- **Spec refs:** §4.2, §20.3

## Context
Hardcoding `"RUST"` into GEKKO's `solver_extension()` is the smallest patch, but a GEKKO-specific
fork is a maintenance burden and the maintainers may prefer something general.

## Decision
1. Interim (Phase 3): ship the ADR-0005 patch file and the opt-in `gekko_rust.install_extension()`
   runtime hook, so users are never blocked on upstream.
2. Upstream proposal (start the conversation early, after Phase 1, with a working demo): a small,
   backend-neutral hook in GEKKO, for example
   `gekko.register_solver_extension(name, solve_fn)` with dispatch in `solver_extension()` that
   checks registered names before the `SOLVER`-must-be-a-string check. It would also let the
   existing AMPL/Pyomo converters register themselves. Plus the error-message fix.
3. Prepare: a minimal PR with tests showing the default path is unchanged, and an issue first to
   ask maintainers which shape they prefer. Track the outcome here.
4. Never depend on acceptance (spec §20.3). If upstream adds the hook, `gekko_rust` registers
   itself through it and the patch file is retired for those GEKKO versions.
