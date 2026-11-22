# ADR-0005: Integrate via a small `SOLVER_EXTENSION` dispatch patch

- **Status:** Accepted (implemented in Phase 3)
- **Date:** 2026-11-22
- **Spec refs:** §1.1, §4.2, §20.3, Rule 2, Rule 5
- **Amended by:** ADR-0012 (upstream proposal is a generic backend hook, not a `"RUST"` special case)

## Context
Observed in unpatched 1.3.3 (contracts §11): `SOLVER_EXTENSION="RUST"` is accepted by option
validation, `solve()` routes to `solver_extension()`, which then raises because `SOLVER` is an
int by default, and otherwise raises "library not recognized". No fallback to APMonitor occurs.

## Decision
1. First ship `gekko_rust.solve(m)` and `gekko_rust.compile_model(m)`, independent of dispatch.
2. Then provide a minimal patch to `gekko/gk_solver_extension.py`:
   - Check `solver_library` for `"RUST"` **before** the `isinstance(solver, int)` check.
   - Call `self.solver_extension_rust(disp)`, which lazily imports `gekko_rust` and raises
     `ImportError` with install instructions if missing. Never falls back.
   - Correct the existing error message (`0` is GEKKO, `1` AMPL, `2` Pyomo).
3. Do not use `solve_with_converter`/`GKConverter.store`, which assume scalar results.
4. Distribute the patch as (a) `patches/gekko-1.3.3-rust-extension.patch`, (b) an opt-in runtime
   hook `gekko_rust.install_extension()` that wraps `GEKKO.solver_extension` (for users who cannot
   patch GEKKO), and (c) an upstream PR once Phase 3 is demonstrably useful. The project never
   depends on upstream acceptance.
5. Reject `GEKKO(remote=True)` models on the Rust path: the constructor has already contacted the
   APMonitor server (contracts §11.5), and we cannot claim "no server communication" otherwise.

## Consequences
GEKKO's default path is byte-for-byte unchanged when `SOLVER_EXTENSION` is not `"RUST"`.

## Validation
- Default-path regression: with patch applied, `SOLVER_EXTENSION=0` still reaches the APMonitor
  launch (caught by guard) exactly as before.
- Rust path under `no_apmonitor` fixture: no subprocess, no socket, no APM files in `_path`, none
  of `_build_model/_write_csv/_generate_dbs_file/_write_solver_options/_write_info/load_results/
  load_JSON` called.
- Missing `gekko_rust` → `ImportError`, not fallback.

## Implementation notes (Phase 3)
- `patches/gekko-1.3.3-rust-extension.patch` (2 files, +20/−3 lines) applies to the PyPI 1.3.3
  wheel and to the `v1.3.3` tag. Besides the `"RUST"` branch and `solver_extension_rust`, it
  passes `debug=debug` from `solve()` to `solver_extension()` (new keyword with default 1, so
  existing callers are unaffected): without it the Rust path could not honour `debug=0`.
- `gekko_rust.install_extension()` wraps both `GEKKO.solve` (to keep `debug`) and
  `GEKKO.solver_extension`; `uninstall_extension()` restores them. Models without
  `SOLVER_EXTENSION="RUST"` call the original methods unchanged.
- A numeric `m.options.SOLVER` is ignored on the Rust path (manifest `opt.solver`).
- Tests: `tests/python/test_solve.py` (dispatch, default-path regression, patch applied to a
  copy of GEKKO in a subprocess, missing `gekko_rust` → `ImportError`).
