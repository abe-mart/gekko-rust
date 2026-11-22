# GEKKO-RS

A modern, open-source, Rust-native computational backend for the Python
[GEKKO](https://github.com/BYU-PRISM/GEKKO) optimization package. The goal is to run ordinary
GEKKO models for simulation, optimization, estimation, and MPC **without executing APMonitor or
contacting an APMonitor server**.

> **Status: planning (Phase 0).** No code has been written yet. Nothing described here is
> available to install. `SOLVER_EXTENSION = "RUST"` and `pip install gekko-rust` are proposed
> designs, not existing features of GEKKO or of this project.

## Documentation map

| Document | Purpose |
|---|---|
| [docs/SPEC.md](docs/SPEC.md) | Full engineering specification (source of truth) |
| [docs/development/roadmap.md](docs/development/roadmap.md) | Phases, releases, detailed Phase 0/1 task breakdown, risks |
| [docs/architecture/overview.md](docs/architecture/overview.md) | Layers, crate plan, data flow, parser design |
| [docs/architecture/model-schema.md](docs/architecture/model-schema.md) | `raw-gekko/0` and `ir/0` schema drafts |
| [docs/compatibility/gekko-1.3.3-integration-contracts.md](docs/compatibility/gekko-1.3.3-integration-contracts.md) | Audit of GEKKO 1.3.3 internals the adapter depends on |
| [docs/compatibility/manifest.toml](docs/compatibility/manifest.toml) | Machine-readable feature support manifest |
| [docs/decisions/](docs/decisions/README.md) | Architecture decision records |
| [CLAUDE.md](CLAUDE.md) | Workflow and mandatory rules for the development agent |

## Planned layout

```text
crates/      gekko-rs-core, -autodiff, -linalg, -solvers, -gekko (ADR-0010)
examples/    rust/ (pure-Rust models, ADR-0014) and Python GEKKO examples
python/      gekko_rust/ (adapter, result write-back, public API)
tests/       Rust and Python test suites, fixtures
benchmarks/  NLP, DAE, MPC, reference comparisons
docs/        spec, architecture, compatibility, numerical notes, ADRs
tools/       development-only audit scripts
```

## License

Intended: MIT OR Apache-2.0 for new code, subject to dependency audit (license files will be
added with the first code). GEKKO's Python package is MIT-licensed; its bundled APMonitor
executables are not used by this project.
