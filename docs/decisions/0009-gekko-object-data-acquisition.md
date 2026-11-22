# ADR-0009: How to obtain data for data-driven GEKKO objects

- **Status:** Proposed: option C, to be confirmed in Phase 0 (roadmap P0-15)
- **Date:** 2026-11-22
- **Spec refs:** §4.2, §13.3

## Context
`pwl`, `cspline`, `bspline`, `arx`/`delay`, `axb`, `qobj`, `state_space` write their numeric data
to files in `m._path` at model-definition time; the in-memory model only holds `"name = type"`
and port connections (contracts §8). These are GEKKO-written data files, not APMonitor model
files, and they exist whether or not APMonitor ever runs.

## Options
A. **Read the data files** GEKKO already wrote (`*.txt`, `*.csv`) with strict, versioned parsers.
   Simple, no GEKKO patching; couples us to file formats (covered by contract tests).
B. **Wrap the object builders** (via `gekko_rust.install_extension()`) to capture arrays in
   memory before GEKKO writes files. No file I/O; only works for models built after the hook.
C. **Both:** prefer captured arrays, fall back to strict file parsing.

## Leaning and Phase 0 plan
C. Phase 0 task P0-15 settles it: write strict parsers for the file formats of `pwl`, `cspline`,
`state_space` and `arx` (the objects most used in the corpus scan, P0-16), prototype the builder
hook, and accept or revise this ADR. Doing this in Phase 0 keeps object data out of the critical
path later and validates that `RawModel` can carry object data. Until accepted, all data-driven objects are `unsupported` in the manifest and
raise `UnsupportedFeatureError` naming the object.

## Note on spec compliance
Reading these files does not invoke APMonitor and is not "generating APMonitor files for
execution", but it must be recorded explicitly in the no-APM proof so reviewers can see exactly
which files the Rust path reads.
