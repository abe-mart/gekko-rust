# Embedded (`no_std`) build: scope and plan

Status: analysis and throwaway spike, 2026-12-12. Nothing in the repository was changed to write this.
Spike artifacts (patch, firmware probe, host harness) are in the project files under
`gekko-rs/embedded-spike/`. For chips too small for this plan (the Arduino Uno R4), a generated
fixed-size controller exists instead: [micro-mpc.md](../numerical/micro-mpc.md).

## Summary

- **The four solver crates already compile for a microcontroller.** In a scratch copy, `gekko-rs-core`,
  `-autodiff`, `-linalg` and `-solvers` built as `#![no_std]` + `alloc` for `thumbv7em-none-eabihf`
  (Cortex-M4F/M7) after a mechanical patch of 155 added and 101 removed lines. `gekko-rs-gekko`
  (Python bindings, JSON, the GEKKO parser) stays host-only and is not needed on the device.
- **It runs.** The spike firmware builds a small nonlinear MPC on the device (model builder,
  collocation transcription, AD, filter interior point), solves it under QEMU on an emulated
  Cortex-M4 and Cortex-M7, and gets the same status, iteration count and objective (to the 6 printed
  digits) as the host build. Flash: 233–259 KiB for the whole stack.
- **Memory is the hard limit, not `std`.** The smallest useful MPC (1 state, 10 steps) needs about
  110 KiB of heap during the solve; 2 states × 20 steps × 3 nodes needs about 520 KiB. So it fits
  STM32H7 / Teensy 4 / ESP32-S3-class parts and does not fit classic Arduinos (2–32 KiB RAM).
- **Double-precision FPU matters ~5×.** The same solve takes 4–6× fewer instructions on a
  Cortex-M7 (hardware `f64`) than on a Cortex-M4F (software `f64`).
- **The normal build need not change.** Everything below goes behind a default `std` feature. The
  std path keeps calling the same `std` float functions, `HashMap` and `Instant` it calls today, so
  results stay bit-identical and the existing test suite and frozen reference fixtures are the check.

## 1. What blocks `no_std` today

Line numbers are on `main` at 7fff2fe (non-test code only).

| Crate (lines) | Item | Where | Fix | Severity |
|---|---|---|---|---|
| all | implicit `std` prelude (`Vec`, `String`, `Box`, `format!`, `vec!`) | everywhere | `extern crate alloc` + a crate prelude | mechanical |
| all | `std::{cmp, iter, mem, slice, ops, marker, fmt, f64::consts}` | ~40 sites | rename to `core::` | mechanical |
| all | inherent `f64` math (`sqrt exp ln log10 powf powi sin cos tan asin acos atan sinh cosh tanh fract`) | core `compile.rs:35–99` (the expression evaluator), `grid_fit.rs:507,539`, `transcribe.rs:45,74,78`; autodiff `local.rs`, `lib.rs`; linalg `dense.rs` (1 `sqrt`); solvers `filter, ipm, kkt, nlp, integrate, shooting, shooting_ocp` | `math` shim: `std` methods under `std`, `libm` otherwise | mechanical, **affects numerics** (see §4) |
| core (5,952) | `HashMap` in the hash-consing index | `expr.rs:10,209` | `hashbrown` (no_std) or `BTreeMap` under `not(std)` | small |
| core | `impl std::error::Error` | `diag.rs:161` | `core::error::Error` (needs Rust 1.81; workspace MSRV says 1.80, toolchain pins 1.97) or gate on `std` | trivial |
| core | `serde` optional feature pulls `serde/std` via the workspace dep | `Cargo.toml` | `default-features = false, features = ["alloc", "derive"]` | trivial |
| core | `libm` | already a dependency, but only for `erf`/`erfc` (`compile.rs:91–92`) | becomes the no_std math backend | none |
| autodiff (1,507) | `BTreeSet` | `lib.rs:35`, `coloring.rs:241` | `alloc::collections` | trivial |
| linalg (1,794) | `impl std::error::Error`, `BinaryHeap`/`BTreeSet`/`VecDeque` | `lib.rs:46–60`, `sparse.rs:33–34,199` | `core::error`, `alloc::collections` | trivial |
| solvers (8,951) | `std::time::Instant` for `max_time` and stats | `filter.rs:17,183,612,1060,1164,1248`; `ipm.rs:13,424,933`; `minlp.rs:27,199`; `sequential.rs:22,70`; `shooting_ocp.rs:41,831,1831,1904` | `Clock` trait: `Instant` under `std`, user-supplied tick source (or none) on the device | **design** |
| solvers | env-var switches `GKDBG`, `GK_NOSCALE` and `eprintln!` debug output | `filter.rs:433,615,641,647,1253` | gate on `std` (device gets defaults) | trivial |
| solvers | `HashMap` | `sequential.rs:21,71` (`&str` → index), `shooting_ocp.rs:325,1220` | `hashbrown`/`BTreeMap` | small |
| gekko (host only) | `pyo3`, `serde_json`, parser | whole crate | stays `std`; not part of a device build | n/a |

Not blockers, but they matter on a device:

- **The model cannot be shipped as data yet.** `Model` and `ExprArena` do not implement `Serialize`
  (only their parts do), so today the device has to build and transcribe the model itself, which
  costs flash and a setup heap peak about as large as the solve.
- **The initial state appears to be baked into the transcription.** The `t_0` copy of each state is a
  fixed variable (`transcribe.rs:411`), so a receding-horizon loop needs either an initial-condition
  parameter or a cheap bound update, not a rebuild every cycle. Warm starts are already supported
  (`filter::solve` takes `x0`).
- **Allocation churn.** One solve makes 500–6,500 heap allocations (table below). That is fine for a
  one-off solve, but a controller that runs for months on a simple first-fit heap risks
  fragmentation.
- **Panics.** 36 explicit `unwrap/expect/assert/panic` sites in non-test code of the four crates,
  plus slice indexing. On a microcontroller a panic is a reset. The expression evaluator is tape-based,
  not recursive, so stack depth should not grow with the size of the model (not measured).
- **Iteration and time caps already exist** (`SolveOptions::max_iter`, `max_time`). Only the clock
  behind `max_time` is missing on the device.

## 2. Memory and speed, measured

The model is a cascade of `nx` first-order states with `tanh` coupling, driven by `nu` bounded
inputs, tracking a setpoint with a small input penalty. It uses collocation with `N` steps and `nodes`
per step and `tol = 1e-6`, and everything converged in 8–10 iterations. The heap was measured with a
counting allocator. The **32-bit** rows come from the firmware probe under QEMU (mps2-an386 Cortex-M4,
mps2-an500 Cortex-M7). The **64-bit** rows come from the host build; 32-bit is about 0.83× of 64-bit
where both were run.

"Retained" is the compiled model plus AD structures, which are kept across MPC cycles. "Solve peak" is
the additional heap high-water mark during one solve. The RAM needed on the device is roughly
retained + solve peak. The setup peak only counts if the model is built on the device.

| nx | nu | N | nodes | n | m | setup peak | retained | solve peak | device RAM (≈) | allocs/solve |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 10 | 2 | 32 | 20 | 48 KiB | 23 KiB | 84 KiB | **~110 KiB** | 527 |
| 2 | 1 | 10 | 2 | 53 | 40 | 86 KiB | 42 KiB | 77 KiB | **~120 KiB** | 1,153 |
| 2 | 1 | 20 | 3 | 183 | 160 | 336 KiB | 170 KiB | 354 KiB | **~520 KiB** | 3,212 |
| 4 | 2 | 20 | 3 | 366 | 320 | 666 KiB | 337 KiB | 726 KiB | **~1.1 MiB** | 6,542 |
| 4 | 2 | 40 | 3 | 726 | 640 | (64-bit: 1,603) | (787) | (1,767) | ~2.1 MiB est. | 12,678 |
| 8 | 2 | 30 | 3 | 1,030 | 960 | (1,928) | (919) | (2,697) | ~3.0 MiB est. | 19,653 |
| 10 | 3 | 50 | 3 | 2,163 | 2,000 | (3,946) | (1,870) | (6,542) | ~7 MiB est. | 44,336 |

Above the smallest sizes the memory grows roughly linearly, at about 1.5 KiB per variable + constraint
on 32-bit, because the sparse LDLᵀ is used above `n + m = 50`. There is a fixed overhead of about
80 KiB per solve even for the smallest case, which has not been profiled yet. It is the first thing
to shrink in Stage 3.

The solve cost is counted in instructions retired under QEMU `-icount`. Times on real hardware are
**estimates** at 1.0–1.5 cycles per instruction and ignore flash wait states and cache effects, so
they need checking on a board.

| case | host (x86-64) | Cortex-M7, hw f64 | est. @ 480 MHz (STM32H7) | Cortex-M4F, sw f64 | est. @ 168 MHz (STM32F4) |
|---|---|---|---|---|---|
| 1×1, N=10 | 0.4–0.7 ms | 2.6 M instr | 5–8 ms | 16.8 M instr | 100–150 ms |
| 2×1, N=10 | 0.4 ms | 3.3 M | 7–10 ms | 14.3 M | 85–130 ms |
| 2×1, N=20×3 | 1.7 ms | 14.3 M | 30–45 ms | 58.2 M | 0.35–0.5 s |
| 4×2, N=20×3 | 4.0 ms | 34.9 M | 75–110 ms | 135.7 M | 0.8–1.2 s |

### What that means for boards

| Board / MCU | RAM | f64 | Verdict |
|---|---|---|---|
| Arduino Uno / Nano (ATmega328P) | 2 KiB | none (8-bit) | No. |
| Arduino Uno R4 (RA4M1, M4 48 MHz) | 32 KiB | software | No: the smallest case needs ~110 KiB. |
| Arduino Nano ESP32, ESP32-S3 boards | 512 KiB (+ PSRAM on some) | software | Small MPC (≤ ~150 n+m) in internal RAM; larger in PSRAM. Probably 0.1 s-class per solve. Xtensa needs the Espressif Rust toolchain. |
| Raspberry Pi Pico 2 (RP2350, M33 150 MHz) | 520 KiB | double coprocessor | Plausible for small MPC; not measured. |
| Arduino Giga R1 / Portenta H7 (STM32H747, M7 480 MHz) | 1 MiB | hardware | **Best Arduino fit**: up to ~1 MiB problems, small MPC in about 10 ms. |
| Teensy 4.x (i.MX RT1062, M7 600 MHz) | 1 MiB | hardware | Same class as the H7. |

To use it from an Arduino sketch, viper would be built as a Rust `staticlib` with a small C ABI
(`mpc_init`, `mpc_step(x0, sp, u_out)`) and linked into the Arduino core for that board. The
alternative is to write the firmware in Rust directly (cortex-m-rt or Embassy, or esp-hal).

## 3. Staged plan

| Stage | Work | Effort | Changes normal build? |
|---|---|---|---|
| **0. Feature gate** | Add a default `std` feature on core/autodiff/linalg/solvers and `cfg_attr(not(feature = "std"), no_std)` with `extern crate alloc`. Do the `std::` → `core::`/`alloc::` renames, add the `math` shim module, use `hashbrown` under `not(std)`, gate the `GKDBG`/`GK_NOSCALE`/`eprintln!` debug paths on `std`, and fix the serde default features. Add a CI job that runs `cargo build --no-default-features --target thumbv7em-none-eabihf -p gekko-rs-solvers`. | 1–2 days (the spike did the mechanical part in about an hour) | No. The std path is unchanged; full test suite + reference fixtures confirm. |
| **1. Device API + demo** | Add a `Clock` trait in `SolveOptions` so `max_time` works with a board timer, and update the initial state and setpoints per cycle without rebuilding. Add an example firmware crate and run it under QEMU in CI (the spike probe is the starting point). Optional: a C ABI `staticlib` for Arduino or C hosts. | 3–5 days | No (`Instant` stays the std clock). |
| **2. Ship models, don't build them** | Make `Model` serializable, or define a compact "compiled tape" format, and load it with `postcard` on the device. Then transcription and the builder can be left out of the firmware, which removes the setup peak and some flash. | 3–5 days | No, additive. |
| **3. Bounded memory** | Profile the ~80 KiB fixed solve overhead. Add a `SolverWorkspace::new(&model, &opts)` that allocates everything once and reports its size in bytes up front, with `solve_with(&mut ws)` making zero allocations in the steady state. Replace error-path `format!` strings with codes under `not(std)`. | 1–2 weeks | The std API keeps `solve()` as a wrapper; internals change, guarded by the test suite. |
| **4. Real-time hardening** | When the deadline is hit, return the best feasible iterate. Measure stack use, audit the panic sites, and run a long-duration fragmentation test on hardware. f32 is not recommended: choose a part with a double-precision FPU instead. | 1 week + hardware | No. |

Stages 0–1 alone give a working MCU build for boards with roughly 256 KiB of RAM or more. Stages 2–3
are what make it a dependable embedded controller.

## 4. Will this change normal behaviour?

No, if it is done as above. The specific risks are:

- **Float math.** `libm` and the platform `std` math can differ in the last bit for
  `exp/ln/sin/powf`, so the `math` shim must call the `std` methods whenever `std` is on. Only the
  device build uses `libm`, and it showed the same iteration counts and objectives to 6 digits in the
  spike. `sqrt` is exactly rounded in both.
- **Hash maps.** `expr.rs` uses its map only for lookup, so iteration order cannot leak into results.
  The two `shooting_ocp.rs` maps should keep `std::HashMap` under `std`, or move to `BTreeMap` for
  both builds, after checking whether anything iterates over them.
- **MSRV.** `core::error::Error` needs Rust 1.81. Either bump `rust-version` from 1.80 (the toolchain
  pin is already 1.97) or keep the `Error` impl under `std`.
- **Performance.** `Clock` and the shim are inlined trait calls, so there is no measurable host cost.
  The `hashbrown` swap is device-only.
