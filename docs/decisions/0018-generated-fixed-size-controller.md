# ADR-0018: Generated fixed-size controller for microcontrollers

- **Status:** Accepted (owner, 2026-12-23: "Please build this out on a new branch"; "I want it to
  be general purpose"); amends ADR-0010 (a sixth crate) and SPEC §25 rule 10 for this feature
- **Date:** 2026-12-23
- **Spec refs:** §25 rule 9 (independent core), rule 10 (no codegen while foundations are
  unresolved), future "code generation and embedded deployment"

## Context

The owner wants GEKKO-designed predictive controllers on an Arduino Uno R4: 32 KiB RAM, 256 KiB
flash, 48 MHz Cortex-M4F, `f32` hardware only. The full solver compiles for such chips but needs
about 110 KiB of heap for its smallest useful problem and software `f64`
([embedded-no-std.md](../architecture/embedded-no-std.md)). The owner's requirement is a general
tool, with the TCLab as the first example, not a TCLab controller.

## Decision

1. **Generate, do not port.** The PC does everything that depends on the model's structure:
   elimination, differentiation, tables. The device gets straight-line code and a solver whose
   arrays are sized by constants.
2. **New crate `gekko-rs-micro`**: `no_std`, no heap, `f32`, depends only on `libm`. It knows
   nothing about GEKKO, the IR or a plant; a plant is an implementation of its `Problem` trait.
3. **The generator is a module of `gekko-rs-core`** working on the IR, so it is usable without
   Python (ADR-0014).
4. **Same problem as `m.solve()`** (`NODES = 2`, `CV_TYPE = 2`). Anything the controller cannot
   represent is refused with all reasons listed.
5. **Differential dynamic programming with an augmented Lagrangian**, not an interior point
   method: memory is linear in the horizon with small constants, input limits hold at every
   iterate, and warm starts are cheap.
6. **`embedded/` is its own workspace.** It needs a bare-metal target and other build settings.
   Tests run the real firmware image under QEMU.

## Alternatives

- *The full solver in `no_std`*: at least three times too large for this chip, still right for
  chips with 512 KiB or more.
- *Linearize and solve a condensed QP*: smaller, but it solves a different problem from
  `m.solve()`, and nonlinear models are the point of GEKKO.
- *An explicit lookup law*: grows exponentially with the number of states and parameters.

## Consequences

- A second solver to maintain. It is checked against the full solver on every change, on the PC
  and emulated.
- Implicit DAEs, dead-band objectives and integers are out until someone needs them.
- Validation on hardware is open.

## Amendment (2026-12-24): Arduino Uno R3

The owner asked for the same call to serve an Uno R3 (32 KB flash, 2 KB RAM, 8 bits), where the
controller above does not fit. `board="uno_r3"` therefore generates an approximate controller
([small-mpc-uno-r3.md](../numerical/small-mpc-uno-r3.md)): real-time iteration NMPC
(called pseudo-NMPC at first), or the linearized
quadratic program rejected above for the R4.

- The generator is `gekko-rs-solvers::small_mpc`: it needs the full solver for its operating points.
  It takes the problem from `gekko-rs-core::codegen::MicroProblem`, as the R4 source does.
- The board code is C99, since stable Rust ships no library for AVR, and is part of the generated
  header.
