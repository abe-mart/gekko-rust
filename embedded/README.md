# GEKKO controllers on a microcontroller

Turns a GEKKO predictive control model into a program for a small microcontroller and tests it on
an emulated Arduino Uno R4. It is not tied to one plant: `examples/` has ten. Method, supported
models and results: [docs/numerical/micro-mpc.md](../docs/numerical/micro-mpc.md).

**Nothing here has run on a real board yet.**

## Set up

- Rust, and GEKKO-RS installed for Python (`maturin develop --release`)
- For emulation: `rustup target add thumbv7em-none-eabihf` and `qemu-system-arm`
  (Debian/Ubuntu: `apt install qemu-system-arm`; `llvm-size` is needed by `measure.py` only)

## Your own model

Write a file with a function `model()` that returns an unsolved GEKKO model
(`IMODE = 6`, `NODES = 2`, `CV_TYPE = 2`), as in [`examples/cstr.py`](examples/cstr.py). Then:

```bash
python embedded/build_controller.py my_model.py -o my_controller.rs
```

If the model uses something the controller cannot do, the command says what. To try it:

```python
from build_controller import Board  # in embedded/

with Board("my_controller.rs", emulated=True) as board:  # emulated=False: a PC program
    r = board.step([50.0, 40.0], [23.1, 22.9])  # set points, measurements
    print(r.u, r.status)
```

In firmware, the generated file defines `Controller`:

```rust
let mut c = Controller::new();
c.set_point([50.0, 40.0]);
let out = c.step(&[t1, t2]);            // once per control interval
if out.status.has_solution() { apply(out.u) } else { safe_state() }
```

## What is here

| | |
|---|---|
| `examples/` | TCLab, stirred reactor, quadruple tank, cart-pole, fed-batch reactor; so far only for the R3: crane, pendulum, magnetic levitation, pH tank, van de Vusse reactor |
| `examples/tclab_closed_loop.py` | 150 cycles against a simulated TCLab and the full solver |
| `measure.py` | Flash, RAM, stack and instruction counts of every example |
| `compare_random.py` | Random models against the full solver |
| `controllers/tclab.rs` | What the generator writes for the TCLab |
| `src/bin/uno_r4.rs`, `memory.x` | Test firmware, linked to the R4's memory sizes |

## Arduino Uno R3

The controller above does not fit an R3. `board="uno_r3"` generates one of two smaller ones for the
same models, as one C header with an integer solver: real-time iteration NMPC, which simulates
the nonlinear model on the board and estimates its states, or linear models at several operating points
([docs/numerical/small-mpc-uno-r3.md](../docs/numerical/small-mpc-uno-r3.md)). Both control the
simulated TCLab as well as the full solver.

```bash
python embedded/build_controller.py embedded/examples/tclab.py --board uno_r3 -o controller.h
```

```c
#include "controller.h"
static lmpc_t mpc;                      // lmpc_init(&mpc) in setup()
float sp[] = {50, 40}, y[] = {t1, t2}, u[LMPC_NU];
uint8_t status = lmpc_step(&mpc, sp, y, u);  // once per control interval
```

With a status of `LMPC_INVALID_INPUT` (a measurement is not finite) `u` repeats the last inputs. With
`LMPC_MODEL_FAILURE` the model could not be simulated: `u` comes from the last plan or a stored
feedback.

`uno_r3/` runs them on a simulated chip. That needs `gcc-avr`, `avr-libc`, `libsimavr-dev` and
`libelf-dev`:

```bash
python embedded/uno_r3/tclab_small_loop.py --nonlinear
python embedded/uno_r3/compare_controllers.py       # all examples: size, time, quality
python embedded/uno_r3/compare_small.py nonlinear   # random models against the full solver
python embedded/uno_r3/robustness.py                # model errors and noise, against full NMPC and linear MPC
python embedded/uno_r3/pid_baseline.py              # the same against tuned PID
```

For a real TCLab, [`uno_r3/tclab_mpc/`](uno_r3/tclab_mpc/README.md) is an Arduino sketch, ready to flash.
So far it has only run in simulation (`python embedded/uno_r3/sketch.py`, which also needs
`arduino-core-avr`).

## Before connecting a real R4 and TCLab

- The [R4 datasheet](https://docs.arduino.cc/resources/datasheets/ABX00080-datasheet.pdf) lists at
  most 8 mA per pin. Check what the TCLab shield draws from the heater and LED pins first.
- The TCLab sketch uses a 3.3 V external analog reference and a 10-bit converter. Check that the R4
  does the same with that sketch.
- `memory.x` starts at address 0 for the emulator. On the board the program starts at `0x4000`,
  after the bootloader, and in practice the controller would be linked into an Arduino sketch.
  That glue (a static library with a C interface) is not written.
- Turn the heaters off when a status has no solution.
