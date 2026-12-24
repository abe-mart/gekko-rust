# Predictive control on an Arduino Uno R3

An experiment (owner requests, 2026-12-23): can a GEKKO model control something from an Uno R3
(ATmega328P: 16 MHz, 8 bits, no floating-point hardware, 32 KB flash, 2 KB RAM)? The nonlinear
controller of [micro-mpc.md](micro-mpc.md) does not fit. Two smaller ones do, with the full horizon:

- **Linear models**, stored for one or more operating points, with a switch to the nearest one.
- **Pseudo-NMPC**: the board simulates the nonlinear model every cycle and corrects its plan with a
  matrix computed on the PC.

```python
header = gekko_rust.generate_controller(m, "uno_r3")                    # pseudo-NMPC
header = gekko_rust.generate_controller(m, "uno_r3", method="linear", set_points=[[50, 40], [40, 45]])
```

The result is one C header that needs no other file; call `lmpc_init` once and `lmpc_step` every
control interval. Generating needs no compiler. A controller that cannot fit the chip is refused,
with the sizes.

**They have run only on a simulated chip (simavr), never on a board.** The generator is
`crates/gekko-rs-solvers/src/small_mpc/`; the board code there, `small_mpc.h`, is C because the pinned
Rust toolchain has no AVR library. Test firmware and comparisons: `embedded/uno_r3/`.

## Which one

| | Linear, switched | Pseudo-NMPC |
|---|---|---|
| Time per cycle in the examples | 9 to 21 ms, `fed_batch` 1 s | 66 to 216 ms, `fed_batch` 1.2 s |
| RAM left of 2048 B | about 1100 B | 220 to 770 B |
| Works near one operating point | yes | yes |
| Works across the operating range | only as far as the stored models reach | yes |

Use pseudo-NMPC unless its time or RAM is too much.

## Method

**Tables** (on the PC). The model, with the same limitations, is the one
`gekko_rust.generate_controller(m)` describes. At an operating point, the nonlinear controller plans
from there, solved by the filter interior-point method; dynamics, outputs and objective are linearized along that plan, with the curvature of
the model included when the problem stays convex. Eliminating the states leaves a quadratic program
in the free moves. Every limited quantity (input, move, output) is a row, scaled so that the matrix
`G` of what the multiplier of one row does to another has a unit diagonal.

**Limits** (`small_mpc.h`, on the board): coordinate ascent on the dual (Hildreth 1957), in integers.
`G` takes 16 bits per entry, rows and multipliers 32. A limit that does not bind costs a comparison.
At most 40 passes per solve.

**Linear.** The rows without limits are a stored linear function of the state, last inputs and set
points minus bias. The generator chooses the operating points: it lets the nonlinear controller drive
the model through the expected set points, starts with the last state, and adds the state where the
first move is off the most, while the tables fit. The set that is best in closed loop wins. Two or
three points fit.

**Pseudo-NMPC.** One step per cycle of sequential quadratic programming with a fixed Hessian, a form
of the real-time iteration (Diehl et al., J. Process Control 12:577, 2002): simulate along the last
plan (implicit Euler, Newton), get the exact gradient backwards along it (adjoint), correct the plan
with `G`, restore the limits. The solution it converges to is the nonlinear one, whatever the
rounding of `G`. One step is rarely exact to 1e-4, so **"iteration limit" is its normal status**
while the set point or a disturbance changes.

Feedback is GEKKO's output bias in both. States can also be measured and written to `x` directly.

## Results

`compare_controllers.py`: each controller drives the example's nonlinear model for 30 cycles per set
point, with the states measured and no model error. The input difference is to the full nonlinear
controller of the Uno R4, relative to the input's range. Times are simulated clock cycles at 16 MHz.
Flash includes the test program but no Arduino core; 31.5 KiB are available.

| Model | Controller | Points | Flash, KiB | RAM + stack, B | ms per cycle, median (largest) | Input difference, mean (largest) |
|---|---|---|---|---|---|---|
| `tclab` | linear | 1 | 16.8 | 687 + 244 | 16 (81) | 0.10% (0.5%) |
| | pseudo-NMPC | 1 | 23.4 | 1173 + 525 | 162 (251) | 0.08% (3.8%) |
| `quad_tank` | linear | 1 | 17.1 | 703 + 244 | 16 (23) | 0.09% (1.2%) |
| | pseudo-NMPC | 1 | 23.6 | 1025 + 530 | 120 (186) | 0.18% (4.3%) |
| `cstr` | linear | 1 | 15.6 | 671 + 194 | 9 (175) | 0.81% (7.9%) |
| | pseudo-NMPC | 1 | 21.3 | 917 + 351 | 66 (121) | 0.34% (1.3%) |
| `cart_pole` | linear | 2 | 28.0 | 763 + 196 | 21 (650) | 1.33% (13.7%) |
| | pseudo-NMPC | 1 | 24.4 | 1365 + 461 | 216 (307) | 0.71% (2.3%) |
| `fed_batch` | linear | 3 | 28.4 | 619 + 196 | 994 (1165) | 2.99% (22.3%) |
| | pseudo-NMPC | 1 | 21.1 | 1101 + 460 | 1235 (1321) | 0.03% (0.2%) |

- For the first three, the generator chose a single linear model: more did not help. With one model
  instead of several, the mean difference is 10.8 % for `cart_pole` and 35 % for `fed_batch`.
- `cart_pole` needs an answer every 50 ms. Pseudo-NMPC takes 216 ms: right moves, **too slow** for
  that model. The switched linear one is fast enough in most cycles, not in the worst.
- `fed_batch` stops at the 40 passes with limits not met to the 1e-4 tolerance, and both controllers
  say so.

**TCLab with faults** (`tclab_small_loop.py`): 150 cycles against a simulated lab with wrong
parameters, noise and a fan that starts halfway, only the two sensors measured. Temperatures stay
within 0.12 °C (linear) and 0.14 °C (pseudo-NMPC) of those under the full solver.

**Random models** (`compare_small.py`), solved from a state up to 0.1 away from the stored point, with
up to 1000 passes, and up to 20 correction steps for pseudo-NMPC:

| Test | Agree with the full solver | Differ | Unsolvable for both |
|---|---|---|---|
| Linear controller, 120 linear models (first moves, 1e-3) | 109 | 7 | 4 |
| Pseudo-NMPC, 120 linear models (all moves, 1e-3) | 113 | 3 | 4 |
| Pseudo-NMPC, 96 nonlinear models (all moves, 2e-3) | 86 | 9 | 1 |

A model counts as "differ" also when the answer is right but the status is not "converged". Largest
difference: 1.5e-3 (linear), 1.7e-3 (pseudo-NMPC, linear models) and 0.2 (nonlinear; not converged).

## Limits

- **Unstable models.** Pseudo-NMPC simulates the whole horizon from its start. For the `cstr` with
  only its temperature measured, the plan can become impossible to follow: status "model failure",
  and the last inputs are repeated. With the states measured it works. The linear controller is the
  safer choice there, but switching itself can destabilize it: with more operating points the `cstr`
  loop of a prototype was up to 18 % off on average, which is why the generator judges a set in closed loop.
- "Converged" means that no multiplier moved by more than its tolerance in a pass. With many
  limits that nearly coincide, the inputs can still be off by about 1e-3 of their range.
- At most 250 limited quantities over the horizon. Flash grows with their square.
- Parameters of linear models are fixed when the tables are generated.
- No hardware test yet.

## Arduino sketch for the TCLab

[`embedded/uno_r3/tclab_mpc/`](../../embedded/uno_r3/tclab_mpc/README.md) controls a TCLab on its own: sensors,
heaters, a fixed 10 s cycle, safety stops and a log on the serial port. `embedded/uno_r3/sketch.py` builds
it with the Arduino core and runs it on a simulated ATmega328P whose analog inputs and PWM outputs
are connected to the simulated lab, for 1500 s with set point changes and the fan:

- 28.2 KB flash, 1465 bytes of static RAM, 89 bytes of RAM never used;
- about 170 ms per cycle (258 ms in the first).

It also answers the commands of the Python package `tclab`, so that package can read the lab, heat by
hand, and set set points while the board controls. This is tested with the real package on the simulated
board's serial port.

`tests/python/test_tclab_sketch.py` covers settling, timing, memory, implausible and hot sensors, commands
and a hanging program.
