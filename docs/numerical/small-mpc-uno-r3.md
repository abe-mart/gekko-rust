# Predictive control on an Arduino Uno R3

An experiment (owner requests, 2026-12-23): can a GEKKO model control something from an Uno R3
(ATmega328P: 16 MHz, 8 bits, no floating-point hardware, 32 KB flash, 2 KB RAM)? The nonlinear
controller of [micro-mpc.md](micro-mpc.md) does not fit. Two smaller ones do, with the full horizon:

- **Linear models**, stored for one or more operating points, with a switch to the nearest one.
- **Real-time iteration NMPC** (RTI-NMPC; called pseudo-NMPC before): the board simulates the nonlinear
  model every cycle and corrects its plan with a matrix computed on the PC.

```python
header = gekko_rust.generate_controller(m, "uno_r3")                    # RTI-NMPC
header = gekko_rust.generate_controller(m, "uno_r3", method="linear", set_points=[[50, 40], [40, 45]])
```

The result is one C header that needs no other file; call `lmpc_init` once and `lmpc_step` every
control interval. Generating needs no compiler. A controller that cannot fit the chip is refused,
with the sizes.

**They have run only on a simulated chip (simavr), never on a board.** The generator is
`crates/gekko-rs-solvers/src/small_mpc/`; the board code there, `small_mpc.h`, is C because the pinned
Rust toolchain has no AVR library. Test firmware and comparisons: `embedded/uno_r3/`.

## Which one

| | Linear, switched | RTI-NMPC |
|---|---|---|
| Time per cycle in the examples | 9 to 21 ms, `fed_batch` 1 s | 70 to 780 ms, `fed_batch` 1.3 s |
| RAM left of 2048 B | about 1100 B | 220 to 1100 B |
| States | from the model, or measured | estimated from the outputs, or measured |
| Works across the operating range | only as far as the stored models reach | yes |
| Works for unstable models with only outputs measured | no | yes, see [Limits](#limits) |

Use RTI-NMPC unless its time or RAM is too much. If the model is nearly linear, both do the same.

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

**RTI-NMPC.** One or a few steps per cycle of sequential quadratic programming with a fixed Hessian and
exact gradients: a real-time iteration (Diehl et al., J. Process Control 12:577, 2002; "level C" of the
multi-level iteration, Bock et al. 2007): simulate along the last
plan (implicit Euler, Newton), get the exact gradient backwards along it (adjoint), correct the plan
with `G`, restore the limits. The solution it converges to is the nonlinear one, whatever the
rounding of `G`. One step is rarely exact to 1e-4, so **"iteration limit" is its normal status**
while the set point or a disturbance changes.

What the generator adds for RTI-NMPC:

- **State estimator** (`estimate.rs`). A steady-state Kalman filter for the states and one slowly changing
  unknown per measured CV, which removes offsets. The unknowns are parameters the user names
  (`unknowns={"ta": 2.0}`), otherwise a constant in a state's rate or in an output, whichever the
  outputs show best. Up to four sets of gains are blended over the range, only as many as reduce the
  error by more than 10 %. Default noise, relative to what the full input range does in one step: 0.02
  on the states, 0.01 on the unknowns, 0.03 on the outputs; `noise={"tc1": 0.2}` replaces the last. The
  prediction takes a second-order step (SDIRK2, Alexander 1977): with the plan's implicit Euler step the
  fast unstable examples fell, also under full NMPC.
- **Planning around a feedback** for unstable models (Rossiter, Kouvaritakis & Rice, Automatica 34:65,
  1998): inputs are a stored state feedback plus what is optimized. One stored matrix can then correct
  the whole horizon. The generator leaves it out where the run below is better without it.
- **Choice by closed-loop runs** (`follow.rs`). A copy of the board's controller drives the model through
  `set_points` with stored matrices from 12 states of that way and 1, 3 or 10 corrections per cycle: once
  exactly, and with inputs 10 % weaker and stronger. The cheapest good choice wins. The header says how far
  the inputs were from full NMPC; **a large number there is a warning**. More stored matrices are added if
  they reduce the difference by 20 %; no example needed one. Generating takes 1 to 25 s.
- **Fallback.** If the model cannot be simulated, the status is "model failure" and the inputs are those of
  the last plan, corrected by the feedback; without a plan, those of a stored linear law.

The board also stops Newton's method for the plan at a relative step of 1e-2 instead of 2e-6: 20 to 25 %
less time per correction, same closed loop.

**Tried and dropped:** more corrections between two samples, as in advanced-step real-time iteration
([Frey et al. 2024](https://publications.syscop.de/Frey2024a.pdf)). With enough corrections inside the
cycle they gained nothing in these examples. Long later steps with accurate cost integration
([Frey et al. 2025](https://publications.syscop.de/Frey2025.pdf)) were not tried.

The linear controller has GEKKO's output bias as its feedback. With either, measured states can be written
to `x` directly before `lmpc_step`.

## Results

`compare_controllers.py`: each controller drives the example's nonlinear model for 30 cycles per set
point, with the states measured and no model error. The input difference is to the full nonlinear
controller of the Uno R4, relative to the input's range. Times are simulated clock cycles at 16 MHz.
Flash includes the test program but no Arduino core; 31.5 KiB are available.

| Model | Controller | Points | Flash, KiB | RAM + stack, B | ms per cycle, median (largest) | Input difference, mean (largest) |
|---|---|---|---|---|---|---|
| `tclab` | linear | 1 | 16.9 | 683 + 244 | 16 (81) | 0.10% (0.5%) |
| | RTI-NMPC | 1 | 24.8 | 1169 + 558 | 128 (734) | 0.00% (0.0%) |
| `quad_tank` | linear | 1 | 17.1 | 699 + 240 | 16 (23) | 0.09% (1.2%) |
| | RTI-NMPC | 1 | 25.0 | 1021 + 573 | 92 (515) | 0.17% (4.0%) |
| `cstr` | linear | 1 | 15.6 | 667 + 194 | 9 (175) | 0.81% (7.9%) |
| | RTI-NMPC | 1 | 27.8 | 1001 + 364 | 73 (669) | 0.11% (0.9%) |
| `cart_pole` | linear | 2 | 28.0 | 759 + 196 | 21 (650) | 1.33% (13.7%) |
| | RTI-NMPC | 1 | 24.8 | 1361 + 462 | 172 (262) | 0.71% (2.3%) |
| `fed_batch` | linear | 3 | 28.4 | 615 + 196 | 994 (1165) | 2.99% (22.3%) |
| | RTI-NMPC | 1 | 21.5 | 1097 + 461 | 1267 (1386) | 0.01% (0.1%) |

- For the first three, the generator chose a single linear model: more did not help. With one model
  instead of several, the mean difference is 10.8 % for `cart_pole` and 35 % for `fed_batch`.
- `cart_pole` needs an answer every 50 ms. RTI-NMPC takes 172 ms: right moves, **too slow** for that
  model. The switched linear one is fast enough in most cycles, not in the worst.
- `fed_batch` stops at the 40 passes with limits not met to the 1e-4 tolerance, and both controllers
  say so.

**Model errors, disturbances and noise** (`robustness.py`). Set points over the whole range, 200 to 320
cycles; only the CVs are measured, with noise. The plant has inputs that are 4 to 15 % too strong or weak or
shifted, constant disturbances, and accurate integration. The number is the weighted RMS distance to the set
points, jumps included, so even a perfect controller has some. All but the last column run on the PC, to
convergence in double precision.

| Model | Full NMPC, output bias | Full NMPC, board's estimator | Linear MPC, board's estimator | **RTI-NMPC, R3**, 6 noise samples |
|---|---|---|---|---|
| `tclab` | 9.31 | 9.35 | 9.35 | 9.25 to 9.35 |
| `quad_tank` | 1.77 | 1.79 | 1.79 | 1.79 |
| `crane` (load as a pendulum) | 0.859 | 0.841 | 0.841 | 0.839 to 0.846 |
| `pendulum` (upright, on a cart) | falls | 0.450 | 0.444 | 0.445 to 0.457 |
| `van_de_vusse` (gain changes sign) | 0.443 | 0.439 | 2.52 | 0.439 to 0.440 |
| `ph_tank` (neutralization) | 0.419 | 0.297 | 1.18 | 0.52 to 0.62 |
| `cstr` (unstable) | 21.0 | 3.19 | runs away | 3.72 to 3.95 |
| `maglev` (magnetic levitation) | falls | 1.07 | falls | 1.06 to 1.14 |

- Linear MPC is as good for the first four and fails or loses much for the last four. Its model is linearized at
  the first set point.
- An output bias cannot hold an unstable model, not even with full NMPC. The estimator can.
- `ph_tank` stays twice as far off as full NMPC: 10 corrections are not enough next to its steep part.
- The previous version of this controller got 21.6 for `cstr`, 1.35 for `van_de_vusse` and 1.02 for `ph_tank`, and
  lost `pendulum` and `maglev`. (Three examples changed slightly since: needless limits removed; the pendulum's
  set points were 1 m apart.)

**Against well-tuned PID** (`pid_baseline.py`). The same plants, errors, noise, input limits and cycles. Every PID has a
filtered derivative, set point weight and anti-windup. "Enhanced" adds static feedforward from the model, set
point filters, decoupling, gains scheduled over the range, and for `ph_tank` the inverse titration curve. The
tuning (`pid_tuning.json`) is by global optimization on simulated runs of the model with 10 % wrong inputs (5 % for
`maglev`), with the predictive controller's own objective. RMS distance to the set points over 6 noise samples, lower
is better; "backwards" is the same set points in reverse order:

| Model | Plain PID | Enhanced PID | RTI-NMPC, R3 | Backwards: plain | enhanced | RTI-NMPC |
|---|---|---|---|---|---|---|
| `tclab` | 8.70 to 9.45 | 8.72 to 9.60 | 9.25 to 9.35 | 9.83 to 10.7 | 10.3 to 10.9 | 10.3 to 10.4 |
| `quad_tank` | 1.91 to 1.94 | 1.61 to 1.63 | 1.79 | 1.86 to 1.89 | 1.63 to 1.66 | 1.87 to 1.88 |
| `crane` | 0.805 to 0.806 | 0.818 to 0.832 | 0.839 to 0.846 | 0.726 to 0.727 | 0.702 to 0.750 | 0.762 to 0.766 |
| `pendulum` | 0.448 to 0.453 | 0.444 to 0.451 | 0.445 to 0.457 | 0.426 to 0.431 | 0.422 to 0.432 | 0.384 to 0.396 |
| `van_de_vusse` | 0.483 to 0.544 | 0.444 to 0.447 | 0.439 to 0.440 | 0.561 to 0.601 | 0.450 to 0.451 | 0.443 to 0.444 |
| `ph_tank` | 0.362 to 0.368 | 0.334 to 0.342 | 0.52 to 0.62 | 0.339 to 0.348 | 0.289 to 0.294 | 0.58 to 0.63 |
| `cstr` | 3.22 to 3.78 | 3.22 to 9.63 | 3.72 to 3.95 | 3.20 to 3.66 | 3.18 to 4.21 | 3.52 to 3.68 |
| `maglev` | 2.39 to 2.44 | 1.97 to 1.98 | 1.06 to 1.14 | 2.21 to 2.23 | 2.24 to 2.29 | 1.24 to 1.26 |

- By this number a tuned PID is a match for predictive control on most of these examples. RTI-NMPC is clearly better for
  `maglev` at the same cycle, and PID clearly better for `ph_tank`, where 10 corrections are not enough.
- With five times faster cycles, the enhanced PID gets 0.96 to 1.00 for `maglev` (1.22 to 1.49 backwards): as good as
  RTI-NMPC. It did not help `pendulum`. One loop with scheduling and feedforward takes 0.3 ms on the simulated
  chip (a separate small test program), so PID can run all of these on an R3 and RTI-NMPC cannot run the
  three mechanical ones.
- The RMS number hides differences. PID moves the heaters of `tclab` by about 20 % of their range per cycle, RTI-NMPC
  by 4 %, because its reference trajectory is slow on purpose. At the end of a set point the crane's load is still up
  to 0.16 m off with PID and 2 mm with RTI-NMPC; the pendulum's cart 0.22 m and 3 mm. PID knows no limits
  on states: the enhanced one overfills an upper tank of `quad_tank` by 10 % of its allowed range (RTI-NMPC 4 %), and
  exceeded the `cstr` temperature limit by 22 % in the noise sample with 9.63.
- PID had the advantage of the tuning: 6 to 26 numbers per example found from thousands of simulated runs of the model.
  The predictive controllers' weights were never tuned for this number.
- The first tuning used the test's own schedule and gave better numbers that were not real: the crane's PID had learned when
  the set point changes and drifted there early. Orders and durations are random now.
- Not tested: set points known in advance, which predictive control can use and PID cannot.

Size and time of these controllers on the simulated chip:

| Model | Time between cycles | ms per cycle, median (largest; first) | Flash, KiB | RAM + stack, B |
|---|---|---|---|---|
| `tclab` | 10 s | 175 (270; 697) | 24.8 | 1169 + 558 |
| `quad_tank` | 5 s | 150 (459; 509) | 25.0 | 1021 + 573 |
| `crane` | 150 ms | 176 (421; 2277) **too slow** | 20.7 | 929 + 500 |
| `pendulum` | 50 ms | 283 (666; 346) **too slow** | 28.0 | 1265 + 502 |
| `van_de_vusse` | 0.02 h | 530 (686; 723) | 23.3 | 1025 + 609 |
| `ph_tank` | 0.5 min | 775 (1177; 888) | 15.8 | 525 + 406 |
| `cstr` | 0.1 min | 467 (1199; 1650) | 27.8 | 1001 + 368 |
| `maglev` | 10 ms | 200 (255; 411) **too slow** | 20.5 | 773 + 388 |

So the three mechanical examples show what the method can hold, not what an Uno R3 can: it is a chip for
processes with cycles of about a second and longer.

**TCLab with faults** (`tclab_small_loop.py`): 150 cycles against a simulated lab with wrong
parameters, noise and a fan that starts halfway, only the two sensors measured. Temperatures stay
within 0.12 °C of those under the full solver with the linear controller. RTI-NMPC, with its estimator, is a
little closer to the set points than the full solver with an output bias (RMS 5.91 and 3.88 °C against 5.94 and
3.91), so the temperatures differ by up to 1.3 °C while the fan starts.

**Random models** (`compare_small.py`), solved from a state up to 0.1 away from the stored point, with
up to 1000 passes, and up to 20 correction steps for RTI-NMPC:

| Test | Agree with the full solver | Differ | Unsolvable for both |
|---|---|---|---|
| Linear controller, 100 linear models (first moves, 1e-3) | 91 | 5 | 4 |
| RTI-NMPC, 100 linear models (all moves, 1e-3) | 93 | 3 | 4 |
| RTI-NMPC, 100 nonlinear models (all moves, 2e-3) | 91 | 8 | 1 |

A model counts as "differ" also when the answer is right but the status is not "converged". Largest
difference: 7.8e-4 (linear), 1.7e-3 (RTI-NMPC, linear models) and 0.2 (nonlinear; not converged).

## Limits

- **Unstable models** leave little room. The `cstr` runs away if `iterations=3` is set by hand, though the
  generator's test run looks good; its own choice held with all six noise samples. The pendulum fell with some
  noise samples when the set point jumped by 1 m within its 1.5 s horizon, a jump that full NMPC only just
  survived. Move set points in steps or give the CV a reference trajectory (`TR_INIT`, `TAU`), and compare the
  header's difference to full NMPC for different settings.
- With several operating points, the linear controller's switching can destabilize an unstable model, which
  is why the generator judges a set in closed loop.
- The estimator tracks one unknown per measured CV, not more.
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

- 29.4 KB flash, 1461 bytes of static RAM, 78 bytes of RAM never used;
- about 220 ms per cycle (550 to 840 ms in the first).

It also answers the commands of the Python package `tclab`, so that package can read the lab, heat by
hand, and set set points while the board controls. This is tested with the real package on the simulated
board's serial port.

`tests/python/test_tclab_sketch.py` covers settling, timing, memory, implausible and hot sensors, commands
and a hanging program.
