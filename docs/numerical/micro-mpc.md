# Predictive control on a microcontroller

`gekko_rust.generate_controller(m)` turns an IMODE 6 GEKKO model into Rust source for a
controller that runs in the memory of a small microcontroller. The target it was sized for is the
Arduino Uno R4 (Renesas RA4M1: Cortex-M4F at 48 MHz with a single-precision FPU, 32 KiB RAM,
256 KiB flash). Decision record: [ADR-0018](../decisions/0018-generated-fixed-size-controller.md).
How to build and run one: `embedded/README.md` in the repository.

**It has run only under emulation (QEMU), never on a board.** Instruction counts below are
measured; times are estimates.

## 1. Division of work

| Where | What |
|---|---|
| PC, `gekko_rs_core::codegen` | Solve the equations for `ẋ` and the algebraic variables, differentiate symbolically, print straight-line `f32` code and constant tables |
| Device, `gekko-rs-micro` | The solver, `no_std`, no heap, every array sized at compile time by the model |

Nothing in either part is specific to one plant. The generator takes the IR model, so a model
built with the Rust API works too.

## 2. The problem

The problem is the one [transcription](collocation.md) builds with `NODES = 2` and
`CV_TYPE = 2`, with `c = (y, g)` the controlled outputs and any other limited quantity:

```text
minimize   Σ_k [ ℓ(x_k, u_k) + Σ_i w_ki (y_i,k + b_i − r_i,k)² + Σ_j d_kj (u_j,k − u_j,k−1)² + linear costs ]
subject to x_k = x_{k−1} + h_k f(x_k, u_k),   u_min ≤ u_k ≤ u_max,
           c_min ≤ c(x_k, u_k) ≤ c_max,       −d_max ≤ u_k − u_{k−1} ≤ d_max
```

Feedback is GEKKO's output bias `b = measurement − model`
([mpc-option-semantics.md](mpc-option-semantics.md)): limits apply to the unbiased model value.

### Supported

Any number of MVs, CVs and states that fits in memory; limits on MVs and variables; inequality
equations; `DMAX`, `DMAXHI`, `DMAXLO`, `DCOST`, `COST`, `MV_STEP_HOR`; `WSP`, `SP`, `TAU`,
`TR_INIT` 0 or 2, `CV_WGT_START`, `CV_WGT_SLOPE`, `FSTATUS` 0 or 1 on CVs; `m.Minimize` and
`m.Maximize`; uneven time grids; explicit algebraic variables; parameters constant over the
horizon, which can be changed while running.

### Refused

The generator lists every reason and produces nothing: `CV_TYPE = 1`, `NODES ≠ 2`,
`TR_INIT = 1`, `MV_TYPE = 1`, FVs with `STATUS = 1`, parameters that vary over the horizon, `abs`,
splines and tables, integers, complementarity (`max2`, ...), pinned or connected points, `arx`,
estimation, `COLDSTART`, `TIME_SHIFT ≠ 1`, feedback on MVs, a model that was already solved,
numbers outside the range of `f32`, and equations that cannot be solved in closed form for one
derivative or one algebraic variable each (implicit DAEs).

## 3. Method

1. **Simulation.** Implicit Euler steps by Newton's method with the exact Jacobian.
2. **Step.** Differential dynamic programming (Jacobson & Mayne 1970) on the state augmented by
   the previous input, with exact second derivatives of model, outputs and objective; Gauss–Newton
   when the exact matrix is indefinite, then a growing regularization. Input limits are exact
   through a small box-constrained QP per step (Tassa, Mansard & Todorov 2014).
3. **Line search** on the closed-loop simulation, with an allowance for `f32` rounding in the
   objective.
4. **Limits on outputs and later moves** by an augmented Lagrangian (as in ALTRO, Howell, Jackson
   & Manchester 2019). The first move, the one that is applied, is limited exactly.
5. **Warm start.** The next cycle starts from the plan shifted by one step, simulated with the
   last feedback gains. Without the gains, rounding errors of an open-loop unstable model grow
   along the horizon.
6. **Other starts.** If the model cannot be simulated along that plan, the solver tries the previous
   input held, then the middle of the input limits. A Newton step to a point where the model is
   not defined is halved. Without this, a set-point drop that stopped both pumps of the quadruple
   tank left the controller failing for good
   (`test_set_point_drop_that_stops_the_pumps_does_not_end_in_model_failure`).

Memory is linear in the horizon and work per iteration too.

**Newton's method in `f32`.** When `I − h f_x` is nearly singular (an unstable model with long
steps), rounding holds the Newton step above its `2e-6` tolerance. A step below `1e-4` that no
longer halves is accepted. Before this rule, the stirred-reactor example failed to follow its own
plan in one cycle, restarted, and settled on another root of the implicit Euler equations 130 K
hotter (`test_cycles_with_an_exact_model_all_converge`).

### Status

| Status | Meaning |
|---|---|
| `Converged` | Newton step below `tol` (1e-4 of the input range) and limits held to `limit_tol` (1e-4) |
| `IterationLimit`, `Stalled` | Best inputs found; within their limits, not optimal to the tolerance |
| `LimitViolated` | Inputs within their limits, but an output or later-move limit cannot be met |
| `ModelFailure`, `InvalidInput` | No solution: the previous inputs are repeated |

`max_iter` (60 by default) bounds the work of a solve. The sketch must decide what to do with
each status; heaters, for example, should fall back to off.

## 4. Validation

The reference is the full solver (`gekko_rust.solve`, double precision, tolerances 1e-9) on the
same GEKKO model. Its own checks against APMonitor are in
[reference-agreement.md](../compatibility/reference-agreement.md).

- **Examples** (TCLab, stirred reactor, quadruple tank, cart-pole, fed-batch reactor), PC build
  and emulated R4: first move within 1e-5 of each input's range, whole plan within 5e-4, objective
  within 1e-4 relative (`tests/python/test_micro.py`).
- **Cycles:** 26 cycles from an exact model converge for every example.
- **TCLab closed loop**, 150 cycles on the emulated R4, against a simulated lab with other heat
  losses, gains, sensor lag and ambient temperature, noise, 10-bit sensors and a fan: every solve
  converged; heaters within 0.001 % of the full solver's given the same measurements. Set-point
  error (RMS 5.94 and 3.91 °C, mostly the set-point steps) equals the full solver's to four
  decimals.
- **Random models** (`embedded/compare_random.py 0 192`, 2026-12-23): 187 of 192 agree within
  2e-3 of the input range. The full solver found no solution for 2 (85, 152). The other 3
  converged elsewhere: 146 to a better local optimum, which the full solver confirms when started
  there; 56 to the same objective within 4e-5 relative with inputs 4e-3 apart; 55 to a worse
  answer (25.4 against 23.8).
- **Pure Rust:** a linear problem against least squares, limits, offset removal and failure
  statuses (`crates/gekko-rs-micro/tests`).

## 5. Size and work

`python embedded/measure.py` on the emulated R4 (240 KiB flash after the bootloader, 32 KiB RAM):

| Model | States × inputs × steps | Flash | Controller RAM | Peak stack | First solve | Later cycles, median (largest) |
|---|---|---|---|---|---|---|
| `cart_pole` | 4 × 1 × 30 | 59 KiB | 2.3 KiB | 1.7 KiB | 5.49 M (25 it.) | 0.84 M (2.11 M, 13 it.) |
| `cstr` | 2 × 1 × 20 | 52 KiB | 1.1 KiB | 0.7 KiB | 1.22 M (26 it.) | 0.07 M (0.23 M, 7 it.) |
| `fed_batch` | 4 × 1 × 24 | 57 KiB | 1.8 KiB | 1.6 KiB | 4.38 M (32 it.) | 1.37 M (1.64 M, 13 it.) |
| `quad_tank` | 4 × 2 × 16 | 65 KiB | 2.2 KiB | 1.8 KiB | 0.51 M (3 it.) | 0.34 M (0.81 M, 5 it.) |
| `tclab` | 4 × 2 × 20 | 68 KiB | 2.6 KiB | 1.9 KiB | 0.55 M (4 it.) | 0.27 M (0.51 M, 2 it.) |

Work is in millions of instructions. QEMU does not model time. Assuming 1 to 2.5 cycles per
instruction at 48 MHz (an assumption, not a measurement; flash wait states are the unknown), a
TCLab cycle takes about 5 to 30 ms, against its 10 s control interval. Flash includes the test
program around the controller but no Arduino core.

## 6. Limits of this work

- No board has been used: timing, the RA4M1's peripherals and coexistence with the Arduino core
  are unverified. The emulated machine (`mps2-an386`) has the same CPU core and instruction set
  and the R4's memory sizes, but nothing else in common.
- One local optimum is found, as with the full solver. The two can differ on nonconvex problems.
- Long horizons on an unstable model fail: the stirred reactor converges with 150 steps of 0.1 min
  but not with 200 or 300. Simulating the whole horizon from its start is badly conditioned there, and
  double precision does not cure it.
- Ill-scaled models lose accuracy in `f32` before they do in the full solver. Compare a new model
  on the PC build first.
- Unmeasured states are simulated by the model; there is no state estimator. For an unstable plant
  the output bias is not enough. Against a continuous-time simulation of the stirred reactor, the
  `cstr` example settles at 323.5 K, not at its 350 K set point. The full solver does the same: it is
  the 0.1 min implicit Euler model and GEKKO's bias feedback, not the small solver.
