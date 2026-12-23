# Linear predictive control on an Arduino Uno R3

An experiment (owner request, 2026-12-23): can a GEKKO model control something from an Uno R3
(ATmega328P: 16 MHz, 8 bits, no floating-point hardware, 32 KB flash, 2 KB RAM)? The nonlinear
controller of [micro-mpc.md](micro-mpc.md) does not fit. A linear one does, with the full horizon.

**It has run only on a simulated chip (simavr), never on a board.** Code: `embedded/uno_r3/`.

## Method

1. **On the PC** (`build_linear.py`): take the problem `gekko_rust.generate_controller(m)`
   describes, with the same supported models. Linearize the dynamics, outputs and user objective
   (convex part of its second derivatives) at an operating point: by default the steady state at the
   set points. Eliminate the states, so that only the free input moves `z` remain:

   ```text
   minimize ½ zᵀHz − (Kθ)ᵀHz   subject to   lo ≤ Az ≤ hi,     θ = (state, last input, set point − bias, 1)
   ```

   `K`, `H⁻¹` and the limits go into flash as single-precision tables.
2. **On the chip** (`linear_mpc.h`, plain C): compute `Kθ`, then restore the violated limits by
   coordinate ascent on the dual (Hildreth 1957): input, move and output limits one at a time, each
   exactly. A limit that does not bind costs a comparison. The next cycle starts from the shifted
   multipliers.
3. Feedback is GEKKO's output bias, as in the nonlinear controller.

A solve stops when no limited value moves by more than 1e-4 of its range in a pass, or after 200
passes; the status says which.

## Does it fit?

`python embedded/uno_r3/measure.py`. Times are simulated clock cycles at 16 MHz. Flash includes the
test program but no Arduino core.

| Model | Flash | RAM: controller + stack | First solve | Later, median (largest) | Control interval |
|---|---|---|---|---|---|
| `tclab` | 13.2 KiB | 518 + 237 B | 166 ms | 22 ms (109 ms) | 10 s |
| `quad_tank` | 18.4 KiB | 422 + 224 B | 55 ms | 55 ms (56 ms) | 5 s |
| `cstr` | 16.4 KiB | 422 + 194 B | 5.2 s, pass limit | 43 ms (5.2 s, pass limit) | 6 s |
| `cart_pole` | 24.3 KiB | 506 + 169 B | 709 ms | 126 ms (9.8 s, pass limit) | 0.05 s: **too slow** |
| `fed_batch` | 18.2 KiB | 410 + 169 B | 8.9 s, limits not met | no usable solution | — |

- Every example fits in memory. Flash grows with the square of the number of free moves.
- Speed depends on how many limits bind, above all output limits.
- `fed_batch` has no steady state, and its linearization breaks its limits: linear control is the
  wrong tool for it.

## Is it any good?

- **Linear models** (`compare_linear.py 0 120`): there the linearization is exact, so the answer
  must be the full solver's. 108 of 120 random models agree within 1e-3 of the input range,
  including 4 that neither can solve. Of the other 12, 10 hit the pass limit and 2 stopped within
  3.3e-3. The first move, the one applied, was within 1e-3 in 9 of the 12 and off by up to 4 %.
- **TCLab closed loop** (`tclab_linear_loop.py`), 150 cycles against a simulated lab with wrong
  parameters, noise and a fan, set points from 35 to 55 °C: temperatures stay within 0.11 °C of
  those under the full nonlinear solver, with the same tracking error. Linearized at the cold start
  instead (23 °C), within 0.50 °C. The TCLab is only mildly nonlinear.

## Limits

- One linearization for all operating points. Moving far on a strongly nonlinear plant needs
  tables for several points, or the nonlinear controller.
- The operating-point search takes the nearest steady state it finds.
- Parameters are fixed when the tables are generated.
- No Arduino sketch or hardware test yet.
