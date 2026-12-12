# Data-defined GEKKO objects: cspline, bspline, pwl

**Status:** cspline and bspline (knots form) semantics settled (A-29, A-30); pwl is the exact
interpolant without APMonitor's objective terms (A-32).
IR design: [ADR-0015](../decisions/0015-data-defined-functions.md). Data files: ADR-0009.

## Evidence

APMonitor 1.0.3 (the local reference build, ADR-0011) was run once in the reference
environment by the probe scripts in `tools/reference/probes/` (`python -I <script> out.json`).
These are one-off probes, not CI fixtures; their numbers are copied into the tests named below
with independent references where one exists.

### cspline (A-29)

`cspline_probe.py` evaluates the `gekko_examples.ipynb` spline (x = 0..5) at 50 points in
[-1, 6] with IMODE 2. APMonitor equals `scipy.interpolate.CubicSpline(bc_type="natural")`
(scipy 1.18.1) to 4.5e-11 inside the data and 4.7e-12 outside; not-a-knot (0.087) and clamped
(0.047) do not fit. So: natural cubic spline, and outside the data the first and last cubic
pieces continue. GEKKO sorts the data; equal x values are an error in Rust.
Tests: `table::tests::natural_cubic_matches_scipy_inside_and_outside` and the derivative FD
tests in `gekko-rs-core`.

**Unequal spacing (2026-12-12).** The probe above has equally spaced data, which hides a
difference. `examples/test_cspline.py` (50 random points in [10, 20], numpy seed 0) ended in
Rust at y = −17.4465, the minimum of the natural spline, where APMonitor's IPOPT reached
−17.48985 at x = 17.56596: not a solver failure but a different curve.
`cspline_nonuniform_probe.py` evaluates APMonitor's cspline on that data (461 points including
every knot) and, with argument `small`, on six points with intervals 0.5 to 3 given unsorted
(441 points in [−2, 9]). Fitting a cubic to the probe values on each interval (residual ≤ 6e-10)
shows that APMonitor's pieces interpolate the points and have a continuous second derivative
but a first derivative that jumps at the points (by up to 0.4 on the random data). The second
derivatives M at the points satisfy, to the fit's precision (7e-6), out of the 15 625 variants
of the natural-spline system with each interval index shifted by −2 … 2,

```text
h[i-2] M[i-1] + 2 (h[i-1] + h[i]) M[i] + h[i+1] M[i+1] = 6 (s[i] − s[i-1]),   M[0] = M[n-1] = 0
```

(`h[i-2]`, `h[i+1]` where the natural spline has `h[i-1]`, `h[i]`; `s` the secant slopes). The
spline built from this system reproduces APMonitor on both data sets to 5e-10 inside and
outside the data (the probe's 11 printed digits); the natural spline differs by 0.057 and 0.74.
With equal spacing the two systems coincide, as the first probe found. Rust builds this spline
for `m.cspline` by default (`Table::apmonitor_cubic`), and
`gekko_rust.set_cspline(m, "natural")` selects the natural spline (`Table::natural_cubic`) for
users who want the smooth curve GEKKO's docstring describes (owner's request, 2026-12-12); and `test_cspline.py` now reaches −17.489850342 at x = 17.565964681.
The kinks are APMonitor's: at a point the derivative used is that of the piece to the right.
Frozen outputs: `tests/fixtures/reference/local/objects/cspline_nonuniform_probe.json` and
`cspline_nonuniform_small_probe.json`. Tests: `table::tests::apmonitor_cubic_*`,
`test_splines.py::test_cspline_unequal_spacing_matches_apmonitor` and
`test_cspline_corpus_example_reaches_the_ipopt_reference`.

### bspline with knots and coefficients (A-30)

`bspline_probe.py` evaluates `test_bspline.py`'s first spline (bicubic, Bézier knots on
[-1, 1]², coefficients of z = x y) at 20 random points inside and 6 outside. APMonitor equals
FITPACK `bisplev` (scipy 1.18.1) at every point: coefficient `c[i*(ny-ky-1)+j]` and the
arguments clamped to the knot span, so the surface is constant outside. Rust is checked against
`bisplev` with interior knots and degrees (3, 2) as well; APMonitor itself crashed (access
violation) on a cubic spline with an interior knot and unequal knot counts, so only the
Bézier-knot case is checked against APMonitor.
Derivatives outside: `test_bspline.py` (minimize z over [-10, 10]², z = x y on [-1, 1]²)
ends in APMonitor at x = 10.0000001, y = -10.0000001, z = -1: both variables at their bounds.
With the surface constant there, zero partials would leave an interior point method in the
middle of the flat region; APMonitor's end point is what the partials at the clamped point
(∂z/∂x = y = -1, ∂z/∂y = x = 1) produce. Rust uses that convention (A-30); with zero partials
it stopped at z = 1 from the same start.
`m.bspline(..., data=True)` fits Dierckx's smoothing spline to the grid data with `sf`
(FITPACK `regrid`, scipy `RectBivariateSpline`); see [grid-smoothing.md](grid-smoothing.md) and
contracts A-40. APMonitor ignores `sf` there and often crashes.

### pwl

`pwl_probe.py`: APMonitor's y values are the piecewise-linear interpolant, continued linearly
outside the data, but the objective gains a term the user did not write. For data
x = (1, 2, 3, 3.5, 4, 5) the reported objective with no `Obj` is 5.5 at x = 4.5, 6.5 at 1.5
and 12.5 at 0, which equals Σ |x − x_i| over the interior break points. With `Minimize(y)`
APMonitor reports x = 3, y = 0 and objective 3.5, which is not a point of the function (y(3) = 2),
so its slack formulation is not exact under optimization.

Decision (owner, 2026-12-07; contracts A-32): the Rust path evaluates `pwl` exactly, as the
interpolant through the sorted data with the first and last segments continued outside, and adds
no objective terms. Consequences:

- Values agree with APMonitor everywhere the probe looked (IMODE 2, 25 points in [0, 6], and
  fixed inputs); reported objectives differ by APMonitor's Σ |x − x_i| (165 vs 0 for the IMODE 2
  probe, 5.5 vs 0 for test_pwl.py).
- With a fixed input the interpolant is evaluated directly (`Table::PiecewiseLinear`).
- With an input the solver can move, pwl uses the segment form with complementarity
  conditions (owner, 2026-12-08; [complementarity.md](complementarity.md)): an optimum at a
  break point, which the exact interpolant cannot reach (no KKT point at a kink), converges, and
  y stays on the function. Answers are local optima where L is nonconvex.
