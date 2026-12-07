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
`m.bspline(..., data=True)` asks APMonitor to fit a smoothing spline (FITPACK `surfit` with
`sf`); that fit is not implemented and is rejected before solving.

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
- L is not differentiable at a break point; the derivative used there is the slope of the
  segment to the right (`Table::PiecewiseLinear`, second derivative 0). Solves whose answer
  lies on a segment converge normally. An optimum at a kink (for example `Minimize(y)` with the
  probe data, minimum at x = 2) has no KKT point, so the solver stops at the iteration limit
  and the solve fails; it is never reported as a success. An exact smooth reformulation of a
  general (nonconvex) pwl would need complementarity or integer variables (P4 MPCC, MINLP).
