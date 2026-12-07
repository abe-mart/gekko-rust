"""GEKKO spline objects through ``m.solve()`` in Rust: ``m.cspline`` and ``m.bspline`` (knots).

Semantics: docs/numerical/object-data.md (contracts A-29, A-30; ADR-0015). Expected values come
from SciPy (``CubicSpline(bc_type="natural")``, FITPACK ``bisplev``), closed forms, and the frozen
APMonitor probe outputs in ``tests/fixtures/reference/local/objects/`` (ADR-0011). Every test
runs under ``no_apmonitor``.
"""

import json
import pathlib

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO

interpolate = pytest.importorskip("scipy.interpolate")

FIXTURES = (
    pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "reference" / "local" / "objects"
)


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _probe(name):
    return json.loads((FIXTURES / name).read_text())


def test_cspline_imode2_matches_apmonitor_and_scipy(no_apmonitor, ext):
    # gekko_examples.ipynb: a cubic spline evaluated at 50 points in [-1, 6], including outside
    # the data (A-29: natural end conditions, end pieces continued).
    ref = _probe("cspline_probe.json")
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=ref["x"])
    y = m.Var()
    m.cspline(x, y, ref["xm"], ref["ym"])
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    scipy_y = interpolate.CubicSpline(ref["xm"], ref["ym"], bc_type="natural")(ref["x"])
    assert list(y.value) == pytest.approx(list(scipy_y), abs=1e-9)
    assert list(y.value) == pytest.approx(ref["y"], abs=1e-9)
    no_apmonitor.assert_clean(m)


def test_cspline_minimum_of_a_spline(no_apmonitor, ext):
    # test_cspline.py with fixed data: minimize y = S(x) over the data range (bound_x=True).
    # At the optimum S'(x) = 0 and y = S(x) (SciPy's spline as the independent reference).
    xd = np.linspace(10, 20, 40)
    yd = 3 * np.sin(xd) - (xd - 3)
    s = interpolate.CubicSpline(xd, yd, bc_type="natural")
    m = GEKKO(remote=False)
    x = m.Var(value=17.0)
    y = m.Var()
    m.cspline(x, y, xd, yd, True)
    m.Minimize(y)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    xs = x.value[0]
    assert m.options.APPSTATUS == 1
    assert y.value[0] == pytest.approx(float(s(xs)), abs=1e-8)
    assert abs(float(s(xs, 1))) < 1e-6
    # The global minimum on [10, 20] (a dense scan of the same spline).
    grid = np.linspace(10, 20, 200001)
    assert y.value[0] <= float(s(grid).min()) + 1e-8
    no_apmonitor.assert_clean(m)


def test_cspline_linear_data_is_exact_outside(no_apmonitor, ext):
    # Closed form: the natural spline of linear data is that line everywhere.
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(value=[-5.0, 0.5, 3.3, 12.0])
    y = m.Var()
    m.cspline(x, y, [0, 1, 4, 6], [1, 3, 9, 13])
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert list(y.value) == pytest.approx([2 * v + 1 for v in x.value], abs=1e-10)
    no_apmonitor.assert_clean(m)


def test_bspline_knots_imode2_matches_apmonitor_and_fitpack(no_apmonitor, ext):
    # test_bspline.py's first spline (z = x y on [-1, 1]^2) at 20 points inside and 6 outside;
    # A-30: FITPACK coefficients, arguments clamped to the knot span.
    ref = _probe("bspline_probe.json")
    tx = [-1, -1, -1, -1, 1, 1, 1, 1]
    c = [
        1.0,
        0.33333333,
        -0.33333333,
        -1.0,
        0.33333333,
        0.11111111,
        -0.11111111,
        -0.33333333,
        -0.33333333,
        -0.11111111,
        0.11111111,
        0.33333333,
        -1.0,
        -0.33333333,
        0.33333333,
        1.0,
    ]
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(ref["x"])
    y = m.Param(ref["y"])
    z = m.Var()
    m.bspline(x, y, z, tx, tx, c, data=False)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    fitpack = [
        float(interpolate.bisplev(a, b, (tx, tx, c, 3, 3))) for a, b in zip(ref["x"], ref["y"])
    ]
    assert list(z.value) == pytest.approx(fitpack, abs=1e-9)
    assert list(z.value) == pytest.approx(ref["z"], abs=1e-9)
    no_apmonitor.assert_clean(m)


def test_bspline_knots_minimum_is_a_corner(no_apmonitor, ext):
    # test_bspline.py's first model: minimize z over [-10, 10]^2. The surface is x y on
    # [-1, 1]^2 and constant outside, so the minimum is -1 (APMonitor: -1.0000000367).
    tx = [-1, -1, -1, -1, 1, 1, 1, 1]
    ctrl = [-1.0, -1 / 3, 1 / 3, 1.0]
    c = [a * b for a in ctrl for b in ctrl]
    m = GEKKO(remote=False)
    x = m.Var(0.5, -10, 10)
    y = m.Var(0.5, -10, 10)
    z = m.Var(2)
    m.bspline(x, y, z, tx, tx, c, data=False)
    m.Obj(z)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    assert z.value[0] == pytest.approx(-1.0, abs=1e-6)
    assert m.options.OBJFCNVAL == pytest.approx(-1.0, abs=1e-6)
    no_apmonitor.assert_clean(m)


def test_bspline_from_raw_data_is_rejected_before_solving(no_apmonitor, ext):
    m = GEKKO(remote=False)
    g = np.linspace(-1, 1, 6)
    x = m.Var(0.5, -1, 1)
    y = m.Var(0.5, -1, 1)
    z = m.Var()
    m.bspline(x, y, z, g, g, np.outer(g, g))
    m.Obj(z)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    d = ei.value.diagnostics
    assert "obj.bspline" in [x["feature"] for x in d]
    assert any("data=True" in x["message"] for x in d)
    no_apmonitor.assert_clean(m)


def test_pwl_is_still_rejected(no_apmonitor, ext):
    # APMonitor adds objective terms for pwl (docs/numerical/object-data.md); not modelled yet.
    m = GEKKO(remote=False)
    x = m.FV(value=4.5)
    y = m.Var()
    m.pwl(x, y, [1, 2, 3, 3.5, 4, 5], [1, 0, 2, 2.5, 2.8, 3])
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "obj.pwl" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)
