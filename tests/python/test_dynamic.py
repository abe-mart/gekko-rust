"""Phase 5: dynamic simulation (IMODE 4) through ``m.solve()`` in Rust (roadmap P5).

Every Rust-path test runs under ``no_apmonitor`` (contracts §11.6) and checks ``assert_clean``.
Expected values are closed-form solutions of the discretized or exact ODEs
(docs/numerical/collocation.md); APMonitor agreement on the upstream examples is in
docs/compatibility/reference-agreement.md.
"""

import math

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def test_hw_collocation_implicit_euler(no_apmonitor, ext):
    # GEKKO examples/hw_collocation.py: 5 x' = −x² + u, x(0) = 0, u = 4 on [0, 1]. NODES = 2 is
    # one implicit Euler step: x1² + 5 x1 − 4 = 0.
    m = GEKKO(remote=False)
    m.time = [0, 1]
    u = m.Param(value=4)
    x = m.Var(value=0)
    m.Equation(5 * x.dt() == -(x**2) + u)
    m.options.IMODE = 4
    m.options.NODES = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert len(x.value) == 2 and x.value.change is False
    assert x.value[0] == 0.0
    assert x.value[1] == pytest.approx((-5 + math.sqrt(41)) / 2, abs=1e-8)
    assert list(u.value) == [4.0, 4.0]
    assert m.options.APPSTATUS == 1 and m.options.SOLVESTATUS == 1
    no_apmonitor.assert_clean(m)


def test_decay_with_mv_input_and_intermediate(no_apmonitor, ext):
    # x' = −x + u with an MV input trajectory held over each interval (zero-order hold, A-15),
    # implicit Euler (NODES = 2): x_k = (x_{k−1} + h u_k) / (1 + h). y = 2 x is an Intermediate.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    u = m.MV(value=[0, 1, 1, 0, 0])
    x = m.SV(value=1)
    y = m.Intermediate(2 * x)
    m.Equation(x.dt() == -x + u)
    m.options.IMODE = 4
    m.options.NODES = 2
    gekko_rust.solve(m, disp=False)
    h, xk, expect = 0.5, 1.0, [1.0]
    for k in range(1, 5):
        xk = (xk + h * u.value[k]) / (1 + h)
        expect.append(xk)
    assert list(x.value) == pytest.approx(expect, abs=1e-8)
    assert list(y.value) == pytest.approx([2 * v for v in expect], abs=1e-8)
    assert m._rust_result.time == pytest.approx(list(m.time))
    no_apmonitor.assert_clean(m)


def test_oscillator_high_order(no_apmonitor, ext):
    # x' = v, v' = −x on [0, 2π] at NODES = 6 (global order 5): cos t to 1e-6.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2 * np.pi, 41)
    x, v = m.Var(1), m.Var(0)
    m.Equations([x.dt() == v, v.dt() == -x])
    m.options.IMODE = 4
    m.options.NODES = 6
    gekko_rust.solve(m, disp=False)
    assert np.max(np.abs(np.array(list(x.value)) - np.cos(m.time))) < 1e-6
    no_apmonitor.assert_clean(m)


def test_measurement_rejected_before_solving(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = [0, 0.5]
    u = m.MV()
    y = m.SV()
    m.Equation(5 * y.dt() == -y + u)
    m.options.IMODE = 4
    u.MEAS = 2.9
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert "mv.meas" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)


def test_wrong_length_trajectory_is_invalid(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.Param(value=[1, 2])
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.options.IMODE = 4
    with pytest.raises(gekko_rust.ModelError):
        gekko_rust.solve(m, disp=False)
    no_apmonitor.assert_clean(m)
