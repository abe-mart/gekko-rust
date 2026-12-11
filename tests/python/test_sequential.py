"""Phase 8: IMODE 7 by integration, single and multiple shooting (docs/numerical/shooting.md).

Expected values are closed forms, and APMonitor's own IMODE 7 values for the `lobatto` option
(tests/fixtures/reference/local/probes/sequential-modes.json, frozen from
tools/reference/probes/probe_sequential_modes.py). Every test runs under ``no_apmonitor``.
"""

import json
import pathlib

import numpy as np
import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

REF = json.loads(
    (
        pathlib.Path(__file__).resolve().parents[1]
        / "fixtures/reference/local/probes/sequential-modes.json"
    ).read_text(encoding="utf-8")
)["results"]


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _decay(nodes, k, options=()):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    x = m.Var(1.0)
    y = m.Var(0.0)
    m.Equation(x.dt() == -k * x)
    m.Equation(y == x**2)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.options.NODES = nodes
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    return m, x, y


@pytest.mark.parametrize("nodes", [2, 3, 4])
@pytest.mark.parametrize("stiff", [False, True])
def test_lobatto_reproduces_apmonitor_imode7(no_apmonitor, ext, nodes, stiff):
    m, x, y = _decay(nodes, 50.0 if stiff else 1.0, ["integrator lobatto"])
    m.solve(disp=False)
    ref = REF[f"sim_i7_n{nodes}_{'stiff' if stiff else 'slow'}"]
    assert m.options.APPSTATUS == 1
    # APMonitor's NODES = 4 values differ from the exact collocation by up to 6e-7 relative
    # (its own IMODE 4 does too); NODES 2 and 3 agree to 1e-8.
    rtol = 1e-6 if nodes == 4 else 1e-8
    assert np.allclose(x.value, ref["x"], rtol=rtol, atol=1e-10)
    # APMonitor's y is rounding noise below 1e-8 at the stiff end (its IMODE 4 and 7 differ).
    assert np.allclose(y.value, ref["y"], rtol=rtol, atol=1e-8)
    # The same collocation as the simultaneous IMODE 4 solve, stepped through time.
    m4, x4, _ = _decay(nodes, 50.0 if stiff else 1.0)
    m4.options.IMODE = 4
    m4.solve(disp=False)
    assert np.allclose(x.value, x4.value, rtol=1e-9, atol=1e-14)
    no_apmonitor.assert_clean(m)
    no_apmonitor.assert_clean(m4)


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["shooting multiple"],
        ["integrator rk45"],
        ["integrator rk45", "shooting multiple"],
        ["integrator_rtol 1e-10", "integrator_atol 1e-12"],
    ],
)
@pytest.mark.parametrize("stiff", [False, True])
def test_adaptive_integration_is_the_ode_solution(no_apmonitor, ext, options, stiff):
    k = 50.0 if stiff else 1.0
    m, x, y = _decay(3, k, options)
    m.solve(disp=False)
    exact = np.exp(-k * np.array(m.time))
    assert m.options.APPSTATUS == 1
    # Global error within ten times the local tolerance.
    assert np.allclose(x.value, exact, rtol=1e-7, atol=1e-10)
    # y = x² holds at t_0 too: the integrator starts from consistent values.
    assert np.allclose(y.value, exact**2, rtol=1e-7, atol=1e-10)
    r = m._rust_result
    assert r.integrator["steps"] > 0
    assert ("multiple" in r.integrator["method"]) == ("shooting multiple" in options)
    no_apmonitor.assert_clean(m)


def test_inputs_are_held_over_each_interval(no_apmonitor, ext):
    # x' = -u x with u held at its value from the start of each interval:
    # x(t_k) = 2 exp(-Σ_{j<k} u_j h_j) on a nonuniform grid.
    m = GEKKO(remote=False)
    m.time = [0, 0.1, 0.4, 1.0, 2.5]
    x = m.Var(2.0)
    u = m.Param([1.0, 3.0, 0.5, 2.0, 7.0])
    m.Equation(x.dt() == -u * x)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    e = np.concatenate([[0.0], np.cumsum(np.array(u.value[:-1]) * np.diff(m.time))])
    assert np.allclose(x.value, 2.0 * np.exp(-e), rtol=1e-7)
    no_apmonitor.assert_clean(m)


def test_oscillator_single_and_multiple_shooting(no_apmonitor, ext):
    for opt in ("shooting single", "shooting multiple"):
        m = GEKKO(remote=False)
        m.time = np.linspace(0, 10, 21)
        x1 = m.Var(1.0)
        x2 = m.Var(0.0)
        m.Equation(x1.dt() == x2)
        m.Equation(x2.dt() == -x1)
        m.options.IMODE = 7
        m.options.SOLVER_EXTENSION = "RUST"
        m.solver_options = [opt]
        m.solve(disp=False)
        t = np.array(m.time)
        assert np.allclose(x1.value, np.cos(t), atol=1e-6), opt
        assert np.allclose(x2.value, -np.sin(t), atol=1e-6), opt
        no_apmonitor.assert_clean(m)


def test_a_crossed_bound_fails_the_solve(no_apmonitor, ext):
    # x' = -1 from x(0) = 0.5 crosses x >= 0 at t = 0.5: the integrator does not impose bounds,
    # so the solve fails there instead of reporting an infeasible trajectory as a success.
    m = GEKKO(remote=False)
    m.time = [0, 0.25, 0.5, 1.0, 1.5]
    x = m.Var(0.5, lb=0)
    m.Equation(x.dt() == -1)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(Exception):
        m.solve(disp=False)
    r = m._rust_result
    assert r.status == "bound_violated"
    assert "t = 1" in r.message
    assert m.options.APPSTATUS == 0
    no_apmonitor.assert_clean(m)


def test_a_fixed_point_is_rejected(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.fix(x, pos=2, val=0.5)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "shooting.pins" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)


def test_unknown_solver_option_is_rejected(no_apmonitor, ext):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = ["max_iter 10"]
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust.solve(m, disp=False)
    assert "model.solver_options" in [d["feature"] for d in ei.value.diagnostics]
    no_apmonitor.assert_clean(m)
