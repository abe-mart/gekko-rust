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


# ---- IMODE 8 and 9: estimation and control by shooting (shooting.md §5, A-36) ----------------


def _estimate(imode, options=()):
    # The probe's model: x' = -k x with x measured as exp(-1.3 t); k is the FV to estimate.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5)
    k.STATUS = 1
    x = m.CV(1.0)
    x.FSTATUS = 1
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = imode
    m.options.EV_TYPE = 2
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    x.value = np.exp(-1.3 * m.time)
    m.solve(disp=False)
    return m, k, x


@pytest.mark.parametrize(
    "options",
    [[], ["shooting single"], ["integrator rk45"], ["integrator rk45", "shooting single"]],
)
def test_imode8_estimates_the_true_rate(no_apmonitor, ext, options):
    # Exact integration recovers the rate that made the data; collocation (IMODE 5) does not.
    m, k, x = _estimate(8, options)
    assert m.options.APPSTATUS == 1
    assert abs(k.value[0] - 1.3) < 1e-6
    assert np.allclose(x.value, np.exp(-1.3 * np.array(m.time)), rtol=1e-6)
    assert m._rust_result.integrator["imode"] == 8
    no_apmonitor.assert_clean(m)


def test_imode8_lobatto_is_the_imode5_estimate(no_apmonitor, ext):
    m8, k8, _ = _estimate(8, ["integrator lobatto"])
    m5, k5, _ = _estimate(5)
    assert abs(k8.value[0] - k5.value[0]) < 1e-9
    assert abs(k8.value[0] - REF["est_i5"]["k"]) < 1e-8
    no_apmonitor.assert_clean(m8)
    no_apmonitor.assert_clean(m5)


def _control(imode, options=()):
    # The probe's model: 2 x' = -x + u, CV x to SP 1, MV u in [-2, 2] with DCOST 0.1.
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    u = m.MV(0, lb=-2, ub=2)
    u.STATUS = 1
    u.DCOST = 0.1
    x = m.CV(0)
    x.STATUS = 1
    x.SP = 1
    m.options.CV_TYPE = 2
    m.Equation(2 * x.dt() == -x + u)
    m.options.IMODE = imode
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = list(options)
    m.solve(disp=False)
    return m, np.array(u.value), np.array(x.value)


@pytest.mark.parametrize("hessian", ["bfgs", "fd"])
def test_imode9_lobatto_is_the_imode6_solution(no_apmonitor, ext, hessian):
    m9, u9, x9 = _control(9, ["integrator lobatto", f"hessian {hessian}"])
    m6, u6, x6 = _control(6)
    assert m9.options.APPSTATUS == 1
    assert np.allclose(u9, u6, atol=1e-6) and np.allclose(x9, x6, atol=1e-6)
    assert abs(m9.options.OBJFCNVAL - m6.options.OBJFCNVAL) < 1e-6
    assert np.allclose(u9, REF["ctl_i6"]["u"], atol=1e-4)
    no_apmonitor.assert_clean(m9)
    no_apmonitor.assert_clean(m6)


def test_imode9_is_optimal_for_the_exact_dynamics(no_apmonitor, ext):
    from gekko_rust import _native
    from gekko_rust.model_adapter import extract

    m, u, x = _control(9)
    t = np.array(m.time)
    # Each move u_k acts over (t_{k-1}, t_k] (A-36): x_k = u_k + (x_{k-1} - u_k) e^{-h/2}.
    xa = [x[0]]
    for k in range(1, len(t)):
        xa.append(u[k] + (xa[-1] - u[k]) * np.exp(-(t[k] - t[k - 1]) / 2))
    assert np.allclose(x, xa, atol=1e-8)
    # The objective of the same problem (IMODE 6 terms on the grid points) as a function of
    # the moves, through the exact solution; its gradient vanishes where u is inside its
    # bounds and pushes against the bound where it is not.
    raw = extract(m)
    raw["global_options"].update(IMODE=6, NODES=2)
    c = _native.compile_raw(raw, "evaluate")
    ix = {n: i for i, n in enumerate(c.variable_names)}
    p = c.parameter_values
    xt = np.array(m._rust_result.x)

    def objective(uv):
        z = xt.copy()
        xs = z[ix["v1[0]"]]
        for k in range(1, len(t)):
            z[ix[f"p1[{k}]"]] = uv[k]
            xs = uv[k] + (xs - uv[k]) * np.exp(-(t[k] - t[k - 1]) / 2)
            z[ix[f"v1[{k}]"]] = xs
            z[ix[f"$v1[{k}.1]"]] = (uv[k] - xs) / 2
        return c.evaluate_objective(list(z), p)

    assert abs(objective(u) - m.options.OBJFCNVAL) < 1e-6
    for k in range(1, len(t)):
        e = np.zeros_like(u)
        e[k] = 1e-6
        g = (objective(u + e) - objective(u - e)) / 2e-6
        if u[k] > 2 - 1e-6:
            assert g < 0, k
        else:
            assert abs(g) < 1e-5, (k, g)
    no_apmonitor.assert_clean(m)


def test_imode9_single_and_multiple_shooting_agree(no_apmonitor, ext):
    ms, us, xs = _control(9, ["shooting single"])
    mm, um, xm = _control(9, ["shooting multiple"])
    assert ms._rust_result.integrator["method"].startswith("single")
    assert mm._rust_result.integrator["method"].startswith("multiple")
    assert np.allclose(us, um, atol=1e-5) and np.allclose(xs, xm, atol=1e-6)
    no_apmonitor.assert_clean(ms)
    no_apmonitor.assert_clean(mm)
