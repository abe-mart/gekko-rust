"""Phase 3: solving GEKKO steady-state models (IMODE 1 and 3) in Rust (roadmap P3).

Every Rust-path test runs under ``no_apmonitor`` (contracts §11.6) and checks
``assert_clean``. Reference optima are independent published values (Hock & Schittkowski,
"Test Examples for Nonlinear Programming Codes", 1981) or closed-form solutions.
"""

import math
import os
import shutil
import subprocess
import sys
import textwrap

import pytest
from conftest import APMonitorInvoked

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATCH = os.path.join(ROOT, "patches", "gekko-1.3.3-rust-extension.patch")

# HS071 optimum (Hock & Schittkowski problem 71).
HS071_X = (1.0, 4.742999637, 3.821149984, 1.379408291)
HS071_F = 17.0140172891


@pytest.fixture
def ext():
    """install_extension() for one test; GEKKO's original methods are restored afterwards."""
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


def _m():
    return GEKKO(remote=False)


def _hs071(m):
    x = [m.Var(v, lb=1, ub=5) for v in (1, 5, 5, 1)]
    m.Equation(x[0] * x[1] * x[2] * x[3] >= 25)
    m.Equation(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 == 40)
    m.Minimize(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    return x


# ---- acceptance through m.solve() ------------------------------------------------------------


def test_hs071_through_m_solve(no_apmonitor, ext, capsys):
    m = _m()
    x = _hs071(m)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve()  # default disp=True, debug=1
    out = capsys.readouterr().out
    assert "Successful solution (gekko_rust)" in out
    for xi, ref in zip(x, HS071_X):
        assert isinstance(xi.VALUE.value, list) and len(xi.value) == 1
        assert xi.value.change is False
        assert xi.value[0] == pytest.approx(ref, abs=2e-6)
    o = m.options
    assert o.OBJFCNVAL == pytest.approx(HS071_F, rel=1e-7)
    assert (o.APPSTATUS, o.SOLVESTATUS, o.CYCLECOUNT) == (1, 1, 1)
    assert o.ITERATIONS == m._rust_result.iterations > 0
    assert o.SOLVETIME == m._rust_result.solve_time >= 0
    # KKT diagnostics are exposed (spec Rule 7) and small.
    r = m._rust_result
    assert r.status == "converged" and r.success
    assert r.primal_infeasibility < 1e-6 and r.dual_infeasibility < 1e-6
    assert r.z_lower[0] > 0  # x1 sits on its lower bound
    no_apmonitor.assert_clean(m)


def test_numeric_solver_option_is_ignored_on_rust_path(no_apmonitor, ext):
    # Unpatched GEKKO raises for a numeric SOLVER with an extension (contracts §11.3).
    m = _m()
    _hs071(m)
    m.options.SOLVER = 1
    m.options.SOLVER_EXTENSION = "rust"  # case-insensitive
    m.solve(disp=False)
    assert m.options.APPSTATUS == 1
    no_apmonitor.assert_clean(m)


def test_direct_solve_writes_intermediates_and_parameters(no_apmonitor):
    m = _m()
    p = m.Param(3.0)
    x = m.Var(0.5)
    y = m.Var(2.5, lb=1, ub=4)  # y = 1 is also a local minimizer of sin(y)^2 on [1, 4]
    e = m.Intermediate(m.exp(x))
    m.Minimize((e - p) ** 2 + 0.1 * m.sin(y) ** 2)
    res = gekko_rust.solve(m, disp=False)
    assert isinstance(res, gekko_rust.RustSolveResult)
    assert m._rust_result is res
    assert x.value[0] == pytest.approx(math.log(3.0), abs=1e-6)
    assert y.value[0] == pytest.approx(math.pi, abs=1e-5)
    assert e.value[0] == pytest.approx(3.0, abs=1e-6)  # intermediate written back
    assert e.value.change is False
    assert p.value == [3.0] and p.value.change is False
    no_apmonitor.assert_clean(m)


def test_imode1_square_system_is_newton(no_apmonitor, ext):
    m = _m()
    a, b = m.Var(1), m.Var(4)  # from (1, 1) symmetry keeps a = b, where no solution exists
    m.Equations([a + b == 5, a * b == 6])
    m.options.IMODE = 1
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    assert sorted((a.value[0], b.value[0])) == [
        pytest.approx(2, abs=1e-8),
        pytest.approx(3, abs=1e-8),
    ]
    assert m.options.OBJFCNVAL == 0.0
    no_apmonitor.assert_clean(m)


def test_fv_status_1_is_a_decision_in_imode3(no_apmonitor):
    # min (a^2 - 4)^2 + (a - 1.5)^2 ; stationarity 4a(a^2-4) + 2(a-1.5) = 0.
    m = _m()
    a = m.FV(1.0, lb=0, ub=10)
    a.STATUS = 1
    m.Minimize((a**2 - 4) ** 2 + (a - 1.5) ** 2)
    gekko_rust.solve(m, disp=False)
    v = a.value[0]
    assert abs(4 * v * (v * v - 4) + 2 * (v - 1.5)) < 1e-6
    assert v == pytest.approx(1.96995419, abs=1e-6)
    no_apmonitor.assert_clean(m)


def test_fv_status_0_and_imode1_status_stay_fixed(no_apmonitor):
    for imode, status in ((3, 0), (1, 1)):
        m = _m()
        a = m.FV(2.0)
        a.STATUS = status
        y = m.Var(0)
        m.Equation(y == 3 * a)
        m.options.IMODE = imode
        gekko_rust.solve(m, disp=False)
        assert a.value[0] == 2.0 and y.value[0] == pytest.approx(6.0, abs=1e-8)
        no_apmonitor.assert_clean(m)


def test_repeated_solve_warm_starts_and_counts_cycles(no_apmonitor):
    m = _m()
    _hs071(m)
    gekko_rust.solve(m, disp=False)
    first = m._rust_result.iterations
    gekko_rust.solve(m, disp=False)
    assert m.options.CYCLECOUNT == 2
    assert m.options.OBJFCNVAL == pytest.approx(HS071_F, rel=1e-7)
    assert m._rust_result.iterations <= first
    no_apmonitor.assert_clean(m)


def test_options_map_to_solver_settings(no_apmonitor):
    m = _m()
    m.options.RTOL = 1e-9
    m.options.OTOL = 1e-7
    m.options.MAX_ITER = 40
    m.options.MAX_TIME = 5
    assert gekko_rust.solver_options(m) == {"tol": 1e-9, "max_iter": 40, "max_time": 5.0}


# ---- failures are never reported as success ------------------------------------------------


def _infeasible(m):
    x = m.Var(0)
    m.Equations([x >= 2, x <= 1])
    return x


def test_infeasible_raises_and_sets_failing_status(no_apmonitor, ext):
    m = _m()
    x = _infeasible(m)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.SolveError, match="Solution Not Found") as ei:
        m.solve(disp=False)
    assert ei.value.result is m._rust_result and not ei.value.result.success
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)  # defaults overwritten
    assert m.options.CYCLECOUNT == 0
    assert x.value == 0  # entity values untouched on failure
    no_apmonitor.assert_clean(m)


def test_debug_0_does_not_raise_but_status_fails(no_apmonitor, ext):
    m = _m()
    _infeasible(m)
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False, debug=0)
    assert (m.options.APPSTATUS, m.options.SOLVESTATUS) == (0, 0)
    assert m._rust_result.status != "converged"
    no_apmonitor.assert_clean(m)


def test_max_iter_is_a_failure(no_apmonitor):
    m = _m()
    _hs071(m)
    m.options.MAX_ITER = 2
    with pytest.raises(gekko_rust.SolveError):
        gekko_rust.solve(m, disp=False)
    assert m._rust_result.status == "max_iterations"
    assert m.options.APPSTATUS == 0
    no_apmonitor.assert_clean(m)


@pytest.mark.parametrize(
    "build, feature",
    [
        (lambda m: setattr(m.options, "IMODE", 6), "imode.6"),
        (lambda m: m.Var(1, integer=True), "entity.integer"),
        (lambda m: m.MV(1), "entity.mv"),
        (lambda m: setattr(m, "solver_options", ["max_iter 10"]), "model.solver_options"),
        (lambda m: setattr(m, "_remote", True), "model.remote_true"),
    ],
)
def test_unsupported_features_raise_before_solving(no_apmonitor, ext, build, feature):
    m = _m()
    x = m.Var(1)
    m.Equation(x**2 == 4)
    build(m)
    m.options.SOLVER_EXTENSION = "RUST"
    with pytest.raises(gekko_rust.ModelError) as ei:
        m.solve(disp=False)
    assert feature in [d["feature"] for d in ei.value.diagnostics]
    assert not hasattr(m, "_rust_result")
    assert x.value == 1
    no_apmonitor.assert_clean(m)


# ---- GEKKO's default path is unchanged -----------------------------------------------------


def test_default_path_unchanged_with_extension_installed(no_apmonitor, ext):
    m = _m()
    x = m.Var(1)
    m.Equation(x**2 == 4)
    with pytest.raises(APMonitorInvoked):  # still launches apm, caught by the guard
        m.solve(disp=False)
    assert "_build_model" in no_apmonitor.calls
    assert not hasattr(m, "_rust_result")


def test_uninstall_restores_gekko():
    from gekko import GEKKO as G

    orig = (G.solve, G.solver_extension)
    gekko_rust.install_extension()
    gekko_rust.install_extension()  # idempotent
    assert G.solve is not orig[0]
    gekko_rust.uninstall_extension()
    assert (G.solve, G.solver_extension) == orig


# ---- the upstream patch (ADR-0005) ---------------------------------------------------------

CHILD = textwrap.dedent(
    """
    import os, socket, subprocess, sys
    def boom(*a, **k): raise RuntimeError("APMonitor route used")
    subprocess.Popen = boom; socket.socket.connect = boom; os.system = boom
    if sys.argv[1] == "missing":
        sys.modules["gekko_rust"] = None   # make `import gekko_rust` fail
    from gekko import GEKKO
    import gekko
    assert os.path.dirname(gekko.__file__).startswith(sys.argv[2]), gekko.__file__
    m = GEKKO(remote=False)
    x = m.Var(1, lb=0)
    m.Equation(x**2 == 4)
    m.options.SOLVER_EXTENSION = "RUST"
    try:
        m.solve(disp=False, debug=0)
    except ImportError as e:
        print("IMPORTERROR", e)
    else:
        print("SOLVED", round(x.value[0], 6), m.options.APPSTATUS)
    """
)


@pytest.fixture(scope="module")
def patched_gekko(tmp_path_factory):
    if shutil.which("patch") is None:
        pytest.skip("`patch` executable not available")
    site = os.path.dirname(os.path.dirname(gekko.__file__))
    dst = tmp_path_factory.mktemp("patched")
    shutil.copytree(
        os.path.join(site, "gekko"),
        dst / "gekko",
        ignore=shutil.ignore_patterns("bin", "static", "__pycache__"),
    )
    with open(PATCH, "rb") as f:
        # --binary: keep the CRLF context lines (Git for Windows' patch strips CR otherwise).
        subprocess.run(["patch", "--binary", "-p1", "-s", "-d", str(dst)], stdin=f, check=True)
    return str(dst)


def _child(mode, path):
    env = dict(os.environ, PYTHONPATH=path)
    out = subprocess.run(
        [sys.executable, "-c", CHILD, mode, path],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_patch_routes_rust_and_keeps_debug(patched_gekko):
    out = _child("present", patched_gekko)
    assert "SOLVED 2.0" in out and out.strip().endswith(" 1")


def test_patch_missing_gekko_rust_is_importerror_not_fallback(patched_gekko):
    out = _child("missing", patched_gekko)
    assert "IMPORTERROR" in out and "does not fall back" in out
