"""m.axb and m.qobj on the Rust path (contracts A-41).

Every Rust-path test runs under ``no_apmonitor`` (contracts §11.6) and checks ``assert_clean``.
Expected values: APMonitor 1.0.3 (local apm.exe) on the same models
(``tools/reference/probes/axb_qobj_probe.py``), confirmed independently by SciPy SLSQP on
``min ½ xᵀQx + cᵀx`` subject to the same rows; points agree to 1e-3 (one case has a weakly active
bound where the objective is flat), objectives to 1e-5.
"""

import contextlib
import io

import pytest

gekko = pytest.importorskip("gekko")
gekko_rust = pytest.importorskip("gekko_rust")
from gekko import GEKKO  # noqa: E402


@pytest.fixture
def ext():
    gekko_rust.install_extension()
    yield
    gekko_rust.uninstall_extension()


A = [[1, 2, 0], [0, 1, 3]]
B = [4, 5]
Q = [[2, 0.5, 0], [0.5, 1, 0], [0, 0, 3]]
C = [-1, -2, 1]
A_SPARSE = [[1, 1, 2, 2], [1, 2, 2, 3], [1, 2, 1, 3]]  # rows, cols, values (from 1)
B_SPARSE = [[1, 2], [4, 5]]
Q_SPARSE = [[1, 1, 2, 2, 3], [1, 2, 1, 2, 3], [2, 0.5, 0.5, 1, 3]]
C_SPARSE = [[1, 2, 3], [-1, -2, 1]]


def _axb(m, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):  # gekko.py axb prints A and b
        return m.axb(*a, **k)


def _solve(m, no_apmonitor):
    m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)
    no_apmonitor.assert_clean(m)
    return m.options.OBJFCNVAL


@pytest.mark.parametrize(
    "etype,sparse,objective,x",
    [
        ("=", False, 0.378788, [-0.363636, 2.181818, 0.939394]),
        ("<=", False, -2.166667, [0.0, 2.0, -0.333333]),
        ("<", False, -2.166667, [0.0, 2.0, -0.333333]),
        (">=", False, -0.235632, [-0.275862, 3.103448, 0.632184]),
        ("=", True, 0.378788, [-0.363636, 2.181818, 0.939394]),
    ],
)
def test_qp_with_axb_rows(no_apmonitor, ext, etype, sparse, objective, x):
    m = GEKKO(remote=False)
    xs = [m.Var(0, lb=-10, ub=10) for _ in range(3)]
    _axb(m, A_SPARSE if sparse else A, B_SPARSE if sparse else B, x=xs, etype=etype, sparse=sparse)
    m.qobj(C_SPARSE if sparse else C, A=Q_SPARSE if sparse else Q, x=xs, sparse=sparse)
    assert _solve(m, no_apmonitor) == pytest.approx(objective, abs=1e-5)
    assert [v.value[0] for v in xs] == pytest.approx(x, abs=1e-3)


def test_qobj_maximize(no_apmonitor, ext):
    # Maximize ½ xᵀ(−Q)x + cᵀx: OBJFCNVAL is the minimized form (−2.166667), as in APMonitor.
    m = GEKKO(remote=False)
    xs = [m.Var(0, lb=-10, ub=10) for _ in range(3)]
    _axb(m, A, B, x=xs, etype="<=")
    m.qobj(C, A=[[-q for q in row] for row in Q], x=xs, otype="max")
    assert _solve(m, no_apmonitor) == pytest.approx(-2.166667, abs=1e-5)
    assert [v.value[0] for v in xs] == pytest.approx([0, -2, 0.333333], abs=1e-3)


def test_qobj_linear_only(no_apmonitor, ext):
    m = GEKKO(remote=False)
    xs = [m.Var(0, lb=0, ub=3) for _ in range(3)]
    m.qobj([1, -1, 2], x=xs)
    _axb(m, [[1, 1, 1]], [2], x=xs, etype=">=")
    assert _solve(m, no_apmonitor) == pytest.approx(-3.0, abs=1e-6)
    assert [v.value[0] for v in xs] == pytest.approx([0, 3, 0], abs=1e-5)


def test_axb_creates_its_variables(no_apmonitor, ext):
    m = GEKKO(remote=False)
    y = _axb(m, [[2, 1], [1, 3]], [3, 5])
    _solve(m, no_apmonitor)
    assert [v.value[0] for v in y] == pytest.approx([0.8, 1.4], abs=1e-8)


def test_qobj_adds_to_other_objectives(no_apmonitor, ext):
    m = GEKKO(remote=False)
    xs = [m.Var(0) for _ in range(2)]
    m.qobj([0, 0], A=[[2, 0], [0, 2]], x=xs)
    m.Minimize((xs[0] - 1) ** 2)
    assert _solve(m, no_apmonitor) == pytest.approx(0.5, abs=1e-6)
    assert [v.value[0] for v in xs] == pytest.approx([0.5, 0], abs=1e-5)


def test_axb_missing_data_is_reported_before_solving(no_apmonitor, ext):
    m = GEKKO(remote=False)
    xs = [m.Var(0) for _ in range(2)]
    _axb(m, [[2, 1], [1, 3]], [3, 5], x=xs)
    raw = gekko_rust.inspect(m)
    raw["object_files"] = {k: v for k, v in raw["object_files"].items() if not k.endswith(".b.txt")}
    with pytest.raises(gekko_rust.ModelError) as ei:
        gekko_rust._native.compile_raw(raw, "solve")
    assert "b.txt is missing" in str(ei.value)
