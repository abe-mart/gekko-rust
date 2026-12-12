"""Reference-environment probe for m.axb and m.qobj (never run in CI).

Run with the APMonitor reference venv: ``python axb_qobj_probe.py`` (APMonitor) or
``python axb_qobj_probe.py rust``. Prints one line per case; tests/python/test_axb_qobj.py
holds the APMonitor numbers.
"""

import contextlib
import io
import sys
import warnings

from gekko import GEKKO

warnings.simplefilter("ignore")
rust = len(sys.argv) > 1
if rust:
    import gekko_rust

    gekko_rust.install_extension()


def go(m):
    if rust:
        m.options.SOLVER_EXTENSION = "RUST"
    try:
        m.solve(disp=False)
        return round(m.options.OBJFCNVAL, 6)
    except Exception as e:  # noqa: BLE001
        return "FAIL " + str(e).splitlines()[0][:60]


def r(xs):
    return [round(x.value[0], 6) for x in xs]


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):  # axb prints A and b
        return f(*a, **k)


A = [[1, 2, 0], [0, 1, 3]]
b = [4, 5]
Q = [[2, 0.5, 0], [0.5, 1, 0], [0, 0, 3]]
c = [-1, -2, 1]
Asp = [[1, 1, 2, 2], [1, 2, 2, 3], [1, 2, 1, 3]]  # rows, cols, values (from 1)
bsp = [[1, 2], [4, 5]]
Qsp = [[1, 1, 2, 2, 3], [1, 2, 1, 2, 3], [2, 0.5, 0.5, 1, 3]]
csp = [[1, 2, 3], [-1, -2, 1]]
for name, etype, sparse, otype in [
    ("eq-dense", "=", False, "min"),
    ("le-dense", "<=", False, "min"),
    ("lt-dense", "<", False, "min"),
    ("ge-dense", ">=", False, "min"),
    ("eq-sparse", "=", True, "min"),
    ("max-dense", "<=", False, "max"),
]:
    m = GEKKO(remote=False)
    x = [m.Var(0, lb=-10, ub=10) for _ in range(3)]
    quiet(m.axb, Asp if sparse else A, bsp if sparse else b, x=x, etype=etype, sparse=sparse)
    if otype == "max":
        m.qobj(c, A=[[-q for q in row] for row in Q], x=x, otype="max")
    else:
        m.qobj(csp if sparse else c, A=Qsp if sparse else Q, x=x, otype=otype, sparse=sparse)
    print(name, go(m), r(x))
# linear objective only, and axb returning its own variables
m = GEKKO(remote=False)
x = [m.Var(0, lb=0, ub=3) for _ in range(3)]
m.qobj([1, -1, 2], x=x)
quiet(m.axb, [[1, 1, 1]], [2], x=x, etype=">=")
print("linear", go(m), r(x))
m = GEKKO(remote=False)
y = quiet(m.axb, [[2, 1], [1, 3]], [3, 5])
print("axb-solve", go(m), r(y))
# qobj plus an ordinary objective
m = GEKKO(remote=False)
x = [m.Var(0) for _ in range(2)]
m.qobj([0, 0], A=[[2, 0], [0, 2]], x=x)
m.Minimize((x[0] - 1) ** 2)
print("mixed", go(m), r(x))
