"""Reference-environment probe for tests/python/test_option_coverage.py (never run in CI).

Run with the APMonitor reference venv: python option_coverage_probe.py [rust]
Prints the same results with APMonitor (no argument) or the Rust path (argument "rust").
"""

import sys
import warnings
import numpy as np

warnings.simplefilter("ignore")
from gekko import GEKKO  # noqa: E402

rust = len(sys.argv) > 1
if rust:
    import gekko_rust

    gekko_rust.install_extension()


def go(m):
    if rust:
        m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)


def r(v):
    return [round(float(a), 5) for a in v]


# FV/MV UPPER after construction
for kind in ("MV", "FV"):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    m.options.IMODE = 6
    u = getattr(m, kind)(0, lb=-1, ub=1)
    u.STATUS = 1
    u.UPPER = 0.5
    u.LOWER = -0.2
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Maximize(x)
    go(m)
    print(kind, "UPPER", r(u.value))
# FV DMAX
m = GEKKO(remote=False)
m.time = np.linspace(0, 4, 5)
m.options.IMODE = 6
k = m.FV(0, lb=-5, ub=5)
k.STATUS = 1
k.DMAX = 0.3
x = m.Var(0)
m.Equation(x.dt() == k)
m.Maximize(x)
go(m)
print("FV DMAX", r(k.value))
# MV DMAX
m = GEKKO(remote=False)
m.time = np.linspace(0, 4, 5)
m.options.IMODE = 6
u = m.MV(0, lb=-5, ub=5)
u.STATUS = 1
u.DMAX = 0.3
x = m.Var(0)
m.Equation(x.dt() == u)
m.Maximize(x)
go(m)
print("MV DMAX", r(u.value))
# WMODEL and FDELAY, IMODE 5
for name, setup in [
    ("base", lambda y: None),
    ("WMODEL", lambda y: setattr(y, "WMODEL", 5.0)),
    ("FDELAY", lambda y: setattr(y, "FDELAY", 1)),
]:
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    m.options.IMODE = 5
    m.options.EV_TYPE = 2
    k = m.FV(0.5)
    k.STATUS = 1
    y = m.CV(1)
    y.FSTATUS = 1
    setup(y)
    m.Equation(y.dt() == -k * y)
    y.value = [1, 0.5, 0.3, 0.25, 0.05]
    go(m)
    print(name, round(k.value[0], 5), round(m.options.OBJFCNVAL, 5))
# integral
m = GEKKO(remote=False)
m.time = np.linspace(0, 4, 5)
m.options.IMODE = 4
p = m.Param([1, 2, 3, 4, 5])
z = m.Var(0)
integ = m.integral(p)
m.Equation(z == integ)
go(m)
print("integral", r(z.value))
# no-op options
for opt, val in [
    ("CTRL_HOR", 2),
    ("CTRL_TIME", 0.5),
    ("PRED_HOR", 2),
    ("PRED_TIME", 0.5),
    ("SCALING", 0),
    ("REDUCE", 3),
    ("SEQUENTIAL", 1),
    ("DIAGLEVEL", 1),
]:
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 4, 5)
    m.options.IMODE = 6
    u = m.MV(0, lb=-1, ub=1)
    u.STATUS = 1
    x = m.Var(0)
    m.Equation(x.dt() == u)
    m.Minimize((x - 1) ** 2)
    setattr(m.options, opt, val)
    go(m)
    print(opt, r(u.value), round(m.options.OBJFCNVAL, 5))
