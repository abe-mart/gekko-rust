"""Reference-environment probe for SENSITIVITY=1 (never run in CI).

Run with the APMonitor reference venv: ``python sensitivity_probe.py <case>`` (APMonitor) or
``python sensitivity_probe.py <case> rust``; cases ``a`` (two FVs, an MV, a plain parameter),
``b`` (an FV with STATUS=1), ``c`` (no FV or MV: no files). Prints the files APMonitor 1.0.3
writes to m.path; tests/python/test_option_coverage.py holds the values (contracts A-44).
"""

import os
import sys

from gekko import GEKKO

case = sys.argv[1]
if "rust" in sys.argv:
    import gekko_rust

    gekko_rust.install_extension()
m = GEKKO(remote=False)
if case == "a":
    p = m.FV(2)
    r = m.FV(0.5)
    u = m.MV(1)
    q = m.Param(3)
    x = m.Var(1)
    y = m.Var(1)
    z = m.Var(0)
    m.Equation(x**2 == p * q + u)
    m.Equation(y == x + p * r)
    m.Equation(z == y * u)
    m.Minimize(z**2 + x)
if case == "b":
    p = m.FV(2)
    p.STATUS = 1
    r = m.FV(0.5)
    x = m.Var(1)
    y = m.Var(1)
    m.Equation(x == p * r)
    m.Equation(y == x**2)
    m.Minimize((p - 3) ** 2 + r * y)
if case == "c":
    x = m.Var(1)
    m.Equation(x**2 == 4)
m.options.SENSITIVITY = 1
if "rust" in sys.argv:
    m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)
print("objective", m.options.OBJFCNVAL)
for f in ("sensitivity.txt", "apm_sens_fv.txt", "apm_sens_mv.txt", "apm_sens_obj.txt"):
    path = os.path.join(m.path, f)
    print("==", f)
    print(open(path).read() if os.path.exists(path) else "(none)")
