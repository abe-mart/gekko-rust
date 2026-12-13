"""Reference-environment probe for time derivatives in steady-state modes (never in CI).

Run with the APMonitor reference venv: ``python steady_state_derivative_probe.py`` (APMonitor)
or ``python steady_state_derivative_probe.py rust``; the cases are those of
``tests/python/test_option_coverage.py::test_steady_state_derivative_is_zero``. Findings
(APMonitor 1.0.3 local apm.exe, 2026-12-12; contracts A-48):

* IMODE 1, 2 and 3 set every time derivative ``x.dt()`` to zero, so a differential equation is
  its steady-state balance: ``0.5 x' = -x + p`` gives ``x = p`` and ``y' = x - 2y`` gives
  ``y = x/2`` (IMODE 2: row by row, p = 1, 2, 3 gives x = 1, 2, 3 and y = 0.5, 1, 1.5).
* ``x.dt() == 1`` alone is then ``0 = 1``: APMonitor fails (no results.json).
"""

import sys
import warnings

import numpy as np
from gekko import GEKKO

warnings.simplefilter("ignore")
rust = len(sys.argv) > 1
if rust:
    import gekko_rust

    gekko_rust.install_extension()


def solve(m):
    if rust:
        m.options.SOLVER_EXTENSION = "RUST"
    m.solve(disp=False)


for imode in (1, 2, 3):
    m = GEKKO(remote=False)
    p = m.Param(2.0)
    x = m.Var(0.3)
    y = m.Var(0.0)
    m.Equation(0.5 * x.dt() == -x + p)
    m.Equation(y.dt() == x - 2 * y)
    if imode == 2:
        p.value = np.array([1.0, 2.0, 3.0])
        x.value = np.ones(3) * 0.3
        y.value = np.zeros(3)
    m.options.IMODE = imode
    solve(m)
    print(imode, m.options.APPSTATUS, np.round(x.value, 8).tolist(), np.round(y.value, 8).tolist())

m = GEKKO(remote=False)
x = m.Var(1.0)
m.Equation(x.dt() == 1)
m.options.IMODE = 3
try:
    solve(m)
    print("dt==1", m.options.APPSTATUS, x.value)
except Exception as e:  # noqa: BLE001 - report whatever the backend raises
    print("dt==1 fails:", type(e).__name__)
