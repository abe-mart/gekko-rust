# Reference-environment probe (APMonitor local, ADR-0011); see docs/numerical/object-data.md.
# Run with python -I in the reference venv; never part of CI.
#
# Evaluates APMonitor's cspline on the non-uniform random data of the corpus example
# examples/test_cspline.py (numpy seed 0, as the reference harness seeds it), on a fine grid
# that includes every knot and the IPOPT optimum x = 17.565964681.
import json
import pathlib
import sys

import numpy as np
from gekko import GEKKO

np.random.seed(0)


def f(x):
    return 3 * np.sin(x) - (x - 3)


if len(sys.argv) > 2 and sys.argv[2] == "small":
    # Second data set: few, very unequal intervals, given unsorted, wide extrapolation.
    xm = np.array([4.0, 0.0, 2.3, 0.5, 7.0, 2.0])
    ym = np.array([1.0, -0.5, 2.0, 0.3, -1.0, 0.7])
    xs = np.unique(np.concatenate([np.linspace(-2.0, 9.0, 441), xm]))
else:
    xm = np.random.rand(50) * 10 + 10
    ym = f(xm)
    xs = np.unique(np.concatenate([np.linspace(10.0, 20.0, 401), xm, [17.565964681]]))
m = GEKKO(remote=False)
m.options.IMODE = 2
x = m.Param(value=xs)
y = m.Var()
m.cspline(x, y, xm, ym)
m.solve(disp=False)
out = {"x": list(xs), "y": list(y.value), "xm": list(xm), "ym": list(ym)}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out))
print("ok", m.options.APPSTATUS)
