# Reference-environment probe (APMonitor local, ADR-0011); see docs/numerical/object-data.md.
# Run with python -I in the reference venv; never part of CI.
import json
import pathlib
import sys

import numpy as np
from gekko import GEKKO

xp = np.array([1, 2, 3, 3.5, 4, 5.0])
yp = np.array([1, 0, 2, 2.5, 2.8, 3])
out = {}
for solver in (1, 3):
    xs = np.linspace(0, 6, 25)
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    m.options.SOLVER = solver
    x = m.Param(value=xs)
    y = m.Var()
    m.pwl(x, y, xp, yp)
    m.solve(disp=False)
    out[f"imode2_s{solver}"] = {"x": list(xs), "y": list(y.value), "obj": m.options.OBJFCNVAL}
    for x0 in (4.5, 1.5, 0.0):
        m = GEKKO(remote=False)
        m.options.SOLVER = solver
        x = m.FV(value=x0)
        y = m.Var()
        m.pwl(x, y, xp, yp)
        m.solve(disp=False)
        out[f"fv{x0}_s{solver}"] = {"y": y.value[0], "obj": m.options.OBJFCNVAL}
    m = GEKKO(remote=False)
    m.options.SOLVER = solver
    x = m.Var(value=4.5, lb=0, ub=6)
    y = m.Var()
    m.pwl(x, y, xp, yp)
    m.Minimize(y)
    m.solve(disp=False)
    out[f"min_s{solver}"] = {"x": x.value[0], "y": y.value[0], "obj": m.options.OBJFCNVAL}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
