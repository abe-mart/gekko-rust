# Reference-environment probe (APMonitor local, ADR-0011); see docs/numerical/object-data.md.
# Run with python -I in the reference venv; never part of CI.
import json
import pathlib
import sys

import numpy as np
from gekko import GEKKO

xm = np.array([0, 1, 2, 3, 4, 5.0])
ym = np.array([0.1, 0.2, 0.3, 0.5, 1.0, 0.9])
xs = np.linspace(-1, 6, 50)
m = GEKKO(remote=False)
m.options.IMODE = 2
x = m.Param(value=xs)
y = m.Var()
m.cspline(x, y, xm, ym)
m.solve(disp=False)
out = {"x": list(xs), "y": list(y.value), "xm": list(xm), "ym": list(ym)}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out))
print("ok", m.options.APPSTATUS)
