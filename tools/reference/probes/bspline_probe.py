# Reference-environment probe (APMonitor local, ADR-0011); see docs/numerical/object-data.md.
# Run with python -I in the reference venv; never part of CI.
import json
import pathlib
import sys

import numpy as np
from gekko import GEKKO

tx = [-1, -1, -1, -1, 1, 1, 1, 1]
ty = tx
c = [
    1.0,
    0.33333333,
    -0.33333333,
    -1.0,
    0.33333333,
    0.11111111,
    -0.11111111,
    -0.33333333,
    -0.33333333,
    -0.11111111,
    0.11111111,
    0.33333333,
    -1.0,
    -0.33333333,
    0.33333333,
    1.0,
]
rng = np.random.default_rng(0)
xs = np.r_[rng.uniform(-1, 1, 20), [-2, -1.5, 1.5, 3, 0.5, -3]]
ys = np.r_[rng.uniform(-1, 1, 20), [0.3, -2, 0.2, 3, -4, -3]]
m = GEKKO(remote=False)
m.options.IMODE = 2
x = m.Param(xs)
y = m.Param(ys)
z = m.Var()
m.bspline(x, y, z, tx, ty, c, data=False)
m.solve(disp=False)
pathlib.Path(sys.argv[1]).write_text(json.dumps({"x": list(xs), "y": list(ys), "z": list(z.value)}))
