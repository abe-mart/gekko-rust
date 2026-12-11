"""Reference-environment probe: APMonitor IMODE 4 vs 7 (and 5/8, 6/9) on tiny models.

Runs APMonitor, so only in the separately labeled reference environment (SPEC section 15.2), never in
CI. Output frozen as tests/fixtures/reference/local/probes/sequential-modes.json (A-35):
``python -I probe_sequential_modes.py out.json``.
"""

import json
import sys

import numpy as np
from gekko import GEKKO

out = {}


def sim(imode, nodes, stiff=False):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 5)
    x = m.Var(1.0)
    k = 50.0 if stiff else 1.0
    y = m.Var(0.0)
    m.Equation(x.dt() == -k * x)
    m.Equation(y == x**2)
    m.options.IMODE = imode
    m.options.NODES = nodes
    m.solve(disp=False)
    return {
        "x": list(x.value),
        "y": list(y.value),
        "iters": m.options.ITERATIONS,
        "obj": m.options.OBJFCNVAL,
    }


for nodes in (2, 3, 4):
    for stiff in (False, True):
        for imode in (4, 7):
            out[f"sim_i{imode}_n{nodes}_{'stiff' if stiff else 'slow'}"] = sim(imode, nodes, stiff)


def ctl(imode):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    u = m.MV(0, lb=-2, ub=2)
    u.STATUS = 1
    u.DCOST = 0.1
    x = m.CV(0)
    x.STATUS = 1
    x.SP = 1
    m.options.CV_TYPE = 2
    m.Equation(2 * x.dt() == -x + u)
    m.options.IMODE = imode
    m.solve(disp=False)
    return {
        "u": list(u.value),
        "x": list(x.value),
        "obj": m.options.OBJFCNVAL,
        "iters": m.options.ITERATIONS,
    }


for imode in (6, 9):
    out[f"ctl_i{imode}"] = ctl(imode)


def est(imode):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5)
    k.STATUS = 1
    x = m.CV(1.0)
    x.FSTATUS = 1
    meas = np.exp(-1.3 * m.time)
    m.Equation(x.dt() == -k * x)
    m.options.IMODE = imode
    m.options.EV_TYPE = 2
    x.value = meas
    m.solve(disp=False)
    return {
        "k": k.value[0],
        "x": list(x.value),
        "obj": m.options.OBJFCNVAL,
        "iters": m.options.ITERATIONS,
    }


for imode in (5, 8):
    try:
        out[f"est_i{imode}"] = est(imode)
    except Exception as e:
        out[f"est_i{imode}"] = {"error": str(e)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
