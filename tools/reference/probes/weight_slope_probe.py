"""Reference-environment probe for EV_WGT_SLOPE and CV_WGT_SLOPE (never run in CI).

Run with the APMonitor reference venv: ``python weight_slope_probe.py`` (APMonitor) or
``python weight_slope_probe.py rust``. Each case puts one unit of error at one grid point (or,
with ``nodes``, one collocation node through a Lagrange polynomial in time) so the objective
shows that point's weight. Findings (APMonitor 1.0.3, 2026-12-11; contracts A-42):

* EV_WGT_SLOPE s (IMODE 5): WMEAS and WMODEL at grid step k are multiplied by
  1 + s·min(k, N − 2) for an N-point horizon; IMODE 2 data rows are not weighted; no clipping.
* CV_WGT_SLOPE s (IMODE 6): s·min(k, N − 2) is added to WSP, WSPHI and WSPLO; the interior
  collocation nodes of step k take k − 1; no clipping.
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


def go(m):
    if rust:
        m.options.SOLVER_EXTENSION = "RUST"
    m.options.MAX_ITER = 1000
    m.solve(disp=False)
    return round(m.options.OBJFCNVAL, 4)


def ev(k, slope, ev_type=2, n=6, imode=5, nodes=2, wmodel=None):
    m = GEKKO(remote=False)
    m.time = list(range(n))
    m.options.IMODE = imode
    m.options.EV_TYPE = ev_type
    m.options.NODES = nodes
    y = m.CV(1)
    y.FSTATUS = 1
    if wmodel is not None:
        y.WMODEL = wmodel
    m.Equation(y == 1)
    meas = np.ones(n)
    meas[k] = 3.0
    y.value = meas
    m.options.EV_WGT_SLOPE = slope
    return go(m)


def cv(k, slope, cv_type=2, n=6, nodes=2, wsp=None, wsphi=None, low=False):
    m = GEKKO(remote=False)
    m.time = list(range(n))
    m.options.IMODE = 6
    m.options.CV_TYPE = cv_type
    m.options.NODES = nodes
    v = np.ones(n)
    v[k] = -1.0 if low else 3.0
    pp = m.Param(v)
    y = m.CV(1)
    y.STATUS = 1
    y.SP = 1
    if wsp is not None:
        y.WSP = wsp
    if cv_type == 1:
        y.SPHI = 1
        y.SPLO = 1
        if wsphi is not None:
            y.WSPHI = wsphi
    m.Equation(y == pp)
    m.options.CV_WGT_SLOPE = slope
    return go(m)


def cv_node(j, slope, nodes, n=6):
    lob = {3: [0, 0.5, 1], 4: [0, 0.5 - np.sqrt(5) / 10, 0.5 + np.sqrt(5) / 10, 1]}[nodes]
    ts = [k + f for k in range(n - 1) for f in lob[1:]]
    m = GEKKO(remote=False)
    m.time = list(range(n))
    m.options.NODES = nodes
    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    tt = m.Var(0)
    m.Equation(tt.dt() == 1)
    c = np.poly([t for i, t in enumerate(ts) if i != j])
    c = c / np.polyval(c, ts[j])
    expr = 0
    for p, ci in enumerate(c[::-1]):
        expr = expr + float(ci) * tt**p
    y = m.CV(0)
    y.STATUS = 1
    y.SP = 0
    m.Equation(y == expr)
    m.options.CV_WGT_SLOPE = slope
    return go(m)


K = range(6)
print("ev2 s=1", [ev(k, 1) for k in K])
print("ev2 s=-0.1", [ev(k, -0.1) for k in K])
print("ev2 s=-0.5", [ev(k, -0.5) for k in K])
print("ev1 s=1", [ev(k, 1, ev_type=1) for k in K])
print("ev2 s=1 wmodel=0", [ev(k, 1, wmodel=0) for k in K])
print("ev2 s=1 nodes=3", [ev(k, 1, nodes=3) for k in K])
print("ev2 s=1 n=3", [ev(k, 1, n=3) for k in range(3)])
print("ev2 s=1 imode=2", [ev(k, 1, imode=2) for k in K])
print("cv2 s=1", [cv(k, 1) for k in K])
print("cv2 s=5", [cv(k, 5) for k in K])
print("cv2 s=-10", [cv(k, -10) for k in K])
print("cv2 s=1 wsp=10", [cv(k, 1, wsp=10) for k in K])
print("cv1 s=1 wsphi=5", [cv(k, 1, cv_type=1, wsphi=5) for k in K])
print("cv1 s=1 low", [cv(k, 1, cv_type=1, low=True) for k in K])
print("cv2 s=1 nodes=3", [cv(k, 1, nodes=3) for k in K])
print("cv2 s=1 nodes=4", [cv(k, 1, nodes=4) for k in K])
print("cv2 node s=1 nodes=3", [cv_node(j, 1, 3) for j in range(10)])
print("cv2 node s=0 nodes=3", [cv_node(j, 0, 3) for j in range(10)])
