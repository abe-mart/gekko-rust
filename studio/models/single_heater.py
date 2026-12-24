"""One heater and one temperature sensor: the first half of a TCLab, IMODE 6."""

import numpy as np
from gekko import GEKKO


def model(steps=20):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 10 * steps, steps + 1)  # steps of 10 s

    q = m.MV(value=0, lb=0, ub=100, name="q")  # percent
    q.STATUS = 1
    q.FSTATUS = 0
    q.DCOST = 0.01
    q.DMAX = 50

    th = m.Var(value=23, name="th")  # degC, not measured
    tc = m.CV(value=23, name="tc")
    tc.STATUS = 1
    tc.FSTATUS = 1
    tc.SP = 50
    tc.WSP = 1
    tc.TR_INIT = 2
    tc.TAU = 20

    k, ka = m.Intermediate(th + 273.15), 23 + 273.15
    loss = 10.0 * 1e-3 * (k - ka) + 0.9 * 5.67e-8 * 1e-3 * (k**4 - ka**4)  # W
    m.Equation(0.004 * 500 * th.dt() == 0.01 * q - loss)
    m.Equation(15 * tc.dt() == th - tc)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
