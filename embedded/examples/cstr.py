"""Exothermic stirred-tank reactor, open-loop unstable: cool the jacket to hold the temperature.

Parameters: Hedengren's CSTR example (https://apmonitor.com/do/index.php/Main/NonlinearControl).
Exponential reaction rate, a hard temperature limit and an algebraic variable.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 2, 21)  # min

    tc = m.MV(value=300, lb=250, ub=350, name="tc")  # jacket temperature, K
    tc.STATUS = 1
    tc.FSTATUS = 0
    tc.DCOST = 0.01
    tc.DMAX = 20

    ca = m.Var(value=0.87725, lb=0, ub=1, name="ca")  # mol/m3
    t = m.CV(value=324.475, ub=352, name="t")  # K
    t.STATUS = 1
    t.FSTATUS = 1
    t.SP = 350
    t.WSP = 1
    rate = m.Var(value=0.0, name="rate")

    feed = m.Param(value=350, name="feed")  # feed temperature, K
    m.Equation(rate == 7.2e10 * m.exp(-8750 / t) * ca)
    m.Equation(ca.dt() == (1 - ca) - rate)
    m.Equation(
        t.dt() == (feed - t) + 5e4 / (1000 * 0.239) * rate + 5e4 / (100e3 * 0.239) * (tc - t)
    )

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
