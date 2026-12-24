"""Speed of a small DC motor with a fan on its shaft (quadratic drag): a fast loop, 50 ms steps.

The parameters are round numbers for a hobby motor, not fitted to a real one.
"""

import numpy as np
from gekko import GEKKO


def model(steps=20):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 0.05 * steps, steps + 1)  # s

    v = m.MV(value=0, lb=0, ub=100, name="v")  # percent of the supply
    v.STATUS = 1
    v.FSTATUS = 0
    v.DCOST = 0.001
    v.DMAX = 40

    w = m.CV(value=0, lb=0, ub=60, name="w")  # revolutions per second
    w.STATUS = 1
    w.FSTATUS = 1
    w.SP = 30
    w.WSP = 1

    # Steady state: 50 rev/s at full power, where drag takes a third of the torque.
    m.Equation(0.15 * w.dt() == 0.75 * v - w - 0.01 * w**2)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
