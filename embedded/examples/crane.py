"""Overhead crane: move the trolley without leaving the load swinging. Position and angle are
measured, the two speeds are not.

Trolley with a velocity servo of 0.2 s and a load on a 0.7 m cable, light damping; angle in rad.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 3, 21)  # s

    drive = m.MV(value=0, lb=-0.6, ub=0.6, name="drive")  # speed demand, m/s
    drive.STATUS = 1
    drive.FSTATUS = 0
    drive.DCOST = 0.01

    x = m.CV(value=0, lb=-0.1, ub=1.6, name="x")  # m
    a = m.CV(value=0, lb=-0.35, ub=0.35, name="a")  # rad
    v = m.Var(value=0, name="v")
    w = m.Var(value=0, name="w")
    for y, sp, weight in ((x, 1.0, 5), (a, 0.0, 2)):
        y.STATUS = 1
        y.FSTATUS = 1
        y.SP = sp
        y.WSP = weight
        y.TR_INIT = 0

    acc = m.Intermediate((drive - v) / 0.2)
    m.Equation(x.dt() == v)
    m.Equation(v.dt() == acc)
    m.Equation(a.dt() == w)
    m.Equation(0.7 * w.dt() == -acc * m.cos(a) - 9.81 * m.sin(a) - 0.1 * w)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
