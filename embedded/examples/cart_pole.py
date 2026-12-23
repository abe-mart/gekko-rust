"""Inverted pendulum on a cart, unstable: move the cart one metre with the pole upright.

Trigonometric dynamics, force and track limits, and the user's own objective (``m.Minimize``)
instead of set points.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 1.5, 31)  # s

    f = m.MV(value=0, lb=-10, ub=10, name="f")  # N
    f.STATUS = 1
    f.FSTATUS = 0
    f.DCOST = 1e-3

    x = m.Var(value=0, ub=1.02, name="x")  # m
    v = m.Var(value=0, lb=-1.2, ub=1.2, name="v")  # m/s
    a = m.Var(value=0, name="a")  # rad from upright
    w = m.Var(value=0, name="w")  # rad/s

    mc, mp, length, g = 1.0, 0.1, 0.5, 9.81
    s, c = m.Intermediate(m.sin(a)), m.Intermediate(m.cos(a))
    acc = m.Intermediate((f + mp * s * (length * w**2 - g * c)) / (mc + mp * s**2))
    m.Equation(x.dt() == v)
    m.Equation(v.dt() == acc)
    m.Equation(a.dt() == w)
    m.Equation(length * w.dt() == g * s - acc * c)
    m.Minimize(5 * (x - 1) ** 2 + 0.1 * v**2 + 2 * a**2 + 0.1 * w**2 + 1e-3 * f**2)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
