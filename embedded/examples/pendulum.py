"""The pendulum of ``cart_pole.py`` with set points, and only what sensors see: the position of the
cart and the angle of the pole. The two speeds are not measured.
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

    x = m.CV(value=0, name="x")  # m
    a = m.CV(value=0, name="a")  # rad from upright
    v = m.Var(value=0, lb=-1.2, ub=1.2, name="v")  # m/s
    w = m.Var(value=0, name="w")  # rad/s
    for y, sp, weight in ((x, 0.5, 5), (a, 0.0, 2)):
        y.STATUS = 1
        y.FSTATUS = 1
        y.SP = sp
        y.WSP = weight
        y.TR_INIT = 0

    mc, mp, length, g = 1.0, 0.1, 0.5, 9.81
    s, c = m.Intermediate(m.sin(a)), m.Intermediate(m.cos(a))
    acc = m.Intermediate((f + mp * s * (length * w**2 - g * c)) / (mc + mp * s**2))
    m.Equation(x.dt() == v)
    m.Equation(v.dt() == acc)
    m.Equation(a.dt() == w)
    m.Equation(length * w.dt() == g * s - acc * c)
    m.Minimize(0.1 * v**2 + 0.1 * w**2)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
