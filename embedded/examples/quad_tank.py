"""Quadruple tank (Johansson, IEEE Trans. Control Syst. Technol. 8:456, 2000): two pumps, four
tanks, square-root outflows, level limits. Uneven time grid; the inputs move every second step."""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.cumsum([0, 5, 5, 5, 5, 10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30])  # s

    v1 = m.MV(value=3, lb=0, ub=8, name="v1")  # V
    v2 = m.MV(value=3, lb=0, ub=8, name="v2")
    for v in (v1, v2):
        v.STATUS = 1
        v.FSTATUS = 0
        v.DCOST = 0.05
        v.MV_STEP_HOR = 2

    h1 = m.CV(value=12.4, lb=0.1, ub=20, name="h1")  # cm
    h2 = m.CV(value=12.7, lb=0.1, ub=20, name="h2")
    h3 = m.Var(value=1.8, lb=0.1, ub=2.5, name="h3")
    h4 = m.Var(value=1.4, lb=0.1, ub=2.5, name="h4")
    for h, sp in ((h1, 15), (h2, 14)):
        h.STATUS = 1
        h.FSTATUS = 1
        h.SP = sp
        h.WSP = 1

    a1, a2, a3, a4 = 28.0, 32.0, 28.0, 32.0  # tank areas, cm2
    o1, o2, o3, o4 = 0.071, 0.057, 0.071, 0.057  # outlet areas, cm2
    k1, k2, g1, g2 = 3.33, 3.35, 0.70, 0.60

    def out(area, h):
        return m.Intermediate(area * m.sqrt(2 * 981 * h))

    q1, q2, q3, q4 = out(o1, h1), out(o2, h2), out(o3, h3), out(o4, h4)
    m.Equation(a1 * h1.dt() == -q1 + q3 + g1 * k1 * v1)
    m.Equation(a2 * h2.dt() == -q2 + q4 + g2 * k2 * v2)
    m.Equation(a3 * h3.dt() == -q3 + (1 - g2) * k2 * v2)
    m.Equation(a4 * h4.dt() == -q4 + (1 - g1) * k1 * v1)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
