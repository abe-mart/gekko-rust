"""Cooled reactor with the van de Vusse reactions A -> B -> C, 2A -> D: the benchmark of Klatt &
Engell (Comput. Chem. Eng. 22:491, 1998). The gain from feed rate to product changes sign, and the
product first moves the wrong way.

Product and reactor temperature are measured; the concentration of A and the jacket temperature
are not. Concentrations in mol/L, temperatures in degC, time in h.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 0.4, 21)

    feed = m.MV(value=14.19, lb=3, ub=35, name="feed")  # feed rate over volume, 1/h
    heat = m.MV(value=-1113.5, lb=-9000, ub=0, name="heat")  # jacket heat, kJ/h
    feed.DCOST = 1e-4
    heat.DCOST = 1e-8
    for u in (feed, heat):
        u.STATUS = 1
        u.FSTATUS = 0

    ca = m.Var(value=2.14, name="ca")
    cb = m.CV(value=1.09, name="cb")
    t = m.CV(value=114.2, ub=140, name="t")
    tk = m.Var(value=112.9, name="tk")
    for y, sp, weight in ((cb, 1.0, 100), (t, 110, 0.01)):
        y.STATUS = 1
        y.FSTATUS = 1
        y.SP = sp
        y.WSP = weight
        y.TR_INIT = 0

    t0 = m.Param(value=104.9, name="t0")  # feed temperature
    k1 = m.Intermediate(1.287e12 * m.exp(-9758.3 / (t + 273.15)))
    k3 = m.Intermediate(9.043e9 * m.exp(-8560 / (t + 273.15)))
    m.Equation(ca.dt() == feed * (5.1 - ca) - k1 * ca - k3 * ca**2)
    m.Equation(cb.dt() == -feed * cb + k1 * ca - k1 * cb)
    released = m.Intermediate(k1 * ca * 4.2 - k1 * cb * 11 - k3 * ca**2 * 41.85)
    m.Equation(t.dt() == feed * (t0 - t) + 30.828 * (tk - t) - released / (0.9342 * 3.01))
    m.Equation(tk.dt() == (heat + 4032 * 0.215 * (t - tk)) / (5 * 2))

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
