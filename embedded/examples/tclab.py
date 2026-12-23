"""Temperature Control Lab: two heaters, two temperature sensors, IMODE 6.

Physics-based model of the TCLab (https://apmonitor.com/pdc/index.php/Main/ArduinoModeling2):
convection and radiation to the surroundings and between the heaters, plus the first-order lag of
each sensor (time constant 15 s, https://apmonitor.com/do/index.php/Main/TCLabF).
"""

import numpy as np
from gekko import GEKKO

AMBIENT = 23.0  # degC


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 200, 21)  # 20 steps of 10 s

    # Heaters, in percent
    q1 = m.MV(value=0, lb=0, ub=100, name="q1")
    q2 = m.MV(value=0, lb=0, ub=100, name="q2")
    for q in (q1, q2):
        q.STATUS = 1
        q.FSTATUS = 0
        q.DCOST = 0.01
        q.DMAX = 50

    # Heater temperatures (not measured) and sensor temperatures, in degC
    th1 = m.Var(value=AMBIENT, name="th1")
    th2 = m.Var(value=AMBIENT, name="th2")
    tc1 = m.CV(value=AMBIENT, name="tc1")
    tc2 = m.CV(value=AMBIENT, name="tc2")
    for tc, sp in ((tc1, 50), (tc2, 40)):
        tc.STATUS = 1
        tc.FSTATUS = 1
        tc.SP = sp
        tc.WSP = 1
        tc.TR_INIT = 2
        tc.TAU = 20

    ta = m.Param(value=AMBIENT, name="ta")
    mass, cp, u = 0.004, 500.0, 10.0  # kg, J/kg-K, W/m2-K
    area, area12 = 1e-3, 2e-4  # m2: to the surroundings, between the heaters
    es = 0.9 * 5.67e-8  # emissivity times Stefan-Boltzmann constant, W/m2-K4
    a1, a2 = 0.01, 0.0075  # W per percent
    tau = 15.0  # s

    k1 = m.Intermediate(th1 + 273.15)
    k2 = m.Intermediate(th2 + 273.15)
    ka = m.Intermediate(ta + 273.15)
    q12 = m.Intermediate(u * area12 * (k2 - k1) + es * area12 * (k2**4 - k1**4))
    m.Equation(
        mass * cp * th1.dt() == u * area * (ka - k1) + es * area * (ka**4 - k1**4) + q12 + a1 * q1
    )
    m.Equation(
        mass * cp * th2.dt() == u * area * (ka - k2) + es * area * (ka**4 - k2**4) - q12 + a2 * q2
    )
    m.Equation(tau * tc1.dt() == th1 - tc1)
    m.Equation(tau * tc2.dt() == th2 - tc2)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
