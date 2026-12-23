"""Fed-batch fermenter with an economic objective: feed substrate to maximize product, with a
limit on the volume and one on the oxygen demand (an inequality of states).

Contois-type growth, no set point. Not a tracking problem, so second derivatives matter.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 12, 25)  # h

    feed = m.MV(value=0.05, lb=0, ub=0.3, name="feed")  # L/h
    feed.STATUS = 1
    feed.FSTATUS = 0
    feed.DCOST = 1.0

    x = m.Var(value=1.0, name="biomass")  # g/L
    s = m.Var(value=5.0, name="substrate")  # g/L
    q = m.Var(value=0.0, name="product")  # g/L
    v = m.Var(value=1.0, ub=2.0, name="volume")  # L

    mu = m.Intermediate(0.35 * s / (0.5 * x + s))
    d = m.Intermediate(feed / v)
    m.Equation(x.dt() == mu * x - d * x)
    m.Equation(s.dt() == -mu * x / 0.5 + d * (40 - s))
    m.Equation(q.dt() == (0.2 * mu + 0.02) * x - d * q)
    m.Equation(v.dt() == feed)
    m.Equation(mu * x <= 2.0)
    m.Maximize(q * v / 24)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
