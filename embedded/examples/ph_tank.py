"""Neutralization of an acid stream with a base: the output is the pH, whose slope against the base
flow changes by a factor of more than ten over the range.

Weak acid (acetic, 0.01 mol/L) and strong base (0.02 mol/L) in a stirred tank, McAvoy et al., Ind.
Eng. Chem. Process Des. Dev. 11:68, 1972.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 10, 21)  # min

    base = m.MV(value=0.2, lb=0, ub=1, name="base")  # L/min
    base.STATUS = 1
    base.FSTATUS = 0
    base.DCOST = 0.1

    acid = m.Param(value=1.0, name="acid")  # L/min
    xa = m.Var(value=8.3333, name="xa")  # total acetate, mmol/L
    xb = m.Var(value=3.3333, name="xb")  # sodium, mmol/L
    ph = m.CV(value=4.5788, name="ph")
    ph.STATUS = 1
    ph.FSTATUS = 1
    ph.SP = 6
    ph.WSP = 1
    ph.TR_INIT = 0

    volume = 2.0  # L
    m.Equation(volume * xa.dt() == acid * (10 - xa) - base * xa)
    m.Equation(volume * xb.dt() == base * (20 - xb) - acid * xb)
    # Charge left over at this pH, mmol/L: the ions react until it is gone.
    h = m.Intermediate(m.exp(2.302585 * (3 - ph)))
    oh = m.Intermediate(m.exp(2.302585 * (ph - 11)))
    acetate = m.Intermediate(xa / (1 + m.exp(2.302585 * (4.75 - ph))))
    m.Equation(ph.dt() == 1.5 * (xb + h - oh - acetate))

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
