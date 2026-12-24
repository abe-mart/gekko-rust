"""Magnetic levitation of a steel ball: open-loop unstable and fast, with a force that goes with the
square of current over gap. Only the gap is measured.
"""

import numpy as np
from gekko import GEKKO


def model():
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 0.2, 21)  # s

    volt = m.MV(value=9.904, lb=0, ub=24, name="volt")
    volt.STATUS = 1
    volt.FSTATUS = 0
    volt.DCOST = 0.001

    gap = m.CV(value=10.0, lb=4, ub=16, name="gap")  # mm
    speed = m.Var(value=0.0, name="speed")  # m/s, away from the magnet
    amp = m.Var(value=0.9904, name="amp")
    gap.STATUS = 1
    gap.FSTATUS = 1
    gap.SP = 10
    gap.WSP = 1
    gap.TR_INIT = 2
    gap.TAU = 0.05

    # 0.05 kg; the force constant holds the ball at 10 mm with 0.99 A.
    m.Equation(gap.dt() == 1000 * speed)
    m.Equation(speed.dt() == 9.81 - 1000 * (amp / gap) ** 2)
    m.Equation(0.02 * amp.dt() == volt / 10 - amp)

    m.options.IMODE = 6
    m.options.CV_TYPE = 2
    m.options.NODES = 2
    return m
