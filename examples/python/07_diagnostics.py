"""Find unsupported features before solving, and inspect a failed solve."""

from gekko import GEKKO, chemical

import gekko_rust

gekko_rust.install_extension()

# 1. An unsupported feature is reported before any solve.
m = GEKKO(remote=False)
chemical.Properties(m).compound("water")
x = m.Var(value=1)
m.Equation(x**2 == 2)
for d in gekko_rust.check(m, "solve"):
    print("check:", d["text"], "| feature:", d["feature"])

# 2. A model with no real solution: the solve fails and says why.
m = GEKKO(remote=False)
z = m.Var(value=1)
m.Equation(z**2 == -1)
m.options.SOLVER_EXTENSION = "RUST"
m.options.MAX_ITER = 50
try:
    m.solve(disp=False)
except gekko_rust.SolveError as e:
    print("SolveError:", e)
    print("APPSTATUS =", m.options.APPSTATUS, "| status =", e.result.status)
