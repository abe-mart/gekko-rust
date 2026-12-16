"""Sequential simulation (IMODE 7) with a choice of integrator."""

import numpy as np
from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

for integrator in ("radau", "lobatto"):
    m = GEKKO(remote=False)
    m.time = np.linspace(0, 5, 11)
    k = m.Param(value=0.7)
    y = m.Var(value=1.0)
    m.Equation(y.dt() == -k * y)
    m.options.IMODE = 7
    m.options.SOLVER_EXTENSION = "RUST"
    m.solver_options = [f"integrator {integrator}"]
    m.solve(disp=False)
    err = abs(y.value[-1] - np.exp(-0.7 * 5))
    print(f"{integrator:8s} y(5) = {y.value[-1]:.8f}  error vs exp(-kt) = {err:.1e}")
    print("         ", m._rust_result.integrator)
