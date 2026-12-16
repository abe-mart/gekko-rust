"""Mixed-integer optimization: integer variables are solved by branch and bound."""

from gekko import GEKKO

import gekko_rust

gekko_rust.install_extension()

m = GEKKO(remote=False)
x = m.Var(value=1, lb=0, ub=10, integer=True)
y = m.Var(value=1, lb=0, ub=10, integer=True)
m.Equation(2 * x + 3 * y <= 17)
m.Equation(x - y >= -2)
m.Maximize(3 * x + 4 * y)

m.options.SOLVER_EXTENSION = "RUST"
m.solve(disp=False)

print(f"x = {x.value[0]:.0f}, y = {y.value[0]:.0f}, objective = {-m.options.OBJFCNVAL:.0f}")
print("search:", m._rust_result.minlp)
