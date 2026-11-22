"""Small IMODE 1/3 models from the test suite, as a GEKKO script for the reference run (P2-R).

Run only through ``tools/reference/run_reference.py``. Each model is solved twice, with APOPT
(``SOLVER = 1``) and IPOPT (``SOLVER = 3``), and named ``<model>_s<SOLVER>`` so the fixture can
be matched by name. The models mirror ``tests/python/test_solve.py`` and
``crates/gekko-rs-solvers/tests/known_optima.rs`` (Hock and Schittkowski 1981 for the HS
problems).
"""

from gekko import GEKKO


def hs071(m):
    x = [m.Var(v, lb=1, ub=5) for v in (1, 5, 5, 1)]
    m.Equation(x[0] * x[1] * x[2] * x[3] >= 25)
    m.Equation(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 == 40)
    m.Minimize(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])


def hs006(m):
    x1, x2 = m.Var(-1.2), m.Var(1)
    m.Equation(10 * (x2 - x1**2) == 0)
    m.Minimize((1 - x1) ** 2)


def hs021(m):
    x1, x2 = m.Var(-1, lb=2, ub=50), m.Var(-1, lb=-50, ub=50)
    m.Equation(10 * x1 - x2 >= 10)
    m.Minimize(0.01 * x1**2 + x2**2 - 100)


def hs035(m):
    x1, x2, x3 = (m.Var(0.5, lb=0) for _ in range(3))
    m.Equation(x1 + x2 + 2 * x3 <= 3)
    m.Minimize(
        9 - 8 * x1 - 6 * x2 - 4 * x3 + 2 * x1**2 + 2 * x2**2 + x3**2 + 2 * x1 * x2 + 2 * x1 * x3
    )


def rosenbrock(m):
    x, y = m.Var(-1.2), m.Var(1)
    m.Minimize(100 * (y - x**2) ** 2 + (1 - x) ** 2)


def square_newton(m):
    a, b = m.Var(1), m.Var(4)
    m.Equations([a + b == 5, a * b == 6])
    m.options.IMODE = 1


def square_singular_start(m):
    x, y = m.Var(-0.5), m.Var(0)
    m.Equations([x**2 + y == 7, x - y == -1])
    m.options.IMODE = 1


def maximize_fixed(m):
    x, y = m.Var(0), m.Var(5, lb=5, ub=5)
    m.Maximize(-((x - 1) ** 2) - (y - 2) ** 2)


def transcendental_param(m):
    p = m.Param(3.0)
    x, y = m.Var(0.5), m.Var(2.5, lb=1, ub=4)
    e = m.Intermediate(m.exp(x))
    m.Minimize((e - p) ** 2 + 0.1 * m.sin(y) ** 2)


def fv_status1_imode3(m):
    a = m.FV(1.0, lb=0, ub=10)
    a.STATUS = 1
    m.Minimize((a**2 - 4) ** 2 + (a - 1.5) ** 2)


def fv_status0_imode3(m):
    a = m.FV(2.0)
    a.STATUS = 0
    y = m.Var(0)
    m.Equation(y == 3 * a)
    m.options.IMODE = 3


def infeasible(m):
    x = m.Var(0)
    m.Equations([x >= 2, x <= 1])


MODELS = [
    hs071,
    hs006,
    hs021,
    hs035,
    rosenbrock,
    square_newton,
    square_singular_start,
    maximize_fixed,
    transcendental_param,
    fv_status1_imode3,
    fv_status0_imode3,
    infeasible,
]

for build in MODELS:
    for solver in (1, 3):
        m = GEKKO(name=f"{build.__name__}_s{solver}")
        build(m)
        m.options.SOLVER = solver
        try:
            m.solve(disp=False)
        except Exception:  # noqa: BLE001 - failures are recorded by the harness
            pass
