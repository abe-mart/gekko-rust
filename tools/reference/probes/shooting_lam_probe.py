import json, sys, os
import numpy as np
from gekko import GEKKO
T = np.linspace(0, 1, 6)
out = {}
def mv_fix(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0); m.Equation(x.dt() == -x + u)
    m.fix(u, pos=3, val=0.0)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
def plain(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0); m.Equation(x.dt() == -x + u)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
for name, f in (("mv_fix", mv_fix), ("plain", plain)):
    for im in (6, 9):
        m = GEKKO(remote=False); f(m)
        m.options.IMODE = im; m.options.NODES = 2; m.options.SOLVER = 3; m.options.DIAGLEVEL = 2
        m.solve(disp=False)
        import re; lam = [float(re.sub(r"(\d)([+-]\d{3})$", r"\1e\2", v)) for v in open(os.path.join(m._path, "apm_lam.txt")).read().split()]
        eqn = open(os.path.join(m._path, "apm_eqn.txt")).read().split("\n")[:40] if os.path.exists(os.path.join(m._path, "apm_eqn.txt")) else []
        out[f"{name}_{im}"] = {"lam": lam, "obj": m.options.OBJFCNVAL, "eqn_head": eqn[:12]}
        print(name, im, np.round(lam, 5).tolist())
json.dump(out, open(sys.argv[1], "w"), indent=1)
