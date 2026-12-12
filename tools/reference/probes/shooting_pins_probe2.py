import json, sys, os, glob, io, contextlib
import numpy as np
from gekko import GEKKO
out = {}
T = np.linspace(0, 1, 6)

def run(name, build, imode, nodes=2, diag=0):
    m = GEKKO(remote=False)
    vals = build(m)
    m.options.IMODE = imode; m.options.NODES = nodes; m.options.SOLVER = 3
    if diag: m.options.DIAGLEVEL = diag
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            m.solve(disp=True)
        r = {k: list(np.round(v.value, 8)) for k, v in vals.items()}
        r.update(obj=m.options.OBJFCNVAL, iters=m.options.ITERATIONS)
    except Exception as e:
        r = {"error": str(e).strip().split("\n")[-3:]}
    txt = buf.getvalue()
    r["log"] = [l for l in txt.split("\n") if any(s in l for s in ("Degrees of freedom", "Number of state", "Variables", "Intermediates", "Equations", "Connections", "EXIT", "Iterations", "Successful", "Objective", "Number of total"))][:20]
    lam = os.path.join(m._path, "apm_lam.txt")
    r["has_lam"] = os.path.exists(lam)
    if r["has_lam"]:
        r["lam_lines"] = len(open(lam).read().split())
    out[f"{name}_i{imode}_n{nodes}"] = r
    print(name, imode, nodes, json.dumps(r)[:900])

def bvp(m):
    m.time = T; x = m.Var(1.0); m.Equation(x.dt() == -x)
    m.free_initial(x); m.fix_final(x, 1.0); return {"x": x}

def bvp_noval(m):
    # only free_initial: DOF +1?
    m.time = T; x = m.Var(1.0); m.Equation(x.dt() == -x)
    m.free_initial(x); return {"x": x}

def mid_state(m):
    m.time = T; x = m.Var(1.0); m.Equation(x.dt() == -x)
    m.free_initial(x); m.fix(x, pos=2, val=0.5); return {"x": x}

def mv_fix(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0); m.Equation(x.dt() == -x + u)
    m.fix(u, pos=3, val=0.0)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2); return {"u": u, "x": x}

def fv_tie(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    f = m.FV(0, lb=-5, ub=5); f.STATUS = 1
    x = m.Var(0.0); m.Equation(x.dt() == -x + u)
    m.Connection(f, x, pos2='end')
    m.Minimize(0.01*u**2 + (f - 0.8) ** 2); return {"u": u, "x": x, "f": f}

def est_x0(m):
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5); k.STATUS = 1
    x = m.CV(1.0); x.FSTATUS = 1
    m.free_initial(x)
    m.Equation(x.dt() == -k * x)
    m.options.EV_TYPE = 2
    x.value = 3.0 * np.exp(-1.3 * m.time)
    x.value[0] = 1.0  # not the measurement: initial guess only
    return {"k": k, "x": x}

def term_mv(m):
    # terminal pin on the MV itself (linear in decisions)
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0); m.Equation(x.dt() == -x + u)
    m.fix_final(u, 0.5)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2); return {"u": u, "x": x}

def periodic_sim(m):
    m.time = T; x = m.Var(1.0); m.Equation(x.dt() == -x); m.periodic(x); return {"x": x}

for name, f, ims in [("bvp", bvp, (4, 7)), ("bvp_noval", bvp_noval, (4, 7)), ("mid_state", mid_state, (4, 7)),
                     ("mv_fix", mv_fix, (6, 9)), ("fv_tie", fv_tie, (6, 9)), ("est_x0", est_x0, (5, 8)),
                     ("term_mv", term_mv, (6, 9)), ("periodic_sim", periodic_sim, (4, 7))]:
    for im in ims:
        run(name, f, im, 2, diag=2 if name == "mv_fix" else 0)
json.dump(out, open(sys.argv[1], "w"), indent=1)
