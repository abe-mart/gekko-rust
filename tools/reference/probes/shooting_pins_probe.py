"""APMonitor (GEKKO 1.3.3, remote=False): pins, position connections and periodic in IMODE 4-9."""
import json, sys, os, glob, traceback
import numpy as np
from gekko import GEKKO

out = {}

def run(name, build, imode, nodes=2, diag=0):
    m = GEKKO(remote=False)
    try:
        vals = build(m)
        m.options.IMODE = imode
        m.options.NODES = nodes
        m.options.SOLVER = 3
        if diag:
            m.options.DIAGLEVEL = diag
        m.solve(disp=False)
        r = {k: (list(np.round(v.value, 8)) if hasattr(v, "value") else v) for k, v in vals.items()}
        r.update(obj=m.options.OBJFCNVAL, iters=m.options.ITERATIONS, status=m.options.APPSTATUS)
        files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(m._path, "*")))
        r["files"] = files
        lam = os.path.join(m._path, "apm_lam.txt")
        if os.path.exists(lam):
            r["apm_lam_head"] = open(lam).read().split("\n")[:60]
    except Exception as e:
        r = {"error": str(e).strip().split("\n")[-6:]}
    out[f"{name}_i{imode}_n{nodes}" + ("_d%d" % diag if diag else "")] = r
    print(name, imode, nodes, json.dumps(r)[:600])

T = np.linspace(0, 1, 6)

def bvp(m):
    m.time = T
    x = m.Var(1.0)
    y = m.Var(0.0)
    m.Equation(x.dt() == -x)
    m.Equation(y == x**2)
    m.free_initial(x)
    m.fix_final(x, 1.0)
    return {"x": x, "y": y}

def overdet(m):
    m.time = T
    x = m.Var(1.0)
    m.Equation(x.dt() == -x)
    m.fix_final(x, 1.0)
    return {"x": x}

def mid_alg(m):
    m.time = T
    x = m.Var(1.0)
    y = m.Var(0.0)
    m.Equation(x.dt() == -x)
    m.Equation(y == x**2)
    m.free_initial(x)
    m.fix(y, pos=2, val=0.25)
    return {"x": x, "y": y}

def term_ctl(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0)
    m.Equation(x.dt() == -x + u)
    m.fix_final(x, 1.0)
    m.Minimize(u**2)
    return {"u": u, "x": x}

def periodic_ctl(m):
    m.time = np.linspace(0, 2, 11)
    u = m.MV(0, lb=-2, ub=2); u.STATUS = 1
    x = m.Var(0.5)
    m.periodic(x)
    s = m.Param(np.sin(np.pi * m.time))
    m.Equation(x.dt() == -x + u + s)
    m.Minimize((x - 1) ** 2 + 0.1 * u**2)
    return {"u": u, "x": x}

def periodic_free0(m):
    m.time = np.linspace(0, 2, 11)
    u = m.MV(0, lb=-2, ub=2); u.STATUS = 1
    x = m.Var(0.5)
    m.free_initial(x)
    m.periodic(x)
    s = m.Param(np.sin(np.pi * m.time))
    m.Equation(x.dt() == -x + u + s)
    m.Minimize((x - 1) ** 2 + 0.1 * u**2)
    return {"u": u, "x": x}

def fv_tie_final(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    f = m.FV(0); f.STATUS = 0
    x = m.Var(0.0)
    m.Equation(x.dt() == -x + u)
    m.Connection(f, x, pos2='end')
    m.Minimize(u**2 + (f - 0.8) ** 2 * 100)
    return {"u": u, "x": x, "f": f}

def state_tie(m):
    # x(t_5) = x(t_2): connection between two points of the same state
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0)
    m.Equation(x.dt() == -x + u)
    m.Connection(x, x, pos1=5, pos2=2)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    return {"u": u, "x": x}

def mv_fix(m):
    m.time = T
    u = m.MV(0, lb=-10, ub=10); u.STATUS = 1
    x = m.Var(0.0)
    m.Equation(x.dt() == -x + u)
    m.fix(u, pos=3, val=0.0)
    m.Minimize((x - 1) ** 2 + 0.01 * u**2)
    return {"u": u, "x": x}

def est_x0(m):
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5); k.STATUS = 1
    x = m.CV(1.0); x.FSTATUS = 1
    m.free_initial(x)
    meas = 3.0 * np.exp(-1.3 * m.time)
    m.Equation(x.dt() == -k * x)
    m.options.EV_TYPE = 2
    x.value = meas
    return {"k": k, "x": x}

def est_fixmid(m):
    m.time = np.linspace(0, 2, 11)
    k = m.FV(0.5, lb=0.1, ub=5); k.STATUS = 1
    x = m.CV(1.0); x.FSTATUS = 1
    meas = np.exp(-1.3 * m.time)
    m.Equation(x.dt() == -k * x)
    m.fix(x, pos=10, val=0.1)
    m.options.EV_TYPE = 2
    x.value = meas
    return {"k": k, "x": x}

for name, f, pairs in [
    ("bvp", bvp, (4, 7)), ("overdet", overdet, (4, 7)), ("mid_alg", mid_alg, (4, 7)),
    ("term_ctl", term_ctl, (6, 9)), ("periodic_ctl", periodic_ctl, (6, 9)),
    ("periodic_free0", periodic_free0, (6, 9)),
    ("fv_tie_final", fv_tie_final, (6, 9)), ("state_tie", state_tie, (6, 9)),
    ("mv_fix", mv_fix, (6, 9)), ("est_x0", est_x0, (5, 8)), ("est_fixmid", est_fixmid, (5, 8)),
]:
    for im in pairs:
        for nodes in (2, 3):
            run(name, f, im, nodes)

run("term_ctl", term_ctl, 6, 2, diag=2)
run("term_ctl", term_ctl, 9, 2, diag=2)
json.dump(out, open(sys.argv[1], "w"), indent=1)
