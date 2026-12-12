# Reference-environment probe (APMonitor local, ADR-0011): m.bspline(..., data=True), contracts
# A-40. Run with python -I in the reference venv; never part of CI.
#
# Findings (local APMonitor 1.0.3, 2026-12-11): where APMonitor runs it returns the
# least-squares polynomial patch (no interior knots) whatever sf is, so it equals scipy's
# RectBivariateSpline(s=sf) only when that fit needs no interior knots; it crashes (apm.exe
# access violation) on many inputs (10 x 10 grids, kx = ky = 1 or 2, sf = 1000).
import json
import pathlib
import sys

import numpy as np
from gekko import GEKKO

rng = np.random.default_rng(1)
xd = np.linspace(0, 2, 11)
yd = np.linspace(-1, 1, 9)
X, Y = np.meshgrid(xd, yd, indexing="ij")
cases = {
    "smooth": (np.sin(X) * np.cos(2 * Y), None, 3, 3),
    "noisy": (np.sin(X) * np.cos(2 * Y) + 0.1 * rng.standard_normal(X.shape), None, 3, 3),
    "interp": (np.sin(X) * np.cos(2 * Y) + 0.1 * rng.standard_normal(X.shape), 0.0, 3, 3),
    "s05": (np.sin(X) * np.cos(2 * Y) + 0.1 * rng.standard_normal(X.shape), 0.5, 3, 3),
    "k1": (np.sin(X) * np.cos(2 * Y), 0.01, 1, 1),
    "k2k3": (np.asarray(X**2 + Y**3), None, 2, 3),
}
xs = np.r_[rng.uniform(0, 2, 12), [0, 2, 1.0]]
ys = np.r_[rng.uniform(-1, 1, 12), [-1, 1, 0.0]]
out = {"xd": xd.tolist(), "yd": yd.tolist(), "xs": xs.tolist(), "ys": ys.tolist(), "cases": {}}
for name, (Z, sf, kx, ky) in cases.items():
    m = GEKKO(remote=False)
    m.options.IMODE = 2
    x = m.Param(xs)
    y = m.Param(ys)
    z = m.Var()
    m.bspline(x, y, z, xd, yd, Z, data=True, kx=kx, ky=ky, sf=sf)
    try:
        m.solve(disp=False)
    except Exception as e:  # APMonitor crashes on some inputs ("k1")
        print(name, "APMonitor failed:", e)
        continue
    out["cases"][name] = {"Z": Z.tolist(), "sf": sf, "kx": kx, "ky": ky, "z": list(z.value)}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out))
