"""Reference-environment probe for CV set points in IMODE 1/3 and their defaults (never in CI).

Run with the APMonitor reference venv: ``python cv_default_band_probe.py`` (APMonitor) or
``python cv_default_band_probe.py rust``; the cases are those of
``tests/python/test_option_coverage.py``. Findings (APMonitor 1.0.3, 2026-12-12; contracts A-45):

* IMODE 1: a CV is a plain variable; IMODE 3: a CV with STATUS=1 adds WSP·(y − SP)²
  (CV_TYPE = 2) or WSPHI·max(0, y − SPHI) + WSPLO·max(0, SPLO − y) (CV_TYPE = 1), and COST·y.
* The default SP, SPHI and SPLO are not tuning_params.rst's 0 and ±1e20 but the value the model
  file declares for the CV: its scalar VALUE, or 1 (APMonitor's default) when VALUE is an array,
  which GEKKO does not declare. Explicit ±1e20 bounds make APMonitor fail instead.
* CV_TYPE = 1 uses [SPLO, SPHI] only when both are set; with one unset the first solve collapses
  the band to the default, later solves use the set one with the default on the other side.
* The default is kept from the first solve on repeated solves.
"""

import sys
import warnings

from gekko import GEKKO

warnings.simplefilter("ignore")
rust = len(sys.argv) > 1
if rust:
    import gekko_rust

    gekko_rust.install_extension()


def go(m):
    if rust:
        m.options.SOLVER_EXTENSION = "RUST"
    try:
        m.solve(disp=False)
        return round(m.options.OBJFCNVAL, 4) + 0.0
    except Exception as e:
        return "ERR " + str(e).strip()[:40]


def steady(target, value=0.0, cv_type=2, imode=3, status=1, **options):
    m = GEKKO(remote=False)
    m.options.IMODE = imode
    m.options.CV_TYPE = cv_type
    y = m.CV(value)
    y.STATUS = status
    for k, v in options.items():
        setattr(y, k, v)
    m.Equation(y == target)
    return go(m)


def band(profile, value=0, cv_type=1, solves=1, **options):
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    m.options.IMODE = 6
    m.options.CV_TYPE = cv_type
    p = m.Param(profile)
    y = m.CV(value)
    y.STATUS = 1
    for k, v in options.items():
        setattr(y, k, v)
    m.Equation(y == p)
    out = [go(m) for _ in range(solves)]
    return out if solves > 1 else out[0]


STEADY = [
    {},
    {"SP": 5},
    {"value": 7},
    {"SP": 5, "WSP": 3},
    {"SP": 5, "COST": 2},
    {"SP": 5, "status": 0},
    {"SP": 5, "imode": 1},
    {"cv_type": 1},
    {"cv_type": 1, "value": 7},
    {"cv_type": 1, "SPHI": 5, "SPLO": 4},
    {"cv_type": 1, "SPHI": 2, "SPLO": 1, "WSPHI": 3},
    {"cv_type": 1, "SPHI": 5},
    {"cv_type": 1, "SPLO": 4},
    {"cv_type": 1, "SP": 5},
    {"cv_type": 1, "SPHI": 5, "SPLO": 4, "COST": 2},
    {"cv_type": 1, "SPHI": 5, "SPLO": 4, "WSPLO": 7},
]
DYNAMIC = [
    {},
    {"value": 5},
    {"value": [5, 0, 0]},
    {"SPHI": 10},
    {"SPLO": 0.5},
    {"SP": 3},
    {"SPHI": 10, "SPLO": -10},
    {"SPHI": 1.5, "SPLO": 0.5},
    {"SPHI": 5, "SPLO": 6},
    {"WSPHI": 5},
    {"cv_type": 2},
    {"cv_type": 2, "value": 5},
    {"cv_type": 2, "value": [5, 5, 5]},
]
CYCLES = [(10, {}), (10, {"cv_type": 2}), (0, {"SPHI": 8}), (10, {"SPHI": 8})]

for o in STEADY:
    print("steady", o, [steady(t, **o) for t in (3, -3)])
for o in DYNAMIC:
    print("imode6", o, [band(p, **o) for p in ([0, 1, 2], [0, -1, -2], [5, 6, 7])])
for level, o in CYCLES:
    print("cycles", level, o, band([level] * 3, value=5, solves=5, **o))
