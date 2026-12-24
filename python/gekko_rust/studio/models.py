"""Reads a Python file with a GEKKO model and makes its controllers.

The file runs in a process of its own (``python -m gekko_rust.studio.models``), so that whatever it
prints, breaks or never finishes does not take the studio along. Either it defines ``model()``, which
returns the model, or it is an ordinary script: then the model is the one it calls ``solve`` on.
Nothing is solved.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import re
import subprocess
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

METHODS = {"rti": "rti_nmpc", "linear": "linear"}
TIMEOUT = 600  # s


class ModelFileError(Exception):
    """The file has no model the studio can use. The message is for the user."""


# In the process of its own


class _Solved(BaseException):
    """Raised in place of solving. Not an Exception, so that scripts do not catch it."""


def load(path):
    """The GEKKO model of a file."""
    from gekko import GEKKO

    caught = []

    def solve(self, *_, **__):
        caught.append(self)
        raise _Solved

    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))  # for the modules it imports
    spec = importlib.util.spec_from_file_location("studio_model", path)
    module = importlib.util.module_from_spec(spec)
    original, GEKKO.solve = GEKKO.solve, solve
    try:
        spec.loader.exec_module(module)
        m = module.model() if callable(getattr(module, "model", None)) else None
    except _Solved:
        m = caught[-1]
    finally:
        GEKKO.solve = original
    if m is None:
        m = next((v for v in vars(module).values() if isinstance(v, GEKKO)), None)
    if not isinstance(m, GEKKO):
        raise ModelFileError(
            "No GEKKO model found. Define model(), which returns it, or call m.solve() in the script."
        )
    return m


def set_steps(m, time, steps):
    """Give the model the first ``steps`` steps of ``time``, continued with its last step."""
    import numpy as np

    more = time[-1] + (time[-1] - time[-2]) * np.arange(1, steps + 1)
    m.time = np.concatenate([time, more])[: steps + 1]


def way(outputs):
    """The set points to prepare a controller for: the one at the start, all highest, all lowest."""
    return [[o[k] for o in outputs] for k in ("sp", "sp_max", "sp_min")]


def _constant(text, name):
    value = re.search(rf"const {name}: [^=]*= \[(.*?)\];", text, re.S)[1]
    if '"' in value:
        return re.findall(r'"([^"]*)"', value)
    words = {"f32::NEG_INFINITY": -math.inf, "f32::INFINITY": math.inf}
    return [words.get(v, None) if v in words else float(v) for v in re.split(r"[,\s]+", value) if v]


def _size(text, name):
    return int(re.search(rf"pub const {name}: usize = (\d+);", text)[1])


def describe(path):
    """The model as the page wants it: an entry like those of ``web/models/catalog.json``."""
    import numpy as np

    import gekko_rust

    m = load(path)
    if m.options.IMODE != 6:
        raise ModelFileError(
            f"This model has IMODE = {m.options.IMODE}. A controller needs IMODE = 6."
        )
    # The generator's defaults differ from GEKKO's; both are needed, and neither changes the model.
    text = gekko_rust.generate_controller(m, "uno_r4")
    states, inputs = _constant(text, "STATES"), _constant(text, "INPUTS")
    outputs = _constant(text, "OUTPUTS")[: _size(text, "NY")]
    if not outputs:
        raise ModelFileError(
            "The model has no controlled variable (m.CV with STATUS = 1). The studio needs one for "
            "each sensor."
        )
    x0, sp = _constant(text, "X0"), _constant(text, "SP")
    lows, highs = _constant(text, "U_MIN"), _constant(text, "U_MAX")
    if not all(map(math.isfinite, lows + highs)):
        raise ModelFileError("Every m.MV needs a lower and an upper limit (lb, ub).")
    cvs = {v.name: v for v in m._variables if type(v).__name__ == "GK_CV"}

    def limit(name, which):
        value = getattr(cvs.get(name), which, None)
        return float(value) if value is not None and abs(float(value)) < 1e19 else None

    signals = []
    for i, name in enumerate(outputs):
        start = x0[states.index(name)] if name in states else sp[i]
        low, high = limit(name, "LOWER"), limit(name, "UPPER")
        signals.append(
            {
                "id": name,
                "name": name,
                "unit": "",
                "sp": sp[i],
                "sp_min": min(start, sp[i]) if low is None else low,
                "sp_max": max(start, sp[i]) if high is None else high,
                "trip": high,  # None: the user has to say
            }
        )
    time = np.asarray(m.time, float)
    steps = len(time) - 1
    return {
        "interval": float(time[1] - time[0]),
        "steps": sorted({max(2, round(steps * f)) for f in (0.5, 0.75, 1, 1.5)}),
        "default_steps": steps,
        "start": [s if s in outputs else x for s, x in zip(states, x0)],
        "inputs": [
            {
                "id": name,
                "name": name,
                "unit": "",
                "min": low,
                "max": high,
                "off": 0.0 if low <= 0 <= high else low,
            }
            for name, low, high in zip(inputs, lows, highs)
        ],
        "outputs": signals,
    }


SIZES = {"float": 4, "int32_t": 4, "int16_t": 2, "uint16_t": 2, "uint8_t": 1, "int8_t": 1}


def difference(header, method):
    """How far the controller's moves are from the full nonlinear controller's in the generator's
    simulated run through the set points: % of the inputs' range, on average."""
    if method == "rti":
        return float(re.search(r"differ from full NMPC by ([\d.]+) %", header)[1])
    points = re.search(r"#define LMPC_POINTS (\d+)\n", header)[1]
    line = rf"\* {points} operating point\(s\):.*; ([\d.]+) % on average in closed loop"
    found = re.search(line, header)
    return float(found[1]) if found else None


def estimate(header, method):
    """What a sketch with this controller needs on an Uno R3, and the controller alone on an R4.

    The tables are counted exactly. Code, stack and time are fits to ``web/measurements.json``; the
    test compares them. The time is the longest of a run that starts far from its set points, without
    the first cycle. That one, or one with many active limits, can take several times as long.
    """
    d = {k: int(v) for k, v in re.findall(r"#define LMPC_(\w+) (\d+)\n", header)}
    tables = 0
    declaration = r"static const (\w+) \w+((?:\[\w+\])+) PROGMEM"
    for kind, dims in re.findall(declaration, header):
        n = SIZES[kind]
        for v in re.findall(r"\[(\w+)\]", dims):
            n *= int(v) if v.isdigit() else d[v[len("LMPC_") :]]
        tables += n
    nx, own = d["NX"], int(re.search(r"RAM: (\d+) bytes", header)[1])
    if method == "rti":
        # One expf is in every header, for soft limits.
        functions = len(re.findall(r"\b(?:exp|log|pow|tanh)f\(", header)) > 1
        code, arm = 12600 + 1650 * nx, 2800 + 540 * nx
        stack = 150 + 22.5 * nx * nx + (130 if functions else 0)
        ms = (2 + 0.65 * nx * nx) * d["N"] * d["ITERATIONS"] ** 0.7  # rarely all of them
    else:
        code, arm = 10650 + 400 * nx, 1650 + 150 * nx
        stack, ms = 145 + 2 * nx * nx, 0.8 * d["M"]
    ram = own + 245 + 16 * d["NY"]
    avr = {
        "flash": code + tables,
        "ram": ram,
        "free": round(2048 - ram - stack),
        "ms": round(ms, 1),
    }
    return {"avr": avr, "arm": {"flash": arm + tables, "ram": own}, "estimated": True}


def estimate_full(text):
    """The R4's full nonlinear controller (sizes: docs/numerical/micro-mpc.md, r4-limits sweep)."""
    nx, nu, ny, nc, n = (_size(text, k) for k in ("NX", "NU", "NY", "NC", "N"))
    ram = 4 * n * (2 * nx + 4 * nu + nu * nx + nu * nu + ny + nc) + 60
    stack = 350 + 100 * nx * nx if nx <= 4 else 1950 + 55 * (nx * nx - 16)
    return {"arm": {"flash": 44000 + 6500 * nx, "ram": ram, "stack": stack}, "estimated": True}


def make(path, out, steps=None, methods=("nmpc", "rti", "linear"), set_points=None):
    """Write controllers to the folder ``out``; return what each needs, by "steps/method".

    ``set_points`` is what ``way`` gives; without it, only the model's own set points count."""
    import numpy as np

    import gekko_rust

    m = load(path)
    time = np.asarray(m.time, float)
    result = {}
    for n in steps:
        set_steps(m, time, n)
        for method in methods:
            try:
                if method == "nmpc":
                    entry = estimate_full(gekko_rust.generate_controller(m, "uno_r4"))
                else:
                    text = gekko_rust.generate_controller(
                        m, "uno_r3", method=METHODS[method], set_points=set_points
                    )
                    file = Path(out) / f"{n}-{method}.h"
                    file.write_text(text, encoding="utf-8")
                    entry = {
                        **estimate(text, method),
                        "difference": difference(text, method),
                        "file": file.name,
                    }
            except gekko_rust.ModelError as e:
                entry = {"refused": str(e)}
            result[f"{n}/{method}"] = entry
    return result


def _main():
    job = json.load(sys.stdin)
    printed = io.StringIO()
    try:
        with redirect_stdout(printed):
            answer = {"describe": describe, "make": make}[job.pop("do")](**job)
        answer = {"answer": answer}
    except ModelFileError as e:
        answer = {"error": str(e)}
    except Exception as e:  # anything the user's file does
        here = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == job["path"]]
        where = f"Line {here[-1].lineno}: " if here else ""
        if isinstance(e, SyntaxError) and e.filename == job["path"]:
            where = f"Line {e.lineno}: "
        name = "" if type(e).__module__.startswith("gekko_rust") else f"{type(e).__name__}: "
        answer = {"error": f"{where}{name}{e}"}
    json.dump(answer, sys.stdout)


# In the studio's process


def run(do, path, **job):
    """``describe`` or ``make`` in a process of its own."""
    text = json.dumps({"do": do, "path": str(Path(path).resolve()), **job})
    cmd = [sys.executable, "-m", "gekko_rust.studio.models"]
    try:
        r = subprocess.run(
            cmd,
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise ModelFileError(f"The model file was not done after {TIMEOUT} s.") from None
    try:
        answer = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise ModelFileError(f"The model file ended Python. {r.stderr[-500:]}") from None
    if "error" in answer:
        raise ModelFileError(answer["error"])
    return answer["answer"]


if __name__ == "__main__":
    _main()
