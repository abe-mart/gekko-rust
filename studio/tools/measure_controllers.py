"""Measure every controller of the catalog and write ``measurements.json`` and ``controllers/``.

    python studio/tools/measure_controllers.py            # about four minutes on four cores
    python studio/tools/measure_controllers.py motor_speed   # only this model; the rest stays

Uno R3: the generated sketch with the default wiring, built with the Arduino core and run in closed
loop on simavr. Flash, memory and time are those of the whole sketch. Uno R4: the full nonlinear
controller alone, on QEMU, which counts instructions; and the size of the R3's controllers compiled
for its processor. Nothing here comes from a real board.
"""

import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from bench import (
    CATALOG,
    ROOT,
    WEB,
    Bench,
    compile_sketch,
    gekko_model,
    generate_sketch,
)
from bench import header as generate_header

import gekko_rust
from gekko_rust.studio import models

sys.path.insert(0, str(ROOT / "embedded"))
import build_controller  # noqa: E402

ARM = ["arm-none-eabi-gcc", "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16"]


def size(tool, path):
    out = subprocess.run([tool, str(path)], capture_output=True, text=True, check=True).stdout
    return [int(v) for v in out.splitlines()[1].split()[:3]]


def small(name, steps, method):
    """One of the R3's controllers, or why it cannot be generated."""
    try:
        text = generate_header(name, steps, method)
    except gekko_rust.ModelError as e:
        return {"refused": str(e)}
    file = f"controllers/{name}-{steps}-{method}.h.txt"
    (WEB / file).write_text(text, encoding="utf-8")
    out = {"header": file, "difference": models.difference(text, method)}
    try:
        with Bench(name, steps, method) as b:
            fast = b.model["interval_s"] < 1
            b.run(50 if fast else 1)
            b.step("g")
            b.run(b.cycles)
            rows = b.rows()
            ny = len(b.model["outputs"])
            sp, y = rows[:, 1 : 1 + ny], rows[:, 1 + ny : 1 + 2 * ny]
            out["avr"] = {
                "flash": b.flash,
                "ram": b.static_ram,
                "free": b.free_ram(),
                "ms_first": int(rows[0, -1]),
                "ms_max": int(rows[1:, -1].max()),
                "ms_median": float(np.median(rows[1:, -1])),
                "cycles": len(rows),
                "final_error": round(float(np.abs(sp - y)[-5:].max()), 2),
                "stopped": [s for s in b.log if s.startswith("# outputs off")],
            }
    except subprocess.CalledProcessError:
        out["avr"] = {"too_large_to_link": True}
    with tempfile.TemporaryDirectory() as tmp:
        c, o = Path(tmp) / "c.c", Path(tmp) / "c.o"
        c.write_text(
            f'#include "{WEB / file}"\nlmpc_t mpc;\nvoid i(void) {{ lmpc_init(&mpc); }}\n'
            "void r(const float *x, const float *u) { lmpc_reset(&mpc, x, u); }\n"
            "int s(const float *a, const float *y, float *u) { return lmpc_step(&mpc, a, y, u); }\n"
        )
        subprocess.run([*ARM, "-Os", "-w", "-ffunction-sections", "-c", c, "-o", o], check=True)
        text_size, data, bss = size("arm-none-eabi-size", o)
        out["arm"] = {"flash": text_size + data, "ram": data + bss}
    return out


def full(name, steps):
    """The R4's full nonlinear controller: 25 cycles with an exact model."""
    m = gekko_model(name, steps)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f"{name}_{steps}.rs"
        source.write_text(gekko_rust.generate_controller(m, "uno_r4"), encoding="utf-8")
        text = source.read_text(encoding="utf-8")
        states = re.findall(r'"(\w+)"', re.search(r"pub const STATES.*= \[(.*?)\]", text)[1])
        sp = [o["sp"] for o in CATALOG[name]["outputs"]]
        at = [states.index(o["id"]) for o in CATALOG[name]["outputs"]]
        with build_controller.Board(source, emulated=True) as b:
            flash = sum(size("llvm-size", b.program)[:2])
            first = b.solve(sp)
            later = []
            for _ in range(26):
                x = b.state()
                later.append(b.step(sp, [x[i] for i in at]))
            ram, stack, _ = b.memory()
    return {
        "arm": {
            "flash": flash,
            "ram": ram,
            "stack": stack,
            "instructions_first": first.instructions,
            "instructions_max": max(r.instructions for r in later),
            "statuses": sorted({r.status for r in [first, *later]}),
        }
    }


def device_costs():
    """Flash and static RAM that a sensor or actuator type adds to a sketch, over the default ones."""
    base = dict(CATALOG["single_heater"])
    text = generate_header("single_heater", 10, "linear")

    def build(devices):
        with tempfile.TemporaryDirectory() as tmp:
            _, flash, ram = compile_sketch(
                tmp, generate_sketch(base["id"], vref=base["vref"], devices=devices), text
            )
        return flash, ram

    sensor, actuator = ({**w, "id": w["signal"]} for w in base["wiring"])
    f0, r0 = build([sensor, actuator])
    out = {}
    for path in sorted((WEB / "devices").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        free = {"analog": ["A0"], "pwm": ["D3"], "digital": ["D7", "D8"]}
        pins = {p["role"]: free[p["needs"]].pop(0) for p in d["pins"]}
        new = {"id": "new", "type": d["id"], "pins": pins, "params": {}}
        if d["kind"] == "sensor":
            devices = [{**new, "signal": sensor["signal"]}, actuator]
        elif d["kind"] == "actuator":
            devices = [sensor, {**new, "signal": actuator["signal"]}]
        else:
            devices = [sensor, actuator, {**new, "signal": None}]
        f, r = build(devices)
        out[d["id"]] = {"flash": f - f0, "ram": r - r0}
    return out


def main():
    (WEB / "controllers").mkdir(exist_ok=True)
    out = WEB / "measurements.json"
    only = sys.argv[1:] or list(CATALOG)
    runs = [(name, n) for name in only for n in CATALOG[name]["steps"]]
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", "crates"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    result = {"generator_commit": commit, "devices": device_costs(), "controllers": {}}
    if sys.argv[1:]:
        old = json.loads(out.read_text(encoding="utf-8"))["controllers"]
        result["controllers"] = {k: v for k, v in old.items() if k.split("/")[0] not in only}
    with ProcessPoolExecutor(4) as pool:
        jobs = {(*r, k): pool.submit(small, *r, k) for r in runs for k in models.METHODS}
        for (name, steps, method), job in jobs.items():
            result["controllers"][f"{name}/{steps}/{method}"] = job.result()
    for name, steps in runs:  # cargo builds one at a time
        result["controllers"][f"{name}/{steps}/nmpc"] = full(name, steps)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
