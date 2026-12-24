"""Generated sketches on a simulated Uno R3 (simavr), connected to simulated plants.

Used by ``measure_controllers.py`` and the tests. Needs what ``embedded/uno_r3/sketch.py`` needs, and Node.js.
"""

import functools
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import gekko_rust

STUDIO = Path(__file__).resolve().parents[1]
ROOT = STUDIO.parent
sys.path.insert(0, str(ROOT / "embedded" / "uno_r3"))
import sketch as tclab_sketch  # noqa: E402

CATALOG = {
    m["id"]: m for m in json.loads((STUDIO / "models/catalog.json").read_text(encoding="utf-8"))
}
METHODS = {"rti": "pseudo_nmpc", "linear": "linear"}
PWM_PINS = ("D3", "D5", "D6", "D9", "D10", "D11")


def gekko_model(name, steps):
    """The model from the catalog with this horizon."""
    path = ROOT / CATALOG[name]["file"]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if path.is_relative_to(STUDIO):
        return module.model(steps)
    m = module.model()
    t = np.asarray(m.time, float)
    extra = t[-1] + (t[-1] - t[-2]) * np.arange(1, steps + 1)
    m.time = np.concatenate([t, extra])[: steps + 1]
    return m


@functools.lru_cache
def header(name, steps, method):
    m = gekko_model(name, steps)
    return gekko_rust.generate_controller(m, "uno_r3", method=METHODS[method])


def generate_sketch(name, board="uno_r3", **project):
    text = json.dumps({"board": board, "model": name, **project})
    cmd = ["node", str(STUDIO / "tools/make_sketch.mjs")]
    r = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


def compile_sketch(folder, ino, controller):
    """Build with the Arduino core. Returns (ELF file, flash bytes, static RAM bytes)."""
    source = Path(folder) / "mpc"
    source.mkdir()
    (source / "mpc.ino").write_text(ino, encoding="utf-8")
    (source / "controller.h").write_text(controller, encoding="utf-8")
    elf = tclab_sketch.compile_sketch(folder, source)
    out = subprocess.run(["avr-size", str(elf)], capture_output=True, text=True, check=True).stdout
    text, data, bss = map(int, out.splitlines()[1].split()[:3])
    return elf, text + data, data + bss


# The plants, x' = f(x, u), with a few parameters off from the controller's model.


def heaters(x, q):
    amb, k = 296.15, np.array(x[:2]) + 273.15
    cross = 0.0022 * (k[1] - k[0]) + 1e-11 * (k[1] ** 4 - k[0] ** 4)
    loss = 0.0106 * (k - amb) + 5.1e-11 * (k**4 - amb**4)
    d = (np.array([0.0096, 0.0074]) * q - loss + np.array([cross, -cross])) / 2.1
    return np.concatenate([d, (np.array(x[:2]) - x[2:]) / 16])


def tanks(h, v):
    a, o = np.array([28.0, 32, 28, 32]), np.array([0.073, 0.056, 0.071, 0.058])
    q = o * np.sqrt(2 * 981 * np.maximum(h, 0))
    pumped = [0.70 * 3.33 * v[0], 0.60 * 3.35 * v[1], 0.40 * 3.35 * v[1], 0.30 * 3.33 * v[0]]
    return (np.array([q[2], q[3], 0, 0]) - q + pumped) / a


PLANTS = {
    "tclab": (heaters, [23.0] * 4, lambda x: x[2:], 1.0, 45),
    "single_heater": (
        lambda x, q: heaters([x[0], x[0], x[1], x[1]], [q[0], q[0]])[[0, 2]],
        [23.0, 23.0],
        lambda x: x[1:],
        1.0,
        45,
    ),
    "quad_tank": (tanks, [12.4, 12.7, 1.8, 1.4], lambda x: x[:2], 1.0, 60),
    "motor_speed": (
        lambda x, v: (0.72 * v - x - 0.0105 * x**2) / 0.16,
        [0.0],
        lambda x: x,
        0.005,
        60,
    ),
}


class Bench:
    """The simulated board with a generated sketch and its plant. Default wiring.

    The simulator needs about 0.6 s per second of the chip's time, and slow plants leave the chip idle
    most of it. So intervals longer than ``LONGEST`` are shortened to that in the sketch, and the plant
    runs faster by the same factor. Times that the sketch logs are chip times.
    """

    LONGEST = 0.5  # s

    def __init__(self, name, steps, method):
        self.model = CATALOG[name]
        self.f, x0, self.measured, self.dt, self.cycles = PLANTS[name]
        self.x = np.array(x0)
        self.rng = np.random.default_rng(1)
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        interval = self.model["interval_s"]
        self.speedup = max(1, interval / self.LONGEST)
        ino = generate_sketch(name)
        old, new = (f"INTERVAL = {round(1000 * t)};" for t in (interval, interval / self.speedup))
        assert old in ino
        built = compile_sketch(folder, ino.replace(old, new), header(name, steps, method))
        self.elf, self.flash, self.static_ram = built
        simulator = folder / "simulator"
        cmd = ["cc", "-O2", "-o", simulator, STUDIO / "tools/simulator.c", "-lsimavr", "-lelf"]
        subprocess.run(cmd, check=True)
        self._p = subprocess.Popen(
            [simulator, self.elf, str(round(self.model["vref"] * 1000))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.log, self.duty, self.sp = [], dict.fromkeys(PWM_PINS, 0.0), 0
        self.partial = ""
        self.fault = {}  # millivolts by pin, instead of the plant's

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._p.kill()
        self._p.communicate()
        self._folder.cleanup()

    def _wiring(self, kind):
        ids = [s["id"] for s in self.model[kind]]
        return [next(w for w in self.model["wiring"] if w["signal"] == i) for i in ids]

    def voltages(self):
        mv = dict.fromkeys(["A0", "A1", "A2", "A3", "A4", "A5"], 0.0)
        for w, y in zip(self._wiring("outputs"), self.measured(self.x)):
            if w["type"] == "tmp36":
                volt = 0.5 + 0.01 * (y + self.rng.normal(0, 0.15))
            else:
                p = {"v0": 0.5, "y0": 0, "v1": 4.5, "y1": 25, **w["params"]}
                volt = p["v0"] + (y - p["y0"]) * (p["v1"] - p["v0"]) / (p["y1"] - p["y0"])
            mv[w["pins"]["signal"]] = 1000 * volt
        return {**mv, **self.fault}

    def inputs(self):
        return np.array(
            [
                self.duty[w["pins"]["signal"]] * w["params"].get("full", 100)
                for w in self._wiring("inputs")
            ]
        )

    def step(self, text=""):
        """One plant step (``dt`` seconds), after typing ``text``."""
        mv = " ".join(f"{v:.0f}" for v in self.voltages().values())
        self._p.stdin.write(f"{self.dt * 1000 / self.speedup} {mv} {text}\n")
        self._p.stdin.flush()
        while not (line := self._p.stdout.readline()).startswith("= "):
            if not line:
                raise RuntimeError("the simulated chip stopped")
            self.partial += line
        self.partial = self.partial[:-1]  # the simulator's own newline
        *lines, self.partial = self.partial.split("\n")
        self.log += [s.strip() for s in lines if s.strip()]
        *duty, sp = line[1:].split()
        self.duty, self.sp = dict(zip(PWM_PINS, map(float, duty))), int(sp)
        for _ in range(5):
            self.x = self.x + self.dt / 5 * self.f(self.x, self.inputs())

    def run(self, cycles):
        for _ in range(round(cycles * self.model["interval_s"] / self.dt)):
            self.step()

    def rows(self):
        return np.array([[float(v) for v in s.split(",")] for s in self.log if s[0].isdigit()])

    def free_ram(self):
        """Bytes never used between the variables and the deepest stack."""
        out = subprocess.run(["avr-nm", str(self.elf)], capture_output=True, text=True, check=True)
        end = next(s.split()[0] for s in out.stdout.splitlines() if s.endswith(" __bss_end"))
        return self.sp - (int(end, 16) & 0xFFFF)
