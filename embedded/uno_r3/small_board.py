"""Runs generated Uno R3 controllers, on the PC or on a simulated ATmega328P, and the nonlinear
model and controller to compare them with. Used by the scripts here and by the tests.

Method and results: docs/numerical/small-mpc-uno-r3.md.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import gekko_rust

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_controller  # noqa: E402

FLASH = 32256  # bytes, after the Uno's boot loader
RAM = 2048


class Source:
    """The model behind the text ``gekko_rust.generate_controller`` returns: its constants, its
    functions, and the nonlinear controller (as a PC program) to plan with."""

    def __init__(self, text):
        self.text = text
        self._folder = tempfile.TemporaryDirectory()
        file = Path(self._folder.name) / "model.rs"
        file.write_text(text, encoding="utf-8")
        program = build_controller.build(file, program="linearize")
        self._p = subprocess.Popen(
            [str(program)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.planner = build_controller.Board(file)
        for name in ("NX", "NU", "NP", "NY", "NC", "N"):
            value = re.search(rf"pub const {name}: usize = (\d+);", text)[1]
            setattr(self, name.lower(), int(value))
        self._tables = {}
        self.h = self.table("H")
        self.allowed = self.table("MOVE_ALLOWED").astype(bool)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.planner.__exit__()
        self._p.kill()
        self._p.wait()
        self._p.stdin.close()
        self._p.stdout.close()
        self._folder.cleanup()

    def names(self, what):
        line = re.search(rf"pub const {what}: .*= (\[.*\]);", self.text)[1]
        return re.findall(r'"([^"]*)"', line)

    def table(self, name):
        if name not in self._tables:
            self._tables[name] = self._parse(name)
        return self._tables[name].copy()

    def _parse(self, name):
        s = re.search(rf"\n    const {name}: [^=]* = (.*?);\n", self.text, re.S)[1]
        s = s.replace("f32::NEG_INFINITY", "-inf").replace("f32::INFINITY", "inf")
        words = {"true": 1.0, "false": 0.0}

        def row(text):
            return [words[w] if w in words else float(w) for w in re.split(r"[,\s]+", text) if w]

        repeated = re.fullmatch(r"\[(\[.*\]); (\d+)\]", s, re.S)
        if repeated:
            return np.array([row(repeated[1][1:-1])] * int(repeated[2]))
        if s.startswith("[\n"):
            return np.array([row(r) for r in re.findall(r"\[([^\[\]]*)\]", s[1:])])
        return np.array(row(s[1:-1]))

    def linearize(self, x, u, nu=None, eta=None):
        """Values and derivatives of the model at a point (see src/bin/linearize.rs)."""
        nx, nus, nc = self.nx, self.nu, self.nc
        nu = np.zeros(nx) if nu is None else nu
        eta = np.zeros(nc) if eta is None else eta
        self._p.stdin.write(" ".join(repr(float(v)) for v in [*x, *u, *nu, *eta]) + "\n")
        self._p.stdin.flush()
        v = np.array(self._p.stdout.readline().split(), float)
        shapes = dict(f=(nx,), fx=(nx, nx), fu=(nx, nus), c=(nc,), cx=(nc, nx), cu=(nc, nus))
        shapes.update(lx=(nx,), lu=(nus,), hxx=(nx, nx), hxu=(nx, nus), huu=(nus, nus))
        out, at = {}, 0
        for k, shape in shapes.items():
            size = int(np.prod(shape))
            out[k] = v[at : at + size].reshape(shape)
            at += size
        return out

    def simulate(self, x, plan):
        """States under a plan (one row per step), by implicit Euler steps."""
        path, x = [], np.array(x, float)
        for h, u in zip(self.h, plan):
            before = x.copy()
            for _ in range(30):
                m = self.linearize(x, u)
                step = np.linalg.solve(np.eye(self.nx) - h * m["fx"], before - x + h * m["f"])
                x = x + step
                if np.max(np.abs(step) / np.maximum(1, np.abs(x))) < 1e-6:
                    break
            path.append(x)
        return np.array(path)


def drive(s, set_points, cycles):
    """What the nonlinear controller does when it drives its own model from the initial values
    through the set points. Returns the inputs of every cycle, and a list of ``(state, last inputs,
    set points, plan)`` of the cycles that converged."""
    w, met, us = s.table("U0"), [], []
    s.planner.reset(s.table("X0"), w)
    for sp in set_points:
        for _ in range(cycles):
            x = np.array(s.planner.state())
            status = s.planner.solve(sp).status
            plan = np.reshape(s.planner.plan(), (s.n, s.nu))
            if status == "converged":
                met.append((x, w, np.array(sp, float), plan))
            # The measurement is the model's own output: no bias.
            w = np.array(s.planner.step(sp, s.linearize(x, w)["c"][: s.ny]).u)
            us.append(w)
    if not met:
        raise ValueError("the nonlinear controller cannot solve the model from its initial values")
    return np.array(us), met


def closed_loop(board, s, set_points, cycles):
    """Inputs, states and results of a small controller with the nonlinear model as the plant. It
    gets the plant's state every cycle: the subject here is the control law, not an estimator."""
    x, w = s.table("X0"), s.table("U0")
    us, xs, results = [], [], []
    for sp in set_points:
        for _ in range(cycles):
            board.set_state(x)
            r = board.step(sp, s.linearize(x, w)["c"][: s.ny])
            w = np.array(r.u)
            x = s.simulate(x, [w])[0]
            us.append(w)
            xs.append(x)
            results.append(r)
    return np.array(us), np.array(xs), results


def generate(m, method="rti_nmpc", set_points=(), **options):
    """The header ``gekko_rust.generate_controller`` returns, with the options meant for tests:
    ``points``, ``max_sweeps``, ``iterations`` and ``check_size``."""
    raw = gekko_rust.model_adapter.extract(m)
    set_points = [[float(v) for v in sp] for sp in set_points]
    return gekko_rust._native.small_controller_raw(raw, method, set_points, **options)


def table(text, name):
    """Values of a one-dimensional table of a generated header."""
    values = re.search(rf" LMPC_{name}\[\d+\] PROGMEM = \{{(.*?)\}};", text)[1]
    return [float(v.strip().rstrip("f")) for v in values.split(",")]


def compile_c(folder, simulated):
    """Build the test firmware for ``controller.h`` in ``folder``; return its path."""
    out = Path(folder) / ("firmware.elf" if simulated else "firmware")
    cmd = ["avr-gcc", "-mmcu=atmega328p", "-DF_CPU=16000000UL"] if simulated else ["cc"]
    cmd += ["-std=gnu11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-type-limits"]
    cmd += ["-Wno-unused-function", "-Wno-unused-variable", "-fno-math-errno"]
    cmd += ["-ffunction-sections", "-Wl,--gc-sections", f"-I{folder}"]
    subprocess.run([*cmd, str(HERE / "firmware.c"), "-lm", "-o", str(out)], check=True)
    return out


def flash_size(elf):
    out = subprocess.run(["avr-size", str(elf)], capture_output=True, text=True, check=True).stdout
    text, data = out.splitlines()[1].split()[:2]
    return int(text) + int(data)


class SmallBoard(build_controller.Board):
    """A running controller; ``simulated`` runs it on a simulated ATmega328P."""

    def __init__(self, text, simulated=False):
        self._folder = tempfile.TemporaryDirectory()
        folder = self._folder.name
        (Path(folder) / "controller.h").write_text(text, encoding="utf-8")
        self.program = compile_c(folder, simulated)
        cmd = [str(self.program)]
        if simulated:
            simulator = Path(folder) / "simulator"
            source = str(HERE / "simulator.c")
            subprocess.run(["cc", "-O2", "-o", simulator, source, "-lsimavr", "-lelf"], check=True)
            cmd = [str(simulator), str(self.program)]
        self._p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def set_state(self, x):
        """Replace the model's state with a measured one; the warm start stays."""
        self.ask(f"T {build_controller._hex(x)}")

    def tracked(self):
        """The model's parameters, with the estimates of those that are tracked."""
        return build_controller._floats(self.ask("U"))

    def __exit__(self, *_):
        super().__exit__()
        self._folder.cleanup()
