"""Generate a controller from a GEKKO model, build it, and talk to it.

    python embedded/build_controller.py embedded/examples/tclab.py -o embedded/controllers/tclab.rs
    python embedded/build_controller.py embedded/examples/tclab.py --board uno_r3 -o controller.h

The model file defines ``model()``, which returns a GEKKO model that has not been solved. As a
module this file provides :class:`Board`, which runs the controller either as a PC program or as
firmware on an emulated Arduino Uno R4 (QEMU), with the same interface.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import gekko_rust

ROOT = Path(__file__).resolve().parent
TARGET = "thumbv7em-none-eabihf"
STATUS = ("converged", "iteration limit", "stalled", "limit violated", "model failure", "invalid")


def load_model(path):
    """The GEKKO model that ``model()`` in the file ``path`` returns."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.model()


def build(controller, emulated=False, program="host"):
    """Compile the generated source file ``controller``; return the program's path.

    ``program`` names the PC program. Every controller gets its own copy of the program, so several
    can be used at once.
    """
    controller = Path(controller).resolve()
    env = dict(os.environ, GEKKO_CONTROLLER=str(controller))
    target_dir = Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "build", "--release", "--quiet"]
    if emulated:
        cmd += ["--target", TARGET, "--no-default-features", "--features", "firmware"]
        cmd += ["--bin", "uno_r4"]
        program = target_dir / TARGET / "release" / "uno_r4"
    else:
        cmd += ["--bin", program]
        program = target_dir / "release" / (program + (".exe" if os.name == "nt" else ""))
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / "controllers" / f"{controller.stem}-{program.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Replaced, not overwritten: an earlier copy may still be running.
    fresh = out.with_name(f"{out.name}.{os.getpid()}")
    shutil.copy2(program, fresh)
    os.replace(fresh, out)
    return out


@dataclass
class Result:
    """One solve on the board. ``instructions`` is 0 on the PC."""

    u: list
    status: str
    iterations: int
    objective: float
    step: float
    violation: float
    instructions: int


def _hex(values):
    return " ".join(f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}" for v in values)


def _floats(words):
    return [struct.unpack("<f", struct.pack("<I", int(w, 16)))[0] for w in words]


class Board:
    """A running controller (see embedded/src/lib.rs for the protocol)."""

    def __init__(self, controller, emulated=False):
        self.program = build(controller, emulated)
        cmd = [str(self.program)]
        if emulated:
            cmd = ["qemu-system-arm", "-machine", "mps2-an386", "-cpu", "cortex-m4"]
            cmd += ["-display", "none", "-monitor", "none", "-serial", "stdio"]
            cmd += ["-icount", "shift=0", "-kernel", str(self.program)]
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._p.kill()
        self._p.wait()
        self._p.stdin.close()
        self._p.stdout.close()

    def ask(self, line):
        self._p.stdin.write(line + "\n")
        self._p.stdin.flush()
        reply = self._p.stdout.readline().split()
        if not reply or reply[0] in ("error", "panic:"):
            raise RuntimeError(f"the controller answered {' '.join(reply)!r} to {line!r}")
        return reply

    def reset(self, x, u):
        self.ask(f"R {_hex(x)} {_hex(u)}")

    def parameters(self, p):
        self.ask(f"P {_hex(p)}")

    def _result(self, w):
        *u, status, iterations, objective, step, violation, cost = w
        numbers = _floats([objective, step, violation])
        return Result(_floats(u), STATUS[int(status)], int(iterations), *numbers, int(cost))

    def step(self, sp, y):
        """One control cycle: set points, measurements → inputs."""
        return self._result(self.ask(f"S {_hex(sp)} {_hex(y)}"))

    def solve(self, sp):
        """Solve from the current state without a measurement; the model does not advance."""
        return self._result(self.ask(f"O {_hex(sp)}"))

    def plan(self):
        """Planned inputs, one list per input (after :meth:`solve`)."""
        v = _floats(self.ask("L"))
        return v

    def state(self):
        return _floats(self.ask("X"))

    def memory(self):
        """``(controller bytes, deepest stack use, stack space)``; stack is 0 on the PC."""
        return tuple(int(w) for w in self.ask("M"))


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("model", help="Python file that defines model()")
    a.add_argument("-o", "--output", required=True, help="source file to write")
    a.add_argument("--board", default="uno_r4", choices=["uno_r3", "uno_r4"])
    a.add_argument("--method", help="for uno_r3: pseudo_nmpc (default) or linear")
    a.add_argument(
        "--set-points", action="append", metavar="A,B", help="for uno_r3: to expect (repeatable)"
    )
    args = a.parse_args()
    set_points = args.set_points and [[float(v) for v in sp.split(",")] for sp in args.set_points]
    text = gekko_rust.generate_controller(
        load_model(args.model), args.board, method=args.method, set_points=set_points
    )
    Path(args.output).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
