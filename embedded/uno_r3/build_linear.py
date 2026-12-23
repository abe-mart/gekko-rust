"""Linear controller for an Arduino Uno R3 (32 KB flash, 2 KB RAM) from a GEKKO model.

    python embedded/uno_r3/build_linear.py embedded/examples/tclab.py -o controller.h

The model is the same kind of file, with the same limitations, as for ``build_controller.py``. This
script linearizes it at an operating point, eliminates the states and prints the tables that
``linear_mpc.h`` works with. The operating point is the steady state at the set points, found from
the model's initial values, or the initial values themselves with ``--at-start``.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import gekko_rust

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_controller  # noqa: E402

FLASH = 32256  # bytes, after the Uno's boot loader
RAM = 2048
MAX_SWEEPS = 200


class Source:
    """The constants and functions in the text ``gekko_rust.generate_controller`` returns."""

    def __init__(self, text):
        self.text = text
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.rs"
            file.write_text(text, encoding="utf-8")
            self.program = build_controller.build(file, program="linearize")
        for name in ("NX", "NU", "NP", "NY", "NC", "N"):
            value = re.search(rf"pub const {name}: usize = (\d+);", text)[1]
            setattr(self, name.lower(), int(value))

    def names(self, what):
        return re.findall(
            r'"([^"]*)"', re.search(rf"pub const {what}: .*= (\[.*\]);", self.text)[1]
        )

    def table(self, name):
        s = re.search(rf"\n    const {name}: [^=]* = (.*?);\n", self.text, re.S)[1]
        s = s.replace("f32::NEG_INFINITY", "-inf").replace("f32::INFINITY", "inf")
        repeated = re.fullmatch(r"\[(.*); (\d+)\]", s, re.S)
        count = int(repeated[2]) if repeated else 0
        rows = re.findall(r"\[([^\[\]]*)\]", repeated[1] if repeated else s)
        words = {"true": 1.0, "false": 0.0}
        rows = [
            [words.get(w) or float(words.get(w, w)) for w in re.split(r",\s*", r) if w]
            for r in rows
        ]
        if repeated:
            return np.array(rows * count)
        return np.array(rows if s.startswith("[\n") else rows[0])

    def linearize(self, x, u):
        """Values and derivatives of the model at a point (see src/bin/linearize.rs)."""
        line = " ".join(repr(float(v)) for v in [*x, *u]) + "\n"
        run = subprocess.run(
            [str(self.program)], input=line, capture_output=True, text=True, check=True
        )
        v = iter(np.array(run.stdout.split(), float))
        nx, nu, nc = self.nx, self.nu, self.nc
        shapes = dict(f=(nx,), fx=(nx, nx), fu=(nx, nu), c=(nc,), cx=(nc, nx), cu=(nc, nu))
        shapes.update(lx=(nx,), lu=(nu,), lxx=(nx, nx), lxu=(nx, nu), luu=(nu, nu))
        return {k: np.array([next(v) for _ in range(np.prod(s, dtype=int))]).reshape(s)
                for k, s in shapes.items()}  # fmt: skip


def steady_state(s):
    """Inputs within their limits and states at rest with the controlled outputs at their set
    points. The nearest one to the initial values if there are several."""
    x0, u0 = s.table("X0"), s.table("U0")
    lo, hi, sp = s.table("U_MIN"), s.table("U_MAX"), s.table("SP")
    time = s.table("H").sum()
    size = np.maximum(1, np.abs(np.concatenate([x0, u0])))

    def residual(v):
        m = s.linearize(v[: s.nx], v[s.nx :])
        r = [m["f"] * time / size[: s.nx], (m["c"][: s.ny] - sp) / np.maximum(1, np.abs(sp))]
        return np.concatenate(r)

    def jacobian(v):
        m = s.linearize(v[: s.nx], v[s.nx :])
        top = np.hstack([m["fx"], m["fu"]]) * (time / size[: s.nx])[:, None]
        low = np.hstack([m["cx"], m["cu"]])[: s.ny] / np.maximum(1, np.abs(sp))[:, None]
        return np.vstack([top, low])

    free = np.full(s.nx, np.inf)
    start = np.concatenate([x0, np.clip(u0, lo + 1e-3, hi - 1e-3)])
    bounds = (np.concatenate([-free, lo]), np.concatenate([free, hi]))
    r = least_squares(residual, start, jacobian, bounds, x_scale=size)
    if np.abs(r.fun).max() > 1e-3:
        raise ValueError(
            "the model has no steady state at its set points within the input limits; "
            "linearize at the initial values (--at-start) or give an operating point"
        )
    return r.x[: s.nx], r.x[s.nx :]


@dataclass
class Condensed:
    """The tables of ``linear_mpc.h``."""

    tables: dict
    sizes: dict
    hessian_condition: float


def condense(s, xop, uop):
    """Eliminate the states of the linearized problem (all quantities relative to the operating
    point). Every quantity is an affine function of v = (z, x0, w, r, 1): the free moves, the state
    and input at the start, the set points minus bias, and one."""
    m = s.linearize(xop, uop)
    h, n, nx, nu, ny = s.table("H"), s.n, s.nx, s.nu, s.ny
    allowed = s.table("MOVE_ALLOWED").astype(bool)
    free = [(k, j) for k in range(n) for j in range(nu) if allowed[k, j]]
    index = {kj: i for i, kj in enumerate(free)}
    nz = len(free)
    if nz > 250:
        raise ValueError(f"{nz} free moves; at most 250 are supported. Use MV_STEP_HOR")
    size = nz + nx + nu + ny + 1
    unit = np.eye(size)
    x, w = unit[nz : nz + nx], unit[nz + nx : nz + nx + nu]
    r, one = unit[nz + nx + nu : -1], unit[-1]
    c0, C, D = m["c"], m["cx"], m["cu"]

    def outputs(x, u):
        return C @ x + D @ u  # relative to c0

    q = np.zeros((size, size))  # the objective is v'Qv / 2

    def square(weight, row):
        q[:] += 2 * weight * np.outer(row, row)

    def linear(weight, row):
        q[:] += weight * (np.outer(row, one) + np.outer(one, row))

    lx, lu = m["lx"], m["lu"]
    second = np.block([[m["lxx"], m["lxu"]], [m["lxu"].T, m["luu"]]])
    e, vec = np.linalg.eigh((second + second.T) / 2)
    second = vec * np.maximum(e, 0) @ vec.T  # a convex objective, whatever the user's is
    decay, weight = s.table("CV_DECAY"), s.table("CV_WEIGHT")
    cost, move, ucost = s.table("CV_COST"), s.table("MOVE_WEIGHT"), s.table("U_COST")
    recenter = s.table("CV_RECENTER")
    start = outputs(x, w)
    target = [start[i] if recenter[i] else r[i] for i in range(ny)]
    limited = [i for i in range(s.nc)
               if np.isfinite(s.table("C_MIN")[i]) or np.isfinite(s.table("C_MAX")[i])]  # fmt: skip
    limits = []
    for k in range(n):
        u = np.array([unit[index[k, j]] if allowed[k, j] else w[j] for j in range(nu)])
        inverse = np.linalg.inv(np.eye(nx) - h[k] * m["fx"])
        before = x
        x = inverse @ (before + h[k] * (m["fu"] @ u + np.outer(m["f"], one)))
        if k == 0:
            first = dict(A=inverse, BU=inverse @ m["fu"] * h[0], F0=inverse @ m["f"] * h[0])
        y = outputs(x, u)
        for i in range(ny):
            target[i] = r[i] + (target[i] - r[i]) * decay[k, i]
            square(weight[k, i], y[i] - target[i])
            linear(cost[k, i], y[i])
        for j in range(nu):
            square(move[k, j], u[j] - w[j])
            linear(ucost[j], u[j])
        both = np.vstack([x, u])
        q += both.T @ second @ both
        for g, row in zip([*lx, *lu], both):
            linear(g, row)
        limits.extend(y[i] for i in limited)
        w = u

    H = q[:nz, :nz]
    e, vec = np.linalg.eigh(H)
    if e[-1] <= 0:
        raise ValueError("the inputs have no effect on the objective of the linearized model")
    # Directions the objective does not see get a little curvature, so that the inverse exists.
    e = np.maximum(e, 1e-7 * e[-1])
    inverse = vec / e @ vec.T
    K = -inverse @ q[:nz, nz:]
    # K's columns are x0, w, r, 1 in this order.
    limits = np.array(limits).reshape(-1, size)
    S = limits[:, :nz]
    before = [max((i for i, (k2, j2) in enumerate(free) if j2 == j and k2 < k), default=0)
              for k, j in free]  # fmt: skip
    ratio = np.array([h[k] / h[0] for k, _ in free])
    which = np.array([j for _, j in free])
    down, up = s.table("MOVE_DOWN")[which] * ratio, s.table("MOVE_UP")[which] * ratio
    lo, hi = s.table("U_MIN"), s.table("U_MAX")
    c_lo, c_hi = s.table("C_MIN")[limited], s.table("C_MAX")[limited]

    def width(lo, hi):
        with np.errstate(invalid="ignore"):
            one_sided = np.maximum(1, np.where(np.isfinite(hi), np.abs(hi), np.abs(lo)))
            w = np.where(np.isfinite(lo) & np.isfinite(hi) & (hi > lo), hi - lo, one_sided)
        return np.where(np.isfinite(w), w, 1)

    d = np.diag(inverse)
    tables = dict(
        XOP=xop, UOP=uop, YOP=c0[:ny], X0=s.table("X0"), U0=s.table("U0"),
        A=first["A"], BU=first["BU"], F0=first["F0"], C=C[:ny], D=D[:ny],
        K=K, HINV=inverse[np.tril_indices(nz)],
        UMIN=lo - uop, UMAX=hi - uop, UTOL=1e-4 * width(lo, hi),
    )  # fmt: skip
    moves = bool(np.isfinite(down).any() or np.isfinite(up).any())
    if moves:
        gain = [d[i] + d[p] - 2 * inverse[i, p] for i, p in enumerate(before)]
        tables.update(DOWN=down, UP=up, MGAIN=np.where(np.arange(nz) < nu, 1, gain))
    if limited:
        inverse_S = S @ inverse
        gain = np.einsum("ij,ij->i", inverse_S, S)
        gain[gain < 1e-9 * gain.max()] = 0
        tables.update(
            SX=limits[:, nz : nz + nx], S0=limits[:, -1], SZ=S, SK=inverse_S, SGAIN=gain,
            SMIN=c_lo - c0[limited], SMAX=c_hi - c0[limited], STOL=1e-4 * width(c_lo, c_hi),
        )  # fmt: skip
    if not allowed[0].all():
        raise ValueError("an input that cannot move at the first step is not supported")
    tables.update(
        INPUT=which.astype(np.uint8),
        BEFORE=np.array(before, np.uint8),
        FEEDBACK=s.table("CV_FEEDBACK").astype(np.uint8),
    )
    sizes = dict(NX=nx, NU=nu, NY=ny, NZ=nz, N=n, NS=len(limited), MOVES=int(moves),
                 SHIFT=int(allowed.all() and np.allclose(h, h[0])), MAX_SWEEPS=MAX_SWEEPS)  # fmt: skip
    return Condensed(tables, sizes, e[-1] / e[0])


def _literal(v):
    if v.dtype == np.uint8:
        return str(v)
    if np.isinf(v):
        return "INFINITY" if v > 0 else "-INFINITY"
    return f"{float(np.float32(v)):.8e}f"


def header(s, tables, sizes, xop, uop):
    """The controller as a C header."""
    out = [
        "/* Generated by embedded/uno_r3/build_linear.py. Do not edit.",
        f" * States: {', '.join(s.names('STATES'))}",
        f" * Inputs: {', '.join(s.names('INPUTS'))}",
        f" * Controlled outputs: {', '.join(s.names('OUTPUTS')[: s.ny]) or 'none'}",
        " * Linearized at states " + ", ".join(f"{v:.6g}" for v in xop),
        " * and inputs " + ", ".join(f"{v:.6g}" for v in uop) + " */",
        "#include <math.h>\n#include <stdint.h>",
        "#ifdef __AVR__\n#include <avr/pgmspace.h>\n#else\n#define PROGMEM\n#endif",
    ]
    out += [f"#define LMPC_{k} {v}" for k, v in sizes.items()]
    for name, t in tables.items():
        t = np.asarray(t)
        if t.size == 0:
            t = np.zeros((max(1, t.shape[0]), *(max(1, i) for i in t.shape[1:])), t.dtype)
        ty = "uint8_t" if t.dtype == np.uint8 else "float"
        shape = "".join(f"[{i}]" for i in t.shape)
        rows = ["{" + ", ".join(_literal(v) for v in r) + "}" for r in np.atleast_2d(t)]
        body = rows[0] if t.ndim == 1 else "{\n" + ",\n".join(rows) + "}"
        out.append(f"static const {ty} LMPC_{name}{shape} PROGMEM = {body};")
    return "\n".join(out) + '\n#include "linear_mpc.h"\n'


def generate(m, at="steady"):
    """C header of a linear controller for the GEKKO model ``m``. ``at`` is the operating point:
    ``"steady"``, ``"start"``, or a pair (states, inputs) in the order of the generated tables."""
    s = Source(gekko_rust.generate_controller(m))
    if isinstance(at, str):
        point = steady_state(s) if at == "steady" else (s.table("X0"), s.table("U0"))
    else:
        point = at
    xop, uop = (np.asarray(v, float) for v in point)
    c = condense(s, xop, uop)
    return header(s, c.tables, c.sizes, xop, uop)


def compile_c(folder, simulated):
    """Build the test firmware for ``controller.h`` in ``folder``; return its path."""
    out = Path(folder) / ("firmware.elf" if simulated else "firmware")
    cmd = ["avr-gcc", "-mmcu=atmega328p", "-DF_CPU=16000000UL"] if simulated else ["cc"]
    cmd += [
        "-std=gnu11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-function",
        "-Wno-type-limits",
    ]
    cmd += ["-ffunction-sections", "-Wl,--gc-sections", f"-I{folder}", f"-I{HERE}"]
    subprocess.run([*cmd, str(HERE / "firmware.c"), "-lm", "-o", str(out)], check=True)
    return out


def flash_size(elf):
    out = subprocess.run(["avr-size", str(elf)], capture_output=True, text=True, check=True).stdout
    text, data = out.splitlines()[1].split()[:2]
    return int(text) + int(data)


class LinearBoard(build_controller.Board):
    """A running linear controller; ``simulated`` runs it on a simulated ATmega328P."""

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
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True)  # fmt: skip

    def __exit__(self, *_):
        super().__exit__()
        self._folder.cleanup()


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("model", help="Python file that defines model()")
    a.add_argument("-o", "--output", required=True, help="C header to write")
    a.add_argument("--at-start", action="store_true", help="linearize at the initial values")
    args = a.parse_args()
    text = generate(build_controller.load_model(args.model), "start" if args.at_start else "steady")
    Path(args.output).write_text(text, encoding="utf-8", newline="\n")
    if shutil.which("avr-gcc"):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "controller.h").write_text(text, encoding="utf-8")
            size = flash_size(compile_c(tmp, True))
        print(f"flash with the test program: {size} of {FLASH} bytes")


if __name__ == "__main__":
    main()
