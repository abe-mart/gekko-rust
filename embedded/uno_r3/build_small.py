"""Controllers for an Arduino Uno R3 (32 KB flash, 2 KB RAM) from a GEKKO model.

    python embedded/uno_r3/build_small.py embedded/examples/tclab.py -o controller.h

The model is the same kind of file, with the same limitations, as for ``build_controller.py``. The
result is a C header with the tables for ``small_mpc.h``. Two kinds of controller:

* linear models at one or more operating points (default);
* ``--nonlinear``: pseudo-NMPC, which simulates the nonlinear model on the board and uses the
  stored matrices for the correction only.

Method and results: docs/numerical/small-mpc-uno-r3.md.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import gekko_rust

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_controller  # noqa: E402

FLASH = 32256  # bytes, after the Uno's boot loader
RAM = 2048
TOLERANCE = 1e-4  # of each limited quantity's range
FINE = 128  # rows are kept in units this much finer than multipliers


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

    def plan(self, x, w, sp):
        """The nonlinear controller's plan from a state (steps by inputs), and its status."""
        self.planner.reset(x, w)
        r = self.planner.solve(sp)
        return np.reshape(self.planner.plan(), (self.n, self.nu)), r.status


def _width(lo, hi):
    """What a limit violation is measured against."""
    with np.errstate(invalid="ignore"):
        one_sided = np.maximum(1, np.where(np.isfinite(hi), np.abs(hi), np.abs(lo)))
        w = np.where(np.isfinite(lo) & np.isfinite(hi) & (hi > lo), hi - lo, one_sided)
    return np.where(np.isfinite(w), w, 1)


class Layout:
    """Which rows there are: the free inputs, then the later moves if any is limited, then the
    limited outputs step by step."""

    def __init__(self, s):
        self.free = [(k, j) for k in range(s.n) for j in range(s.nu) if s.allowed[k, j]]
        if not s.allowed[0].all():
            raise ValueError("an input that cannot move at the first step is not supported")
        self.nz = len(self.free)
        self.input = np.array([j for _, j in self.free])
        self.before = [
            max((i for i, (k2, j2) in enumerate(self.free) if j2 == j and k2 < k), default=0)
            for k, j in self.free
        ]
        ratio = np.array([s.h[k] / s.h[0] for k, _ in self.free])
        self.down = s.table("MOVE_DOWN")[self.input] * ratio
        self.up = s.table("MOVE_UP")[self.input] * ratio
        self.moves = bool(np.isfinite(self.down).any() or np.isfinite(self.up).any())
        lo, hi = s.table("C_MIN"), s.table("C_MAX")
        self.limited = [i for i in range(s.nc) if np.isfinite(lo[i]) or np.isfinite(hi[i])]
        self.rows = self.nz + self.moves * (self.nz - s.nu) + s.n * len(self.limited)
        if self.rows > 250:
            raise ValueError(
                f"{self.rows} limited quantities over the horizon; at most 250 are supported. "
                "Use fewer steps, MV_STEP_HOR or fewer limits"
            )
        u_lo, u_hi = s.table("U_MIN")[self.input], s.table("U_MAX")[self.input]
        lower, upper = [u_lo], [u_hi]
        middle = np.where(np.isfinite(u_lo + u_hi), (u_lo + u_hi) / 2, 0)
        offset, width = [middle], [_width(u_lo, u_hi)]
        if self.moves:
            later = slice(s.nu, None)
            lower.append(-self.down[later])
            upper.append(self.up[later])
            offset.append(np.zeros(self.nz - s.nu))
            width.append(width[0][later])
        if self.limited:
            lower.append(np.tile(lo[self.limited], s.n))
            upper.append(np.tile(hi[self.limited], s.n))
            lo, hi = lo[self.limited], hi[self.limited]  # at least one of the two is finite
            middle = np.where(np.isinf(lo), hi, np.where(np.isinf(hi), lo, (lo + hi) / 2))
            offset.append(np.tile(middle, s.n))
            width.append(np.tile(_width(lo, hi), s.n))
        self.lower, self.upper, self.offset, self.width = (
            np.concatenate(v) for v in (lower, upper, offset, width)
        )


class Point:
    """The quadratic program next to one plan: at a state ``x``, last inputs ``w`` and set points
    ``sp``, linearized along the nonlinear controller's plan from there."""

    def __init__(self, s, layout, x, w, sp, plan=None, damping=1e-7):
        self.damping = damping
        self.x, self.w, self.sp = (np.array(v, float) for v in (x, w, sp))
        self.plan, self.status = (plan, "given") if plan is not None else s.plan(x, w, sp)
        self.path = s.simulate(x, self.plan)
        # First with a convex objective; the multipliers that come out of it give the curvature of
        # the model itself, which is used if the reduced Hessian stays positive definite.
        self._condense(s, layout, None)
        curvature = self._multipliers(s, layout)
        convex = self.hessian
        self._condense(s, layout, curvature)
        e = np.linalg.eigvalsh(self.hessian)
        self.exact = bool(e[0] > 1e-3 * np.linalg.eigvalsh(convex)[0] and e[0] > 1e-7 * e[-1])
        if not self.exact:
            self._condense(s, layout, None)
        self._rows(layout)

    def _condense(self, s, layout, curvature):
        """Eliminate the states. Every quantity is an affine function of v = (z, x0, w, r, 1): the
        changes of the free inputs, of the state and inputs at the start, of the set points minus
        bias, and one."""
        nx, nu, ny, nz = s.nx, s.nu, s.ny, layout.nz
        size = nz + nx + nu + ny + 1
        unit = np.eye(size)
        dx, dw = unit[nz : nz + nx], unit[nz + nx : nz + nx + nu]
        dr, one = unit[nz + nx + nu : -1], unit[-1]
        index = {kj: i for i, kj in enumerate(layout.free)}
        q = np.zeros((size, size))  # the objective is v'Qv / 2

        def square(weight, row):
            q[:] += 2 * weight * np.outer(row, row)

        def linear(weight, row):
            q[:] += weight * (np.outer(row, one) + np.outer(one, row))

        decay, weight = np.cumprod(s.table("CV_DECAY"), axis=0), s.table("CV_WEIGHT")
        cost, move, ucost = s.table("CV_COST"), s.table("MOVE_WEIGHT"), s.table("U_COST")
        recenter = s.table("CV_RECENTER")
        m = s.linearize(self.x, self.w)
        self.y0, self.C, self.D = m["c"][:ny], m["cx"][:ny], m["cu"][:ny]
        start = m["cx"] @ dx + m["cu"] @ dw + np.outer(m["c"], one)
        r = dr + np.outer(self.sp, one)
        w = dw + np.outer(self.w, one)  # the inputs before step k, not only their changes
        x, outputs, self._stages = dx, [], []
        du = [dw[j] for j in range(nu)]
        for k in range(s.n):
            du = np.array([unit[index[k, j]] if s.allowed[k, j] else du[j] for j in range(nu)])
            if curvature:
                m = s.linearize(self.path[k], self.plan[k], *curvature[k])
            else:
                m = s.linearize(self.path[k], self.plan[k])
            inverse = np.linalg.inv(np.eye(nx) - s.h[k] * m["fx"])
            x = inverse @ (x + s.h[k] * m["fu"] @ du)
            if k == 0:
                self.A, self.BU = inverse, inverse @ m["fu"] * s.h[0]
            u = du + np.outer(self.plan[k], one)
            y = m["cx"] @ x + m["cu"] @ du + np.outer(m["c"], one)
            seeds = np.zeros(s.nc)
            for i in range(ny):
                target = r[i] + (start[i] - r[i]) * decay[k, i] if recenter[i] else r[i]
                square(weight[k, i], y[i] - target)
                linear(cost[k, i], y[i])
                seeds[i] = 2 * weight[k, i] * (y[i] - target)[-1] + cost[k, i]
            for j in range(nu):
                square(move[k, j], u[j] - w[j])
                linear(ucost[j], u[j])
            both = np.vstack([x, du])
            second = np.block([[m["hxx"], m["hxu"]], [m["hxu"].T, m["huu"]]])
            second = (second + second.T) / 2
            if not curvature:
                e, vec = np.linalg.eigh(second)
                second = vec * np.maximum(e, 0) @ vec.T
            q += both.T @ second @ both
            for g, row in zip([*m["lx"], *m["lu"]], both):
                linear(g, row)
            outputs.extend(y[i] for i in layout.limited)
            self._stages.append((m, inverse, seeds))
            w = u
        self.hessian = q[:nz, :nz]
        self._cross = q[:nz, nz:]
        z = unit[:nz] + np.outer([self.plan[k, j] for k, j in layout.free], one)
        rows = [z]
        if layout.moves:
            rows.append(np.array([z[i] - z[layout.before[i]] for i in range(nu, nz)]))
        if outputs:
            rows.append(np.array(outputs))
        self.rows = np.vstack(rows)

    def _multipliers(self, s, layout):
        """``(nu, eta)`` per step: what the curvature of ``f`` and ``c`` is weighted with."""
        nz = layout.nz
        value = self.rows[:, -1]
        near = 1e-3 * layout.width
        up, low = value > layout.upper - near, value < layout.lower + near
        first = np.arange(len(value)) < s.nu
        up |= first & (value > self.w[layout.input[0 : s.nu]].take(np.arange(len(value)), mode="clip")
                       + layout.up.take(np.arange(len(value)), mode="clip") - near)  # fmt: skip
        low |= first & (value < self.w[layout.input[0 : s.nu]].take(np.arange(len(value)), mode="clip")
                        - layout.down.take(np.arange(len(value)), mode="clip") + near)  # fmt: skip
        a = np.hstack([self.rows[up, :nz].T, -self.rows[low, :nz].T])
        price = np.zeros(len(value))
        if a.size:
            solution = nnls(a, -self._cross[:, -1], maxiter=50 * a.shape[1])[0]
            price[up] += solution[: up.sum()]
            price[low] -= solution[up.sum() :]
        n = len(layout.limited)
        costate, out = np.zeros(s.nx), []
        for k in reversed(range(s.n)):
            m, inverse, eta = self._stages[k]
            eta = eta.copy()
            if n:
                begin = len(value) - (s.n - k) * n
                eta[layout.limited] += price[begin : begin + n]
            costate = inverse.T @ (costate + m["lx"] + m["cx"].T @ eta)
            out.append((s.h[k] * costate, eta))
        return out[::-1]

    def _rows(self, layout):
        nz = layout.nz
        e, vec = np.linalg.eigh(self.hessian)
        if e[-1] <= 0:
            raise ValueError("the inputs have no effect on the objective of the linearized model")
        # Directions the objective does not see get a little curvature: the inverse must exist.
        e = np.maximum(e, self.damping * e[-1])
        inverse = vec / e @ vec.T
        a = self.rows[:, :nz]
        effect = a @ inverse
        gram = effect @ a.T
        gain = np.sqrt(np.maximum(np.diag(gram), 0))
        # A quantity the inputs hardly move, such as an output one step ahead, has no limit here.
        self.inert = gain < 1e-6 * layout.width
        self.gain = np.where(self.inert, 1, gain)
        self.gram = gram / np.outer(self.gain, self.gain)
        self.gram[self.inert] = 0
        self.gram[:, self.inert] = 0
        free = self.rows[:, nz:] - effect @ self._cross
        self.K = free[:, :-1] / self.gain[:, None]
        self.K[self.inert] = 0
        self.V0 = (free[:, -1] - layout.offset) / self.gain
        self.V0[self.inert] = 0

        def scaled(limit, none):
            with np.errstate(invalid="ignore"):
                v = (limit - layout.offset) / self.gain
            return np.where(self.inert | ~np.isfinite(limit), none, v)

        self.lo, self.hi = scaled(layout.lower, -np.inf), scaled(layout.upper, np.inf)
        self.tol = TOLERANCE * layout.width / self.gain


def _c_functions(text):
    """The model's functions in C, from the Rust text."""
    found = {}
    for name in ("dynamics", "outputs", "output_jacobians", "cost_gradient"):
        found[name] = re.search(rf"\n    fn {name}\(.*?\{{\n(.*?)\n    \}}\n", text, re.S)[1]

    def body(name, targets):
        out = []
        for line in found[name].split("\n"):
            target = re.match(r"\s*(\w+)\[", line)
            if target and target[1] not in targets:
                continue
            line = re.sub(r"\blet ", "float ", line)
            line = re.sub(r"(?<![\w.])(\d+\.\d*(?:e-?\d+)?|\d+e-?\d+)", r"\1f", line)
            line = re.sub(r"math::powi\((.*), (-?\d+)\);", r"lmpc_powi(\1, \2);", line)
            line = re.sub(r"math::sigmoid\(", "lmpc_sigmoid(", line)
            line = re.sub(r"math::abs\(", "fabsf(", line)
            line = re.sub(r"math::(\w+)\(", r"\1f(", line)
            out.append(line.replace("        ", "    ", 1))
        return "\n".join(out)

    head = "const float *x, const float *u, const float *p"
    x, u = "float (*{})[LMPC_NX]".format, "float (*{})[LMPC_NU]".format
    functions = [
        ("lmpc_dynamics", "dynamics", ["f", "fx"], f"float *f, {x('fx')}"),
        ("lmpc_input_jacobian", "dynamics", ["fu"], u("fu")),
        ("lmpc_outputs", "outputs", ["c"], "float *c"),
        ("lmpc_output_jacobians", "output_jacobians", ["cx", "cu"], f"{x('cx')}, {u('cu')}"),
        ("lmpc_cost_gradient", "cost_gradient", ["lx", "lu"], "float *lx, float *lu"),
    ]
    out = [
        "static inline float lmpc_powi(float x, int8_t n) {\n    float y = 1;\n"
        "    for (int8_t i = n < 0 ? -n : n; i > 0; i--) y *= x;\n    return n < 0 ? 1 / y : y;\n}",
        "static inline float lmpc_sigmoid(float x) { return 1 / (1 + expf(-x)); }",
    ]
    for c_name, name, targets, arguments in functions:
        unused = "(void)x, (void)u, (void)p" + "".join(f", (void){t}" for t in targets)
        out.append(
            f"static void __attribute__((noinline)) {c_name}({head}, {arguments}) {{\n"
            f"    {unused};\n{body(name, targets)}\n}}"
        )
    return out


def _number(v):
    if np.issubdtype(type(v), np.integer):
        return str(v)
    if np.isinf(v):
        return "INFINITY" if v > 0 else "-INFINITY"
    return f"{float(np.float32(v)):.8e}f"


def _array(name, t):
    t = np.asarray(t)
    if t.dtype == np.float64:
        t = t.astype(np.float32)
    kind = {"float32": "float", "uint8": "uint8_t", "int16": "int16_t", "int32": "int32_t"}
    shape = "".join(f"[{i}]" for i in t.shape)

    def text(t):
        if t.ndim == 1:
            return "{" + ", ".join(_number(v) for v in t) + "}"
        return "{\n" + ",\n".join(text(r) for r in t) + "}"

    return f"static const {kind[t.dtype.name]} LMPC_{name}{shape} PROGMEM = {text(t)};"


def _q15(v):
    return np.clip(np.round(v * 32768), -32767, 32767).astype(np.int16)


def header(s, layout, points, nonlinear=False, max_sweeps=40, iterations=1):
    """The controller as a C header."""
    finite = [v for p in points for v in (p.lo[: layout.nz], p.hi[: layout.nz])]
    finite = np.abs(np.concatenate(finite))
    finite = finite[np.isfinite(finite)]
    largest = finite.max() if finite.size else max(np.abs(p.V0).max() + 1 for p in points)
    scale = min(2.0**24 / largest, 2.0**28 / max(np.abs(p.V0).max() + 1e-30 for p in points))

    def fixed(v):
        big = np.abs(v) * scale >= 2.0**29
        none = np.where(v > 0, 2**31 - 1, -(2**31 - 1))
        return np.where(big, none, np.round(np.where(big, 0, v) * scale)).astype(np.int32)

    def per_point(f):
        return np.array([f(p) for p in points])

    sizes = dict(
        NX=s.nx, NU=s.nu, NP=s.np * nonlinear, NY=s.ny, NC=s.nc, N=s.n, NZ=layout.nz,
        M=layout.rows, NS=len(layout.limited), MOVES=int(layout.moves), POINTS=len(points),
        SHIFT=int(s.allowed.all() and np.allclose(s.h, s.h[0])), NONLINEAR=int(nonlinear),
        MAX_SWEEPS=max_sweeps, ITERATIONS=iterations, SCALE=_number(np.float32(scale)),
    )  # fmt: skip
    kept = layout.rows if nonlinear else s.nu
    at = per_point(lambda p: np.concatenate([p.x, p.w, p.sp]))
    spread = np.ptp(at, axis=0)
    tables = dict(
        X0=s.table("X0"), U0=s.table("U0"), UMIN=s.table("U_MIN"), UMAX=s.table("U_MAX"),
        DOWN=s.table("MOVE_DOWN"), UP=s.table("MOVE_UP"), INPUT=layout.input.astype(np.uint8),
        AT=at, NEAR=np.where(spread > 0, 1 / np.where(spread > 0, spread, 1), 0),
        G=per_point(lambda p: _q15(p.gram[np.tril_indices(layout.rows)])),
        LO=per_point(lambda p: fixed(p.lo)), HI=per_point(lambda p: fixed(p.hi)),
        TOL=per_point(lambda p: np.clip(p.tol * scale / FINE, 1, 32767).astype(np.int16)),
        GAIN=per_point(lambda p: p.gain[:kept]),
        OFFSET=np.tile(layout.offset[:kept], (len(points), 1)),
    )  # fmt: skip
    if s.ny:
        tables["FEEDBACK"] = s.table("CV_FEEDBACK").astype(np.uint8)
    functions = []
    if nonlinear:
        if s.np:
            tables["P"] = s.table("P")
        tables.update(
            H=s.h, ALLOWED=s.allowed.astype(np.uint8), BEFORE=np.array(layout.before, np.uint8),
            UTOL=TOLERANCE * _width(s.table("U_MIN"), s.table("U_MAX")),
            PLAN=per_point(lambda p: [p.plan[k, j] for k, j in layout.free]),
            UCOST=s.table("U_COST"), MWEIGHT=s.table("MOVE_WEIGHT"),
        )  # fmt: skip
        # One row where there are no controlled outputs: C has no empty arrays.
        some = max(1, s.ny)
        tables.update(
            RECENTER=np.resize(s.table("CV_RECENTER"), some).astype(np.uint8),
            DECAY=np.resize(np.cumprod(s.table("CV_DECAY"), axis=0), (s.n, some)),
            WEIGHT=np.resize(s.table("CV_WEIGHT"), (s.n, some)),
            CCOST=np.resize(s.table("CV_COST"), (s.n, some)),
        )
        if layout.limited:
            tables["LIMITED"] = np.array(layout.limited, np.uint8)
        functions = [
            f"#define LMPC_PARAMETERS(c) {'(c)->p' if s.np else '0'}",
            *_c_functions(s.text),
        ]
    else:
        largest = per_point(lambda p: np.maximum(np.abs(p.K).max(axis=0), 1e-30))
        tables.update(
            K=np.array([_q15(p.K / size) for p, size in zip(points, largest)]),
            KSIZE=largest, V0=per_point(lambda p: fixed(p.V0)),
            X1=per_point(lambda p: p.path[0]), A=per_point(lambda p: p.A),
            BU=per_point(lambda p: p.BU), U1=per_point(lambda p: p.plan[0]),
        )  # fmt: skip
        if s.ny:
            tables.update(Y0=per_point(lambda p: p.y0), C=per_point(lambda p: p.C),
                          D=per_point(lambda p: p.D))  # fmt: skip
    out = [
        "/* Generated by embedded/uno_r3/build_small.py. Do not edit.",
        f" * States: {', '.join(s.names('STATES'))}",
        f" * Inputs: {', '.join(s.names('INPUTS'))}",
        f" * Controlled outputs: {', '.join(s.names('OUTPUTS')[: s.ny]) or 'none'} */",
        "#include <math.h>\n#include <stdint.h>",
        "#ifdef __AVR__\n#include <avr/pgmspace.h>\n#else\n#define PROGMEM\n#endif",
    ]
    out += [f"#define LMPC_{k} {v}" for k, v in sizes.items()]
    out += [_array(name, t) for name, t in tables.items()]
    return "\n".join(out + functions) + '\n#include "small_mpc.h"\n'


def table_bytes(text):
    """Flash that the tables of a header take."""
    size = {"float": 4, "int32_t": 4, "int16_t": 2, "uint8_t": 1}
    total = 0
    for kind, shape in re.findall(r"const (\w+) LMPC_\w+((?:\[\d+\])+) PROGMEM", text):
        total += size[kind] * int(np.prod([int(v) for v in re.findall(r"\d+", shape)]))
    return total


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


def choose_points(s, layout, set_points, budget, enough=0.01, report=lambda line: None):
    """Points to linearize at, so that the closed loop gives the inputs of the nonlinear
    controller.

    Starts with the state that one ends in, then adds the state where the first inputs planned
    are off the most, until none is off by more than ``enough`` (of the input's range) or the
    tables fill ``budget`` bytes. The set with the least mean difference in closed loop wins."""
    cycles = max(20, s.n)
    wanted, met = drive(s, set_points, cycles)
    width = _width(s.table("U_MIN"), s.table("U_MAX"))
    chosen, best, tried = [Point(s, layout, *met[-1])], None, set()
    while True:
        text = header(s, layout, chosen)
        if best and table_bytes(text) > budget:
            break
        with SmallBoard(text) as b:
            errors = []
            for x, w, sp, plan in met:
                b.reset(x, w)
                errors.append(np.max(np.abs(b.solve(sp).u - plan[0]) / width))
            b.reset(s.table("X0"), s.table("U0"))
            us = closed_loop(b, s, set_points, cycles)[0]
        loop = np.max(np.abs(us - wanted) / width, axis=1).mean()
        report(
            f"{len(chosen)} points: first inputs off by {np.mean(errors):.2%} on average, "
            f"{np.max(errors):.2%} at most; {loop:.2%} on average in closed loop"
        )
        if best is None or loop < best[0]:
            best = loop, list(chosen)
        if np.max(errors) <= enough or len(chosen) == 12:
            break
        worst = next((i for i in np.argsort(errors)[::-1] if i not in tried), None)
        if worst is None:
            break
        tried.add(worst)
        chosen.append(Point(s, layout, *met[worst]))
    return best[1]


DAMPING = 1e-3  # least curvature in pseudo-NMPC, relative to the largest


def generate(
    m, nonlinear=False, set_points=None, points=None, budget=22000, report=None, **options
):
    """C header of a controller for the GEKKO model ``m``.

    ``set_points`` lists the set points to expect, one list of values each (default: the
    model's). The linear controller gets as many operating points as it needs along the way
    through them and as fit into ``budget`` bytes of tables; ``points`` gives them instead, as
    (state, last inputs, set points), or as a function of the :class:`Source`. The nonlinear one
    gets one, at the model's start."""
    with Source(gekko_rust.generate_controller(m)) as s:
        layout = Layout(s)
        damping = DAMPING if nonlinear else 1e-7
        if callable(points):
            points = points(s)
        if points is None and nonlinear:
            sp = set_points[0] if set_points else s.table("SP")
            points = [(s.table("X0"), s.table("U0"), sp)]
        if points is None:
            set_points = set_points or [s.table("SP")]
            chosen = choose_points(s, layout, set_points, budget, report=report or (lambda _: None))
        else:
            chosen = [Point(s, layout, *p, damping=damping) for p in points]
        return header(s, layout, chosen, nonlinear, **options)


def compile_c(folder, simulated):
    """Build the test firmware for ``controller.h`` in ``folder``; return its path."""
    out = Path(folder) / ("firmware.elf" if simulated else "firmware")
    cmd = ["avr-gcc", "-mmcu=atmega328p", "-DF_CPU=16000000UL"] if simulated else ["cc"]
    cmd += ["-std=gnu11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-type-limits"]
    cmd += ["-Wno-unused-function", "-Wno-unused-variable", "-fno-math-errno"]
    cmd += ["-ffunction-sections", "-Wl,--gc-sections", f"-I{folder}", f"-I{HERE}"]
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

    def __exit__(self, *_):
        super().__exit__()
        self._folder.cleanup()


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("model", help="Python file that defines model()")
    a.add_argument("-o", "--output", required=True, help="C header to write")
    a.add_argument("--nonlinear", action="store_true", help="pseudo-NMPC")
    a.add_argument(
        "--set-points", action="append", metavar="A,B", help="set points to expect (repeatable)"
    )
    args = a.parse_args()
    set_points = [[float(v) for v in sp.split(",")] for sp in args.set_points or []]
    model = build_controller.load_model(args.model)
    text = generate(model, args.nonlinear, set_points, report=print)
    Path(args.output).write_text(text, encoding="utf-8", newline="\n")
    if shutil.which("avr-gcc"):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "controller.h").write_text(text, encoding="utf-8")
            size = flash_size(compile_c(tmp, True))
        print(f"flash with the test program: {size} of {FLASH} bytes")


if __name__ == "__main__":
    main()
