"""Closed loop: the generated TCLab controller against a simulated TCLab and the full solver.

    python embedded/examples/tclab_closed_loop.py [--pc] [--csv trace.csv]

The simulated lab differs from the controller's model on purpose (heat losses, heater gains, sensor
lag, ambient temperature), its sensors have noise and the Uno's 10-bit resolution, and a fan
switches on part-way. Three things run on it:

* the controller, on an emulated Uno R4 (or as a PC program with ``--pc``), in the loop;
* the full solver given the same measurements, to compare the two cycle by cycle;
* the full solver in a loop of its own, to compare the control quality.
"""

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import gekko_rust

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import tclab  # noqa: E402
from build_controller import Board  # noqa: E402

STEP = 10.0  # s
CYCLES = 150
FAN_ON = 1000.0  # s


class Lab:
    """A TCLab whose parameters the controller does not know."""

    def __init__(self, seed=1):
        self.x = np.full(4, 21.0)  # ambient temperature of the simulated room
        self.t = 0.0
        self.rng = np.random.default_rng(seed)

    def _rhs(self, _t, x, q, fan):
        u, es, area, area12 = 12.0 * (1.4 if fan else 1.0), 0.9 * 5.67e-8, 1e-3, 2e-4
        k1, k2, ka = x[0] + 273.15, x[1] + 273.15, 21.0 + 273.15
        q12 = u * area12 * (k2 - k1) + es * area12 * (k2**4 - k1**4)
        d1 = u * area * (ka - k1) + es * area * (ka**4 - k1**4) + q12 + 0.0115 * q[0]
        d2 = u * area * (ka - k2) + es * area * (ka**4 - k2**4) - q12 + 0.0070 * q[1]
        return [d1 / 2.2, d2 / 2.2, (x[0] - x[2]) / 20, (x[1] - x[3]) / 20]

    def measure(self):
        noisy = self.x[2:] + self.rng.normal(0, 0.15, 2)
        lsb = 330 / 1024  # 3.3 V reference, 10 bits, 10 mV per degree
        return (np.round((noisy + 50) / lsb) * lsb - 50).tolist()

    def advance(self, q, step=STEP):
        q = np.clip(q, 0, 100)
        fan = self.t >= FAN_ON
        s = solve_ivp(self._rhs, (0, step), self.x, args=(q, fan), rtol=1e-8, atol=1e-8)
        self.x = s.y[:, -1]
        self.t += step


def set_points(t):
    if t < 500:
        return [50.0, 40.0]
    return [40.0, 45.0] if t < 1300 else [55.0, 35.0]


class FullSolver:
    """The same GEKKO model solved by gekko_rust in double precision, cycle after cycle."""

    def __init__(self, start):
        self.m = tclab.model()
        self.m.options.RTOL = self.m.options.OTOL = 1e-8
        byname = {v.name: v for v in [*self.m._parameters, *self.m._variables]}
        self.q = [byname["q1"], byname["q2"]]
        self.tc = [byname["tc1"], byname["tc2"]]
        for name, v in zip(("th1", "th2", "tc1", "tc2"), start):
            byname[name].value = v
        self.first = True

    def step(self, sp, y):
        for tc, s, v in zip(self.tc, sp, y):
            tc.SP = s
            if not self.first:
                tc.MEAS = v
        self.first = False
        gekko_rust.solve(self.m, disp=False)
        assert self.m._rust_result.success, self.m._rust_result.message
        return [q.value[1] for q in self.q]


def run(emulated=True, cycles=CYCLES):
    """One row per cycle: time, set points, true temperatures, inputs of the three, diagnostics."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "tclab.rs"
        source.write_text(gekko_rust.generate_controller(tclab.model()), encoding="utf-8")
        rows = []
        with Board(source, emulated) as board:
            lab, own_lab = Lab(), Lab()
            y = lab.measure()
            start = [y[0], y[1], y[0], y[1]]
            board.reset(start, [0, 0])
            same, own = FullSolver(start), FullSolver(start)
            for k in range(cycles):
                sp = set_points(lab.t)
                if k:
                    y = lab.measure()
                    own_y = own_lab.measure()
                else:
                    own_y = own_lab.measure()
                r = board.step(sp, y)
                u_same, u_own = same.step(sp, y), own.step(sp, own_y)
                rows.append(
                    dict(
                        t=lab.t,
                        sp1=sp[0],
                        sp2=sp[1],
                        t1=lab.x[2],
                        t2=lab.x[3],
                        q1=r.u[0],
                        q2=r.u[1],
                        full_same_q1=u_same[0],
                        full_same_q2=u_same[1],
                        full_own_t1=own_lab.x[2],
                        full_own_t2=own_lab.x[3],
                        full_own_q1=u_own[0],
                        full_own_q2=u_own[1],
                        status=r.status,
                        iterations=r.iterations,
                        instructions=r.instructions,
                    )
                )
                lab.advance(r.u)
                own_lab.advance(u_own)
            memory = board.memory()
    return rows, memory


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--pc", action="store_true", help="run the controller as a PC program")
    a.add_argument("--csv", help="write the trace to this file")
    args = a.parse_args()
    rows, memory = run(emulated=not args.pc)
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
    same = max(np.abs(col[q] - col[f"full_same_{q}"]).max() for q in ("q1", "q2"))
    print(f"{len(rows)} cycles, statuses: {sorted(set(col['status']))}")
    print(f"largest heater difference from the full solver, same measurements: {same:.2g} %")
    for i in "12":
        ours = np.sqrt(np.mean((col[f"t{i}"] - col[f"sp{i}"]) ** 2))
        full = np.sqrt(np.mean((col[f"full_own_t{i}"] - col[f"sp{i}"]) ** 2))
        print(f"sensor {i} RMS error: {ours:.4f} degC, full solver in its own loop {full:.4f} degC")
    it, ins = col["iterations"], col["instructions"]
    print(f"iterations: median {np.median(it):.0f}, largest {it.max()}")
    print(f"instructions per solve: median {np.median(ins):.0f}, largest {ins.max()}")
    print(f"controller {memory[0]} B, deepest stack {memory[1]} B of {memory[2]} B")


if __name__ == "__main__":
    main()
