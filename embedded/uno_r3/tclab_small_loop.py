"""Closed loop: an Uno R3 controller and the full nonlinear solver on a simulated TCLab.

    python embedded/uno_r3/tclab_small_loop.py [--nonlinear] [--pc]

The simulated lab, its faults and the set points are those of ``examples/tclab_closed_loop.py``.
Each controller has a lab of its own; the comparison is the control quality.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "examples")]
import tclab  # noqa: E402
import tclab_closed_loop as r4  # noqa: E402
from small_board import SmallBoard, flash_size, generate  # noqa: E402


def run(simulated=True, cycles=r4.CYCLES, nonlinear=False, full=True):
    """Dictionary of arrays, one entry per cycle: set points, true sensor temperatures and heaters
    of both loops, solver diagnostics; and ``(flash, controller RAM, stack)``."""
    rows = []
    set_points = [r4.set_points(t) for t in (0, 500, 1300)]
    text = generate(tclab.model(), "pseudo_nmpc" if nonlinear else "linear", set_points)
    with SmallBoard(text, simulated) as board:
        lab, full_lab = r4.Lab(), r4.Lab()
        y = lab.measure()
        start = [y[0], y[1], y[0], y[1]]
        board.reset(start, [0, 0])
        solver = r4.FullSolver(start) if full else None
        for k in range(cycles):
            sp = r4.set_points(lab.t)
            y = lab.measure() if k else y
            r = board.step(sp, y)
            row = dict(sp=sp, t=lab.x[2:].copy(), q=r.u, status=r.status, sweeps=r.iterations,
                       ms=r.instructions / 16000)  # fmt: skip
            if full:
                q = solver.step(sp, full_lab.measure())
                row.update(full_t=full_lab.x[2:].copy(), full_q=q)
                full_lab.advance(q)
            lab.advance(r.u)
            rows.append(row)
        ram, stack, _ = board.memory()
        size = (flash_size(board.program) if simulated else 0, ram, stack)
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}, size


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--pc", action="store_true", help="run the controller as a PC program")
    a.add_argument("--nonlinear", action="store_true", help="pseudo-NMPC")
    args = a.parse_args()
    c, (flash, ram, stack) = run(not args.pc, nonlinear=args.nonlinear)
    print(f"{len(c['q'])} cycles, statuses: {sorted(set(c['status'].tolist()))}")
    for i in range(2):
        rms = [np.sqrt(np.mean((c[t][:, i] - c["sp"][:, i]) ** 2)) for t in ("t", "full_t")]
        apart = np.abs(c["t"][:, i] - c["full_t"][:, i])
        print(
            f"sensor {i + 1}: RMS error {rms[0]:.2f} degC, full solver {rms[1]:.2f} degC; "
            f"temperatures apart by {apart.mean():.2f} on average, {apart.max():.2f} at most"
        )
        # The last ten cycles before each set-point change and at the end: steady operation.
        ends = [k for k in range(1, len(c["sp"])) if (c["sp"][k] != c["sp"][k - 1]).any()]
        for k in [*ends, len(c["sp"])]:
            e = c["t"][k - 10 : k, i] - c["sp"][k - 10 : k, i]
            f = c["full_t"][k - 10 : k, i] - c["sp"][k - 10 : k, i]
            print(f"   settled, cycle {k}: offset {e.mean():+.2f}, full solver {f.mean():+.2f}")
    print(f"sweeps: median {np.median(c['sweeps']):.0f}, largest {c['sweeps'].max()}")
    print(f"time per cycle: median {np.median(c['ms']):.0f} ms, largest {c['ms'].max():.0f} ms")
    print(f"flash {flash} B, controller {ram} B, stack {stack} B")


if __name__ == "__main__":
    main()
