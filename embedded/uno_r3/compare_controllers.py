"""Size, speed and closed-loop quality of the Uno R3 controllers on a simulated ATmega328P.

    python embedded/uno_r3/compare_controllers.py [model ...]

Each controller runs its own loop on the example's nonlinear model, without model error and with
the states measured; the full nonlinear controller of the Uno R4 (PC build) is the reference. "Input difference" is the
difference between their inputs, cycle by cycle, relative to the input's range. Clock cycles come
from simavr, which models the chip's instruction times.
"""

import argparse
import re

import numpy as np
from build_small import (
    HERE,
    SmallBoard,
    Source,
    build_controller,
    closed_loop,
    drive,
    flash_size,
    generate,
)

import gekko_rust

# Set points beyond the model's own, for the examples that hold a set point.
SET_POINTS = {
    "tclab": [[50, 40], [40, 45], [55, 35]],
    "quad_tank": [[15, 14], [12, 11]],
    "cstr": [[350]],
}
KINDS = {
    "linear, one model": dict(budget=0),
    "linear, switched": dict(),
    "pseudo-NMPC": dict(nonlinear=True),
}
CYCLES = 30  # per set point


def compare(name):
    """One line per controller for an example."""
    path = HERE.parent / "examples" / f"{name}.py"
    lines = []
    with Source(gekko_rust.generate_controller(build_controller.load_model(path))) as s:
        set_points = SET_POINTS.get(name, [s.table("SP").tolist()])
        width = s.table("U_MAX") - s.table("U_MIN")
        full, met = drive(s, set_points, CYCLES)
        for kind, options in KINDS.items():
            text = generate(build_controller.load_model(path), set_points=set_points, **options)
            points = re.search(r"LMPC_POINTS (\d+)", text)[1]
            with SmallBoard(text, simulated=True) as b:
                us, _, results = closed_loop(b, s, set_points, CYCLES)
                ram, stack, _ = b.memory()
                flash = flash_size(b.program)
            error = np.max(np.abs(us - full) / width, axis=1)
            ms = np.array([r.instructions for r in results]) / 16000
            status = [r.status for r in results]
            count = ", ".join(f"{status.count(v)} {v}" for v in sorted(set(status)))
            lines.append(
                f"| `{name}` | {kind} | {points} | {flash / 1024:.1f} | {ram} + {stack} "
                f"| {np.median(ms):.0f} ({ms.max():.0f}) | {error.mean():.2%} ({error.max():.1%}) "
                f"| {count} |"
            )
        if len(met) < len(full):
            lines.append(f"  (the full controller converged in {len(met)} of {len(full)} cycles)")
    return lines


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("model", nargs="*")
    names = a.parse_args().model or ["tclab", "quad_tank", "cstr", "cart_pole", "fed_batch"]
    print("| Model | Controller | Linear models | Flash, KiB | RAM + stack, B ", end="")
    print("| ms per cycle, median (largest) | Input difference, mean (largest) | Status |")
    print("|---|---|---|---|---|---|---|---|")
    for name in names:
        print("\n".join(compare(name)), flush=True)


if __name__ == "__main__":
    main()
