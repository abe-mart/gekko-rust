"""Size and speed of the linear controller for every example on a simulated ATmega328P.

    python embedded/uno_r3/measure.py

The clock cycles come from simavr, which models the chip's instruction times. "Later cycles" are 25
cycles in closed loop with the linear model itself, each started from the previous solution. "First
move" compares the first solve with the full nonlinear solver, relative to the input's range.
"""

import statistics

from build_linear import HERE, LinearBoard, flash_size, generate
from build_controller import load_model

import gekko_rust

MODELS = {
    "tclab": "steady",
    "cstr": "steady",
    "quad_tank": "steady",
    "cart_pole": "steady",
    "fed_batch": "start",
}


def main():
    print(
        "| Model | Flash | RAM: controller + stack | First solve | Later, median (largest) ", end=""
    )
    print("| First move error | Statuses |\n|---|---|---|---|---|---|---|")
    for name, at in MODELS.items():
        m = load_model(HERE.parent / "examples" / f"{name}.py")
        sp = [v.SP for v in m._variables if type(v).__name__ == "GK_CV" and v.STATUS == 1]
        cvs = [v.name for v in m._variables if type(v).__name__ == "GK_CV" and v.STATUS == 1]
        text = generate(m, at)
        states = text.split("States: ")[1].split("\n")[0].split(", ")
        with LinearBoard(text, simulated=True) as b:
            flash = flash_size(b.program)
            first = b.solve(sp)
            later = []
            for _ in range(25):
                x = b.state()
                later.append(b.step(sp, [x[states.index(c)] for c in cvs]))
            ram, stack, _ = b.memory()
        gekko_rust.solve(m, disp=False)
        inputs = [p for p in m._parameters if type(p).__name__ == "GK_MV"]
        error = max(abs(p.value[1] - u) / (p.UPPER - p.LOWER) for p, u in zip(inputs, first.u))
        ms = [r.instructions / 16000 for r in later]
        count = {s: [r.status for r in later].count(s) for s in {r.status for r in later}}
        print(
            f"| `{name}` | {flash / 1024:.1f} KiB | {ram} + {stack} B "
            f"| {first.instructions / 16000:.0f} ms ({first.iterations} sweeps, {first.status}) "
            f"| {statistics.median(ms):.0f} ms ({max(ms):.0f} ms) | {error * 100:.2g} % "
            f"| {', '.join(f'{n} {s}' for s, n in count.items())} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
