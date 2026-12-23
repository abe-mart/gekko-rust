"""Size and work of every example controller on the emulated Arduino Uno R4 (Markdown table).

    python embedded/measure.py

"First solve" starts from nothing; "later cycles" are 25 cycles in closed loop with an exact
model, each started from the previous plan. Instruction counts come from QEMU, which does not
model time: how long an instruction takes on the real chip is not known here.
"""

import statistics
import subprocess
import tempfile
from pathlib import Path

import gekko_rust
from build_controller import ROOT, Board, load_model


def image_size(program):
    """Bytes of flash: code, constants and the initial values of static data."""
    out = subprocess.run(
        ["llvm-size", str(program)], capture_output=True, text=True, check=True
    ).stdout
    text, data = out.splitlines()[1].split()[:2]
    return int(text) + int(data)


def main():
    print("| Model | States × inputs × steps | Flash | Controller RAM | Peak stack ", end="")
    print("| First solve | Later cycles, median (largest) |")
    print("|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as tmp:
        for path in sorted((ROOT / "examples").glob("*.py")):
            if path.stem.endswith("_closed_loop"):
                continue
            m = load_model(path)
            source = Path(tmp) / f"{path.stem}.rs"
            source.write_text(gekko_rust.generate_controller(m), encoding="utf-8")
            text = source.read_text(encoding="utf-8")

            def constant(name):
                return int(text.split(f"pub const {name}: usize = ")[1].split(";")[0])

            sp = [v.SP for v in m._variables if type(v).__name__ == "GK_CV" and v.STATUS == 1]
            states = text.split("pub const STATES")[1].split("= [")[1].split("]")[0]
            states = [s.strip(' "') for s in states.split(",")]
            cvs = [v.name for v in m._variables if type(v).__name__ == "GK_CV" and v.STATUS == 1]
            with Board(source, emulated=True) as b:
                flash = image_size(b.program)
                first = b.solve(sp)
                later = []
                for _ in range(26):
                    x = b.state()
                    later.append(b.step(sp, [x[states.index(c)] for c in cvs]))
                ram, stack, _ = b.memory()
            work = [r.instructions / 1e6 for r in later[1:]]
            its = [r.iterations for r in later[1:]]
            ok = {r.status for r in later} | {first.status}
            print(
                f"| `{path.stem}` | {constant('NX')} × {constant('NU')} × {constant('N')} "
                f"| {flash / 1024:.0f} KiB | {ram / 1024:.1f} KiB | {stack / 1024:.1f} KiB "
                f"| {first.instructions / 1e6:.2f} M ({first.iterations} it.) "
                f"| {statistics.median(work):.2f} M ({max(work):.2f} M, {max(its)} it.) |"
                + ("" if ok == {"converged"} else f" {sorted(ok)}")
            )


if __name__ == "__main__":
    main()
