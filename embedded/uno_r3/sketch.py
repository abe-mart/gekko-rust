"""The TCLab sketch on a simulated Uno R3 with a simulated lab, faults included.

    python embedded/uno_r3/sketch.py

Compiles ``tclab_mpc/`` as the Arduino IDE does (with the Arduino core from the Debian package
``arduino-core-avr``, or the folder in ``ARDUINO_AVR``), so that sensor readings, heater duties, serial
port, timing and memory are those of the real program. The lab is that of
``examples/tclab_closed_loop.py``: its parameters differ from the controller's model.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "examples")]
import tclab_closed_loop as r4  # noqa: E402

CORE = Path(os.environ.get("ARDUINO_AVR", "/usr/share/arduino/hardware/arduino/avr"))
SKETCH = HERE / "tclab_mpc"


def compile_sketch(folder, sketch=SKETCH):
    """Build the sketch in ``folder``; return the ELF file."""
    folder = Path(folder)
    main = folder / "sketch.cpp"
    ino = sketch / f"{sketch.name}.ino"
    main.write_text(f'#include <Arduino.h>\n#include "{ino}"\n', encoding="utf-8")
    core = CORE / "cores" / "arduino"
    common = ["-Os", "-w", "-ffunction-sections", "-fdata-sections", "-flto", "-mmcu=atmega328p"]
    common += ["-DF_CPU=16000000L", "-DARDUINO=10819", "-DARDUINO_AVR_UNO", "-DARDUINO_ARCH_AVR"]
    common += [f"-I{core}", f"-I{CORE / 'variants' / 'standard'}"]
    c = ["avr-gcc", *common, "-std=gnu11", "-c"]
    cpp = ["avr-g++", *common, "-std=gnu++11", "-fpermissive", "-fno-exceptions", "-c"]
    cpp += ["-fno-threadsafe-statics"]
    sources = [*core.glob("*.c"), *core.glob("*.cpp"), *core.glob("*.S"), main]
    objects = []
    for s in sources:
        out = folder / f"{s.name}.o"
        tool = cpp if s.suffix == ".cpp" else c
        if s.suffix == ".S":
            tool = ["avr-gcc", *common, "-x", "assembler-with-cpp", "-c"]
        if s == main:
            tool = [f for f in cpp if f != "-w"] + ["-Wall", "-Wextra", "-Werror"]
            tool += ["-Wno-type-limits", "-Wno-unused-function"]
        subprocess.run([*tool, str(s), "-o", str(out)], check=True)
        objects.append(str(out))
    elf = folder / "sketch.elf"
    link = ["-Os", "-w", "-flto", "-fuse-linker-plugin", "-Wl,--gc-sections", "-mmcu=atmega328p"]
    subprocess.run(["avr-gcc", *link, *objects, "-lm", "-o", str(elf)], check=True)
    return elf


class Bench:
    """The board with the sketch, connected to a lab."""

    def __init__(self, sketch=SKETCH):
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        self.elf = compile_sketch(folder, sketch)
        simulator = folder / "simulator"
        cmd = ["cc", "-O2", "-o", simulator, HERE / "sketch_simulator.c", "-lsimavr", "-lelf"]
        subprocess.run(cmd, check=True)
        self._p = subprocess.Popen(
            [simulator, self.elf],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.lab = r4.Lab()
        self.duty = (0.0, 0.0)
        self.log = []  # what the sketch wrote, by line
        self.sp = None
        self.sensors = None  # millivolts, instead of the lab's

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._p.kill()
        self._p.wait()
        self._p.stdin.close()
        self._p.stdout.close()
        self._folder.cleanup()

    def second(self, text=""):
        """One second, after typing ``text``. Returns the lines written."""
        return [line.strip() for line in self.step(1000, text).splitlines() if line.strip()]

    def step(self, ms, text=""):
        """Some milliseconds, after typing ``text`` and a newline. Returns what was written."""
        noisy = self.lab.x[2:] + self.lab.rng.normal(0, 0.15, 2)
        mv = self.sensors or (500 + 10 * noisy)
        self._p.stdin.write(f"{ms} {mv[0]:.0f} {mv[1]:.0f} {text}\n")
        self._p.stdin.flush()
        written = ""
        while not (line := self._p.stdout.readline()).startswith("= "):
            if not line:
                raise RuntimeError("the simulated chip stopped")
            written += line
        written = written[:-1]  # the simulator's own newline
        *duty, sp = line[1:].split()
        self.duty, self.sp = tuple(map(float, duty)), int(sp)
        # What the shield turns a duty into, in percent of the model's heaters.
        self.lab.advance((self.duty[0] * 255 / 2, self.duty[1] * 255), ms / 1000)
        self.log += [part.strip() for part in written.splitlines() if part.strip()]
        return written

    def run(self, seconds):
        return [line for _ in range(int(seconds)) for line in self.second()]

    def free_ram(self):
        """Bytes between the variables and the deepest stack so far."""
        symbols = subprocess.run(
            ["avr-nm", str(self.elf)], capture_output=True, text=True, check=True
        ).stdout
        end = next(line.split()[0] for line in symbols.splitlines() if line.endswith(" __bss_end"))
        return self.sp - (int(end, 16) & 0xFFFF)


def rows(lines):
    """The numbers of the cycles among the lines written."""
    return np.array([[float(v) for v in x.split(",")] for x in lines if x[0].isdigit()])


def main():
    with Bench() as b:
        b.run(3)
        b.second("g")
        for seconds, command in ((499, ""), (800, "s 40 45"), (200, "s 55 35")):
            b.second(command)
            b.run(seconds - 1)
        print("\n".join(b.log))
        size = subprocess.run(["avr-size", str(b.elf)], capture_output=True, text=True).stdout
        print(size, f"RAM never used: {b.free_ram()} bytes")


if __name__ == "__main__":
    main()
