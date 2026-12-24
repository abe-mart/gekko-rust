"""The Embedded Control Studio: sketches generated from a drawn board, built with the Arduino core and
run on a simulated Uno R3 with simulated plants. See studio/README.md.

Needs what test_tclab_sketch.py needs, and Node.js. Starts programs, so it cannot use ``no_apmonitor``.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "python/gekko_rust/studio"
CORE = Path(os.environ.get("ARDUINO_AVR", "/usr/share/arduino/hardware/arduino/avr"))
if not (
    all(shutil.which(p) for p in ("node", "cc", "avr-gcc"))
    and Path("/usr/include/simavr").is_dir()
    and CORE.is_dir()
):
    pytest.skip("Node.js, avr-gcc, simavr or the Arduino core missing", allow_module_level=True)
pytest.importorskip("scipy")

sys.path.insert(0, str(ROOT / "studio/tools"))
import bench  # noqa: E402

MEASURED = json.loads((STUDIO / "web/measurements.json").read_text(encoding="utf-8"))


def test_rules_of_the_page():
    subprocess.run(["node", "--test", str(ROOT / "studio/tests/check.test.mjs")], check=True)


@pytest.mark.parametrize("name", ["single_heater", "quad_tank", "motor_speed"])
def test_generated_sketch_controls_its_plant(name):
    with bench.Bench(name, bench.CATALOG[name]["steps"][0], "linear") as b:
        b.run(3)
        assert b.inputs().max() == 0  # nothing runs before the start
        b.step("g")
        b.run(b.cycles)
        sp = [o["sp"] for o in b.model["outputs"]]
        tolerance = [0.03 * (o["sp_max"] - o["sp_min"]) for o in b.model["outputs"]]
        assert (np.abs(b.measured(b.x) - sp) < tolerance).all()
        # The set point changes on command, and one outside the limits does not get through.
        new = [o["sp"] - 3 for o in b.model["outputs"]]
        b.step("s " + " ".join(map(str, new)))
        b.step("s " + " ".join(["1000"] * len(new)))
        b.run(2)
        assert b.rows()[-1, 1 : 1 + len(new)].tolist() == new
        assert "# not a set point in range" in b.log
        b.step("x")
        b.step()
        assert b.inputs().max() == 0


@pytest.mark.parametrize(
    ("millivolts", "why"),
    [(0, "makes no sense"), (3300, "makes no sense"), (1300, "above its limit")],
)
def test_a_bad_reading_switches_off(millivolts, why):
    with bench.Bench("single_heater", 10, "linear") as b:
        b.run(1)
        b.step("g")
        b.run(2)
        assert b.inputs().max() > 0
        b.fault = {"A0": millivolts}
        b.run(2)
        assert b.inputs().max() == 0
        assert why in b.log[-1]


def test_every_device_builds_within_the_estimate(tmp_path):
    wiring = [
        {"type": "hcsr04", "signal": "h1", "pins": {"trigger": "D7", "echo": "D8"}},
        {"type": "tmp36", "signal": "h2", "pins": {"signal": "A3"}},
        {"type": "hbridge", "signal": "v1", "pins": {"speed": "D10", "direction": "D12"}},
        {"type": "pwm", "signal": "v2", "pins": {"signal": "D11"}},
        {"type": "led", "signal": None, "pins": {"signal": "D13"}},
    ]
    devices = [{"id": f"d{i}", "params": {}, **w} for i, w in enumerate(wiring)]
    ino = bench.generate_sketch("quad_tank", devices=devices)
    _, flash, ram = bench.compile_sketch(tmp_path, ino, bench.header("quad_tank", 8, "rti"))
    usual = MEASURED["controllers"]["quad_tank/8/rti"]["avr"]
    extra = sum(MEASURED["devices"][w["type"]]["flash"] for w in wiring)
    assert abs(flash - usual["flash"] - extra) < 700
    assert abs(ram - usual["ram"]) < 16


@pytest.mark.parametrize("name", bench.CATALOG)
def test_measurements_are_current(name, tmp_path):
    """Sizes in measurements.json; if this fails, run studio/tools/measure_controllers.py."""
    steps = bench.CATALOG[name]["steps"][0]
    built = bench.compile_sketch(
        tmp_path, bench.generate_sketch(name), bench.header(name, steps, "rti")
    )
    old = MEASURED["controllers"][f"{name}/{steps}/rti"]["avr"]
    assert built[1:] == pytest.approx((old["flash"], old["ram"]), abs=300)


R4_STUB = """
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
struct __FlashStringHelper;
#define F(s) reinterpret_cast<const __FlashStringHelper *>(s)
#define constrain(x, a, b) ((x) < (a) ? (a) : (x) > (b) ? (b) : (x))
enum { LOW, HIGH, INPUT = 0, OUTPUT, AR_EXTERNAL = 2, A0 = 14, A1, A2, A3, A4, A5 };
int analogRead(int); void analogWrite(int, int); void analogReference(int);
void pinMode(int, int); void digitalWrite(int, int); uint32_t millis();
struct Port {
    void begin(long); int available(); int read();
    template <class T> void print(T); template <class T> void println(T);
};
extern Port Serial;
"""


@pytest.mark.skipif(not shutil.which("arm-none-eabi-g++"), reason="no Arm compiler")
@pytest.mark.parametrize("name", bench.CATALOG)
def test_r4_sketch_compiles_against_a_stub(name, tmp_path):
    """Not the R4's real Arduino core: this only finds errors in the generated C++."""
    (tmp_path / "Arduino.h").write_text(R4_STUB)
    (tmp_path / "WDT.h").write_text(
        "struct Dog { int begin(uint32_t); void refresh(); };\nextern Dog WDT;\n"
    )
    steps = bench.CATALOG[name]["steps"][0]
    (tmp_path / "controller.h").write_text(bench.header(name, steps, "rti"))
    ino = bench.generate_sketch(name, board="uno_r4")
    (tmp_path / "mpc.cpp").write_text('#include "Arduino.h"\n' + ino)
    cmd = [
        "arm-none-eabi-g++",
        "-mcpu=cortex-m4",
        "-mthumb",
        "-std=gnu++17",
        "-fsyntax-only",
        f"-I{tmp_path}",
    ]
    subprocess.run([*cmd, "-Wall", "-Wno-unused", str(tmp_path / "mpc.cpp")], check=True)
