"""The Arduino sketch for a TCLab (embedded/uno_r3/tclab_mpc), compiled with the Arduino core and run
on a simulated Uno R3 with a simulated lab on its pins.

Needs cargo, a C compiler, avr-gcc, avr-libc, libsimavr-dev, libelf-dev and arduino-core-avr. Starts
programs, so it cannot use ``no_apmonitor``.
"""

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

EMBEDDED = Path(__file__).resolve().parents[2] / "embedded"
sys.path[:0] = [str(EMBEDDED), str(EMBEDDED / "examples"), str(EMBEDDED / "uno_r3")]

REQUIRED = bool(os.environ.get("GEKKO_REQUIRE_EMULATOR"))
if not REQUIRED and not (shutil.which("cargo") and shutil.which("cc")):
    pytest.skip("cargo or a C compiler missing", allow_module_level=True)

import gekko_rust  # noqa: E402
import sketch  # noqa: E402
import tclab  # noqa: E402

needs_simulator = pytest.mark.skipif(
    not REQUIRED
    and not (
        shutil.which("avr-gcc") and Path("/usr/include/simavr").is_dir() and sketch.CORE.is_dir()
    ),
    reason="avr-gcc, simavr or the Arduino core missing",
)


@pytest.fixture
def bench():
    with sketch.Bench() as b:
        b.run(2)
        assert b.log[0].startswith("# TCLab MPC ready")
        yield b


def test_the_committed_controller_is_the_generated_one():
    text = gekko_rust.generate_controller(tclab.model(), "uno_r3")
    assert text == (sketch.SKETCH / "controller.h").read_text(encoding="utf-8")


@needs_simulator
def test_reaches_the_set_points_on_time_and_within_memory(bench):
    b = bench
    b.run(5)
    assert b.duty == (0, 0)  # nothing heats before the start
    b.second("g")
    b.run(218)
    b.second("s 40 45")
    b.run(2)  # the cycle at 220 s falls into the first of these
    r = sketch.rows(b.log)
    assert len(r) == 23
    np.testing.assert_allclose(np.diff(r[:, 0]), 10, atol=0.02)  # no drift
    assert np.abs(r[15:, 3:5] - [50, 40]).max() < 1.0  # settled after 150 s
    assert set(r[:, 7]) <= {0, 1}
    assert r[:, 8].max() < 1000
    # The pins carry the logged percentages, with the shield's scaling.
    np.testing.assert_allclose(np.array(b.duty) * [127.5, 255], r[-1, 5:7], atol=1)
    assert b.free_ram() > 80
    b.run(10)
    assert sketch.rows(b.log)[-1, 1:3].tolist() == [40, 45]


@needs_simulator
@pytest.mark.parametrize(
    ("sensors", "why"),
    [((0, 730), "makes no sense"), ((730, 3300), "makes no sense"), ((1300, 730), "too hot")],
)
def test_a_bad_reading_turns_the_heaters_off(bench, sensors, why):
    b = bench
    b.second("g")
    b.run(3)
    assert min(b.duty) > 0.1
    b.sensors = sensors  # between two cycles: must not wait for the next one
    b.run(2)
    assert why in b.log[-1]
    b.sensors = None
    b.run(12)
    assert b.duty == (0, 0)  # and they stay off


@needs_simulator
def test_commands(bench):
    b = bench
    b.sensors = (0, 0)
    assert "makes no sense" in b.second("g")[-1]
    b.sensors = None
    for bad in ("s 90 40", "s 40", "s", "s nan 40", "hello", "s 40 " + 40 * "9"):
        assert b.second(bad)[-1].startswith("#"), bad
    assert b.duty == (0, 0)
    assert b.second("g")[-1].split(",")[1:3] == ["50.00", "40.00"]
    b.second("x")
    b.run(1)
    assert b.duty == (0, 0)


@needs_simulator
def test_a_hanging_program_restarts_with_the_heaters_off(tmp_path):
    copy = tmp_path / "tclab_mpc"
    shutil.copytree(sketch.SKETCH, copy)
    ino = copy / "tclab_mpc.ino"
    text = ino.read_text(encoding="utf-8")
    hang = "if (line[0] == 'h') while (true) {}\n    if (line[0] == 'g' && !running) {"
    assert text.count("if (line[0] == 'g' && !running) {") == 1
    ino.write_text(text.replace("if (line[0] == 'g' && !running) {", hang), encoding="utf-8")
    with sketch.Bench(copy) as b:
        b.run(1)
        b.second("g")
        b.second("h")
        b.run(2)
        assert min(b.duty) > 0.1
        b.run(4)
        assert b.log[-1].startswith("# TCLab MPC ready")
        assert b.duty == (0, 0)
