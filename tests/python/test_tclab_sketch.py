"""The Arduino sketch for a TCLab (embedded/uno_r3/tclab_mpc), compiled with the Arduino core and run
on a simulated Uno R3 with a simulated lab on its pins.

Needs cargo, a C compiler, avr-gcc, avr-libc, libsimavr-dev, libelf-dev and arduino-core-avr. One
test needs the Python package tclab. Starts
programs, so it cannot use ``no_apmonitor``.
"""

import importlib.metadata
import importlib.util
import os
import shutil
import sys
import types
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
        assert b.log == []  # tclab would take a greeting for an answer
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
    # The pins carry the logged percentages, with the shield's scaling. analogWrite(n) is on for
    # n + 1 of 256 counts at pin 5, and n is rounded.
    np.testing.assert_allclose(np.array(b.duty) * [127.5, 255], r[-1, 5:7], atol=1.6)
    assert b.free_ram() > 60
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
    begin = "if (!line[0]) return;"
    assert text.count(begin) == 1
    hang = begin + "\n    if (line[0] == 'h') while (true) {}"
    ino.write_text(text.replace(begin, hang), encoding="utf-8")
    with sketch.Bench(copy) as b:
        b.run(1)
        b.second("g")
        b.second("h")
        b.run(2)
        assert min(b.duty) > 0.1
        b.run(4)
        assert b.duty == (0, 0)
        assert b.second("MPC")[-1] == "0"


class Port:
    """The serial port of a bench, as ``serial.Serial``; reading waits in simulated time."""

    def __init__(self, bench, timeout):
        self.bench, self.timeout, self.received = bench, timeout, ""

    def advance(self, seconds, text=""):
        self.received += self.bench.step(round(seconds * 1000), text)

    def write(self, data):
        text = data.decode()
        assert text.endswith("\r\n")
        self.advance(0.01, text[:-1])

    def readline(self):
        waited = 0
        while "\n" not in self.received and waited < self.timeout:
            self.advance(0.05)
            waited += 0.05
        line, newline, self.received = self.received.partition("\n")
        return (line + newline).replace("\n", "\r\n").encode()

    def flush(self):
        pass

    def isOpen(self):
        return True

    def close(self):
        pass


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_simulator
def test_the_python_package_works_with_the_sketch(bench, monkeypatch):
    """The real ``tclab``, on a port that leads to the simulated board, in simulated time."""
    if not REQUIRED:
        pytest.importorskip("serial")
    # examples/tclab.py has the name of the package.
    folder = Path(importlib.metadata.distribution("tclab").locate_file("tclab"))
    monkeypatch.setitem(sys.modules, "tclab", None)
    spec = importlib.util.spec_from_file_location("tclab", folder / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "tclab", package)
    spec.loader.exec_module(package)
    module = sys.modules["tclab.tclab"]

    port = Port(bench, 2)
    clock = types.SimpleNamespace(time=lambda: bench.lab.t, sleep=port.advance)
    monkeypatch.setattr(module, "find_arduino", lambda port="": ("simulated", "Arduino Uno"))
    monkeypatch.setattr(module.serial, "Serial", lambda **_: port)
    monkeypatch.setattr(module, "time", clock)

    with package.TCLab() as lab:
        assert lab.baud == 115200  # not the fallback after a wrong answer
        assert lab.version == "TCLab MPC firmware 1.0"
        assert abs(lab.T1 - 21) < 2 and abs(lab.T2 - 21) < 2
        assert (lab.Q1(0.5), lab.Q2(120), lab.LED(50)) == (0.5, 100, 50)
        lab.P1 = 255
        assert lab.P1 == 255
        lab.Q1(100)
        port.advance(1)
        np.testing.assert_allclose(bench.duty, [1, 100 / 255], atol=0.01)
        assert lab.scan()[2:] == (100, 100)
        bench.sensors = (1300, 730)  # the temperature limit also holds for heating by hand
        port.advance(1.5)
        bench.sensors = None
        assert lab.scan()[2:] == (0, 0)
        assert lab.send_and_receive("MPC", int) == -2
    assert port.received == ""

    example = load("run_from_python", sketch.SKETCH / "run_from_python.py")
    monkeypatch.setattr(example, "time", clock)
    rows = np.array(example.run([(100, 45, 40), (30, 90, 30)]))
    assert rows[-1, 1:3].tolist() == [65, 30]  # limited by the board
    assert rows[9, 3:5].min() > 35  # under way; settling is tested above
    port.advance(1)
    assert bench.duty == (0, 0)
    assert bench.free_ram() > 60

    with example.MPCLab() as lab:
        assert lab.set_points(60, 60) == (60, 60)
        assert lab.start() == 1
        port.advance(1)  # the first cycle, without a plan to start from, takes most of it
        port.advance(1)  # `duty` is that of the last call
        assert min(bench.duty) > 0.1
        assert lab.Q1(30) == 30  # takes over
        assert lab.state == 0
        assert lab.scan()[2:] == (30, 0)
        assert lab.start() == 1
        assert lab.stop() == 0
        assert lab.scan()[2:] == (0, 0)
        bench.sensors = (0, 730)
        assert lab.start() == -1
    assert not any(line.startswith("#") for line in bench.log)
