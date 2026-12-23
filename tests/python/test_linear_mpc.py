"""The linear controller for the Arduino Uno R3 (docs/numerical/linear-mpc-uno-r3.md): against the
full solver on linear models, where the two must agree, and in closed loop on a simulated TCLab.

Needs cargo and a C compiler; simulation also needs avr-gcc, avr-libc and libsimavr-dev. Tests
that lack a tool are skipped, unless GEKKO_REQUIRE_EMULATOR is set (CI). They start compilers and
simulators, so they cannot use ``no_apmonitor``; the full solver's own tests cover that path.
"""

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

EMBEDDED = Path(__file__).resolve().parents[2] / "embedded"
sys.path[:0] = [str(EMBEDDED), str(EMBEDDED / "examples"), str(EMBEDDED / "uno_r3")]

pytest.importorskip("scipy")
REQUIRED = bool(os.environ.get("GEKKO_REQUIRE_EMULATOR"))
if not REQUIRED and not (shutil.which("cargo") and shutil.which("cc")):
    pytest.skip("cargo or a C compiler missing", allow_module_level=True)

import compare_linear  # noqa: E402
import tclab  # noqa: E402
import tclab_linear_loop  # noqa: E402
from build_linear import FLASH, RAM, LinearBoard, generate  # noqa: E402

needs_simulator = pytest.mark.skipif(
    not REQUIRED and not (shutil.which("avr-gcc") and Path("/usr/include/simavr").is_dir()),
    reason="avr-gcc or simavr missing",
)


@pytest.fixture(autouse=True)
def quick_builds(monkeypatch):
    """The Rust program only evaluates the model here."""
    monkeypatch.setenv("CARGO_PROFILE_RELEASE_LTO", "off")
    monkeypatch.setenv("CARGO_PROFILE_RELEASE_OPT_LEVEL", "0")


# Limits on inputs, moves and outputs, uneven grids, blocked moves, reference trajectories, user
# objectives; 25 has no feasible solution.
@pytest.mark.parametrize("seed", [0, 1, 5, 7, 14, 23, 25, 36, 43, 50])
def test_agrees_with_the_full_solver_on_linear_models(seed):
    line, ok = compare_linear.compare(seed)
    assert ok, line


@needs_simulator
def test_tclab_on_a_simulated_uno_r3():
    c, (flash, ram, stack) = tclab_linear_loop.run(simulated=True)
    assert flash < FLASH / 2
    assert ram + stack < RAM / 2
    assert set(c["status"].tolist()) == {"converged"}
    assert c["ms"].max() < 1000  # of the 10 s between two cycles
    assert np.abs(c["t"] - c["full_t"]).max() < 0.3  # degC, against the nonlinear controller
    assert c["q"].min() >= 0 and c["q"].max() <= 100
    assert np.abs(np.diff(c["q"], axis=0)).max() < 50.01  # DMAX


@needs_simulator
def test_the_chip_computes_what_the_pc_does():
    text = generate(tclab.model())
    with LinearBoard(text) as pc, LinearBoard(text, simulated=True) as chip:
        for y in ([23.0, 23.0], [30.0, 26.0], [41.0, 33.0]):
            a, b = pc.step([50, 40], y), chip.step([50, 40], y)
            assert a.status == b.status == "converged"
            assert np.allclose(a.u, b.u, atol=1e-3)
            assert b.instructions > 0


def test_bad_measurements_repeat_the_last_inputs():
    with LinearBoard(generate(tclab.model())) as b:
        u = b.step([50, 40], [23, 23]).u
        r = b.step([50, 40], [float("nan"), 23])
        assert (r.status, r.u) == ("invalid", u)
        assert b.step([50, 40], [30, 26]).status == "converged"
