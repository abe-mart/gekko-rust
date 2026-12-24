"""The controllers for the Arduino Uno R3 (docs/numerical/small-mpc-uno-r3.md): against the full
solver on random models, and in closed loop on a simulated TCLab and an unstable pendulum.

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

import gekko_rust  # noqa: E402

pytest.importorskip("scipy")
REQUIRED = bool(os.environ.get("GEKKO_REQUIRE_EMULATOR"))
if not REQUIRED and not (shutil.which("cargo") and shutil.which("cc")):
    pytest.skip("cargo or a C compiler missing", allow_module_level=True)

import compare_controllers  # noqa: E402
import compare_small  # noqa: E402
import cstr  # noqa: E402
import tclab  # noqa: E402
import tclab_small_loop  # noqa: E402
from build_small import FLASH, RAM, SmallBoard, closed_loop, drive, generate  # noqa: E402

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
# objectives; 25 has no feasible solution, and needs more sweeps than a byte can count.
@pytest.mark.parametrize("kind", ["linear", "pseudo"])
@pytest.mark.parametrize("seed", [0, 1, 5, 7, 14, 23, 25, 36, 43, 50])
def test_agrees_with_the_full_solver_on_linear_models(kind, seed):
    outcome, line = compare_small.compare(kind, seed)
    assert outcome == ("unsolved" if seed == 25 else "agree"), line


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 6, 7, 8, 9, 10])
def test_pseudo_nmpc_finds_the_nonlinear_solution(seed):
    outcome, line = compare_small.compare("nonlinear", seed)
    assert outcome == "agree", line


@needs_simulator
@pytest.mark.parametrize("nonlinear", [False, True])
def test_tclab_on_a_simulated_uno_r3(nonlinear):
    # The lab differs from the model, and more so after a fan starts: also a test of what the
    # integer arithmetic does far from the stored point.
    c, (flash, ram, stack) = tclab_small_loop.run(nonlinear=nonlinear)
    assert flash < FLASH
    assert ram + stack < RAM - 200
    assert c["ms"].max() < 1000  # of the 10 s between two cycles
    assert set(c["status"].tolist()) <= {"converged", "iteration limit"}
    assert np.abs(c["t"] - c["full_t"]).max() < 0.3  # degC
    assert c["q"].min() >= 0 and c["q"].max() <= 100
    assert np.abs(np.diff(c["q"], axis=0)).max() < 50.01  # DMAX


@needs_simulator
@pytest.mark.parametrize("nonlinear", [False, True])
def test_the_chip_computes_what_the_pc_does(nonlinear):
    text = generate(tclab.model(), nonlinear)
    with SmallBoard(text) as pc, SmallBoard(text, simulated=True) as chip:
        for y in ([23.0, 23.0], [30.0, 26.0], [41.0, 33.0]):
            a, b = pc.step([50, 40], y), chip.step([50, 40], y)
            assert np.allclose(a.u, b.u, atol=0.02)  # of 100 %; the tolerance is 0.01
            assert b.instructions > 0


@needs_simulator
def test_the_simulated_reactor_does_not_jump_to_another_solution():
    # Next to a singular step matrix, full Newton steps ended at another root, 125 K hotter.
    with SmallBoard(generate(cstr.model(), True), simulated=True) as b:
        for _ in range(10):
            t = b.state()[1]
            assert t < 353
            b.step([350], [t])


@pytest.mark.parametrize("nonlinear, points, error", [(False, 2, 0.05), (True, 1, 0.02)])
def test_cart_pole_in_closed_loop(nonlinear, points, error):
    model = compare_controllers.build_controller.load_model(EMBEDDED / "examples" / "cart_pole.py")
    text = generate(model, nonlinear)
    assert f"#define LMPC_POINTS {points}\n" in text
    with compare_controllers.Source(gekko_rust.generate_controller(model)) as s:
        wanted, _ = drive(s, [[]], 30)
        with SmallBoard(text) as b:
            us, xs, _ = closed_loop(b, s, [[]], 30)
    assert np.abs(us - wanted).mean() / 20 < error  # of the force's range
    assert abs(xs[-1][0] - 1) < 0.1 and abs(xs[-1][2]) < 0.1  # arrived, pole upright


@pytest.mark.parametrize("nonlinear", [False, True])
def test_bad_measurements_repeat_the_last_inputs(nonlinear):
    with SmallBoard(generate(tclab.model(), nonlinear)) as b:
        u = b.step([50, 40], [23, 23]).u
        r = b.step([50, 40], [float("nan"), 23])
        assert (r.status, r.u) == ("invalid", u)
        assert b.step([50, 40], [30, 26]).status in ("converged", "iteration limit")
