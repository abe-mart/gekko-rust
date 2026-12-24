"""The controllers for the Arduino Uno R3 (docs/numerical/small-mpc-uno-r3.md): against the full
solver on random models, and in closed loop on a simulated TCLab and an unstable pendulum.

Needs cargo and a C compiler; simulation also needs avr-gcc, avr-libc and libsimavr-dev. Tests
that lack a tool are skipped, unless GEKKO_REQUIRE_EMULATOR is set (CI). They start compilers and
simulators, so they cannot use ``no_apmonitor``; the full solver's own tests cover that path.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EMBEDDED = Path(__file__).resolve().parents[2] / "embedded"
sys.path[:0] = [str(EMBEDDED), str(EMBEDDED / "examples"), str(EMBEDDED / "uno_r3")]

import gekko_rust  # noqa: E402

REQUIRED = bool(os.environ.get("GEKKO_REQUIRE_EMULATOR"))
if not REQUIRED and not (shutil.which("cargo") and shutil.which("cc")):
    pytest.skip("cargo or a C compiler missing", allow_module_level=True)

import compare_controllers  # noqa: E402
import compare_small  # noqa: E402
import robustness  # noqa: E402
import cstr  # noqa: E402
import tclab  # noqa: E402
import tclab_small_loop  # noqa: E402
from small_board import FLASH, RAM, SmallBoard, closed_loop, drive, generate  # noqa: E402

needs_simulator = pytest.mark.skipif(
    not REQUIRED and not (shutil.which("avr-gcc") and Path("/usr/include/simavr").is_dir()),
    reason="avr-gcc or simavr missing",
)


@pytest.fixture(autouse=True)
def quick_builds(monkeypatch):
    """The Rust program only evaluates the model here."""
    monkeypatch.setenv("CARGO_PROFILE_RELEASE_LTO", "off")
    monkeypatch.setenv("CARGO_PROFILE_RELEASE_OPT_LEVEL", "0")


METHODS = ["linear", "rti_nmpc"]


# Limits on inputs, moves and outputs, uneven grids, blocked moves, reference trajectories, user
# objectives; 25 has no feasible solution, which the generator says.
@pytest.mark.parametrize("kind", ["linear", "rti"])
@pytest.mark.parametrize("seed", [0, 1, 5, 7, 14, 23, 25, 36, 43, 50])
def test_agrees_with_the_full_solver_on_linear_models(kind, seed):
    outcome, line = compare_small.compare(kind, seed)
    assert outcome == ("unsolved" if seed == 25 else "agree"), line


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 6, 7, 8, 9, 10])
def test_rti_nmpc_finds_the_nonlinear_solution(seed):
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
    if nonlinear:
        # It estimates the states, the full solver only an output bias: the loops differ.
        rms = [np.sqrt(np.mean((c[t] - c["sp"]) ** 2, axis=0)) for t in ("t", "full_t")]
        assert (rms[0] < 1.005 * rms[1]).all()
        for end in (50, 130, 150):  # before each change of the set points and at the end
            assert np.abs((c["t"] - c["sp"])[end - 10 : end].mean(axis=0)).max() < 0.3
    else:
        assert np.abs(c["t"] - c["full_t"]).max() < 0.3  # degC
    assert c["q"].min() >= 0 and c["q"].max() <= 100
    assert np.abs(np.diff(c["q"], axis=0)).max() < 50.01  # DMAX


@needs_simulator
@pytest.mark.parametrize("nonlinear", [False, True])
def test_the_header_compiles_in_a_sketch(nonlinear, tmp_path):
    """Arduino sketches are C++."""
    (tmp_path / "controller.h").write_text(generate(tclab.model(), METHODS[nonlinear]))
    (tmp_path / "sketch.cpp").write_text(
        """#include "controller.h"
        static lmpc_t mpc;
        int main() {
            float sp[] = {50, 40}, y[] = {23, 23}, u[LMPC_NU];
            lmpc_init(&mpc);
            return lmpc_step(&mpc, sp, y, u);
        }"""
    )
    cmd = ["avr-g++", "-std=gnu++11", "-mmcu=atmega328p", "-Os", "-Wall", "-Wextra", "-Werror"]
    out = str(tmp_path / "sketch.elf")
    subprocess.run([*cmd, str(tmp_path / "sketch.cpp"), "-lm", "-o", out], check=True)


@needs_simulator
@pytest.mark.parametrize("nonlinear", [False, True])
def test_the_chip_computes_what_the_pc_does(nonlinear):
    text = generate(tclab.model(), METHODS[nonlinear])
    with SmallBoard(text) as pc, SmallBoard(text, simulated=True) as chip:
        for y in ([23.0, 23.0], [30.0, 26.0], [41.0, 33.0]):
            a, b = pc.step([50, 40], y), chip.step([50, 40], y)
            assert np.allclose(a.u, b.u, atol=0.02)  # of 100 %; the tolerance is 0.01
            assert b.instructions > 0


@pytest.mark.parametrize("nonlinear", [False, True])
def test_limits_that_cannot_be_met_are_reported(nonlinear):
    m = tclab.model()
    next(v for v in m._variables if v.name == "tc1").UPPER = 60
    # More passes than a byte can count: that loop did not end once.
    with SmallBoard(generate(m, METHODS[nonlinear], max_sweeps=1000)) as b:
        b.reset([90, 40, 90, 40], [0, 0])
        r = b.solve([50, 40])
        assert r.status == "limit violated"
        assert abs(r.u[0]) < 1e-3  # cools as fast as it can


@needs_simulator
def test_the_simulated_reactor_does_not_jump_to_another_solution():
    # Next to a singular step matrix, full Newton steps ended at another root, 125 K hotter.
    with SmallBoard(generate(cstr.model()), simulated=True) as b:
        for _ in range(10):
            t = b.state()[1]
            assert t < 353
            b.step([350], [t])


def test_one_call_for_both_boards():
    r4 = gekko_rust.generate_controller(tclab.model())
    assert r4 == gekko_rust.generate_controller(tclab.model(), "uno_r4")
    assert "gekko_rs_micro" in r4
    r3 = gekko_rust.generate_controller(tclab.model(), board="uno_r3")
    assert r3 == generate(tclab.model())
    assert "#define LMPC_NONLINEAR 1\n" in r3
    linear = gekko_rust.generate_controller(
        tclab.model(), "uno_r3", method="linear", set_points=[[50, 40], [40, 45]]
    )
    assert "#define LMPC_NONLINEAR 0\n" in linear


def test_wrong_arguments_are_refused():
    m = tclab.model()
    for arguments in (
        dict(board="uno"),
        dict(board="uno_r4", method="linear"),
        dict(board="uno_r4", set_points=[[50, 40]]),
        dict(board="uno_r3", method="nmpc"),
    ):
        with pytest.raises(ValueError):
            gekko_rust.generate_controller(m, **arguments)
    for sp in ([50], [50, float("nan")]):
        with pytest.raises(gekko_rust.ModelError, match="needs 2 finite values"):
            gekko_rust.generate_controller(m, "uno_r3", set_points=[sp])


def test_what_does_not_fit_an_uno_r3_is_refused():
    m = tclab.model()
    m.time = np.linspace(0, 600, 61)
    with pytest.raises(gekko_rust.ModelError, match="does not fit.*of 2048 bytes") as e:
        gekko_rust.generate_controller(m, "uno_r3")
    assert 'method="linear"' in str(e.value)
    m.time = np.linspace(0, 3000, 301)
    with pytest.raises(gekko_rust.ModelError, match="limited quantities"):
        gekko_rust.generate_controller(m, "uno_r3", method="linear")
    # The parts neither controller supports are listed as for the other board.
    m = tclab.model()
    m.options.NODES = 3
    with pytest.raises(gekko_rust.ModelError, match="NODES"):
        gekko_rust.generate_controller(m, "uno_r3")


@pytest.mark.parametrize("nonlinear, points, error", [(False, 2, 0.05), (True, 1, 0.02)])
def test_cart_pole_in_closed_loop(nonlinear, points, error):
    model = compare_controllers.build_controller.load_model(EMBEDDED / "examples" / "cart_pole.py")
    text = generate(model, METHODS[nonlinear])
    assert f"#define LMPC_POINTS {points}\n" in text
    with compare_controllers.Source(gekko_rust.generate_controller(model)) as s:
        wanted, _ = drive(s, [[]], 30)
        with SmallBoard(text) as b:
            us, xs, _ = closed_loop(b, s, [[]], 30)
    assert np.abs(us - wanted).mean() / 20 < error  # of the force's range
    assert abs(xs[-1][0] - 1) < 0.1 and abs(xs[-1][2]) < 0.1  # arrived, pole upright


@pytest.mark.parametrize("nonlinear", [False, True])
def test_bad_measurements_repeat_the_last_inputs(nonlinear):
    with SmallBoard(generate(tclab.model(), METHODS[nonlinear])) as b:
        u = b.step([50, 40], [23, 23]).u
        r = b.step([50, 40], [float("nan"), 23])
        assert (r.status, r.u) == ("invalid", u)
        assert b.step([50, 40], [30, 26]).status in ("converged", "iteration limit")


# Weighted distance to the set points over the range, with wrong inputs, disturbances and noise. The
# linear MPC solved on the PC gets 2.5 for the first, 1.2 for the second, and loses the CSTR and the
# levitation.
@pytest.mark.parametrize(
    ("name", "most"),
    [("van_de_vusse", 0.5), ("ph_tank", 0.8), ("cstr", 4.2), ("pendulum", 0.5), ("maglev", 1.3)],
)
def test_rti_nmpc_holds_a_plant_unlike_its_model(name, most):
    rms, _, statuses = robustness.compare(name, full=False, seed=1)["RTI-NMPC"]
    assert rms < most
    assert "model failure" not in statuses


def test_the_board_estimates_what_kalman_gains_say():
    """Against the same filter written in Python on the generated Rust model."""
    spec = robustness.SCENARIOS["pendulum"]
    text = generate(robustness.load("pendulum"), set_points=spec["set_points"])
    with (
        robustness.Source(gekko_rust.generate_controller(robustness.load("pendulum"))) as s,
        SmallBoard(text) as b,
    ):
        mirror = robustness.Estimator(s, text)
        rng = np.random.default_rng(3)
        for _ in range(30):
            y = np.array([0.02, 0.01]) * rng.standard_normal(2)
            mirror.measure(y)
            u = b.step([0.1, 0], y).u
            mirror.advance(np.array(u))
            np.testing.assert_allclose(b.state(), mirror.x, atol=2e-4)


def test_a_tracked_parameter_finds_its_value():
    m, real = tclab.model(), tclab.model()
    next(p for p in real._parameters if p.name == "ta").VALUE = 18.0
    text = gekko_rust.generate_controller(m, "uno_r3", unknowns={"ta": 2.0}, noise={"tc1": 0.1})
    spec = dict(set_points=[[50, 40]], cycles=60, noise=[0.05, 0.05])
    with (
        robustness.Source(gekko_rust.generate_controller(real)) as plant,
        robustness.Small(text) as b,
    ):
        assert b.tracked() == [23.0]
        robustness.loop(plant, b, spec, exact=False)
        assert abs(b.tracked()[0] - 18) < 0.5


def test_a_cycle_without_a_simulation_still_gets_inputs():
    with SmallBoard(generate(cstr.model())) as b:
        last = b.step([350], [324.5]).u[0]
        b.set_state([0.9, 1e30])  # nothing can be simulated from here
        for _ in range(3):
            r = b.solve([350])
            assert r.status == "model failure"
            assert 250 <= r.u[0] <= 350 and abs(r.u[0] - last) <= 20.001  # DMAX


def test_wrong_unknowns_noise_and_iterations_are_refused():
    m = tclab.model()
    for arguments in (
        dict(unknowns={"q1": 1.0}),
        dict(unknowns={"ta": 0.0}),
        dict(noise={"th1": 0.1}),
        dict(noise={"tc1": -1.0}),
    ):
        with pytest.raises(gekko_rust.ModelError):
            gekko_rust.generate_controller(m, "uno_r3", **arguments)
    for arguments in (dict(iterations=0), dict(iterations=2, method="linear")):
        with pytest.raises(ValueError):
            gekko_rust.generate_controller(m, "uno_r3", **arguments)
    with pytest.raises(ValueError):
        gekko_rust.generate_controller(m, "uno_r4", iterations=2)
