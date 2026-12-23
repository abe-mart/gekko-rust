"""Controllers for microcontrollers (docs/numerical/micro-mpc.md): generation, and the generated
program against the full solver, as a PC program and on an emulated Arduino Uno R4.

Building needs cargo; emulation also needs qemu-system-arm and the thumbv7em-none-eabihf target.
Without them those tests are skipped, unless GEKKO_REQUIRE_EMULATOR is set (CI).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gekko import GEKKO

import gekko_rust

ROOT = Path(__file__).resolve().parents[2]
EMBEDDED = ROOT / "embedded"
EXAMPLES = EMBEDDED / "examples"
sys.path[:0] = [str(EMBEDDED), str(EXAMPLES)]
from build_controller import TARGET, Board, load_model  # noqa: E402

MODELS = ["tclab", "cstr", "quad_tank", "cart_pole", "fed_batch"]


def _can_emulate():
    if not shutil.which("qemu-system-arm") or not shutil.which("rustc"):
        return False
    libs = subprocess.run(
        ["rustc", "--print", "target-libdir", "--target", TARGET],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    return libs.returncode == 0 and Path(libs.stdout.strip()).is_dir()


REQUIRED = bool(os.environ.get("GEKKO_REQUIRE_EMULATOR"))
needs_cargo = pytest.mark.skipif(
    not REQUIRED and not shutil.which("cargo"), reason="cargo not installed"
)
needs_emulator = pytest.mark.skipif(
    not REQUIRED and not _can_emulate(), reason="qemu-system-arm or the Rust target missing"
)


@pytest.fixture(scope="module")
def boards(tmp_path_factory):
    """Running controllers by (model, emulated). Built outside the ``no_apmonitor`` fixture,
    which blocks starting any program."""
    running = {}
    folder = tmp_path_factory.mktemp("controllers")

    def get(name, emulated):
        if (name, emulated) not in running:
            source = folder / f"{name}.rs"
            model = load_model(EXAMPLES / f"{name}.py")
            source.write_text(gekko_rust.generate_controller(model), encoding="utf-8")
            running[name, emulated] = Board(source, emulated)
        return running[name, emulated]

    yield get
    for b in running.values():
        b.__exit__()


@pytest.fixture
def board(request, boards):
    return boards(*request.param)


def _inputs_and_set_points(m):
    inputs = [p for p in m._parameters if p.__class__.__name__ == "GK_MV" and p.STATUS == 1]
    cvs = [v for v in m._variables if v.__class__.__name__ == "GK_CV" and v.STATUS == 1]
    return inputs, [v.SP for v in cvs]


def _check_against_full_solver(name, board):
    m = load_model(EXAMPLES / f"{name}.py")
    m.options.RTOL = m.options.OTOL = 1e-9
    gekko_rust.solve(m, disp=False)
    inputs, sp = _inputs_and_set_points(m)
    full = np.array([p.value[1:] for p in inputs]).T
    r = board.solve(sp)
    plan = np.reshape(board.plan(), full.shape)
    span = np.array([p.UPPER - p.LOWER for p in inputs])
    assert r.status == "converged"
    assert r.violation < 1e-4
    # Relative to each input's range. The first move is the one that is applied.
    assert np.max(np.abs(plan[0] - full[0]) / span) < 1e-5
    assert np.max(np.abs(plan - full) / span) < 5e-4
    assert r.objective == pytest.approx(m._rust_result.objective, rel=1e-4)
    return r


@needs_cargo
@pytest.mark.parametrize(
    "board,name", [((n, False), n) for n in MODELS], indirect=["board"], ids=MODELS
)
def test_generated_controller_matches_the_full_solver(board, name, no_apmonitor):
    _check_against_full_solver(name, board)


@needs_emulator
@pytest.mark.parametrize(
    "board,name", [((n, True), n) for n in MODELS], indirect=["board"], ids=MODELS
)
def test_emulated_uno_r4_matches_the_full_solver(board, name, no_apmonitor):
    r = _check_against_full_solver(name, board)
    controller, stack, space = board.memory()
    assert controller + space <= 32 * 1024  # the R4's RAM; the image is checked by the linker
    # Leave most of the RAM to the user's sketch.
    assert controller + stack < 8 * 1024
    assert r.instructions > 0


@needs_emulator
def test_tclab_closed_loop_on_the_emulated_uno_r4():
    """Forty cycles with model error, sensor noise and a set-point change. (Starts programs, so
    it cannot use ``no_apmonitor``; the full solver's own tests cover that path.)"""
    import tclab_closed_loop as loop

    loop.set_points, original = (lambda t: [50, 40] if t < 200 else [40, 45]), loop.set_points
    try:
        rows, _ = loop.run(emulated=True, cycles=40)
    finally:
        loop.set_points = original
    assert {r["status"] for r in rows} == {"converged"}
    for q in ("q1", "q2"):
        worst = max(abs(r[q] - r[f"full_same_{q}"]) for r in rows)
        assert worst < 0.01  # percent of heater power, given the same measurements
    for a, b in ((rows[19], (50, 40)), (rows[-1], (40, 45))):
        assert abs(a["t1"] - b[0]) < 1.5
        assert abs(a["t2"] - b[1]) < 1.5


@needs_cargo
@pytest.mark.parametrize("name", MODELS)
def test_cycles_with_an_exact_model_all_converge(boards, name):
    """A solve, then cycles from its plan. The unstable reactor's step matrix is nearly singular:
    rounding once kept Newton's method from converging there, and the restart that followed
    ended at another root of the implicit Euler equations, 130 K hotter."""
    text = gekko_rust.generate_controller(load_model(EXAMPLES / f"{name}.py"))
    states = text.split("pub const STATES")[1].split("= [")[1].split("]")[0]
    states = [s.strip(' "') for s in states.split(",")]
    m = load_model(EXAMPLES / f"{name}.py")
    _, sp = _inputs_and_set_points(m)
    measured = [
        states.index(v.name)
        for v in m._variables
        if v.__class__.__name__ == "GK_CV" and v.STATUS == 1
    ]
    board = boards(name, False)
    start = [v.value.value for n in states for v in m._variables if v.name == n]
    board.reset(start, [p.value.value for p in _inputs_and_set_points(m)[0]])
    board.solve(sp)
    for k in range(26):
        x = board.state()
        r = board.step(sp, [x[i] for i in measured])
        assert r.status == "converged", (k, x, r)
    if name == "cstr":
        assert abs(board.state()[states.index("t")] - 350) < 0.05


@needs_cargo
def test_set_point_drop_that_stops_the_pumps_does_not_end_in_model_failure(boards):
    """With both pumps held off, the tank levels fall to where the model is singular, and every
    start of the solver failed. The full solver's first move at that point is (1.6973, 0)."""
    board = boards("quad_tank", False)
    board.reset([13.553, 13.052, 1.2, 1.462], [0, 0])
    r = board.step([12, 11], [13.553, 13.052])
    assert r.status == "converged"
    assert r.u == pytest.approx([1.6973, 0], abs=1e-3)
    for _ in range(25):
        r = board.step([12, 11], board.state()[:2])
        assert r.status == "converged"
    assert board.state()[:2] == pytest.approx([12, 11], abs=0.02)


def test_committed_tclab_controller_is_current(no_apmonitor):
    """embedded/controllers/tclab.rs is what the generator writes today; if not, run
    ``python embedded/build_controller.py embedded/examples/tclab.py -o
    embedded/controllers/tclab.rs``."""
    text = gekko_rust.generate_controller(load_model(EXAMPLES / "tclab.py"))
    committed = (EMBEDDED / "controllers" / "tclab.rs").read_text(encoding="utf-8")
    assert text == committed


def _small():
    m = GEKKO(remote=False)
    m.time = [0, 1, 2]
    u = m.MV(value=0, lb=-1, ub=1)
    u.STATUS, u.FSTATUS = 1, 0
    x = m.CV(value=0)
    x.STATUS, x.FSTATUS, x.SP = 1, 1, 1
    m.Equation(x.dt() == u - x)
    m.options.IMODE, m.options.CV_TYPE, m.options.NODES = 6, 2, 2
    return m, u, x


def _features(m):
    with pytest.raises(gekko_rust.ModelError) as e:
        gekko_rust.generate_controller(m)
    return {d["feature"] for d in e.value.diagnostics}


def test_generation_leaves_the_model_alone(no_apmonitor):
    m, u, x = _small()
    text = gekko_rust.generate_controller(m)
    assert "impl Problem<1, 1, 0, 1, 1, 2>" in text
    assert m.options.CYCLECOUNT == 0
    gekko_rust.solve(m, disp=False)
    assert m._rust_result.success
    no_apmonitor.assert_clean(m)


def test_options_the_controller_does_not_reproduce_are_refused(no_apmonitor):
    m, u, x = _small()
    u.FSTATUS = 1
    x.FSTATUS = 0.5
    m.options.NODES = 3
    m.options.CV_TYPE = 1
    got = _features(m)
    want = {"micro.mv_fstatus", "micro.cv_fstatus", "micro.option", "micro.cv_type"}
    assert want <= got


def test_unsupported_model_parts_are_refused(no_apmonitor):
    m, u, x = _small()
    z = m.Var(value=0)
    m.Equation(z + m.sin(z) == x)
    assert _features(m) == {"micro.implicit_equation"}

    m, u, x = _small()
    m.Minimize(m.abs(x))
    assert _features(m) == {"micro.abs"}

    m, u, x = _small()
    p = m.Param(value=[0, 1, 2])
    m.Minimize(p * x)
    assert _features(m) == {"micro.parameter_trajectory"}


def test_a_solved_model_is_refused(no_apmonitor):
    m, u, x = _small()
    gekko_rust.solve(m, disp=False)
    assert "micro.option" in _features(m)
