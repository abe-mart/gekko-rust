"""gekko_rust: a Rust-native backend for GEKKO models that never runs APMonitor.

**Pre-alpha.** Solves GEKKO 1.3.3 models in every mode (IMODE 1 to 9) with a Rust
interior-point solver and writes the results back into the GEKKO model, as ``m.solve()`` does.
Also: detection of unsupported features before solving, compilation to a Rust evaluation tape,
and exact sparse first and second derivatives by automatic differentiation.

User guide: ``docs/guide/README.md`` in the source repository.

Public API:

* :func:`inspect` -- the ``raw-gekko/0`` dictionary for a GEKKO model.
* :func:`check` -- list of diagnostics (empty = nothing unsupported or invalid found).
* :func:`compile_model` -- compile to a :class:`CompiledModel`.
* :func:`generate_controller` -- source code of an MPC controller for an Arduino Uno R3 or R4.
* :func:`solve` -- solve ``m`` in Rust and write results back (like ``m.solve()``).
* :func:`set_cspline` -- choose APMonitor's (default) or the natural cubic spline for ``m.cspline``.
* :func:`install_extension` -- make ``m.solve()`` honour ``m.options.SOLVER_EXTENSION = "RUST"``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import _native
from ._native import (
    CompiledModel,
    DomainEvaluationError,
    GekkoRustError,
    InternalError,
    ModelError,
    ParseError,
    UnsupportedFeatureError,
)
from .model_adapter import UnsupportedGekkoVersion, extract, set_cspline
from .solve import (
    RustSolveResult,
    SolveError,
    install_extension,
    solve,
    solver_options,
    uninstall_extension,
)

__version__ = _native.__version__

__all__ = [
    "CompiledModel",
    "DomainEvaluationError",
    "GekkoRustError",
    "InternalError",
    "ModelError",
    "ParseError",
    "RustSolveResult",
    "SolveError",
    "UnsupportedFeatureError",
    "UnsupportedGekkoVersion",
    "check",
    "compile_model",
    "generate_controller",
    "inspect",
    "install_extension",
    "set_cspline",
    "solve",
    "solver_options",
    "uninstall_extension",
    "__version__",
]


def inspect(m: Any) -> dict:
    """Return the GEKKO model as a ``raw-gekko/0`` dictionary (no side effects on ``m``)."""
    return extract(m)


def check(m: Any, purpose: str = "evaluate") -> list:
    """Return all diagnostics for ``m`` (unsupported features, parse errors, invalid model).

    ``purpose`` is ``"evaluate"`` or ``"solve"``; solving is stricter. An empty list means no
    problem was found. Each item is a dict with ``kind``, ``message``, ``entity``, ``source``,
    ``span``, ``feature``, ``remediation`` and a formatted ``text``.
    """
    return _native.check_raw(extract(m), purpose)


def compile_model(m: Any) -> CompiledModel:
    """Compile a GEKKO model into a Rust :class:`CompiledModel`.

    The returned object evaluates the actual GEKKO equations in Rust::

        compiled = compile_model(m)
        compiled.evaluate_constraints()     # residuals lhs - rhs at the model's current values

    Raises :class:`ModelError` (or a subclass) listing every problem found, before any
    evaluation. Never invokes APMonitor.
    """
    return _native.compile_raw(extract(m), "evaluate")


def generate_controller(
    m: Any,
    board: str = "uno_r4",
    *,
    method: str | None = None,
    set_points: Sequence[Sequence[float]] | None = None,
    unknowns: Mapping[str, float] | None = None,
    noise: Mapping[str, float] | None = None,
    iterations: int | None = None,
) -> str:
    """Return source code of a model predictive controller for the IMODE 6 model ``m``.

    ``board`` is ``"uno_r4"`` or ``"uno_r3"``, for chips like those of these Arduinos. Call it on a
    model that has not been solved yet. The controller solves the problem ``m.solve()`` solves with
    ``NODES = 2`` and ``CV_TYPE = 2``, in single precision, without heap, with the horizon of
    ``m.time``.

    ``"uno_r4"``
        Rust source, to be built with the ``gekko-rs-micro`` crate: the full nonlinear controller.
    ``"uno_r3"``
        One C header that needs nothing else. ``method="rti_nmpc"`` (default; ``"pseudo_nmpc"`` is
        its old name) is nonlinear real-time iteration: the board simulates the nonlinear model and
        corrects its plan with stored matrices, at most ``iterations`` times per cycle (default: 1 to
        10, by an estimate of the error; fewer are faster).
        ``method="linear"`` is faster and smaller: it stores linear models. Both prepare for the way
        through ``set_points``, a list with one value per CV each (default: the model's set points),
        so list the range you will use.

        The nonlinear controller estimates all states, and one slowly changing unknown per measured
        CV, with a Kalman filter. ``unknowns`` names parameters (``m.Param``) to be those unknowns,
        each with how much it may change within one horizon: ``{"ta": 2.0}``. ``noise`` gives the
        standard deviation of the measurement of a CV, ``{"tc1": 0.2}``; the default is a guess from
        the model. Larger values make the estimates smoother and slower.

    Raises :class:`ModelError` listing every part of the model the controller cannot represent, or
    saying that the controller does not fit an Uno R3. ``embedded/README.md`` shows how to build and
    emulate both; ``docs/numerical/micro-mpc.md`` and ``small-mpc-uno-r3.md`` have the supported
    subset and the accuracy.
    """
    if board == "uno_r4":
        if method not in (None, "nmpc"):
            raise ValueError(f'method={method!r} is not available for board="uno_r4"')
        if set_points is not None:
            raise ValueError('set_points is only used for board="uno_r3"')
        if unknowns or noise or iterations is not None:
            raise ValueError('unknowns, noise and iterations are only used for board="uno_r3"')
        return _native.micro_controller_raw(extract(m))
    if board == "uno_r3":
        method = "rti_nmpc" if method in (None, "pseudo_nmpc") else method
        if method not in ("rti_nmpc", "linear"):
            raise ValueError(f'method must be "rti_nmpc" or "linear", not {method!r}')
        if method == "linear" and (unknowns or noise or iterations is not None):
            raise ValueError('unknowns, noise and iterations need method="rti_nmpc"')
        if iterations is not None and not 1 <= iterations <= 255:
            raise ValueError("iterations must be from 1 to 255")
        rows = [[float(v) for v in sp] for sp in set_points or []]
        sizes = [[(k, float(v)) for k, v in (d or {}).items()] for d in (unknowns, noise)]
        return _native.small_controller_raw(
            extract(m), method, rows, unknowns=sizes[0], noise=sizes[1], iterations=iterations
        )
    raise ValueError(f'board must be "uno_r3" or "uno_r4", not {board!r}')
