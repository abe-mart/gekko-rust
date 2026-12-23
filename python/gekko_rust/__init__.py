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
* :func:`generate_controller` -- Rust source of a small MPC controller for a microcontroller.
* :func:`solve` -- solve ``m`` in Rust and write results back (like ``m.solve()``).
* :func:`set_cspline` -- choose APMonitor's (default) or the natural cubic spline for ``m.cspline``.
* :func:`install_extension` -- make ``m.solve()`` honour ``m.options.SOLVER_EXTENSION = "RUST"``.
"""

from __future__ import annotations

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


def generate_controller(m: Any) -> str:
    """Return Rust source of a fixed-size controller for the IMODE 6 model ``m``.

    The source plus the ``gekko-rs-micro`` crate is a model predictive controller for a
    microcontroller: single precision, no heap, sizes fixed by the model and ``m.time``. It solves
    the problem ``m.solve()`` solves with ``NODES = 2`` and ``CV_TYPE = 2``. Call it on a model
    that has not been solved yet; ``embedded/README.md`` shows how to build and emulate it.

    Raises :class:`ModelError` listing every part of the model the controller cannot represent.
    ``docs/numerical/micro-mpc.md`` has the supported subset.
    """
    return _native.micro_controller_raw(extract(m))
