"""Solve a GEKKO 1.3.3 model with the Rust backend and write the results back into it.

The result write-back mirrors GEKKO's own ``load_results`` + ``load_JSON`` (integration
contracts §9) without touching any file or any part of GEKKO's APMonitor path:

* every parameter, variable and intermediate gets ``VALUE`` as a Python list (length 1 for the
  steady-state modes supported here) and ``value.change = False``;
* the global outputs ``APPSTATUS``, ``SOLVESTATUS``, ``OBJFCNVAL``, ``ITERATIONS`` and
  ``SOLVETIME`` are written, and ``CYCLECOUNT`` is incremented, on success;
* on failure ``APPSTATUS`` and ``SOLVESTATUS`` are set to ``0`` (GEKKO's defaults read as
  success, so they are never left in place), entity values are left untouched, and
  :class:`SolveError` is raised when ``debug >= 1`` (GEKKO raises on ``@error`` the same way);
* ``m._rust_result`` always holds a :class:`RustSolveResult` with the full diagnostics.
"""

from __future__ import annotations

import math
from typing import Any

from . import _native
from ._native import GekkoRustError, ModelError
from .model_adapter import extract

#: Iteration log columns (in the order the Rust solver reports them).
LOG_COLUMNS = (
    "iter",
    "objective",
    "inf_pr",
    "inf_du",
    "mu",
    "delta_w",
    "alpha_pr",
    "alpha_du",
    "ls_trials",
    "restoration",
)


class SolveError(GekkoRustError):
    """The Rust solver did not converge (raised by :func:`solve` when ``debug >= 1``).

    The full diagnostics are in ``.result`` (and in ``m._rust_result``).
    """

    def __init__(self, message: str, result: RustSolveResult):
        super().__init__(message)
        self.result = result


class RustSolveResult:
    """Diagnostics of one Rust solve, attached to the model as ``m._rust_result``.

    Attributes: ``status``, ``success``, ``message``, ``objective``, ``iterations``,
    ``solve_time``, ``primal_infeasibility``, ``dual_infeasibility``, ``complementarity``,
    ``scaled_error``, ``x`` / ``variable_names``, ``parameters`` / ``parameter_names``,
    ``intermediates`` / ``intermediate_names``, ``constraints``, ``constraint_labels``,
    ``lambda_`` (constraint multipliers), ``z_lower``, ``z_upper`` (bound multipliers),
    ``log`` (list of dicts with :data:`LOG_COLUMNS`), ``options`` (what the solver used).
    """

    def __init__(self, report: dict, compiled: Any, p: list, options: dict):
        self.status: str = report["status"]
        self.success: bool = bool(report["success"])
        self.message: str = report["message"]
        self.objective: float = report["objective"]
        self.iterations: int = report["iterations"]
        self.solve_time: float = report["solve_time"]
        self.primal_infeasibility: float = report["primal_infeasibility"]
        self.dual_infeasibility: float = report["dual_infeasibility"]
        self.complementarity: float = report["complementarity"]
        self.scaled_error: float = report["scaled_error"]
        self.x: list = list(report["x"])
        self.variable_names: list = list(compiled.variable_names)
        self.aliases: list = [tuple(a) for a in compiled.aliases]
        self.parameters: list = list(p)
        self.parameter_names: list = list(compiled.parameter_names)
        self.intermediates: list = list(report["intermediates"])
        self.intermediate_names: list = list(compiled.intermediate_names)
        self.constraints: list = list(report["constraints"])
        self.constraint_labels: list = list(compiled.constraint_labels)
        self.lambda_: list = list(report["lambda"])
        self.z_lower: list = list(report["z_lower"])
        self.z_upper: list = list(report["z_upper"])
        self.log: list = [dict(zip(LOG_COLUMNS, row)) for row in report["log"]]
        self.options: dict = dict(options)

    def __repr__(self) -> str:
        return (
            f"RustSolveResult(status={self.status!r}, objective={self.objective:.10g}, "
            f"iterations={self.iterations}, solve_time={self.solve_time:.3g}s)"
        )


def _option_number(opts: dict, name: str, default: float) -> float:
    v = opts.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ModelError(f"m.options.{name} must be a number, got {v!r}") from None


def solver_options(m: Any) -> dict:
    """The Rust solver settings derived from ``m.options`` (contracts §13 A-12).

    * ``tol = min(RTOL, OTOL)``: the scaled KKT error must be below both tolerances.
    * ``max_iter = MAX_ITER``; ``max_time = MAX_TIME`` (seconds).
    * ``SOLVER`` is ignored: the Rust backend has a single NLP solver (ADR-0005).
    """
    opts = m.options.__dict__
    rtol = _option_number(opts, "RTOL", 1e-6)
    otol = _option_number(opts, "OTOL", 1e-6)
    max_iter = _option_number(opts, "MAX_ITER", 250)
    max_time = _option_number(opts, "MAX_TIME", 1e20)
    tol = min(rtol, otol)
    if not (tol > 0 and math.isfinite(tol)):
        raise ModelError(f"RTOL and OTOL must be positive, got RTOL={rtol}, OTOL={otol}")
    if max_iter < 0 or max_iter != int(max_iter):
        raise ModelError(f"MAX_ITER must be a non-negative integer, got {max_iter}")
    if not max_time > 0:
        raise ModelError(f"MAX_TIME must be positive, got {max_time}")
    return {"tol": tol, "max_iter": int(max_iter), "max_time": max_time}


def _print_log(res: RustSolveResult, compiled: Any) -> None:
    n_free = len(res.variable_names)
    print("-" * 74)
    print(f" gekko_rust: Rust interior-point solver ({res.options['algorithm']} method, ADR-0007)")
    print(f" Variables: {n_free}   Constraints: {compiled.num_constraints}")
    print(f" Options: tol={res.options['tol']:g} max_iter={res.options['max_iter']}")
    print("-" * 74)
    print(" iter    objective      inf_pr    inf_du   lg(mu)  lg(rg)  alpha_du  alpha_pr  ls")
    for r in res.log:
        lmu = math.log10(r["mu"]) if r["mu"] > 0 else float("-inf")
        lrg = f"{math.log10(r['delta_w']):6.1f}" if r["delta_w"] > 0 else "     -"
        mark = "r" if r["restoration"] else " "
        print(
            f" {r['iter']:4d}{mark} {r['objective']: .7e}  {r['inf_pr']:.2e}  {r['inf_du']:.2e}"
            f"  {lmu:6.1f}  {lrg}  {r['alpha_du']:.2e}  {r['alpha_pr']:.2e}  {r['ls_trials']:2d}"
        )
    print("-" * 74)
    print(f" Status:        {res.status} ({res.message})")
    print(f" Iterations:    {res.iterations}")
    print(f" Objective:     {res.objective:.10e}")
    print(f" Primal infeas: {res.primal_infeasibility:.3e}")
    print(f" Dual infeas:   {res.dual_infeasibility:.3e}")
    print(f" Solve time:    {res.solve_time:.4f} s")
    print("-" * 74)


def _set_output(m: Any, name: str, value: Any) -> None:
    # GEKKO's load_JSON writes outputs straight into m.options.__dict__ (contracts §9).
    m.options.__dict__[name] = value


def _write_back(m: Any, res: RustSolveResult) -> None:
    values = dict(zip(res.variable_names, res.x))
    values.update(zip(res.parameter_names, res.parameters))
    # A variable merged by Connection(a, b) takes its target's value (A-14).
    values.update({alias: values[target] for alias, target in res.aliases if target in values})
    for e in list(m._parameters) + list(m._variables):
        name = e.__dict__["NAME"]
        if name in values:
            e.VALUE = [values[name]]
            e.value.change = False
    inter = dict(zip(res.intermediate_names, res.intermediates))
    for i in m._intermediates:
        name = i.__dict__["NAME"]
        if name in inter:
            i.value.value = [inter[name]]
            i.value.change = False


def solve(m: Any, disp: bool = True, debug: int = 1, algorithm: str = "filter") -> RustSolveResult:
    """Solve the GEKKO model ``m`` in Rust (IMODE 1 and 3) and write the results back.

    Equivalent in effect to ``m.solve(disp, debug)`` with ``m.options.SOLVER_EXTENSION =
    "RUST"`` once :func:`install_extension` (or the GEKKO patch) is in place. Never runs
    APMonitor, never writes files and never contacts a server.

    Raises :class:`ModelError` (or a subclass) before solving when the model uses anything
    unsupported, and :class:`SolveError` when the solver does not converge and ``debug >= 1``.

    ``algorithm`` is ``"filter"`` (the robust method with feasibility restoration, used by
    ``m.solve()``) or ``"interim"`` (the Phase 3 method, kept as an oracle; ADR-0007).
    """
    raw = extract(m)
    compiled = _native.compile_raw(raw, "solve")
    options = solver_options(m)
    options["algorithm"] = algorithm
    p = compiled.parameter_values
    report = compiled.solve(
        tol=options["tol"],
        max_iter=options["max_iter"],
        max_time=options["max_time"],
        log=True,
        algorithm=algorithm,
    )
    res = RustSolveResult(report, compiled, p, options)
    m._rust_result = res
    if disp:
        _print_log(res, compiled)
    _set_output(m, "ITERATIONS", res.iterations)
    _set_output(m, "SOLVETIME", res.solve_time)
    if res.success:
        _write_back(m, res)
        _set_output(m, "OBJFCNVAL", res.objective)
        _set_output(m, "APPSTATUS", 1)
        _set_output(m, "SOLVESTATUS", 1)
        _set_output(m, "CYCLECOUNT", int(m.options.__dict__.get("CYCLECOUNT") or 0) + 1)
        if disp:
            print(" Successful solution (gekko_rust)")
    else:
        _set_output(m, "APPSTATUS", 0)
        _set_output(m, "SOLVESTATUS", 0)
        if debug >= 1:
            raise SolveError(
                f"@error: Solution Not Found (gekko_rust status '{res.status}': {res.message})",
                res,
            )
    return res


# ---- SOLVER_EXTENSION = "RUST" dispatch (ADR-0005) --------------------------------------------

_ORIGINAL: dict = {}


def _is_rust(m: Any) -> bool:
    ext = m.options.__dict__.get("SOLVER_EXTENSION")
    return isinstance(ext, str) and ext.strip().upper() == "RUST"


def install_extension() -> None:
    """Route ``m.solve()`` to the Rust backend when ``m.options.SOLVER_EXTENSION = "RUST"``.

    A runtime equivalent of ``patches/gekko-1.3.3-rust-extension.patch`` for users who cannot
    patch GEKKO. Idempotent. Models without ``SOLVER_EXTENSION = "RUST"`` go through GEKKO's
    unchanged code; there is never a fallback from the Rust path to APMonitor.
    """
    from gekko import GEKKO

    if _ORIGINAL:
        return
    _ORIGINAL["solve"] = GEKKO.solve
    _ORIGINAL["solver_extension"] = GEKKO.solver_extension
    orig_solve = GEKKO.solve
    orig_ext = GEKKO.solver_extension

    def solve_(self, disp=True, debug=1, GUI=False, **kwargs):
        if _is_rust(self):
            # GEKKO.solve passes only `disp` to solver_extension; intercept here so that
            # `debug` keeps its meaning (the patch adds `debug=` to that call instead).
            solve(self, disp=disp, debug=debug)
            return None
        return orig_solve(self, disp=disp, debug=debug, GUI=GUI, **kwargs)

    def solver_extension_(self, disp=True, debug=1):
        if _is_rust(self):
            solve(self, disp=disp, debug=debug)
            return None
        return orig_ext(self, disp=disp)

    solve_.__doc__ = orig_solve.__doc__
    solve_.__wrapped__ = orig_solve
    solver_extension_.__wrapped__ = orig_ext
    GEKKO.solve = solve_
    GEKKO.solver_extension = solver_extension_


def uninstall_extension() -> None:
    """Undo :func:`install_extension` (restores GEKKO's original methods)."""
    from gekko import GEKKO

    if _ORIGINAL:
        GEKKO.solve = _ORIGINAL.pop("solve")
        GEKKO.solver_extension = _ORIGINAL.pop("solver_extension")
