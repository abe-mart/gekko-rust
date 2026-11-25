"""REFERENCE ENVIRONMENT ONLY: run ONE GEKKO script through stock GEKKO 1.3.3 + APMonitor (P2-R).

This file deliberately runs APMonitor. It is a development tool for freezing reference
fixtures (spec §1.2 and §15.2, ADR-0011) and is never imported by ``gekko_rust`` or by CI.
Start it only through ``tools/reference/run_reference.py``::

    python -I ref_harness.py <script> <out.json> <local|remote>

Backends:

* ``local``: ``GEKKO(remote=False)`` for every model, whatever the script asks for. The only
  process that may start is GEKKO's bundled ``apm`` executable; sockets are blocked.
* ``remote``: ``GEKKO(remote=True)`` against GEKKO's default public server. Sockets are
  allowed (that is the point); subprocesses are blocked.

``GEKKO.solve`` is wrapped, not replaced. Before the real solve the model is read with
``gekko_rust.inspect`` (read-only, no files), so the Rust side can later solve exactly the same
model. After the solve the spec §15.2 fields are recorded: status, objective, iterations, solve
time, wall time, every entity value by GEKKO name, the solver log (from APMonitor's stdout locally,
from the server's ``solve`` response remotely). Like ``tools/corpus/harness.py``, each model
object is solved at most twice and RNGs are seeded.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import threading
import time
import traceback

BACKEND = sys.argv[3] if len(sys.argv) > 3 else "local"
BLOCKED: list[str] = []
SOLVES: list[dict] = []
PER_MODEL: dict[int, int] = {}
# run_reference.py --all-calls raises both limits to record every cycle of a loop.
MAX_SOLVES = int(os.environ.get("GKREF_MAX_SOLVES", "100"))
MAX_PER_MODEL = int(os.environ.get("GKREF_MAX_PER_MODEL", "2"))
# IMODEs whose models are recorded; run_reference.py passes --imodes through this variable.
IN_SCOPE = tuple(int(t) for t in os.environ.get("GKREF_IMODES", "1,3").split(","))
_LOCK = threading.Lock()
_RESERVED = [0]
_TL = threading.local()  # per-thread solver log of the solve in progress
REAL_SLEEP = time.sleep  # scripts get a no-op sleep; remote retries need the real one
REMOTE_RETRIES = 4
# The public server keys a session by client IP and model name, and threaded examples upload
# concurrently: that mixed models ("Duplicate found", results of another model). Remote solves
# are therefore serialized; local solves run as the script runs them.
_REMOTE_LOCK = threading.Lock()
# Server-side or transport failures, not solver outcomes: retried on the remote backend only.
TRANSIENT = (
    "Insufficient Model",
    "server unreachable",
    "APMonitor command failed",
    "Duplicate Names",  # leftover files in a reused server session; never seen locally
)


class _ThreadStdout:
    """stdout that, while a thread captures, appends that thread's prints to its log."""

    def __init__(self, real):
        self.real = real

    def write(self, text):
        buf = getattr(_TL, "capture", None)
        if buf is not None:
            buf.append(text)
            return len(text)
        return self.real.write(text)

    def flush(self):
        self.real.flush()

    def __getattr__(self, name):
        return getattr(self.real, name)


class Blocked(Exception):
    """An attempt to leave the reference sandbox."""


class StopScript(Exception):
    """Ends a script that keeps re-solving the same model (MPC/MHE loops)."""


def _raiser(what):
    def _raise(*_a, **_k):
        BLOCKED.append(what)
        raise Blocked(what)

    return _raise


def _preload():
    for mod in ("numpy", "scipy", "pandas"):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001 - optional
            pass
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.show = lambda *_a, **_k: None
        plt.pause = lambda *_a, **_k: None
    except Exception:  # noqa: BLE001 - optional
        pass


def _seed():
    import random

    random.seed(0)
    try:
        import numpy

        numpy.random.seed(0)
    except Exception:  # noqa: BLE001 - optional
        pass


def _real(path):
    # realpath: on packaged Windows apps %LOCALAPPDATA% may be redirected to another folder.
    return os.path.normcase(os.path.realpath(path))


def _block_world(apm_dir):
    import builtins
    import socket
    import urllib.request

    if BACKEND == "local":
        socket.socket.connect = _raiser("socket.connect")
        socket.socket.connect_ex = _raiser("socket.connect_ex")
        socket.create_connection = _raiser("socket.create_connection")
        socket.getaddrinfo = _raiser("socket.getaddrinfo")
        urllib.request.urlopen = _raiser("urllib.request.urlopen")

    real_popen = subprocess.Popen

    class ApmOnlyPopen(real_popen):
        """Starts GEKKO's bundled apm executable and nothing else; keeps its stdout."""

        def __init__(self, args, *a, **k):
            exe = str(args[0]) if isinstance(args, list) and args else ""
            if BACKEND != "local" or not exe or os.path.dirname(_real(exe)) != _real(apm_dir):
                BLOCKED.append(f"subprocess.Popen {args!r}"[:200])
                raise Blocked("subprocess")
            super().__init__(args, *a, **k)

        def communicate(self, *a, **k):
            outs, errs = super().communicate(*a, **k)
            _TL.log = (getattr(_TL, "log", "") or "") + (outs or "")
            return outs, errs

    subprocess.Popen = ApmOnlyPopen
    for name in ("run", "call", "check_call", "check_output", "getoutput"):
        setattr(subprocess, name, _raiser(f"subprocess.{name}"))
    for name in dir(os):
        if name in ("system", "popen", "startfile", "fork", "forkpty") or name.startswith(
            ("exec", "spawn", "posix_spawn")
        ):
            setattr(os, name, _raiser(f"os.{name}"))
    time.sleep = lambda *_a, **_k: None
    builtins.input = _raiser("input")


def _values(m):
    """Every entity's value by GEKKO name after the solve: a number for IMODE 1/3, a list with
    one value per point of ``m.time`` for the dynamic modes."""

    def first(v):
        try:
            v = v.value if hasattr(v, "value") else v
            if isinstance(v, (list, tuple)) or hasattr(v, "tolist"):
                v = list(v)
                return float(v[0]) if len(v) == 1 else [float(t) for t in v]
            return float(v)
        except Exception:  # noqa: BLE001
            return None

    out = {}
    for e in list(m._parameters) + list(m._variables):
        out[e.__dict__["NAME"]] = first(e.__dict__["VALUE"])
    for i in m._intermediates:
        out[i.__dict__["NAME"]] = first(i.__dict__["VALUE"])
    return out


def _entity_outputs(m):
    """MV/CV/FV/SV output options after a dynamic solve (NEWVAL, PRED, MODEL, BIAS, ...), from
    GEKKO's own options table, by GEKKO name. Only numbers and lists of numbers are kept."""
    from gekko.properties import parameter_options, variable_options

    def num(v):
        try:
            if isinstance(v, (list, tuple)) or hasattr(v, "tolist"):
                return [float(t) for t in list(v)]
            return float(v)
        except Exception:  # noqa: BLE001
            return None

    out = {}
    for e, table in [(e, parameter_options) for e in m._parameters] + [
        (e, variable_options) for e in m._variables
    ]:
        d = e.__dict__
        gtype = d.get("type")
        if gtype not in table:
            continue
        names = table[gtype].get("outputs", []) + table[gtype].get("inout", [])
        vals = {o: num(d.get(o)) for o in dict.fromkeys(names) if o != "VALUE"}
        vals = {k: v for k, v in vals.items() if v is not None}
        if vals:
            out[d["NAME"]] = vals
    return out


OUTPUTS = (
    "APPSTATUS",
    "SOLVESTATUS",
    "APPINFO",
    "OBJFCNVAL",
    "ITERATIONS",
    "SOLVETIME",
    "SOLVER",
    "IMODE",
    "RTOL",
    "OTOL",
    "MAX_ITER",
    "CYCLECOUNT",
)

RESULT_OUTPUTS = ("APPSTATUS", "SOLVESTATUS", "APPINFO", "OBJFCNVAL", "ITERATIONS", "SOLVETIME")


def _solve_with_retries(model, orig_solve, rec, debug, a, k):
    """Run GEKKO's own solve; on the remote backend retry server/transport failures only."""
    name = model._model_name
    # GUI=True (the only positional argument after debug) opens a web display and needs flask;
    # it does not change the model or the solve, so the harness always turns it off.
    if a or k.get("GUI"):
        rec["gui_disabled"] = True
    a = ()
    k = {kk: vv for kk, vv in k.items() if kk != "GUI"}
    for attempt in range(1, REMOTE_RETRIES + 1):
        if BACKEND == "remote":
            # A fresh server session per attempt (the server keys sessions by IP + name), so no
            # file left by an earlier run or another model can leak into this solve.
            model._model_name = f"{name}_r{os.getpid()}_{time.time_ns() % 10**12}"
        _TL.log = ""
        err = None
        rec.pop("solve_error", None)
        try:
            orig_solve(model, *a, disp=False, debug=debug, **k)
        except StopScript:
            raise
        except BaseException as e:  # noqa: BLE001 - recorded, then re-raised to the script
            err = e
            rec["solve_error"] = f"{type(e).__name__}: {str(e)[:400]}"
        model._model_name = name
        transient = err is not None and any(t in str(err) for t in TRANSIENT)
        if BACKEND != "remote" or not transient or attempt == REMOTE_RETRIES:
            return attempt, err
        REAL_SLEEP(2.0 * attempt)
    return attempt, err


def _patch_gekko():
    import gekko  # noqa: F401
    import gekko_rust

    gekko_mod = sys.modules["gekko.gekko"]
    gk = gekko_mod.GEKKO

    # Capture the server's streamed solver output (remote backend). GEKKO's ``cmd`` only prints
    # the stream when disp is true and returns nothing else, so print it into a capture buffer.
    real_cmd = gekko_mod.cmd
    sys.stdout = _ThreadStdout(sys.stdout)

    def cmd(server, app, aline, disp=True, debug=1):
        if aline.strip() != "solve":
            return real_cmd(server, app, aline, disp, debug)
        _TL.capture = []
        try:
            resp = real_cmd(server, app, aline, True, debug)
        finally:
            _TL.log = (getattr(_TL, "log", "") or "") + "".join(_TL.capture) + str(resp or "")
            _TL.capture = None
        return resp

    gekko_mod.cmd = cmd

    orig_init = gk.__init__
    default_remote = inspect.signature(orig_init).parameters["remote"].default

    def init(self, remote=default_remote, *a, **k):
        orig_init(self, BACKEND == "remote", *a, **k)
        self._ref_remote_requested = bool(remote)

    gk.__init__ = init
    orig_solve = gk.solve

    def solve(self, disp=True, debug=1, *a, **k):
        with _LOCK:
            # A serial number, not id(self): CPython reuses the id of a collected model, which
            # made a new model in a loop look like a second solve of the previous one.
            serial = self.__dict__.get("_ref_serial")
            if serial is None:
                serial = self.__dict__["_ref_serial"] = len(PER_MODEL)
            n = PER_MODEL.get(serial, 0) + 1
            PER_MODEL[serial] = n
            if n > MAX_PER_MODEL or _RESERVED[0] >= MAX_SOLVES:
                raise StopScript()
            _RESERVED[0] += 1
        imode = int(self.options.IMODE)
        rec = {
            "model_name": str(self._model_name),
            "model_serial": serial,
            "call": n,
            "imode": imode,
            "remote_requested": self._ref_remote_requested,
            "solver_options": [str(s) for s in (self.solver_options or [])]
            if not isinstance(self.solver_options, dict)
            else [f"{kk} {vv}" for kk, vv in self.solver_options.items()],
        }
        if imode in IN_SCOPE:
            try:
                rec["raw"] = gekko_rust.inspect(self)
            except Exception as e:  # noqa: BLE001
                rec["inspect_error"] = f"{type(e).__name__}: {e}"
        # GEKKO's output options keep their defaults (APPSTATUS = 1, OBJFCNVAL = 0) when a solve
        # never produces results; clear them so only values loaded from APMonitor are recorded.
        saved = {o: self.options.__dict__.get(o) for o in RESULT_OUTPUTS}
        for o in RESULT_OUTPUTS:
            self.options.__dict__[o] = None
        if BACKEND == "remote":
            _REMOTE_LOCK.acquire()
        t0 = time.perf_counter()
        try:
            attempt, err = _solve_with_retries(self, orig_solve, rec, debug, a, k)
        finally:
            if BACKEND == "remote":
                _REMOTE_LOCK.release()
        rec["attempts"] = attempt
        rec["wall_time"] = time.perf_counter() - t0
        rec["outputs"] = {o: self.options.__dict__.get(o) for o in OUTPUTS}
        for o in RESULT_OUTPUTS:
            if self.options.__dict__.get(o) is None:
                self.options.__dict__[o] = saved[o]
        rec["log"] = getattr(_TL, "log", "") or ""
        if imode in IN_SCOPE and err is None:
            rec["values"] = _values(self)
            if imode not in (1, 3):
                # IMODE 2 has data rows and no time grid.
                if self.time is not None:
                    rec["time"] = [float(t) for t in self.time]
                rec["entity_outputs"] = _entity_outputs(self)
        with _LOCK:
            SOLVES.append(rec)
        if err is not None:
            raise err

    gk.solve = solve


def _chunks(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not path.endswith(".ipynb"):
        return [text], False
    nb = json.loads(text)
    out = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
            out.append("\n".join(lines))
    return out, True


def main(script, out_path):
    _preload()
    import gekko

    apm_dir = os.path.join(os.path.dirname(os.path.abspath(gekko.__file__)), "bin")
    _block_world(apm_dir)
    result = {"file": os.path.basename(script), "backend": BACKEND, "errors": []}
    try:
        _patch_gekko()
        _seed()
        chunks, notebook = _chunks(script)
        sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
        ns = {"__name__": "__main__", "__file__": script}
        for i, chunk in enumerate(chunks):
            try:
                exec(compile(chunk, f"{script}#cell{i}", "exec"), ns)  # noqa: S102
            except StopScript:
                if not notebook:
                    break
            except BaseException as e:  # noqa: BLE001
                if isinstance(e, KeyboardInterrupt):
                    raise
                result["errors"].append(
                    {
                        "chunk": i,
                        "error": f"{type(e).__name__}: {str(e)[:300]}",
                        "where": traceback.format_exc(limit=-1).strip().splitlines()[-2][:300],
                    }
                )
                if not notebook:
                    break
    finally:
        deadline = time.monotonic() + 300
        for t in threading.enumerate():
            if t is not threading.main_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        with _LOCK:
            result["solves"] = list(SOLVES)
        result["blocked"] = BLOCKED
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
