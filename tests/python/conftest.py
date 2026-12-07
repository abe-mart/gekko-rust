"""Shared fixtures for GEKKO 1.3.3 contract tests.

`no_apmonitor` implements contracts section 11.6: any attempt to launch the
APMonitor executable, talk to an APMonitor server, or run a GEKKO file-writing
or result-loading step raises / is recorded.
"""

import glob
import os
import socket
import subprocess
import urllib.request

import pytest


class APMonitorInvoked(Exception):
    """Raised when code under test tries to reach APMonitor (process, net, files)."""


# Files that only the APMonitor path produces (section 11.6 item 2).
FORBIDDEN_GLOBS = (
    "*.apm",
    "*.csv",
    "*.info",
    "measurements.dbs",
    "*.opt",
    "results.json",
    "options.json",
)

SPIED_METHODS = (
    "_build_model",
    "_write_csv",
    "_generate_dbs_file",
    "_write_solver_options",
    "_write_info",
    "load_results",
    "load_JSON",
)


class Guard:
    """Handle yielded by `no_apmonitor`."""

    APMonitorInvoked = APMonitorInvoked

    def __init__(self):
        self.calls = []

    def assert_clean(self, m):
        assert self.calls == [], f"APMonitor-path GEKKO methods called: {self.calls}"
        # Data files GEKKO's object methods (cspline, bspline, state_space) write when the user
        # calls them, before any solve, are listed in m._extra_files; the Rust path reads them
        # (ADR-0009) and does not write them.
        objects = set(getattr(m, "_extra_files", None) or [])
        found = [
            os.path.basename(p)
            for pat in FORBIDDEN_GLOBS
            for p in glob.glob(os.path.join(m._path, pat))
            if os.path.basename(p) not in objects
        ]
        assert found == [], f"APMonitor files present in {m._path}: {found}"


def _raiser(what):
    def _raise(*args, **kwargs):
        raise APMonitorInvoked(what)

    return _raise


@pytest.fixture
def no_apmonitor(monkeypatch):
    """Block and record every route to APMonitor (contracts 11.6)."""
    import sys
    from gekko import GEKKO

    # `gekko.gekko` as an attribute is the GEKKO class; get the modules by name.
    import gekko.apm  # noqa: F401

    apm_mod, gekko_mod = sys.modules["gekko.apm"], sys.modules["gekko.gekko"]

    guard = Guard()
    for name in ("Popen", "run", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, _raiser(f"subprocess.{name}"))
    monkeypatch.setattr(os, "system", _raiser("os.system"))
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", _raiser("os.startfile"))
    for mod in (apm_mod, gekko_mod):
        for name in ("cmd", "get_file"):
            monkeypatch.setattr(mod, name, _raiser(f"{mod.__name__}.{name}"))
    monkeypatch.setattr(urllib.request, "urlopen", _raiser("urllib.request.urlopen"))
    monkeypatch.setattr(socket.socket, "connect", _raiser("socket.connect"))

    for name in SPIED_METHODS:
        orig = getattr(GEKKO, name)

        def make(orig, name):
            def spy(self, *a, **k):
                guard.calls.append(name)
                return orig(self, *a, **k)

            return spy

        monkeypatch.setattr(GEKKO, name, make(orig, name))
    yield guard
