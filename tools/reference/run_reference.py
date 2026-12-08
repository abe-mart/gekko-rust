"""REFERENCE ENVIRONMENT ONLY: freeze GEKKO/APMonitor reference fixtures (P2-R, ADR-0011).

This script runs APMonitor (through stock GEKKO 1.3.3) on purpose. It belongs to the separately
labelled reference environment of spec §1.2/§15.2: a developer machine, never CI, never a
dependency of ``gekko_rust``. Usage::

    git clone --depth 1 --branch v1.3.3 https://github.com/BYU-PRISM/gekko <clone>
    python -I tools/reference/run_reference.py --backend local  <clone>
    python -I tools/reference/run_reference.py --backend remote <clone>   # public APM server
    python -I tools/reference/run_reference.py --backend local --imodes 4 --files a.py,b.py <clone>
    python -I tools/reference/run_reference.py --backend local --imodes 2,4,5,6 --all-calls <clone>

``local`` solves every model with GEKKO's bundled ``apm`` executable (``remote=False``);
``remote`` sends every model to GEKKO's default APMonitor server (``remote=True``). The solver
(APOPT/IPOPT) is whatever each script selects; the test models (``test_models.py``) are solved
with both. The IPOPT linear solver is read from the solver's own banner, never assumed.

Inputs: ``tools/reference/test_models.py`` and the same upstream example files as
``tools/corpus/run_examples.py``. Each file runs in a fresh temporary directory through
``ref_harness.py`` with a wall-clock timeout.

Writes, per backend, ``tests/fixtures/reference/<backend>/<source>.json``: one file per source
script holding every IMODE 1/3 model it solved. With ``--imodes 4`` the dynamic models go to
``tests/fixtures/reference/<backend>/imode4/<source>.json`` instead, with each entity's values
per time point and the solved ``time`` grid, and the steady-state fixtures are not touched (first solve of each model object), with the
spec §15.2 fields. ``--all-calls`` records every solve of each model (not only the first) into
``<backend>/imode<modes>-calls/``, with the labels of later solves ending in ``@call<n>``.
Regenerating them is a deliberate, reviewed change (ADR-0011).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
HARNESS = HERE / "ref_harness.py"
TEST_MODELS = HERE / "test_models.py"
OUT = ROOT / "tests" / "fixtures" / "reference"
TIMEOUT_S = 900
FIXTURE_SCHEMA = "gekko-rs-reference/1"
COMPACT_ABOVE = 200_000


def corpus_files(repo):
    for pat in ("examples/*.py", "e2e/*.py", "examples/*.ipynb", "docs/*.ipynb"):
        for p in sorted(repo.glob(pat)):
            if p.name != "run_tests.py":
                yield p


def _env(tmp):
    keep = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(
        PATH=os.pathsep.join([os.path.dirname(sys.executable), "/usr/bin", "/bin"]),
        MPLBACKEND="Agg",
        HOME=tmp,
        USERPROFILE=tmp,
        TEMP=tmp,
        TMP=tmp,
        TMPDIR=tmp,
        PYTHONHASHSEED="0",
    )
    return env


def run_one(path, label, backend, imodes, all_calls=False):
    with tempfile.TemporaryDirectory(prefix="gk-ref-") as tmp:
        work = pathlib.Path(tmp) / "work"
        if path == TEST_MODELS:
            work.mkdir()
            shutil.copy(path, work / path.name)
        else:
            shutil.copytree(path.parent, work)
        out = pathlib.Path(tmp) / "out.json"
        cmd = [sys.executable, "-I", str(HARNESS), str(work / path.name), str(out), backend]
        try:
            proc = subprocess.run(
                cmd,
                cwd=work,
                timeout=TIMEOUT_S,
                capture_output=True,
                text=True,
                check=False,
                env={
                    **_env(tmp),
                    "GKREF_IMODES": ",".join(map(str, imodes)),
                    **(
                        {"GKREF_MAX_PER_MODEL": "60", "GKREF_MAX_SOLVES": "200"}
                        if all_calls
                        else {}
                    ),
                },
            )
        except subprocess.TimeoutExpired:
            return {"file": label, "timeout": True, "solves": [], "errors": [], "blocked": []}
        if not out.exists():
            return {
                "file": label,
                "crashed": (proc.stderr or "")[-500:],
                "solves": [],
                "errors": [],
                "blocked": [],
            }
        res = json.loads(out.read_text(encoding="utf-8"))
        res["file"] = label
        return res


_PATTERNS = {
    "apm_version": r"APMonitor, Version\s+(\S+)",
    "ipopt_version": r"This is Ipopt version ([\d.]+)",
    "linear_solver": r"running with linear solver (\w+)",
    "solver": r"Solver\s*:\s*(.+?)\s*$",
    "ipopt_iterations": r"Number of Iterations\.+:\s*(\d+)",
    "ipopt_exit": r"EXIT:\s*(.+?)\s*$",
}
_IPOPT_STATS = {
    "dual_infeasibility": "Dual infeasibility",
    "constraint_violation": "Constraint violation",
    "bound_violation": "Variable bound violation",
    "complementarity": "Complementarity",
    "nlp_error": "Overall NLP error",
}


def parse_log(log):
    out = {}
    for k, pat in _PATTERNS.items():
        hits = re.findall(pat, log, flags=re.M)
        if hits:
            v = hits[-1]
            out[k] = int(v) if k == "ipopt_iterations" else v
    stats = {}
    for k, label in _IPOPT_STATS.items():
        # "(scaled)   (unscaled)": keep the unscaled (second) number of the last block.
        hits = re.findall(rf"^{re.escape(label)}\.*:\s*(\S+)\s+(\S+)", log, flags=re.M)
        if hits:
            stats[k] = float(hits[-1][1])
    if stats:
        out["ipopt_unscaled"] = stats
    out["successful"] = "Successful solution" in log
    lines = [ln.rstrip() for ln in log.splitlines() if ln.strip()]
    out["log_tail"] = lines[-8:]
    return out


def raw_key(raw):
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def model_key(raw):
    """Backend-independent model identity: the raw hash with ``remote`` cleared (the only
    field that differs between the local and remote runs of the same model)."""
    return raw_key(dict(raw, remote=False))


def independent_check(raw, values):
    """Feasibility and stationarity of the reference point, evaluated by the Rust frontend with
    finite differences (``tools/corpus/kkt_check.py``). None when the Rust path rejects the
    model or a value is missing. Not APMonitor output; labelled as such in the fixture."""
    import gekko_rust
    import kkt_check

    try:
        compiled = gekko_rust._native.compile_raw(
            dict(raw, remote=False, solver_options=[]), "solve"
        )
    except Exception:  # noqa: BLE001 - blocked models have no check
        return None
    x = [values.get(n) for n in compiled.variable_names]
    if any(not isinstance(v, (int, float)) for v in x):
        return None
    k = kkt_check.check(compiled, x)
    obj = compiled.evaluate_objective(x, list(compiled.parameter_values))
    return {"objective_rust_eval": float(obj), **k}


def model_entry(r, s):
    raw = s["raw"]
    steady = s["imode"] in (1, 3)
    key = raw_key(raw)
    parsed = parse_log(s.get("log", ""))
    outs = s["outputs"]
    # Success needs GEKKO's status AND APMonitor's own "Successful solution" line in this
    # solve's log, so results that GEKKO loaded from somewhere else are never taken as success.
    ok = (
        s.get("solve_error") is None
        and outs.get("APPSTATUS") == 1
        and "values" in s
        and parsed["successful"]
    )
    solver_code = outs.get("SOLVER")
    label = s["model_name"] if r["file"] == "tools/reference/test_models.py" else None
    entry = {
        "label": (label or f"{r['file']}#{model_key(raw)[:12]}")
        + (f"@call{s['call']}" if s.get("call", 1) > 1 else ""),
        "call": s.get("call", 1),
        "model_serial": s.get("model_serial"),
        "model_key": model_key(raw),
        "file": r["file"],
        "raw_sha256": key,
        "imode": s["imode"],
        "remote_requested_by_script": s["remote_requested"],
        "solver_options": s["solver_options"],
        "solver_code": solver_code,
        "solver": parsed.get("solver"),
        "linear_solver": parsed.get("linear_solver"),
        "apm_version": parsed.get("apm_version"),
        "status": "success" if ok else "failure",
        "outputs": outs,
        "objective": outs.get("OBJFCNVAL") if ok else None,
        "iterations": parsed.get("ipopt_iterations", outs.get("ITERATIONS")),
        "solve_time": outs.get("SOLVETIME"),
        "wall_time": s["wall_time"],
        "ipopt_exit": parsed.get("ipopt_exit"),
        "ipopt_unscaled": parsed.get("ipopt_unscaled"),
        "solve_error": s.get("solve_error"),
        "attempts": s.get("attempts", 1),
        "log_tail": parsed["log_tail"],
        "values": s.get("values"),
        "time": s.get("time"),
        "entity_outputs": s.get("entity_outputs"),
        "independent_check_of_reference_point": (
            independent_check(raw, s["values"]) if ok and steady else None
        ),
        "raw": raw,
    }
    return entry


def write_fixture(path, doc):
    """Indented JSON for review; compact for the few files above ``COMPACT_ABOVE`` bytes."""
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    if len(text) <= COMPACT_ABOVE:
        text = json.dumps(doc, indent=1, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")


def slug(label):
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("local", "remote"), required=True)
    ap.add_argument("--only", choices=("all", "tests", "corpus"), default="all")
    ap.add_argument("--imodes", default="1,3", help="IMODEs to record, e.g. 4")
    ap.add_argument("--files", default="", help="comma-separated corpus paths to run (default all)")
    ap.add_argument("--all-calls", action="store_true", help="record every solve, not the first")
    ap.add_argument("repo", type=pathlib.Path)
    a = ap.parse_args()
    imodes = tuple(int(t) for t in a.imodes.split(","))
    dynamic = imodes != (1, 3)
    if dynamic and any(i in (1, 3) for i in imodes):
        ap.error("--imodes takes either the steady-state set 1,3 or dynamic modes only")
    wanted = {f.strip() for f in a.files.split(",") if f.strip()}
    sys.path.insert(0, str(ROOT / "tools" / "corpus"))  # kkt_check; python -I drops it
    import gekko

    repo = a.repo.resolve()
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    sources = []
    if a.only in ("all", "tests"):
        sources.append((TEST_MODELS, "tools/reference/test_models.py"))
    if a.only in ("all", "corpus"):
        sources += [(p, p.relative_to(repo).as_posix()) for p in corpus_files(repo)]
    if wanted:
        sources = [(p, lb) for p, lb in sources if lb in wanted]
        missing = wanted - {lb for _, lb in sources}
        if missing:
            ap.error(f"not in the corpus: {sorted(missing)}")

    sub = "imode" + "".join(map(str, imodes)) if dynamic else ""
    if a.all_calls:
        sub = (sub or "imode13") + "-calls"
    out_dir = OUT / a.backend / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    header = {
        "schema": FIXTURE_SCHEMA,
        "backend": a.backend,
        "gekko_version": gekko.__version__ if hasattr(gekko, "__version__") else None,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "date": datetime.date.today().isoformat(),
        "corpus_source": f"https://github.com/BYU-PRISM/gekko (MIT) commit {commit}",
        "generated_by": "python -I tools/reference/run_reference.py "
        f"--backend {a.backend}{f' --imodes {a.imodes}' if dynamic else ''}"
        f"{' --all-calls' if a.all_calls else ''} <clone>",
        "note": "REFERENCE ENVIRONMENT OUTPUT (APMonitor ran). Never regenerate in CI.",
    }
    summary = []
    for path, label in sources:
        r = run_one(path, label, a.backend, imodes, a.all_calls)
        solves = r.get("solves", [])
        models = [
            model_entry(r, s)
            for s in solves
            if s.get("raw") and (a.all_calls or s.get("call") == 1)
        ]
        if a.all_calls:
            models.sort(key=lambda e: (e["model_serial"], e["call"]))
        else:
            models.sort(key=lambda e: (e["label"], e["raw_sha256"]))
        n_out = sum(1 for s in solves if s.get("call") == 1 and s["imode"] not in imodes)
        print(
            f"{label}: {len(models)} in-scope models "
            f"({sum(e['status'] == 'success' for e in models)} ok), {n_out} other-IMODE, "
            f"{len(r.get('errors', []))} errors{' TIMEOUT' if r.get('timeout') else ''}"
            f"{' CRASH' if r.get('crashed') else ''}",
            file=sys.stderr,
        )
        summary.append(
            {
                "file": label,
                "in_scope_models": len(models),
                "other_imode_models": n_out,
                "timeout": bool(r.get("timeout")),
                "crashed": r.get("crashed") or False,
                "script_errors": r.get("errors", []),
                "blocked": r.get("blocked", []),
            }
        )
        if models:
            doc = {**header, "source_file": label, "models": models}
            write_fixture(out_dir / f"{slug(label)}.json", doc)
    index = out_dir / "index.json"
    if wanted and index.is_file():
        # A partial re-freeze (--files) keeps the other files' summary rows.
        done = {row["file"] for row in summary}
        old = json.loads(index.read_text(encoding="utf-8")).get("files", [])
        summary = sorted(
            [row for row in old if row["file"] not in done] + summary, key=lambda r: r["file"]
        )
    index.write_text(
        json.dumps({**header, "files": summary}, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
