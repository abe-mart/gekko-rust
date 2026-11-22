"""Compare Rust solutions with the frozen APMonitor reference fixtures (P2-R; roadmap §6).

Never runs APMonitor: it only reads ``tests/fixtures/reference/<backend>/*.json``. Usage::

    python -I tools/reference/compare_rust.py            # writes the agreement report

For every fixture model the Rust path solves exactly the model the reference solved (the raw
model captured just before APMonitor ran), with the same tolerance mapping as ``m.solve()``
(``tol = min(RTOL, OTOL)``, ``MAX_ITER``) and the setup-only blockers stripped, as in
``tools/corpus/harness.py``. Agreement rules (contracts §13, A-13):

* objective: ``|f_rust - f_ref| <= OBJ_TOL * (1 + |f_ref|)``;
* point: ``max_i |x_i - xref_i| / (1 + |xref_i|) <= X_TOL`` over the Rust decision variables;
* ``match``: both hold. ``same objective, other point``: only the objective holds and the Rust
  point passes the independent KKT check (non-unique optimum, spec §15.2). ``different local
  optimum``: both points pass the KKT check but objectives differ (nonconvex model), split by
  which side is lower. Everything else is named by what failed.

The drop-in count (roadmap §6) is ``match`` + ``same objective, other point`` among corpus
models; a different local optimum is reported but not counted ("a model that runs but
disagrees with the reference counts as a failure").
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "reference"
OUT_MD = ROOT / "docs" / "compatibility" / "reference-agreement.md"
OUT_JSON = FIX / "rust-agreement.json"
OBJ_TOL = 1e-5
X_TOL = 1e-4
TEST_FILE = "tools/reference/test_models.py"
MULTISTART_FIELDS = (
    "equations",
    "objectives",
    "intermediates",
    "parameters",
    "constants",
    "connections",
    "objects",
)


def load(backend):
    d = FIX / backend
    out = {}
    if not d.is_dir():
        return out, None
    header = None
    for p in sorted(d.glob("*.json")):
        if p.name == "index.json":
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        header = header or {k: v for k, v in doc.items() if k != "models"}
        for e in doc["models"]:
            out[e["model_key"] + "|" + e["label"]] = e
    return out, header


def rust_solve(raw):
    import gekko_rust

    raw = dict(raw, remote=False, solver_options=[])
    try:
        compiled = gekko_rust._native.compile_raw(raw, "solve")
    except gekko_rust.ModelError as e:
        feats = sorted({d["feature"] or d["kind"] for d in getattr(e, "diagnostics", [])})
        return None, {"blocked": feats}
    g = raw["global_options"]
    tol = min(float(g.get("RTOL", 1e-6)), float(g.get("OTOL", 1e-6)))
    r = compiled.solve(tol=tol, max_iter=int(g.get("MAX_ITER", 250)), log=False)
    return compiled, r


def classify(compiled, r, ref, kkt):
    import kkt_check

    rust_ok = bool(r["success"])
    ref_ok = ref["status"] == "success"
    if not rust_ok and not ref_ok:
        return "both fail", {}
    if not rust_ok:
        return "rust fails, reference solves", {"rust_status": r["status"]}
    if not ref_ok:
        return "rust solves, reference fails", {}
    names = compiled.variable_names
    xref = [ref["values"].get(n) for n in names]
    if any(not isinstance(v, (int, float)) for v in xref):
        return "reference values missing", {}
    f, fref = float(r["objective"]), float(ref["objective"])
    obj_err = abs(f - fref) / (1 + abs(fref))
    x_err = max([abs(a - b) / (1 + abs(b)) for a, b in zip(r["x"], xref)] + [0.0])
    detail = {"obj_err": obj_err, "x_err": x_err, "f_rust": f, "f_ref": fref}
    rust_kkt = kkt["rust"] or kkt_check.check(compiled, r["x"])
    kkt["rust"] = rust_kkt
    rust_good = rust_kkt["feasible"] and rust_kkt["stationary"]
    detail["rust_kkt"] = rust_good
    if obj_err <= OBJ_TOL and x_err <= X_TOL:
        return "match", detail
    ref_chk = ref.get("independent_check_of_reference_point") or {}
    ref_good = bool(ref_chk.get("feasible") and ref_chk.get("stationary"))
    detail["ref_kkt"] = ref_good
    if obj_err <= OBJ_TOL:
        return ("same objective, other point" if rust_good else "rust point fails KKT"), detail
    if rust_good and ref_good:
        side = "rust lower" if f < fref else "reference lower"
        return f"different local optimum ({side})", detail
    if not rust_good:
        return "rust point fails KKT", detail
    return "reference point fails KKT", detail


def multistart_key(ref):
    """Same problem up to start values: everything but the variables' initial values."""
    raw = ref["raw"]
    variables = [{k: v for k, v in e.items() if k != "value"} for e in raw["variables"]]
    parts = [raw.get(k) for k in MULTISTART_FIELDS] + [variables]
    parts.append(raw["global_options"].get("SOLVER"))
    return ref["file"] + "|" + json.dumps(parts, sort_keys=True)


def main():
    sys.path.insert(0, str(ROOT / "tools" / "corpus"))
    backends = [b for b in ("local", "remote") if (FIX / b).is_dir()]
    data = {b: load(b) for b in backends}
    keys = sorted({k for b in backends for k in data[b][0]})
    rows, out = [], []
    tally = {b: defaultdict(Counter) for b in backends}
    blockers = Counter()
    starts = defaultdict(list)  # multistart key -> [(rust (ok, f, x), {backend: (ok, f, x)})]
    for k in keys:
        any_ref = next(data[b][0][k] for b in backends if k in data[b][0])
        group = "tests" if any_ref["file"] == TEST_FILE else "corpus"
        compiled, r = rust_solve(any_ref["raw"])
        rec = {"label": any_ref["label"], "file": any_ref["file"], "group": group}
        if compiled is None:
            for f in r["blocked"]:
                blockers[f] += 1 if group == "corpus" else 0
            rec["rust"] = {"blocked": r["blocked"]}
            for b in backends:
                if k in data[b][0]:
                    tally[b][group]["blocked by unsupported feature"] += 1
            rows.append((group, any_ref["label"], "blocked: " + ", ".join(r["blocked"]), {}))
            out.append(rec)
            continue
        rec["rust"] = {
            "status": r["status"],
            "objective": r["objective"],
            "iterations": r["iterations"],
        }
        kkt = {"rust": None}
        cells = {}
        for b in backends:
            ref = data[b][0].get(k)
            if ref is None:
                continue
            verdict, det = classify(compiled, r, ref, kkt)
            tally[b][group][verdict] += 1
            cells[b] = (verdict, det, ref)
            rec[b] = {"verdict": verdict, **{kk: v for kk, v in det.items()}}
        rows.append((group, any_ref["label"], None, cells))
        out.append(rec)
        if group == "corpus":
            xr = dict(zip(compiled.variable_names, r["x"]))
            starts[multistart_key(any_ref)].append(
                (
                    (bool(r["success"]), r["objective"], xr),
                    {
                        b: (c[2]["status"] == "success", c[2].get("objective"), c[2].get("values"))
                        for b, c in cells.items()
                    },
                )
            )
    OUT_JSON.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    write_md(backends, data, tally, rows, blockers, starts)


def _best(results):
    ok = [(f, x) for good, f, x in results if good and f is not None]
    return min(ok, key=lambda t: t[0]) if ok else (None, None), len(ok)


def multistart_md(backends, starts):
    """Compare the selected (lowest successful) solution over models solved from many starts."""
    groups = [(k, v) for k, v in sorted(starts.items()) if len(v) > 1]
    if not groups:
        return []
    md = [
        "\n## Multistart selection\n",
        "Corpus models that solve the same problem from several starting points (everything in "
        "the raw model equal except the variables' initial values). A multistart script keeps "
        "the lowest objective among successful solves, so this compares that selection rather "
        "than each start. Agreement uses the same tolerances as above.\n",
        "| File | Starts | Rust solved | Rust best | "
        + " | ".join(f"{b} solved | {b} best | {b} verdict" for b in backends)
        + " |",
        "|---|---|---|---|" + "---|---|---|" * len(backends),
    ]
    for key, items in groups:
        (fr, xr), nr = _best([it[0] for it in items])
        cells = []
        for b in backends:
            (fb, xb), nb = _best([it[1][b] for it in items if b in it[1]])
            if fr is None or fb is None:
                verdict = "no successful solve" if fb is None else "rust has none"
            elif abs(fr - fb) <= OBJ_TOL * (1 + abs(fb)):
                same_x = all(
                    abs(xr[n] - xb[n]) / (1 + abs(xb[n])) <= X_TOL
                    for n in xr
                    if isinstance(xb.get(n), (int, float))
                )
                verdict = "same selection" if same_x else "same objective, other point"
            else:
                verdict = "rust lower" if fr < fb else "reference lower"
            cells.append(f"{nb} | {_fmt(fb)} | {verdict}")
        md.append(
            f"| {key.split('|', 1)[0]} | {len(items)} | {nr} | {_fmt(fr)} | "
            + " | ".join(cells)
            + " |"
        )
    return md


def _fmt(v):
    return "" if v is None else f"{v:.6g}"


def write_md(backends, data, tally, rows, blockers, starts):
    md = [
        "# Rust vs APMonitor reference agreement (P2-R)\n",
        "Generated by `python -I tools/reference/compare_rust.py`. Do not edit by hand.\n",
        "References are frozen fixtures from the separately labelled reference environment "
        "(`tools/reference/run_reference.py`, ADR-0011); APMonitor did not run to make this page. "
        f"Agreement: objective within {OBJ_TOL:g}·(1+|f_ref|) and every decision variable "
        f"within {X_TOL:g}·(1+|x_ref|) (contracts A-13). Where they differ, both points are "
        "checked independently for feasibility and stationarity (`tools/corpus/kkt_check.py`).\n",
        "## Reference environments\n",
        "| Backend | Platform | GEKKO | APM version | Solvers (linear solver) | Date |",
        "|---|---|---|---|---|---|",
    ]
    for b in backends:
        models, h = data[b]
        solvers = Counter(
            f"{e.get('solver')} ({e.get('linear_solver') or '-'})" for e in models.values()
        )
        apm = sorted({str(e.get("apm_version")) for e in models.values()})
        md.append(
            f"| {b} | {h['platform']} | {h['gekko_version']} | {', '.join(apm)} | "
            + ", ".join(f"{k}: {v}" for k, v in sorted(solvers.items()))
            + f" | {h['date']} |"
        )
    for group in ("corpus", "tests"):
        md += [f"\n## Summary: {group}\n"]
        verdicts = sorted({v for b in backends for v in tally[b][group]})
        md.append("| Verdict | " + " | ".join(backends) + " |")
        md.append("|---|" + "---|" * len(backends))
        for v in verdicts:
            md.append(f"| {v} | " + " | ".join(str(tally[b][group][v]) for b in backends) + " |")
        md.append(
            "| **total** | "
            + " | ".join(str(sum(tally[b][group].values())) for b in backends)
            + " |"
        )
        if group == "corpus":
            for b in backends:
                t = tally[b]["corpus"]
                n = sum(t.values())
                ok = t["match"] + t["same objective, other point"]
                if n:
                    md.append(
                        f"\n**Drop-in rate against `{b}` references:** {ok}/{n} "
                        f"({100 * ok / n:.0f}%) of in-scope corpus models match "
                        "(roadmap §6 definition)."
                    )
    md += multistart_md(backends, starts)
    if blockers:
        md += ["\n## Corpus models blocked in Rust\n", "| Feature | Models |", "|---|---|"]
        md += [f"| `{k}` | {v} |" for k, v in sorted(blockers.items(), key=lambda kv: -kv[1])]
    md += [
        "\n## Per model\n",
        "| Group | Model | "
        + " | ".join(f"{b} verdict | {b} f_ref | {b} solver" for b in backends)
        + " | f_rust | obj err | x err |",
        "|---|---|" + "---|---|---|" * len(backends) + "---|---|---|",
    ]
    for group, label, blocked, cells in sorted(rows, key=lambda t: (t[0] != "corpus", t[1])):
        if blocked:
            md.append(f"| {group} | {label} | {blocked} |" + " |" * (3 * len(backends) + 2))
            continue
        parts, fr, oe, xe = [], None, None, None
        for b in backends:
            if b not in cells:
                parts.append(" | | ")
                continue
            v, det, ref = cells[b]
            parts.append(f"{v} | {_fmt(ref.get('objective'))} | {ref.get('solver') or ''}")
            fr = det.get("f_rust", fr)
            oe = det.get("obj_err", oe)
            xe = det.get("x_err", xe)
        md.append(
            f"| {group} | {label} | "
            + " | ".join(parts)
            + f" | {_fmt(fr)} | {'' if oe is None else f'{oe:.1e}'} | "
            + f"{'' if xe is None else f'{xe:.1e}'} |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    for b in backends:
        for group in ("corpus", "tests"):
            print(b, group, dict(tally[b][group]), file=sys.stderr)


if __name__ == "__main__":
    main()
