"""Rust vs frozen APMonitor reference fixtures (P2-R, ADR-0011). APMonitor never runs here.

``tests/fixtures/reference/<backend>/*.json`` were produced in the reference environment by
``tools/reference/run_reference.py``. Each fixture model is the raw model captured just before
APMonitor solved it, so the Rust path solves exactly the same problem. Rules: contracts A-13 and
``tools/reference/compare_rust.py``.
"""

import hashlib
import json
import os
import sys

import pytest

gekko_rust = pytest.importorskip("gekko_rust")
pytest.importorskip("scipy")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "corpus"))
sys.path.insert(0, os.path.join(ROOT, "tools", "reference"))
import compare_rust  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "reference")
BACKENDS = [b for b in ("local", "remote") if os.path.isdir(os.path.join(FIX, b))]
MODELS = []
for _b in BACKENDS:
    for _k, _e in sorted(compare_rust.load(_b)[0].items()):
        MODELS.append((_b, _e))
AGREEMENT_PATH = os.path.join(FIX, "rust-agreement.json")
RECORDED = []
if os.path.exists(AGREEMENT_PATH):
    with open(AGREEMENT_PATH, encoding="utf-8") as _f:
        RECORDED = json.load(_f)
_CACHE = {}


def _verdict(entry):
    key = entry["raw_sha256"]
    if key not in _CACHE:
        _CACHE[key] = compare_rust.rust_solve(entry["raw"])
    compiled, r = _CACHE[key]
    if compiled is None:
        return "blocked", {}
    return compare_rust.classify(compiled, r, entry, {"rust": None})


def _ids(models):
    return [f"{b}:{e['label']}" for b, e in models]


pytestmark = pytest.mark.skipif(not MODELS, reason="no reference fixtures frozen yet")


@pytest.mark.parametrize("backend, entry", MODELS, ids=_ids(MODELS))
def test_fixture_is_well_formed(backend, entry):
    raw_hash = hashlib.sha256(json.dumps(entry["raw"], sort_keys=True).encode()).hexdigest()
    assert raw_hash == entry["raw_sha256"]
    assert entry["apm_version"], "APM version must be recorded"
    if entry["status"] == "success":
        assert entry["values"] and entry["objective"] is not None
        if entry["solver"] and entry["solver"].startswith("IPOPT"):
            assert entry["linear_solver"], "IPOPT fixtures must name the linear solver"
    else:
        assert entry["objective"] is None


TEST_MODELS = [(b, e) for b, e in MODELS if e["file"] == compare_rust.TEST_FILE]


@pytest.mark.parametrize("backend, entry", TEST_MODELS, ids=_ids(TEST_MODELS))
def test_test_models_agree_with_reference(backend, entry):
    verdict, det = _verdict(entry)
    assert verdict in ("match", "both fail"), (verdict, det)


def test_corpus_agreement_does_not_regress():
    good = ("match", "same objective, other point")
    for backend in BACKENDS:
        recorded = sum(
            1
            for r in RECORDED
            if r["group"] == "corpus" and r.get(backend, {}).get("verdict") in good
        )
        now = sum(
            1
            for b, e in MODELS
            if b == backend and e["file"] != compare_rust.TEST_FILE and _verdict(e)[0] in good
        )
        assert now >= recorded, f"{backend}: {now} agree now vs {recorded} recorded"


def test_as_good_or_better_does_not_regress():
    """Owner's rule (2026-11-24): a better answer than APMonitor's is fine, a worse one is not."""
    for backend in BACKENDS:
        recorded = sum(
            1
            for r in RECORDED
            if r["group"] == "corpus" and r.get(backend, {}).get("as_good_or_better")
        )
        now = sum(
            1
            for b, e in MODELS
            if b == backend
            and e["file"] != compare_rust.TEST_FILE
            and compare_rust.as_good_or_better(*_verdict(e))
        )
        assert now >= recorded, f"{backend}: {now} as good or better now vs {recorded} recorded"


# ---- IMODE 6 (dynamic optimization) -----------------------------------------------------------
# A fast subset of the local IMODE 6 references, one per rule of contracts A-18/A-19 and the
# objective scaling of filter-line-search.md §4 (the full set is in reference-agreement.md).
IMODE6_CASES = {
    "examples/hw_cruisecontrol.py": "CV_TYPE 2, TAU reference trajectory, DCOST slope",
    "examples/hw_MHEandMPC.py": "dead band; FV value clipped to its limits (A-19)",
    "examples/exam_2016_2.py": "NODES 3: objective summed over interior nodes (A-3)",
    "e2e/benchmark2_test.py": "MV_TYPE 1, NODES 4",
    "examples/gekko_18examples.ipynb#ea89e61e8762": "501 points; needs objective scaling",
    "examples/test_fix_free.py": "free, fix_initial, fix_final, free_initial (A-20)",
    "e2e/fishing_optimization_test.py": "FV tied to the final value of a state (A-20)",
    "examples/Energy_Dispatch.ipynb#a4847b70160f": "periodic object, NODES 3",
    "examples/Energy_Dispatch.ipynb#42627d00b1ad": "periodic; MV move slacks capped by the MV range",
    "examples/hw_LMPC.py": "CV MEAS before the first solve has no effect (A-22)",
}
IMODE6 = []
if "local" in BACKENDS:
    for _k, _e in sorted(compare_rust.load("local", "imode6")[0].items()):
        if _e.get("raw") and any(
            _e["label"] == c or (_e["file"] == c and "#" not in c) for c in IMODE6_CASES
        ):
            IMODE6.append(_e)


@pytest.mark.parametrize("entry", IMODE6, ids=[e["label"] for e in IMODE6])
def test_imode6_reaches_the_reference_objective(entry):
    compiled, r = compare_rust.rust_solve(entry["raw"])
    assert compiled is not None, r
    verdict, det = compare_rust.compare_control(compiled, r, entry)
    assert verdict in compare_rust.AGREE, (verdict, det)
