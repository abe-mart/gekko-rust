"""Roadmap P0-9: the compatibility manifest is well formed and every supported*/experimental
entry names at least one test that exists."""

import ast
import pathlib
import re
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = pytest.importorskip("tomli")

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "compatibility" / "manifest.toml"
STATUSES = {"supported", "supported-limited", "experimental", "unsupported", "not-applicable"}
REQUIRED = {"id", "category", "status", "tests"}


def _load():
    with MANIFEST.open("rb") as f:
        return tomllib.load(f)


def _test_exists(test_id):
    path, _, name = test_id.partition("::")
    file = ROOT / path
    if not file.is_file() or not name:
        return False
    text = file.read_text(encoding="utf-8")
    fn = name.split("[")[0]
    if file.suffix == ".rs":
        return re.search(rf"#\[test\]\s*(?:#\[[^\]]*\]\s*)*fn {re.escape(fn)}\(", text) is not None
    tree = ast.parse(text)
    return any(isinstance(n, ast.FunctionDef) and n.name == fn for n in ast.walk(tree))


def test_manifest_schema():
    data = _load()
    assert data["schema"] == 1
    assert data["gekko_version"] == "1.3.3"
    ids = [f["id"] for f in data["feature"]]
    assert len(ids) == len(set(ids)), "duplicate feature ids"
    for f in data["feature"]:
        assert REQUIRED <= f.keys(), f
        assert f["status"] in STATUSES, f
        assert isinstance(f["tests"], list), f
        if f["status"] == "supported-limited":
            assert f.get("limitations"), f"{f['id']}: supported-limited needs limitations"


@pytest.mark.parametrize(
    "feature",
    [
        f
        for f in _load()["feature"]
        if f["status"] in {"supported", "supported-limited", "experimental"}
    ],
    ids=lambda f: f["id"],
)
def test_claimed_features_have_existing_tests(feature):
    assert feature["tests"], f"{feature['id']} claims support but lists no tests"
    for t in feature["tests"]:
        assert _test_exists(t), f"{feature['id']}: test {t!r} not found"
