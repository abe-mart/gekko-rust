"""The studio's local app: reading model files, its server, and its use of arduino-cli (a stand-in
here). Model files run in processes of their own, so it cannot use ``no_apmonitor``; that nothing is
solved is tested instead."""

import json
import re
import stat
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from gekko_rust.studio import arduino, models
from gekko_rust.studio.server import WEB, Studio

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "python/gekko_rust/studio/examples"
MODEL = """
import numpy as np
from gekko import GEKKO
m = GEKKO(remote=False)
m.time = np.linspace(0, 30, 16)
u = m.MV(value=20, lb={lb}, ub=100, name="u"); u.STATUS = 1; u.FSTATUS = 0; u.DCOST = 0.1
T = m.CV(value=20, name="t"); T.STATUS = 1; T.FSTATUS = 1; T.SP = 40; T.WSP = 1
m.Equation(12 * T.dt() == -(T - 20) + 0.6 * u)
m.options.IMODE = {imode}; m.options.CV_TYPE = 2; m.options.NODES = 2
{end}
"""


def write(
    folder, name="room.py", lb=0, imode=6, end="m.solve(disp=False)\nraise SystemExit('solved')"
):
    path = folder / name
    path.write_text(MODEL.format(lb=lb, imode=imode, end=end), encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ["tclab", "quad_tank"])
def test_examples_are_copies_of_the_repository_s(name):
    assert (EXAMPLES / f"{name}.py").read_text() == (
        ROOT / f"embedded/examples/{name}.py"
    ).read_text()


def test_catalog_agrees_with_the_model_files():
    for entry in json.loads((WEB / "models/catalog.json").read_text(encoding="utf-8")):
        d = models.run("describe", EXAMPLES.parent / entry["file"])
        assert d["default_steps"] == entry["default_steps"]
        assert d["interval"] == pytest.approx(entry["interval_s"])
        for kind, keys in (("inputs", ("id", "min", "max", "off")), ("outputs", ("id", "sp"))):
            assert [[x[k] for k in keys] for x in d[kind]] == [
                [x[k] for k in keys] for x in entry[kind]
            ]


def test_a_script_is_read_up_to_its_solve(tmp_path):
    d = models.run("describe", write(tmp_path))
    assert (d["interval"], d["default_steps"], d["steps"]) == (2, 15, [8, 11, 15, 22])
    assert d["start"] == ["t"]
    assert d["inputs"][0] == {"id": "u", "name": "u", "unit": "", "min": 0, "max": 100, "off": 0}
    assert d["outputs"][0]["trip"] is None  # the model has no upper limit: the user has to say


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"end": "1 / 0"}, r"Line 10: ZeroDivisionError"),
        ({"end": "(("}, r"Line 10: SyntaxError"),
        ({"imode": 3}, "IMODE = 3"),
        ({"lb": None}, "lower and an upper limit"),
        ({"end": "del m; import os; os._exit(3)"}, "ended Python"),
        ({"end": "del m"}, "No GEKKO model"),
    ],
)
def test_what_is_wrong_with_a_file(tmp_path, change, message):
    with pytest.raises(models.ModelFileError, match=message):
        models.run("describe", write(tmp_path, **change))


def test_a_changed_horizon_gives_what_a_model_with_that_horizon_gives(tmp_path):
    path = write(tmp_path)
    longer = tmp_path / "longer.py"
    longer.write_text(path.read_text().replace("0, 30, 16", "0, 44, 23"))
    models.run("make", path, out=str(tmp_path), steps=[8, 22], methods=["rti", "linear"])
    made = {m: (tmp_path / f"22-{m}.h").read_text() for m in ("rti", "linear")}
    models.run("make", longer, out=str(tmp_path), steps=[22], methods=["rti", "linear"])
    assert made == {m: (tmp_path / f"22-{m}.h").read_text() for m in ("rti", "linear")}


def test_estimates_agree_with_the_measured_sketches(tmp_path):
    measured = json.loads((WEB / "measurements.json").read_text(encoding="utf-8"))["controllers"]
    for entry in json.loads((WEB / "models/catalog.json").read_text(encoding="utf-8")):
        made = models.run(
            "make",
            EXAMPLES.parent / entry["file"],
            out=str(tmp_path),
            steps=entry["steps"],
            set_points=models.way(entry["outputs"]),
        )
        for key, e in made.items():
            m = measured[f"{entry['id']}/{key}"]
            if "refused" in e or "refused" in m:
                assert ("refused" in e) == ("refused" in m)
                continue
            if key.endswith("nmpc"):
                assert e["arm"]["flash"] == pytest.approx(m["arm"]["flash"], rel=0.2)
                assert e["arm"]["ram"] == pytest.approx(m["arm"]["ram"], abs=30)
                assert e["arm"]["stack"] == pytest.approx(m["arm"]["stack"], rel=0.25)
                continue
            assert e["avr"]["flash"] == pytest.approx(m["avr"]["flash"], abs=500)
            assert e["avr"]["free"] == pytest.approx(m["avr"]["free"], abs=30)
            assert e["arm"]["flash"] == pytest.approx(m["arm"]["flash"], abs=500)
            assert m["avr"]["ms_max"] / 2.7 < e["avr"]["ms"] < m["avr"]["ms_max"] * 3.1
            assert m["avr"]["ms_first"] < 5 * e["avr"]["ms"]
            assert e["difference"] == pytest.approx(m["difference"], abs=0.02)


CLI = """#!{python}
import json, pathlib, sys
log = pathlib.Path({log!r})
log.write_text(log.read_text() + " ".join(sys.argv[1:]) + "\\n" if log.exists() else " ".join(sys.argv[1:]) + "\\n")
port = lambda a, *b: dict(port=dict(address=a, protocol="serial"), matching_boards=[dict(name=n, fqbn=f) for n, f in b])
answers = {{
    "core list": dict(platforms=[dict(id="arduino:avr", installed_version="1.8.6")]),
    "board list": dict(detected_ports=[port("P0"), port("P1", ("Mega", "arduino:avr:mega")), port("P2", ("Uno", "arduino:avr:uno"))]),
    "compile": dict(success=True, builder_result=dict(executable_sections_size=[dict(name="text", size=20000), dict(name="data", size=900)])),
    "upload": {{}},
}}
key = " ".join(sys.argv[1:3])
answer = answers.get(key, answers.get(sys.argv[1]))
if sys.argv[1] == "compile" and "BROKEN" in (pathlib.Path(sys.argv[-2]) / "mpc.ino").read_text():
    print(json.dumps(dict(success=False, compiler_err="mpc.ino:1: error: BROKEN")))
    sys.exit(1)
print(json.dumps(answer))
"""


@pytest.fixture
def cli(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the stand-in is a script with a #! line")
    log = tmp_path / "cli.log"
    program = tmp_path / "arduino-cli"
    program.write_text(CLI.format(python=sys.executable, log=str(log)))
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("ARDUINO_CLI", str(program))
    return log


@pytest.fixture
def studio(tmp_path):
    s = Studio([write(tmp_path)])
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.http.shutdown()
    s.close()


def ask(studio, path, body=None, token=None, host=None):
    """(status, answer) of a request."""
    url = f"http://127.0.0.1:{studio.port}/{path}"
    headers = {"X-Studio-Token": studio.token if token is None else token}
    if host:
        headers["Host"] = host
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers)) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_only_the_page_it_opened_can_use_the_server(studio):
    assert studio.http.server_address[0] == "127.0.0.1"
    assert ask(studio, "index.html", token="")[0] == 200
    for path in ("api/open", "api/build", "api/own_models"):
        assert ask(studio, path, {}, token="")[0] == 403
        assert ask(studio, path, {}, token="wrong")[0] == 403
        assert ask(studio, path, {}, host="evil.example")[0] == 403
    assert ask(studio, "index.html", host="evil.example")[0] == 403
    assert ask(studio, "%2e%2e/server.py")[0] == 404
    assert ask(studio, "controllers/tclab-20-rti.h.txt", token="")[0] == 403
    assert ask(studio, "controllers/tclab-21-rti.h.txt")[0] == 404
    assert ask(studio, "api/controller/own_room/..%2f..%2fx")[0] == 404


def test_from_a_model_file_to_a_flashed_board(studio, cli):
    code, text = ask(studio, "api/own_models", {})
    own = json.loads(text)["models"][0]
    assert code == 200 and own["model"]["id"] == "own_room"
    entry = own["controllers"]["own_room/15/rti"]
    code, header = ask(studio, entry["header"])
    assert "LMPC_N 15" in header
    request = {"fqbn": "arduino:avr:uno", "header": entry["header"], "sketch": "void setup() {}"}
    status = json.loads(ask(studio, "api/arduino", request)[1])
    assert [(p["address"], p["suits"]) for p in status["ports"]] == [
        ("P2", True),
        ("P0", True),
        ("P1", False),
    ]
    assert json.loads(ask(studio, "api/build", request)[1]) == {
        "flash": 20000,
        "ram": 900,
        "uploaded": False,
    }
    assert "upload" not in cli.read_text()
    assert (studio.folder / "sketch/mpc/controller.h").read_text() == header
    assert json.loads(ask(studio, "api/build", {**request, "port": "P2"})[1])["uploaded"]
    assert re.search(r"^upload -b arduino:avr:uno -p P2 ", cli.read_text(), re.M)
    # Another board, a board that is gone, a sketch that does not compile, and no board name at all.
    cli.unlink()
    for change, message in (
        ({"port": "P1"}, "Mega"),
        ({"port": "P9"}, "no board at P9"),
        ({"sketch": "BROKEN", "port": "P2"}, "error: BROKEN"),
        ({"fqbn": "--help", "port": "P2"}, "Not a board name"),
    ):
        code, text = ask(studio, "api/build", {**request, **change})
        assert code == 422 and message in text
    assert "upload" not in cli.read_text()


def test_a_file_opened_in_the_page(studio, tmp_path):
    text = write(tmp_path, "x.py").read_text()
    name = "../../my model ü.py"
    code, answer = ask(studio, "api/open", {"name": name, "text": text})
    assert code == 200
    model = json.loads(answer)["model"]
    assert re.fullmatch(r"own_\w+", model["id"], re.ASCII)
    assert all(studio.folder in p.parents or p.parent == tmp_path for p in studio.sources.values())
    # The same name again replaces it.
    again = json.loads(ask(studio, "api/open", {"name": name, "text": text})[1])["model"]
    assert again["id"] == model["id"]
    code, answer = ask(studio, "api/open", {"name": "bad.py", "text": "1/0"})
    assert code == 422 and "Line 1: ZeroDivisionError" in answer


def test_controllers_for_the_set_points_of_the_page(studio):
    first = json.loads(ask(studio, "api/own_models", {})[1])["models"][0]
    assert first["model"]["outputs"][0]["prepared"] == [20, 40]
    before = ask(studio, "controllers/tclab-10-linear.h.txt")[1]
    limits = {"t": {"sp_max": 55, "trip": 70, "sp_min": None}, "u": {"off": 0}}
    code, text = ask(studio, "api/load", {"id": "own_room", "limits": limits})
    signal = json.loads(text)["model"]["outputs"][0]
    assert code == 200 and signal["prepared"] == [20, 55] and signal["sp"] == 40
    assert ask(studio, "controllers/tclab-10-linear.h.txt")[1] == before
    assert ask(studio, "api/load", {"id": "own_room", "limits": {"t": {"sp": "x"}}})[0] == 400


def test_a_linear_controller_far_from_full_nmpc_is_noticed(tmp_path):
    """The reactor runs away under linear control (docs/numerical/small-mpc-uno-r3.md)."""
    cstr = ROOT / "embedded/examples/cstr.py"
    way = models.way(models.run("describe", cstr)["outputs"])
    made = models.run(
        "make", cstr, out=str(tmp_path), steps=[20], methods=["linear"], set_points=way
    )
    assert made["20/linear"]["difference"] > 10
    near = models.run("make", cstr, out=str(tmp_path), steps=[20], methods=["linear"])
    assert near["20/linear"]["difference"] < 5  # only near the model's own set point


def test_without_the_arduino_tools(monkeypatch):
    monkeypatch.setattr(arduino, "find", lambda: None)
    assert arduino.status("arduino:avr:uno") == {"found": False, "core": False, "ports": []}
    with pytest.raises(arduino.ArduinoError, match="Install the Arduino IDE"):
        arduino.build("x", "arduino:avr:uno")
