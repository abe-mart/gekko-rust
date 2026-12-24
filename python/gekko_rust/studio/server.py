"""The studio's server. For this computer only.

It runs model files and flashes boards, so no other page or computer may reach it: it listens on the
loopback address, answers only requests addressed to it by that name (against DNS rebinding), and
everything under ``/api/`` needs a secret that only the address printed at the start contains, sent
as a header that other sites' pages cannot send.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import arduino, models

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
TYPES = {".js": "text/javascript", ".css": "text/css", ".json": "application/json"}
LARGEST = 5_000_000  # bytes in a request
PORT = 8765


class Studio:
    def __init__(self, files=(), port=0):
        self.token = secrets.token_urlsafe(24)
        self.folder = Path(tempfile.mkdtemp(prefix="gekko-studio-"))
        self.lock = threading.Lock()  # one model or board at a time
        self.sources = {}  # own models: id -> path
        self.loaded = {}  # id -> what load() returned, or {"error": ...}
        for f in files:
            path = Path(f).resolve()
            if not path.is_file():
                raise SystemExit(f"No such file: {f}")
            self.add(path)
        self.catalog = json.loads((WEB / "models/catalog.json").read_text(encoding="utf-8"))
        self.http = _listen(port, _handler(self))
        self.port = self.http.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/#token={self.token}"

    def serve_forever(self):
        self.http.serve_forever()

    def close(self):
        self.http.server_close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def add(self, path):
        """Register a model file; the same file keeps its id."""
        for known, p in self.sources.items():
            if p == path:
                return known
        base = "own_" + (re.sub(r"\W+", "_", path.stem, flags=re.ASCII).strip("_") or "model")
        name, n = base, 2
        while name in self.sources:
            name, n = f"{base}_{n}", n + 1
        self.sources[name] = path
        return name

    # What the page can ask for. Each takes the request's JSON object.

    def own_models(self, _):
        """The model files given at the start, or opened since."""
        for name in list(self.sources):
            if name not in self.loaded:
                try:
                    self.load({"id": name})
                except models.ModelFileError:
                    pass  # it is in self.loaded, for the page to show
        return {"models": list(self.loaded.values())}

    def open(self, request):
        """A model file chosen in the page: only its name and text are known."""
        stem = re.sub(r"\W+", "_", Path(str(request["name"])).stem).strip("_") or "model"
        path = self.folder / "models" / f"{stem}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(str(request["text"]), encoding="utf-8")
        return self.load({"id": self.add(path)})

    def load(self, request):
        """Read a model file (again) and make its controllers, for the set points in the
        page's ``limits`` where it has any, otherwise for those the model tells."""
        name = request["id"]
        path = self.sources[name]
        title = path.stem.replace("_", " ")
        with self.lock:
            try:
                model = models.run("describe", path)
                out = self.folder / "controllers" / name
                out.mkdir(parents=True, exist_ok=True)
                for o in model["outputs"]:
                    wanted = request.get("limits", {}).get(o["id"], {})
                    for k in ("sp", "sp_min", "sp_max"):
                        if wanted.get(k) is not None:
                            o[k] = float(wanted[k])
                    o["prepared"] = [o["sp_min"], o["sp_max"]]

                def make(steps):  # the generator's simulated runs take up to 20 s per controller
                    way = models.way(model["outputs"])
                    return models.run("make", path, out=str(out), steps=[steps], set_points=way)

                made = {}
                with ThreadPoolExecutor(4) as pool:
                    for part in pool.map(make, model["steps"]):
                        made.update(part)
            except models.ModelFileError as e:
                self.loaded[name] = {"id": name, "name": title, "error": str(e)}
                raise
        controllers = {}
        for key, entry in made.items():
            if file := entry.pop("file", None):
                entry["header"] = f"api/controller/{name}/{file}"
            controllers[f"{name}/{key}"] = entry
        about = f"From {path.name}."
        self.loaded[name] = {
            "model": {
                "id": name,
                "name": title,
                "about": about,
                "own": True,
                "vref": 5,
                "wiring": [],
                **model,
            },
            "controllers": controllers,
        }
        return self.loaded[name]

    def controller(self, path):
        """The header behind a path that ``load`` or ``web/measurements.json`` gave, or None."""
        if m := re.fullmatch(r"api/controller/(\w+)/(\d+-\w+\.h)", path):
            file = self.folder / "controllers" / m[1] / m[2]
            return (
                file.read_text(encoding="utf-8")
                if m[1] in self.sources and file.is_file()
                else None
            )
        m = re.fullmatch(r"controllers/(\w+)-(\d+)-(rti|linear)\.h\.txt", path)
        example = m and next((c for c in self.catalog if c["id"] == m[1]), None)
        if not example or int(m[2]) not in example["steps"]:
            return None
        file = self.folder / "controllers" / m[1] / f"{m[2]}-{m[3]}.h"
        with self.lock:
            if not file.is_file():
                file.parent.mkdir(parents=True, exist_ok=True)
                models.run(
                    "make",
                    HERE / example["file"],
                    out=str(file.parent),
                    steps=[int(m[2])],
                    methods=[m[3]],
                    set_points=models.way(example["outputs"]),
                )
        return file.read_text(encoding="utf-8")

    def arduino(self, request):
        with self.lock:
            return arduino.status(_fqbn(request))

    def install(self, request):
        with self.lock:
            arduino.install_core(_fqbn(request))
            return arduino.status(_fqbn(request))

    def build(self, request):
        """Build the page's sketch, and flash it if the request names a port."""
        header = self.controller(str(request["header"]))
        if header is None:
            raise arduino.ArduinoError("That controller is gone. Load the model again.")
        with self.lock:
            folder = self.folder / "sketch" / "mpc"
            shutil.rmtree(folder.parent, ignore_errors=True)
            folder.mkdir(parents=True)
            (folder / "mpc.ino").write_text(str(request["sketch"]), encoding="utf-8")
            (folder / "controller.h").write_text(header, encoding="utf-8")
            fqbn = _fqbn(request)
            sizes = arduino.build(folder, fqbn)
            if port := request.get("port"):
                arduino.upload(folder, fqbn, str(port))
            return {**sizes, "uploaded": bool(port)}


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this would let two programs share a port.
    allow_reuse_address = sys.platform != "win32"


def _listen(port, handler):
    """At ``port``, or at the usual one, so that the browser finds its settings again, or a free one."""
    if port:
        return _Server(("127.0.0.1", port), handler)
    try:
        return _Server(("127.0.0.1", PORT), handler)
    except OSError:
        return _Server(("127.0.0.1", 0), handler)


def _fqbn(request):
    fqbn = str(request["fqbn"])
    if not re.fullmatch(r"[\w.-]+:[\w.-]+:[\w.-]+(:[\w.,=-]+)?", fqbn):
        raise arduino.ArduinoError("Not a board name.")
    return fqbn


def _handler(studio):
    actions = {
        "own_models": studio.own_models,
        "open": studio.open,
        "load": studio.load,
        "arduino": studio.arduino,
        "install": studio.install,
        "build": studio.build,
    }

    class Handler(SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **TYPES}

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB), **kwargs)

        def log_message(self, *_):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def answer(self, code, body, kind="application/json"):
            data = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refused(self, api):
            """Answers a request that may not be served."""
            hosts = {f"127.0.0.1:{studio.port}", f"localhost:{studio.port}"}
            given = self.headers.get("X-Studio-Token", "").encode()
            if self.headers.get("Host") in hosts and (
                not api or hmac.compare_digest(given, studio.token.encode())
            ):
                return False
            self.close_connection = True  # a body may be left unread
            self.answer(403, {"error": "Open the address that the studio printed when it started."})
            return True

        def do_GET(self):
            path = self.path.split("?")[0].lstrip("/")
            if path.startswith(("api/", "controllers/")):
                if self.refused(api=True):
                    return
                text = studio.controller(path)
                if text is None:
                    self.answer(404, {"error": "No such controller."})
                else:
                    self.answer(200, text, "text/plain")
            elif not self.refused(api=False):
                super().do_GET()

        def do_HEAD(self):
            if not self.refused(api=False):
                super().do_HEAD()

        def do_POST(self):
            if self.refused(api=True):
                return
            action = (
                actions.get(self.path[len("/api/") :]) if self.path.startswith("/api/") else None
            )
            length = int(self.headers.get("Content-Length") or 0)
            if not action or length > LARGEST:
                self.close_connection = True
                return self.answer(404 if not action else 413, {"error": "Not possible."})
            try:
                self.answer(200, action(json.loads(self.rfile.read(length))))
            except (models.ModelFileError, arduino.ArduinoError) as e:
                self.answer(422, {"error": str(e)})
            except (KeyError, TypeError, ValueError) as e:
                self.answer(400, {"error": f"Not understood: {e!r}"})

    return Handler
