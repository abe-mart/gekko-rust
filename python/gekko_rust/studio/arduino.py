"""Builds and flashes sketches with ``arduino-cli``: the one on the path, or the one that the
Arduino IDE 2 brings along."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


class ArduinoError(Exception):
    """What went wrong, for the user."""


def find():
    """The path of ``arduino-cli``, or None."""
    if found := os.environ.get("ARDUINO_CLI") or shutil.which("arduino-cli"):
        return found
    inside = Path("lib/backend/resources")
    if sys.platform == "win32":
        roots = [os.environ.get(k) for k in ("ProgramFiles", "LOCALAPPDATA", "ProgramW6432")]
        folders = [
            Path(r) / s / "Arduino IDE/resources/app" for r in roots if r for s in ("", "Programs")
        ]
        name = "arduino-cli.exe"
    elif sys.platform == "darwin":
        roots = [Path("/Applications"), Path.home() / "Applications"]
        folders = [r / "Arduino IDE.app/Contents/Resources/app" for r in roots]
        name = "arduino-cli"
    else:
        folders = [
            Path("/opt/arduino-ide/resources/app"),
            Path("/usr/lib/arduino-ide/resources/app"),
        ]
        name = "arduino-cli"
    return next((str(f / inside / name) for f in folders if (f / inside / name).is_file()), None)


def _run(*args, timeout):
    program = find()
    if not program:
        raise ArduinoError("Install the Arduino IDE 2 or arduino-cli first.")
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        r = subprocess.run(
            [program, *map(str, args), "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **flags,
        )
    except subprocess.TimeoutExpired:
        raise ArduinoError(f"arduino-cli {args[0]} was not done after {timeout} s.") from None
    except OSError as e:
        raise ArduinoError(f"arduino-cli does not start: {e}") from None
    # Some failures answer on the error stream.
    said = r.stdout.strip() or r.stderr.strip() or "{}"
    try:
        return r.returncode, json.loads(said)
    except json.JSONDecodeError:
        raise ArduinoError(said[-1500:]) from None


def _platform(fqbn):
    return ":".join(fqbn.split(":")[:2])


def status(fqbn):
    """Whether sketches for a board can be built, and the serial ports with what is on them."""
    if not find():
        return {"found": False, "core": False, "ports": []}
    _, cores = _run("core", "list", timeout=60)
    have = {c.get("id") for c in cores.get("platforms") or [] if c.get("installed_version")}
    _, boards = _run("board", "list", timeout=60)
    ports = []
    for p in boards.get("detected_ports") or []:
        port, matches = p.get("port", {}), p.get("matching_boards") or []
        if port.get("protocol") != "serial":
            continue
        ports.append(
            {
                "address": port["address"],
                "board": matches[0].get("name", "") if matches else "",
                # An unknown board, such as most Nanos, may be the right one.
                "suits": not matches or any(same_board(m.get("fqbn", ""), fqbn) for m in matches),
            }
        )
    ports.sort(key=lambda p: not (p["suits"] and p["board"]))  # a recognized board first
    return {"found": True, "core": _platform(fqbn) in have, "ports": ports}


def same_board(a, b):
    return a.split(":")[:3] == b.split(":")[:3]


def install_core(fqbn):
    """Download the board's compiler and libraries from Arduino."""
    code, answer = _run("core", "update-index", timeout=300)
    if code == 0:
        code, answer = _run("core", "install", _platform(fqbn), timeout=1500)
    if code:
        raise ArduinoError(answer.get("error") or "The installation failed.")


def build(folder, fqbn):
    """Compile the sketch folder. Returns flash and static RAM in bytes, as the compiler counts."""
    out = Path(folder).parent / "build"
    code, answer = _run("compile", "-b", fqbn, "--build-path", out, folder, timeout=600)
    sections = (answer.get("builder_result") or {}).get("executable_sections_size") or []
    sizes = {s["name"]: s["size"] for s in sections}
    if code or not answer.get("success", True):
        reason = answer.get("compiler_err") or answer.get("error") or "The build failed."
        raise ArduinoError(reason[-3000:])
    return {"flash": sizes.get("text"), "ram": sizes.get("data")}


def upload(folder, fqbn, port):
    """Flash what ``build`` made. Refuses a port with another board on it."""
    there = next((p for p in status(fqbn)["ports"] if p["address"] == port), None)
    if not there:
        raise ArduinoError(f"There is no board at {port} now.")
    if not there["suits"]:
        raise ArduinoError(f"The board at {port} is an {there['board']}, not the one chosen here.")
    out = Path(folder).parent / "build"
    code, answer = _run("upload", "-b", fqbn, "-p", port, "--input-dir", out, folder, timeout=180)
    if code:
        said = answer.get("upload_result") or answer
        reason = "\n".join(filter(None, [answer.get("error"), said.get("stderr")]))
        raise ArduinoError(reason[-3000:] or "The upload failed.")
