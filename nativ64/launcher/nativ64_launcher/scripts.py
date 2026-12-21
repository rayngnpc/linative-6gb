"""Script files in the running game: start, reload, stop, status, log and watch.

The launcher reads the file and sends its content in the message of the control folder
(`script start NAME`, a new line, the content). The game never opens a path that a message
names. The launcher keeps the path of the last started file in the control folder, so that
`reload` needs no file name."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable

from . import console
from .paths import SHIPPED_SCRIPTS

# The scripts that ship with the launcher.
# The file in the control folder that holds the path of the last started script.
LAST_FILE = "script.path"
# Seconds between two looks at the file in watch mode.
WATCH_INTERVAL = 0.5
# The largest file that the game takes, in bytes (crates/nativ64-title remote.rs SCRIPT_LIMIT).
SIZE_LIMIT = 1024 * 1024


class ScriptError(Exception):
    """A problem of the file, found before anything goes to the game."""


def find_script(path) -> Path:
    """`path` as given; a bare file name that is not in the current folder names a shipped file."""
    p = Path(path)
    shipped = SHIPPED_SCRIPTS / p.name
    return shipped if not p.exists() and str(path) == p.name and shipped.is_file() else p


def read_script(path) -> tuple[Path, str, str]:
    """(the resolved path, the name for the game, the content). The name is the file name without white space."""
    p = find_script(path)
    if not p.is_file():
        raise ScriptError(f"script file not found: {path} (looked in the current folder and in {SHIPPED_SCRIPTS})")
    data = p.read_bytes()
    if len(data) > SIZE_LIMIT:
        raise ScriptError(f"{p} has {len(data)} bytes, more than the limit of {SIZE_LIMIT} bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ScriptError(f"{p} is not UTF-8 text: {e}") from None
    if not text.strip():
        raise ScriptError(f"{p} is empty")
    return p, re.sub(r"\s+", "_", p.name), text


def _last_file(core) -> Path | None:
    """The file in the control folder of the running game that holds the last started path."""
    rec = core.current_run()
    ctl = console.control_folder(rec) if rec else None
    return ctl.parent / LAST_FILE if ctl else None


def _remember(core, path: Path) -> None:
    last = _last_file(core)
    if last is not None:
        try:
            last.write_text(str(path.resolve()), encoding="utf-8")
        except OSError:
            pass


def _remembered(core) -> str | None:
    last = _last_file(core)
    try:
        return last.read_text(encoding="utf-8").strip() or None if last else None
    except OSError:
        return None


# A start value: KEY=VALUE, the key a Lua name, the value without white space (the game's
# `script start NAME KEY=VALUE ...`, hle/cheats/remote.rs).
START_ARG = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=\S+")


def _send_file(core, verb: str, path, args: list[str] | tuple = ()) -> tuple[int, str]:
    try:
        return _send(core, verb, *read_script(path), args)
    except (ScriptError, OSError) as e:
        return 1, str(e)


def _send(core, verb: str, p: Path, name: str, text: str, args: list[str] | tuple = ()) -> tuple[int, str]:
    head = " ".join([f"script {verb} {name}", *args])
    code, said = console.send_text(core, "script", f"{head}\n{text}")
    if code == 0:
        _remember(core, p)
    return code, said


def start(core, path, args: list[str] | tuple = ()) -> tuple[int, str]:
    """`script start`: (0, the answer) or (1, the reason). Other scripts continue; a running script of
    the same name is replaced, and the answer says so.
    `args` are KEY=VALUE start values, the script's table `args`."""
    return _send_file(core, "start", path, args)


def reload(core, path=None) -> tuple[int, str]:
    """`script reload` with the content of the file read now. Without a path: the last started file."""
    path = path or _remembered(core)
    if path is None:
        return 1, "no script was started by the launcher in this run: give a file"
    return _send_file(core, "reload", path)


def names(core, path) -> tuple[int, str]:
    """`script names`: the names of a name file become Lua functions. (0, the answer) or (1, the faults, one per line)."""
    try:
        _, name, text = read_script(path)
    except (ScriptError, OSError) as e:
        return 1, str(e)
    return console.send_text(core, "script", f"script names {name}\n{text}")


def stop(core, name: str = "") -> tuple[int, str]:
    """`script stop`: the script with the file name `name`, or every script."""
    file = re.sub(r"\s+", "_", Path(name).name)
    return console.send_text(core, "script", f"script stop {file}".rstrip())


def status(core) -> tuple[int, str]:
    """For each script: file, state (running, stopped or failed), threads, mean and highest cost per frame, last error."""
    return console.send_text(core, "script", "script status")


def log_since(core, after: int = 0) -> tuple[int, list[tuple[int, str]]]:
    """The `print` lines and errors of the scripts with a number above `after`: (0, [(number, text)]) or (1, [(0, reason)])."""
    code, said = console.send_text(core, "script", f"script log {after}")
    if code != 0:
        return 1, [(0, said)]
    lines = []
    for line in said.splitlines():
        number, _, text = line.partition(" ")
        if number.isdigit():
            lines.append((int(number), text))
    return 0, lines


def watch(core, path, out, err, interval: float = WATCH_INTERVAL,
          sleep: Callable[[float], None] = time.sleep, done: Callable[[], bool] = lambda: False) -> int:
    """Start the file, then reload it after each change of its content and print the log lines of
    the script. A change counts when two reads in a row agree: an editor can save in steps. Ends when `done()` is true or the game is gone. `sleep` and `done` let a test drive it."""
    def say(code: int, text: str) -> None:
        if text:
            print(text, file=out if code == 0 else err, flush=True)

    # Lines of earlier scripts stay unprinted.
    code, old = log_since(core, 0)
    seen = max((n for n, _ in old), default=0) if code == 0 else 0
    p, last = find_script(path), None
    try:
        p, name, last = read_script(path)
    except (ScriptError, OSError) as e:
        say(1, str(e))
    else:
        code, said = _send(core, "start", p, name, last)
        say(code, said)
        if code != 0 and core.current_run() is None:
            return 1
    earlier = last
    while not done():
        sleep(interval)
        if core.current_run() is None:
            print("the game ended: no more watching", file=out, flush=True)
            return 0
        try:
            _, name, now = read_script(p)
        except (ScriptError, OSError):
            now = None
        steady, earlier = now == earlier, now
        if steady and now is not None and now != last:
            last = now
            # A start, not a reload: the game can have no script of this file any more.
            code, said = _send(core, "start", p, name, now)
            say(code, f"{p.name} changed: {said}" if code == 0 else said)
        code, lines = log_since(core, seen)
        if code == 0:
            for number, text in lines:
                print(text, file=out, flush=True)
                seen = max(seen, number)
    return 0
