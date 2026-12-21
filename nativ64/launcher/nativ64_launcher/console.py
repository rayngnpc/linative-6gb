"""The control folder of a running game, and the Lua console on it.

nativ64-run reads commands from `<NATIV64_BENCH_DIR>/ctl` (nativ64-run start_bench_control): a file
`<name>.req` holds one command, and the runner writes the answer to `<name>.done` as `ok <text>` or
`refused <reason>`. The text can have several lines. A benchmark run has the folder; a play run gets
it with `--play --script-console`.

`--lua LINE` sends `lua LINE` to the running game: the title runs the line in its script tick and
answers with the printed lines and the results. Only a runner built with the cargo feature
`scripting` has scripts."""

from __future__ import annotations

import os
import time
from pathlib import Path

from .runs import RunRecord

# The variable that gives nativ64-run its control folder.
CONTROL_VAR = "NATIV64_BENCH_DIR"
# The commands run in the title's script tick, which needs the cheat hook.
CHEATS_VAR = "NATIV64_CHEATS"
# The control folder of a play run with --script-console, in its run folder.
CONSOLE_DIR = "control"
# Seconds to wait for an answer: the runner waits 10 s for the title, then writes its answer.
TIMEOUT = 15.0
NOT_UP = "no game is running: start one with --play --script-console"
NO_FOLDER = "the running game has no control folder: start it with --play --script-console"
# The answer of a runner that is older than the script commands.
TOO_OLD = "this nativ64-run is older than the script commands: build a current one"


def console_variables(run_dir: str) -> dict[str, str]:
    """What a play run with --script-console adds: a control folder in its run folder, and the
    cheat hook, whose script tick runs the commands."""
    return {CONTROL_VAR: str(Path(run_dir) / CONSOLE_DIR), CHEATS_VAR: "1"}


def private_folder(ctl: Path) -> Path:
    """`ctl`, made if needed and readable and writable only by this user: a request can hold Lua."""
    ctl.mkdir(parents=True, exist_ok=True)
    ctl.chmod(0o700)
    return ctl


def send_command(ctl: Path, stem: str, text: str, timeout: float = TIMEOUT) -> tuple[bool, str]:
    """One command through the control folder `ctl`, written by rename so that the runner never
    reads half of it. (True, text) for ok; (False, reason) for a refusal or no answer. A request
    that the runner did not take within `timeout` is taken back, so it never runs late."""
    private_folder(ctl)
    part = ctl / f".{stem}.part"
    part.write_text(text + "\n", encoding="utf-8")
    part.rename(ctl / f"{stem}.req")
    done = ctl / f"{stem}.done"
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            word, _, said = done.read_text(encoding="utf-8").strip().partition(" ")
        except OSError:
            time.sleep(0.05)
            continue
        done.unlink(missing_ok=True)
        if word in ("ok", "refused"):
            return word == "ok", said
        # A runner older than the commands takes each request as a screenshot: remove the picture.
        (ctl.parent / "shots" / f"{stem}.png").unlink(missing_ok=True)
        return False, TOO_OLD
    try:
        (ctl / f"{stem}.req").unlink()
        return False, f"no answer within {timeout:g} s; the command did not run"
    except FileNotFoundError:
        return False, f"no answer within {timeout:g} s; the game took the command and may still run it"


def control_folder(rec: RunRecord) -> Path | None:
    """The `ctl` folder of the run `rec`, from the control variable in its run.env."""
    try:
        lines = (Path(rec.dir) / "run.env").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and key == CONTROL_VAR and value:
            return Path(value) / "ctl"
    return None


def send_text(core, kind: str, text: str, timeout: float = TIMEOUT) -> tuple[int, str]:
    """`text` to the running game: (0, the answer) or (1, the reason). `kind` names the answer file."""
    rec = core.current_run()
    if rec is None:
        return 1, NOT_UP
    ctl = control_folder(rec)
    if ctl is None:
        return 1, NO_FOLDER
    stem = f"{kind}-{os.getpid()}-{time.monotonic_ns()}"
    ok, said = send_command(ctl, stem, text, timeout)
    if ok:
        return 0, said
    if said.startswith('unknown command "'):
        return 1, TOO_OLD
    if said.startswith("no answer"):
        return 1, f"{said}: the game is loading, or its control folder is not read"
    return 1, said


def send_lua(core, line: str, timeout: float = TIMEOUT) -> tuple[int, str]:
    """`lua LINE` to the running game: (0, the answer) or (1, the reason)."""
    return send_text(core, "lua", f"lua {line}", timeout)
