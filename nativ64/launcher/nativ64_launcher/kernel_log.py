"""The graphics driver's kernel messages around a run, for the log ZIP and the Play page.

A whole-desktop freeze leaves nothing in the run's own logs: the game stops writing and the
machine needs a reboot. The kernel's messages from that boot say what the driver did, so the
log ZIP carries them. They come from the systemd journal (`journalctl _TRANSPORT=kernel`),
between the run's start and a while after its log stopped, across boots, so a freeze that
ended in a reboot is covered when the journal is kept on disk. Only the graphics drivers'
lines and hung-task reports are kept. The journal's own host name is left out.

Reading other boots' kernel messages needs the `systemd-journal` or `adm` group on some
distributions. Without access the file says so and the rest of the ZIP is unchanged.

`driver_bug` finds a known bug of NVIDIA's 620 kernel modules: after "intermapRegisterDmaMapping:
Failed to insert new mapping node" (a mapping that fails while video memory is tight), the
driver's bookkeeping is wrong, and the freeing of that memory later, usually when the game
closes, crashes in the driver or loops while holding its lock, which freezes the desktop.
NVIDIA's open kernel modules have a fix under review (pull request 1542)."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

# How long after a run's log stopped its kernel messages still count: the freeze this looks for
# comes when the game closes, and a reboot follows minutes later.
AFTER_S = 15 * 60
# Before the run's start (its run.env): the run's first moments.
BEFORE_S = 60
TIMEOUT_S = 15
MAX_LINES = 2000

KEEP = re.compile(r"NVRM|nvidia|amdgpu|\[drm|drm:|i915|\bxe |radeon|nouveau|gpu|"
                  r"blocked for more than|hung_task|rmapiLockAcquire|btreeUnlink|intermap", re.I)
BUG = re.compile(r"intermapRegisterDmaMapping: Failed to insert new mapping node|"
                 r"btreeUnlink.*intermapDelDmaMapping|intermapDelDmaMapping.*btreeUnlink")

FREEZE_NOTE = ("The NVIDIA driver logged a known bug during your last run: \"Failed to insert new "
               "mapping node\". It can freeze the desktop when the game closes. See Known issues in the guide.")


@dataclass
class Lines:
    """The kept lines, oldest first, and a note when the journal could not be read."""
    lines: list[str]
    problem: str = ""

    def text(self) -> str:
        return "\n".join(self.lines)


def window(run: Path) -> tuple[float, float]:
    """(since, until) in Unix seconds for the run folder `run`."""
    env, log = run / "run.env", run / "title.log"
    try:
        start = env.stat().st_mtime if env.is_file() else run.stat().st_mtime
    except OSError:
        start = time.time()
    try:
        end = log.stat().st_mtime
    except OSError:
        end = start
    return start - BEFORE_S, max(end, start) + AFTER_S


def _message(entry: dict) -> str:
    msg = entry.get("MESSAGE", "")
    if isinstance(msg, list):  # not UTF-8: the journal gives the bytes
        msg = bytes(b for b in msg if isinstance(b, int) and 0 <= b < 256).decode("utf-8", "replace")
    return str(msg)


def parse(out: str) -> list[str]:
    """The kept lines of journalctl's JSON output: local time, a short boot id, the message."""
    kept: list[str] = []
    for raw in out.splitlines():
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        msg = _message(entry)
        if not KEEP.search(msg):
            continue
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(entry["__REALTIME_TIMESTAMP"]) / 1e6))
        except (KeyError, ValueError, OverflowError, OSError):
            stamp = "?"
        kept.append(f"{stamp} boot {str(entry.get('_BOOT_ID', '?'))[:8]} {msg}")
    return kept[-MAX_LINES:]


def read(since: float, until: float, run=subprocess.run) -> Lines:
    """The graphics driver's kernel lines between `since` and `until` (Unix seconds)."""
    cmd = ["journalctl", "_TRANSPORT=kernel", "--no-pager", "-q", "-o", "json",
           "--output-fields=MESSAGE,_BOOT_ID", "--since", f"@{int(since)}", "--until", f"@{int(until)}"]
    try:
        proc = run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except FileNotFoundError:
        return Lines([], "journalctl was not found: this system keeps no systemd journal.")
    except subprocess.TimeoutExpired:
        return Lines([], f"journalctl did not answer within {TIMEOUT_S} s.")
    except OSError as e:
        return Lines([], f"journalctl could not start: {e}")
    lines = parse(proc.stdout or "")
    err = (proc.stderr or "").strip()
    problem = ""
    if "insufficient permissions" in err.lower() or "no journal files were opened" in err.lower():
        problem = ("The journal could not be read in full: other boots' kernel messages need the "
                   "systemd-journal or adm group on this system.")
    elif proc.returncode and not lines:
        problem = f"journalctl ended with code {proc.returncode}: {err.splitlines()[-1] if err else 'no message'}"
    return Lines(lines, problem)


def for_run(run: Path, read_lines=None) -> Lines:
    since, until = window(run)
    return (read_lines or read)(since, until)


def report(run: Path, read_lines=None) -> str:
    """The file the log ZIP carries for `run`."""
    since, until = window(run)
    got = (read_lines or read)(since, until)
    fmt = "%Y-%m-%d %H:%M:%S"
    head = [
        "Graphics driver kernel messages around this run (journalctl _TRANSPORT=kernel),",
        f"from {time.strftime(fmt, time.localtime(since))} to {time.strftime(fmt, time.localtime(until))}.",
    ]
    if got.problem:
        head.append(got.problem)
    if driver_bug(got.lines):
        head.append("Found: the NVIDIA driver's \"Failed to insert new mapping node\" bug (open-gpu-kernel-modules "
                    "pull request 1542).")
    head.append(f"{len(got.lines)} lines." if got.lines else "No graphics driver lines in this time.")
    return "\n".join(head + [""] + got.lines) + "\n"


def driver_bug(lines: list[str]) -> bool:
    """Whether the lines hold the NVIDIA driver bug described above."""
    return any(BUG.search(line) for line in lines)
