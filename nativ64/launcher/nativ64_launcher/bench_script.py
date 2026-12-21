"""`--bench --bench-script FILE`: a Lua script measures its own sections in the title.

After the benchmark's way into the game, the launcher starts the script through the control folder
(`script start`). The script places the player, sets the time and the weather, and measures sections
with bench.measure (lua/bench.lua). The title writes the script's events to `events.jsonl` in the
benchmark folder (nativ64-run start_bench_control): section begin and end, picture requests, notes
and the end of the script. `ScriptRun` reads these events, takes the pictures, and keeps the sections
for the report. A script that does not end within its limit is stopped.

The launcher hands numbers to the script as the table `bench.options`: it puts
`bench.options = {...} ` in front of the first line of the text, so that line numbers stay right."""

from __future__ import annotations

import json
import math
import re
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import scripts

# The benchmark of the game scene when --bench-script names no file.
DEFAULT = "default_benchmark.lua"
# A key of bench.options: a Lua name.
OPTION_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# The title writes a script's events here, in the benchmark folder.
EVENTS_FILE = "events.jsonl"
# The longest run of a script in seconds, when --bench-script-limit gives no other value.
SCRIPT_TIMEOUT = 600.0
# The longest limit in seconds. A longer one is a typing error.
LIMIT_MAX = 3600.0
# How often the launcher reads the events file.
EVENTS_POLL = 0.1
# How long the launcher waits for the end event of a script that it stopped.
STOP_WAIT = 3.0
# The words for the end reasons of the title, for the verdict.
END_REASONS = {"error": "a script error", "limit": "a limit of the engine", "stop": "a stop", "reload": "a reload",
               "replace": "another script", "player-change": "a change of the player or the world",
               "host-change": "a change of the script thread"}
# The values of bench.window_stats that the overall row of a script run has.
OVERALL_KEYS = ("fps_rendered", "low_1pct_fps", "low_01pct_fps", "frame_ms.p50", "frame_ms.p99", "hitches")


class ScriptFailed(RuntimeError):
    """A script run that cannot go on. The text is the reason."""


def check(file, limit: float) -> Path:
    """The script file of --bench-script (as given, else a shipped script). Raises ValueError
    with the reason for a missing file or a limit out of range."""
    if not 1 <= limit <= LIMIT_MAX:
        raise ValueError(f"the limit {limit:g} s is outside 1..{LIMIT_MAX:g}")
    try:
        return scripts.read_script(file)[0]
    except (scripts.ScriptError, OSError) as e:
        raise ValueError(str(e)) from None


def options_prefix(values: dict) -> str:
    """The text in front of the first script line that sets `bench.options`. Keys are Lua names and
    values are finite numbers. No values give no text. Raises ValueError for anything else."""
    parts = []
    for key, value in values.items():
        if not OPTION_NAME.match(key):
            raise ValueError(f"{key!r} is not a name for bench.options")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"bench.options.{key}: {value!r} is not a finite number")
        parts.append(f"{key} = {float(value)!r}")
    return f"bench.options = {{{', '.join(parts)}}} " if parts else ""


class EventReader:
    """Reads the events file: one JSON object per line, appended by the title. Each `read()` gives the
    complete lines that came since the last call. A half line waits for the next call. Every `t` is
    on the clock of `time.monotonic()`, so it compares with the frame times."""

    def __init__(self, path: Path):
        self.path, self.offset = Path(path), 0

    def read(self) -> list[dict]:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return []
        end = data.rfind(b"\n") + 1
        self.offset += end
        out = []
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                raise ScriptFailed(f"a line of the title's events file is not JSON: {line[:80]!r}") from None
            if not isinstance(ev, dict) or not isinstance(ev.get("t"), (int, float)):
                raise ScriptFailed(f"an event of the title has no time: {line[:80]!r}")
            out.append(ev)
        return out


@dataclass
class Section:
    name: str
    start: float  # monotonic
    end: float


class ScriptRun:
    """Runs one script in the title on its own thread. `command(text)` -> (ok, text) sends a command
    and waits for the answer; `events()` gives the new events; `shot(name)` takes a picture and
    returns when it is taken. `options` become `bench.options` (options_prefix). At the end
    `finished_at` is set, then `done` is true or `failed` has the reason."""

    def __init__(self, file, command, events, shot, limit: float = SCRIPT_TIMEOUT, clock=time.monotonic,
                 options: dict | None = None):
        self.file, self.command, self.events, self.shot = file, command, events, shot
        self.prefix = options_prefix(options or {})
        self.limit, self.clock = limit, clock
        self.stop_event = threading.Event()
        self.sections: list[Section] = []
        self.shots: list[str] = []
        self.notes: list[str] = []
        self.count = 0  # the events of this script
        self.ended: str | None = None  # the end reason of the title
        self.error: str | None = None  # the last error of the script status
        self.open: tuple[str, float] | None = None  # the section begun and not ended
        self.done = False
        self.failed: str | None = None
        self.finished_at: float | None = None

    def start(self) -> "ScriptRun":
        threading.Thread(target=self.run, name="bench-script", daemon=True).start()
        return self

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        failed = None
        try:
            self._run()
        except ScriptFailed as e:
            failed = str(e)
        except Exception as e:  # a broken run is a finding of the report, not a crash of the launcher
            failed = f"{type(e).__name__}: {e}"
        # The main loop reads `finished_at` once `done` or `failed` is set: set it first.
        self.finished_at = self.clock()
        self.failed = failed
        self.done = failed is None and not self.stop_event.is_set()

    def _run(self) -> None:
        try:
            _, name, text = scripts.read_script(self.file)
        except (scripts.ScriptError, OSError) as e:
            raise ScriptFailed(str(e)) from None
        started = self.clock()
        self.events()  # the lines before the start are not of this script
        ok, said = self.command(f"script start {name} alone\n{self.prefix}{text}")
        if not ok:
            raise ScriptFailed(f"script refused: {said}")
        deadline = started + self.limit
        try:
            while (reason := self._take(started)) is None:
                if self.stop_event.wait(EVENTS_POLL):
                    self._stop(started)
                    return
                if self.clock() > deadline:
                    self._stop(started)
                    raise ScriptFailed(f"the script {name} did not end within {self.limit:g} s: stopped "
                                       "(the limit is --bench-script-limit)")
        except ScriptFailed:
            if self.open is not None:
                self.notes.append(f"the section {self.open[0]!r} was open and is not in the report")
            if self.clock() <= deadline:  # a failure of the launcher's side: end the script
                self._stop(started)
            raise
        self.ended = reason
        if reason != "finished":
            self.error = self._last_error()
            raise ScriptFailed(f"the script {name} ended with {END_REASONS.get(reason, reason)}"
                               + (f": {self.error}" if self.error else ""))
        if self.open is not None:
            raise ScriptFailed(f"the script {name} ended inside the section {self.open[0]!r}")
        if not self.sections:
            raise ScriptFailed(f"the script {name} ended without a measured section: call bench.measure")

    def _take(self, started: float) -> str | None:
        """Takes the new events. Returns the end reason once the script ended, else None."""
        for ev in self.events():
            if ev["t"] < started:
                continue  # an event of an earlier script
            if ev.get("kind") == "script_end" and ev.get("file") != Path(self.file).name:
                continue  # the start replaced a running script, for example the freeroam camera
            kind, at = ev.get("kind"), ev["t"]
            self.count += 1
            if kind == "section_begin":
                if self.open:
                    raise ScriptFailed(f"the script began the section {ev.get('name')!r} inside {self.open[0]!r}")
                self.open = (ev.get("name"), at)
            elif kind == "section_end":
                if not self.open or self.open[0] != ev.get("name"):
                    raise ScriptFailed(f"the script ended the section {ev.get('name')!r}, which is not the open one")
                self.sections.append(Section(self.open[0], self.open[1], at))
                self.open = None
            elif kind == "shot":
                # bench.lua refuses a picture inside a section. This check reads the order from the events.
                if self.open:
                    raise ScriptFailed(f"the script asked for the picture {ev.get('name')!r} inside the section "
                                       f"{self.open[0]!r}: pictures and measured sections must not overlap")
                self.shot(ev["name"])
                self.shots.append(ev["name"])
            elif kind == "note":
                self.notes.append(ev.get("text", ""))
            elif kind == "dropped":
                raise ScriptFailed(f"the title lost {ev.get('count')} script events "
                                   "(the launcher read them too slowly)")
            elif kind == "script_end":
                return str(ev.get("reason"))
        return None

    def _stop(self, started: float) -> None:
        """Stops the script and waits a short time for its end event. A failure to stop is not an
        error of its own."""
        try:
            self.command("script stop")
        except Exception:  # the run goes on to its reason
            return
        end = self.clock() + STOP_WAIT
        while self.clock() < end:
            try:
                if self._take(started) is not None:
                    return
            except ScriptFailed:
                return
            time.sleep(EVENTS_POLL)

    def _last_error(self) -> str | None:
        try:
            _, said = self.command("script status")
        except Exception:
            return None
        # The first block is the script that started last. The others start with `file=` too.
        for line in re.split(r"\n(?=file=)", said)[0].splitlines():
            if line.startswith("last error:"):
                return line[len("last error:"):].strip()
        return None


def _get(stats: dict, key: str):
    for part in key.split("."):
        stats = stats.get(part) if isinstance(stats, dict) else None
    return stats if isinstance(stats, (int, float)) else None


def overall(sections: list[dict]) -> dict:
    """One row for the whole script, shaped as bench.window_stats: the mean over the sections, the
    hitches summed. The history and --bench-compare show it as the run's row."""
    out: dict = {}
    for key in OVERALL_KEYS:
        values = [v for s in sections if (v := _get(s.get("stats") or {}, key)) is not None]
        if values:
            *parents, last = key.split(".")
            row = out
            for part in parents:
                row = row.setdefault(part, {})
            row[last] = round(sum(values) if key == "hitches" else statistics.fmean(values), 3)
    return out
