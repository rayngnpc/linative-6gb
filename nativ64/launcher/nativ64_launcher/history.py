"""Summaries of past runs: frame rates, saves and exit codes from title.log, and what
differed from the defaults from run.env. Summaries are cached by log size and mtime."""

from __future__ import annotations

import calendar
import json
import os
import re
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

FRAME = re.compile(rb"(\d+(?:\.\d+)?) fps, (\d+(?:\.\d+)?) ms/frame")
DRAWS = re.compile(rb"(\d+) draws/frame")
STAMP = re.compile(rb"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z")
EXIT = re.compile(rb"^exit (-?\d+)\s*$")
SAVED = b"nativ64: XGameSave saved"
WORLD_DRAWS = 500  # a frame line with more draws than this is a world frame
CACHE_VERSION = 3
VKX_RATE = re.compile(rb"\bmetrics\.frames +(?:n=\d+ +)?fps=(\d{1,5}(?:\.\d{1,6})?)\s")
VKX_FG = re.compile(rb"\bwhat=fg_frames [^\n]*?rendered_fps=([0-9.]{1,12}) real=\d+ displayed_fps=([0-9.]{1,12}) "
                    rb"total=\d+ generated=([1-9]\d*)\b")
SIM_GPU = re.compile(rb"\bsim_to_gpu=(\d{1,6}(?:\.\d{1,6})?)ms\b")


def stats(values: list[float]) -> dict | None:
    if not values:
        return None
    out = {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values), "min": min(values), "max": max(values)}
    if len(values) >= 2:
        q = statistics.quantiles(values, n=4, method="inclusive")
        out["p25"], out["p75"] = q[0], q[2]
    else:
        out["p25"] = out["p75"] = values[0]
    return out


def frame_line(line: bytes) -> tuple[float, float, int | None] | None:
    """(fps, ms per frame, draws per frame) of a frame-rate line."""
    m = FRAME.search(line)
    if not m:
        return None
    d = DRAWS.search(line, m.end())
    return float(m.group(1)), float(m.group(2)), int(d.group(1)) if d else None


def stamp_seconds(raw: bytes) -> float | None:
    try:
        return float(calendar.timegm(time.strptime(raw.decode(), "%Y-%m-%dT%H:%M:%S")))
    except (ValueError, OverflowError):
        return None


def summarize(log: Path) -> dict:
    """Reads the whole log once. Front end: frame lines before the first world frame."""
    rates: list[float] = []
    rendered: list[float] = []
    displayed: list[float] = []
    simulation: list[float] = []
    front: list[float] = []
    world: list[float] = []
    saves = 0
    first = last = None
    last_fps = None
    tail = b""
    with open(log, "rb") as f:
        for line in f:
            if first is None:
                m = STAMP.match(line)
                if m:
                    first = m.group(1)
            if b"metrics.frames" in line and (m := VKX_RATE.search(line)):
                last_fps = float(m[1])
                rates.append(last_fps)
            elif b"what=fg_frames " in line and (m := VKX_FG.search(line)):
                try:
                    real, total = float(m[1]), float(m[2])
                except ValueError:
                    continue
                if 0 < real <= total:
                    rendered.append(real)
                    displayed.append(total)
            elif line.startswith(b"[frames]") and (m := SIM_GPU.search(line)):
                if (delay := float(m[1])) > 0:
                    simulation.append(delay)
            elif b" fps, " in line:
                fl = frame_line(line)
                if fl:
                    fps, _, draws = fl
                    last_fps = fps
                    if draws is not None and draws > WORLD_DRAWS:
                        world.append(fps)
                    elif not world:
                        front.append(fps)
            elif SAVED in line:
                saves += 1
            if line[:2] == b"20":
                last = line
            if line.strip():
                tail = line
    return {
        "front": stats(front),
        "world": stats(world),
        "saves": saves,
        "exit": int(m.group(1)) if (m := EXIT.match(tail)) else None,
        "first": stamp_seconds(first) if first else None,
        "last": stamp_seconds(m.group(1)) if last and (m := STAMP.match(last)) else None,
        "last_fps": last_fps,
        "vkx": stats(rates),
        "fg_real": stats(rendered),
        "fg_total": stats(displayed),
        "sim_gpu": stats(simulation),
    }


def parse_run_env(path: Path) -> list[str] | None:
    """What differed from the defaults; None when the folder has no run.env.

    Two formats: the launcher's (`# differs: ...` lines) and the removed play-run.sh's
    (`# extra: ARGS` and `# menu file PATH: K=V ... unset: -u K ...`)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    lines = text.splitlines()
    if lines and lines[0].startswith("# nativ64-launcher"):
        out = []
        for line in lines:
            if line.startswith("# differs: "):
                v = line[len("# differs: "):]
                if v != "(nothing)":
                    out.append(v)
        return out
    out: list[str] = []
    extra = None
    for line in lines:
        if line.startswith("# extra:"):
            extra = line[len("# extra:"):].split()
        elif line.startswith("# play-run.sh") and extra is None:
            extra = line[len("# play-run.sh"):].split()
        elif line.startswith("# menu file "):
            m = re.match(r"# menu file [^:]*:(.*)$", line)
            if not m:
                continue
            rest = m.group(1)
            set_part, _, unset_part = rest.partition(" unset:")
            if "(no settings)" not in set_part:
                out += [f"{w}    [settings file]" for w in set_part.split()]
            words = [w for w in unset_part.split() if w != "-u"]
            out += [f"-u {w}    [settings file]" for w in words]
    return (extra or []) + out


@dataclass
class Run:
    dir: Path
    start: float
    length: float | None
    running: bool
    exit: int | None
    differs: list[str] | None
    summary: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.dir.name


class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.data = data["runs"] if data.get("version") == CACHE_VERSION else {}
        except (FileNotFoundError, ValueError, KeyError, AttributeError):
            self.data = {}

    def summary(self, log: Path) -> dict:
        st = log.stat()
        key = str(log.parent)
        with self.lock:
            hit = self.data.get(key)
        if hit and hit["size"] == st.st_size and hit["mtime_ns"] == st.st_mtime_ns:
            return hit["summary"]
        s = summarize(log)
        with self.lock:
            self.data[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "summary": s}
        return s

    def save(self) -> None:
        with self.lock:
            text = json.dumps({"version": CACHE_VERSION, "runs": self.data})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.path)


def run_dirs(state: Path) -> list[Path]:
    try:
        dirs = [d for d in state.iterdir() if d.name.startswith(("nativ64-run-", "victory-world-")) and (d / "title.log").is_file()]
    except FileNotFoundError:
        return []
    return sorted(dirs, key=lambda d: (d / "title.log").stat().st_mtime, reverse=True)


def load_run(d: Path, cache: Cache, running: bool = False) -> Run:
    log = d / "title.log"
    s = cache.summary(log)
    env = d / "run.env"
    if env.is_file():
        start = env.stat().st_mtime
    elif s.get("first"):
        start = s["first"]
    else:
        start = d.stat().st_mtime
    end = time.time() if running else log.stat().st_mtime
    return Run(d, start, max(0.0, end - start), running, s.get("exit"), parse_run_env(env), s)


def load_all(state: Path, cache: Cache, running_dir: str | None = None,
             cancel: threading.Event | None = None, each=None) -> list[Run]:
    runs = []
    for d in run_dirs(state):
        if cancel and cancel.is_set():
            break
        try:
            r = load_run(d, cache, running=str(d) == running_dir)
        except OSError:
            continue
        runs.append(r)
        if each:
            each(r)
    cache.save()
    return runs


def fmt_length(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    return f"{s // 60}m {s % 60:02d}s"


def vkx_timing(summary: dict) -> str:
    """FG windows exclude skipped menu frames. These are not scanout measurements."""
    if summary.get("fg_real") and summary.get("fg_total"):
        text = (f"FG median {summary['fg_real']['median']:.1f} rendered fps, "
                f"{summary['fg_total']['median']:.1f} including generated frames")
    elif summary.get("vkx"):
        text = f"median {summary['vkx']['median']:.1f} rendered fps"
    else:
        return ""
    if summary.get("sim_gpu"):
        text += f"; simulation to GPU median {summary['sim_gpu']['median']:.1f} ms"
    return text


def one_line(r: Run) -> str:
    """The summary line shown when a run ends."""
    s = r.summary
    parts = [f"exit {r.exit}" if r.exit is not None else "no exit line", f"after {fmt_length(r.length)}"]
    w = s.get("world")
    if w:
        parts.append(f"world median {w['median']:.1f} fps (min {w['min']:.1f}, {w['n']} lines)")
    elif timing := vkx_timing(s):
        parts.append(timing)
    elif s.get("front"):
        parts.append(f"front end median {s['front']['median']:.1f} fps, never in the world")
    else:
        parts.append("no frame-rate lines")
    parts.append(f"{s.get('saves', 0)} save(s) written" if s.get("saves") else "no save")
    return "; ".join(parts)
