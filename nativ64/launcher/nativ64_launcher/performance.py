"""Measure queue presentation intervals, keeping generated frames separate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import io
import json
import math
import os
from pathlib import Path
import stat
import statistics
import struct

HEADER = ("elapsed_us", "frame", "width", "height", "generated")
HISTORY = HEADER + ("dropped",)
SYSTEM = ("system_us", "cpu_us", "peak_rss_kib", "major_faults", "available_kib")
MANUAL = HEADER + ("acquire_ns", "present_ns", "dropped") + SYSTEM
MAX_BYTES = 4 << 20
MAX_ROWS = 32768
MAX_HISTORIES = 16
# vkx PresentCapture::RollingFile. A zero slot is expired, not a frame.
RING = struct.Struct("<QQIIII")
MAGIC = b"VKXRING1"


@dataclass(frozen=True)
class Report:
    native: int
    generated: int
    native_fps: float | None
    present_fps: float | None
    median_ms: float | None
    p99_ms: float | None
    hitches: int
    sizes: tuple[str, ...]
    seconds: float
    longest_ms: float | None
    history: bool
    dropped: int
    acquire_median_ms: float | None
    present_median_ms: float | None
    process_cpu_percent: float | None
    peak_rss_mib: float | None
    major_faults: int | None
    min_available_mib: float | None

    def text(self) -> str:
        def show(value):
            return f"{value:.2f}" if value is not None else "n/a"

        kind = "Rolling history" if self.history else "Manual recording"
        lines = [f"{kind}, {self.seconds:.2f} s between first and last present",
                 f"{self.native} rendered, {self.generated} generated",
                 f"Rendered FPS: {show(self.native_fps)}    Total presented FPS: {show(self.present_fps)}",
                 f"Rendered intervals: median {show(self.median_ms)} ms, p99 {show(self.p99_ms)} ms, "
                 f"longest {show(self.longest_ms)} ms",
                 f"Hitches: {self.hitches}    Output: {', '.join(self.sizes[:8])}"]
        if self.acquire_median_ms is not None or self.present_median_ms is not None:
            lines.append(f"Median host times: acquire {show(self.acquire_median_ms)} ms, "
                         f"present {show(self.present_median_ms)} ms")
        if self.peak_rss_mib is not None:
            lines.append(f"Process: peak RSS {self.peak_rss_mib:.0f} MiB since launch, "
                         f"CPU {show(self.process_cpu_percent)}% (100% per core)")
            if self.major_faults is not None:
                lines.append(f"Major page faults during sampling: {self.major_faults}")
            if self.min_available_mib is not None:
                lines.append(f"Lowest sampled available system memory: {self.min_available_mib:.0f} MiB")
        if self.dropped:
            lines.append(f"Missed {self.dropped} samples. FPS and hitch counts may be inaccurate.")
        return "\n".join(lines)


def _rows(data: bytes):
    if len(data) > MAX_BYTES:
        raise ValueError("Recording exceeds the 4 MiB limit.")
    rows = csv.reader(io.StringIO(data.decode("ascii")), strict=True)
    header = tuple(next(rows, ()))
    if header not in (HEADER, HISTORY, MANUAL):
        raise ValueError("Not a vkx performance recording.")
    frames, stats = [], []
    for row in rows:
        if len(frames) >= MAX_ROWS or len(row) != len(header):
            raise ValueError("Invalid presentation record.")
        if header == MANUAL and not any(row[-len(SYSTEM):]):
            row = row[:-len(SYSTEM)]
        if not all(v.isdigit() and len(v) <= 20 and int(v) < 2**64 for v in row):
            raise ValueError("Invalid presentation record.")
        values = dict(zip(header, map(int, row)))
        if (values["generated"] not in (0, 1) or not (0 < values["width"] <= 65536 and 0 < values["height"] <= 65536)
                or (frames and values["elapsed_us"] < frames[-1]["elapsed_us"])
                or (frames and values.get("dropped", 0) < frames[-1].get("dropped", 0))):
            raise ValueError("Invalid timing or dimensions.")
        if "system_us" in values:
            sample = {key: values.pop(key) for key in SYSTEM}
            if stats and any(sample[k] < stats[-1][k] for k in ("system_us", "cpu_us", "major_faults")):
                raise ValueError("Invalid system sample.")
            stats.append(sample)
        frames.append(values)
    if not frames:
        raise ValueError("No presents in this recording.")
    return header, frames, stats


def _report(header, frames, stats) -> Report:
    presented = [f["elapsed_us"] for f in frames]
    native = [f["elapsed_us"] for f in frames if not f["generated"]]
    sizes = dict.fromkeys(f'{f["width"]}x{f["height"]}' for f in frames)

    def rate(times):
        if len(times) < 2 or times[-1] == times[0]:
            return None
        return (len(times) - 1) * 1_000_000 / (times[-1] - times[0])

    def host_median(key):
        values = [f[key] for f in frames if f.get(key)]
        return statistics.median(values) / 1_000_000 if values else None

    gaps = sorted((b - a) / 1000 for a, b in zip(native, native[1:]))
    median = statistics.median(gaps) if gaps else None
    p99 = gaps[math.ceil(0.99 * len(gaps)) - 1] if len(gaps) >= 100 else None
    hitches = sum(t > max(median * 2, median + 8) for t in gaps) if gaps else 0
    cpu = faults = peak = available = None
    if stats:
        peak = max(s["peak_rss_kib"] for s in stats) / 1024
        available = min((s["available_kib"] / 1024 for s in stats if s["available_kib"]), default=None)
        elapsed = stats[-1]["system_us"] - stats[0]["system_us"]
        if elapsed > 0:
            cpu = (stats[-1]["cpu_us"] - stats[0]["cpu_us"]) * 100 / elapsed
            faults = stats[-1]["major_faults"] - stats[0]["major_faults"]
    return Report(len(native), len(presented) - len(native), rate(native), rate(presented),
                  median, p99, hitches, tuple(sizes), (presented[-1] - presented[0]) / 1_000_000,
                  gaps[-1] if gaps else None, header == HISTORY,
                  frames[-1].get("dropped", 0) - frames[0].get("dropped", 0),
                  host_median("acquire_ns"), host_median("present_ns"), cpu, peak, faults, available)


def analyze(data: bytes) -> Report:
    return _report(*_rows(data))


def export_json(data: bytes) -> bytes:
    header, frames, stats = _rows(data)
    report = _report(header, frames, stats)
    last = last_native = None
    for f in frames:
        now = f["elapsed_us"]
        f["present_interval_us"] = now - last if last is not None else None
        last = now
        if not f["generated"]:
            f["rendered_interval_us"] = now - last_native if last_native is not None else None
            last_native = now
    return json.dumps({"format": "vkx-performance-1", "basis": "successful queue presents, not scanout",
                       "summary": asdict(report), "system": stats, "frames": frames},
                      separators=(",", ":")).encode("ascii")


def _history_csv(raw: bytes) -> bytes:
    slots = memoryview(raw)[len(MAGIC):]
    if not raw.startswith(MAGIC) or len(slots) % RING.size or len(slots) > MAX_ROWS * RING.size:
        raise ValueError("Invalid rolling recording.")
    frames = [r for r in RING.iter_unpack(slots) if any(r)]
    if not frames:
        raise ValueError("No presents in this recording.")
    frames.sort(key=lambda f: (f[0], f[-1]))
    cutoff = frames[-1][0] - 60_000_000
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(HISTORY)
    writer.writerows(frame for frame in frames if frame[0] >= cutoff)
    return data.getvalue().encode("ascii")


def read(path: Path) -> tuple[Report, bytes]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Select a regular recording file.")
        raw = stream.read(MAX_BYTES + 1)
    if path.suffix == ".ring":
        raw = _history_csv(raw)
    try:
        return analyze(raw), raw
    except (csv.Error, UnicodeError) as error:
        raise ValueError("Invalid recording format.") from error
