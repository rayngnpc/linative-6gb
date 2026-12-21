"""`nativ64-launcher --bench`: a vkx benchmark any machine can run, for support and tuning.

One run of the title with the current settings, measured from outside:
- the machine (CPU, memory, cards, drivers, kernel, session) in system.json;
- every queue present from vkx's rolling performance history (the .ring file, read twice a second
  and merged, so the whole run is kept although the ring holds 60 s);
- GPU, CPU and title process counters once a second (telemetry.csv);
- screenshots of the shown frame, taken by the runner on request (NATIV64_BENCH_DIR, nativ64-run's
  start_bench_control), with a brightness check that names black or flat pictures;
- the run log's facts and problems (vkx events by id, fatal lines, the card and swapchain lines).

In the game a Lua script measures (bench_script.py): default_benchmark.lua after the way into the
game, or at once when the player starts a Shift+F7 recording (trigger "shift-f7": load a save,
stand where you want, press Shift+F7). The title screen has no world for a script: there the
launcher measures a window after a warm-up from the first present. The run is then stopped
and report.json, report.md and a zip are written under <state>/benchmarks. The zip has the
user's name masked as --zip-logs does, and no saves.

`--bench-compare A B ...` puts reports side by side (folders, zips or report.json files)."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from . import WINDOW_TITLE, autosetup, bench_script, console
from .paths import SHIPPED_SCRIPTS, mask_user, play_saves
from .performance import MAGIC, RING
from .ziplogs import masked

FORMAT = "nativ64-bench-2"
TRIGGERS = ("auto", "shift-f7")
# A vkx event line: "SEV +SECONDS.MICROS fFRAME THREAD EVENT-ID [n=N] key=value ..."
EVENT = re.compile(r"^([FEWI]) \+(\d+\.\d+) +f(\S*) +(\S+) +(\S+)(.*)$")
KV = re.compile(r'(\w+)=("(?:[^"\\]|\\.)*"|\S*)')
# Lines worth showing in the report although they are not events (a stop, a crash, a refusal).
FATAL = re.compile(r"device lost|VK_ERROR_DEVICE_LOST|panicked at|Segmentation fault|core dumped|"
                   r"^nativ64-run: (?!built without)|GPU hang|NVRM: Xid", re.I)
RECORDING = "vkx: recording frame times"
# nativ64-run's line when the cheat hook is in place (a script run turns it on).
CHEATS_LINE = "vkx: single-player cheats on the F10 settings menu's Cheats page"
# The launcher's output size (switches.toml "Resolution", read by vkx settings.rs).
RESOLUTION_VAR = "NATIV64_VKX_RESOLUTION"
# --bench-resolution: each side at least this, and at most 16384, the largest image side that
# Vulkan drivers of current cards allow.
SIDE_MIN, SIDE_MAX = 320, 16384


def parse_resolution(text: str) -> tuple[int, int]:
    """`WIDTHxHEIGHT` for --bench-resolution; ValueError with the reason."""
    size = autosetup.output_size(text or "")
    if not size:
        raise ValueError(f"{text!r} is not WIDTHxHEIGHT, for example 2560x1440")
    if not all(SIDE_MIN <= v <= SIDE_MAX for v in size):
        raise ValueError(f"{text!r}: each side must be {SIDE_MIN} to {SIDE_MAX}")
    return size


# ---------------------------------------------------------------------------------------------
# The machine

def _read(path, limit: int = 1 << 16) -> str:
    try:
        with open(path, "rb") as f:
            return f.read(limit).decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, errors="replace", timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def pci_cards(drm: Path = Path("/sys/class/drm")) -> list[dict]:
    """Display controllers by DRM card: PCI address, vendor/device ids, kernel driver, VRAM."""
    cards, seen = [], set()
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            address = dev.resolve().name
        except OSError:
            continue
        if address in seen or not _read(dev / "class").startswith("0x03"):
            continue
        seen.add(address)
        driver = os.path.basename(os.path.realpath(dev / "driver")) if (dev / "driver").exists() else ""
        entry = {"card": card.name, "pci": address, "vendor": _read(dev / "vendor"), "device": _read(dev / "device"),
                 "subsystem": f'{_read(dev / "subsystem_vendor")}:{_read(dev / "subsystem_device")}',
                 "driver": driver, "boot_vga": _read(dev / "boot_vga") == "1"}
        vram = _read(dev / "mem_info_vram_total")
        if vram.isdigit():
            entry["vram_mib"] = int(vram) >> 20
        link = _read(dev / "current_link_speed"), _read(dev / "current_link_width")
        if all(link):
            entry["pcie_link"] = f"{link[0]} x{link[1]}"
        bar = _resizable_bar(dev)
        if bar:
            entry["largest_bar_mib"] = bar
        cards.append(entry)
    return cards


def _resizable_bar(dev: Path) -> int:
    best = 0
    for line in _read(dev / "resource").splitlines()[:6]:
        try:
            start, end, _ = (int(x, 16) for x in line.split())
        except ValueError:
            continue
        if end > start:
            best = max(best, (end - start + 1) >> 20)
    return best


def system_info(env: dict | None = None) -> dict:
    """What the report needs to know about the machine. No host name, user name or serials."""
    env = os.environ if env is None else env
    cpu = {}
    for line in _read("/proc/cpuinfo", 1 << 20).splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "model name" and "model" not in cpu:
            cpu["model"] = value.strip()
        elif key == "flags" and "flags" not in cpu:
            flags = set(value.split())
            cpu["flags"] = [f for f in ("avx2", "avx512f", "sse4_2", "x2apic") if f in flags]
    cpu["logical"] = os.cpu_count()
    try:
        cpu["allowed"] = len(os.sched_getaffinity(0))
    except OSError:
        pass
    governors = {_read(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")}
    if governors:
        cpu["governors"] = sorted(governors)
    mem = {}
    for line in _read("/proc/meminfo").splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "SwapTotal"):
            mem[key.lower() + "_mib"] = int(value.split()[0]) >> 10
    release = {}
    for line in _read("/etc/os-release").splitlines():
        k, _, v = line.partition("=")
        if k in ("PRETTY_NAME", "ID", "VERSION_ID", "BUILD_ID"):
            release[k.lower()] = v.strip('"')
    info = {
        "cpu": cpu, "memory": mem, "os": release,
        "kernel": platform.release(),
        "session": {k: env.get(k, "") for k in ("XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP", "DESKTOP_SESSION")}
        | {"wayland": bool(env.get("WAYLAND_DISPLAY")), "x11": bool(env.get("DISPLAY"))},
        "cards": pci_cards(),
        "launcher": WINDOW_TITLE,
        "python": platform.python_version(),
    }
    nvidia = _read("/proc/driver/nvidia/version").splitlines()
    if nvidia:
        info["nvidia_kernel_module"] = nvidia[0]
        smi = _run(["nvidia-smi", "--query-gpu=index,pci.bus_id,name,driver_version,memory.total,power.limit,"
                    "clocks.max.gr,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"])
        info["nvidia_smi"] = [dict(zip(("index", "pci", "name", "driver", "memory_total", "power_limit",
                                        "max_graphics_clock", "max_memory_clock", "pcie_gen_max",
                                        "pcie_width_max"), (c.strip() for c in row)))
                              for row in csv.reader(io.StringIO(smi)) if row]
    summary = _run(["vulkaninfo", "--summary"], timeout=15)
    if summary:
        info["vulkan"] = _vulkan_summary(summary)
    return info


def _vulkan_summary(text: str) -> dict:
    out = {"devices": []}
    m = re.search(r"Vulkan Instance Version: *(\S+)", text)
    if m:
        out["instance"] = m.group(1)
    for block in re.split(r"\nGPU\d+:\n", text)[1:]:
        dev = {}
        for key in ("apiVersion", "driverVersion", "deviceType", "deviceName", "driverName", "driverInfo"):
            m = re.search(rf"^\s*{key}\s*=\s*(.+)$", block, re.M)
            if m:
                dev[key] = m.group(1).strip()
        if dev:
            out["devices"].append(dev)
    return out


# ---------------------------------------------------------------------------------------------
# Counters once a second

NV_FIELDS = ("index", "utilization.gpu", "utilization.memory", "clocks.gr", "clocks.mem", "memory.used",
             "temperature.gpu", "power.draw", "pstate", "clocks_event_reasons.active")


class Telemetry:
    """GPU (nvidia-smi, amdgpu sysfs), CPU and title process counters, one row a second."""

    def __init__(self, cards: list[dict]):
        self.rows: list[dict] = []
        self.pid: int | None = None
        self.t0 = time.monotonic()
        self._stop = threading.Event()
        self._amd = [Path("/sys/bus/pci/devices") / c["pci"] for c in cards if c["vendor"] == "0x1002"]
        self._nv = any(c["vendor"] == "0x10de" and c["driver"] == "nvidia" for c in cards)
        self._nv_fields = NV_FIELDS
        self._cpu_prev = self._proc_prev = None
        self._thread = threading.Thread(target=self._loop, name="bench-telemetry", daemon=True)

    def start(self):
        if self._nv and not _run(["nvidia-smi", f"--query-gpu={','.join(self._nv_fields)}", "--format=csv,noheader"]):
            self._nv_fields = NV_FIELDS[:-1]  # drivers before the throttle -> event rename
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=15)

    def _loop(self):
        while not self._stop.wait(max(0.0, 1.0 - (time.monotonic() - self.t0) % 1.0)):
            try:
                self.rows.append(self.sample())
            except Exception as e:  # a counter that cannot be read must not end the benchmark
                self.rows.append({"t": round(time.monotonic() - self.t0, 3), "error": str(e)})

    def sample(self) -> dict:
        row: dict = {"t": round(time.monotonic() - self.t0, 3)}
        row.update(self._cpu())
        if self.pid:
            row.update(self._process(self.pid))
        if self._nv:
            out = _run(["nvidia-smi", f"--query-gpu={','.join(self._nv_fields)}", "--format=csv,noheader,nounits"],
                       timeout=5)
            for line in out.splitlines():
                values = [v.strip() for v in line.split(",")]
                names = ("util_pct", "mem_util_pct", "gr_mhz", "mem_mhz", "vram_used_mib", "temp_c", "power_w",
                         "pstate", "clock_reasons")
                tag = f"nv{values[0]}_"
                for name, value in zip(names, values[1:]):
                    row[tag + name] = _number(value)
        for i, dev in enumerate(self._amd):
            tag = f"amd{i}_"
            row[tag + "util_pct"] = _number(_read(dev / "gpu_busy_percent"))
            used = _read(dev / "mem_info_vram_used")
            if used.isdigit():
                row[tag + "vram_used_mib"] = int(used) >> 20
            for line in _read(dev / "pp_dpm_sclk").splitlines():
                if line.endswith("*"):
                    row[tag + "gr_mhz"] = _number(line.split()[1].rstrip("Mhz"))
            for hw in dev.glob("hwmon/hwmon*"):
                for name, file, scale in (("temp_c", "temp1_input", 1000), ("junction_c", "temp2_input", 1000),
                                          ("power_w", "power1_average", 1e6), ("power_w", "power1_input", 1e6)):
                    value = _read(hw / file)
                    if value.lstrip("-").isdigit() and tag + name not in row:
                        row[tag + name] = round(int(value) / scale, 1)
        return row

    def _cpu(self) -> dict:
        first = _read("/proc/stat").splitlines()[0].split()
        values = list(map(int, first[1:]))
        idle, total = values[3] + values[4], sum(values[:8])
        out = {}
        if self._cpu_prev:
            d_total, d_idle = total - self._cpu_prev[1], idle - self._cpu_prev[0]
            if d_total > 0:
                out["cpu_busy_pct"] = round(100 * (d_total - d_idle) / d_total, 1)
        self._cpu_prev = (idle, total)
        freqs = [int(v) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")
                 if (v := _read(p)).isdigit()]
        if freqs:
            out["cpu_mhz_avg"] = round(sum(freqs) / len(freqs) / 1000)
            out["cpu_mhz_max"] = round(max(freqs) / 1000)
        for line in _read("/proc/meminfo").splitlines():
            if line.startswith("MemAvailable:"):
                out["mem_available_mib"] = int(line.split()[1]) >> 10
        return out

    def _process(self, pid: int) -> dict:
        stat = _read(f"/proc/{pid}/stat")
        if not stat:
            return {}
        fields = stat[stat.rfind(")") + 2:].split()
        ticks = int(fields[11]) + int(fields[12])
        now = time.monotonic()
        out = {}
        if self._proc_prev and self._proc_prev[0] == pid:
            dt = now - self._proc_prev[2]
            if dt > 0:
                out["title_cpu_pct"] = round(100 * (ticks - self._proc_prev[1]) / os.sysconf("SC_CLK_TCK") / dt, 1)
        self._proc_prev = (pid, ticks, now)
        out["title_threads"] = int(fields[17])
        for line in _read(f"/proc/{pid}/status").splitlines():
            if line.startswith("VmRSS:"):
                out["title_rss_mib"] = int(line.split()[1]) >> 10
        return out


def _number(value: str):
    try:
        return float(value) if "." in value else int(value, 0)
    except ValueError:
        return value or None


# ---------------------------------------------------------------------------------------------
# Presents: vkx's rolling history, merged across reads

def performance_dir(env: dict | None = None) -> Path:
    """Where vkx writes performance recordings (vkx_gfx.cpp: XDG_STATE_HOME, else ~/.local/state)."""
    env = os.environ if env is None else env
    state = env.get("XDG_STATE_HOME", "")
    base = Path(state) if state.startswith("/") else Path(env.get("HOME", os.path.expanduser("~"))) / ".local/state"
    return base / "nativ64-launcher/performance"


class Presents:
    """Every present of the run's .ring, kept across the ring's 60 s turnover. `origin` maps the
    ring's clock (microseconds since vkx started its history) to time.monotonic(): each read bounds
    it from above (the newest present is not later than now); the lowest bound is kept."""

    def __init__(self, folder: Path, pid_hint=lambda: None, after: float = 0.0):
        self.folder, self.pid_hint, self.after = folder, pid_hint, after
        self.path: Path | None = None
        self.frames: dict[tuple[int, int], tuple] = {}
        self.origin: float | None = None
        self.first_seen: float | None = None  # monotonic time the first present was read

    def locate(self) -> Path | None:
        if self.path:
            return self.path
        pid = self.pid_hint()
        try:
            rings = [p for p in self.folder.glob("vkx-*.ring") if p.stat().st_mtime >= self.after - 2]
        except OSError:
            return None
        if pid:
            mine = [p for p in rings if p.stem.endswith(f"-{pid}")]
            rings = mine or rings
        if rings:
            self.path = max(rings, key=lambda p: p.stat().st_mtime)
        return self.path

    def read(self) -> int:
        """Merges the ring's current presents; the number of new ones."""
        path = self.locate()
        if not path:
            return 0
        now = time.monotonic()
        try:
            raw = path.read_bytes()
        except OSError:
            return 0
        if not raw.startswith(MAGIC):
            return 0
        body = memoryview(raw)[len(MAGIC):]
        body = body[:len(body) - len(body) % RING.size]
        before = len(self.frames)
        newest = 0
        for r in RING.iter_unpack(body):
            if any(r):
                self.frames[(r[0], r[1])] = r
                newest = max(newest, r[0])
        if newest:
            bound = now - newest / 1e6
            self.origin = bound if self.origin is None else min(self.origin, bound)
            if self.first_seen is None:
                self.first_seen = now
        return len(self.frames) - before

    def ordered(self) -> list[tuple]:
        return sorted(self.frames.values())

    def at(self, elapsed_us: int) -> float | None:
        return None if self.origin is None else self.origin + elapsed_us / 1e6

    def newest_monotonic(self) -> float | None:
        if not self.frames or self.origin is None:
            return None
        return self.origin + max(k[0] for k in self.frames) / 1e6


def bench_variables(folder: Path) -> dict[str, str]:
    """What every benchmark run adds to the settings: its folder (screenshots, rings), vkx's performance history,
    and the performance overlay at Full, so what is on screen during a benchmark always says the frame rate, the
    card, the build and the mode."""
    return {"NATIV64_BENCH_DIR": str(folder), "NATIV64_VKX_PERFORMANCE_HISTORY": "on", "NATIV64_VKX_HUD": "full"}


def window_stats(frames: list[tuple], start_us: int, end_us: int, shots_us: list[int] = ()) -> dict:
    """Frame time statistics of the presents in [start_us, end_us). Rendered frames (not
    generated) give the frame times; presented counts generated ones too."""
    inside = [f for f in frames if start_us <= f[0] < end_us]
    native = [f[0] for f in inside if not f[4]]
    out = {"presents": len(inside), "rendered": len(native), "generated": len(inside) - len(native),
           "seconds": round((end_us - start_us) / 1e6, 3),
           "sizes": sorted({f"{f[2]}x{f[3]}" for f in inside})}
    if len(native) < 3:
        return out
    gaps = [(b - a) / 1000 for a, b in zip(native, native[1:])]
    ordered = sorted(gaps)

    def pct(p):
        return round(ordered[min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))], 3)

    span = (native[-1] - native[0]) / 1e6
    median = statistics.median(gaps)
    hitch = max(median * 2, median + 8)
    hitch_ends = [b for a, b in zip(native, native[1:]) if (b - a) / 1000 > hitch]
    worst = ordered[-max(1, len(ordered) // 100):]
    worst01 = ordered[-max(1, len(ordered) // 1000):]
    out.update({
        "fps_rendered": round((len(native) - 1) / span, 2) if span > 0 else None,
        "fps_presented": round((len(inside) - 1) / ((inside[-1][0] - inside[0][0]) / 1e6), 2)
        if inside[-1][0] > inside[0][0] else None,
        "frame_ms": {"mean": round(statistics.fmean(gaps), 3), "p50": pct(.5), "p90": pct(.9), "p95": pct(.95),
                     "p99": pct(.99), "p999": pct(.999), "max": round(ordered[-1], 3),
                     "stdev": round(statistics.pstdev(gaps), 3)},
        # The mean frame time of the slowest 1% (0.1%) of frames, as a rate.
        "low_1pct_fps": round(1000 / statistics.fmean(worst), 2),
        "low_01pct_fps": round(1000 / statistics.fmean(worst01), 2),
        "hitch_threshold_ms": round(hitch, 3),
        "hitches": len(hitch_ends),
        "hitches_over_50ms": sum(g > 50 for g in gaps),
        "hitches_over_100ms": sum(g > 100 for g in gaps),
        "hitches_near_screenshots": sum(any(abs(e - s) <= 500_000 for s in shots_us) for e in hitch_ends),
        "dropped_samples": (inside[-1][5] - inside[0][5]) if len(inside[0]) > 5 else 0,
    })
    return out


def per_second(frames: list[tuple]) -> list[dict]:
    """Rendered and presented frames in each whole second of the ring's clock."""
    bins: dict[int, list[int]] = {}
    for f in frames:
        b = bins.setdefault(f[0] // 1_000_000, [0, 0])
        b[0] += not f[4]
        b[1] += 1
    return [{"s": s, "rendered": r, "presented": p} for s, (r, p) in sorted(bins.items())]


# ---------------------------------------------------------------------------------------------
# Screenshots

def png_pixels(path: Path, grid: tuple[int, int] = (64, 36)) -> list[tuple[int, int, int]]:
    """A grid of sample pixels (RGB) of a PNG. Qt if it is there, else a small decoder for 8-bit
    RGB/RGBA PNGs (what SDL_SavePNG writes)."""
    try:
        from PySide6.QtGui import QImage
        img = QImage(str(path))
        if img.isNull():
            raise ValueError("unreadable PNG")
        w, h = img.width(), img.height()
        return [(c.red(), c.green(), c.blue())
                for y in range(grid[1]) for x in range(grid[0])
                for c in [img.pixelColor(int((x + .5) * w / grid[0]), int((y + .5) * h / grid[1]))]]
    except ImportError:
        pass
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, ihdr = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            idat.append(chunk)
        pos += 12 + n
    if not ihdr or ihdr[2] != 8 or ihdr[3] not in (2, 6) or ihdr[6]:
        raise ValueError("only 8-bit RGB/RGBA non-interlaced PNGs are read without Qt")
    w, h, bpp = ihdr[0], ihdr[1], 3 if ihdr[3] == 2 else 4
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    rows = {int((y + .5) * h / grid[1]) for y in range(grid[1])}
    prev = bytearray(stride)
    out_rows = {}
    for y in range(h):
        kind, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if kind == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif kind == 2:
            line = bytearray((a + b) & 255 for a, b in zip(line, prev))
        elif kind == 3:
            for i in range(stride):
                line[i] = (line[i] + ((line[i - bpp] if i >= bpp else 0) + prev[i]) // 2) & 255
        elif kind == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b, c = prev[i], prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        if y in rows:
            out_rows[y] = bytes(line)
        prev = line
    pixels = []
    for y in range(grid[1]):
        line = out_rows[int((y + .5) * h / grid[1])]
        for x in range(grid[0]):
            i = int((x + .5) * w / grid[0]) * bpp
            pixels.append((line[i], line[i + 1], line[i + 2]))
    return pixels


def shot_stats(path: Path) -> dict:
    """Brightness of a screenshot on a 64x36 grid and a verdict: black, dark, flat or ok."""
    try:
        px = png_pixels(path)
    except (OSError, ValueError, zlib.error, struct.error) as e:
        return {"verdict": "unreadable", "why": str(e)}
    luma = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in px]
    mean, spread = statistics.fmean(luma), statistics.pstdev(luma)
    dark = sum(v < 10 for v in luma) / len(luma)
    verdict = ("black" if max(luma) < 10 else "dark" if dark > 0.9 else "flat" if spread < 2 else "ok")
    return {"verdict": verdict, "mean_luma": round(mean, 1), "luma_stdev": round(spread, 1),
            "dark_fraction": round(dark, 3), "bytes": path.stat().st_size}


# ---------------------------------------------------------------------------------------------
# The run log

@dataclass
class LogFacts:
    lines: int = 0
    events: dict = field(default_factory=dict)  # "E gpu.foo" -> count (n= when larger)
    first_problems: list = field(default_factory=list)
    fatal: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    fps_series: list = field(default_factory=list)
    black: list = field(default_factory=list)
    recording_started: bool = False
    fatal_event: bool = False
    window_failed: bool = False  # vkx fell back to offscreen: nothing is presented
    first_metrics: float | None = None  # monotonic time the first metrics.frames line was read
    exit: str | None = None


class LogReader:
    """Reads title.log as it grows; keeps the facts a report needs."""

    def __init__(self, path: Path):
        self.path, self.offset, self.rest, self.facts = path, 0, b"", LogFacts()
        self.recent: list[str] = []  # the newest lines, for the scripted path's log steps

    def poll(self) -> None:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return
        self.offset += len(data)
        data = self.rest + data
        *lines, self.rest = data.split(b"\n")
        for raw in lines:
            self.line(raw.decode("utf-8", "replace"))

    def line(self, text: str) -> None:
        f = self.facts
        f.lines += 1
        self.recent.append(text)
        if len(self.recent) > 8000:
            del self.recent[:4000]
        m = EVENT.match(text)
        if m:
            sev, secs, frame, _thread, ident, rest = m.groups()
            kv = dict((k, v.strip('"')) for k, v in KV.findall(rest))
            key = f"{sev} {ident}"
            n = int(kv["n"]) if kv.get("n", "").isdigit() else 1
            f.events[key] = max(f.events.get(key, 0) + 1, n)
            if sev in "FE" and len(f.first_problems) < 40:
                f.first_problems.append(text[:400])
            if sev == "F":
                f.fatal.append(text[:400])
                f.fatal_event = True
            if ident == "gpu.init_failed" and kv.get("type") == "window":
                f.window_failed = True
            if ident == "metrics.frames":
                if f.first_metrics is None:
                    f.first_metrics = time.monotonic()
                f.fps_series.append({"t": float(secs), "fps": _number(kv.get("fps", "")),
                                     "cpu_ms": _number(kv.get("cpu_ms", "")), "gpu_ms": _number(kv.get("gpu_ms", ""))})
            elif ident == "gpu.device" and "name" in kv:
                f.facts["gpu"] = {k: kv.get(k) for k in ("name", "vendor", "device", "driver", "api", "vram_mib",
                                                         "bar_mib")}
            elif ident == "gpu.device" and kv.get("type") == "wsi_path":
                f.facts["wsi_path"] = kv.get("path")
            elif ident == "gpu.swapchain":
                f.facts["swapchain"] = {k: kv.get(k) for k in ("extent", "format", "colour_space", "mode", "images")}
            elif ident == "gfx.window_state" and kv.get("what") == "screen":
                f.facts["screen"] = {k: kv.get(k) for k in ("screen", "mode", "hdr")}
            elif ident == "cpu.workers":
                f.facts["cpu_workers"] = kv
            elif ident == "gpu.present_picture":
                if kv.get("became") == "black":
                    f.black.append(float(secs))
                if "lit" in kv:  # vkx's own sample of the shown picture (lit cells of 64)
                    pic = f.facts.setdefault("picture", {"samples": 0, "lit_samples": 0})
                    pic["samples"] += 1
                    pic["lit_samples"] += not kv["lit"].startswith("0/")
                    pic["last"] = {k: kv.get(k) for k in ("lit", "max", "mean", "size") if k in kv}
            return
        if text.startswith("nativ64: renderer "):
            f.facts["renderer"] = text[len("nativ64: renderer "):]
        elif text.startswith("vkx: [translator] provider registered:"):
            f.facts["translator"] = text.split(":", 2)[2].strip()
        elif text.startswith("nativ64-vkx: DLSS"):
            f.facts["dlss"] = text.split(": ", 1)[1]
        elif text.startswith("nativ64-vkx: pipeline cache") or text.startswith("nativ64-vkx: no pipeline cache"):
            f.facts["pipeline_cache"] = text.split(": ", 1)[1]
        elif text.startswith("nativ64: cpu model="):
            f.facts["cpu_line"] = text[len("nativ64: "):]
        elif text.startswith(RECORDING):
            f.recording_started = True
        elif text.startswith(CHEATS_LINE):
            f.facts["cheats"] = True
        elif text.startswith("exit "):
            f.exit = text[5:].strip()
        if FATAL.search(text) and len(f.fatal) < 40:
            f.fatal.append(text[:400])


# ---------------------------------------------------------------------------------------------
# Scripted play: a copy of the saves, the input socket, and the way into the game

def save_copy(base: Path, dest: Path) -> list[str]:
    """Copies the title folders of the save base `base` (each `<stem>.gamesave` and its `<stem>`
    write folder) into `dest`; every other entry but backups and photos is linked, so the run
    finds the rest where it was. Real saves are never written by the run. The names copied."""
    dest.mkdir(parents=True)
    copied = []
    entries = sorted(base.iterdir()) if base.is_dir() else []
    titles = {e.name[:-len(".gamesave")] for e in entries if e.name.endswith(".gamesave") and e.is_dir()}
    for e in entries:
        if e.name in titles or e.name[:-len(".gamesave")] in titles and e.name.endswith(".gamesave"):
            shutil.copytree(e, dest / e.name, symlinks=True)
            copied.append(e.name)
        elif e.name != "backups" and not e.name.endswith(".photos"):
            (dest / e.name).symlink_to(e)
    return copied


def has_game_save(base: Path) -> bool:
    """A save of play (not only settings) in any `.gamesave` folder of `base`. A machine with one
    has been through the title's first start, Terms included, by the player's own hand."""
    for folder in base.glob("*.gamesave"):
        for f in folder.rglob("*.sav"):
            if "settings" not in f.name.lower() and f.is_file():
                return True
    return False


# nativ64 gameinput.rs button bits (the GDK gamepad layout)
BUTTONS = {"MENU": 0x1, "VIEW": 0x2, "A": 0x4, "B": 0x8, "X": 0x10, "Y": 0x20, "UP": 0x40, "DOWN": 0x80,
           "LEFT": 0x100, "RIGHT": 0x200, "LB": 0x400, "RB": 0x800}


class InputDriver:
    """The run's NATIV64_INPUT_SOCKET: a Unix socket the title's gamepad connects to at its first
    GameInputCreate. One byte per button change; 0x40 + axis and a signed byte hold a stick."""

    def __init__(self, path: Path):
        self.path = path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(1)
        self.server.settimeout(0.5)
        self.conn: socket.socket | None = None
        self.log: list[tuple[float, str]] = []
        self._stop = threading.Event()
        threading.Thread(target=self._accept, name="bench-input", daemon=True).start()

    def _accept(self):
        while not self._stop.is_set() and self.conn is None:
            try:
                self.conn, _ = self.server.accept()
            except (socket.timeout, OSError):
                continue

    def _send(self, data: bytes, what: str) -> bool:
        if self.conn is None:
            return False
        try:
            self.conn.sendall(data)
        except OSError:
            return False
        self.log.append((time.monotonic(), what))
        return True

    def press(self, name: str, hold: float = 0.25) -> bool:
        bits = [i for i in range(32) if BUTTONS[name] >> i & 1]
        if not self._send(bytes(0x80 + i for i in bits), f"press {name}"):
            return False
        time.sleep(hold)
        return self._send(bytes(bits), f"release {name}")

    def close(self):
        self._stop.set()
        for s in (self.conn, self.server):
            try:
                if s:
                    s.close()
            except OSError:
                pass
        try:
            self.path.unlink()
        except OSError:
            pass


# The way from the first frame into play on a machine that has a save: wait for a lit picture,
# press A through the account picker and the title screen, then the start menu's first entry
# (continue the latest save), and wait for play. Steps, comma separated:
#   lit[:T]          wait (up to T s) until a screenshot is not black, dark or flat
#   wait:S           wait S seconds
#   press:NAME[:H]   press a button (A B X Y MENU VIEW UP DOWN LEFT RIGHT LB RB), held H s
#   log:REGEX[:T]    wait (up to T s) for a log line matching REGEX
#   steady:S[:T]     wait (up to T s) until frames ran S s with no gap of 5 s or more (a load ends in one)
#   watch:S[:E]      wait S seconds, a screenshot every E s (10)
#   control[:T]      wait (up to T s) until the title says, CONTROL_HOLD s without a break, that the local
#                    player plays and no player switch runs
# Each press is preceded by a screenshot (nav-NN.png) so the report shows what was pressed on.
DEFAULT_NAV = "lit:300,wait:5,press:A,wait:10,lit:120,press:A,control:900"
# The Lua line of control: IS_PLAYER_PLAYING of the local player (its argument 0, read in the title's code) and not
# IS_PLAYER_SWITCH_IN_PROGRESS. Before the world exists the runtime refuses the line at once and calls nothing.
CONTROL_LINE = "lua return native(0x93551a734004ca67, false) and not native(0xad6886e212df34e0)"
# The title can say "playing" for a moment while the load still fades in: control holds this long without a break.
CONTROL_HOLD = 3.0
# Time between two questions, and the longest wait for one answer (the answer comes at the next script tick).
CONTROL_POLL = 0.5
CONTROL_ASK = 2.0
# A pause in the frames this long is a load (or a stall), not a slow frame: steady starts again after it.
STEADY_GAP = 5.0


@dataclass
class NavStep:
    kind: str
    arg: str = ""
    limit: float = 0.0


def parse_nav(text: str) -> list[NavStep]:
    steps = []
    for raw in (p.strip() for p in text.split(",")):
        if not raw:
            continue
        kind, _, rest = raw.partition(":")
        kind = kind.lower()
        if kind == "lit":
            steps.append(NavStep("lit", limit=float(rest or 120)))
        elif kind == "wait":
            steps.append(NavStep("wait", limit=float(rest)))
        elif kind == "press":
            name, _, hold = rest.partition(":")
            if name.upper() not in BUTTONS:
                raise ValueError(f"unknown button {name!r} in {raw!r}")
            steps.append(NavStep("press", name.upper(), float(hold or 0.25)))
        elif kind in ("steady", "watch"):
            first, _, second = rest.partition(":")
            steps.append(NavStep(kind, second, float(first)))
            float(second or 0)
        elif kind == "control":
            steps.append(NavStep("control", limit=float(rest or 600)))
        elif kind == "log":
            pattern, _, limit = rest.rpartition(":") if re.search(r":\d+(\.\d+)?$", rest) else (rest, "", "")
            re.compile(pattern)
            steps.append(NavStep("log", pattern, float(limit or 120)))
        else:
            raise ValueError(f"unknown step {raw!r}")
    return steps


def wait_for_control(ask, limit: float, wait, clock=time.monotonic) -> str:
    """Asks `ask()` (ok, answer) until the answer is "true" for CONTROL_HOLD s without a break, up to `limit` s;
    `wait(s)` sleeps and is true to stop. "" when control holds, else the reason."""
    started, since, last = clock(), None, ""
    while True:
        ok, said = ask()
        last, now = said.strip(), clock()
        if ok and last == "true":
            since = now if since is None else since
            if now - since >= CONTROL_HOLD:
                return ""
        else:
            since = None
        if now - started > limit:
            return f"the player was not in play for {CONTROL_HOLD:g} s without a break within {limit:.0f} s " \
                   f"(last answer: {last or 'none'})"
        if wait(CONTROL_POLL):
            return "stopped"


# ---------------------------------------------------------------------------------------------
# The benchmark

class Nav:
    """Runs the steps into the game on its own thread; `done`, or `failed` with the reason."""

    def __init__(self, bench: "Bench", log: LogReader):
        self.bench, self.log = bench, log
        self.done = False
        self.failed = ""
        self.trace: list[dict] = []
        self.current = ""  # the step being run, for a report that ends inside it
        self._stop = threading.Event()
        threading.Thread(target=self._run, name="bench-nav", daemon=True).start()

    def stop(self):
        self._stop.set()

    def _shot(self, name: str, timeout: float = 8) -> dict:
        b = self.bench
        b.request_shot(name)
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self._stop.is_set():
            b.collect_shots()
            s = next(x for x in b.shots if x["name"] == name)
            if "code" in s:
                png = b.dir / "shots" / f"{name}.png"
                return shot_stats(png) if png.is_file() else {"verdict": "not written"}
            time.sleep(0.2)
        return {"verdict": "no answer"}

    def _run(self):
        b, n = self.bench, 0
        try:
            for i, step in enumerate(b.nav_steps):
                if self._stop.is_set():
                    return
                started = time.monotonic()
                entry = {"step": i + 1, "kind": step.kind, "arg": step.arg, "at_s": b.rel(started)}
                self.current = f"step {i + 1} ({step.kind}{':' + step.arg if step.arg else ''}" \
                               f"{':' + format(step.limit, 'g') if step.limit else ''})"
                if step.kind == "wait":
                    self._stop.wait(step.limit)
                elif step.kind == "lit":
                    while True:
                        n += 1
                        stats = self._shot(f"nav-{n:02d}-lit")
                        if stats.get("verdict") == "ok":
                            break
                        if time.monotonic() - started > step.limit or self._stop.wait(3):
                            self.failed = f"step {i + 1}: no lit picture within {step.limit:.0f} s"
                            break
                elif step.kind == "press":
                    n += 1
                    entry["before"] = self._shot(f"nav-{n:02d}-{step.arg.lower()}").get("verdict")
                    if not b.driver.press(step.arg, step.limit):
                        self.failed = f"step {i + 1}: the title's gamepad is not connected to the input socket"
                elif step.kind == "watch":
                    every = float(step.arg or 10)
                    while not self._stop.wait(min(every, max(0.0, step.limit - (time.monotonic() - started)))):
                        if time.monotonic() - started >= step.limit:
                            break
                        n += 1
                        self._shot(f"nav-{n:02d}-watch")
                elif step.kind == "control":
                    why = wait_for_control(lambda: b.command(CONTROL_LINE, CONTROL_ASK), step.limit, self._stop.wait)
                    if why and why != "stopped":
                        self.failed = f"step {i + 1}: {why}"
                elif step.kind == "steady":
                    seconds, limit = step.limit, float(step.arg or 600)
                    while not (time.monotonic() - max(started, b.gap_end) >= seconds
                               and time.monotonic() - b.last_new < 2):
                        if time.monotonic() - started > limit or self._stop.wait(0.5):
                            self.failed = f"step {i + 1}: frames never ran {seconds:.0f} s after a gap"
                            break
                elif step.kind == "log":
                    pattern, seen = re.compile(step.arg, re.I), len(self.log.recent)
                    while not any(pattern.search(x) for x in self.log.recent[seen - 4000 if seen > 4000 else 0:]):
                        if time.monotonic() - started > step.limit or self._stop.wait(0.5):
                            self.failed = f"step {i + 1}: no log line matching {step.arg!r} in {step.limit:.0f} s"
                            break
                entry["took_s"] = round(time.monotonic() - started, 1)
                self.trace.append(entry)
                if self.failed:
                    return
            n += 1
            entry = {"step": "end", "picture": self._shot(f"nav-{n:02d}-in-game").get("verdict")}
            self.trace.append(entry)
            self.done = True
        except Exception as e:  # a broken step is a finding of the report, not a crash of the launcher
            self.failed = f"{type(e).__name__}: {e}"


@dataclass
class Options:
    seconds: float = 60.0  # the measured window
    warmup: float = 30.0  # from the way into the game (title scene: the first present) to the window
    turn: float = 6.0  # degrees per second that default_benchmark.lua turns the camera; positive turns right
    trigger: str = "auto"
    first_frame_timeout: float = 900.0  # a cold pipeline store can build for minutes
    trigger_timeout: float = 1800.0
    stall: float = 30.0  # no present for this long after the first: the run is stalled
    label: str = ""
    out: Path | None = None
    keep_running: bool = False
    prepare: bool = False  # run a Prepare first when the shaders are not ready, and time it
    scene: str = "auto"  # game: scripted into play on a copy of the saves; title: no input; auto: game if a save
    nav: str = DEFAULT_NAV
    nav_stall: float = 300.0  # loading a save may show no frame for minutes
    resolution: str = ""  # WIDTHxHEIGHT for this run only (--bench-resolution); the saved settings stay
    keep_intro: bool = False  # the game scene skips the intro movie (NATIV64_SKIP_INTRO) unless this is set
    script: Path | None = None  # --bench-script: a Lua script in place of default_benchmark.lua
    script_limit: float = bench_script.SCRIPT_TIMEOUT  # seconds that --bench-script may run before it is stopped
    # Set from another thread to stop: the run is stopped and the report still written ("cancelled").
    cancel: threading.Event = field(default_factory=threading.Event)


class Bench:
    def __init__(self, core, opts: Options, say=print, progress=None):
        """`progress(dict)`, about twice a second while the title runs: state (first-frame, nav,
        warmup, measure, script, done), elapsed_s since the launch, phase_s in the state, window_s (the
        window's length), fps_last_s (presents in the last second)."""
        self.core, self.opts, self.say, self.progress = core, opts, say, progress
        stamp = time.strftime("%Y%m%d-%H%M%S")
        label = re.sub(r"[^A-Za-z0-9_.-]+", "-", opts.label).strip("-")
        root = opts.out or core.paths.state / "benchmarks"
        self.dir = root / (f"{stamp}-{label}" if label else stamp)
        self.shots: list[dict] = []
        self.phases: dict[str, float] = {}
        self.outcome = "unknown"
        self.notes: list[str] = []
        self.gap_end = 0.0  # when frames came back after a 2 s gap (a load or a stall ended)
        self.last_new = 0.0
        self.resolution: dict = {}
        self.script: bench_script.ScriptRun | None = None
        self.commands = 0

    # -- helpers
    def rel(self, t: float | None) -> float | None:
        return None if t is None else round(t - self.t0, 3)

    def request_shot(self, name: str) -> dict:
        ctl = console.private_folder(self.dir / "ctl")
        (ctl / f"{name}.req").write_text("", encoding="ascii")
        self.shots.append(entry := {"name": name, "asked": time.monotonic()})
        return entry

    def collect_shots(self) -> None:
        for s in self.shots:
            if "code" in s:
                continue
            done = self.dir / "ctl" / f"{s['name']}.done"
            try:
                code, ms = done.read_text(encoding="ascii").split()
            except (OSError, ValueError):
                continue
            s.update(code=int(code), photo_ms=float(ms), answered=time.monotonic())

    def shot_now(self, name: str, timeout: float = 8) -> None:
        """Asks for a screenshot and returns once it is taken (or after `timeout`)."""
        entry = self.request_shot(name)
        end = time.monotonic() + timeout
        while time.monotonic() < end and "code" not in entry:
            time.sleep(0.1)
            self.collect_shots()

    def command(self, text: str, timeout: float = console.TIMEOUT) -> tuple[bool, str]:
        """A command through the control folder: (True, text) for ok; (False, reason)."""
        self.commands += 1
        return console.send_command(self.dir / "ctl", f"cmd-{self.commands:04d}", text, timeout)

    # -- the run
    def run(self) -> int:
        core, opts = self.core, self.opts
        if core.run_up() or core.preparer.running():
            self.say("a run or a prepare is up: benchmark once it has ended")
            return 1
        self.dir.mkdir(parents=True)
        self.say(mask_user(f"benchmark folder: {self.dir}"))
        info = system_info()
        try:
            info["shaders"] = core.preparer.readiness()
        except Exception as e:  # readiness asks the runner; a missing one is a finding, not a stop
            info["shaders"] = f"unknown: {e}"
        composed = core.compose().for_base(os.environ)
        home = core.paths.home

        def hide(text: str) -> str:
            return masked(text.encode("utf-8", "surrogateescape"), home).decode("utf-8", "surrogateescape")

        info["settings"] = [hide(line) for line in composed.lines()]
        info["settings_header"] = [hide(line) for line in composed.header]
        (self.dir / "system.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        if self.opts.prepare and info["shaders"] not in ("ready", "missing-binary"):
            info["prepare"] = self.prepare()
            try:
                info["shaders_after_prepare"] = core.preparer.readiness()
            except Exception as e:
                info["shaders_after_prepare"] = f"unknown: {e}"
            (self.dir / "system.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
            if info["prepare"].get("exit") not in ("0", 0):
                self.say(f"the Prepare did not finish well: {info['prepare']}")
                self.outcome = "prepare-failed"
        elif info["shaders"] not in ("ready", "missing-binary"):
            self.notes.append(f"shaders were {info['shaders']} at the start: pipelines may build during the run")
        perf = performance_dir()
        old_rings = len(list(perf.glob("vkx-*.ring"))) if perf.is_dir() else 0
        if old_rings >= 15:
            self.notes.append(f"{old_rings} older .ring recordings in the Performance folder: vkx keeps at most 16")

        if self.outcome == "prepare-failed":
            (self.dir / "report.json").write_text(json.dumps({"format": FORMAT, "verdict": self.outcome,
                                                              "system": info}, indent=1) + "\n", encoding="utf-8")
            return 2
        once = bench_variables(self.dir)
        keep: tuple[str, ...] = ()
        self.resolution = self.requested_output(composed.environ(os.environ))
        if opts.resolution:  # this run only: the output size and a window of that size
            size = self.resolution["requested"]
            once.update({RESOLUTION_VAR: size, "NATIV64_WINDOW_SIZE": size})
        self.driver = None
        self.nav_steps = parse_nav(opts.nav) if opts.scene != "title" else []
        source = play_saves(composed.environ(os.environ), core.paths.game)
        scene = opts.scene
        if scene == "auto" or (scene == "game" and opts.trigger != "auto"):
            scene = "game" if opts.trigger == "auto" and has_game_save(source) else "title"
            if opts.scene == "auto" and scene == "title" and opts.trigger == "auto":
                self.notes.append("no save of play on this machine: the title screen is measured. Play once "
                                  "by hand (first start and Terms) and save, then the benchmark plays itself")
        elif scene == "game" and not has_game_save(source):
            self.say("--bench-scene game needs a save of play on this machine: play once by hand and save")
            return 1
        self.scene = scene
        # A script measures in the world: after the way into the game, or after the Shift+F7 press.
        self.scripted = scene == "game" or opts.trigger == "shift-f7"
        if opts.script and scene != "game":
            self.cleanup()
            self.say("--bench-script needs the game scene: play once by hand and save, then run it again")
            return 1
        if self.scripted:
            once[console.CHEATS_VAR] = "1"  # the title runs scripts in the cheat hook
            self.notes.append("the cheat hook was on for this run: it runs the benchmark script")
            self.copy_script()
        if scene == "game":
            copy = self.dir / "saves"
            copied = save_copy(source, copy)
            self.notes.append(f"played on a copy of the saves ({', '.join(copied)}); the real saves were not used")
            sock_dir = Path(tempfile.mkdtemp(prefix="n64bench-"))
            self.driver = InputDriver(sock_dir / "input.sock")
            once.update({"NATIV64_SAVE_DIR": str(copy), "NATIV64_INPUT_SOCKET": str(self.driver.path)})
            keep = ("NATIV64_INPUT_SOCKET",)
            if not opts.keep_intro:  # the benchmark needs no intro movie; the boot splash and its compiles stay
                once["NATIV64_SKIP_INTRO"] = "1"
        from .mods import VAR as MODS_VAR
        if core.paths.vise:
            once[MODS_VAR] = ""  # a benchmark measures the game, not its mods: VISE stays out
            self.notes.append("mods (VISE) were not loaded for this run")
        self.say(f"scene: {scene}")
        self.t0 = time.monotonic()
        started_wall = time.time()
        try:
            rec = core.play(once=once, keep_input=keep)
        except Exception:
            self.cleanup()
            raise
        self.rec = rec
        self.say(mask_user(f"run started: {rec.dir}"))
        log = LogReader(rec.log)
        titles: list = []

        def title_pid():
            return titles[0].pid if titles else None

        presents = Presents(perf, title_pid, started_wall)
        tele = Telemetry(info["cards"])
        tele.t0 = self.t0
        tele.start()
        state, window = "first-frame", None
        shot_plan: list[tuple[float, str]] = []
        last_read = last_new = 0.0
        state_since, last_progress = self.t0, 0.0
        try:
            while True:
                now = time.monotonic()
                log.poll()
                if not titles:
                    titles = core.runner.titles_of(rec)
                    tele.pid = title_pid()
                if now - last_read >= 0.5:
                    last_read = now
                    if presents.read():
                        if last_new and now - last_new >= STEADY_GAP:
                            self.gap_end = now
                        last_new = self.last_new = now
                self.collect_shots()
                if self.progress and now - last_progress >= 0.5:
                    last_progress = now
                    if state != getattr(self, "_progress_state", None):
                        self._progress_state, state_since = state, now
                    newest = presents.newest_monotonic()
                    recent = sum(1 for k in presents.frames if presents.origin is not None
                                 and now - (presents.origin + k[0] / 1e6) <= 1.0) if newest else 0
                    try:
                        self.progress({"state": state, "elapsed_s": round(now - self.t0, 1),
                                       "phase_s": round(now - state_since, 1), "window_s": opts.seconds,
                                       "fps_last_s": recent})
                    except Exception:  # a UI callback must not end the benchmark
                        pass
                if opts.cancel.is_set():
                    self.outcome = "cancelled"
                    if state == "nav":
                        self.notes.append(f"cancelled while getting into the game, at {self.nav.current}")
                    break
                alive = core.runner.running(rec)
                if not alive:
                    self.outcome = "ended" if state != "done" else self.outcome
                    if state == "nav":
                        self.notes.append(f"the run ended while getting into the game, at {self.nav.current}")
                    break
                if log.facts.fatal_event:
                    self.outcome = "fatal"
                    break
                if log.facts.window_failed:
                    self.outcome = "no-window"
                    self.notes.append("vkx could not open its window and rendered offscreen: nothing was "
                                      "presented. Check that the desktop session is unlocked and awake, and "
                                      "that WAYLAND_DISPLAY or DISPLAY reach the launcher")
                    break
                first = presents.first_seen
                if first is None and log.facts.first_metrics is not None and \
                        time.monotonic() - log.facts.first_metrics > 5 and presents.locate() is None:
                    first = log.facts.first_metrics  # no history ring: the log's frame metrics instead
                    if not self.notes or "history ring" not in self.notes[-1]:
                        self.notes.append("no performance history ring appeared: the first frame and the window "
                                          "come from the log's metrics.frames lines (one a second)")
                    presents.first_seen = first
                if state == "first-frame":
                    if first is not None:
                        self.phases["first_present"] = now - self.t0
                        self.say(f"first frame after {now - self.t0:.1f} s")
                        shot_plan.append((now + 3, "first"))
                        if self.scripted and (why := self.check_script()):
                            self.outcome = "no-scripts"
                            self.notes.append(why)
                            break
                        if self.scene == "game":
                            state = "nav"
                            self.nav = Nav(self, log)
                            self.say("into the game: " + opts.nav)
                        elif opts.trigger == "auto":
                            state, window = "warmup", (now + opts.warmup, now + opts.warmup + opts.seconds)
                            self.say(f"warming up {opts.warmup:.0f} s, then measuring {opts.seconds:.0f} s")
                        else:
                            state = "trigger"
                            self.say("load into the game, then press Shift+F7 there to start the measured window")
                    elif now - self.t0 > opts.first_frame_timeout:
                        self.outcome = "no-first-frame"
                        self.request_shot("timeout")
                        break
                elif state == "nav":
                    if self.nav.failed:
                        self.outcome = "nav-failed"
                        self.notes.append(f"did not get into the game: {self.nav.failed}")
                        break
                    if self.nav.done:
                        self.phases["in_game"] = now - self.t0
                        self.say(f"in the game after {now - self.t0:.0f} s")
                        state = self.start_script(warmup=opts.warmup, turn=opts.turn)
                elif state == "trigger":
                    if log.facts.recording_started:
                        self.say("Shift+F7 seen")
                        state = self.start_script(warmup=0, turn=0)  # the player stands where they want
                    elif now - self.phases["first_present"] - self.t0 > opts.trigger_timeout:
                        self.outcome = "no-trigger"
                        break
                elif state == "script":
                    if self.script.failed:
                        self.outcome = "script-failed"
                        self.notes.append(f"the script stopped: {self.script.failed}")
                        break
                    if self.script.done and now >= self.script.finished_at + 1.5:  # the ring's last checkpoint
                        self.phases["script_end"] = self.script.finished_at - self.t0
                        self.outcome, state = "completed", "done"
                # The title scene has no world for a script: the launcher times its window.
                if state == "warmup" and now >= window[0]:
                    state = "measure"
                    self.phases["window_start"] = window[0] - self.t0
                if state == "measure" and now >= window[1] + 1.5:  # the ring's last checkpoint
                    self.phases["window_end"] = window[1] - self.t0
                    self.outcome = "completed"
                    state = "done"
                # A teleport of a script can show no frame for as long as loading a save. Inside a measured
                # section nothing loads: a pause there is a stall after the short limit.
                measuring = state == "script" and self.script is not None and self.script.open is not None
                stall = opts.nav_stall if state in ("nav", "script") and not measuring else opts.stall
                if first is not None and last_new and now - last_new > stall and state != "done":
                    self.outcome = "stalled"
                    self.request_shot("stalled")
                    self.wait_shots(8)
                    break
                for due, name in list(shot_plan):
                    if now >= due:
                        shot_plan.remove((due, name))
                        self.request_shot(name)
                if state == "done" and (not shot_plan) and all("code" in s for s in self.shots):
                    break
                if state == "done" and now > (window[1] if window else self.script.finished_at) + 15:
                    break
                time.sleep(0.25)
        except KeyboardInterrupt:
            self.outcome = "interrupted"
        finally:
            if getattr(self, "nav", None):
                self.nav.stop()
            if self.script:
                self.script.stop()
            if core.runner.running(rec) and not opts.keep_running:
                self.wait_shots(6)
                core.runner.stop(rec)
                end = time.monotonic() + 20
                while core.runner.running(rec) and time.monotonic() < end:
                    time.sleep(0.25)
                if core.runner.running(rec):
                    core.runner.stop(rec, kill=True)
                    self.notes.append("the title did not end on SIGTERM within 20 s: killed")
            tele.stop()
            presents.read()
            time.sleep(0.5)
            log.poll()
            self.collect_shots()
            self.cleanup()
        return self.finish(rec, log.facts, presents, tele, window)

    def script_file(self):
        """The script of this run: --bench-script, else the shipped default_benchmark.lua (never a file of
        that name in the current folder)."""
        return self.opts.script or str(SHIPPED_SCRIPTS / bench_script.DEFAULT)

    def start_script(self, warmup: float, turn: float) -> str:
        """Starts the script on its own thread with the benchmark's values in bench.options; the next state.
        The default script may run its warm-up and window on top of the default limit."""
        o = self.opts
        events = bench_script.EventReader(self.dir / bench_script.EVENTS_FILE)
        limit = o.script_limit if o.script else bench_script.SCRIPT_TIMEOUT + warmup + o.seconds
        self.script = bench_script.ScriptRun(self.script_file(), self.command, events.read, self.shot_now, limit,
                                             options={"seconds": o.seconds, "warmup": warmup, "turn": turn}).start()
        self.say(f"script {Path(self.script_file()).name}")
        return "script"

    def script_window(self) -> tuple[float, float] | None:
        """The section "window" of the script (default_benchmark.lua): the report's window."""
        section = next((x for x in (self.script.sections if self.script else []) if x.name == "window"), None)
        return (section.start, section.end) if section else None

    def check_script(self) -> str:
        """At the first frame: the runner can run scripts. The reason with the fix if not, else an empty string."""
        ok, said = self.command("check")
        if not ok:
            return f"this nativ64-run cannot run the benchmark script: {said}. Build a current nativ64-run " \
                   "with the default features"
        if "script=yes" not in said.split():
            # The answer is no for a build without the cargo feature, and while the cheat hook is not in place.
            return "this nativ64-run cannot run the benchmark script (check answered script=no): build it with " \
                   "the default features, which include the cargo feature scripting"
        return ""

    def copy_script(self) -> None:
        """The script file goes into the report folder (scripts/), as it was at the start."""
        source = bench_script.check(self.script_file(), self.opts.script_limit)
        (self.dir / "scripts").mkdir(exist_ok=True)
        shutil.copyfile(source, self.dir / "scripts" / source.name)
        self.notes.append(f"script {source.name} copied to the report folder (scripts/{source.name})")

    def script_report(self, frames: list[tuple], to_us, tele: "Telemetry") -> dict:
        """Each section of the script with the window statistics, the overall row, and the script's events."""
        run, sections = self.script, []
        for s in (run.sections if run else []):
            start, end = to_us(s.start), to_us(s.end)
            if start is None:
                continue
            stats = window_stats(frames, start, end)
            stats["telemetry"] = _telemetry_summary(tele.rows, s.start - self.t0, s.end - self.t0)
            sections.append({"name": s.name, "start_s": self.rel(s.start), "seconds": round(s.end - s.start, 3),
                             "stats": stats})
        return {"file": mask_user(str(self.script_file())), "sections": sections,
                "overall": bench_script.overall(sections), "events": run.count if run else 0,
                "shots": run.shots if run else [], "notes": run.notes if run else [],
                "ended": run.ended if run else None, "error": run.error if run else None,
                "failed": run.failed if run else None}

    def requested_output(self, values: dict) -> dict:
        """The output size the run asks for and where it comes from: --bench-resolution, else the
        launcher's Resolution, else the screen size the launcher knows (Core.auto_output)."""
        if self.opts.resolution:
            size, source = parse_resolution(self.opts.resolution), "flag"
        else:
            size = self.core.auto_output(values)
            source = "launcher" if autosetup.output_size(values.get(RESOLUTION_VAR, "")) else "screen" if size else None
        return {"requested": f"{size[0]}x{size[1]}" if size else None, "source": source}

    def output_check(self, facts: LogFacts) -> dict:
        """Requested output, real output (the swapchain) and render size (the upscaler's input), and
        whether the real output is the size --bench-resolution asked for (None: nothing was asked)."""
        real = (facts.facts.get("swapchain") or {}).get("extent")
        m = re.search(r"created at (\d+x\d+)", facts.facts.get("dlss") or "")
        render = m.group(1) if m else None if facts.facts.get("dlss") else real
        asked = self.resolution.get("requested") if self.opts.resolution else None
        return {**self.resolution, "real_output": real, "render": render,
                "matches": None if not (asked and real) else asked == real}

    def cleanup(self) -> None:
        """The input socket and the save copy go: no save is ever in a benchmark folder or zip."""
        if self.driver:
            self.driver.close()
            shutil.rmtree(self.driver.path.parent, ignore_errors=True)
        copy = self.dir / "saves"
        if copy.exists():
            shutil.rmtree(copy, ignore_errors=True)

    def prepare(self) -> dict:
        """A Prepare with the current settings: its wall time, exit and vkx's timing lines."""
        self.say("shaders not ready: preparing first (--bench-prepare)")
        started = time.monotonic()
        rec = self.core.prepare()
        last = started
        while self.core.preparer.running():
            time.sleep(1)
            if time.monotonic() - last >= 60:
                last = time.monotonic()
                self.say(f"preparing: {last - started:.0f} s")
        self.core.preparer.finish()
        log = Path(rec.log)
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        exits = re.findall(r"^exit (\S+)$", text, re.M)
        out = {"seconds": round(time.monotonic() - started, 1), "exit": exits[-1] if exits else None,
               "timing": [mask_user(line) for line in text.splitlines() if "prepare: timing" in line][:20]}
        self.say(f"prepare ended after {out['seconds']:.0f} s, exit {out['exit']}")
        return out

    def log_offset(self, facts: LogFacts) -> float:
        """Seconds from the launch to the log clock's zero (vkx start), from the first metrics line."""
        if facts.first_metrics is None or not facts.fps_series:
            return 0.0
        return facts.first_metrics - self.t0 - facts.fps_series[0]["t"]

    def wait_shots(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not all("code" in s for s in self.shots):
            time.sleep(0.2)
            self.collect_shots()

    # -- the report
    def finish(self, rec, facts: LogFacts, presents: Presents, tele: Telemetry, window) -> int:
        d = self.dir
        frames = presents.ordered()
        if presents.path and presents.path.exists():
            try:  # out of the Performance folder: vkx refuses a 17th recording
                shutil.move(str(presents.path), d / presents.path.name)
            except OSError as e:
                self.notes.append(f"the .ring stayed in the Performance folder: {e}")
        # Shift+F7's own recording, when the trigger made one.
        for csv_file in performance_dir().glob("vkx-*.csv"):
            try:
                if csv_file.stat().st_mtime >= rec.started:
                    shutil.move(str(csv_file), d / csv_file.name)
            except OSError:
                pass
        with open(d / "presents.csv", "w", newline="", encoding="ascii") as f:
            w = csv.writer(f)
            w.writerow(("elapsed_us", "frame", "width", "height", "generated", "dropped"))
            w.writerows(frames)
        keys = sorted({k for r in tele.rows for k in r}, key=lambda k: (k != "t", k))
        with open(d / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(tele.rows)
        for name in ("title.log", "run.env"):
            src = Path(rec.dir) / name
            if src.is_file():
                (d / name).write_bytes(masked(src.read_bytes(), self.core.paths.home))

        def to_us(t):
            return None if presents.origin is None else int((t - presents.origin) * 1e6)

        shots = []
        for s in self.shots:
            png = d / "shots" / f"{s['name']}.png"
            entry = {"name": s["name"], "asked_s": self.rel(s["asked"]), "code": s.get("code"),
                     "photo_ms": s.get("photo_ms")}
            if png.is_file():
                entry["file"] = f"shots/{png.name}"
                entry.update(shot_stats(png))
            shots.append(entry)
        section = self.script_window()
        if section:
            window = section
            self.phases.update(window_start=section[0] - self.t0, window_end=section[1] - self.t0)
        win = None
        if window and "window_start" in self.phases and presents.origin is not None:
            start, end = to_us(window[0]), to_us(window[1])
            win = window_stats(frames, start, end, [to_us(s["asked"]) for s in self.shots])
            win["telemetry"] = _telemetry_summary(tele.rows, window[0] - self.t0, window[1] - self.t0)
        elif window and "window_start" in self.phases:
            win = log_window(facts.fps_series, window[0] - self.t0 - self.log_offset(facts),
                             window[1] - self.t0 - self.log_offset(facts))
            win["telemetry"] = _telemetry_summary(tele.rows, window[0] - self.t0, window[1] - self.t0)
        if win is not None:
            win["measured_by"] = "script" if section else "launcher"
        whole = window_stats(frames, frames[0][0], frames[-1][0] + 1) if frames else None
        # Pictures of the measured scene only: the first lit polls and the first frame are often black.
        black = [s for s in shots if s.get("verdict") in ("black", "dark", "flat")
                 and (s["name"].startswith("script-") or s["name"].endswith("-in-game"))]
        verdict = self.outcome
        if self.outcome == "completed" and black:
            verdict = "completed-with-dark-screenshots"
        if self.outcome == "completed" and any(k.startswith("E ") for k in facts.events):
            verdict = "completed-with-errors" if verdict == "completed" else verdict
        output = self.output_check(facts)
        if output["matches"] is False:
            self.notes.append(f"requested output {output['requested']}, real output {output['real_output']}: "
                              "this run is not at the requested size")
            if verdict == "completed":  # a worse verdict (errors, dark screenshots) stays
                verdict = "completed-at-other-size"
        report = {
            "format": FORMAT, "verdict": verdict, "outcome": self.outcome,
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label": self.opts.label,
            "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in self.opts.__dict__.items()
                        if k != "cancel"},
            "phases_s": {k: round(v, 3) for k, v in self.phases.items()},
            "scene": getattr(self, "scene", None),
            "nav": getattr(getattr(self, "nav", None), "trace", None),
            "input": [(self.rel(t), what) for t, what in self.driver.log] if getattr(self, "driver", None) else [],
            "window": win, "whole_run": whole, "resolution": output,
            # per_second's "s" counts from vkx's history start, this many seconds after the launch.
            "ring_origin_s": self.rel(presents.origin),
            "per_second": per_second(frames),
            "shots": shots,
            "log": {"facts": facts.facts, "exit": facts.exit, "lines": facts.lines,
                    "problems": {k: v for k, v in sorted(facts.events.items()) if k[0] in "FEW"},
                    "first_problems": facts.first_problems, "fatal_lines": facts.fatal[:20],
                    "black_picture_at_s": facts.black[:20], "metrics_frames": facts.fps_series},
            "system": json.loads((d / "system.json").read_text(encoding="utf-8")),
            "notes": self.notes,
        }
        if self.script:
            report["script"] = self.script_report(frames, to_us, tele)
        if not frames:
            report["notes"].append("no presents were read from vkx's performance history; per-second rates "
                                   "come from the log's metrics.frames only")
        (d / "report.json").write_text(mask_user(json.dumps(report, indent=1)) + "\n", encoding="utf-8")
        (d / "report.md").write_text(mask_user(markdown(report)), encoding="utf-8")
        shutil.rmtree(d / "ctl", ignore_errors=True)
        z = zip_bench(d)
        self.say(markdown(report, short=True))
        self.say(mask_user(f"report: {d / 'report.md'}\nzip: {z} ({(z.stat().st_size + 1023) // 1024} KB)"))
        return 0 if self.outcome == "completed" else 2


def log_window(series: list[dict], start: float, end: float) -> dict:
    """Coarse window numbers from metrics.frames (one line a second; t on the log's clock)."""
    inside = [x for x in series if start <= x["t"] < end and isinstance(x.get("fps"), (int, float))]
    out = {"source": "metrics.frames", "seconds": round(end - start, 3), "samples": len(inside)}
    if inside:
        fps = [x["fps"] for x in inside]
        gpu = [x["gpu_ms"] for x in inside if isinstance(x.get("gpu_ms"), (int, float))]
        out.update({"fps_mean_of_seconds": round(statistics.fmean(fps), 2), "fps_worst_second": min(fps),
                    "fps_best_second": max(fps), "gpu_ms_worst_second": max(gpu) if gpu else None})
    return out


def _telemetry_summary(rows: list[dict], start: float, end: float) -> dict:
    inside = [r for r in rows if start <= r.get("t", -1) < end]
    out = {}
    for key in sorted({k for r in inside for k in r} - {"t"}):
        values = [r[key] for r in inside if isinstance(r.get(key), (int, float))]
        if values:
            out[key] = {"mean": round(statistics.fmean(values), 1), "min": min(values), "max": max(values)}
    return out


def zip_bench(d: Path) -> Path:
    dest = d.with_suffix(".zip")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.rglob("*")):
            if f.is_file() and not f.is_symlink():
                stored = zipfile.ZIP_STORED if f.suffix == ".png" else zipfile.ZIP_DEFLATED
                z.write(f, f"{d.name}/{f.relative_to(d)}", compress_type=stored)
    return dest


def _fmt(v, unit="") -> str:
    return "n/a" if v is None else f"{v:.2f}{unit}" if isinstance(v, float) else f"{v}{unit}"


def markdown(r: dict, short: bool = False) -> str:
    s, log = r["system"], r["log"]
    gpu = log["facts"].get("gpu") or {}
    lines = [f"# nativ64 vkx benchmark: {r['verdict']}", ""]
    lines.append(f"- Card: {gpu.get('name', 'n/a')}, driver {gpu.get('driver', 'n/a')}, "
                 f"{gpu.get('vram_mib', '?')} MiB VRAM")
    lines.append(f"- CPU: {s['cpu'].get('model', 'n/a')} ({s['cpu'].get('logical')} threads), "
                 f"RAM {s['memory'].get('memtotal_mib', '?')} MiB; kernel {s['kernel']}; "
                 f"{s['os'].get('pretty_name', '')}; session {s['session'].get('XDG_SESSION_TYPE') or '?'} "
                 f"{s['session'].get('XDG_CURRENT_DESKTOP', '')}")
    sc, screen = log["facts"].get("swapchain") or {}, log["facts"].get("screen") or {}
    lines.append(f"- Output: {sc.get('extent', '?')} {sc.get('mode', '')}; screen {screen.get('screen', '?')} "
                 f"{screen.get('mode', '')}; shaders at start: {s.get('shaders')}")
    pic = log["facts"].get("picture")
    if pic:
        lines.append(f"- vkx picture check: {pic['lit_samples']} of {pic['samples']} samples lit; "
                     f"last lit {pic['last'].get('lit', '?')}")
    if "dlss" in log["facts"]:
        lines.append(f"- DLSS: {log['facts']['dlss']}")
    res = r.get("resolution")
    if res:
        lines.append(f"- Resolution: requested {res.get('requested') or 'none'} ({res.get('source') or 'window'}), "
                     f"real output {res.get('real_output') or '?'}, render {res.get('render') or '?'}"
                     + ("; NOT the requested size" if res.get("matches") is False else ""))
    ph = r["phases_s"]
    lines.append(f"- First frame after {_fmt(ph.get('first_present'), ' s')}; exit {log.get('exit') or 'n/a'}")
    w = r.get("window")
    if w and w.get("frame_ms"):
        fm = w["frame_ms"]
        by = ", measured by the script" if w.get("measured_by") == "script" else ""
        lines += ["", f"## Measured window ({w['seconds']:.0f} s{by})", "",
                  f"- {_fmt(w['fps_rendered'])} fps rendered ({_fmt(w['fps_presented'])} presented), "
                  f"1% low {_fmt(w['low_1pct_fps'])}, 0.1% low {_fmt(w['low_01pct_fps'])}",
                  f"- Frame ms: p50 {fm['p50']}, p95 {fm['p95']}, p99 {fm['p99']}, max {fm['max']}",
                  f"- Hitches (> {w['hitch_threshold_ms']} ms): {w['hitches']}, over 50 ms {w['hitches_over_50ms']}, "
                  f"over 100 ms {w['hitches_over_100ms']}; near screenshots {w['hitches_near_screenshots']}",
                  f"- Output sizes: {', '.join(w['sizes'])}"]
        t = w.get("telemetry", {})
        busy = [f"{k} {v['mean']}" for k, v in t.items()
                if k.endswith(("util_pct", "gr_mhz", "power_w", "temp_c", "vram_used_mib"))
                or k in ("cpu_busy_pct", "title_cpu_pct", "title_rss_mib")]
        if busy:
            lines.append(f"- Means: {', '.join(busy)}")
    elif w and w.get("source") == "metrics.frames":
        lines += ["", f"## Measured window ({w['seconds']:.0f} s, from the log's per-second metrics)", "",
                  f"- {_fmt(w.get('fps_mean_of_seconds'))} fps (worst second {_fmt(w.get('fps_worst_second'))}, "
                  f"best {_fmt(w.get('fps_best_second'))}); slowest second's GPU interval "
                  f"{_fmt(w.get('gpu_ms_worst_second'))} ms"]
    elif w is not None:
        lines += ["", f"## Measured window: too few frames ({w.get('rendered', 0)} rendered)"]
    sc = r.get("script")
    if sc:
        lines += ["", f"## Script {Path(sc['file']).name}", ""]
        if sc.get("failed"):
            lines += [f"- Stopped: {sc['failed']}", ""]
        lines += ["| section | seconds | fps | 1% low | p99 ms | hitches |", "|---|---|---|---|---|---|"]
        for x in sc.get("sections") or []:
            st = x.get("stats") or {}
            lines.append(f"| {x['name']} | {_fmt(x.get('seconds'))} | {_fmt(st.get('fps_rendered'))} | "
                         f"{_fmt(st.get('low_1pct_fps'))} | {_fmt((st.get('frame_ms') or {}).get('p99'))} | "
                         f"{_fmt(st.get('hitches'))} |")
        if sc.get("notes"):
            lines += ["", *[f"- {n}" for n in sc["notes"]]]
    lines += ["", "## Screenshots", ""]
    for shot in r["shots"]:
        lines.append(f"- {shot['name']} at {_fmt(shot['asked_s'], ' s')}: {shot.get('verdict', 'not written')}"
                     f" (code {shot.get('code')}, mean luma {shot.get('mean_luma', 'n/a')})")
    problems = {k: v for k, v in log["problems"].items() if k[0] in "FE"}
    warnings = {k: v for k, v in log["problems"].items() if k[0] == "W"}
    lines += ["", "## Problems in the log", ""]
    lines += [f"- {k}: {v}" for k, v in problems.items()] or ["- no F or E events"]
    if warnings:
        lines.append("- warnings: " + ", ".join(f"{k[2:]} {v}" for k, v in warnings.items()))
    if log["fatal_lines"]:
        lines += ["", "Fatal or stop lines:", "", "```", *log["fatal_lines"][:10], "```"]
    if r["notes"]:
        lines += ["", "## Notes", "", *[f"- {n}" for n in r["notes"]]]
    if short:
        return "\n".join(lines) + "\n"
    lines += ["", "Files: report.json (everything above and more), presents.csv (every present), telemetry.csv "
              "(counters each second), shots/, title.log and run.env (user name masked), system.json.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Several reports side by side

def list_reports(root: Path | None = None) -> list[tuple[Path, dict]]:
    """(folder, report) of every benchmark under `root` (default <state>/benchmarks), newest first.
    Folders without a readable report.json are left out."""
    if root is None:
        from .paths import load
        root = load().state / "benchmarks"
    out = []
    for d in sorted((p for p in root.glob("*") if p.is_dir()), key=lambda p: p.name, reverse=True):
        try:
            out.append((d, json.loads((d / "report.json").read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            continue
    return out


def load_report(path: Path) -> dict:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("/report.json") and n.count("/") == 1)
            return json.loads(z.read(name))
    if path.is_dir():
        path = path / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def compare(paths: list[Path]) -> str:
    rows = [["report", "verdict", "card", "driver", "output", "render", "cheats", "measured", "fps", "1% low",
             "p50 ms", "p99 ms", "hitches", "gpu util", "first frame s"]]
    sections = [["report", "section", "fps", "1% low", "p99 ms"]]
    for p in paths:
        r = load_report(p)
        # A script run has no single window: its row is the mean over its sections.
        w = r.get("window") or (r.get("script") or {}).get("overall") or {}
        for x in (r.get("script") or {}).get("sections") or []:
            st = x.get("stats") or {}
            sections.append([p.name, x["name"], _fmt(st.get("fps_rendered")), _fmt(st.get("low_1pct_fps")),
                             _fmt((st.get("frame_ms") or {}).get("p99"))])
        gpu = r["log"]["facts"].get("gpu") or {}
        util = next((v["mean"] for k, v in (w.get("telemetry") or {}).items() if k.endswith("_util_pct")
                     and not k.endswith("mem_util_pct")), None)
        fm = w.get("frame_ms") or {}
        rows.append([p.name, r["verdict"], gpu.get("name", "?"), gpu.get("driver", "?"),
                     (r["log"]["facts"].get("swapchain") or {}).get("extent", "?"),
                     (r.get("resolution") or {}).get("render") or "?",
                     # A report without the key "resolution" does not record the cheat hook: "?".
                     ("on" if r["log"]["facts"].get("cheats") else "off") if "resolution" in r else "?",
                     measured_by(r),
                     _fmt(w.get("fps_rendered")), _fmt(w.get("low_1pct_fps")), _fmt(fm.get("p50")),
                     _fmt(fm.get("p99")), _fmt(w.get("hitches")), _fmt(util),
                     _fmt(r["phases_s"].get("first_present"))])
    # A value of another size or hook state than the first report's is marked: such rows do not compare.
    marked = False
    for row in rows[2:]:
        for i in MARKED_COLUMNS:
            if row[i] != rows[1][i] and "?" not in (row[i], rows[1][i]):
                row[i], marked = f"{row[i]}*", True
    text = _table(rows) + ("* differs from the first report: these runs do not compare\n" if marked else "")
    return text + ("\n" + _table(sections) if len(sections) > 1 else "")


# compare()'s columns of the output size, the render size, the cheat hook and the way of measuring.
MARKED_COLUMNS = (4, 5, 6, 7)


def measured_by(r: dict) -> str:
    """How a report's window was measured: "script", "launcher" (a timed window), or "stick" for a
    report whose window has no such key and whose game scene held the right stick."""
    w = r.get("window") or {}
    if w.get("measured_by"):
        return w["measured_by"]
    if r.get("script"):
        return "script"
    return "stick" if r.get("scene") == "game" and (r.get("options") or {}).get("pan") else "launcher"


def _table(rows: list[list]) -> str:
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)).rstrip() for row in rows) + "\n"
