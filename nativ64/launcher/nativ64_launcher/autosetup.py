"""Auto setup: graphics settings picked from the card, so that Play works without choosing anything.

Auto sets the switches in MANAGED from three facts: the card's class (a GeForce or Radeon model's
x60/x70/x80/x90 place, one step lower for older generations), its video memory, and the output size.
Everything else stays the player's. Custom runs the player's own values; `memory_note` then warns
when they ask for more video memory than the card has.

The thresholds come from players' runs: a 12 GB card on PS5 Pro at 1440p with ray reconstruction and
frame generation filled 10,764 of 10,801 MiB and lost the driver after 74 minutes; the same card on
lighter settings held for hours. They are a starting point, not measurements of every card.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import card_policy
from .settings import AUTO_MANAGED as MANAGED

# The game's presets, lightest first.
PRESETS = ("low", "series_s", "medium", "high", "very_high", "ultra", "ps5_pro")
PRESET_LABELS = {"low": "Low", "series_s": "Series S", "medium": "Medium", "high": "High",
                 "very_high": "Very high", "ultra": "Ultra", "ps5_pro": "PS5 Pro"}
SCALE_LABELS = {"0.6666667": "Quality", "0.58": "Balanced", "0.5": "Performance"}

# Video memory when nvidia-smi cannot say, by GeForce model; the smaller size where a model came in two.
NVIDIA_VRAM_MIB = {
    "5090": 32768, "5080": 16384, "5070 Ti": 16384, "5070": 12288, "5060 Ti": 8192, "5060": 8192,
    "5050": 8192, "4090": 24576, "4080": 16384, "4070 Ti": 12288, "4070": 12288, "4060 Ti": 8192,
    "4060": 8192, "3090": 24576, "3080 Ti": 12288, "3080": 10240, "3070": 8192, "3060 Ti": 8192,
    "3060": 8192,
}


@dataclass(frozen=True)
class CardFacts:
    vendor: str  # "nvidia" or "amd"
    model: str  # "GeForce RTX 5070", "Radeon RX 7800 XT"; "" when unknown
    vram_mib: int  # 0 when unknown


@dataclass(frozen=True)
class AutoChoice:
    values: dict[str, str]  # switch id -> value, for every MANAGED switch the table has
    summary: str  # one line for the Play page
    step: int = 0  # the memory-fit steps applied (fit_step, apply_step)


def card_class(facts: CardFacts) -> int:
    """50, 60, 70, 80 or 90: where the card sits in its maker's line, older generations one step lower.
    60 when the model is not known."""
    model = facts.model
    if facts.vendor == "nvidia":
        m = re.search(r"RTX (\d)0([5-9])0", model)
        if not m:
            return 60
        cls = int(m[2]) * 10 + (5 if "Ti" in model and m[2] in "67" else 0)
        cls = min(90, cls)
        return max(50, cls - 10) if m[1] == "3" else cls
    m = re.search(r"RX (\d)(\d)(\d)\d", model)
    if not m:
        return 60
    gen = int(m[1])
    if gen == 9:  # RX 9070 / 9060: the place is the third digit; the 9070 is an RX 7900 XT's class
        return {7: 80, 6: 60}.get(int(m[3]), 50)
    place = int(m[2])
    if gen == 7:
        return {9: 80, 8: 70, 7: 60}.get(place, 50)
    return {9: 70, 8: 60}.get(place, 50)


# Auto's lightest preset is Series S (8 GB cards get it; user, 2026-12-16). It used to be Medium while Low and
# Series S stopped the game at start (title UI pool, fixed in vkx b231de4). Lighter than Series S is lower textures.
AUTO_FLOOR = "series_s"


def _preset_for(facts: CardFacts, cls: int) -> str:
    by_class = {90: "very_high", 80: "high", 75: "high", 70: "high", 65: "medium", 60: "medium"}.get(cls, "series_s")
    vram = facts.vram_mib or 8192
    if vram >= 23000:
        by_vram = "very_high"
    elif vram >= 15000:
        by_vram = "high"
    elif vram >= 11000:
        by_vram = "medium"
    elif vram >= 7500:
        by_vram = "series_s"
    else:
        by_vram = "low"
    # The card policy can raise the start (at least, never lower): 12 GB RTX 30 cards get Medium.
    least = card_policy.auto_default(facts.vendor, facts.model, "NATIV64_VKX_PRESET", facts.vram_mib) or AUTO_FLOOR
    return max(min(by_class, by_vram, key=PRESETS.index), AUTO_FLOOR, least, key=PRESETS.index)


# Setup: Auto's targets on the Play page: the frame rate the player wants to see and how many frames each rendered
# frame becomes with frame generation (1: none).
TARGET_FPS = (30, 40, 60, 120, 240)
SCALES = ("0.6666667", "0.58", "0.5")


@dataclass(frozen=True)
class FrameGen:
    """One frame generation amount the card can run: the switch Auto sets and its value."""
    amount: int
    switch: str
    value: str
    label: str


def _scale_for_rate(scale: str, rendered: float) -> str:
    """The base scale is for 60 rendered frames a second: lighter above 90, heavier at 40 and below."""
    i = SCALES.index(scale)
    if rendered > 90:
        i = min(i + 1, len(SCALES) - 1)
    elif rendered <= 40:
        i = max(i - 1, 0)
    return SCALES[i]


def _scale_for(cls: int, output: tuple[int, int]) -> str:
    height = output[1]
    if height <= 1200:
        return "0.58" if cls <= 50 else "0.6666667"
    if height <= 1600:
        return "0.6666667" if cls >= 70 else "0.58" if cls >= 60 else "0.5"
    return "0.6666667" if cls >= 90 else "0.58" if cls >= 80 else "0.5"


def choose(facts: CardFacts, output: tuple[int, int] | None, managed: set[str] | frozenset[str] = frozenset(MANAGED),
           step: int = 0, fps: int = 60, fg: FrameGen | None = None, upscaler: str | None = None) -> AutoChoice:
    """Auto's values for the card. `output` is the game's output size (None: assume 2560x1440); `managed`
    holds the MANAGED switches the launcher's table has; `step` makes them lighter (fit_step); `fps` is the
    frame rate to show and `fg` the frame generation to reach it with (None: none); `upscaler` the one to use
    (None: the card's own, DLSS or FSR)."""
    amount = fg.amount if fg else 1
    # The frame cap counts the game's own frames; frame generation multiplies them.
    cap = max(30, round(fps / amount))
    size = output or (2560, 1440)
    cls = card_class(facts)
    preset = _preset_for(facts, cls)
    values = {"NATIV64_VKX_PRESET": preset, "NATIV64_VKX_DLSS_FG": "off", "NATIV64_VKX_MOTION_FG": "off",
              "NATIV64_VKX_FRAME_RATE": str(cap), "NATIV64_VKX_DLSS_RR": "off", "NATIV64_VKX_DLSS_RR_PRETRANSP": "off",
              "NATIV64_VKX_TEXTURE_QUALITY": "", "NATIV64_VKX_ADAPTIVE_RES": "on"}
    scale = _scale_for_rate(_scale_for(cls, size), cap)
    if fg:
        values[fg.switch] = fg.value
    if upscaler:
        pass  # the launcher's pick (XeSS where the runner has it)
    else:  # the card's own (card policy: DLSS on NVIDIA, FSR 4 on RX 9000, else FSR 3.1)
        upscaler = card_policy.auto_default(facts.vendor, facts.model, "NATIV64_VKX_UPSCALER") or "fsr"
    # Card policy defaults next to the upscaler (ray reconstruction on RTX 50 with 12 GB and DLSS).
    for var in ("NATIV64_VKX_DLSS_RR", "NATIV64_VKX_DLSS_RR_PRETRANSP"):
        if v := card_policy.auto_default(facts.vendor, facts.model, var, facts.vram_mib,
                                         {"NATIV64_VKX_UPSCALER": upscaler}):
            values[var] = v
    values["NATIV64_VKX_UPSCALER"] = upscaler
    values["NATIV64_VKX_UPSCALER_SCALE"] = scale
    vram = facts.vram_mib or 8192
    if vram < 7000:
        values["NATIV64_VKX_TEXTURE_QUALITY"] = "low"
    elif vram < 11000:
        values["NATIV64_VKX_TEXTURE_QUALITY"] = "medium"
    values = {k: v for k, v in values.items() if k in managed}
    values, used = apply_step(values, step)
    preset = values.get("NATIV64_VKX_PRESET", preset)

    name = {"dlss": "DLSS", "fsr4": "FSR 4", "fsr": "FSR 3.1", "xess": "XeSS"}.get(upscaler, upscaler)
    parts = [f"{PRESET_LABELS[preset]} preset", f"{name} {SCALE_LABELS[scale]}"]
    if values.get("NATIV64_VKX_DLSS_RR") == "on":
        parts.append("ray reconstruction")
    if values.get("NATIV64_VKX_TEXTURE_QUALITY"):
        parts.append(f"{values['NATIV64_VKX_TEXTURE_QUALITY']} textures")
    if values.get("NATIV64_VKX_ADAPTIVE_RES") == "on":
        parts.append("adaptive resolution")
    if fg and values.get(fg.switch) == fg.value:
        parts.append(f"{fg.label} to {cap * amount} fps")
    else:
        parts.append(f"{cap} fps cap")
    card = describe(facts)
    summary = f"Auto: {', '.join(parts)}" + (f", for your {card}." if card else ".")
    if used:
        summary += (" One step lighter" if used == 1 else f" {used} steps lighter") + \
            ": a recent session ran short of video memory."
    return AutoChoice(values, summary, used)


def describe(facts: CardFacts) -> str:
    """"GeForce RTX 5070 with 12 GB", or what is known of it."""
    model = facts.model.removeprefix("NVIDIA ").removeprefix("AMD ")
    if facts.vram_mib:
        gib = round(facts.vram_mib / 1024)
        return f"{model} with {gib} GB" if model else f"card with {gib} GB"
    return model


def memory_note(values: dict[str, str], facts: CardFacts, output: tuple[int, int] | None) -> str:
    """A warning when Custom settings likely need more video memory than the card has; "" when they fit or
    the card's memory is unknown."""
    vram = facts.vram_mib
    if not vram:
        return ""
    preset = values.get("NATIV64_VKX_PRESET", "medium")
    rank = PRESETS.index(preset) if preset in PRESETS else PRESETS.index("medium")
    fg = values.get("NATIV64_VKX_DLSS_FG", "off") != "off" or values.get("NATIV64_VKX_MOTION_FG", "off") != "off"
    rr = values.get("NATIV64_VKX_DLSS_RR", "off") == "on"
    height = (output or (2560, 1440))[1]
    # How many steps over the preset the card's memory holds, with frame generation, ray reconstruction
    # and a 4K output each counting as one more.
    load = rank + fg + rr + (height > 1600)
    # 12 GB held Medium with ray reconstruction and frame generation, and lost the driver on PS5 Pro with both.
    room = (9 if vram >= 28000 else 7 if vram >= 23000 else 6 if vram >= 15000 else 4 if vram >= 11000
            else 3 if vram >= 9000 else 2 if vram >= 7000 else 1)
    if load <= room:
        return ""
    gib = round(vram / 1024)
    extras = [x for x, on in (("frame generation", fg), ("ray reconstruction", rr), ("4K", height > 1600)) if on]
    what = PRESET_LABELS.get(preset, preset) + "".join(f" with {e}" for e in extras[:1]) + \
        "".join(f" and {e}" for e in extras[1:])
    return (f"{what} may need more than the {gib} GB of video memory this card has. "
            "Long sessions can stutter or crash. Settings: Auto picks ones that fit.")


def output_size(value: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"(\d+)x(\d+)", value.strip())
    return (int(m[1]), int(m[2])) if m else None


# The output height a preset draws at with no Resolution set: Low and Series S take the Series S baseline (1080p),
# the others the Series X one (2160p).
PRESET_OUTPUT_HEIGHT = {"low": 1080, "series_s": 1080}


def preset_output_height(preset: str) -> int:
    return PRESET_OUTPUT_HEIGHT.get(preset, 2160)


# The tallest output Auto draws at on a card of class 60 or lower (RTX 3060, RTX 4060, RX 6700 XT): a 4K screen
# would otherwise put Medium back at 3840x2160 (bench RTX 3060 12 GB: 12.5 fps there, 21.2 fps at 1920x1080).
SLOW_CARD_OUTPUT_HEIGHT = 1080


def output_height_for(facts: CardFacts, preset: str) -> int:
    """The tallest output Auto's Screen draws at: the preset's own, and 1080 on slower cards."""
    height = preset_output_height(preset)
    return min(height, SLOW_CARD_OUTPUT_HEIGHT) if card_class(facts) <= 60 else height


def game_screen(screens: Iterable[tuple[int, int, float]]) -> tuple[int, int] | None:
    """The screen the game most likely opens on, from (width, height, device pixel ratio) per screen, sizes in
    desktop units: the largest by desktop area (not Qt's primary, which can be a small side panel: a 2560x720 strip
    beside a 3440x1440 monitor made Auto draw at 1920x1080), as its size in device pixels; None without one."""
    found = [(w, h, r) for w, h, r in screens if w > 0 and h > 0 and r > 0]
    if not found:
        return None
    w, h, r = max(found, key=lambda s: s[0] * s[1])
    return round(w * r), round(h * r)


def fit_output(screen: tuple[int, int], sizes: Iterable[str], max_height: int = 2160) -> str:
    """Resolution for Auto's "Screen": the largest listed size of the screen's shape that fits on it and is no
    taller than `max_height` (the preset's own output), else the largest such 16:9 size, else 1920x1080. Left unset,
    the game keeps its preset's own output size (3840x2160 from Medium up), which costs a 1080p or 1440p screen most
    of its frame rate (bench RTX 3060, Medium: 12.5 fps unset, 21.2 fps at 1920x1080); never above it, as Series S on
    a 4K screen went from 22 to 13 fps at 3840x2160."""
    w, h = screen[0], min(screen[1], max_height)
    found = [s for s in map(output_size, sizes) if s and s[0] <= w and s[1] <= h]
    same = [s for s in found if abs(s[0] / s[1] - screen[0] / screen[1]) < 0.02]
    wide = [s for s in found if abs(s[0] / s[1] - 16 / 9) < 0.02]
    best = max(same or wide, key=lambda s: s[0] * s[1], default=(1920, 1080))
    return f"{best[0]}x{best[1]}"


@lru_cache(maxsize=8)
def nvidia_vram_mib(address: str) -> int:
    """The card's memory as nvidia-smi gives it (0 if it cannot)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    want = address.lower()[-7:]  # "01:00.0": nvidia-smi pads the domain to 8 digits
    rows = [line.split(",") for line in out.splitlines() if "," in line]
    for bus, mib in rows:
        if bus.strip().lower().endswith(want) and mib.strip().isdigit():
            return int(mib)
    return 0


def table_vram_mib(model: str) -> int:
    m = re.search(r"RTX (\d{4})( Ti)?", model)
    if not m:
        return 0
    return NVIDIA_VRAM_MIB.get(m[1] + (m[2] or ""), NVIDIA_VRAM_MIB.get(m[1], 0))


# Adaptive resolution: vkx measures the GPU's time per frame and logs, each minute and at the end, the render scale that
# would have held the frame-rate budget (`suggest=`) for the upscaler mode's own scale (`ceiling=`). The game sizes its
# render targets once, so the launcher starts the next run at that scale (NATIV64_VKX_ADAPTIVE_RES_START).
# vkx's log puts a count (n=2, n=3 ...) before the text of a line it has logged before.
ADAPTIVE_SUMMARY = re.compile(rb"gfx\.adaptive_res\s+(?:n=\d+ )?what=summary [^\n]*?\bsuggest=(\d\.\d{1,6}) [^\n]*?"
                              rb"\bceiling=(\d\.\d{1,6}) samples=(\d{1,12})\b")
ADAPTIVE_MIN_SAMPLES = 240  # two minutes of play at a sample each half second
ADAPTIVE_STEP = 0.025
_TAIL = 4 << 20


def _last_summary(log: Path) -> tuple[float, float, int] | None:
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - _TAIL))
            tail = f.read(_TAIL)
    except OSError:
        return None
    found = ADAPTIVE_SUMMARY.findall(tail)
    if not found:
        return None
    suggest, ceiling, samples = found[-1]
    return float(suggest), float(ceiling), int(samples)


def last_suggestion(logs: Iterable[Path], ceiling: float) -> float | None:
    """The scale the newest run with two minutes of play suggests, if it ran at the same upscaler mode (`ceiling`)
    and the suggestion is below it; None otherwise. `logs`: title.log files, newest first."""
    for log in logs:
        found = _last_summary(log)
        if found is None or found[2] < ADAPTIVE_MIN_SAMPLES:
            continue  # no adaptive resolution, or too short to say
        suggest, ran_ceiling, _ = found
        # Suggestions come in steps of 0.025: one step under a mode's own scale (0.65 for Quality's 0.667) is the
        # mode's own size.
        if abs(ran_ceiling - ceiling) > 0.02 or suggest > ceiling - ADAPTIVE_STEP:
            return None
        return suggest
    return None


# Memory fit: vkx says whether a session's video memory fit (memory.fit lines, kept even without diagnostics). Auto
# runs one preset lighter (then lower textures) after a session that ran short, and one heavier after a long session
# with room to spare, never back into a step that ran short in the last two weeks. The game rebuilds its render
# targets for these settings, so changes wait for the next start.
MEMORY_SHORT = re.compile(rb"memory\.fit\s+(?:n=\d+ )?what=short\b")
MEMORY_SUMMARY = re.compile(rb"memory\.fit\s+(?:n=\d+ )?what=summary when=\w+ seconds=\d+ short_episodes=(\d+) "
                            rb"short_s=\d+ min_headroom_mib=\d+ budget_mib=\d+ verdict=(lower|keep|raise)\b")
FIT_HEADER = re.compile(r"^# auto setup: card=(.+) step=(\d{1,2})$", re.M)
FIT_MEMORY_DAYS = 14
FIT_MAX_STEP = len(PRESETS)  # every preset down to Series S, then low textures (more is harmless)


def fit_key(facts: CardFacts) -> str:
    return f"{facts.model}/{facts.vram_mib}"


def fit_header(facts: CardFacts, step: int) -> str:
    """The run.env header line that says a run ran under Auto, on which card and at which step."""
    return f"auto setup: card={fit_key(facts)} step={step}"


def run_memory(log: Path) -> str | None:
    """What the run's memory.fit lines say: "lower" (it ran short), "keep", "raise" (room to spare), or None (no
    lines: an older vkx, or a run that ended in its first minute)."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - _TAIL))
            tail = f.read(_TAIL)
    except OSError:
        return None
    # A run that crashed after running short may not have reached its next summary.
    if MEMORY_SHORT.search(tail):
        return "lower"
    found = MEMORY_SUMMARY.findall(tail)
    if not found:
        return None
    episodes, verdict = found[-1]
    return "lower" if int(episodes) else verdict.decode()


@dataclass(frozen=True)
class FitRun:
    when: float  # the run's title.log time
    key: str  # fit_key of its card
    step: int  # the step it ran at
    memory: str | None  # run_memory


def fit_step(runs: Iterable[FitRun], key: str, now: float) -> tuple[int, str | None]:
    """The step for the next run on the card `key`, and what the newest such run said: the runs of the last two weeks
    under Auto replayed oldest first."""
    since = now - FIT_MEMORY_DAYS * 86400
    step, last = 0, None
    short_at: dict[int, float] = {}
    for r in sorted((r for r in runs if r.key == key and r.when >= since), key=lambda r: r.when):
        last = r.memory
        if r.memory == "lower":
            short_at[r.step] = r.when
            step = min(r.step + 1, FIT_MAX_STEP)
        elif r.memory == "raise" and r.step > 0 and (r.step - 1) not in short_at:
            step = r.step - 1
        else:
            step = r.step
    return step, last


def apply_step(values: dict[str, str], step: int) -> tuple[dict[str, str], int]:
    """Auto's values made `step` steps lighter: the preset one lower each step down to AUTO_FLOOR, then low textures. Returns the values
    and the steps that changed something."""
    if step <= 0 or "NATIV64_VKX_PRESET" not in values:
        return values, 0
    out = dict(values)
    at = PRESETS.index(out["NATIV64_VKX_PRESET"])
    down = min(step, max(0, at - PRESETS.index(AUTO_FLOOR)))
    out["NATIV64_VKX_PRESET"] = PRESETS[at - down]
    levels = ("low", "medium", "high", "ultra")
    texture = out.get("NATIV64_VKX_TEXTURE_QUALITY", "")
    if texture in levels:
        out["NATIV64_VKX_TEXTURE_QUALITY"] = levels[max(0, levels.index(texture) - step)]
    used = down
    if step > down and "NATIV64_VKX_TEXTURE_QUALITY" in out and out["NATIV64_VKX_TEXTURE_QUALITY"] != "low":
        out["NATIV64_VKX_TEXTURE_QUALITY"] = "low"
        used += 1
    return out, used


# Cached textures (the runner's inflate store, inflate_store.py): Auto turns it on where unpacking costs the most,
# on processors with few cores, and only with room on the disk that holds the store.
TEXTURE_STORE_MAX_CORES = 8
TEXTURE_STORE_MIN_FREE = 30 << 30


@lru_cache(maxsize=8)
def physical_cores(cpu_root: Path = Path("/sys/devices/system/cpu"), cpu_count: int | None = None) -> int:
    """Physical cores: distinct (package, die, core) of the online processors' topology. Without topology,
    the logical processors halved, or all of them when SMT is reported off."""
    cores = set()
    for cpu in cpu_root.glob("cpu[0-9]*"):
        topo = cpu / "topology"

        def read(name: str) -> str:
            try:
                return (topo / name).read_text().strip()
            except OSError:
                return ""
        core = read("core_id")
        if core:
            cores.add((read("physical_package_id"), read("die_id"), core))
    if cores:
        return len(cores)
    logical = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    try:
        smt = (cpu_root / "smt" / "active").read_text().strip()
    except OSError:
        smt = "1"
    return logical if smt == "0" else max(1, logical // 2)


@dataclass(frozen=True)
class TextureStoreAuto:
    on: bool
    why: str  # "8 cores", "12 cores", "8 cores, only 20 GB free"


def texture_store_auto(cores: int, free: int | None) -> TextureStoreAuto:
    """Auto's choice for cached textures: on with TEXTURE_STORE_MAX_CORES physical cores or fewer, unless the
    store's disk has less than TEXTURE_STORE_MIN_FREE free (`free` None: not known, not held against it)."""
    if cores > TEXTURE_STORE_MAX_CORES:
        return TextureStoreAuto(False, f"{cores} cores")
    if free is not None and free < TEXTURE_STORE_MIN_FREE:
        return TextureStoreAuto(False, f"{cores} cores, only {free >> 30} GB free")
    return TextureStoreAuto(True, f"{cores} cores")
