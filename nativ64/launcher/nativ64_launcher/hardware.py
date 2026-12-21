"""The hardware report: `nativ64-run --check --hardware` for the card a run would use.

The runner makes a temporary Vulkan device (no window, no game) and prints what the card offers and what vkx would
choose on it, one `key=value` per line: card, heaps, memory types, the frame arena's layout, queue families, the
queues vkx uses and the features it checks. The Hardware page shows it; the issue report attaches the last one.
The last report is kept in the state folder with the card name and the runner's modification time, and asked again
when either changes."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

CACHE_NAME = "hardware-report.txt"
HEADER = "# nativ64 hardware report"


@dataclass
class Report:
    card: dict[str, str] = field(default_factory=dict)
    heaps: list[dict[str, str]] = field(default_factory=list)
    types: list[dict[str, str]] = field(default_factory=list)
    memory: dict[str, str] = field(default_factory=dict)
    families: list[dict[str, str]] = field(default_factory=list)
    queues: dict[str, str] = field(default_factory=dict)
    features: list[tuple[str, str]] = field(default_factory=list)
    vkx: dict[str, str] = field(default_factory=dict)
    gpus: list[dict[str, str]] = field(default_factory=list)  # every Vulkan device: index, name, type, pci


def _fields(value: str) -> dict[str, str]:
    """`size_mib=12288 device_local=1` as a dict."""
    out = {}
    for part in value.split():
        k, sep, v = part.partition("=")
        if sep:
            out[k] = v
    return out


def parse(text: str) -> Report:
    """The report's lines in sections. Unknown keys are skipped, so a newer runner still shows."""
    r = Report()
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        group, _, name = key.partition(".")
        if group == "card":
            r.card[name] = value
        elif group in ("heap", "type", "family") and name.isdigit():
            row = {"index": name, **_fields(value)}
            {"heap": r.heaps, "type": r.types, "family": r.families}[group].append(row)
        elif group == "memory":
            r.memory[name] = value
        elif group == "queues":
            r.queues[name] = value
        elif group == "feature":
            r.features.append((name, value))
        elif group == "vkx":
            r.vkx[name] = value
        elif group == "gpu":
            index, _, what = name.partition(".")
            if index.isdigit():
                while len(r.gpus) <= int(index):
                    r.gpus.append({"index": str(len(r.gpus))})
                r.gpus[int(index)][what or "name"] = value
    return r


def mib_text(mib: str | int) -> str:
    try:
        n = int(mib)
    except (TypeError, ValueError):
        return "?"
    return f"{n / 1024:.1f} GB" if n >= 1024 else f"{n} MB"


def arena_sentence(r: Report) -> str:
    """Where the game's per-frame data lives, in plain words."""
    mode, reason = r.memory.get("frame_arena", ""), r.memory.get("frame_arena_reason", "")
    if mode == "rebar":
        return "Frame data lives in video memory the CPU can write directly (Resizable BAR)."
    if mode == "sysmem_twin":
        why = {
            "rebar_not_exportable": "this driver can't share Resizable BAR memory the way vkx needs",
            "small_bar": "the card's Resizable BAR window is small",
            "no_rebar": "Resizable BAR is off or not offered",
        }.get(reason, "Resizable BAR can't be used")
        return f"Frame data lives in system memory, because {why}. It works, but costs some speed."
    if mode == "unified":
        return "This GPU shares the computer's memory, so frame data lives in system memory."
    if mode == "none":
        return "This driver offers no memory type vkx can use for frame data: the game can't start on it."
    return ""


def queue_sentence(r: Report) -> str:
    q = r.queues
    count = q.get("count", "?")
    compute = q.get("compute_family", "none")
    lanes = (f"one queue for graphics and {int(count) - 1} on compute family {compute}"
             if compute != "none" and count.isdigit() and int(count) > 1 else
             f"{count} queue{'s' if count != '1' else ''} on the graphics family")
    text = f"vkx uses family {q.get('universal_family', '?')}: {lanes}."
    if q.get("transfer_family", "none") != "none":
        text += f" Memory copies use transfer family {q['transfer_family']}."
    return text


LABELS = {"nv_low_latency": "NVIDIA low latency (Reflex)", "amd_anti_lag": "AMD Anti-Lag",
          "nv_raw_access_chains": "NVIDIA raw access chains", "external_memory_fd": "External memory (fd)",
          "external_memory_dma_buf": "External memory (dma-buf)", "shader_float16": "Shader float16",
          "shader_int16": "Shader int16", "shader_int64": "Shader int64", "shader_float64": "Shader float64",
          "image_int64_atomics": "Image int64 atomics"}


def feature_label(name: str) -> str:
    return LABELS.get(name) or name.replace("_", " ").capitalize()


def ask(binary: Path, gpu: str, env: dict[str, str] | None = None, timeout: float = 30) -> tuple[str, str]:
    """(the report, "") or ("", why there is none)."""
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        return "", f"the runner is not built ({binary})"
    run_env = {**os.environ, **(env or {})}
    if gpu:
        run_env["NATIV64_GPU"] = gpu
    else:
        run_env.pop("NATIV64_GPU", None)
    try:
        r = subprocess.run([binary, "--check", "--hardware"], env=run_env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                           timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "", f"the runner did not answer ({e})"
    if r.returncode != 0 or "card.name=" not in r.stdout:
        why = next((ln.removeprefix("nativ64-run: ") for ln in r.stderr.splitlines() if ln.startswith("nativ64-run:")),
                   "")
        return "", why or "this runner has no hardware report (build a newer one)"
    return r.stdout, ""


def gpu_pick(gpu: dict[str, str], gpus: list[dict[str, str]]) -> str:
    """What to ask the runner for this card: its name, or `pci:ADDRESS` when another card has the same name."""
    same = sum(1 for g in gpus if g.get("name") == gpu.get("name"))
    return f"pci:{gpu['pci']}" if same > 1 and gpu.get("pci") else gpu.get("name", "")


def gpu_label(gpu: dict[str, str]) -> str:
    """"NVIDIA GeForce RTX 3060 (discrete, 0000:02:00.0)"."""
    extra = ", ".join(x for x in (gpu.get("type", ""), gpu.get("pci", "")) if x)
    return f"{gpu.get('name', '?')} ({extra})" if extra else gpu.get("name", "?")


def stamp(binary: Path) -> int:
    try:
        return binary.stat().st_mtime_ns
    except OSError:
        return 0


def cache_key(gpu: str, binary: Path) -> str:
    return f"gpu={gpu.strip()} runner={stamp(binary)}"


def load(state: Path, key: str | None = None) -> str:
    """The kept report (its key line dropped), or "": with `key`, only when it matches."""
    try:
        text = (state / CACHE_NAME).read_text(errors="replace")
    except OSError:
        return ""
    first, _, rest = text.partition("\n")
    if not first.startswith(HEADER):
        return ""
    if key is not None and first != f"{HEADER} {key}":
        return ""
    return rest


def save(state: Path, key: str, text: str) -> None:
    try:
        state.mkdir(parents=True, exist_ok=True)
        tmp = state / (CACHE_NAME + ".tmp")
        tmp.write_text(f"{HEADER} {key}\n{text}")
        tmp.replace(state / CACHE_NAME)
    except OSError:
        pass
