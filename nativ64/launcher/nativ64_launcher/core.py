"""One object over everything the GUI and the CLI use."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from functools import cache
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from . import __version__
from . import compose as comp
from . import (autosetup, bus, card_policy, dependencies, game_edits, hardware, history, inflate_store,
               kernel_log, mods, paths as paths_mod, shader_cache)
from .history import Cache
from .prepare import PrepareError, PrepareRecord, Preparer
from .runs import RunError, RunRecord, Runner
from .cards import LABELS as CARD_LABELS
from .cards import Device as CardDevice
from .settings import Presets, Store, Table, ingame_menu, load_table, presets_file


# How a checkout builds the runner (README's "Build from source" has the whole of it).
RUNNER_BUILD = "./build.sh (see the README's \"Build from source\")"
VKX_LABEL = "vkx: the shared port's Vulkan renderer"
NO_VKX_RUNNER = "the runner was built without vkx"


def native_provider_dirs(binary: Path) -> dict[str, str]:
    """Only a trusted install beside the launcher runner, never the game or current directory."""
    if not binary.is_absolute() or binary.is_symlink():
        return {}
    lib = binary.parent / "lib"
    if lib.is_symlink():
        return {}
    result = {}
    for key, name in (("NATIV64_VKX_D4R_DIR", "d4r"), ("NATIV64_VKX_RADEON_FG_DIR", "radeon-fg")):
        folder = lib / name
        if key not in os.environ and not folder.is_symlink() and (folder / "SHA256SUMS").is_file():
            result[key] = str(folder)
    return result


def runner_answer(binary: Path) -> tuple[int, str, str]:
    """`nativ64-run --check --engines`: (exit code, its output, why there is none)."""
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        return -1, "", f"the runner is not built ({binary})"
    try:
        r = subprocess.run([binary, "--check", "--engines"], env={**os.environ, **native_provider_dirs(binary)},
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, errors="replace", timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", f"the runner did not answer ({e})"
    if r.returncode and dependencies.detect(r.stderr):
        return r.returncode, r.stderr, "the runner could not load its runtime libraries"
    return r.returncode, r.stdout, ""


def vkx_of(answer: tuple[int, str, str]) -> tuple[bool, str]:
    """Whether the runner's answer says it can start vkx, and why not when it cannot."""
    code, out, why = answer
    if why:
        return False, why
    line = next((ln for ln in out.splitlines() if ln.startswith("engines:")), None)
    if code != 0 or line is None or "vkx" not in line.removeprefix("engines:").split():
        return False, NO_VKX_RUNNER
    return True, ""


def dlssnr_of(answer: tuple[int, str, str]) -> tuple[str | None, str]:
    """DLSS 5's nvngx_dlssnr.dll as the runner finds it with no file set (its `vkx dlss-nr:` line):
    (the path, "") or (None, where it looked). A runner without the line: (None, "")."""
    line = next((ln for ln in answer[1].splitlines() if ln.startswith("vkx dlss-nr:")), None)
    if line is None:
        return None, ""
    rest = line.removeprefix("vkx dlss-nr:").strip()
    if rest.startswith("none"):
        return None, rest.removeprefix("none").strip().strip("()")
    return rest, ""


DLSSNR_VAR = "NATIV64_VKX_DLSS_NR_DLL"


def nativ64_data_dir(env: dict[str, str] | None = None) -> Path:
    """nativ64's own data folder, where the runner looks for its files: $XDG_DATA_HOME (absolute
    only) or ~/.local/share, then nativ64."""
    env = os.environ if env is None else env
    xdg = env.get("XDG_DATA_HOME") or ""
    base = Path(xdg) if xdg.startswith("/") else Path(env.get("HOME") or os.path.expanduser("~")) / ".local/share"
    return base / "nativ64"


def shown_path(path: str, env: dict[str, str] | None = None) -> str:
    """A path as the launcher shows it: inside nativ64's data folder, the part after it; elsewhere
    with the home folder and the user's name masked (paths.mask_user)."""
    try:
        return str(Path(path).relative_to(nativ64_data_dir(env)))
    except ValueError:
        env = os.environ if env is None else env
        return paths_mod.mask_user(path, env.get("HOME"))


def dlssnr_label(found: tuple[str | None, str], env: dict[str, str] | None = None) -> str:
    """The "Not set" choice of the Neural rendering file, with what the runner would use."""
    path, looked = found
    if path:
        return f"Found: {shown_path(path, env)}"
    return "Not set: no nvngx_dlssnr.dll found" if looked else "Not set"


def find_runner(paths: paths_mod.Paths, composed: comp.Composed) -> tuple[Path, str]:
    """The nativ64-run a run starts, and where it comes from. A NATIV64_RUN in the extra line
    is the user's own pick. Raises RunError, with how to build it, if it is missing."""
    if composed.source.get("NATIV64_RUN") == "extra":
        path, why = Path(composed.set["NATIV64_RUN"]), "NATIV64_RUN in the extra line"
    else:
        path, why = paths.runner_binary, "the launcher's checkout"
    if path.is_file() and os.access(path, os.X_OK):
        return path, why
    no = "not executable" if path.is_file() else "not there"
    raise RunError(f"The runner {path} ({why}) is {no}.\nBuild it in {paths.repo.parent} with {RUNNER_BUILD}.")


def controller_env(deps: Path, binary: Path, env: dict[str, str]) -> dict[str, str]:
    """Use the packaged run wrapper's library order, including its system-only switch."""
    policy = env.get("NATIV64_SYSTEM_LIBS")
    if not deps.is_dir() or policy == "1":
        return env
    if policy != "0":
        probe = subprocess.run(["ldd", binary], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", timeout=10)
        if "not found" not in probe.stdout:
            return env
    inherited = env.get("LD_LIBRARY_PATH")
    return {**env, "LD_LIBRARY_PATH": str(deps) + (os.pathsep + inherited if inherited else "")}


@cache
def version_label() -> str:
    """This launcher's release, with the commit when it runs from a git checkout that tracks it
    ("1.7.1+a7b3c9f"): a build from source says so. Packages have no checkout and say "1.7.1"."""
    here = Path(__file__).resolve().parent
    try:
        tracked = subprocess.run(["git", "-C", str(here), "ls-files", "--error-unmatch", "__init__.py"],
                                 capture_output=True, text=True, timeout=5)
        head = subprocess.run(["git", "-C", str(here), "rev-parse", "--short=7", "HEAD"],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return __version__
    commit = head.stdout.strip()
    if tracked.returncode == 0 and head.returncode == 0 and re.fullmatch(r"[0-9a-f]{7,40}", commit):
        return f"{__version__}+{commit}"
    return __version__


def run_header(composed: comp.Composed, binary: Path, why: str) -> comp.Composed:
    """run.env's header lines of a run (compose.py has put the binary in NATIV64_RUN), and the
    release vkx's performance overlay names (NATIV64_VERSION)."""
    composed.header += [f"engine: {VKX_LABEL}", f"engine binary: {binary} ({why})"]
    composed.set["NATIV64_VERSION"] = version_label()
    composed.source["NATIV64_VERSION"] = "launcher"
    if "NATIV64_VERSION" in composed.unset:
        composed.unset.remove("NATIV64_VERSION")
    return composed


PAD_PREFERENCE = "NATIV64_PAD_PREFERRED"


def vkx_cache_note(cache: Path | None) -> str:
    """What vkx's pipeline store holds, for the Play page's Shaders line (its folder's files: a
    few, so cheap to read each second)."""
    if cache is None:
        return "The pipeline cache is off, so each run builds its shaders again."
    try:
        size = sum(f.stat().st_size for f in cache.iterdir() if f.is_file())
    except OSError:
        size = 0
    return f"{size / 2**30:.1f} GiB cached." if size else "Nothing cached yet."


@dataclass(frozen=True)
class Pad:
    key: str
    group: str
    category: str
    automatic: bool
    reason: str
    location: str = ""

    @property
    def usable(self) -> bool:
        return self.category != "diagnostic-only"

    @property
    def label(self) -> str:
        backend, ids, _, name = self.key.split("/", 3)
        status = "auto-picked" if self.automatic else self.category
        if not self.usable:
            status += f"; {self.reason}"
        port = f", {self.location}" if self.location else ""
        return f"{name} ({ids}, {backend}{port}; {status})"


def picker_rows(output: str, show_all: bool) -> list[Pad]:
    inventory = []
    for line in output.splitlines():
        fields = line.split("\t")
        if len(fields) != 6 or fields[0] != "PAD":
            continue
        _, category, auto, group, key, reason = fields
        # Older runners reported only usable=yes/no. Don't save their rejected rows.
        category = {"yes": "automatic", "no": "diagnostic-only"}.get(category, category)
        if len(key.split("/", 3)) == 4 and category in ("automatic", "explicit-only", "diagnostic-only"):
            inventory.append(Pad(key, group, category, auto == "yes", reason))

    keys = Counter(p.key for p in inventory)
    names = Counter(p.key.split("/", 3)[3] for p in inventory)
    rows = []
    groups = set()
    chosen_groups = {p.group for p in inventory if p.automatic and p.group}
    for pad in inventory:
        _, _, location, name = pad.key.split("/", 3)
        if keys[pad.key] > 1:
            pad = replace(pad, category="diagnostic-only", reason="no distinct saved key")
        if names[name] > 1 and location:
            pad = replace(pad, location=location.removeprefix("usb-"))
        if not show_all and not pad.automatic and (
            pad.category != "automatic" or pad.group and pad.group in groups | chosen_groups
        ):
            continue
        rows.append(pad)
        groups.add(pad.group)
    return rows


def _stamp(path: Path) -> tuple[float, int]:
    try:
        st = path.stat()
    except OSError:
        return (0.0, 0)
    return (st.st_mtime, st.st_size)


_SCREEN_PROBE = ("from PySide6.QtGui import QGuiApplication as A\n"
                 "a = A([])\n"
                 "for s in a.screens(): print(s.size().width(), s.size().height(), s.devicePixelRatio())")


def parse_screens(text: str) -> list[tuple[int, int, float]]:
    """_SCREEN_PROBE's lines: width, height (desktop units) and device pixel ratio of each screen."""
    screens = []
    for line in text.splitlines():
        parts = line.split()
        try:
            if len(parts) == 3:
                screens.append((int(parts[0]), int(parts[1]), float(parts[2])))
        except ValueError:
            continue
    return screens


def probe_display_size() -> tuple[int, int] | None:
    """The game's screen size for the command line, which has no window (autosetup.game_screen): Qt asked in a
    child process (a missing display aborts Qt), only when a display is set."""
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")) or \
            os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return None
    try:
        out = subprocess.run([sys.executable, "-c", _SCREEN_PROBE], capture_output=True, text=True, timeout=15,
                             check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return autosetup.game_screen(parse_screens(out))


@dataclass
class TextureStore:
    """Cached textures for the next run (Core.texture_store)."""
    folder: Path | None
    on: bool
    state: str  # "On (Auto: 8 cores)", "Off", ...
    source: str  # auto | you | extra
    max_bytes: int


class Core:
    def __init__(self, paths: paths_mod.Paths | None = None, runner: Runner | None = None,
                 table: Table | None = None, preparer: Preparer | None = None):
        self.paths = paths or paths_mod.load()
        self.table = table or load_table()
        configured = [v for v, label in CARD_LABELS.items() if self.paths.cards.get(v, label) != label]
        vendor = self.paths.detected.sole_vendor()
        if not self.paths.detected.devices and len(configured) == 1:
            vendor = configured[0]
        self.has_gpu = bool(self.paths.detected.devices or configured)
        if table is None and vendor:
            self.table.by_id(comp.CARD_ID).default = vendor
        self.store = Store(self.table, self.paths.victory_settings, self.paths.own_settings)
        self.store.auto_values = lambda: self.auto_choice().values
        # The size of the screen the game opens on, when the GUI knows it: Auto's output size without a
        # Resolution setting.
        self.display_size: tuple[int, int] | None = None
        self.vram_probe: Callable[[str], int] = autosetup.nvidia_vram_mib
        self._fit_cache: dict[str, tuple] = {}  # run folder -> (file stamps, FitRun or None)
        from .owner_addons import visible_table
        self.table = self.store.table = visible_table(self.table, self.paths)
        self._presets: Presets | None = None
        self._answer: tuple[int, str, str] | None = None
        self.runner = runner or Runner(self.paths)
        self.preparer = preparer or Preparer(self.paths)
        self.preparer.card = self.card  # and its stamp's card the chosen card
        self.preparer.vkx_cache = self.vkx_pipeline_cache
        self.preparer.card_ids = self.card_pci_ids
        self.cache = Cache(self.paths.own_state / "history-cache.json")
        # The Saves page's in-game edits (Edit in game): for the next Play only, never saved to a file.
        self.edits = game_edits.Edits()

    # The runner

    def runner_answer(self) -> tuple[int, str, str]:
        """The runner's `--check --engines` answer (asked once)."""
        if self._answer is None:
            self._answer = runner_answer(self.paths.runner_binary)
        return self._answer

    def hardware_gpu(self) -> str:
        """The card name a run would pass the runner (NATIV64_GPU), "" for its default."""
        try:
            return self.compose().set.get("NATIV64_GPU", "").strip()
        except Exception:  # noqa: BLE001 - a broken setting must not hide the Hardware page
            return ""

    def hardware_report(self, refresh: bool = False, pick: str | None = None) -> tuple[str, str]:
        """The hardware report for that card (hardware.py): (text, "") or ("", why). Kept per card name and
        runner build; `refresh` asks the runner again. `pick`: another card of the system (a name or pci:ADDRESS),
        asked each time and not kept (the kept report is the one issue reports carry). Runs the runner: call it
        off the window's thread."""
        binary = self.paths.runner_binary
        if pick is not None:
            return hardware.ask(binary, pick, native_provider_dirs(binary))
        gpu = self.hardware_gpu()
        key = hardware.cache_key(gpu, binary)
        if not refresh and (kept := hardware.load(self.paths.state, key)):
            return kept, ""
        text, why = hardware.ask(binary, gpu, native_provider_dirs(binary))
        if text:
            hardware.save(self.paths.state, key, text)
        return text, why

    def interpolators(self, provider: str, card: str, gpu: str | None = None) -> set[str]:
        code, output, _ = self.runner_answer()
        lines = output.splitlines() if code == 0 else []
        enabled = {"off"}
        model = self.paths.card_name(card) if gpu is None else gpu
        fsr = provider in {"fsr", "fsr4", "2", "xess", "d4r"}
        if fsr:
            enabled.add("on")
            if "vkx radeon-fg: files" in lines and card_policy.offers(card, model, "NATIV64_VKX_MOTION_FG", "radeon"):
                enabled.add("radeon")
            if "vkx amd-fg: available" in lines:
                enabled.add("amd")
        if (fsr or provider in {"dlss", "1"}) and "vkx xefg: available" in lines:
            enabled.add("xefg")
        if (fsr or provider in {"dlss", "1"}) and "vkx anr: available" in lines:
            if card_policy.offers(card, model, "NATIV64_VKX_MOTION_FG", "anr"):
                enabled.update(comp.ANR_MODES)
        return enabled

    def external_upscalers(self, card: str) -> set[str]:
        code, output, _ = self.runner_answer()
        lines = output.splitlines() if code == 0 else []
        providers = set()
        if "vkx xess: available" in lines:
            providers.add("xess")
        if "vkx d4r: files" in lines and card_policy.offers(card, self.paths.card_name(card), "NATIV64_VKX_UPSCALER", "d4r"):
            providers.add("d4r")
        return providers

    def vkx_dlssnr(self) -> tuple[str | None, str]:
        """DLSS 5's file as the runner finds it with none set ([`dlssnr_of`])."""
        return dlssnr_of(self.runner_answer())

    def vkx_dlssnr_note(self, values: dict[str, str]) -> str:
        """One line when vkx's neural rendering is on and the runner finds no file for it."""
        if values.get("NATIV64_VKX_DLSS_NR", "off") != "on" or values.get(DLSSNR_VAR, ""):
            return ""
        path, looked = self.vkx_dlssnr()
        if path or not looked:
            return ""
        return (f"DLSS neural rendering is on, but no nvngx_dlssnr.dll is in {paths_mod.mask_user(looked)}. "
                "Put the file there or type its path in Neural rendering file.")

    def vkx_pipeline_cache(self) -> Path | None:
        """vkx's pipeline cache folder, by the runner's rule (nativ64-vkx settings.rs
        pipeline_cache_dir): NATIV64_VKX_PIPELINE_CACHE (off, or a folder), else
        $XDG_CACHE_HOME (absolute only) or ~/.cache, then nativ64/vkx-pipelines."""
        env = self.compose().environ(os.environ)
        chosen = (env.get("NATIV64_VKX_PIPELINE_CACHE") or "").strip()
        if chosen == "off":
            return None
        if chosen:
            return Path(chosen)
        xdg = env.get("XDG_CACHE_HOME") or ""
        if xdg.startswith("/"):
            base = Path(xdg)
        elif (env.get("HOME") or "").strip():
            base = Path(env["HOME"]) / ".cache"
        else:
            return None
        return base / "nativ64/vkx-pipelines"

    # Physical processor cores, for Auto's cached textures rule (tests set it).
    cpu_cores: Callable[[], int] = staticmethod(autosetup.physical_cores)

    def texture_store_auto(self, values: dict[str, str] | None = None) -> autosetup.TextureStoreAuto:
        """Auto's choice for cached textures: the cores, and the free space where the store goes."""
        del values  # the folder comes from Maintenance > Folders, not a switch (compose calls this: no compose here)
        where = self.paths.folders.get("textures") or inflate_store.folder(dict(os.environ))
        return autosetup.texture_store_auto(self.cpu_cores(), inflate_store.free_bytes(where) if where else None)

    def texture_store(self) -> TextureStore:
        """Cached textures as the next run gets them: the folder, on or off, and where that comes from."""
        c = self.compose()
        env = c.environ(os.environ)
        chosen = (self.store.values().get(inflate_store.VAR) or "").strip()
        on = inflate_store.is_on(env)
        if c.source.get(inflate_store.VAR) == "auto" or (not chosen and c.source.get(inflate_store.VAR) is None):
            auto = self.texture_store_auto()
            state = f"{'On' if auto.on else 'Off'} (Auto: {auto.why})"
            source = "auto"
        else:
            state = "On" if on else "Off"
            source = "extra" if c.source.get(inflate_store.VAR) == "extra" else "you"
        return TextureStore(inflate_store.folder(env), on, state, source, inflate_store.max_bytes(env))

    def delete_texture_store(self, where: Path | None = None) -> int:
        """Deletes cached textures (the current folder, or `where`); the bytes freed. Refused while a run is up."""
        if self.run_up():
            raise PrepareError("Wait for the game to end before deleting cached textures.")
        where = where or self.texture_store().folder
        return inflate_store.delete(where) if where else 0

    def last_texture_counts(self) -> inflate_store.RunCounts | None:
        """The newest run's cached textures counts, from its log (None: no run used them)."""
        for d in history.run_dirs(self.paths.runs)[:1]:
            try:
                with open(d / "title.log", "rb") as f:
                    f.seek(0, os.SEEK_END)
                    f.seek(max(0, f.tell() - (4 << 20)))
                    return inflate_store.run_counts(f.read().decode("utf-8", "replace"))
            except OSError:
                return None
        return None

    def vkx_note(self) -> str:
        """One line when the runner answers but was built without vkx, for the Play page and the run's notes. A
        missing card, a missing runner and missing libraries each have their own line elsewhere."""
        ok, why = vkx_of(self.runner_answer())
        return "" if ok or why != NO_VKX_RUNNER else "This runner was built without vkx, so the game cannot start."

    @property
    def presets(self) -> Presets:
        """The profile list: the user's presets and the built-in profiles."""
        if self._presets is None:
            self._presets = Presets(presets_file(self.paths.config))
        return self._presets

    def visible_presets(self, card: str) -> list[str]:
        """Check resolved built-ins against the card and the installed runner.

        Load clears Extra, so use the selected card's configured name here. Keep
        user presets editable even when a runtime is temporarily unavailable.
        """
        presets = self.presets
        names = presets.names(card=card, automatic=self.table.by_id("card").default)
        user = presets.user()
        model = self.paths.card_name(card)
        series = card_policy.geforce_series(model)
        providers = self.external_upscalers(card)
        visible = []
        for name in names:
            if name not in user:
                profile = presets.profiles()[name]
                if profile.rtx_series and series not in profile.rtx_series:
                    continue
                options = presets.profile(name, user)["values"]
                sr = options.get("NATIV64_VKX_UPSCALER", "off")
                if sr in ("xess", "d4r") and sr not in providers:
                    continue
                if options.get("NATIV64_VKX_MOTION_FG", "off") not in self.interpolators(sr, card):
                    continue
                if options.get("NATIV64_VKX_DLSS_FG", "off") not in card_policy.dlss_fg_modes(model):
                    continue
            visible.append(name)
        return visible

    def load_preset(self, name: str) -> None:
        name = self.presets.resolve(name)
        self.store.apply_snapshot(self.presets.get(name), profile=name)

    # Setup: Auto

    def chosen_device(self, vendor: str) -> CardDevice | None:
        """The detected card a run on `vendor` renders on: config.toml's card_amd_pci, else the card its name
        (card_nvidia, card_amd: the run's NATIV64_GPU) matches, else the preferred one."""
        return self.paths.detected.chosen(vendor, self.paths.card_amd_pci if vendor == "amd" else None,
                                          self.paths.card_name(vendor))

    def card_pci_ids(self) -> tuple[int, int] | None:
        """The selected card's PCI vendor and device ids, from sysfs."""
        vendor = self.store.values()["card"]
        device = self.chosen_device(vendor)
        if device is None or device.sysfs is None:
            return None
        try:
            return (int((device.sysfs / "vendor").read_text().strip(), 16),
                    int((device.sysfs / "device").read_text().strip(), 16))
        except (OSError, ValueError):
            return None

    def card_facts(self, card: str | None = None) -> autosetup.CardFacts | None:
        """What Auto knows of the card a run uses; None when no such card was found."""
        vendor = card or self.store.values()["card"]
        device = self.chosen_device(vendor)
        if device is None:
            return None
        model = device.model or self.paths.card_name(vendor)
        vram = device.vram >> 20 if device.vram else 0
        if not vram and vendor == "nvidia":
            vram = self.vram_probe(device.address) or autosetup.table_vram_mib(model)
        return autosetup.CardFacts(vendor, model, vram)

    def auto_resolution(self, preset: str, facts: autosetup.CardFacts) -> str:
        """Auto's output size for "Screen" (no Resolution chosen) under `preset`: the listed size that fits the screen,
        no taller than the preset's own output, 1080 on slower cards ("" when the screen size is unknown)."""
        sw = self.table.by_var("NATIV64_VKX_RESOLUTION")
        if sw is None or self.display_size is None:
            return ""
        return autosetup.fit_output(self.display_size, (c.value for c in sw.choices if c.value),
                                    autosetup.output_height_for(facts, preset))

    def auto_output(self, values: dict[str, str]) -> tuple[int, int] | None:
        return autosetup.output_size(values.get("NATIV64_VKX_RESOLUTION", "")) or self.display_size

    def auto_upscaler(self, facts: autosetup.CardFacts) -> str | None:
        """XeSS on every card where the runner has it (the user's tests: the best upscaler here); None: the card's
        own (DLSS or FSR)."""
        return "xess" if "xess" in self.external_upscalers(facts.vendor) else None

    def auto_frame_gen(self, facts: autosetup.CardFacts | None = None) -> list[autosetup.FrameGen]:
        """The frame generation amounts Auto can use on the card: ANR (2x to 6x) where the runner has it (the
        user's tests: the best frame generation here); else DLSS frame generation on RTX 40 and 50, AMD FSR frame
        generation on Radeon."""
        if facts is None:
            values = self.store.values()
            facts = self.card_facts(values["card"]) or autosetup.CardFacts(values["card"], "", 0)
        out = []
        upscaler = self.auto_upscaler(facts) or ("dlss" if facts.vendor == "nvidia" else "fsr")
        if self.table.has_id("NATIV64_VKX_MOTION_FG") and comp.ANR_MODES <= self.interpolators(
                upscaler, facts.vendor, facts.model or None):
            return [autosetup.FrameGen(n, "NATIV64_VKX_MOTION_FG", "anr" if n == 2 else f"anr{n}",
                                       f"ANR frame generation {n}x") for n in range(2, 7)]
        if facts.vendor == "nvidia" and self.table.has_id("NATIV64_VKX_DLSS_FG"):
            for mode in card_policy.dlss_fg_modes(facts.model):
                if mode != "off":
                    out.append(autosetup.FrameGen(int(mode[:-1]), "NATIV64_VKX_DLSS_FG", mode,
                                                  f"DLSS frame generation {mode}"))
        elif facts.vendor == "amd" and self.table.has_id("NATIV64_VKX_MOTION_FG"):
            upscaler = card_policy.auto_default(facts.vendor, facts.model, "NATIV64_VKX_UPSCALER") or "fsr"
            if "amd" in self.interpolators(upscaler, "amd"):
                out.append(autosetup.FrameGen(2, "NATIV64_VKX_MOTION_FG", "amd", "AMD FSR frame generation 2x"))
        return out

    def auto_choice(self) -> autosetup.AutoChoice:
        values = self.store.values()
        facts = self.card_facts(values["card"]) or autosetup.CardFacts(values["card"], "", 0)
        managed = {k for k in autosetup.MANAGED if self.table.has_id(k)}
        step = self.fit_step(facts)[0] if facts.model else 0
        fps, amount = self.store.auto_targets()
        fg = next((g for g in self.auto_frame_gen(facts) if g.amount == amount), None) if amount > 1 else None
        upscaler = self.auto_upscaler(facts)
        choice = autosetup.choose(facts, self.auto_output(values), managed, step, fps, fg, upscaler)
        if values.get("NATIV64_VKX_RESOLUTION") or not (fit := self.auto_resolution(
                choice.values.get("NATIV64_VKX_PRESET", ""), facts)):
            return choice
        # Screen: plan for the size the run will draw at (the preset decides its height, not the size).
        choice = autosetup.choose(facts, autosetup.output_size(fit), managed, step, fps, fg, upscaler)
        choice.values["NATIV64_VKX_RESOLUTION"] = fit
        return choice

    def fit_runs(self) -> list[autosetup.FitRun]:
        """The recent runs that ran under Auto: their card, step and what vkx said of their video memory."""
        out = []
        for d in history.run_dirs(self.paths.runs)[:40]:
            log, env = d / "title.log", d / "run.env"
            key = (str(d), *_stamp(log), *_stamp(env))
            if (hit := self._fit_cache.get(str(d))) is None or hit[0] != key:
                found = None
                try:
                    with open(env, encoding="utf-8", errors="replace") as f:
                        m = autosetup.FIT_HEADER.search(f.read(16384))
                    if m:
                        found = autosetup.FitRun(_stamp(log)[0], m[1], int(m[2]), autosetup.run_memory(log))
                except OSError:
                    pass
                self._fit_cache[str(d)] = hit = (key, found)
            if hit[1] is not None:
                out.append(hit[1])
        return out

    def fit_step(self, facts: autosetup.CardFacts) -> tuple[int, str | None]:
        """Auto's memory-fit step for the card and what the newest Auto run on it said (autosetup.fit_step)."""
        since = self.store.auto_since()
        return autosetup.fit_step((r for r in self.fit_runs() if r.when >= since), autosetup.fit_key(facts),
                                  time.time())

    def auto_history(self) -> bool:
        """Whether Auto has runs to learn from since its stats were last cleared: an Auto run on this card (its
        memory fit) or a render scale suggestion."""
        since = self.store.auto_since()
        facts = self.card_facts()
        if facts is not None and any(r.key == autosetup.fit_key(facts) and r.when >= since for r in self.fit_runs()):
            return True
        return self.adaptive_start(self.run_values()) is not None

    def last_run_memory(self) -> str | None:
        """What vkx said of the newest run's video memory, any setup (None: nothing)."""
        runs = history.run_dirs(self.paths.runs)
        if not runs or _stamp(log := runs[0] / "title.log")[0] < self.store.auto_since():
            return None  # nothing, or from before the player cleared Auto's stats
        return autosetup.run_memory(log)

    def auto_active(self) -> bool:
        """Auto runs its own values: Setup is Auto and the card was found."""
        return self.store.auto_setup() and self.card_facts() is not None

    def run_values(self) -> dict[str, str]:
        """The values a run uses: the stored ones, with Auto's over the managed switches under Auto."""
        values = self.store.values()
        if self.auto_active():
            values.update(self.auto_choice().values)
        return values

    def adaptive_start(self, values: dict[str, str]) -> float | None:
        """With adaptive resolution on: the render scale the last runs suggest for this upscaler mode, if lower."""
        if values.get("NATIV64_VKX_ADAPTIVE_RES") != "on":
            return None
        try:
            ceiling = float(values.get("NATIV64_VKX_UPSCALER_SCALE") or 0)
        except ValueError:
            return None
        if not 0 < ceiling <= 1:
            return None
        since = self.store.auto_since()
        logs = [log for d in history.run_dirs(self.paths.runs)[:5] if _stamp(log := d / "title.log")[0] >= since]
        key = (ceiling, tuple((str(p), *_stamp(p)) for p in logs))
        if self._adaptive_cache[0] != key:
            self._adaptive_cache = (key, autosetup.last_suggestion(logs, ceiling))
        return self._adaptive_cache[1]

    _adaptive_cache: tuple = (None, None)

    _driver_bug_cache: tuple = (None, "")
    _mods_cache: tuple = (None, "")
    _file_limit_cache: tuple = (None, "")

    def driver_bug_note(self) -> str:
        """The Play page's line when the graphics driver logged a known bug during the last run
        (`kernel_log.driver_bug`); empty otherwise. The journal is read once per finished run."""
        runs = history.run_dirs(self.paths.runs)
        if not runs:
            return ""
        log = runs[0] / "title.log"
        key = (str(runs[0]), *_stamp(log))
        if self._driver_bug_cache[0] != key:
            note = ""
            try:
                if kernel_log.driver_bug(kernel_log.for_run(runs[0]).lines):
                    note = kernel_log.FREEZE_NOTE
            except (OSError, ValueError):
                pass
            self._driver_bug_cache = (key, note)
        return self._driver_bug_cache[1]

    def mods_note(self) -> str:
        """The Play page's line when the last run asked for mods (VISE) and they did not start; empty otherwise."""
        runs = history.run_dirs(self.paths.runs)
        if not runs:
            return ""
        log = runs[0] / "title.log"
        key = (str(runs[0]), *_stamp(log))
        if self._mods_cache[0] != key:
            note = ""
            try:
                problem = mods.run_problem(log.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                problem = None
            if problem:
                note = f"Mods: {problem.rstrip('.')}. See the Mods page."
            self._mods_cache = (key, note)
        return self._mods_cache[1]

    FILE_LIMIT_NOTE = ("The last run reached the system's open-file limit, which can crash the game or show as a "
                       "GPU hang. Raise the limit: the Cached Textures page says how.")

    def file_limit_note(self) -> str:
        """The Play page's line when the last run's log has EMFILE (Too many open files); empty otherwise."""
        runs = history.run_dirs(self.paths.runs)
        if not runs:
            return ""
        log = runs[0] / "title.log"
        key = (str(runs[0]), *_stamp(log))
        if self._file_limit_cache[0] != key:
            hit = False
            try:
                with open(log, "rb") as f:
                    hit = inflate_store.file_limit_hit(f.read().decode("utf-8", "replace"))
            except OSError:
                pass
            self._file_limit_cache = (key, self.FILE_LIMIT_NOTE if hit else "")
        return self._file_limit_cache[1]

    # Diagnostics that cost much of the frame rate, and the values that do (the RTX 30/40 diagnostics profile turns
    # them all on; issue 46 played with it at 3 fps).
    SLOW_DIAGNOSTICS = (("NATIV64_VKX_CHECKING", ("on",)), ("NATIV64_VKX_BREADCRUMBS", ("full",)),
                        ("NATIV64_VKX_FAULT_CHECKPOINTS", ("on",)), ("NATIV64_VKX_NV_DIAGNOSTICS", ("on",)),
                        ("NATIV64_VKX_REEMIT", ("reported", "all")), ("NATIV64_VKX_INDIRECT_GUARD", ("on",)))

    def diagnostics_note(self) -> str:
        """The Play page's line when the next run has diagnostics on that slow the game down; empty otherwise."""
        env = self.compose().set
        on = []
        for var, slow in self.SLOW_DIAGNOSTICS:
            value = (env.get(var) or "").strip().lower()
            if value not in slow:
                continue
            sw = self.table.by_var(var)
            label = sw.label if sw else var
            if value != "on":  # Full breadcrumbs, Compatibility state refresh
                label += f" ({next((c.label for c in sw.choices if c.value == value), value) if sw else value})"
            on.append(label)
        if not on:
            return ""
        return (f"Diagnostics that slow the game down are on: {', '.join(on)}. They record a crash or freeze for a "
                "report. To play, pick Settings: Auto or load a play profile.")

    def _install_wear(self, s: "mods.Settings") -> str:
        """Installs or refreshes the shipped Villain Wear (and NSFWear) that the Wear setting picks, and makes Villain
        Wear's data folder (NSFWear is an add-on of it and has none)."""
        shipped = mods.shipped(self.paths.runner_binary)
        home = mods.mods_home(self.paths.data)
        for name in s.wear_mods:
            mod = shipped.get(name)
            if mod is None:
                if not (home / name / "mod.toml").is_file():
                    return f"This launcher was built without {name}: Villain Wear stays off."
            else:
                try:
                    mods.install(mod, home / name)
                except OSError as e:
                    return f"{mod.title} could not be copied to {home / name}: {e.strerror or e}"
            if name == mods.WEAR:
                try:
                    mods.data_dir(home, name).mkdir(parents=True, exist_ok=True, mode=0o755)
                except OSError as e:
                    return f"Villain Wear's folder {mods.data_dir(home, name)} could not be made: {e.strerror or e}"
        return ""

    def install_mods(self) -> str:
        """Installs or refreshes the shipped VISE when mods are on with it (mods.install). The reason when it could not;
        a run then warns that the folder is missing."""
        s = mods.read(self.paths.config)
        if note := self._install_wear(s):
            return note
        if not (s.on and s.source == mods.BUNDLED):
            return ""
        dest = mods.mods_home(self.paths.data) / "vise"
        vise = mods.shipped(self.paths.runner_binary).get("vise")
        if vise is None:
            return "" if (dest / mods.CORE).is_file() else "This launcher was built without VISE: choose a VISE folder."
        try:
            mods.install(vise, dest)
        except OSError as e:
            return f"VISE could not be copied to {dest}: {e.strerror or e}"
        return ""

    def setup_note(self) -> str:
        """The Play page's line on the setup: what Auto picked, or a video memory warning for Custom."""
        if self.auto_active():
            note = self.auto_choice().summary
            if (start := self.adaptive_start(self.run_values())) is not None:
                note += f" The last run suggests rendering at {round(start * 100)}% of the screen."
            return note
        if not self.store.auto_setup():
            values = self.store.values()
            facts = self.card_facts(values["card"])
            notes = []
            if self.last_run_memory() == "lower":
                notes.append("Your last session ran short of video memory. A lighter preset or Settings: Auto helps.")
            elif facts is not None:
                notes.append(autosetup.memory_note(values, facts, self.auto_output(values)))
            return " ".join(n for n in notes if n)
        return ""

    def compose(self, run_dir: str = comp.RUN_DIR) -> comp.Composed:
        values = self.run_values()
        c = comp.compose(self.paths, self.table, values, self.store.extra(), run_dir)
        if self.auto_active() and (facts := self.card_facts(values["card"])) is not None:
            c.header.append(autosetup.fit_header(facts, self.auto_choice().step))
        start_var = "NATIV64_VKX_ADAPTIVE_RES_START"
        if c.source.get(start_var) != "extra" and (start := self.adaptive_start(values)) is not None:
            c.set[start_var] = f"{start:.3f}"
            c.source[start_var] = "launcher"
            if start_var in c.unset:
                c.unset.remove(start_var)
        # Cached textures on Auto (the switch's own default): on for few cores and room on the disk.
        var = inflate_store.VAR
        if not (values.get(var) or "").strip() and c.source.get(var) is None and self.texture_store_auto(values).on:
            c.set[var] = "1"
            c.source[var] = "auto"
        provider = c.set.get("NATIV64_VKX_UPSCALER")
        if provider in {"xess", "d4r"} and c.source.get("NATIV64_VKX_UPSCALER") != "extra" and (
                provider not in self.external_upscalers(c.card)):
            c.set["NATIV64_VKX_UPSCALER"] = "off"
            c.notes.append(f"{provider} unavailable with this runner or card. Using the game's upscaler.")
        provider = c.environ(os.environ).get("NATIV64_VKX_UPSCALER", "off")
        if c.card == "amd":
            for key, directory in native_provider_dirs(self.paths.runner_binary).items():
                if key not in c.unset and key not in c.set:
                    c.set[key] = directory
                    c.source[key] = "engine"
        fg = c.set.get("NATIV64_VKX_MOTION_FG", "off")
        if fg not in self.interpolators(provider, c.card, c.set.get("NATIV64_GPU")) and c.source.get("NATIV64_VKX_MOTION_FG") != "extra":
            c.set["NATIV64_VKX_MOTION_FG"] = "off"
            c.notes.append("Selected interpolation is unavailable with this upscaler or runner.")
        elif fg == "radeon":
            directory = c.environ(os.environ).get("NATIV64_VKX_RADEON_FG_DIR", "")
            if c.card != "amd" or not Path(directory).is_absolute():
                c.set["NATIV64_VKX_MOTION_FG"] = "off"
                c.notes.append("Radeon DLSS-G needs an AMD card and a configured runtime.")
        elif fg in {"xefg", *comp.ANR_MODES} and provider in {"dlss", "1"}:
            c.set["NATIV64_VKX_DLSS_FG"] = "off"
        c.notes += c.warnings
        if note := self.vkx_note():
            c.notes.append(note)
        return c

    def save_root(self, composed=None) -> Path:
        composed = composed or self.compose()
        if composed.errors:
            raise ValueError('; '.join(composed.errors))
        return paths_mod.play_saves(composed.environ(os.environ), self.paths.game)

    def photo_dir(self, composed=None) -> Path:
        """Where vkx writes the title's photo mode pictures: <title>.photos beside the saves
        (nativ64 paths::photo_dir)."""
        from .larp_saves import Title
        from .saves import PHOTOS_SUFFIX
        return self.save_root(composed) / (Title.read(self.paths.game).stem + PHOTOS_SUFFIX)

    def card(self) -> str:
        """The NATIV64_GPU a run gets: the Graphics card setting's name, or the extra line's
        (left out: run-native.sh's)."""
        return self.compose().set.get("NATIV64_GPU") or comp.RUN_NATIVE_GPU

    def title_files(self) -> tuple[bool, str]:
        """Check the game folder, not the runner installation or the optional checksum list."""
        game = self.paths.game
        if not game.is_dir():
            return False, f"{game} is not there. Is the drive mounted?"
        try:
            config = next((p for p in game.iterdir() if p.name.lower() == "microsoftgame.config"), None)
            if config is None:
                return False, "This folder has no MicrosoftGame.config. Set game_dir in config.toml and reopen the launcher."
            if not config.is_file():
                return False, "MicrosoftGame.config is not a regular file."
            root = ET.parse(config).getroot()
            exe = root.find(".//{*}Executable")
            name = exe.get("Name") if exe is not None else None
            if not name:
                return False, "MicrosoftGame.config does not name an executable."
            target = game / name
            if not target.is_file() or not os.access(target, os.R_OK):
                return False, f"MicrosoftGame.config names {name}, but it is missing or unreadable."
        except (OSError, ET.ParseError, ValueError, LookupError) as e:
            return False, f"Cannot read the game files: {e}"
        return True, str(game)

    def card_status(self, composed: comp.Composed) -> str:
        detected = self.paths.detected
        vendor = detected.sole_vendor()
        notes = []
        if not detected.devices:
            notes.append("No NVIDIA or AMD card found. Check your graphics driver.")
        elif vendor and vendor != composed.card:
            notes.append(f"{composed.card.upper()} is chosen, but only {vendor.upper()} was found.")
        elif not vendor:
            notes.append(f"Two graphics cards found. {self.paths.card_name(composed.card)} is selected.")
        notes.extend(self.card_bus_notes(composed.card))
        for note in composed.notes:
            if note.startswith(("AMD card:", "No AMD card", "Graphics card:", "NATIV64_GPU=")):
                notes.append("Mesa's Vulkan driver for AMD cards was not found."
                             if "no Mesa radv manifest" in note else note)
        return "\n".join(notes)

    def card_bus_notes(self, vendor: str) -> list[str]:
        """Resizable BAR and PCIe lane warnings for the card a run uses."""
        device = self.chosen_device(vendor)
        if device is None or device.sysfs is None:
            return []
        found = bus.read(device.sysfs)
        return found.notes() if found else []

    def run_compose(self) -> Callable[[str], comp.Composed]:
        """Resolve the runner once and record it in each run header."""
        found: list[tuple] = []

        def make(run_dir: str) -> comp.Composed:
            c = self.compose(run_dir)
            if c.errors:
                return c
            if not found:
                found.append(find_runner(self.paths, c))
            if c.card == "amd" and c.set.get("NATIV64_VKX_MOTION_FG") == "radeon":
                # Explicit layer for Play only. Do not load it during Prepare,
                # dependency checks or controller detection.
                directory = c.environ(os.environ).get("NATIV64_VKX_RADEON_FG_DIR", "")
                if Path(directory).is_absolute():
                    root = Path(directory).resolve()
                    for key, folder in (("VK_ADD_LAYER_PATH", "nvxrt"), ("NVXRT_CACHE", "cache")):
                        c.set[key] = str(root / folder)
                        c.source[key] = "engine"
                        if key in c.unset:
                            c.unset.remove(key)
            run_header(c, *found[0])
            if run_dir != comp.RUN_DIR and Path(run_dir).is_dir():
                # The in-game menu's pages, with the values this run starts with.
                values = {k: v for k, v in c.set.items() if k not in c.unset}
                (Path(run_dir) / comp.INGAME_MENU).write_text(ingame_menu(self.table, values),
                                                              encoding="utf-8")
            for key, value in self.edits.env():
                c.set[key] = value
                c.source[key] = "edit"
                if key in c.unset:
                    c.unset.remove(key)
            if self.edits.any():
                c.header.append(f"save editor: {self.edits.summary()}")
            c.header += [f"warning: {w}" for w in c.warnings]
            return c
        return make

    def default_compose(self, run_dir: str = comp.RUN_DIR) -> comp.Composed:
        return comp.defaults(self.paths, self.table, run_dir)

    def differences(self, composed: comp.Composed | None = None) -> list[str]:
        composed = composed or self.compose()
        return comp.differences(composed.for_base(os.environ),
                                self.default_compose(composed.run_dir).for_base(os.environ))

    def play(self, once: dict[str, str] | Callable[[str], dict[str, str]] | None = None,
             keep_input: tuple[str, ...] = ()) -> RunRecord:
        """Starts the game. `once` adds variables to this run only (the Save keys guide's
        capture path, the benchmark, the script console); they are not saved anywhere. It can
        be a function of the run folder. `keep_input` names the scripted-input variables of
        `once` the run keeps (the benchmark's input socket)."""
        self.install_mods()
        make = self.run_compose()
        if once:
            plain = make

            def make(run_dir: str) -> comp.Composed:
                c = plain(run_dir)
                for key, value in (once(run_dir) if callable(once) else once).items():
                    c.set[key] = value
                    c.source[key] = "engine"
                    if key in c.unset:
                        c.unset.remove(key)
                return c
        try:
            with shader_cache.launch_lock(self.paths.state):
                if self.preparer.running():
                    raise RunError("a prepare is running: play once it has ended")
                rec = self.runner.start(make, self.differences, keep_input=keep_input)
                # One Play only: the started run has the edits; a later Play never repeats them.
                self.edits.clear()
                return rec
        except OSError as e:
            raise RunError(str(e)) from e

    def check(self, base_env: dict | None = None) -> tuple[int, str]:
        """The runner's windowless import check: (exit code, output).
        A missing binary or a composition with errors is code -1 and the reason."""
        c = self.compose()
        if c.errors:
            return -1, "\n".join(c.errors)
        try:
            binary, _ = find_runner(self.paths, c)
        except RunError as e:
            return -1, str(e)
        runner_env = {"NATIV64_RUN": str(binary)}
        for key in ("NATIV64_D3D12", "NATIV64_GPU"):
            if key in c.set:
                runner_env[key] = c.set[key]
        return self.runner.check(runner_env, base_env)

    def list_pads(self, picker: bool = False) -> tuple[int, str]:
        c = self.compose()
        if c.errors:
            return -1, "\n".join(c.errors)
        try:
            binary, _ = find_runner(self.paths, c)
            env = controller_env(self.paths.repo.parent / "lib/deps", binary, c.environ(os.environ))
            result = subprocess.run([binary, "--list-pads", *(["--picker"] if picker else [])], cwd=self.paths.game, env=env,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", timeout=15)
            return result.returncode, result.stdout
        except (RunError, OSError, subprocess.TimeoutExpired) as e:
            return -1, str(e)

    def run_up(self) -> bool:
        return bool(self.runner.title_up()) or self.current_run() is not None

    def cache_inventory(self) -> shader_cache.Inventory:
        return self._inspect_cache(self.compose())

    def _inspect_cache(self, c, confirmed=None):
        if self.run_up() or self.preparer.running():
            raise PrepareError("Wait for the game or prepare to finish before clearing the shader cache.")
        if c.errors:
            raise PrepareError("; ".join(c.errors))
        protected = (self.paths.saves, self.save_root(c), self.paths.config)
        return shader_cache.inspect_vkx(self.paths, self.vkx_pipeline_cache(), protected, confirmed)

    def prepare(self, *, clear=None) -> PrepareRecord:
        """`nativ64-run --prepare` with the environment of the next run."""
        c = self.compose()
        if self.preparer.command is None:
            try:
                find_runner(self.paths, c)
            except RunError as e:
                raise PrepareError(str(e)) from e
        try:
            with shader_cache.launch_lock(self.paths.state):
                if clear is not None:
                    self._inspect_cache(c, clear)
                return self.preparer.start(c, run_up=self.run_up())
        except OSError as e:
            raise PrepareError(f"could not start the prepare: {e}") from e

    def current_run(self) -> RunRecord | None:
        rec = self.runner.current()
        return rec if self.runner.running(rec) else None
