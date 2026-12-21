"""The environment of a run.

Order (a later step wins): the table's defaults, the launcher's own
choices, the fixed run variables (host binary, timeout), then the extra VAR=value line.
The input variables are always unset.

The Graphics card setting gives NATIV64_GPU, the detected or configured part of the
card's Vulkan name, and the driver's shader cache variables: NVIDIA's
`__GL_SHADER_DISK_CACHE_*` or Mesa's `MESA_SHADER_CACHE_*`, in a folder of the title's own.
With NVIDIA the environment is what it was before the setting. With AMD the run also gets what
the 2026-12-01 runs on that card used (branch amd-target-bringup, targets.py): Mesa's radv manifest as the only Vulkan driver, NVIDIA's layers off,
DRI_PRIME on the card, and no NVPRESENT_* or __GL_* variable from the settings. The extra line
still wins.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import WINDOW_TITLE, card_policy, cards
from .paths import CARDS, DRIVER_CACHES, SCRIPTS_VAR, SHIPPED_SCRIPTS, Paths
from .settings import Table, new_name

INPUT_VARS = ("NATIV64_INPUT_SCRIPT", "NATIV64_INPUT_SOCKET")
RUN_DIR = "<run dir>"
# The run's in-game menu description, in its run folder (vkx).
INGAME_MENU = "ingame-menu.txt"
# The Graphics card setting's id and values (switches.toml).
CARD_ID = "card"
NVIDIA, AMD = CARDS
ANR_MODES = {"anr", "anr3", "anr4", "anr5", "anr6"}
# Keep saved DLSS choices for a switch back to NVIDIA.
VKX_DLSS_SWITCHES = ("NATIV64_VKX_DLSS_FG", "NATIV64_VKX_DLSS_RR",
                     "NATIV64_VKX_DLSS_RR_PRETRANSP", "NATIV64_VKX_DLSS_NR", "NATIV64_VKX_DLSS_COMPUTE")
# The card policy's (card_policy.txt) NVIDIA-only switches: off or unset with the AMD card.
VKX_AMD_OFF = card_policy.rule("nvidia-only-off").switches
VKX_AMD_UNSET = card_policy.rule("nvidia-only-unset").switches
VKX_NVIDIA_ONLY = frozenset(VKX_AMD_OFF + VKX_AMD_UNSET)
VKX_CUSTOM_ONLY = card_policy.rule("custom-shader-switches-rtx50").switches
# run-native.sh's NATIV64_GPU when none is given.
RUN_NATIVE_GPU = "RTX 5090"
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_extra(text: str) -> tuple[list[tuple[str, str | None]], list[str]]:
    """The extra line: VAR=value words and `-u VAR` pairs. Returns (items, errors);
    a None value means unset."""
    try:
        words = shlex.split(text)
    except ValueError as e:
        return [], [f"extra line: {e}"]
    items: list[tuple[str, str | None]] = []
    errors = []
    i = 0
    while i < len(words):
        w = words[i]
        if w == "-u" and i + 1 < len(words) and NAME.match(words[i + 1]):
            items.append((words[i + 1], None))
            i += 2
            continue
        k, eq, v = w.partition("=")
        if eq and NAME.match(k):
            items.append((k, v))
        else:
            errors.append(f"extra line: {w!r} is not VAR=value")
        i += 1
    return items, errors


@dataclass
class Composed:
    set: dict[str, str] = field(default_factory=dict)
    unset: list[str] = field(default_factory=list)
    source: dict[str, str] = field(default_factory=dict)
    hang_watch: bool = False
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    header: list[str] = field(default_factory=list)  # more comment lines for run.env
    card: str = NVIDIA  # the Graphics card setting
    run_dir: str = RUN_DIR
    warnings: list[str] = field(default_factory=list)

    @property
    def custom_shaders_available(self) -> bool:
        # Match the final Vulkan name filter, not any installed GPU or run-native.sh's fallback.
        # A vendor-only filter is ambiguous on a machine with two NVIDIA generations.
        return card_policy.offers(self.card, self.set.get("NATIV64_GPU", ""), "NATIV64_VKX_SHADERS", "custom")

    @property
    def safe_vulkan_paths_fixed(self) -> bool:
        return card_policy.fixed(self.card, self.set.get("NATIV64_GPU", "")).get("NATIV64_VKX_PROVEN_PATHS") == "on"

    def generates_frames(self, base: dict) -> bool:
        def value(key: str) -> str:
            return self.set.get(key, "" if key in self.unset else base.get(key, "")).strip().lower()

        provider = value("NATIV64_VKX_UPSCALER")
        interp = value("NATIV64_VKX_MOTION_FG")
        if provider in {"fsr", "fsr4", "2", "xess", "d4r"}:
            return interp in {"on", "1", "amd", "xefg", "radeon", *ANR_MODES}
        return ((provider in {"dlss", "1"} and interp in {"xefg", *ANR_MODES}) or
                value("NATIV64_VKX_DLSS_FG") in {"2x", "3x", "4x", "5x", "6x"})

    def for_base(self, base: dict) -> Composed:
        """Resolve driver settings for the child without changing its saved profile."""
        def effective(key: str, default: str) -> str:
            return self.set.get(key, default if key in self.unset else base.get(key, default))

        # Do this after profiles, Extra and inherited variables. A second frame
        # generator throttles the real frames that sample player input.
        smooth = "NVPRESENT_ENABLE_SMOOTH_MOTION"
        if self.generates_frames(base) and effective(smooth, "").strip() == "1":
            note = "Smooth Motion is off for this run because vkx is already generating frames."
            return replace(self, set={k: v for k, v in self.set.items() if k != smooth},
                           source={**self.source, smooth: "engine"},
                           unset=[k for k in self.unset if k != smooth] + [smooth],
                           notes=[*self.notes, note], header=[*self.header, note])
        return self

    def environ(self, base: dict) -> dict:
        resolved = self.for_base(base)
        env = dict(base)
        for k in resolved.unset:
            env.pop(k, None)
        env.update(resolved.set)
        return env

    def lines(self) -> list[str]:
        return [f"-u {k}" for k in self.unset] + [f"{k}={display_value(k, v)}" for k, v in self.set.items()]


DRIVER_CACHE_BYTES = 16 * 1024 ** 3
# The variables that name a driver cache's folder (the first of driver_cache's list).
DRIVER_CACHE_DIRS = ("__GL_SHADER_DISK_CACHE_PATH", "MESA_SHADER_CACHE_DIR")


def driver_cache(state: Path, card: str = NVIDIA, parent: Path | None = None) -> list[tuple[str, str]]:
    """The variables that give a run and a prepare the title's own shader cache of the card's
    driver, 16 GiB, the folder first. NVIDIA: `<DRIVER_CACHES>/nvidia-glcache`, no cleanup.
    AMD (Mesa): `<DRIVER_CACHES>/mesa-cache`. Other drivers ignore them. `parent`: the folder
    Maintenance > Folders chose instead of DRIVER_CACHES."""
    parent = parent or state / DRIVER_CACHES
    if card == AMD:
        return [("MESA_SHADER_CACHE_DIR", str(parent / "mesa-cache")),
                ("MESA_SHADER_CACHE_MAX_SIZE", f"{DRIVER_CACHE_BYTES // 1024 ** 3}G")]
    return [("__GL_SHADER_DISK_CACHE_PATH", str(parent / "nvidia-glcache")),
            ("__GL_SHADER_DISK_CACHE_SIZE", str(DRIVER_CACHE_BYTES)),
            ("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1")]


# NVIDIA's driver variables, unset with the AMD card (card policy).
NVIDIA_PREFIXES = tuple(s.rstrip("*") for s in card_policy.rule("nvidia-driver-variables").switches)
# The loader's layers of NVIDIA's driver, off with the AMD card.
NVIDIA_LAYERS = "VK_LAYER_NV_*,VK_LAYER_NVIDIA_*"


def amd_card(paths: Paths) -> tuple[list[tuple[str, str]], list[str]]:
    """The AMD card's device variables (after the driver's cache), and notes on what was not
    found: the radv manifest names the only Vulkan driver, NVIDIA's layers are off, and DRI_PRIME
    picks config.toml's card_amd_pci or the preferred matching AMD render node."""
    name = paths.card_name(AMD)
    out, notes = [], []
    icd = cards.radeon_icd(paths.icd_dir)
    if icd:
        out += [("VK_DRIVER_FILES", str(icd)), ("VK_ICD_FILENAMES", str(icd))]
    else:
        notes.append(f"AMD card: no Mesa radv manifest (radeon_icd*.json) in {paths.icd_dir}; "
                     "VK_DRIVER_FILES and VK_ICD_FILENAMES not set")
    out.append(("VK_LOADER_LAYERS_DISABLE", NVIDIA_LAYERS))
    if paths.card_amd_pci:
        out.append(("DRI_PRIME", cards.dri_prime(paths.card_amd_pci)))
    else:
        found = paths.detected.amd_addresses(name)
        if len(found) == 1:
            out.append(("DRI_PRIME", cards.dri_prime(found[0])))
        elif not found:
            notes.append("No AMD card matched the selected name. Check Settings > Graphics card. "
                         "If you have an NVIDIA card, select NVIDIA.")
        else:
            notes.append(f"AMD card: {len(found)} AMD cards named {name!r} found, not one; DRI_PRIME not set "
                         "(card_amd_pci in config.toml names the card)")
    return out, notes


def make_driver_cache(env: dict[str, str]) -> None:
    """Makes the folder `__GL_SHADER_DISK_CACHE_PATH` or `MESA_SHADER_CACHE_DIR` names, if
    the environment has one."""
    for var in DRIVER_CACHE_DIRS:
        path = env.get(var)
        if path:
            try:
                Path(path).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass  # the driver then keeps no cache; the run goes on


def compose(paths: Paths, table: Table, values: dict[str, str], extra: str, run_dir: str = RUN_DIR) -> Composed:
    """The run's environment."""
    c = Composed(run_dir=run_dir)
    unset: list[str] = list(INPUT_VARS)
    switches = table.switches

    def put(k: str, v: str, src: str) -> None:
        c.set.pop(k, None)
        c.set[k] = v
        c.source[k] = src

    def drop(k: str, src: str) -> None:
        c.set.pop(k, None)
        c.source[k] = src
        unset.append(k)

    for s in switches:
        if s.apply == "env" and s.var and s.default:
            put(s.var, s.default, "default")

    # The launcher's own choices.
    for s in switches:
        value = values.get(s.id, s.default)
        if s.apply == "hang-watch":
            c.hang_watch = value == "on"
        elif s.apply == "card":
            if value in CARDS:
                c.card = value
            else:
                c.notes.append(f"{s.label}: {value!r} is not a card the launcher knows; NVIDIA's is used")
        elif s.apply == "env" and s.var and value != s.default:
            if value:
                put(s.var, value, "launcher")
            else:
                drop(s.var, "launcher")

    # Mouse and keyboard on unless the profile says Off. Explicit Off and Extra variables still win.
    if not values.get("NATIV64_VKX_MNK"):
        put("NATIV64_VKX_MNK", "1", "default")

    # The run's fixed variables (they came after the settings file in play-run.sh too).
    if c.card == AMD:
        upscaler = c.set.get("NATIV64_VKX_UPSCALER")
        if upscaler in (None, "off") or not card_policy.offers(c.card, "", "NATIV64_VKX_UPSCALER", upscaler):
            put("NATIV64_VKX_UPSCALER", "off", "card")
        for k in VKX_AMD_OFF:
            put(k, "off", "card")
        for k in VKX_AMD_UNSET:
            drop(k, "card")
    put("NATIV64_RUN", str(paths.runner_binary), "engine")
    # vkx is the only engine; a runner from before larp went still needs to be told.
    put("NATIV64_D3D12", "vkx", "engine")
    # The game runs as a plain child process of the launcher, so it sees the same folder.
    put(SCRIPTS_VAR, str(SHIPPED_SCRIPTS), "engine")
    # The release bundles the DLSS feature libraries (SR/FG/RR) in lib/dlss beside the nativ64
    # folder. Use them when the player has not set a search path: most Linux installs have no
    # system model folder, so DLSS would otherwise find nothing. DLSS 5's nvngx_dlssnr.dll is a
    # separate user drop-in and is not bundled. A set switch or extra line still wins.
    bundled_dlss = paths.repo.parent / "lib" / "dlss"
    if c.card == NVIDIA and not c.set.get("NATIV64_VKX_DLSS_PATH") and bundled_dlss.is_dir():
        put("NATIV64_VKX_DLSS_PATH", str(bundled_dlss), "engine")
    # The card's variables: "fixed" with NVIDIA, as before the setting, "card" with AMD.
    card_src = "fixed" if c.card == NVIDIA else "card"
    put("NATIV64_GPU", paths.card_name(c.card), card_src)
    put("NATIV64_WINDOW_TITLE", WINDOW_TITLE, "fixed")
    # The in-game settings menu (F10) writes its choices to ingame.conf beside settings.json; its pages are the
    # run folder's ingame-menu.txt, which the launcher writes at the start (settings.ingame_menu).
    put("NATIV64_INGAME_CONFIG", str(paths.config), "fixed")
    put("NATIV64_INGAME_MENU", f"{run_dir}/{INGAME_MENU}", "fixed")
    if paths.window_icon.is_file():
        put("NATIV64_WINDOW_ICON_PNG", str(paths.window_icon), "fixed")
    put("NATIV64_TIMEOUT", "0", "fixed")
    # The driver's shader cache, in a folder of the title's own. In NVIDIA's default folder
    # every program that starts applies its own size limit to all of it and removes what is
    # over (2026-11-30: the title's 1 GB was gone at the next start, and the run after it
    # compiled 3,900 pipelines while the opening played: two minutes of dropped draws).
    drivers = paths.folders.get("drivers")
    for k, v in driver_cache(paths.state, c.card, drivers):
        put(k, v, ("folders" if drivers else "engine") if k in DRIVER_CACHE_DIRS else card_src)
    if drivers and not drivers.is_dir():
        c.errors.append(f"The driver shader cache folder {drivers} is missing. Connect its drive, "
                        "or choose another folder in Maintenance > Folders.")
    saves = paths.folders.get("saves")
    if saves:
        from .paths import SAVE_DIR_VAR
        put(SAVE_DIR_VAR, str(saves), "folders")
        if not saves.is_dir():
            c.errors.append(f"The saves folder {saves} is missing. Connect its drive, "
                            "or choose another folder in Maintenance > Folders.")
    textures = paths.folders.get("textures")
    if textures:
        from .inflate_store import DIR_VAR
        put(DIR_VAR, str(textures), "folders")
        if not textures.parent.is_dir():
            c.errors.append(f"The cached textures folder {textures} is missing. Connect its drive, "
                            "or choose another folder in Maintenance > Folders.")
    # Mods built on VISE (Mods page): the runner opens the folder's library itself.
    if paths.vise:
        from . import mods
        put(mods.VAR, str(paths.vise), "mods")
        if not paths.vise.is_dir():
            c.warnings.append(f"The VISE folder {paths.vise} is missing: the game starts without mods. Connect its "
                              "drive, or choose the folder again on the Mods page.")
    # Villain Wear (and NSFWear), hosted by the runner: the mods folder and the mods to load.
    if paths.wear:
        from . import mods
        home = mods.mods_home(paths.data)
        put(mods.PENGVIN_DIR_VAR, str(home), "mods")
        put(mods.PENGVIN_MODS_VAR, ",".join(paths.wear), "mods")
        missing = [m for m in paths.wear if not (home / m / "mod.toml").is_file()]
        if missing:
            c.warnings.append(f"{', '.join(missing)} is not installed in {home}: the game starts without it.")
    store = paths.folders.get("vkx_store")
    if store:
        put("NATIV64_VKX_PIPELINE_CACHE", str(store), "folders")
        if not store.is_dir():
            c.errors.append(f"The vkx pipeline cache folder {store} is missing. Connect its drive, "
                            "or choose another folder in Maintenance > Folders.")
    if c.card == AMD:
        found, notes = amd_card(paths)
        for k, v in found:
            put(k, v, card_src)
        c.notes += notes
        # NVIDIA's driver variables the settings would set; the extra line may still set them.
        for k in [k for k in c.set if k.startswith(NVIDIA_PREFIXES)]:
            c.notes.append(f"AMD card: {k}={c.set[k]} is for NVIDIA's driver; unset with this card")
            drop(k, "card")
    items, errors = parse_extra(extra)
    c.errors += errors

    for k, v in items:
        k = new_name(k) or k  # the saved line is already renamed; a typed old name still finds its variable
        if k in INPUT_VARS:
            c.notes.append(f"{k} is always unset for a run (manual input only); ignored")
            continue
        if k == "NATIV64_D3D12" and v is not None and v != "vkx":
            c.warnings.append(f"{k}={v} ignored: vkx is the only engine")
            continue
        if v is None:
            drop(k, "extra")
        else:
            put(k, v, "extra")
    if c.set.get("NATIV64_VISE_DIR") and "libvise_core.so" in c.set.get("LD_PRELOAD", ""):
        c.notes.append("VISE is also in LD_PRELOAD (Extra variables): that copy runs and the Mods page's folder is "
                       "not loaded a second time. Remove it from the Extra line to use the Mods page.")
    for k in (*card_policy.rule("radeon-anti-lag").switches, *card_policy.rule("radeon-checks").switches):
        if not card_policy.offers(c.card, c.set.get("NATIV64_GPU", ""), k):
            drop(k, "card")
    if c.set.get("NATIV64_VKX_UPSCALER") in ("fsr", "fsr4", "2", "xess", "d4r"):
        for k in VKX_DLSS_SWITCHES:
            put(k, "off", "engine")
    # A preset from another GPU may request an unsupported multiplier.
    # Do not silently substitute another generator or overwrite the saved choice.
    fg = "NATIV64_VKX_DLSS_FG"
    if (c.card == NVIDIA and c.source.get(fg) != "extra" and
            c.set.get(fg, "off") not in card_policy.dlss_fg_modes(c.set.get("NATIV64_GPU", ""))):
        c.notes.append("DLSS frame generation needs RTX 40 or 50 series for 2x and RTX 50 for higher modes. Off for this run.")
        put(fg, "off", "card")
    if not c.custom_shaders_available:
        if c.set.get("NATIV64_VKX_SHADERS") not in (None, "", "off"):
            c.notes.append("A custom shader folder requires a GeForce RTX 50-series card. Using Translated.")
        put("NATIV64_VKX_SHADERS", "off", "card")
        for k in VKX_CUSTOM_ONLY:
            drop(k, "card")
    # The card policy's fixed values (GeForce RTX 30/40: Safe Vulkan Paths); the runner applies them too.
    gpu = c.set.get("NATIV64_GPU", "")
    for k, v in card_policy.fixed(c.card, gpu).items():
        put(k, v, "card")
    for r in card_policy.rules_for(c.card, gpu, "fixed"):
        c.header += [f"card policy: {r.id} {k}={v[0]} (fixed): {r.why}" for k, v in r.settings.items()]
    gpu = c.set.get("NATIV64_GPU", RUN_NATIVE_GPU)  # unset: run-native.sh's
    if c.source.get("NATIV64_GPU") == "extra" and gpu != paths.card_name(c.card):
        c.notes.append(f"NATIV64_GPU={gpu} from the extra line picks the card; the driver's cache variables "
                       f"still follow the Graphics card setting ({c.card})")

    for k in INPUT_VARS:
        c.set.pop(k, None)
        c.source[k] = "fixed"
    seen: list[str] = []
    for k in unset:
        if k not in c.set and k not in seen:
            seen.append(k)
    c.unset = seen
    from . import owner_addons
    owner_addons.apply(c, paths, table, values)
    # Keep the overrides unresolved until the caller supplies the child's environment.
    return c


def defaults(paths: Paths, table: Table, run_dir: str = RUN_DIR) -> Composed:
    return compose(paths, table, {s.id: s.default for s in table.switches}, "", run_dir)


def display_value(key: str, value: str) -> str:
    # The runner needs the list, but previews, saved run environments and reports don't.
    return "<local list>" if key == "NATIV64_VKX_OWNED_DURABLES" else value


# Facts about the run rather than choices: never a difference from the defaults.
RUN_FACTS = ("NATIV64_VERSION",)


def differences(now: Composed, base: Composed) -> list[str]:
    """What `now` does that `base` does not, one line each, with where it comes from."""
    out = []
    now_set = {k: v for k, v in now.set.items() if k not in RUN_FACTS}
    base_set = {k: v for k, v in base.set.items() if k not in RUN_FACTS}
    for k, v in now_set.items():
        if base_set.get(k) != v:
            out.append(f"{k}={display_value(k, v)}    [{now.source.get(k, '?')}]")
    for k in now.unset:
        if k not in base.unset:
            was = f" (default {k}={display_value(k, base_set[k])})" if k in base_set else ""
            out.append(f"-u {k}{was}    [{now.source.get(k, '?')}]")
    for k in base_set:
        if k not in now_set and k not in now.unset:
            out.append(f"{k} not set (default {k}={display_value(k, base_set[k])})")
    if now.hang_watch != base.hang_watch:
        out.append("hang watcher " + ("on" if now.hang_watch else "off"))
    return out
