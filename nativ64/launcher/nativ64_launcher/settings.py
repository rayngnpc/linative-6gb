"""Switches, settings.json, named presets and built-in profiles.

Presets are the user's, in presets.json. Built-in profiles come with the launcher
(profiles.toml) and are listed with them; a preset of the same name takes a built-in's place.
"""

from __future__ import annotations

import functools
import json
import shutil
import os
import re
import shlex
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import card_policy

TABLE = Path(__file__).with_name("switches.toml")
PROFILES = Path(__file__).with_name("profiles.toml")
KEY = re.compile(r"^[A-Z0-9_]+$")


@dataclass
class Choice:
    value: str
    label: str
    aliases: tuple[str, ...] = ()

    def means(self, value: str) -> bool:
        return value == self.value or value in self.aliases


@dataclass
class Switch:
    id: str
    var: str | None
    group: str
    label: str
    description: str
    default: str
    choices: list[Choice]
    experiment: bool = False
    apply: str = "env"
    # True: any value may also be typed in, besides the choices (a connector name, say).
    free: bool = False
    page: str = "advanced"
    section: str = ""

    def choice_for(self, value: str) -> Choice | None:
        for c in self.choices:
            if c.means(value):
                return c
        return None

    def is_default(self, value: str) -> bool:
        c = self.choice_for(value)
        return c is not None and c.means(self.default)


@dataclass
class IngamePage:
    """A page of vkx's in-game settings menu (F10): switches.toml's `ingame_page`."""
    id: str
    label: str
    switches: list[Switch]


@dataclass
class Table:
    groups: list[tuple[str, str]]
    switches: list[Switch]
    pages: list[tuple[str, str]] = field(default_factory=list)
    ingame_pages: list[IngamePage] = field(default_factory=list)

    def by_id(self, sid: str) -> Switch:
        for s in self.switches:
            if s.id == sid:
                return s
        raise KeyError(sid)

    def has_id(self, sid: str) -> bool:
        return any(s.id == sid for s in self.switches)

    def by_var(self, var: str) -> Switch | None:
        for s in self.switches:
            if s.var == var:
                return s
        return None


def load_table(path: Path = TABLE) -> Table:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    groups = [(g["id"], g["label"]) for g in data["group"]]
    known = {g for g, _ in groups}
    pages = [(p["id"], p["label"]) for p in data["page"]]
    known_pages = dict(pages)
    if len(known_pages) != len(pages):
        raise ValueError("two pages share an id")
    switches = []
    for e in data["switch"]:
        var = e.get("var")
        sid = e.get("id") or var
        choices = [Choice(c["value"], c["label"], tuple(c.get("aliases", ()))) for c in e["choices"]]
        s = Switch(sid, var, e["group"], e["label"], e["description"], e.get("default", ""), choices,
                   bool(e.get("experiment", False)), e.get("apply", "env"), bool(e.get("free", False)),
                   e.get("page", "advanced"), e.get("section", ""))
        if "engines" in e:
            raise ValueError(f"{sid}: vkx is the only engine; drop `engines`")
        if s.page not in known_pages:
            raise ValueError(f"{sid}: unknown page {s.page}")
        if s.group not in known:
            raise ValueError(f"{sid}: unknown group {s.group}")
        if s.choice_for(s.default) is None:
            raise ValueError(f"{sid}: the default {s.default!r} is not one of its choices")
        switches.append(s)
    ids = [s.id for s in switches]
    if len(ids) != len(set(ids)):
        raise ValueError("two switches share an id")
    table = Table(groups, switches, pages)
    table.ingame_pages = _ingame_pages(table, data.get("ingame_page", []))
    return table


def _ingame_pages(table: Table, entries: list[dict]) -> list[IngamePage]:
    """The in-game menu's pages: each `rows` switch by its variable, then every switch of its `sections`
    in the table's order. A row is a switch the environment sets; none is on two pages."""
    pages, seen = [], set()
    for e in entries:
        picked = []
        for var in e.get("rows", []):
            sw = table.by_var(var)
            if sw is None:
                raise ValueError(f"in-game page {e['id']}: no switch {var}")
            picked.append(sw)
        sections = set(e.get("sections", []))
        picked += [sw for sw in table.switches if sw.section in sections and sw not in picked]
        for sw in picked:
            if sw.apply != "env" or not sw.var:
                raise ValueError(f"in-game page {e['id']}: {sw.id} is not an environment variable")
            if sw.var in seen:
                raise ValueError(f"in-game page {e['id']}: {sw.var} is on two pages")
            seen.add(sw.var)
        pages.append(IngamePage(e["id"], e["label"], picked))
    return pages


def _cell(text: str) -> str:
    return " ".join(str(text).replace("\t", " ").splitlines())


def ingame_menu(table: Table, values: dict[str, str]) -> str:
    """The run's in-game menu description (NATIV64_INGAME_MENU, vkx's settings_menu.h): tab-separated `page`,
    `row` (with the value the run starts with: `values`', else the switch's default) and `choice` lines."""
    lines = ["# The in-game settings menu of this run (F10), written by the launcher from its switches"]
    for page in table.ingame_pages:
        lines.append(f"page\t{_cell(page.id)}\t{_cell(page.label)}")
        for sw in page.switches:
            lines.append(f"row\t{sw.var}\t{_cell(sw.label)}\t{_cell(values.get(sw.var, sw.default))}")
            lines += [f"choice\t{_cell(c.value)}\t{_cell(c.label)}" for c in sw.choices]
    return "\n".join(lines) + "\n"


# The old names of the variables vkx reads, and their names now (renamed_vars.toml, the runner's own table:
# crates/nativ64-vkx/renamed-vars.toml). "" means dropped with larp: nothing reads it. A key mapped to itself
# (LARP_DATA_DIR, the standalone larp app's) keeps its name.
RENAMED = {k: v for k, v in tomllib.loads(Path(__file__).with_name("renamed_vars.toml").read_text(encoding="utf-8")).items()
           if k != v}
# Switches of the launcher's own whose readers went with larp: dropped the same way.
RENAMED.update({"NATIV64_SPEEDOMETER": ""})

# Victory's spellings of variables that still have a reader. Never forward arbitrary menu keys from an old
# settings file.
LEGACY_NAMES = {
    "VICTORY_DSP_CONVOLVE": "NATIV64_VKX_DSP_CONVOLVE",
    "VICTORY_DSP_GAIN": "NATIV64_VKX_DSP_GAIN",
}


def new_name(key: str) -> str | None:
    """The variable's name now: the renamed one, None when it was dropped, else the key itself."""
    if key in RENAMED:
        return RENAMED[key] or None
    return LEGACY_NAMES.get(key, key)


def renamed_values(values: dict) -> dict:
    """Saved choices under today's names, in their order. A dropped name goes; when the old and the new
    name are both there, the new one's value wins."""
    out: dict = {}
    for k, v in values.items():
        new = new_name(str(k))
        if new is None or (new != k and new in values):
            continue
        out.setdefault(new, v)
    return out


def renamed_extra(text: str) -> str:
    """The extra line with old variable names renamed, as `renamed_values` does: a dropped name's
    `VAR=value` or `-u VAR` goes, and the new name wins over the old one. Other words stay as written.
    A line that does not read (an open quote) or that names no old variable comes back unchanged."""
    try:
        words = shlex.split(text)
    except ValueError:
        return text
    items: list[tuple[str, str | None, list[str]]] = []  # (key or "", value, the words as written)
    i = 0
    while i < len(words):
        w = words[i]
        if w == "-u" and i + 1 < len(words) and KEY.match(words[i + 1]):
            items.append((words[i + 1], None, words[i:i + 2]))
            i += 2
            continue
        k, eq, v = w.partition("=")
        items.append((k, v, [w]) if eq and KEY.match(k) else ("", None, [w]))
        i += 1
    keys = {k for k, _, _ in items if k}
    if not keys & (set(RENAMED) | set(LEGACY_NAMES)):
        return text
    out: list[str] = []
    for k, v, written in items:
        new = new_name(k) if k else ""
        if k and (new is None or (new != k and new in keys)):
            continue
        if k and new != k:
            written = ["-u", new] if v is None else [f"{new}={v}"]
        out += written
    return shlex.join(out)


def canonical(values: dict) -> dict:
    return renamed_values(values)


def parse_line(line: str) -> tuple[str, str] | None:
    """A KEY=value line as the old play-run.sh read it: blanks around the key and value dropped."""
    if "=" not in line:
        return None
    k, v = line.split("=", 1)
    k = re.sub(r"\s", "", k)
    v = v.rstrip("\r").strip()
    if not KEY.match(k):
        return None
    return k, v


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


# The launcher's own settings

# The switches Setup: Auto picks from the card (autosetup.py). Changing one of them makes the setup Custom.
AUTO_MANAGED = (
    "NATIV64_VKX_PRESET",
    "NATIV64_VKX_UPSCALER",
    "NATIV64_VKX_UPSCALER_SCALE",
    "NATIV64_VKX_DLSS_RR",
    "NATIV64_VKX_DLSS_RR_PRETRANSP",
    "NATIV64_VKX_DLSS_FG",
    "NATIV64_VKX_MOTION_FG",
    "NATIV64_VKX_TEXTURE_QUALITY",
    "NATIV64_VKX_FRAME_RATE",
    "NATIV64_VKX_ADAPTIVE_RES",
)
# OwnSettings.ui's key for Setup: True is Auto, False is Custom. A file without it (from before Setup) is Auto unless
# the player chose graphics settings or loaded a profile (read_own).
AUTO_SETUP = "auto_setup"
# OwnSettings.ui's keys for Auto's targets on the Play page: frames a second to show, frame generation amount.
AUTO_FPS, AUTO_FG = "auto_fps", "auto_fg"
# OwnSettings.ui's key for when the player cleared Auto's stats: Auto learns only from runs after it.
AUTO_SINCE = "auto_since"


@dataclass
class OwnSettings:
    values: dict[str, str] = field(default_factory=dict)  # switch id -> value
    extra: str = ""
    ui: dict[str, bool] = field(default_factory=dict)
    # The profile last loaded, while the values are still the profile's.
    loaded_profile: str | None = None
    # The profile last picked in the list.
    picked_profile: str | None = None


# The settings vkx's in-game menu (F10) can change: the switches of switches.toml's in-game pages. It writes them to
# ingame.conf beside settings.json, and the launcher writes them there too, so whichever changed last wins at the
# launcher's next start.
_INGAME = {sw.var: sw for page in load_table().ingame_pages for sw in page.switches}
INGAME_KEYS = tuple(_INGAME)


def _ingame_value(key: str, value: str) -> bool:
    """Whether `value`, from ingame.conf, is a value the switch of `key` accepts."""
    sw = _INGAME.get(key)
    return sw is not None and "\n" not in value and (sw.free or sw.choice_for(value) is not None)


def _ingame(path: Path) -> Path:
    return path.parent / "ingame.conf"


def _read_ingame(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for line in _ingame(path).read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = new_name(k.strip()) or ""
            if _ingame_value(k, v.strip()):
                out[k] = v.strip()
    except OSError:
        pass
    return out


def ingame_changes(path: Path) -> dict[str, str]:
    """The in-game menu's changes not yet in the launcher's settings: the rows of ingame.conf, when the menu wrote
    it after the launcher's last save, whose value is not what the launcher stored. The menu writes only the rows
    the player changed, into what the launcher wrote there."""
    try:
        if _ingame(path).stat().st_mtime <= path.stat().st_mtime:
            return {}
        stored = renamed_values({str(k): str(v) for k, v in
                                 dict(json.loads(path.read_text(encoding="utf-8")).get("values", {})).items()})
    except (OSError, ValueError, AttributeError):
        return {}
    return {k: v for k, v in _read_ingame(path).items() if stored.get(k) != v}


def _write_ingame(path: Path, values: dict[str, str]) -> None:
    lines = ["# The in-game menu's settings (F10); the launcher keeps them in step"]
    lines += [f"{k}={values.get(k, '')}" for k in INGAME_KEYS if k in values]
    _atomic_write(_ingame(path), "\n".join(lines) + "\n")


# The built-in profiles were named "vkx <name>" while the launcher had two engines ("vkx diagnostics" is now
# "Diagnostics"). Saved settings, the user's presets and exported files that name one by its old name load under
# today's name; nothing is written back until the next save.
OLD_PROFILE_PREFIX = "vkx "


def renamed_profile(name: str, builtins) -> str:
    """The built-in profile's name now when `name` is its old "vkx ..." name; else `name` itself."""
    if name.startswith(OLD_PROFILE_PREFIX):
        rest = name[len(OLD_PROFILE_PREFIX):]
        new = rest[:1].upper() + rest[1:]
        if new in builtins:
            return new
    return name


@functools.cache
def _builtin_names() -> frozenset[str]:
    try:
        return frozenset(load_profiles(PROFILES))
    except (OSError, ValueError):
        return frozenset()


def read_own(path: Path) -> OwnSettings:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return OwnSettings()
    # Saved under older names: read under today's (written back with the next change).
    values = renamed_values({str(k): str(v) for k, v in dict(data.get("values", {})).items()})
    ui = data.get("ui", {})
    ui = dict(ui) if isinstance(ui, dict) else {}
    if AUTO_SETUP not in ui:
        # A file from before Setup: Custom if the player chose graphics settings or loaded a profile (before the
        # in-game menu's rows are put in: under Auto those are compared with Auto's in Store.own).
        ui[AUTO_SETUP] = not _profile_name(data, "loaded") and not any(k in values for k in AUTO_MANAGED)
    try:  # the in-game menu's choices, when it wrote them after the launcher last saved
        if _ingame(path).stat().st_mtime > path.stat().st_mtime:
            values.update(_read_ingame(path))
    except OSError:
        pass
    return OwnSettings(values, renamed_extra(str(data.get("extra", ""))), ui,
                       _profile_name(data, "loaded"), _profile_name(data, "picked"))


def _profile_name(data: dict, kind: str) -> str | None:
    """The profile last loaded (`kind` "loaded", saved as `profile`) or picked ("picked", saved as `picked`).
    A file of the launcher with two engines kept one per engine (`loaded_profiles`, `picked_profiles`): only
    vkx's still names a profile in the list. Its `loaded_profile` was larp's, as in a file from before the
    engines, so it is not read."""
    key = "profile" if kind == "loaded" else "picked"
    if key in data:
        name = data.get(key)
    else:
        name = dict(data.get(f"{kind}_profiles") or {}).get("vkx")
    return renamed_profile(name, _builtin_names()) if isinstance(name, str) and name else None


def write_own(path: Path, own: OwnSettings) -> None:
    data = {"values": own.values, "extra": own.extra}
    if own.loaded_profile:
        data["profile"] = own.loaded_profile
    if own.picked_profile:
        data["picked"] = own.picked_profile
    if own.ui:
        data["ui"] = own.ui
    _atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")
    _write_ingame(path, own.values)


class Store:
    """Store settings in JSON; archive the old line-based file on first use."""

    def __init__(self, table: Table, victory_file: Path, own_file: Path):
        self.table = table
        self.own_file = own_file
        archive = victory_file.with_suffix(".txt.imported")
        importing = victory_file.is_file() and not victory_file.is_symlink() and not os.path.lexists(archive)
        own = self.own()
        migrated = canonical(own.values)
        if importing:
            # Refuse to overwrite malformed JSON with defaults during import.
            if own_file.exists():
                json.loads(own_file.read_text(encoding="utf-8"))
            lines = dict(kv for line in victory_file.read_text(encoding="utf-8", errors="replace").splitlines()
                         if (kv := parse_line(line)) and kv[0] in LEGACY_NAMES)
            overrides = []
            for old, value in lines.items():
                key = LEGACY_NAMES[old]
                if table.by_var(key):
                    migrated.setdefault(key, value)
                else:
                    overrides.extend([f"{key}={value}"] if value else ["-u", key])
            # Existing explicit overrides win over imported ones.
            own.extra = " ".join(filter(None, (shlex.join(overrides), own.extra)))
        if importing or migrated != own.values:
            own.loaded_profile = None
            own.values = migrated
            write_own(own_file, own)
        if importing:
            victory_file.rename(archive)

    def own(self) -> OwnSettings:
        own = read_own(self.own_file)
        if self.auto_values is not None and not self._reading and self._auto(own):
            changed = {k: v for k, v in ingame_changes(self.own_file).items() if k in AUTO_MANAGED}
            auto: dict[str, str] = {}
            if changed:
                self._reading = True
                try:
                    auto = {k: v for k, v in self.auto_values().items() if self.table.has_id(k)}
                finally:
                    self._reading = False
                # The menu saves the rows changed in the game, which started with Auto's values.
                changed = {k: v for k, v in changed.items() if auto.get(k, self.table.by_id(k).default) != v}
            if changed:
                # The in-game menu changed a setting Auto picks: Custom, from Auto's choices with those changes.
                auto.update(changed)
                self._update_choices(own, auto, None)
                own.ui[AUTO_SETUP] = False
                own.loaded_profile = None
                write_own(self.own_file, own)
        return own

    _reading = False  # in own(), asking for Auto's values

    # Auto's values for the managed switches (Core sets it: they depend on the card). None: Auto is not known
    # here, and changing a managed switch keeps the other stored values as they are.
    auto_values: Callable[[], dict[str, str]] | None = None

    @staticmethod
    def _auto(own: OwnSettings) -> bool:
        return bool(own.ui.get(AUTO_SETUP, True))  # read_own decides for a file from before Setup

    def auto_setup(self) -> bool:
        """Setup: Auto (True) or Custom."""
        return self._auto(self.own())

    def set_auto_setup(self, on: bool) -> None:
        """Auto leaves the stored values alone and runs its own over them. Custom goes back to the player's own
        values, or starts from what Auto chose when there are none."""
        own = self.own()
        if self._auto(own) == on and AUTO_SETUP in own.ui:
            return
        if not on and self._auto(own) and not any(k in own.values for k in AUTO_MANAGED):
            self._take_auto(own)  # nothing of the player's own to go back to
        own.ui[AUTO_SETUP] = on
        if on:
            own.loaded_profile = None
        write_own(self.own_file, own)

    def auto_targets(self) -> tuple[int, int]:
        """Auto's targets: frames a second to show (60) and the frame generation amount (1: none)."""
        ui = self.own().ui
        fps, fg = ui.get(AUTO_FPS), ui.get(AUTO_FG)
        fps = fps if isinstance(fps, int) and not isinstance(fps, bool) and 30 <= fps <= 1000 else 60
        fg = fg if isinstance(fg, int) and not isinstance(fg, bool) and 1 <= fg <= 6 else 1
        return fps, fg

    def set_auto_targets(self, fps: int | None = None, fg: int | None = None) -> None:
        """Changing a target keeps Setup on Auto: Auto plans around it."""
        own = self.own()
        if fps is not None:
            own.ui[AUTO_FPS] = int(fps)
        if fg is not None:
            own.ui[AUTO_FG] = int(fg)
        write_own(self.own_file, own)

    def auto_since(self) -> float:
        """When the player last cleared Auto's stats (0: never). Auto learns only from runs after it."""
        since = self.own().ui.get(AUTO_SINCE)
        return float(since) if isinstance(since, (int, float)) and not isinstance(since, bool) and since > 0 else 0.0

    def clear_auto_history(self, now: float) -> None:
        """Auto forgets the runs so far: the run logs stay, Auto stops reading the ones before `now`."""
        own = self.own()
        own.ui[AUTO_SINCE] = float(now)
        write_own(self.own_file, own)

    def _take_auto(self, own: OwnSettings) -> None:
        """Store Auto's choices as the player's, the step from Auto to Custom."""
        if self.auto_values is not None:
            self._update_choices(own, {k: v for k, v in self.auto_values().items()
                                       if self.table.has_id(k)}, None)

    def set_ui(self, key: str, value: bool) -> None:
        own = self.own()
        own.ui[key] = value
        write_own(self.own_file, own)

    def values(self) -> dict[str, str]:
        """Each switch's saved value, or its default."""
        own = self.own().values
        return {s.id: own.get(s.id, s.default) for s in self.table.switches}

    def extra(self) -> str:
        return self.own().extra

    def set_many(self, values: dict[str, str | None], extra: str | None = None) -> None:
        """Stores the given choices. None resets a switch to its default."""
        own = self.own()
        custom = self._auto(own) and any(k in AUTO_MANAGED for k in values)
        if custom:
            # A managed switch changed under Auto: Custom, from Auto's choices with this change.
            self._take_auto(own)
            own.ui[AUTO_SETUP] = False
        if self._update_choices(own, values, extra) or custom:
            # The profile loaded is no longer what runs.
            own.loaded_profile = None
            write_own(self.own_file, own)

    def _update_choices(self, own: OwnSettings, values: dict[str, str | None], extra: str | None) -> bool:
        own_changed = False
        for sid, choice in values.items():
            s = self.table.by_id(sid)
            value = s.default if choice is None else choice
            # A chosen card stays chosen even if the detected vendor changes.
            if choice is None or (s.apply != "card" and s.is_default(value)):
                own_changed |= own.values.pop(sid, None) is not None
            elif own.values.get(sid) != value:
                own.values[sid] = value
                own_changed = True
        if extra is not None and extra != own.extra:
            own.extra = extra
            own_changed = True
        return own_changed

    def set(self, sid: str, value: str) -> None:
        self.set_many({sid: value})

    def picked_profile(self) -> str | None:
        return self.own().picked_profile

    def set_picked_profile(self, name: str | None) -> None:
        own = self.own()
        if own.picked_profile != (name or None):
            own.picked_profile = name or None
            write_own(self.own_file, own)

    def defaults(self) -> None:
        """Reset every switch and clear the extra line; the setup goes back to Auto."""
        self.apply_snapshot({}, auto=True)

    def snapshot(self) -> dict:
        """The values of the switches and the extra line: under Auto, Auto's for the managed ones (what runs)."""
        values = self.values()
        if self.auto_values is not None and self._auto(self.own()):
            values.update({k: v for k, v in self.auto_values().items() if k in values})
        if "card" not in self.own().values:
            values.pop("card", None)  # Keep automatic selection when loading this preset.
        return {"values": values, "extra": self.extra()}

    def apply_snapshot(self, snap: dict, *, profile: str | None = None, auto: bool = False) -> None:
        """Ordinary snapshots reset unspecified switches. A changes-only profile keeps
        other choices and the extra line so the same scene can be compared. A profile or preset makes the setup
        Custom (a changes-only one only if it sets a managed switch, from Auto's choices); `auto` makes it Auto."""
        partial = snap.get("changes_only") is True
        choices = canonical(snap.get("values", {}))
        vals: dict[str, str | None] = {s.id: None for s in self.table.switches if not partial or s.id in choices}
        for k, v in choices.items():
            if k in vals:
                vals[k] = str(v)
        own = self.own()
        was_auto = self._auto(own)
        now_auto = auto or (was_auto and partial and not any(k in AUTO_MANAGED for k in choices))
        if was_auto and not now_auto and partial:
            self._take_auto(own)
        setup_changed = own.ui.get(AUTO_SETUP) != now_auto
        own.ui[AUTO_SETUP] = now_auto
        changed = self._update_choices(own, vals, None if partial else str(snap.get("extra", "")))
        if changed or setup_changed or own.loaded_profile != profile:
            own.loaded_profile = profile or None
            write_own(self.own_file, own)

    def forget_profile(self, name: str) -> None:
        own = self.own()
        changed = False
        if own.loaded_profile == name:
            own.loaded_profile, changed = None, True
        if own.picked_profile == name:
            own.picked_profile, changed = None, True
        if changed:
            write_own(self.own_file, own)


# Built-in profiles


@dataclass
class Profile:
    name: str
    values: dict[str, str]  # switch id -> value, the ones that differ from the defaults
    extra: str = ""
    played: bool = False
    about: str = ""
    base_profile: str | None = None  # another built-in profile
    base_preset: str | None = None  # the user's preset of this name, if there is one
    changes_only: bool = False
    rtx_series: tuple[int, ...] = ()  # Optional GUI filter by GeForce generation.


def load_profiles(path: Path = PROFILES) -> dict[str, Profile]:
    """The profiles of profiles.toml, in the file's order. Ids and values are checked against
    the table by `check_profiles` (a test), not here."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    out: dict[str, Profile] = {}
    for e in data.get("profile", []):
        name = str(e.get("name", "")).strip()
        if not name:
            raise ValueError(f"{path.name}: a profile without a name")
        if name in out:
            raise ValueError(f"{path.name}: two profiles named {name!r}")
        extra = e.get("extra", "")
        if isinstance(extra, list):
            extra = " ".join(str(w) for w in extra)
        base = dict(e.get("base", {}))
        if set(base) - {"profile", "preset"} or len(base) > 1:
            raise ValueError(f"{path.name}: {name}: base is {{ profile = ... }} or {{ preset = ... }}")
        if "engine" in e:
            raise ValueError(f"{path.name}: {name}: vkx is the only engine; drop `engine`")
        series = e.get("rtx_series", [])
        if not isinstance(series, list) or any(v not in card_policy.GEFORCE_SERIES for v in series):
            raise ValueError(f"{name}: expected GeForce series numbers")
        out[name] = Profile(name, {str(k): str(v) for k, v in dict(e.get("values", {})).items()}, str(extra),
                            bool(e.get("played", False)), str(e.get("about", "")),
                            base.get("profile"), base.get("preset"), e.get("changes_only") is True, tuple(series))
    return out


def check_profiles(table: Table, profiles: dict[str, Profile]) -> list[str]:
    """What is wrong in the profiles: unknown switch ids, values a switch does not offer, bases
    that are not there or that go round, extra lines that do not read."""
    from .compose import parse_extra  # (compose imports this module)

    errors = []
    for p in profiles.values():
        for sid, value in p.values.items():
            try:
                s = table.by_id(sid)
            except KeyError:
                errors.append(f"{p.name}: no switch {sid}")
                continue
            if s.choice_for(value) is None and not (s.free and value):
                errors.append(f"{p.name}: {sid}={value!r} is not one of the switch's values")
        if p.base_profile is not None and p.base_profile not in profiles:
            errors.append(f"{p.name}: no built-in profile {p.base_profile!r} to start from")
        errors += [f"{p.name}: {e}" for e in parse_extra(p.extra)[1]]
        seen, at = {p.name}, p
        while at.base_profile in profiles:
            at = profiles[at.base_profile]
            if at.name in seen:
                errors.append(f"{p.name}: its bases go round")
                break
            seen.add(at.name)
    return errors


def _renamed_snapshot(snap: dict) -> dict:
    """A preset's values and extra line under today's variable names (renamed_values, renamed_extra)."""
    out = dict(snap)
    if isinstance(snap.get("values"), dict):
        out["values"] = renamed_values(snap["values"])
    if "extra" in snap:
        out["extra"] = renamed_extra(str(snap["extra"]))
    return out


# A profile exported to a file of its own (Presets.export_to / import_from).
EXPORT_FORMAT = "nativ64-launcher profile"


def presets_file(config: Path) -> Path:
    """The user's presets. The launcher with two engines kept vkx's here and larp's in presets.json, which
    stays on disk untouched and is no longer read."""
    return config / "presets-vkx.json"


class Presets:
    """The profile list: the user's presets (presets_file) and the built-in profiles (profiles.toml), one
    list. A preset of the user's with a built-in's name takes its place."""

    def __init__(self, path: Path, profiles: Path = PROFILES):
        self.path = path
        self.profiles_path = profiles
        self._profiles: dict[str, Profile] | None = None

    def user(self) -> dict[str, dict]:
        """The user's presets, as presets.json holds them."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        out = {str(k): _renamed_snapshot(v) for k, v in dict(data).items() if isinstance(v, dict)}
        # A preset in place of a built-in, saved under the built-in's old name, keeps taking its place.
        for old in [k for k in out if k.startswith(OLD_PROFILE_PREFIX)]:
            new = renamed_profile(old, self.profiles())
            if new != old and new not in out:
                out[new] = out.pop(old)
        return out

    def profiles(self) -> dict[str, Profile]:
        if self._profiles is None:
            self._profiles = load_profiles(self.profiles_path) if self.profiles_path.is_file() else {}
        return self._profiles

    def is_builtin(self, name: str) -> bool:
        """Whether the name in the list is a built-in profile (no preset of the user's has it)."""
        return name in self.profiles() and name not in self.user()

    def profile(self, name: str, user: dict[str, dict] | None = None, seen: tuple[str, ...] = ()) -> dict:
        """The built-in profile as a preset: its base, then its values and extra line."""
        p = self.profiles()[name]
        if name in seen:
            raise ValueError(f"the bases of the profile {name!r} go round")
        user = self.user() if user is None else user
        if p.base_profile is not None:
            base = self.profile(p.base_profile, user, (*seen, name))
        elif p.base_preset is not None and p.base_preset in user:
            base = user[p.base_preset]
        else:
            base = {}
        values = {str(k): str(v) for k, v in dict(base.get("values", {})).items()}
        values.update(p.values)
        extra = " ".join(x for x in (str(base.get("extra", "")).strip(), p.extra) if x)
        if p.changes_only:
            return {"values": values, "extra": "", "changes_only": True}
        return {"values": values, "extra": extra}

    def all(self) -> dict[str, dict]:
        user = self.user()
        out = {name: self.profile(name, user) for name in self.profiles() if name not in user}
        out.update(user)
        return out

    def names(self, *, card: str | None = None, automatic: str | None = None) -> list[str]:
        """The GUI filters by the card Load would select. CLI inventory stays complete."""
        profiles = self.profiles()
        user = self.user()
        names = [*profiles, *sorted(user.keys() - profiles.keys(), key=str.casefold)]
        if card is None:
            return names
        visible = []
        for name in names:
            snap = user[name] if name in user else self.profile(name, user)
            # Unpinned snapshots restore Automatic. Partial profiles keep the current card.
            default = card if snap.get("changes_only") is True else automatic
            if snap.get("values", {}).get("card", default) == card:
                visible.append(name)
        return visible

    def save(self, name: str, snap: dict) -> None:
        """Saves a preset of the user's (under a built-in's name too: it then takes its place)."""
        name = name.strip()
        if not name:
            raise ValueError("a preset needs a name")
        data = self.user()
        data[name] = snap
        _atomic_write(self.path, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def resolve(self, name: str) -> str:
        """The name in today's list: a built-in's old "vkx ..." name gives its name now."""
        return name if name in self.user() else renamed_profile(name, self.profiles())

    def get(self, name: str) -> dict:
        name = self.resolve(name)
        user = self.user()
        if name in user:
            return user[name]
        if name in self.profiles():
            return self.profile(name, user)
        raise KeyError(name)

    def rename(self, old: str, new: str) -> None:
        """Renames a preset of the user's (a built-in profile keeps its name)."""
        new = new.strip()
        data = self.user()
        if old not in data:
            raise ValueError(f"{old!r} is a built-in profile; it cannot be renamed" if old in self.profiles()
                             else f"no preset {old!r}")
        if not new:
            raise ValueError("a preset needs a name")
        if new in data and new != old:
            raise ValueError(f"there is already a preset {new!r}")
        data[new] = data.pop(old)
        _atomic_write(self.path, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def export_to(self, name: str, file: Path) -> None:
        """Writes the profile to a file of its own. It still says `"engine": "vkx"`, so that a launcher with two
        engines puts it in vkx's list."""
        snap = self.get(name)
        data = {"format": EXPORT_FORMAT, "engine": "vkx", "name": name,
                "values": dict(snap.get("values", {})), "extra": str(snap.get("extra", ""))}
        if snap.get("changes_only") is True:
            data["changes_only"] = True
        _atomic_write(file, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def import_from(self, file: Path) -> str:
        """Adds the profile of an exported file to the list; returns its name. A profile a launcher with two
        engines exported for larp loads too: its settings that vkx also has keep their values."""
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"{file.name} is not a profile file: {e}") from e
        if not isinstance(data, dict) or data.get("format") != EXPORT_FORMAT:
            raise ValueError(f"{file.name} is not a profile exported by the launcher")
        name = renamed_profile(str(data.get("name", "")).strip() or file.stem, self.profiles())
        base, n = name, 1
        while name in self.user() or name in self.profiles():
            n += 1
            name = f"{base} ({n})"
        snap = _renamed_snapshot({"values": {str(k): str(v) for k, v in dict(data.get("values", {})).items()},
                                  "extra": str(data.get("extra", ""))})
        if data.get("changes_only") is True:
            snap["changes_only"] = True
        self.save(name, snap)
        return name

    def delete(self, name: str) -> None:
        """Deletes the user's preset of that name. A built-in profile cannot be deleted."""
        data = self.user()
        if data.pop(name, None) is not None:
            _atomic_write(self.path, json.dumps(data, indent=2, sort_keys=True) + "\n")
        elif name in self.profiles():
            raise ValueError(f"{name!r} is a built-in profile; it cannot be deleted")
