"""Mods built on VISE, the MIT script extender (github.com/letilav0/VISE): the Mods page's choices and what the
launcher reads from a VISE folder.

The launcher ships VISE, built from its pinned upstream source by tools/mods/build-mods.sh into `mods/` beside the
runner (`bundled.json` lists what is there). Turned on, the bundled VISE is copied to the player's own folder,
$XDG_DATA_HOME/nativ64/mods/vise, which it writes its log and settings to, and refreshed when the launcher ships a
newer one; the player's vise.ini, scripts and plugins stay. A player can pick a VISE folder of their own instead.
With mods on, a run gets `NATIV64_VISE_DIR=<folder>` and the runner opens
the folder's libvise_core.so itself, once the game's image is mapped and nativ64's patches are placed
(crates/nativ64-loader/src/mods.rs). Benchmarks and Prepare never load mods. Nothing here writes into the folder
except moving a plugin or a script in or out of its `.disabled` folder, as VISE's own vise-manage does.

The choices live in `mods.json` beside settings.json (mode 0600, versioned), like folders.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

VERSION = 1
FILE = "mods.json"
VAR = "NATIV64_VISE_DIR"
CORE = "libvise_core.so"
MANIFEST = "vise-bundle.json"
LOG = "vise.log"
TARGET_BUILD = "1.0.2.1"
DISABLED = ".disabled"
# Plugin and script folders of a VISE folder, and the files of each the launcher lists.
KINDS = {"plugins": (".so",), "scripts": (".luau",)}
# The runner's log lines about VISE (mods.rs).
LINE = "nativ64-mods: "
NAME = re.compile(r"^[^/\x00]+$")
# The mods the launcher ships: <runner's folder>/mods/bundled.json and a folder per mod.
SHIPPED_INDEX = "bundled.json"
SHIPPED_DIR = "mods"
# In an installed copy of a shipped mod: the version and commit it was copied from.
STAMP = ".nativ64-bundled.json"
BUNDLED, FOLDER, NONE = "bundled", "folder", "none"
"""VISE sources: the included copy, a folder the player chose, or none (Villain Wear alone)."""
# Villain Wear and its add-on NSFWear (github.com/Villain-GH): mods for the PengVIn interface, which the runner hosts
# itself (crates/nativ64-loader/src/pengvin). Installed beside VISE under mods_home; the runner gets the folder and the
# mods to load. Their data goes to mods_home/.pengvin/data/<mod>.
PENGVIN_DIR_VAR = "NATIV64_PENGVIN_DIR"
PENGVIN_MODS_VAR = "NATIV64_PENGVIN_MODS"
WEAR, NSFWEAR = "villain-wear", "nsfwear"
# The Wear setting: off, Villain Wear, or Villain Wear with NSFWear (adult content).
WEAR_OFF, WEAR_ON, WEAR_NSFW = "off", "on", "nsfw"


class ModsError(Exception):
    pass


@dataclass
class Settings:
    data: dict = field(default_factory=dict)
    writable: bool = True
    note: str = ""

    @property
    def on(self) -> bool:
        return self.writable and self.data.get("vise_on") is True

    @property
    def source(self) -> str:
        """BUNDLED (the launcher's VISE), FOLDER (one the player chose) or NONE (no VISE: Villain Wear alone). A
        file from before the bundled VISE that names a folder keeps it."""
        value = self.data.get("vise_source")
        if value in (BUNDLED, FOLDER, NONE):
            return value
        return FOLDER if self.data.get("vise_dir") else BUNDLED

    @property
    def chosen(self) -> Path | None:
        """The folder the player picked, whichever source is on."""
        value = self.data.get("vise_dir") if self.writable else None
        return Path(value) if isinstance(value, str) and os.path.isabs(value) else None

    def folder_in(self, own: Path | None) -> Path | None:
        """The VISE folder of the source: the installed copy under `own` (mods_home), the chosen folder, or None."""
        if self.source == NONE:
            return None
        if self.source == BUNDLED:
            return own / "vise" if own else None
        return self.chosen

    @property
    def wear(self) -> str:
        value = self.data.get("wear") if self.writable else None
        return value if value in (WEAR_ON, WEAR_NSFW) else WEAR_OFF

    @property
    def wear_mods(self) -> list[str]:
        """The PengVIn mods a run loads: with Mods on, Villain Wear, and NSFWear after it when chosen."""
        if not self.on or self.wear == WEAR_OFF:
            return []
        return [WEAR, NSFWEAR] if self.wear == WEAR_NSFW else [WEAR]

    @property
    def generation(self) -> int:
        value = self.data.get("generation")
        return value if isinstance(value, int) else 0


def read(config: Path) -> Settings:
    path = config / FILE
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings()
    except OSError as e:
        return Settings(writable=False, note=f"Cannot read {FILE}: {e.strerror}")
    try:
        data = json.loads(raw)
    except ValueError:
        return Settings(writable=False, note=f"{FILE} is not valid JSON; mods stay off")
    if not isinstance(data, dict):
        return Settings(writable=False, note=f"{FILE} is not valid; mods stay off")
    if data.get("version") != VERSION:
        return Settings(data=data, writable=False,
                        note=f"{FILE} is from a newer launcher (version {data.get('version')!r}); "
                             "mods stay off and cannot be changed here")
    return Settings(data=data)


def write(config: Path, changes: dict) -> Settings:
    """Apply `changes` (None removes a key) and write atomically, mode 0600."""
    now = read(config)
    if not now.writable:
        raise ModsError(now.note)
    data = dict(now.data)
    for k, v in changes.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    data["version"] = VERSION
    data["generation"] = now.generation + 1
    config.mkdir(parents=True, exist_ok=True)
    tmp = config / f".{FILE}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, config / FILE)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return Settings(data=data)


def enabled_folder(config: Path, own: Path | None = None) -> Path | None:
    """The VISE folder a run loads: mods on, and the bundled copy under `own` (mods_home) or the chosen folder."""
    s = read(config)
    return s.folder_in(own) if s.on else None


def wear_mods(config: Path) -> list[str]:
    return read(config).wear_mods


def mods_home(data: Path) -> Path:
    """Where shipped mods are installed for the player: <XDG_DATA_HOME>/nativ64/mods."""
    return data / "nativ64" / "mods"


def data_dir(home: Path, name: str) -> Path:
    """A PengVIn mod's own folder (settings, saved looks), as the runner names it: <mods home>/.pengvin/data/<mod>."""
    return home / ".pengvin" / "data" / name


@dataclass
class Shipped:
    name: str
    title: str
    version: str
    upstream: str
    commit: str
    folder: Path
    build: str = ""  # our build of that version (bundled.json "build"): a new one is copied again


def shipped(runner: Path) -> dict[str, Shipped]:
    """The mods this launcher ships, by name: <runner's folder>/mods/bundled.json, each with its folder."""
    root = runner.parent / SHIPPED_DIR
    try:
        entries = json.loads((root / SHIPPED_INDEX).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict) or not NAME.match(str(e.get("name", ""))):
            continue
        folder = root / str(e["name"])
        if folder.is_dir():
            out[str(e["name"])] = Shipped(str(e["name"]), str(e.get("title") or e["name"]), str(e.get("version", "")),
                                          str(e.get("upstream", "")), str(e.get("commit", "")), folder,
                                          str(e.get("build", "")))
    return out


# Files of a shipped VISE the player owns once installed: never replaced.
KEEP = {"vise.ini"}


def install(mod: Shipped, dest: Path) -> bool:
    """Copies a shipped mod to `dest` when it is not there or is another version. The player's files stay: KEEP, and
    anything the shipped mod does not have. A shipped plugin the player turned off is updated where it is, in
    .disabled. VISE's plugins and scripts folders exist afterwards, so the player can add mods before a first Play.
    Returns whether anything was copied."""
    copied = _copy(mod, dest)
    if mod.name == "vise":
        for kind in KINDS:
            (dest / kind).mkdir(exist_ok=True, mode=0o755)
    return copied


def _copy(mod: Shipped, dest: Path) -> bool:
    stamp = {"version": mod.version, "commit": mod.commit} | ({"build": mod.build} if mod.build else {})
    marker = CORE if mod.name == "vise" else "mod.toml"
    try:
        if json.loads((dest / STAMP).read_text(encoding="utf-8")) == stamp and (dest / marker).is_file():
            return False
    except (OSError, ValueError):
        pass
    dest.mkdir(parents=True, exist_ok=True, mode=0o755)
    for path in sorted(mod.folder.rglob("*")):
        rel = path.relative_to(mod.folder)
        if path.is_symlink():
            continue
        target = dest / rel
        if path.is_dir():
            target.mkdir(exist_ok=True, mode=0o755)
            continue
        if str(rel) in KEEP and target.exists():
            continue
        if rel.parent.name in KINDS and not target.exists() and (target.parent / DISABLED / rel.name).exists():
            target = target.parent / DISABLED / rel.name
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        shutil.copyfile(path, tmp)
        os.chmod(tmp, 0o755 if os.access(path, os.X_OK) else 0o644)
        os.replace(tmp, target)
    tmp = dest / f".{STAMP}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(stamp) + "\n", encoding="utf-8")
    os.replace(tmp, dest / STAMP)
    return True


@dataclass
class Item:
    kind: str  # "plugins" or "scripts"
    name: str
    on: bool


@dataclass
class Bundle:
    folder: Path
    version: str = ""
    platform: str = ""
    target_build: str = ""
    problems: list[str] = field(default_factory=list)  # keep the runner from loading VISE
    notes: list[str] = field(default_factory=list)  # worth knowing, VISE still loads
    items: list[Item] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return not self.problems


def _safe(path: Path, what: str, uid: int) -> str | None:
    """The runner's own check (mods.rs `check`): this user's, and not writable by anyone."""
    try:
        st = path.stat()
    except OSError as e:
        return f"{what} {path.name or path}: {e.strerror}"
    if st.st_uid != uid:
        return f"{what} {path} belongs to another user"
    if st.st_mode & 0o002:
        return f"{what} {path} can be written by anyone"
    return None


def _manifest(folder: Path) -> dict:
    try:
        data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("schema") == "vise.bundle_manifest.v1" else {}


def items(folder: Path) -> list[Item]:
    """The plugins and scripts of a VISE folder, on (in their folder) and off (in its .disabled)."""
    out: list[Item] = []
    for kind, suffixes in KINDS.items():
        for on, where in ((True, folder / kind), (False, folder / kind / DISABLED)):
            try:
                entries = sorted(os.scandir(where), key=lambda e: e.name.lower())
            except OSError:
                continue
            for e in entries:
                if e.is_file(follow_symlinks=False) and e.name.endswith(suffixes):
                    out.append(Item(kind, e.name, on))
    return out


def inspect(folder: Path, uid: int | None = None) -> Bundle:
    """What the Mods page shows of a VISE folder, and whether the runner can load it."""
    uid = os.getuid() if uid is None else uid
    b = Bundle(folder)
    if not folder.is_absolute():
        b.problems.append("The VISE folder must be an absolute path.")
        return b
    if not folder.is_dir():
        b.problems.append(f"{folder} is not a folder. Connect its drive, or choose the folder again.")
        return b
    m = _manifest(folder)
    b.version = str(m.get("version") or "")
    b.platform = str(m.get("platform") or "")
    b.target_build = str(m.get("target_build") or "")
    if (folder / "xinput1_4.dll").exists() or b.platform == "windows-x64":
        b.problems.append("This is VISE's Windows bundle. Download VISE-Linux-Runner-Bundle-<version>-linux-x64.tar.gz "
                          "from VISE's releases and extract it instead.")
        return b
    if not (folder / CORE).is_file():
        b.problems.append(f"No {CORE} in {folder}. Pick the folder you extracted VISE's Linux runner bundle to.")
        return b
    for path, what in ((folder, "The folder"), (folder / CORE, "The library")):
        if why := _safe(path, what, uid):
            b.problems.append(f"{why}. The game loads this library, so only your own files are used.")
    if not m:
        b.notes.append(f"No {MANIFEST}: the VISE version is unknown.")
    if b.target_build and b.target_build != TARGET_BUILD:
        b.notes.append(f"This VISE targets game build {b.target_build}; nativ64 runs {TARGET_BUILD}.")
    asi = [p.name for p in (folder / "plugins").glob("*.asi")]
    if asi:
        b.notes.append("Windows plugins (.asi) do not load on Linux: " + ", ".join(sorted(asi)) + ".")
    b.items = items(folder)
    return b


def toggle(folder: Path, kind: str, name: str, on: bool) -> None:
    """Moves a plugin or script in or out of its `.disabled` folder (VISE's own way to turn one off)."""
    if kind not in KINDS or not NAME.match(name) or name in (".", "..") or not name.endswith(KINDS[kind]):
        raise ModsError(f"Not a VISE {kind[:-1]}: {name}")
    base = folder / kind
    src, dst = (base / DISABLED / name, base / name) if on else (base / name, base / DISABLED / name)
    if src.is_symlink() or not src.is_file():
        raise ModsError(f"{src} is not a file")
    if dst.exists() or dst.is_symlink():
        raise ModsError(f"{dst} already exists; move one of them yourself")
    dst.parent.mkdir(exist_ok=True)
    try:
        os.rename(src, dst)
    except OSError as e:
        raise ModsError(f"Cannot move {name}: {e.strerror}") from e


# Adding mods: what an archive may hold, and how much.
ARCHIVES = (".zip", ".tar.gz", ".tgz", ".tar.xz", ".tar")
MOST_BYTES = 1 << 30
MOST_FILES = 5000


def _place(rel: str) -> tuple[str, ...] | None:
    """Where a member of a mod goes in the VISE folder, as path parts: the part from its plugins/ or scripts/ folder
    on, or by its suffix for a bare plugin or script. None: not part of a VISE mod (a readme, a Windows build)."""
    parts = tuple(p for p in rel.replace("\\", "/").split("/") if p not in ("", "."))
    if not parts or any(p == ".." or "\x00" in p for p in parts):
        return None
    for i, p in enumerate(parts):
        if p in KINDS and i + 1 < len(parts):
            out = parts[i:]
            return out if DISABLED not in out else None
    if len(parts) >= 1:
        for kind, suffixes in KINDS.items():
            if parts[-1].endswith(suffixes):
                return (kind, parts[-1])
    return None


def _members(archive: Path) -> list[tuple[str, int, object]]:
    """(name, size, handle) of an archive's regular files; ModsError for links, devices or a size past the limits."""
    import tarfile
    import zipfile
    out = []
    if archive.name.lower().endswith(".zip"):
        try:
            z = zipfile.ZipFile(archive)
        except (OSError, zipfile.BadZipFile) as e:
            raise ModsError(f"{archive.name} is not a zip file: {e}") from e
        for info in z.infolist():
            if info.is_dir():
                continue
            if (info.external_attr >> 16) & 0o170000 not in (0, 0o100000):
                raise ModsError(f"{archive.name} holds a link or a special file ({info.filename}); not added")
            out.append((info.filename, info.file_size, (z, info)))
    else:
        try:
            t = tarfile.open(archive)
        except (OSError, tarfile.TarError) as e:
            raise ModsError(f"{archive.name} is not a tar archive: {e}") from e
        for m in t.getmembers():
            if m.isdir():
                continue
            if not m.isfile():
                raise ModsError(f"{archive.name} holds a link or a special file ({m.name}); not added")
            out.append((m.name, m.size, (t, m)))
    if len(out) > MOST_FILES or sum(size for _, size, _ in out) > MOST_BYTES:
        raise ModsError(f"{archive.name} is larger than a mod should be; not added")
    return out


def _read(handle) -> bytes:
    owner, member = handle
    if hasattr(owner, "extractfile"):
        f = owner.extractfile(member)
        return f.read() if f else b""
    return owner.read(member)


def _write_into(folder: Path, parts: tuple[str, ...], data: bytes, executable: bool) -> Path:
    target = folder.joinpath(*parts)
    base = folder.resolve()
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    if base not in target.parent.resolve().parents and target.parent.resolve() != base:
        raise ModsError(f"{'/'.join(parts)} would land outside the VISE folder; not added")
    if target.is_symlink():
        raise ModsError(f"{target} is a link; not replaced")
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o755 if executable else 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, target)
    return target


def add(folder: Path, source: Path) -> list[str]:
    """Adds a mod to a VISE folder: a plugin (.so), a Luau script (.luau), or an archive (ARCHIVES) whose plugins/ and
    scripts/ go to the folder's own. A file of the same name is replaced (an update). Returns what was added, as
    paths in the folder. ModsError when nothing in it is a VISE mod, or the archive is refused."""
    if not (folder / CORE).is_file():
        raise ModsError("Turn Mods on first: the VISE folder is not there yet.")
    name = source.name.lower()
    if source.is_symlink() or not source.is_file():
        raise ModsError(f"{source} is not a file")
    if name.endswith(ARCHIVES):
        placed = [(parts, h) for rel, _, h in _members(source) if (parts := _place(rel))]
        if not placed:
            raise ModsError(f"{source.name} has no plugins (.so) or Luau scripts (.luau) for VISE")
        if any(p[-1] == CORE for p, _ in placed) or any(p[-1].endswith((".dll", ".asi")) for p, _ in placed):
            raise ModsError(f"{source.name} is a VISE build or a Windows mod, not a mod for VISE on Linux")
        added = []
        for parts, handle in placed:
            data = _read(handle)
            _write_into(folder, parts, data, data[:4] == b"\x7fELF")
            added.append("/".join(parts))
        return added
    parts = _place(source.name)
    if parts is None:
        raise ModsError(f"{source.name} is not a VISE plugin (.so), a Luau script (.luau) or a mod archive")
    if parts[-1] == CORE:
        raise ModsError(f"{CORE} is VISE itself, not a mod")
    data = source.read_bytes()
    if parts[0] == "plugins" and data[:4] != b"\x7fELF":
        raise ModsError(f"{source.name} is not a Linux library; VISE on Linux loads only those")
    _write_into(folder, parts, data, parts[0] == "plugins")
    return ["/".join(parts)]


def remove(folder: Path, kind: str, name: str) -> None:
    """Deletes a plugin or a script, on or off."""
    if kind not in KINDS or not NAME.match(name) or name in (".", "..") or not name.endswith(KINDS[kind]):
        raise ModsError(f"Not a VISE {kind[:-1]}: {name}")
    for path in (folder / kind / name, folder / kind / DISABLED / name):
        if path.is_file() and not path.is_symlink():
            try:
                path.unlink()
            except OSError as e:
                raise ModsError(f"Cannot remove {name}: {e.strerror}") from e
            return
    raise ModsError(f"{name} is not in {folder / kind}")


def log_tail(folder: Path, limit: int = 256 * 1024) -> str:
    """The end of the folder's vise.log (VISE's own log), or ""."""
    path = folder / LOG
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            f.seek(max(0, size - limit))
            data = f.read(limit)
    except OSError:
        return ""
    text = data.decode("utf-8", "replace")
    return text if size <= limit else text.split("\n", 1)[-1]


def inventory(folder: Path) -> str:
    """The mod list for a log zip: the bundle, its problems and notes, and every plugin and script."""
    b = inspect(folder)
    lines = [f"VISE folder: {folder}",
             f"version: {b.version or 'unknown'}  platform: {b.platform or 'unknown'}  "
             f"target build: {b.target_build or 'unknown'}"]
    lines += [f"problem: {p}" for p in b.problems]
    lines += [f"note: {n}" for n in b.notes]
    for kind in KINDS:
        these = [i for i in b.items if i.kind == kind]
        lines.append(f"{kind}: {len(these)}")
        lines += [f"  {'on ' if i.on else 'off'} {i.name}" for i in these]
    return "\n".join(lines) + "\n"


def run_lines(title_log: str) -> list[str]:
    """The runner's VISE lines of a run log, without their prefix."""
    return [line.split(LINE, 1)[1] for line in title_log.splitlines() if LINE in line]


def run_problem(title_log: str) -> str | None:
    """A run's VISE trouble for the Play page, or None: it did not start, stopped, or never found the game."""
    for line in run_lines(title_log):
        if line.startswith(("VISE not started", "VISE stopped", "VISE has not found")):
            return line
    return None
