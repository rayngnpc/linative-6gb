"""Maintenance > Folders: where the launcher keeps the vkx pipeline cache, the drivers' shader
caches, the run logs and the saves.

The choices live in `folders.json` beside settings.json (mode 0600, versioned). An omitted key
follows today's default, so with no file every path and every variable a run gets stays as it
was. A choice reaches the runner only through the child's environment:

- vkx pipeline cache: `NATIV64_VKX_PIPELINE_CACHE=<folder>` (vkx runs and prepares).
- Driver shader caches: `__GL_SHADER_DISK_CACHE_PATH=<folder>/nvidia-glcache` (NVIDIA) and
  `MESA_SHADER_CACHE_DIR=<folder>/mesa-cache` (Mesa).
- Run logs: the launcher's own `nativ64-run-*` folders and log zips; no variable.
- Cached textures: `NATIV64_STORAGE_INFLATE_STORE_DIR=<folder>` (the runner's inflate store, its
  segments `*.seg`; the Cached Textures page turns it on and deletes it).
- Saves: `NATIV64_SAVE_DIR=<folder>` (nativ64 paths::save_base_from), the folder holding the
  game's saves, photos, its own writes, save keys and save backups. Saves are never copied,
  moved or deleted here: a choice only switches the folder (empty, or the saves already there),
  and no "old copy" is recorded for them.

HOME and the XDG variables are never changed, and nothing is linked. Moving a folder copies its
files to the new place, checks every copy against its source (SHA-256), and only then switches
the setting. The old copy stays until the user removes it.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import random
import stat
import string
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .paths import DRIVER_CACHES

VERSION = 1
FILE = "folders.json"
HEADROOM = 256 * 1024 ** 2  # free space kept on the destination beyond the copy
DRIVER_DIRS = ("nvidia-glcache", "mesa-cache")
RUN_PREFIXES = ("nativ64-run-", "victory-world-")
STAGE = ".nativ64-copy-"


class FoldersError(Exception):
    pass


class Cancelled(FoldersError):
    pass


@dataclass(frozen=True)
class Role:
    key: str
    label: str
    leaf: str  # the dedicated child used when the chosen folder already holds other files
    about: str


ROLES = (
    Role("vkx_store", "vkx pipeline cache", "vkx-pipelines",
         "Compiled pipelines for vkx. Prepare fills it."),
    Role("drivers", "Driver shader caches", "driver-caches",
         "The graphics driver's own shader cache for the game: NVIDIA and Mesa, one folder each."),
    Role("textures", "Cached textures", "inflated-reads",
         "Unpacked textures and world data that runs keep (Cached Textures page)."),
    Role("runs", "Run logs", "nativ64-runs",
         "One folder per run (title.log, run.env) and the log zips. History reads them."),
    Role("saves", "Saves", "nativ64-saves",
         "The game's saves and photos, your save keys and save backups. Choosing a folder never "
         "moves or copies saves."),
)
SAVE_SUFFIXES = (".gamesave", ".photos")
SAVE_NAMES = ("backups", "save-keys")
KEYS = tuple(r.key for r in ROLES)


def role(key: str) -> Role:
    return next(r for r in ROLES if r.key == key)


# folders.json


@dataclass
class Settings:
    """folders.json as read: `data` keeps unknown keys for the next write."""
    data: dict = field(default_factory=dict)
    writable: bool = True
    note: str = ""

    @property
    def generation(self) -> int:
        value = self.data.get("generation", 0)
        return value if isinstance(value, int) else 0

    def custom(self, key: str) -> Path | None:
        value = self.data.get(key) if self.writable else None
        if isinstance(value, str) and value and os.path.isabs(value):
            return Path(value)
        return None

    def left(self) -> dict[str, dict]:
        value = self.data.get("left")
        return {k: v for k, v in value.items() if isinstance(v, dict)} if isinstance(value, dict) else {}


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
        return Settings(writable=False, note=f"{FILE} is not valid JSON; folders use their defaults")
    if not isinstance(data, dict):
        return Settings(writable=False, note=f"{FILE} is not valid; folders use their defaults")
    if data.get("version") != VERSION:
        return Settings(data=data, writable=False,
                        note=f"{FILE} is from a newer launcher (version {data.get('version')!r}); "
                             "folders use their defaults and cannot be changed here")
    return Settings(data=data)


def custom_folders(config: Path) -> dict[str, Path]:
    s = read(config)
    return {k: p for k in KEYS if (p := s.custom(k)) is not None}


def write(config: Path, settings: Settings, changes: dict, expect: int | None = None) -> Settings:
    """Apply `changes` (a value of None removes the key) and write atomically, mode 0600.
    `expect`: the generation the caller read; another launcher's write in between fails."""
    if not settings.writable:
        raise FoldersError(settings.note or f"{FILE} cannot be changed")
    now = read(config)
    if not now.writable:
        raise FoldersError(now.note)
    if expect is not None and now.generation != expect:
        raise FoldersError("The folder settings changed in another launcher window. Check them and try again.")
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
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, config / FILE)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    dfd = os.open(config, os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return Settings(data=data)


# Locations


def default_vkx_store(env: dict) -> Path | None:
    """The runner's default (nativ64-vkx settings.rs pipeline_cache_dir): $XDG_CACHE_HOME
    (absolute only) or ~/.cache, then nativ64/vkx-pipelines."""
    xdg = env.get("XDG_CACHE_HOME") or ""
    if xdg.startswith("/"):
        return Path(xdg) / "nativ64/vkx-pipelines"
    if (env.get("HOME") or "").strip():
        return Path(env["HOME"]) / ".cache/nativ64/vkx-pipelines"
    return None


def default_folder(key: str, paths, env: dict) -> Path | None:
    if key == "vkx_store":
        return default_vkx_store(env)
    if key == "textures":
        from .inflate_store import default_dir
        return default_dir(env)
    if key == "drivers":
        return paths.state / DRIVER_CACHES
    if key == "saves":
        return paths.default_saves
    return paths.state


def effective_folder(key: str, paths, env: dict) -> Path | None:
    return paths.folders.get(key) or default_folder(key, paths, env)


def check_text(text: str) -> Path:
    """A typed or picked folder: an absolute local path, `~` expanded once."""
    if not text or not text.strip():
        raise FoldersError("Choose a folder.")
    if text != text.strip():
        raise FoldersError("The folder name starts or ends with a space.")
    if any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise FoldersError("The folder name has a control character.")
    text = os.path.expanduser(text)
    if not os.path.isabs(text):
        raise FoldersError("Use a full path (starting with / or ~).")
    if os.path.normpath(text) != text.rstrip("/") or text == "/":
        raise FoldersError("Use a plain path without '..', '.' or doubled slashes, and not /.")
    if len(os.fsencode(text)) > 3000:
        raise FoldersError("The path is too long.")
    return Path(text)


def _real(path: Path) -> Path:
    """`path` with links resolved in its existing part (the rest as written)."""
    base, rest = path, []
    while not base.exists() and base != base.parent:
        rest.append(base.name)
        base = base.parent
    return base.resolve().joinpath(*reversed(rest))


def _overlap(a: Path, b: Path) -> bool:
    a, b = _real(a), _real(b)
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def looks_like(key: str, folder: Path) -> bool:
    """`folder` already holds this kind of data (then it is used as it is, not a new child)."""
    try:
        names = os.listdir(folder)
    except OSError:
        return False
    if key == "vkx_store":
        return any(n.startswith("pipelines.bin.") or n == "vk_pipeline_cache.bin" for n in names)
    if key == "drivers":
        return any(n in DRIVER_DIRS for n in names)
    if key == "saves":
        return any(n.endswith(".gamesave") for n in names)
    if key == "textures":
        return any(n.endswith(".seg") for n in names)
    return any(n.startswith(RUN_PREFIXES) for n in names)


def final_folder(key: str, chosen: Path) -> Path:
    """The folder the role uses for `chosen`: itself when missing, empty or already this kind
    of data; otherwise a dedicated child (vkx-pipelines, driver-caches, nativ64-runs)."""
    if os.path.islink(chosen):
        raise FoldersError("That folder is a link. Choose the real folder it points to.")
    try:
        if not os.listdir(chosen) or looks_like(key, chosen):
            return chosen
    except FileNotFoundError:
        return chosen
    except NotADirectoryError:
        raise FoldersError(f"{chosen} is a file, not a folder.") from None
    except OSError as e:
        raise FoldersError(f"Cannot read {chosen}: {e.strerror}") from None
    return chosen / role(key).leaf


def protected(paths) -> list[tuple[Path, str]]:
    """Folders a choice may not be in or contain."""
    out = [(paths.game, "the game folder"), (paths.repo, "the launcher's own folder"),
           (paths.config, "the launcher's settings"), (paths.saves, "the saves")]
    return out


def validate(key: str, final: Path, paths, env: dict, *, is_default: bool = False) -> None:
    """Refuse a destination that is unsafe for `key`. Defaults are the historical layout and
    may sit inside each other (run logs and caches under the state folder)."""
    if is_default:
        return
    if final == Path(paths.home) or _real(final) == _real(Path(paths.home)):
        raise FoldersError("Choose a folder inside your home folder, not the home folder itself.")
    for folder, what in protected(paths):
        if key == "saves" and folder in (paths.saves, paths.default_saves):
            continue  # the role's own folder: the "current" check below
        if _overlap(final, folder):
            raise FoldersError(f"That folder overlaps {what}. Choose another one.")
    if _real(final) == _real(paths.state) or _real(paths.state).is_relative_to(_real(final)):
        raise FoldersError("That folder holds the launcher's state. Choose another one.")
    for other in KEYS:
        if other == key:
            continue
        there = effective_folder(other, paths, env)
        if there is None:
            continue
        if paths.folders.get(other) and _overlap(final, there):
            raise FoldersError(f"That folder overlaps the {role(other).label.lower()} folder.")
        # A custom choice inside a default of another role (or the reverse) would mix their files.
        if not paths.folders.get(other) and _real(final).is_relative_to(_real(there)) and other != "runs":
            raise FoldersError(f"That folder is inside the {role(other).label.lower()} folder.")
    current = effective_folder(key, paths, env)
    if current is not None and _overlap(final, current):
        raise FoldersError("That folder is inside the current one, or the other way round.")
    if os.path.lexists(final):
        st = os.lstat(final)
        if stat.S_ISLNK(st.st_mode):
            raise FoldersError("That folder is a link. Choose the real folder it points to.")
        if not stat.S_ISDIR(st.st_mode):
            raise FoldersError(f"{final} is a file, not a folder.")
    parent = final.parent
    if not parent.is_dir():
        raise FoldersError(f"{parent} does not exist. Connect the drive or create the folder first.")
    if not os.access(final if final.is_dir() else parent, os.W_OK | os.X_OK):
        raise FoldersError(f"You can't write in {final if final.is_dir() else parent}. Choose another folder.")


# What a role's folder holds


@dataclass(frozen=True)
class Entry:
    name: str  # top-level name in the role's folder
    files: tuple[tuple[str, int], ...]  # (path relative to the role's folder, bytes)

    @property
    def size(self) -> int:
        return sum(s for _, s in self.files)


def has_saves(folder: Path | None) -> bool:
    """Any file inside one of the folder's `<stem>.gamesave` folders (links not followed)."""
    if folder is None:
        return False
    try:
        with os.scandir(folder) as it:
            dirs = [g.path for g in it if g.name.endswith(".gamesave") and g.is_dir(follow_symlinks=False)]
    except OSError:
        return False
    return any(files for d in dirs for _dirpath, _dirs, files in os.walk(d))


def unit_names(key: str, folder: Path, running: str | None = None) -> list[str]:
    """The top-level entries of `folder` that belong to the role. Lock files stay behind."""
    try:
        names = sorted(os.listdir(folder))
    except FileNotFoundError:
        return []
    if key == "vkx_store":
        return [n for n in names if not n.endswith(".lock") and not n.startswith(STAGE)]
    if key == "drivers":
        return [n for n in names if n in DRIVER_DIRS]
    if key == "saves":
        return [n for n in names if n.endswith(SAVE_SUFFIXES) or n in SAVE_NAMES]
    if key == "textures":  # finished segments; an unfinished .seg.tmp and the lock stay behind
        return [n for n in names if n.endswith(".seg") and not os.path.islink(folder / n)]
    out = []
    for n in names:
        p = folder / n
        if n.startswith(RUN_PREFIXES) and not p.is_symlink() and (p / "title.log").is_file():
            if running and _real(p) == _real(Path(running)):
                continue
            out.append(n)
        elif n.endswith("-logs.zip") and not p.is_symlink() and p.is_file():
            out.append(n)
    return out


def _files(folder: Path, name: str, mount: int, poll) -> list[tuple[str, int]]:
    out = []
    path = folder / name
    st = os.lstat(path)
    if st.st_dev != mount:
        raise FoldersError(f"{name} is on another drive inside the folder; not copied.")
    if stat.S_ISLNK(st.st_mode):
        raise FoldersError(f"{name} is a link; the folder is not copied. Remove the link first.")
    if stat.S_ISREG(st.st_mode):
        return [(name, st.st_size)]
    if not stat.S_ISDIR(st.st_mode):
        raise FoldersError(f"{name} is not a file or a folder; not copied.")
    for child in sorted(os.listdir(path)):
        poll()
        out += _files(folder, f"{name}/{child}", mount, poll)
    if not out:
        out.append((name + "/", 0))  # an empty folder is still copied
    return out


def inventory(key: str, folder: Path | None, running: str | None = None,
              poll: Callable[[], None] = lambda: None) -> list[Entry]:
    if folder is None or not folder.is_dir():
        return []
    mount = os.stat(folder).st_dev
    return [Entry(n, tuple(_files(folder, n, mount, poll))) for n in unit_names(key, folder, running)]


def size_of(key: str, folder: Path | None, running: str | None = None,
            poll: Callable[[], None] = lambda: None) -> int:
    """Bytes of the role's files in `folder` (allocated space is not counted)."""
    try:
        return sum(e.size for e in inventory(key, folder, running, poll))
    except (OSError, FoldersError):
        return 0


def free_space(folder: Path) -> int:
    base = folder
    while not base.exists() and base != base.parent:
        base = base.parent
    st = os.statvfs(base)
    return st.f_bavail * st.f_frsize


# Moving


COPY, EMPTY, EXISTING = "copy", "empty", "existing"


@dataclass
class Plan:
    key: str
    source: Path | None
    target: Path  # the folder the role will use
    to_default: bool
    entries: list[Entry]
    present: list[str]  # entries already at the target (runs: kept; others: block a copy)
    modes: list[str]
    notes: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(e.size for e in self.entries if e.name not in self.present)

    @property
    def count(self) -> int:
        return sum(len(e.files) for e in self.entries if e.name not in self.present)


def plan(key: str, chosen: Path | None, paths, env: dict, running: str | None = None) -> Plan:
    """What moving `key` to `chosen` would do (None: back to the default)."""
    to_default = chosen is None
    target = default_folder(key, paths, env) if to_default else final_folder(key, chosen)
    if target is None:
        raise FoldersError("No default folder: HOME is not set.")
    source = effective_folder(key, paths, env)
    if source is not None and _real(source) == _real(target):
        raise FoldersError("That is already the folder in use.")
    validate(key, target, paths, env, is_default=to_default)
    entries = inventory(key, source, running)
    there = set(unit_names(key, target))
    present = [e.name for e in entries if e.name in there]
    has_data = bool(unit_names(key, target))
    p = Plan(key, source, target, to_default, entries, present, [])
    if key == "saves":
        # Never a copy: the game uses the saves already there, or starts with none.
        p.entries, p.present = [], []
        p.modes = [EXISTING] if has_data else [EMPTY]
        if has_data:
            p.notes.append("The saves already in that folder are used as they are.")
        if has_saves(source) and not has_saves(target):
            p.notes.append(f"There are no saves in the new folder. Your saves stay in {source}, and the "
                           "game and the Saves page won't see them while the new folder is chosen. "
                           "Nothing is moved or copied.")
        return p
    if key == "runs":
        p.modes = [COPY, EMPTY]
        if present:
            p.notes.append(f"{len(present)} of the runs are already there and are kept as they are.")
    elif has_data:
        p.modes = [EXISTING]
        p.notes.append("The folder already holds this kind of data. It is used as it is; nothing is copied.")
    else:
        p.modes = [COPY, EMPTY]
    if COPY in p.modes and p.size + HEADROOM > free_space(target):
        p.notes.append("There is not enough free space there for a copy.")
        p.modes.remove(COPY)
    return p


def _lock_files(key: str, folder: Path | None) -> list[Path]:
    if folder is None:
        return []
    if key == "vkx_store":
        return [folder / "pipelines.bin.lock", folder / "nativ64.lock"]
    if key == "drivers":
        return [folder / "prepare.lock"]
    if key == "textures":
        return [folder / ".lock"]
    return []


def _hold_locks(stack: ExitStack, files: list[Path]) -> None:
    """Take the runner's locks without creating or replacing them."""
    for f in files:
        try:
            fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        except OSError as e:
            raise FoldersError(f"Cannot open {f.name}: {e.strerror}") from None
        stack.callback(os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FoldersError("The game or a prepare is using that folder. Close it and try again.") from None


def _copy_file(src: Path, dst: Path, poll, progress) -> str:
    h = hashlib.sha256()
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise FoldersError(f"{src.name} changed while copying.")
        with os.fdopen(fd, "rb", closefd=False) as data, open(dst, "xb") as out:
            os.fchmod(out.fileno(), 0o600)
            while True:
                poll()
                chunk = data.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
                progress(len(chunk))
            out.flush()
            st = os.fstat(fd)
            os.utime(out.fileno(), ns=(st.st_atime_ns, st.st_mtime_ns))
            os.fsync(out.fileno())
    finally:
        os.close(fd)
    return h.hexdigest()


def _hash(path: Path, poll) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            poll()
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_tree(path: Path, mount: int | None = None) -> None:
    """Remove a folder the launcher made (or an old copy it listed). Never follows a link."""
    st = os.lstat(path)
    if mount is not None and st.st_dev != mount:
        raise FoldersError(f"{path.name} is on another drive; not removed.")
    if stat.S_ISDIR(st.st_mode):
        for child in os.listdir(path):
            _remove_tree(path / child, st.st_dev if mount is None else mount)
        os.rmdir(path)
    else:
        os.unlink(path)


def _rename_noreplace(src: Path, dst: Path) -> None:
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    AT_FDCWD = -100
    if libc.renameat2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), 1):  # RENAME_NOREPLACE
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e), str(dst))


def execute(p: Plan, mode: str, paths, *, running: str | None = None, expect: int | None = None,
            poll: Callable[[], None] = lambda: None,
            progress: Callable[[int, int], None] = lambda done, total: None) -> Settings:
    """Carry out `p` with the game and Prepare stopped. Order: copy into a hidden folder next to
    the target, check every file against its source, move the entries into place without
    replacing anything, then switch folders.json (the commit). On an error or a cancel before
    the switch, the old folder stays in use and the partial copy is removed."""
    if mode not in p.modes:
        raise FoldersError("That choice is not available for this folder.")
    from .shader_cache import launch_lock
    settings = read(paths.config)
    if expect is not None and settings.generation != expect:
        raise FoldersError("The folder settings changed in another launcher window. Check them and try again.")
    if not settings.writable:
        raise FoldersError(settings.note)
    total = p.size if mode == COPY else 0
    done = [0]

    def step(n: int) -> None:
        done[0] += n
        progress(done[0], total)

    with ExitStack() as stack:
        try:
            stack.enter_context(launch_lock(paths.state))
        except BlockingIOError as e:
            raise FoldersError(str(e)) from None
        _hold_locks(stack, _lock_files(p.key, p.source) + _lock_files(p.key, p.target))
        copied: list[str] = []
        if mode == COPY:
            now = inventory(p.key, p.source, running, poll)
            if [(e.name, e.files) for e in now] != [(e.name, e.files) for e in p.entries]:
                raise FoldersError("The folder changed since the review. Check it and try again.")
            created = False
            if not p.target.exists():
                if p.to_default:
                    p.target.parent.mkdir(parents=True, exist_ok=True)
                os.mkdir(p.target, 0o700)
                created = True
            stage = p.target / (STAGE + "".join(random.choice(string.ascii_lowercase) for _ in range(8)))
            os.mkdir(stage, 0o700)
            try:
                if os.stat(stage).st_dev != os.stat(p.target).st_dev:
                    raise FoldersError("The folder is a mount point in an unexpected place.")
                todo = [e for e in p.entries if e.name not in p.present]
                sums: dict[str, str] = {}
                for e in todo:
                    for rel, _size in e.files:
                        if rel.endswith("/"):
                            (stage / rel).mkdir(parents=True, exist_ok=True, mode=0o700)
                            continue
                        (stage / rel).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        sums[rel] = _copy_file(p.source / rel, stage / rel, poll, step)
                # Check: each copy reads back as its source did, and no source changed meanwhile.
                for e in todo:
                    for rel, size in e.files:
                        if rel.endswith("/"):
                            continue
                        st = os.lstat(p.source / rel)
                        if st.st_size != size or not stat.S_ISREG(st.st_mode):
                            raise FoldersError(f"{rel} changed while copying. Nothing was switched.")
                        if _hash(stage / rel, poll) != sums[rel]:
                            raise FoldersError(f"The copy of {rel} does not match. Nothing was switched.")
                for dirpath, dirnames, _ in os.walk(stage, topdown=False):
                    _fsync_dir(Path(dirpath))
                for e in todo:
                    poll()
                    _rename_noreplace(stage / e.name, p.target / e.name)
                    copied.append(e.name)
                os.rmdir(stage)
                _fsync_dir(p.target)
                if created:
                    _fsync_dir(p.target.parent)
            except BaseException:
                # Undo: the old folder stays in use, so remove what this copy put in place.
                if stage.exists():
                    _remove_tree(stage)
                for name in copied:
                    try:
                        _remove_tree(p.target / name)
                    except OSError:
                        pass
                if created:
                    try:
                        os.rmdir(p.target)
                    except OSError:
                        pass
                raise
        elif mode == EMPTY:
            if not p.target.exists():
                if p.to_default:
                    p.target.parent.mkdir(parents=True, exist_ok=True)
                os.mkdir(p.target, 0o700)
                _fsync_dir(p.target.parent)
        left = dict(settings.left())
        changes: dict = {p.key: None if p.to_default else str(p.target)}
        leftover = [e.name for e in p.entries] if p.source is not None and p.key != "saves" else []
        if leftover:
            left[p.key] = {"path": str(p.source), "names": leftover,
                           "bytes": sum(e.size for e in p.entries)}
        else:
            left.pop(p.key, None)
        changes["left"] = left or None
        return write(paths.config, settings, changes, expect=settings.generation)


def old_copy(paths, key: str) -> tuple[Path, list[str], int] | None:
    """The old copy a move left behind, if any of it is still there."""
    entry = read(paths.config).left().get(key)
    if not entry or not isinstance(entry.get("path"), str) or not isinstance(entry.get("names"), list):
        return None
    folder = Path(entry["path"])
    if paths.folders.get(key) and _real(folder) == _real(paths.folders[key]):
        return None
    names = [n for n in entry["names"] if isinstance(n, str) and "/" not in n and n not in ("", ".", "..")
             and os.path.lexists(folder / n)]
    if not names:
        return None
    return folder, names, int(entry.get("bytes") or 0)


def remove_old_copy(paths, key: str, current: Path | None) -> int:
    """Delete exactly the entries a move copied away from the old folder. Returns how many."""
    from .shader_cache import launch_lock
    found = old_copy(paths, key)
    settings = read(paths.config)
    if found is None:
        left = dict(settings.left())
        left.pop(key, None)
        write(paths.config, settings, {"left": left or None}, expect=settings.generation)
        return 0
    folder, names, _ = found
    if current is not None and _real(folder) == _real(current):
        raise FoldersError("That folder is the one in use; nothing was removed.")
    allowed = set(unit_names(key, folder))
    with ExitStack() as stack:
        try:
            stack.enter_context(launch_lock(paths.state))
        except BlockingIOError as e:
            raise FoldersError(str(e)) from None
        _hold_locks(stack, _lock_files(key, folder))
        mount = os.stat(folder).st_dev
        removed = 0
        for n in names:
            if n not in allowed:
                continue  # not this role's data any more; left alone
            try:
                _remove_tree(folder / n, mount)
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as e:
                if e.errno != errno.ENOENT:
                    raise FoldersError(f"Could not remove {n}: {e.strerror}") from None
        _fsync_dir(folder)
        left = dict(settings.left())
        left.pop(key, None)
        write(paths.config, settings, {"left": left or None}, expect=settings.generation)
        return removed
