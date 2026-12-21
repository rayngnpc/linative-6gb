"""Cached textures, the runner's inflate store (nativ64-gpu xcrdapi/inflate_store.rs): where it is, its size,
its folder's checks, the last run's counts, and deleting it.

Runs fill the store as the game plays; the launcher only reads sizes and deletes the store's own files. Three
variables drive it: the switch (Auto, On, Off; Auto resolves in Core.compose with autosetup.texture_store_auto),
the folder, and the size cap in GiB.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

VAR = "NATIV64_STORAGE_INFLATE_STORE"
DIR_VAR = "NATIV64_STORAGE_INFLATE_STORE_DIR"
MAX_VAR = "NATIV64_STORAGE_INFLATE_STORE_MAX_GB"
OPEN_VAR = "NATIV64_STORAGE_INFLATE_STORE_OPEN_FILES"
DEFAULT_OPEN = 64
OPEN_MIN = 8
FOLDER = "nativ64/inflated-reads"
DEFAULT_MAX_GIB = 200
SUFFIXES = (".seg", ".seg.tmp")
LOCK = ".lock"
GIB = 1 << 30


def default_dir(env: dict[str, str]) -> Path | None:
    """$XDG_CACHE_HOME (absolute only) or ~/.cache, then nativ64/inflated-reads (the runner's rule)."""
    xdg = env.get("XDG_CACHE_HOME") or ""
    if xdg.startswith("/"):
        return Path(xdg) / FOLDER
    home = (env.get("HOME") or "").strip()
    return Path(home) / ".cache" / FOLDER if home else None


def folder(env: dict[str, str]) -> Path | None:
    """The store's folder whether or not the switch is on: the folder variable, else the default."""
    chosen = (env.get(DIR_VAR) or "").strip()
    if chosen:
        return Path(chosen) if chosen.startswith("/") else None
    return default_dir(env)


def is_on(env: dict[str, str]) -> bool:
    value = (env.get(VAR) or "").strip()
    return value in ("1", "on") or value.startswith("/")


def max_bytes(env: dict[str, str]) -> int:
    """The size cap the runner applies (its default for a value it does not take)."""
    value = (env.get(MAX_VAR) or "").strip()
    return int(value) * GIB if value.isdigit() else DEFAULT_MAX_GIB * GIB


def existing_ancestor(path: Path) -> Path:
    """`path` or its nearest folder that exists."""
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def free_bytes(path: Path) -> int | None:
    """Free bytes for an unprivileged writer on the file system that holds (or would hold) `path`."""
    try:
        st = os.statvfs(existing_ancestor(path))
    except OSError:
        return None
    return st.f_bavail * st.f_frsize


def own_files(path: Path) -> list[Path]:
    """The store's own regular files in `path` (links and other files are left alone)."""
    out = []
    try:
        entries = list(os.scandir(path))
    except OSError:
        return out
    for e in entries:
        if e.is_file(follow_symlinks=False) and (e.name == LOCK or e.name.endswith(SUFFIXES)):
            out.append(Path(e.path))
    return sorted(out)


@dataclass
class Usage:
    segments: int = 0
    bytes: int = 0  # all of the store's files


def usage(path: Path) -> Usage:
    u = Usage()
    for p in own_files(path):
        try:
            u.bytes += p.stat().st_size
        except OSError:
            continue
        if p.name.endswith(".seg"):
            u.segments += 1
    return u


def delete(path: Path) -> int:
    """Deletes the store's own files and then the folder if it is empty. Returns the bytes freed."""
    freed = 0
    for p in own_files(path):
        try:
            size = p.stat().st_size
            p.unlink()
            freed += size
        except OSError:
            pass
    try:
        path.rmdir()
    except OSError:
        pass
    return freed


# The runner's 10 s line (Store::summary) and its exit line.
SUMMARY = re.compile(r"inflate store: (\d+) MiB on disk, hits (\d+) \((\d+) MiB\), misses (\d+), "
                     r"written (\d+) \((\d+) MiB\), queued (\d+) MiB, dropped (\d+), damaged (\d+)"
                     r"(?:, open files (\d+) of (\d+), reopened (\d+))?(?:, (.*))?$")
EXIT = re.compile(r"inflate store: this run wrote (\d+) reads \((\d+) MiB\), dropped (\d+)")


@dataclass
class RunCounts:
    hits: int = 0
    hit_mib: int = 0
    misses: int = 0
    written: int = 0
    written_mib: int = 0
    dropped: int = 0
    note: str = ""  # "writing stopped: ..." or "reading only"
    open_limit: int = 0  # 0: a runner before the open-file limit
    reopened: int = 0


# A run that reached its open-file limit (EMFILE): the driver then fails in ways that look like a GPU hang.
FILE_LIMIT = re.compile(r"Too many open files|os error 24\b")


def file_limit_hit(log_text: str) -> bool:
    return bool(FILE_LIMIT.search(log_text))


def open_file_limits() -> tuple[int, int] | None:
    """(soft, hard) open-file limits this session gives programs the launcher starts. The runner raises its
    soft limit to the hard one, so the hard limit is what a run gets."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ImportError, OSError, ValueError):
        return None
    return soft, hard


# The hard open-file limit below which the launcher says how to raise it.
LOW_HARD_LIMIT = 8192


def run_counts(log_text: str) -> RunCounts | None:
    """The store's counts from a run's log: its last periodic line, then the exit line's totals. None when the
    run had no store."""
    found = None
    for line in log_text.splitlines():
        if m := SUMMARY.search(line):
            found = RunCounts(int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6]), int(m[8]), m[13] or "",
                              int(m[11] or 0), int(m[12] or 0))
        elif m := EXIT.search(line):
            found = found or RunCounts()
            found.written, found.written_mib, found.dropped = int(m[1]), int(m[2]), int(m[3])
    return found
