"""Checking the game files against a checksum list (`<sha256> <bytes> <path>` lines)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CHUNK = 4 << 20


@dataclass
class Entry:
    sha256: str
    size: int
    path: str  # with forward slashes


@dataclass
class Result:
    path: str
    status: str  # ok, missing, size, hash, unreadable
    detail: str = ""


def parse(path: Path) -> tuple[list[Entry], list[str]]:
    entries, errors = [], []
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) != 3 or len(parts[0]) != 64 or not parts[1].isdigit():
            errors.append(f"line {n}: not '<sha256> <bytes> <path>'")
            continue
        try:
            int(parts[0], 16)
        except ValueError:
            errors.append(f"line {n}: not a SHA-256")
            continue
        rel = parts[2].replace("\\", "/").lstrip("/")
        if ".." in rel.split("/"):
            errors.append(f"line {n}: a path out of the game folder")
            continue
        entries.append(Entry(parts[0].lower(), int(parts[1]), rel))
    return entries, errors


def quick(game: Path, entries: list[Entry]) -> list[Result]:
    out = []
    for e in entries:
        p = game / e.path
        try:
            size = p.stat().st_size
        except FileNotFoundError:
            out.append(Result(e.path, "missing"))
            continue
        except OSError as err:
            out.append(Result(e.path, "unreadable", str(err)))
            continue
        if size != e.size:
            out.append(Result(e.path, "size", f"{size} bytes, the list says {e.size}"))
        else:
            out.append(Result(e.path, "ok"))
    return out


def lower_priority() -> None:
    """This thread: idle I/O class and nice 19 (Linux keeps both per thread)."""
    tid = threading.get_native_id()
    try:
        os.setpriority(os.PRIO_PROCESS, tid, 19)
    except OSError:
        pass
    number = {"x86_64": 251, "aarch64": 30}.get(platform.machine())
    if number is None:
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall(number, 1, tid, 3 << 13)  # IOPRIO_WHO_PROCESS, IOPRIO_CLASS_IDLE
    except (OSError, AttributeError):
        pass


def full(game: Path, entries: list[Entry], progress: Callable[[int, int, str], None] | None = None,
         cancel: threading.Event | None = None) -> list[Result]:
    """SHA-256 of every file. Call from a worker thread: it lowers that thread's priority."""
    lower_priority()
    total = sum(e.size for e in entries)
    done = 0
    out: list[Result] = []
    for e in entries:
        if cancel and cancel.is_set():
            break
        r = quick(game, [e])[0]
        if r.status != "ok":
            out.append(r)
            done += e.size
            continue
        h = hashlib.sha256()
        try:
            with open(game / e.path, "rb", buffering=0) as f:
                fd = f.fileno()
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
                read = 0
                while chunk := f.read(CHUNK):
                    h.update(chunk)
                    read += len(chunk)
                    done += len(chunk)
                    try:
                        os.posix_fadvise(fd, read - len(chunk), len(chunk), os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                    if progress:
                        progress(done, total, e.path)
                    if cancel and cancel.is_set():
                        break
        except OSError as err:
            out.append(Result(e.path, "unreadable", str(err)))
            continue
        if cancel and cancel.is_set():
            break
        digest = h.hexdigest()
        out.append(Result(e.path, "ok") if digest == e.sha256 else Result(e.path, "hash", f"sha256 {digest}"))
    return out


def summary(results: list[Result], wanted: int) -> str:
    bad = [r for r in results if r.status != "ok"]
    checked = len(results)
    s = f"{checked} of {wanted} files checked, {checked - len(bad)} good"
    if bad:
        s += ", " + ", ".join(f"{sum(r.status == k for r in bad)} {k}" for k in
                              ("missing", "size", "hash", "unreadable") if any(r.status == k for r in bad))
    return s
