"""Read-only reader for the runner's game save containers (`n64gsav` version 1).

The runner keeps one file per container under
`<save root>/<exe stem>.gamesave/<16-hex user>/<escaped configuration or ~none>/`.
The file holds an 8-byte magic, the container name, its display name, a blob table
(name, 64-bit size) and the blob data in table order. All integers are little endian;
lengths and the count are unsigned 32-bit. The codec adds no compression, encryption or
checksum. This module only reads: nothing here opens a file for writing.

The container name is escaped into the path: `a-z 0-9 _ -` stay, `A-Z` become `^` and the
lower-case letter, any other byte `%XX` (upper-case hex). The escaped text is cut into
200-byte pieces; every piece but the last is a folder `<piece>.d`, the last the file
`<piece>.sav`. Unfinished writes are `*.tmp`.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"n64gsav\x01"
SAVED = "sav"
LEVEL = "d"
TEMPORARY = "tmp"
PIECE = 200
MAX_FIELD = 1 << 20
MAX_BLOBS = 1 << 16
MAX_NAME = 256
# The escaped name of a 256-byte container is at most 768 characters: four pieces.
MAX_DEPTH = (3 * MAX_NAME + PIECE - 1) // PIECE
# A save folder with more entries than this is not a title's save folder.
MAX_ENTRIES = 20000
# How much of each blob the viewer reads (the recognised layouts need 368 bytes).
PREFIX = 4096


class ContainerError(ValueError):
    """The file is not a readable version 1 container. The message is a fixed phrase that
    never quotes the file's contents."""


def escape(name: bytes) -> str:
    out = []
    for b in name:
        c = chr(b)
        if "a" <= c <= "z" or "0" <= c <= "9" or c in "_-":
            out.append(c)
        elif "A" <= c <= "Z":
            out.append("^" + c.lower())
        else:
            out.append(f"%{b:02X}")
    return "".join(out)


def unescape(text: str) -> bytes | None:
    """The name `escape` made `text` from; None for text it never makes."""
    out = bytearray()
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if "a" <= c <= "z" or "0" <= c <= "9" or c in "_-":
            out.append(ord(c))
            i += 1
        elif c == "^":
            if i + 1 >= n or not "a" <= text[i + 1] <= "z":
                return None
            out.append(ord(text[i + 1].upper()))
            i += 2
        elif c == "%":
            h = text[i + 1:i + 3]
            if len(h) != 2 or any(ch not in "0123456789ABCDEF" for ch in h):
                return None
            out.append(int(h, 16))
            i += 3
        else:
            return None
    return bytes(out)


def container_relpath(name: bytes) -> str:
    """Where the runner writes container `name`, relative to its provider folder."""
    text = escape(name)
    pieces = [text[i:i + PIECE] for i in range(0, len(text), PIECE)] or [""]
    return "/".join(f"{p}.{LEVEL}" for p in pieces[:-1]) + ("/" if len(pieces) > 1 else "") + f"{pieces[-1]}.{SAVED}"


@dataclass(frozen=True)
class Blob:
    name: bytes  # raw, as stored
    offset: int  # from the start of the file
    size: int


@dataclass(frozen=True)
class Envelope:
    name: bytes  # raw container name
    display: bytes  # raw display name (never shown)
    blobs: tuple[Blob, ...]
    file_size: int
    # Checks a writer would need and the runner's reader does not make.
    sorted_unique: bool  # blob names nonempty, unique and in strict byte order
    utf8_name: bool

    @property
    def payload(self) -> int:
        return sum(b.size for b in self.blobs)

    def blob(self, name: bytes) -> Blob | None:
        return next((b for b in self.blobs if b.name == name), None)


def parse(data: bytes | memoryview, file_size: int | None = None) -> Envelope:
    """The envelope of a container whose first bytes are `data`. `file_size` is the whole
    file's length (default: `len(data)`); `data` must reach at least to the end of the table.
    Raises ContainerError for anything the runner's reader would refuse."""
    view = memoryview(data)
    total = len(view) if file_size is None else file_size
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if n > MAX_FIELD:
            raise ContainerError("field too long")
        if pos + n > len(view):
            raise ContainerError("file ends inside its table")
        out = bytes(view[pos:pos + n])
        pos += n
        return out

    def word() -> int:
        return int.from_bytes(take(4), "little")

    if take(len(MAGIC)) != MAGIC:
        raise ContainerError("not a version 1 game save container")
    name = take(word())
    display = take(word())
    count = word()
    if count > MAX_BLOBS:
        raise ContainerError("too many blobs")
    table = []
    for _ in range(count):
        blob = take(word())
        size = int.from_bytes(take(8), "little")
        table.append((blob, size))
    offset = pos
    blobs = []
    for blob, size in table:
        blobs.append(Blob(blob, offset, size))
        offset += size
        if offset >= 1 << 64:
            raise ContainerError("blob sizes overflow")
    if offset != total:
        raise ContainerError("length does not match its table")
    try:
        name.decode("utf-8")
        utf8 = True
    except UnicodeDecodeError:
        utf8 = False
    names = [b for b, _ in table]
    ordered = all(names) and all(a < b for a, b in zip(names, names[1:]))
    return Envelope(name, display, tuple(blobs), total, ordered, utf8)


# The viewer reads at most this much to find the end of a table. The format allows larger
# tables (65,536 names of 1 MiB); no title writes one, and the viewer reports it instead.
MAX_TABLE = 16 << 20


def _table_end(f, size: int) -> bytes:
    """The file's bytes up to at least the end of its table, read in growing steps."""
    need = min(size, 64 * 1024)
    while True:
        f.seek(0)
        head = f.read(need)
        try:
            parse(head, size)
            return head
        except ContainerError as e:
            if str(e) != "file ends inside its table" or len(head) >= size:
                raise
            if need >= MAX_TABLE:
                raise ContainerError("table too large to inspect") from None
            need = min(size, need * 4, MAX_TABLE)


@dataclass(frozen=True)
class Read:
    envelope: Envelope
    # The first PREFIX bytes of each blob, by table index.
    prefixes: tuple[bytes, ...]
    mtime: float


def read_file(path: Path, dir_fd: int | None = None) -> Read:
    """The envelope and blob prefixes of the container file at `path`. Opens read-only, does
    not follow a link, and refuses anything but a regular file."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags, dir_fd=dir_fd)
    except OSError as e:
        raise ContainerError("cannot be opened") from e
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ContainerError("not a regular file")
        head = _table_end(f, st.st_size)
        env = parse(head, st.st_size)
        prefixes = []
        for b in env.blobs:
            f.seek(b.offset)
            prefixes.append(f.read(min(b.size, PREFIX)))
        return Read(env, tuple(prefixes), st.st_mtime)


@dataclass
class Found:
    relpath: str  # below the provider folder
    decoded: bytes | None  # the name the path encodes; None when it is not an escaped name
    canonical: bool  # the runner would write this name at exactly this path
    read: Read | None = None
    error: str = ""


@dataclass
class Provider:
    path: Path
    user: str  # 16-hex folder (never shown)
    config: str  # escaped configuration folder or "~none" (never shown)
    containers: list[Found] = field(default_factory=list)
    unfinished: int = 0  # *.tmp left by a crash
    skipped: int = 0  # links, special files and names the runner never writes


def _walk(base: Path, rel: str, before: str, depth: int, prov: Provider, budget: list[int]) -> None:
    try:
        entries = sorted(os.scandir(base / rel if rel else base), key=lambda e: e.name)
    except OSError:
        prov.skipped += 1
        return
    for e in entries:
        budget[0] -= 1
        if budget[0] < 0:
            return
        piece, dot, kind = e.name.rpartition(".")
        if not dot:
            prov.skipped += 1
            continue
        here = f"{rel}/{e.name}" if rel else e.name
        try:
            is_dir = e.is_dir(follow_symlinks=False)
            is_file = e.is_file(follow_symlinks=False)
        except OSError:
            prov.skipped += 1
            continue
        if kind == LEVEL and is_dir:
            if depth + 1 >= MAX_DEPTH:
                prov.skipped += 1
                continue
            _walk(base, here, before + piece, depth + 1, prov, budget)
        elif kind == SAVED and is_file:
            decoded = unescape(before + piece)
            canonical = decoded is not None and container_relpath(decoded) == here
            prov.containers.append(Found(here, decoded, canonical))
        elif kind == TEMPORARY and is_file:
            prov.unfinished += 1
        else:
            prov.skipped += 1


def providers(gamesave: Path) -> list[Provider]:
    """The provider folders under one `<stem>.gamesave` folder, with their containers read.
    Never creates, removes or rewrites anything."""
    out: list[Provider] = []
    budget = [MAX_ENTRIES]
    try:
        users = sorted(os.scandir(gamesave), key=lambda e: e.name)
    except OSError:
        return out
    for u in users:
        if not u.is_dir(follow_symlinks=False) or len(u.name) != 16 or any(c not in "0123456789ABCDEF" for c in u.name):
            continue
        try:
            configs = sorted(os.scandir(u.path), key=lambda e: e.name)
        except OSError:
            continue
        for c in configs:
            if not c.is_dir(follow_symlinks=False):
                continue
            if c.name != "~none" and unescape(c.name) is None:
                continue
            prov = Provider(Path(c.path), u.name, c.name)
            _walk(prov.path, "", "", 0, prov, budget)
            for found in prov.containers:
                if found.decoded is None:
                    found.error = "file name is not an escaped container name"
                    continue
                try:
                    found.read = read_file(prov.path / found.relpath)
                except ContainerError as e:
                    found.error = str(e)
                    continue
                if found.read.envelope.name != found.decoded:
                    found.error = "names another container"
            prov.containers.sort(key=lambda f: (f.decoded or b"\xff", f.relpath))
            out.append(prov)
    return out


def gamesave_dirs(save_root: Path) -> list[Path]:
    """The `<stem>.gamesave` folders directly under the save root (links not followed)."""
    try:
        return sorted(Path(e.path) for e in os.scandir(save_root)
                      if e.name.endswith(".gamesave") and e.is_dir(follow_symlinks=False))
    except OSError:
        return []
