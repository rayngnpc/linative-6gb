"""Copy a gameplay save to a new slot (alpha).

The only write the save editor makes. The original container is never opened for writing,
replaced or removed: a copy is a new container file published with no-replace semantics,
after a Restore-compatible backup of the whole save folder.

What a copy changes, relative to the source container (everything else is copied byte for
byte):
- the container name and, when it equals the name, the display name in the envelope;
- the save's own name inside the data blob (D 296.., same length: four letters and four digits);
- the slot number word at D 348;
- only when a new label is given: the 256-byte label field at D 40..296 and its mirror at
  H 36..292 (UTF-16LE, NUL-padded);
- the header checksum at D 352, recomputed over the changed header (save_payload.header_hash).

The data blob's body (D 368 onward) is AES-encrypted and ends in a 32-byte keyed tag (probably
HMAC-SHA256) over the header and the body. The tag's key comes from the title at run time and is
not known, so a copy keeps the old tag, which no longer matches its changed header: the game
will most likely refuse to load a copy until the keys are captured. That is why the feature is
alpha and hidden behind a developer flag.
"""

from __future__ import annotations

import hashlib
import os
import stat
import struct
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import save_container as sc
from . import save_fs as tx
from . import save_payload as sp
from . import saves

ALPHA_NOTE = ("Alpha: Copy… writes a new save. The game will most likely refuse to load the copy: the save "
              "ends in a keyed tag the launcher cannot recompute yet, and the game data inside is not decoded "
              "or verified. The launcher backs up the whole save folder first; keep your backups.")

# Workspaces live directly in the save root, beside backups/ and the import and restore folders,
# so a staged copy is on the same file system as the live saves and never inside a provider.
WORK_PREFIX = saves.COPY_WORK
STAGED = "staged.sav"
BACKUP_LABEL = "before-copy"

# Slot numbers offered for a copy. The container name holds four digits (0000 to 9999), but the
# observed saves use small numbers and the game's load menu is a short list; 1 to 99 keeps the
# choice short while staying well inside the name format. 0 is left out: it is not a slot number
# any observed save uses, and may be special to the game.
FIRST_SLOT = 1
LAST_SLOT = 99

LABEL_FIELD = 256  # bytes, at D 40 and H 36
# UTF-16 code units a label may use: one unit is kept for the terminating NUL.
MAX_LABEL_UNITS = LABEL_FIELD // 2 - 1

# A gameplay save is a few hundred KiB; anything far larger is not one we copy.
MAX_SOURCE = 64 << 20

ACK_KEY = "save_copy_alpha_ack"


class CopyRefused(Exception):
    """A copy was not made and nothing in the save folder changed (a backup may have been
    made: `backup` says where). The message is a fixed phrase without names or paths."""

    def __init__(self, message: str, backup: Path | None = None):
        super().__init__(message)
        self.backup = backup


# Envelope encoding, the exact inverse of save_container.parse (and of the runner's writer).

def encode(name: bytes, display: bytes, blobs: list[tuple[bytes, bytes]]) -> bytes:
    """A version 1 container: magic, name, display name, blob table, blob data in table order."""
    def field(b: bytes) -> bytes:
        if len(b) > sc.MAX_FIELD:
            raise ValueError("field too long")
        return struct.pack("<I", len(b)) + b
    if len(blobs) > sc.MAX_BLOBS:
        raise ValueError("too many blobs")
    out = [sc.MAGIC, field(name), field(display), struct.pack("<I", len(blobs))]
    for blob, data in blobs:
        out += [field(blob), struct.pack("<Q", len(data))]
    out += [data for _, data in blobs]
    return b"".join(out)


def relpath_for(name: bytes) -> str:
    """Where the runner keeps container `name` below its provider folder (the inverse of the
    reader's path decoding)."""
    return sc.container_relpath(name)


# Labels.

def decode_label(field: bytes) -> str | None:
    """The label text in a 256-byte UTF-16LE field, up to its first NUL; None when it is not
    valid UTF-16 (the form then offers only a replacement)."""
    units = field[:LABEL_FIELD]
    end = len(units)
    for i in range(0, len(units) - 1, 2):
        if units[i] == 0 and units[i + 1] == 0:
            end = i
            break
    try:
        return units[:end].decode("utf-16-le")
    except UnicodeDecodeError:
        return None


def label_units(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def encode_label(text: str) -> bytes:
    """`text` as the 256-byte label field. Refuses NUL, unpaired surrogates and text longer
    than MAX_LABEL_UNITS code units (a character outside the BMP takes two)."""
    if "\0" in text:
        raise CopyRefused("The label cannot contain a NUL character.")
    try:
        raw = text.encode("utf-16-le")
    except UnicodeEncodeError:
        raise CopyRefused("The label contains a character that cannot be stored.") from None
    if len(raw) // 2 > MAX_LABEL_UNITS:
        raise CopyRefused(f"The label is longer than {MAX_LABEL_UNITS} characters.")
    return raw + bytes(LABEL_FIELD - len(raw))


# What the viewer hands over for a gameplay save (never shown).

@dataclass(frozen=True)
class Source:
    provider: Path  # the provider folder
    relpath: str  # the container file below it
    name: bytes  # four letters and four digits
    taken: frozenset[bytes]  # every container name in the same provider

    @property
    def letters(self) -> bytes:
        return self.name[:4]

    @property
    def number(self) -> int:
        return int(self.name[4:])

    def target(self, number: int) -> bytes:
        return self.letters + b"%04d" % number

    def free_numbers(self) -> list[int]:
        return [n for n in range(FIRST_SLOT, LAST_SLOT + 1) if self.target(n) not in self.taken]


@dataclass(frozen=True)
class Token:
    """The source as reviewed: a copy refuses if the file changed since."""
    size: int
    mtime_ns: int
    sha256: str


def _read_fd(fd: int, limit: int = MAX_SOURCE) -> bytes:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise CopyRefused("The save is not a regular file.")
    if st.st_size > limit:
        raise CopyRefused("The save is larger than any gameplay save.")
    chunks, left = [], st.st_size + 1
    while left > 0:
        b = os.read(fd, min(left, 1 << 20))
        if not b:
            break
        chunks.append(b)
        left -= len(b)
    data = b"".join(chunks)
    if len(data) != st.st_size:
        raise CopyRefused("The save changed while it was read.")
    return data


def _open_file(name: str, parent: int) -> int:
    try:
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, dir_fd=parent)
    except OSError:
        raise CopyRefused("The save can no longer be opened. Refresh the list.") from None


def token_of(source: Source) -> Token:
    """The source's identity now, for the review step."""
    if "/" in source.relpath:
        raise CopyRefused("This save is stored in a way the copy does not support.")
    try:
        parent = os.open(source.provider, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise CopyRefused("The save can no longer be opened. Refresh the list.") from None
    try:
        fd = _open_file(source.relpath, parent)
        try:
            st = os.fstat(fd)
            data = _read_fd(fd)
        finally:
            os.close(fd)
    finally:
        os.close(parent)
    return Token(st.st_size, st.st_mtime_ns, hashlib.sha256(data).hexdigest())


def _verdict(data: bytes) -> tuple[sc.Envelope, sp.Verdict]:
    try:
        env = sc.parse(data)
    except sc.ContainerError:
        raise CopyRefused("The save is not a readable container.") from None
    read = sc.Read(env, tuple(data[b.offset:b.offset + min(b.size, sc.PREFIX)] for b in env.blobs), 0.0)
    return env, sp.examine(read)


# Byte ranges a copy may change in each blob.
_D_LABEL = (40, 296)
_D_NAME = (296, 348)
_D_NUMBER = (348, 352)
_D_HASH = (sp.HEADER_HASH_AT, sp.HEADER_HASH_AT + 4)
_H_LABEL = (36, 292)
# What the editor's re-encode may also change: D sizes 24..32, time 32..40, length 360..364;
# H length 4..8, time 16..24, sizes 28..36.
_D_RECODED = [(24, 32), (32, 40), (360, 364)]
_H_RECODED = [(4, 8), (16, 24), (28, 36)]


def _same_outside(old: bytes, new: bytes, ranges: list[tuple[int, int]]) -> bool:
    if len(old) != len(new):
        return False
    pos = 0
    for a, b in sorted(ranges):
        if old[pos:a] != new[pos:a]:
            return False
        pos = max(pos, b)
    return old[pos:] == new[pos:]


Recode = Callable[[bytes], bytes]


def build(data: bytes, target: bytes, label: str | None, recode: Recode | None = None) -> bytes:
    """The new container for a copy of `data` (a consistent gameplay save) named `target`.
    `label` None keeps the label bytes as they are. `recode` (the save editor's) takes the data
    blob with the copy's header fields in place and returns it re-encoded and signed; the header
    blob then takes D's new sizes, time and length (save_codec.mirror_header)."""
    env, verdict = _verdict(data)
    if verdict.kind != sp.GAMEPLAY or not verdict.consistent:
        raise CopyRefused(f"The save does not pass the viewer's checks: {verdict.status}.")
    if len(target) != len(env.name) or sp._SLOT.fullmatch(target) is None:
        raise CopyRefused("The new slot name has an unexpected shape.")
    d = bytearray(data[env.blobs[0].offset:env.blobs[0].offset + env.blobs[0].size])
    h = bytearray(data[env.blobs[1].offset:env.blobs[1].offset + env.blobs[1].size])
    d[296:296 + len(target)] = target
    d[348:352] = struct.pack("<I", int(target[4:]))
    if label is not None:
        field = encode_label(label)
        d[40:296] = field
        h[36:292] = field
    d[sp.HEADER_HASH_AT:sp.HEADER_HASH_AT + 4] = struct.pack("<I", sp.header_hash(bytes(d[:sp.BODY])))
    if recode is not None:
        from .save_codec import mirror_header
        d = bytearray(recode(bytes(d)))
        h = bytearray(mirror_header(bytes(h), bytes(d)))
    display = target if env.display == env.name else env.display
    out = encode(target, display, [(env.blobs[0].name, bytes(d)), (env.blobs[1].name, bytes(h))])
    check(data, out, target, label is not None, recoded=recode is not None)
    return out


def check(old: bytes, new: bytes, target: bytes, label_changed: bool, recoded: bool = False) -> None:
    """Refuses unless `new` is a consistent gameplay save named `target` that differs from
    `old` only where a copy may change it. A recoded copy (the editor's) may also change D's
    sizes, time, length and body, and H's mirrors of them; the editor checks the body itself."""
    try:
        env_new, v = _verdict(new)
    except CopyRefused:
        raise CopyRefused("The copy did not read back as a container.") from None
    env_old, _ = _verdict(old)
    if v.kind != sp.GAMEPLAY or not v.consistent or env_new.name != target:
        raise CopyRefused("The copy did not pass the viewer's checks.")
    d_new = new[env_new.blobs[0].offset:env_new.blobs[0].offset + sp.BODY]
    if int.from_bytes(d_new[sp.HEADER_HASH_AT:sp.HEADER_HASH_AT + 4], "little") != sp.header_hash(d_new):
        raise CopyRefused("The copy's header checksum does not match.")
    if [b.name for b in env_new.blobs] != [b.name for b in env_old.blobs]:
        raise CopyRefused("The copy's blobs differ from the save's.")

    def blob(data, env, i):
        b = env.blobs[i]
        return data[b.offset:b.offset + b.size]

    d_ranges = [_D_NAME, _D_NUMBER, _D_HASH] + ([_D_LABEL] if label_changed else [])
    h_ranges = [_H_LABEL] if label_changed else []
    if recoded:
        d_old, d_new = blob(old, env_old, 0), blob(new, env_new, 0)
        if not _same_outside(d_old[:sp.BODY], d_new[:sp.BODY], d_ranges + _D_RECODED):
            raise CopyRefused("The copy changed header bytes a copy must keep.")
        if not _same_outside(blob(old, env_old, 1), blob(new, env_new, 1), h_ranges + _H_RECODED):
            raise CopyRefused("The copy changed bytes a copy must keep.")
        return
    if not _same_outside(blob(old, env_old, 0), blob(new, env_new, 0), d_ranges) or \
            not _same_outside(blob(old, env_old, 1), blob(new, env_new, 1), h_ranges):
        raise CopyRefused("The copy changed bytes a copy must keep.")


@dataclass
class Copied:
    reference: str  # "Save N"
    backup: Path


def _open_dirs(root_fd: int, parts: tuple[str, ...], stack: ExitStack) -> int:
    fd = root_fd
    for part in parts:
        try:
            fd = stack.enter_context(tx.opened(part, tx.DIR, fd))
        except OSError:
            raise CopyRefused("The save's folder changed. Refresh the list.") from None
    return fd


def _sync(fd: int) -> None:
    os.fsync(fd)


def copy_slot(save_root: Path, source: Source, reviewed: Token, number: int, label: str | None,
              run_up: Callable[[], bool], recode: Recode | None = None,
              backup_label: str = BACKUP_LABEL) -> Copied:
    """Copy `source` to slot `number` of the same provider. Takes the save-root lock, checks
    the source is the reviewed file, backs up the whole save folder, stages the new file in a
    private workspace, then publishes it without replacing anything. On failure the live folder
    is unchanged; a backup that was made is kept."""
    if run_up():
        raise CopyRefused("Close the game before copying a save.")
    if number not in range(FIRST_SLOT, LAST_SLOT + 1):
        raise CopyRefused(f"Choose a slot number from {FIRST_SLOT} to {LAST_SLOT}.")
    target = source.target(number)
    target_rel = relpath_for(target)
    if "/" in source.relpath or "/" in target_rel:
        raise CopyRefused("This save is stored in a way the copy does not support.")
    try:
        parts = source.provider.relative_to(save_root).parts
    except ValueError:
        raise CopyRefused("The save is not in the save folder.") from None
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise CopyRefused("The save is not in the save folder.")
    if label is not None:
        encode_label(label)  # refuse a bad label before any backup is made
    backup = None
    try:
        lock = tx.locked(save_root, create=False)
        root_fd = lock.__enter__()
    except BlockingIOError:
        raise CopyRefused("Save directory is busy. Close the game or wait for the other operation.") from None
    except OSError:
        raise CopyRefused("The save folder cannot be opened.") from None
    try:
        with ExitStack() as stack:
            if run_up():
                raise CopyRefused("Close the game before copying a save.")
            prov = _open_dirs(root_fd, parts, stack)
            if os.fstat(prov).st_dev != os.fstat(root_fd).st_dev:
                raise CopyRefused("The save's folder is on another file system than the save folder.")
            fd = _open_file(source.relpath, prov)
            try:
                st = os.fstat(fd)
                data = _read_fd(fd)
            finally:
                os.close(fd)
            if (st.st_size, st.st_mtime_ns, hashlib.sha256(data).hexdigest()) != \
                    (reviewed.size, reviewed.mtime_ns, reviewed.sha256):
                raise CopyRefused("The save changed since you chose it. Refresh the list.")
            mode = stat.S_IMODE(st.st_mode) | stat.S_IRUSR | stat.S_IWUSR
            new = build(data, target, label, recode)
            try:
                os.lstat(target_rel, dir_fd=prov)
                raise CopyRefused(f"Save {number} already exists. Choose another slot.")
            except FileNotFoundError:
                pass
            # 1. Back up the whole save folder (what Restore takes back).
            items = saves.live_entries(root_fd)
            try:
                with saves.backup_parent(root_fd, items) as parent:
                    backup = saves.copy_backup(root_fd, parent, items, saves.backup_name(backup_label))
            except (OSError, ValueError):
                raise CopyRefused("The backup failed, so nothing was copied.") from None
            # 2. Stage the new file in a private workspace on the same file system.
            work = WORK_PREFIX + uuid.uuid4().hex
            os.mkdir(work, 0o700, dir_fd=root_fd)
            published = False
            try:
                with tx.opened(work, tx.DIR, root_fd) as wfd:
                    if os.fstat(wfd).st_dev != os.fstat(prov).st_dev:
                        raise CopyRefused("The save's folder is on another file system than the save folder.")
                    out = os.open(STAGED, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                                  mode, dir_fd=wfd)
                    try:
                        _write_all(out, new)
                        os.fsync(out)
                    finally:
                        os.close(out)
                    _sync(wfd)
                    # 3. Read the staged file back and check it again.
                    back = _open_file(STAGED, wfd)
                    try:
                        staged = _read_fd(back)
                    finally:
                        os.close(back)
                    if staged != new:
                        raise CopyRefused("The staged copy did not read back intact, so nothing was copied.")
                    check(data, staged, target, label is not None, recoded=recode is not None)
                    # 4. The source must still be the reviewed file.
                    again = os.stat(source.relpath, dir_fd=prov, follow_symlinks=False)
                    if (again.st_size, again.st_mtime_ns, again.st_ino) != (st.st_size, st.st_mtime_ns, st.st_ino):
                        raise CopyRefused("The save changed during the copy, so nothing was copied.")
                    # 5. Publish without replacing anything, then make both folders durable.
                    try:
                        tx.publish(wfd, STAGED, prov, target_rel, exists=False)
                    except FileExistsError:
                        raise CopyRefused(f"Save {number} already exists. Choose another slot.") from None
                    except OSError:
                        raise CopyRefused("The copy could not be put in place, so nothing was copied.") from None
                    published = True
                    tx.sync_move_dirs(prov, wfd)
                    fd = _open_file(target_rel, prov)
                    try:
                        if _read_fd(fd) != new:
                            raise CopyRefused("The copy is in place but did not read back intact. "
                                              "Check it, or Restore the backup.", backup)
                    finally:
                        os.close(fd)
            finally:
                if not published:
                    try:
                        os.unlink(f"{work}/{STAGED}", dir_fd=root_fd)
                    except FileNotFoundError:
                        pass
                try:
                    os.rmdir(work, dir_fd=root_fd)
                    _sync(root_fd)
                except OSError:
                    pass  # left for recovery_notice; it holds no live save
            return Copied(f"Save {number}", backup)
    except CopyRefused as e:
        e.backup = e.backup or backup
        raise
    except OSError:
        raise CopyRefused("The copy failed, so nothing was copied.", backup) from None
    finally:
        lock.__exit__(None, None, None)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]
