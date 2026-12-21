"""Save keys: the game's save key objects, captured from one run, and the offline checks that use them.

A gameplay save's data blob is a plaintext 368-byte header (its hash at 352), the game state
padded (PKCS#7) and encrypted by the game's white-box AES in counter mode with a fixed IV, then
a 32-byte keyed tag. The runner writes the game's key object for each direction it sees (4340
bytes each, see save_crypto) to a private file when `NATIV64_SAVE_KEY_CAPTURE` names one
(the runner's save keys hook, same layout as `parse` reads). The IV and the cipher's static
tables are read from the player's executable when needed; none of them is kept in this source
tree.

The tag is HMAC-SHA256 whose key the game holds only in an encoded form. The runner captures
the inner SHA-256 midstate with the key objects; the outer pass runs inside the game's white
box and cannot be captured, so the tag is neither checked nor made here yet (save_codec's
signer is None and the editor only reads). Keys never go
into logs, reports, backups or exports: they live in `<save root>/save-keys/`, which the
Saves page's listing, backup, restore and import skip."""

from __future__ import annotations

import os
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path

from . import save_container as sc
from . import save_crypto as crypto
from . import save_payload as sp
from . import saves

CAPTURE_ENV = "NATIV64_SAVE_KEY_CAPTURE"
KEYS_DIR = saves.KEYS_DIR
MAGIC = b"N64SKEY1"
MAX_FILE = 1 << 20

# The data blob.
HEADER_LEN = 368
HASH_AT = sp.HEADER_HASH_AT
HASH_SEED = sp.HEADER_HASH_SEED
TAG_LEN = 32
PLAIN_END_AT = 24  # header word: header + plaintext length
ENCRYPTED_TYPES = (1, 9)
# The save codec's cipher (algorithm, key id) and its IV in the executable.
ALGORITHM = 0x14
KEY_ID = 0xC3
IV_RVA = crypto.IV_RVA
IV_LEN = crypto.IV_LEN

# Run log lines (`nativ64-title: save keys: ...`, `nativ64-larp: ...` in older logs): matched without the prefix.
CAPTURED = "save keys: captured"
NOT_CAPTURED = "save keys: not captured"
HOOK_SKIPPED = "hook set save-keys: not placed"

DIRECTIONS = {0: "save", 1: "load"}
# The tag's HMAC midstates, as the runner writes them (hooks/save_keys.rs): direction 2 inner,
# 3 outer, algorithm 0x80, key id 0, 32 bytes (H0..H7, big-endian words).
TAG_ALGORITHM = 0x80
TAG_INNER, TAG_OUTER = 2, 3
TAG_STATES = (TAG_INNER, TAG_OUTER)
TAG_NAMES = {TAG_INNER: "inner", TAG_OUTER: "outer"}
TAG_STATE_LEN = 32


class KeyFileError(ValueError):
    pass


def key_path(save_root: Path, stem: str) -> Path:
    return save_root / KEYS_DIR / f"{stem}.keys"


@dataclass
class KeyFile:
    stamp: tuple[int, int]  # the executable's PE TimeDateStamp and SizeOfImage
    keys: dict[int, bytes] = field(default_factory=dict, repr=False)  # direction -> the game's key object
    relabelled: int = 0  # objects the capture filed under the other direction (their magic decides)
    # The tag's HMAC-SHA256 midstates (save_tag) the capture had: direction 2 inner, 3 outer.
    # Today's runner captures only the inner one; the outer pass runs inside the game's white box.
    tag_parts: dict[int, bytes] = field(default_factory=dict, repr=False)

    @property
    def tag_states(self) -> tuple[bytes, bytes] | None:
        """(inner, outer) when both were captured, else None (the tag cannot be made here)."""
        if TAG_INNER in self.tag_parts and TAG_OUTER in self.tag_parts:
            return self.tag_parts[TAG_INNER], self.tag_parts[TAG_OUTER]
        return None

    def __repr__(self) -> str:
        tags = "".join(f", tag {TAG_NAMES[d]} state" for d in sorted(self.tag_parts))
        return f"KeyFile(stamp={self.stamp!r}, {self.sizes()}{tags})"

    def objects(self) -> list[tuple[int, bytes]]:
        """(direction, key object), load first, as a decrypt check starts there."""
        return [(d, self.keys[d]) for d in sorted(self.keys, key=lambda d: -d)]

    def sizes(self) -> str:
        return ", ".join(f"{DIRECTIONS.get(d, d)} {len(k)} bytes" for d, k in sorted(self.keys.items()))


def parse(data: bytes) -> KeyFile:
    if len(data) < 20 or data[:8] != MAGIC:
        raise KeyFileError("not a save key file")
    stamp = struct.unpack_from("<II", data, 8)
    (count,) = struct.unpack_from("<I", data, 16)
    if count > 6:
        raise KeyFileError("too many entries")
    at = 20
    out = KeyFile(stamp)
    states: dict[int, bytes] = {}
    for _ in range(count):
        if at + 8 > len(data):
            raise KeyFileError("ends inside an entry")
        direction, algorithm, key_id, length = struct.unpack_from("<BBHI", data, at)
        at += 8
        if algorithm == TAG_ALGORITHM:
            # A tag state never makes a key file unusable: a malformed or repeated one is skipped.
            if at + length > len(data):
                raise KeyFileError("ends inside an entry")
            if direction in TAG_STATES and key_id == 0 and length == TAG_STATE_LEN and direction not in states:
                states[direction] = bytes(data[at:at + length])
            at += length
            continue
        if direction not in DIRECTIONS or algorithm != ALGORITHM or key_id != KEY_ID:
            raise KeyFileError("names another key")
        if not 1 <= length <= 64 * 1024 or at + length > len(data):
            raise KeyFileError("has a key of an impossible size")
        key_object = bytes(data[at:at + length])
        # The object names its own direction (its magic); the capture's label is only a hint.
        own = crypto.object_direction(key_object)
        if own is None:
            raise KeyFileError(crypto.object_problem(direction, key_object) or "is not the game's key object")
        if own in out.keys:
            raise KeyFileError("repeats a key")
        if own != direction:
            out.relabelled += 1
        out.keys[own] = key_object
        at += length
    if at != len(data):
        raise KeyFileError("has bytes after its keys")
    if not out.keys:
        raise KeyFileError("holds no key")
    out.tag_parts = states
    return out


def load(path: Path) -> KeyFile:
    """The key file at `path`: a regular file of this user's, readable by no one else, not a link."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        raise
    except OSError as e:
        raise KeyFileError(f"cannot be opened ({e.strerror})") from e
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise KeyFileError("is not a regular file")
        if st.st_uid != os.getuid():
            raise KeyFileError("belongs to another user")
        if st.st_mode & 0o077:
            raise KeyFileError("can be read by other users (it must be mode 600)")
        if st.st_size > MAX_FILE:
            raise KeyFileError("is too large")
        return parse(f.read(MAX_FILE + 1))


def keep_failed(path: Path, reason: str) -> Path | None:
    """A capture that failed its check, kept beside the key file (same private folder, mode 600) as
    `<name>.failed`, with the reason in `<name>.failed.txt`, so it can be checked again after a fix
    without another capture. The reason never holds key bytes. Returns the kept file, or None."""
    if not path.exists():
        return None
    kept = path.with_name(path.name.removesuffix(".new") + ".failed")
    try:
        os.replace(path, kept)
        os.chmod(kept, 0o600)
        note = kept.with_name(kept.name + ".txt")
        fd = os.open(note, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(reason.rstrip() + "\n")
    except OSError:
        return None
    return kept


def remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def prepare_dir(path: Path) -> None:
    """The key folder, mode 700, made when missing."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)


# The game's executable --------------------------------------------------------------------

def exe_cipher(exe: Path) -> crypto.ExeCipher:
    """The save cipher from the player's executable (its IV, static tables and build stamp)."""
    return crypto.load_exe(exe)


def find_exe(game: Path, stem: str) -> Path | None:
    try:
        return next((p for p in game.iterdir() if p.name.lower() == f"{stem}.exe".lower() and p.is_file()), None)
    except OSError:
        return None


# The header hash ---------------------------------------------------------------------------

# One implementation, in save_payload (the viewer, Copy and the keys all use it).
header_hash = sp.header_hash


def header_hash_ok(data: bytes) -> bool:
    return len(data) >= HEADER_LEN and struct.unpack_from("<I", data, HASH_AT)[0] == header_hash(data)


def fix_header_hash(data: bytearray) -> None:
    struct.pack_into("<I", data, HASH_AT, header_hash(bytes(data)))


# Padding -----------------------------------------------------------------------------------

def pkcs7_pad(data: bytes) -> bytes:
    n = 16 - len(data) % 16
    return data + bytes([n]) * n


def pkcs7_unpad(data: bytes) -> bytes | None:
    if not data or len(data) % 16:
        return None
    n = data[-1]
    if not 1 <= n <= 16 or data[-n:] != bytes([n]) * n:
        return None
    return data[:-n]


# A gameplay save's data blob ---------------------------------------------------------------

@dataclass
class Opened:
    plaintext: bytes
    direction: int  # which captured key opened it


def _word(data: bytes, at: int) -> int:
    return struct.unpack_from("<I", data, at)[0]


def open_body(data: bytes, keys: KeyFile, cipher: crypto.ExeCipher) -> Opened | str:
    """The decrypted game state of a data blob, or why it could not be opened. Opening means:
    the header hash holds, the ciphertext is whole blocks, and a captured key object decrypts it
    to valid padding with exactly the plaintext length the header records."""
    if len(data) < HEADER_LEN + 16 + TAG_LEN:
        return "Data blob is too short"
    if _word(data, 8) not in ENCRYPTED_TYPES:
        return "Not an encrypted save"
    if not header_hash_ok(data):
        return "Header hash does not match"
    body = data[HEADER_LEN:len(data) - TAG_LEN]
    if len(body) % 16:
        return "Encrypted part is not whole blocks"
    want = _word(data, PLAIN_END_AT) - HEADER_LEN
    for direction, key_object in keys.objects():
        plain = pkcs7_unpad(crypto.ctr(cipher, direction, key_object, body))
        if plain is not None and len(plain) == want:
            return Opened(plain, direction)
    return "The captured key does not open this save"


# The whole save folder ---------------------------------------------------------------------

@dataclass
class SlotResult:
    provider: str
    reference: str
    ok: bool
    status: str


OPENS = "Opens with your save key"


def _read_blob(path: Path, blob: sc.Blob, limit: int = 64 << 20) -> bytes:
    if blob.size > limit:
        raise sc.ContainerError("blob too large")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise sc.ContainerError("not a regular file")
        f.seek(blob.offset)
        data = f.read(blob.size)
    if len(data) != blob.size:
        raise sc.ContainerError("file ends inside a blob")
    return data


def check_root(save_root: Path, stem: str | None, expected_config: str | None, keys: KeyFile,
               cipher: crypto.ExeCipher) -> list[SlotResult]:
    """Every gameplay save under `save_root` opened with `keys`. Reads only."""
    dirs = sc.gamesave_dirs(save_root)
    if stem is not None:
        dirs = [d for d in dirs if d.name == f"{stem}.gamesave"]
    out: list[SlotResult] = []
    for gs in dirs:
        for n, prov in enumerate(sc.providers(gs), 1):
            label = ("Play runs" if expected_config and prov.config == expected_config
                     else "No configuration" if prov.config == "~none" else f"Other provider {n}")
            for found in prov.containers:
                if found.read is None or found.error:
                    continue
                verdict = sp.examine(found.read)
                if verdict.kind != sp.GAMEPLAY:
                    continue
                blob = found.read.envelope.blob(sp.DATA)
                try:
                    data = _read_blob(prov.path / found.relpath, blob)
                except (OSError, sc.ContainerError):
                    out.append(SlotResult(label, verdict.reference, False, "Could not be read"))
                    continue
                opened = open_body(data, keys, cipher)
                if isinstance(opened, Opened):
                    out.append(SlotResult(label, verdict.reference, True, OPENS))
                else:
                    out.append(SlotResult(label, verdict.reference, False, opened))
    return out


def capture_outcome(log_text: str) -> tuple[str, str]:
    """What a capture run's log says: ("captured" | "failed" | "missing", the reason or sizes)."""
    captured = failed = ""
    for line in log_text.splitlines():
        if CAPTURED in line:
            captured = line.split(CAPTURED, 1)[1].strip(" :()")
        elif NOT_CAPTURED in line and not failed:
            failed = line.split(NOT_CAPTURED, 1)[1].strip(" :")
        elif HOOK_SKIPPED in line and not failed:
            failed = line.split(HOOK_SKIPPED, 1)[1].strip(" :")
    if captured:
        return "captured", captured
    if failed:
        return "failed", failed
    return "missing", ""


def kept_status(save_root: Path, stem: str, expected_config: str | None, exe: Path | None) -> dict:
    """{(provider, reference): status} for the gameplay saves the kept key opens; empty when no
    usable key is kept. For the Saves page list."""
    if exe is None:
        return {}
    try:
        keys = load(key_path(save_root, stem))
        cipher = exe_cipher(exe)
    except (OSError, ValueError):
        return {}
    if usable(keys, cipher) is not None:
        return {}
    return {(r.provider, r.reference): r.status for r in check_root(save_root, stem, expected_config, keys, cipher) if r.ok}


def usable(keys: KeyFile, cipher: crypto.ExeCipher) -> str | None:
    """Why `keys` cannot be used with this executable, or None: another build, or captured save
    and load objects that disagree (counter mode needs them to give the same keystream)."""
    if cipher.stamp != keys.stamp:
        return "comes from another version of the game"
    if crypto.directions_agree(cipher, keys.keys) is False:
        return "holds save and load key objects that disagree"
    return None
