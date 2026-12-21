"""Recognising what a game save container holds, read-only.

Only the outer layout is known. A gameplay save is two blobs, "Save Game Data" (D), which
starts with `ASAV`, and the 296-byte "Save Game Header" (H), whose fields mirror D's.
The body of D after byte 368 looks transformed (compressed or encrypted); nothing here
decodes it, and nothing here can say whether the title will load a save. A save that passes
every check reads "Header checksum OK" (gameplay) or "Container consistent" (other data), never "safe".

Offsets are decimal and blob-relative; words are little-endian unsigned 32-bit. The rules
come from six observed saves of one build: they describe a recognised shape, not what every
writer produces. Free text (the label at D 40..296 and its copy in H) is never returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import save_container as sc

DATA = b"Save Game Data"
HEADER = b"Save Game Header"
ASAV = b"ASAV"
HEADER_LEN = 296
BODY = 368  # where D's opaque part starts

# D's 368-byte header carries a Jenkins one-at-a-time hash of itself at 352 (0x160), computed
# with that field zeroed. In the title (build 1.0.2.1) 0x28d0410 zeroes +0x160 and calls
# 0x4dd1900 over 0x170 bytes with 0x4bf672ed as the initial hash value; bytes are added sign
# extended (movsx). The encrypted body that follows ends in a 32-byte keyed tag over header and
# body, which needs the title's runtime key and is not checked here.
HEADER_HASH_AT = 352
HEADER_HASH_SEED = 0x4BF672ED


def one_at_a_time(data: bytes, seed: int) -> int:
    """Jenkins' one-at-a-time hash starting from `seed`, bytes added as signed chars."""
    h = seed & 0xFFFFFFFF
    m = 0xFFFFFFFF
    for b in data:
        h = (h + (b - 256 if b >= 128 else b)) & m
        h = (h + (h << 10)) & m
        h ^= h >> 6
    h = (h + (h << 3)) & m
    h ^= h >> 11
    return (h + (h << 15)) & m


def header_hash(header: bytes) -> int:
    """The title's hash of a 368-byte ASAV header (the field at 352 is taken as zero)."""
    if len(header) < BODY:
        raise ValueError("short header")
    return one_at_a_time(header[:HEADER_HASH_AT] + bytes(4) + header[HEADER_HASH_AT + 4:BODY], HEADER_HASH_SEED)

# The strongest true statement the viewer can make without a save key. A save key, when kept,
# adds a stronger one (save_keys.OPENS). Never "safe": nothing here proves the game loads it.
CONSISTENT = "Container consistent"  # other data: the container and its size fields agree
HEADER_OK = "Header checksum OK"  # a gameplay save: every container check and the header hash hold

GAMEPLAY = "Gameplay save"
OTHER = "Other data"

# Gameplay saves are named four letters and four digits in every observed build; the
# letters are not shown, only the number, which D also stores at 348.
_SLOT = re.compile(rb"[A-Z]{4}([0-9]{4})")


def _word(b: bytes, at: int) -> int | None:
    return int.from_bytes(b[at:at + 4], "little") if len(b) >= at + 4 else None


@dataclass
class Verdict:
    kind: str  # GAMEPLAY or OTHER
    reference: str  # what the viewer shows in place of a name
    status: str  # CONSISTENT, or the first reason it is not
    consistent: bool
    passed: list[str] = field(default_factory=list)  # checks that held, as fixed phrases
    family: str = ""  # "slot", "settings", "unknown"
    blob_roles: list[tuple[str, int]] = field(default_factory=list)  # (role, size)


def _roles(env: sc.Envelope) -> list[tuple[str, int]]:
    out = []
    for i, b in enumerate(env.blobs):
        role = {DATA: "Data", HEADER: "Header"}.get(b.name, f"Blob {i + 1}")
        out.append((role, b.size))
    return out


def examine(read: sc.Read) -> Verdict:
    """What `read` holds. Containers that are not gameplay saves are all "Other data"; the
    caller numbers them, so the viewer tells them apart without showing their names."""
    env = read.envelope
    roles = _roles(env)
    slot = _SLOT.fullmatch(env.name)
    names = [b.name for b in env.blobs]

    def other(status: str, consistent: bool, family: str, passed=()) -> Verdict:
        return Verdict(OTHER, "Other data", status,
                       consistent, list(passed), family, roles)

    if not env.sorted_unique:
        return other("Blob table is not in the runner's order", False, "unknown")
    if names != [DATA, HEADER]:
        return other("Not a recognised layout", False, "unknown")
    d = read.prefixes[0]
    h = read.prefixes[1]
    dlen = env.blobs[0].size
    hlen = env.blobs[1].size
    passed: list[str] = []

    def fail(reason: str, family: str) -> Verdict:
        if family == "slot" and slot:
            return Verdict(GAMEPLAY, f"Save {int(slot.group(1))}", reason, False, passed, family, roles)
        return other(reason, False, family, passed)

    if d[:4] != ASAV or _word(d, 4) != 2 or _word(h, 0) != 6:
        return other("Not a recognised layout", False, "unknown")
    passed.append("Both blobs start with the known markers")
    if hlen != HEADER_LEN or len(h) < HEADER_LEN:
        return other("Header blob has an unexpected size", False, "unknown")
    family = {(1, 3, 384, 368): "slot", (2, 1, 0, 368): "settings", (3, 1, 0, 368): "settings"}.get(
        tuple(_word(d, at) for at in (8, 12, 16, 20)), "unknown")
    if family == "unknown":
        return other("Not a recognised layout", False, family, passed)
    if family == "slot" and not slot:
        return other("Save layout under an unexpected name", False, family, passed)
    if len(d) < BODY:
        return fail("Data blob is shorter than its header", family)
    passed.append("Header blob has the known size")
    if d[24:32] != h[28:36]:
        return fail("Header copy of the sizes differs", family)
    if d[32:36] != h[16:20]:
        return fail("Header copy of the time field differs", family)
    if d[40:296] != h[36:292]:
        return fail("Header copy of the label differs", family)
    if d[340:344] != h[24:28]:
        return fail("Header copy of a reference field differs", family)
    passed.append("Header mirrors match the data blob")
    if _word(d, 360) != dlen or _word(h, 4) != dlen:
        return fail("Recorded data length differs from the blob", family)
    passed.append("Recorded data length matches")
    end = d.find(b"\0", 296, 348)
    if end < 0 or d[296:end] != env.name:
        return fail("Name inside the data differs from the container", family)
    passed.append("Name inside the data matches the container")
    if family == "slot":
        if _word(d, 348) != int(slot.group(1)):
            return fail("Number inside the data differs from the container", family)
        passed.append("Number inside the data matches the container")
        packed = _word(d, 24)
        if packed is None or (32 + packed + 15) // 16 * 16 != dlen:
            return fail("Packed size does not match the blob", family)
        passed.append("Packed size matches the blob")
        if _word(d, HEADER_HASH_AT) != header_hash(d):
            return fail("Header checksum does not match", family)
        passed.append("Header checksum OK")
        return Verdict(GAMEPLAY, f"Save {int(slot.group(1))}", HEADER_OK, True, passed, family, roles)
    if _word(d, 24) != 0 or _word(d, 28) != dlen:
        return fail("Size fields do not match the blob", family)
    passed.append("Size fields match the blob")
    return other(CONSISTENT, True, family, passed)


@dataclass
class Row:
    """One line of the viewer. Holds no names, identifiers, paths or payload bytes."""
    provider: str
    kind: str
    reference: str
    mtime: float | None
    payload: int | None
    file_size: int | None
    status: str
    consistent: bool
    details: list[str]
    # For a consistent gameplay save: what save_copy needs to copy it. Never shown.
    source: object = field(default=None, repr=False, compare=False)


def rows(providers: list[sc.Provider], expected_config: str | None) -> list[Row]:
    from .save_copy import Source  # save_copy builds on this module
    out: list[Row] = []
    others = 0
    for n, prov in enumerate(providers, 1):
        if expected_config and prov.config == expected_config:
            label = "Play runs"
        elif prov.config == "~none":
            label = "No configuration"
        else:
            label = f"Other provider {n}"
        taken = frozenset(f.decoded for f in prov.containers if f.decoded is not None)
        for found in prov.containers:
            if found.read is None or found.error:
                others += 1
                out.append(Row(label, OTHER, f"Other data {others}",
                               found.read.mtime if found.read else None,
                               found.read.envelope.payload if found.read else None,
                               found.read.envelope.file_size if found.read else None,
                               _plain(found.error) or "Unreadable", False,
                               [f"Not read: {_plain(found.error)}"]))
                continue
            verdict = examine(found.read)
            if verdict.kind == OTHER:
                others += 1
                verdict.reference = f"Other data {others}"
            env = found.read.envelope
            details = [f"Provider: {label}", f"Kind: {verdict.kind}",
                       f"File size: {env.file_size} bytes", f"Blob bytes: {env.payload}",
                       *(f"{role}: {size} bytes" for role, size in verdict.blob_roles)]
            if not found.canonical:
                details.append("Stored at a path the runner would not choose")
            if verdict.kind == GAMEPLAY:
                details.append("Keyed tag at the end of the data: not checked (needs the game's key)")
            if not env.utf8_name:
                details.append("Container name is not UTF-8")
            details += [f"Check: {p}" for p in verdict.passed]
            details.append(f"Status: {verdict.status}")
            source = None
            if verdict.kind == GAMEPLAY and verdict.consistent and found.canonical:
                source = Source(prov.path, found.relpath, env.name, taken)
            out.append(Row(label, verdict.kind, verdict.reference, found.read.mtime, env.payload,
                           env.file_size, verdict.status, verdict.consistent, details, source))
        if prov.unfinished:
            out.append(Row(label, OTHER, "Unfinished write", None, None, None,
                           f"{prov.unfinished} unfinished write(s) from an interrupted run", False,
                           ["The runner removes these the next time the game opens its saves."]))
    return out


_KNOWN = {
    "field too long", "file ends inside its table", "not a version 1 game save container",
    "too many blobs", "blob sizes overflow", "length does not match its table", "cannot be opened",
    "not a regular file", "names another container", "file name is not an escaped container name",
    "table too large to inspect",
}


def _plain(error: str) -> str:
    """A reader error as shown: only the reader's own fixed phrases, capitalised."""
    return error[:1].upper() + error[1:] if error in _KNOWN else ("Unreadable" if error else "")
