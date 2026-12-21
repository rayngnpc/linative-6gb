"""The save cipher, read side: the game's white-box AES in counter mode, run here from the key
object a capture run wrote and the tables in the player's own executable.

What the title (build 1.0.2.1) does, from its code:
- The save codec (load 0x1428d42f0, save 0x1428d4390) runs cipher algorithm 0x14, key 0xc3, over
  the data blob's body in place, with a fixed 16-byte IV at image+0x62fda90. The plaintext is
  PKCS#7 padded (pad 0x28d4420, unpad 0x28d4360).
- Algorithm 0x14 is counter mode: the counter starts at the IV and goes up by one per 16-byte
  block, big-endian over all 16 bytes; each keystream block is the block function of the
  counter, XORed into the buffer (0x145644da0).
- The key object is 4340 bytes: a little-endian magic (0x3ff44bfb for the save direction,
  0x57aa38aa for load; checked at 0x145644c69 / 0x145644699), 60 little-endian words, then
  16 tables of 256 bytes. The game copies words and tables into its context unchanged.
- The block function (save 0x145646250, load 0x145645d70; the same code with the load
  direction's static tables 0x5000 lower) is a white-box AES-256 shape:
    s[j] byte i = IN[4j+i][x[4j+i]], then s[j] ^= W[j]          (16 static byte tables)
    13 rounds: n[j] = XOR over i of T[4*src+i][byte i of s[src]], src = (j+i) % 4, ^ W[4+4r+j]
    out[4j+i] = OUT[4j+i][byte i of s[(j+i) % 4]]                (the key object's tables)
  where byte 0 is a word's top byte. IN and T (16 tables of 256 little-endian words) are in the
  executable at a fixed place per direction; OUT and W come from the key object.

There is no plain AES key anywhere: the static tables are encoded. Counter mode only runs the
block function forward, so one direction's object decrypts what the other encrypted, and the
two must agree on every counter. The 32-byte tag after the body uses another white-box keyed
hash, so nothing here can make a save the game accepts: this module only reads.

Nothing here stores, logs or prints a table, the IV, a key object or a keystream: they are the
game's and the player's, read when needed and kept in memory only."""

from __future__ import annotations

import random
import struct
from pathlib import Path

SAVE, LOAD = 0, 1
DIRECTIONS = {SAVE: "save", LOAD: "load"}
OBJECT_LEN = 4340
OBJECT_MAGIC = {SAVE: 0x3FF44BFB, LOAD: 0x57AA38AA}
WORDS = 60
WORDS_AT = 4
OUT_AT = WORDS_AT + 4 * WORDS  # 244
ROUNDS = 13

IV_RVA = 0x62FDA90
IV_LEN = 16
# Per direction: the block function, and its static tables (16 x 256 bytes, then 16 x 256 words).
CODE_RVA = {SAVE: 0x5646250, LOAD: 0x5645D70}
STATIC_RVA = {SAVE: 0x60C5BE0, LOAD: 0x60C0BE0}
IN_LEN = 16 * 256
T_LEN = 16 * 256 * 4
STATIC_LEN = IN_LEN + T_LEN
CODE_CHECK_LEN = 0x300  # the block function references both table bases within this


class CipherError(ValueError):
    pass


# The executable --------------------------------------------------------------------------------

def pe_sections(head: bytes) -> tuple[list[tuple[int, int, int, int]], tuple[int, int]]:
    """[(virtual address, virtual size, file offset, file size)] and (TimeDateStamp, SizeOfImage)."""
    if head[:2] != b"MZ" or len(head) < 0x40:
        raise CipherError("not a PE file")
    pe = struct.unpack_from("<I", head, 0x3C)[0]
    if head[pe:pe + 4] != b"PE\0\0" or pe + 24 > len(head):
        raise CipherError("not a PE file")
    nsec, = struct.unpack_from("<H", head, pe + 6)
    stamp, = struct.unpack_from("<I", head, pe + 8)
    optsz, = struct.unpack_from("<H", head, pe + 20)
    size_of_image, = struct.unpack_from("<I", head, pe + 24 + 0x38)
    secs = []
    for i in range(nsec):
        o = pe + 24 + optsz + 40 * i
        if o + 40 > len(head):
            raise CipherError("PE section table is cut short")
        vsz, va, rsz, rptr = struct.unpack_from("<IIII", head, o + 8)
        secs.append((va, vsz, rptr, rsz))
    return secs, (stamp, size_of_image)


def rva_offset(secs: list[tuple[int, int, int, int]], rva: int, length: int) -> int | None:
    """The file offset of [rva, rva + length) when one section's file data holds all of it."""
    for va, vsz, rptr, rsz in secs:
        if va <= rva and rva + length <= va + min(vsz, rsz):
            return rptr + rva - va
    return None


def _read_rva(f, secs, rva: int, length: int, what: str) -> bytes:
    off = rva_offset(secs, rva, length)
    if off is None:
        raise CipherError(f"the executable has no {what} where this build keeps it")
    f.seek(off)
    data = f.read(length)
    if len(data) != length:
        raise CipherError(f"the executable ends inside the {what}")
    return data


class Static:
    """One direction's static tables. No repr: the tables are the game's."""
    __slots__ = ("inp", "t")

    def __init__(self, raw: bytes):
        if len(raw) != STATIC_LEN:
            raise CipherError("static tables of the wrong size")
        self.inp = [raw[256 * i:256 * (i + 1)] for i in range(16)]
        self.t = [list(struct.unpack_from("<256I", raw, IN_LEN + 1024 * k)) for k in range(16)]

    def __repr__(self) -> str:
        return "<save cipher tables>"


class ExeCipher:
    """What the save cipher needs from the player's executable: the IV and both directions'
    static tables, plus the build stamp a key file must match. Keystreams are cached per key
    object (the IV is fixed, so every save of one key shares one keystream)."""

    def __init__(self, iv: bytes, stamp: tuple[int, int], static: dict[int, Static]):
        if len(iv) != IV_LEN:
            raise CipherError("the IV must be 16 bytes")
        self.iv = iv
        self.stamp = stamp
        self.static = static
        self._streams: dict[tuple[int, bytes], bytearray] = {}

    def __repr__(self) -> str:
        return f"<save cipher for build {self.stamp[0]:#x}>"

    def box(self, direction: int, key_object: bytes) -> "WhiteBox":
        return WhiteBox(self.static[direction], key_object, direction)

    def keystream(self, direction: int, key_object: bytes, length: int) -> bytes:
        blocks = (length + 15) // 16
        k = (direction, key_object)
        have = self._streams.get(k)
        if have is None:
            have = self._streams[k] = bytearray()
        if len(have) < 16 * blocks:
            box = self.box(direction, key_object)
            first = len(have) // 16
            have += box.stream(self.iv, first, blocks - first)
        return bytes(have[:length])

    def forget(self) -> None:
        self._streams.clear()


def load_exe(exe: Path) -> ExeCipher:
    """The save cipher's IV and static tables from `exe`. Refuses an executable whose block
    functions do not reference their tables where build 1.0.2.1 keeps them."""
    with open(exe, "rb") as f:
        head = f.read(1 << 16)
        secs, stamp = pe_sections(head)
        static = {}
        for d in (SAVE, LOAD):
            code = _read_rva(f, secs, CODE_RVA[d], CODE_CHECK_LEN, "save cipher code")
            for ref in (STATIC_RVA[d], STATIC_RVA[d] + IN_LEN):
                if struct.pack("<I", ref) not in code:
                    raise CipherError("the executable's save cipher is not the one this build has")
            static[d] = Static(_read_rva(f, secs, STATIC_RVA[d], STATIC_LEN, "save cipher tables"))
        iv = _read_rva(f, secs, IV_RVA, IV_LEN, "save cipher IV")
    return ExeCipher(iv, stamp, static)


# The key object and the block function ----------------------------------------------------------

def object_problem(direction: int, key_object: bytes) -> str | None:
    """Why `key_object` is not the game's key object for `direction`, or None."""
    if direction not in OBJECT_MAGIC:
        return "names an unknown direction"
    if len(key_object) != OBJECT_LEN:
        return f"is not the game's key object ({len(key_object)} bytes, not {OBJECT_LEN})"
    magic, = struct.unpack_from("<I", key_object, 0)
    if magic != OBJECT_MAGIC[direction]:
        other = next((d for d, m in OBJECT_MAGIC.items() if m == magic), None)
        if other is not None:
            return f"holds the {DIRECTIONS[other]} direction's key object under {DIRECTIONS[direction]}"
        return "is not the game's key object (unknown magic)"
    return None


def object_direction(key_object: bytes) -> int | None:
    """The direction a key object belongs to, by its magic (the game's init checks the magic before it
    pairs the object with that direction's static tables), or None when it is not a key object."""
    if len(key_object) != OBJECT_LEN:
        return None
    magic, = struct.unpack_from("<I", key_object, 0)
    return next((d for d, m in OBJECT_MAGIC.items() if m == magic), None)


class WhiteBox:
    """One direction's block function: the executable's static tables with a key object's words
    and output tables. No repr: it holds the key object."""
    __slots__ = ("s", "w", "out")

    def __init__(self, static: Static, key_object: bytes, direction: int):
        why = object_problem(direction, key_object)
        if why:
            raise CipherError(f"The captured key {why}")
        self.s = static
        self.w = struct.unpack_from(f"<{WORDS}I", key_object, WORDS_AT)
        self.out = [key_object[OUT_AT + 256 * i:OUT_AT + 256 * (i + 1)] for i in range(16)]

    def __repr__(self) -> str:
        return "<save cipher white box>"

    def block(self, x: bytes) -> bytes:
        I = self.s.inp
        T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15 = self.s.t
        W = self.w
        s0 = ((I[0][x[0]] << 24) | (I[1][x[1]] << 16) | (I[2][x[2]] << 8) | I[3][x[3]]) ^ W[0]
        s1 = ((I[4][x[4]] << 24) | (I[5][x[5]] << 16) | (I[6][x[6]] << 8) | I[7][x[7]]) ^ W[1]
        s2 = ((I[8][x[8]] << 24) | (I[9][x[9]] << 16) | (I[10][x[10]] << 8) | I[11][x[11]]) ^ W[2]
        s3 = ((I[12][x[12]] << 24) | (I[13][x[13]] << 16) | (I[14][x[14]] << 8) | I[15][x[15]]) ^ W[3]
        for k in range(4, 4 + 4 * ROUNDS, 4):
            s0, s1, s2, s3 = (
                T0[s0 >> 24] ^ T5[(s1 >> 16) & 255] ^ T10[(s2 >> 8) & 255] ^ T15[s3 & 255] ^ W[k],
                T4[s1 >> 24] ^ T9[(s2 >> 16) & 255] ^ T14[(s3 >> 8) & 255] ^ T3[s0 & 255] ^ W[k + 1],
                T8[s2 >> 24] ^ T13[(s3 >> 16) & 255] ^ T2[(s0 >> 8) & 255] ^ T7[s1 & 255] ^ W[k + 2],
                T12[s3 >> 24] ^ T1[(s0 >> 16) & 255] ^ T6[(s1 >> 8) & 255] ^ T11[s2 & 255] ^ W[k + 3])
        O = self.out
        return bytes((
            O[0][s0 >> 24], O[1][(s1 >> 16) & 255], O[2][(s2 >> 8) & 255], O[3][s3 & 255],
            O[4][s1 >> 24], O[5][(s2 >> 16) & 255], O[6][(s3 >> 8) & 255], O[7][s0 & 255],
            O[8][s2 >> 24], O[9][(s3 >> 16) & 255], O[10][(s0 >> 8) & 255], O[11][s1 & 255],
            O[12][s3 >> 24], O[13][(s0 >> 16) & 255], O[14][(s1 >> 8) & 255], O[15][s2 & 255]))

    def stream(self, iv: bytes, first: int, blocks: int) -> bytes:
        """Keystream blocks first .. first + blocks - 1: block(IV + n), big-endian over 16 bytes."""
        c = int.from_bytes(iv, "big")
        m = (1 << 128) - 1
        out = bytearray()
        for n in range(first, first + blocks):
            out += self.block(((c + n) & m).to_bytes(16, "big"))
        return bytes(out)


def ctr(cipher: ExeCipher, direction: int, key_object: bytes, data: bytes) -> bytes:
    """`data` XORed with the keystream: decrypts what the game encrypted, and the reverse."""
    if not data:
        return b""
    ks = cipher.keystream(direction, key_object, len(data))
    n = len(data)
    return (int.from_bytes(data, "big") ^ int.from_bytes(ks, "big")).to_bytes(n, "big")


def directions_agree(cipher: ExeCipher, objects: dict[int, bytes], samples: int = 6) -> bool | None:
    """Whether the save and load key objects give the same block for several counters (counter
    mode needs them to). None when only one direction was captured."""
    if SAVE not in objects or LOAD not in objects:
        return None
    a = cipher.box(SAVE, objects[SAVE])
    b = cipher.box(LOAD, objects[LOAD])
    c = int.from_bytes(cipher.iv, "big")
    rnd = random.Random(len(objects[SAVE]))
    counters = [c, c + 1, c + 255, c + (1 << 64)] + [rnd.getrandbits(128) for _ in range(max(0, samples - 4))]
    m = (1 << 128) - 1
    return all(a.block((x & m).to_bytes(16, "big")) == b.block((x & m).to_bytes(16, "big")) for x in counters)
