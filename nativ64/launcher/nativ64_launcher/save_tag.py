"""The save's 32-byte tag: HMAC-SHA256 over the ASAV header and the padded ciphertext.

The game keeps the HMAC key only in an encoded form, but HMAC needs nothing beyond the SHA-256
states after the key's inner and outer pad blocks ("midstates"). The runner captures those two
states with the key objects (save_keys: tag states); here SHA-256 resumes from them. No state
is kept in this source tree, logged or shown."""

from __future__ import annotations

import struct

_K = (
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
)
IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
STATE_LEN = 32
M = 0xFFFFFFFF


def compress(state: tuple[int, ...], block: bytes) -> tuple[int, ...]:
    """One SHA-256 compression of a 64-byte block."""
    w = list(struct.unpack(">16I", block))
    for t in range(16, 64):
        x, y = w[t - 15], w[t - 2]
        s0 = ((x >> 7 | x << 25) ^ (x >> 18 | x << 14) ^ (x >> 3)) & M
        s1 = ((y >> 17 | y << 15) ^ (y >> 19 | y << 13) ^ (y >> 10)) & M
        w.append((w[t - 16] + s0 + w[t - 7] + s1) & M)
    a, b, c, d, e, f, g, h = state
    for t in range(64):
        S1 = ((e >> 6 | e << 26) ^ (e >> 11 | e << 21) ^ (e >> 25 | e << 7)) & M
        ch = (e & f) ^ (~e & g)
        t1 = (h + S1 + ch + _K[t] + w[t]) & M
        S0 = ((a >> 2 | a << 30) ^ (a >> 13 | a << 19) ^ (a >> 22 | a << 10)) & M
        t2 = (S0 + ((a & b) ^ (a & c) ^ (b & c))) & M
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & M, c, b, a, (t1 + t2) & M
    return tuple((s + v) & M for s, v in zip(state, (a, b, c, d, e, f, g, h)))


def resume(state: tuple[int, ...], data: bytes, absorbed: int = 64) -> bytes:
    """SHA-256 of (`absorbed` bytes already folded into `state`) + `data`."""
    total = absorbed + len(data)
    msg = data + b"\x80" + bytes((55 - total) % 64) + struct.pack(">Q", total * 8)
    for i in range(0, len(msg), 64):
        state = compress(state, msg[i:i + 64])
    return struct.pack(">8I", *state)


def state_of(raw: bytes) -> tuple[int, ...]:
    """A captured state (H0..H7, big-endian words)."""
    if len(raw) != STATE_LEN:
        raise ValueError("a SHA-256 state is 32 bytes")
    return struct.unpack(">8I", raw)


def hmac(inner: bytes, outer: bytes, message: bytes) -> bytes:
    """HMAC-SHA256 of `message` from the key's inner and outer midstates."""
    return resume(state_of(outer), resume(state_of(inner), message))


def midstates(key: bytes) -> tuple[bytes, bytes]:
    """The inner and outer midstates of an HMAC-SHA256 key (for tests and self-checks: the game's
    key itself is never known)."""
    import hashlib
    if len(key) > 64:
        key = hashlib.sha256(key).digest()
    key = key.ljust(64, b"\0")
    inner = compress(IV, bytes(b ^ 0x36 for b in key))
    outer = compress(IV, bytes(b ^ 0x5C for b in key))
    return struct.pack(">8I", *inner), struct.pack(">8I", *outer)
