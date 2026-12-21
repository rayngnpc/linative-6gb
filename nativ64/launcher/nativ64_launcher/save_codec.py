"""A gameplay save's data blob, decoded to its document and encoded back.

D = 368-byte ASAV header (hash at 352) + white-box AES-CTR(PKCS#7(LZ4 block(JSAV))) + 32-byte
HMAC-SHA256 tag over everything before it. Header words (little-endian): 24 = 368 + LZ4 length,
28 = 368 + JSAV length, 32 = save time (u64, unix seconds), 360 = the blob's length. The header
blob H mirrors D 24..32 at 28, the time at 16, and the length at 4 (save_payload.examine).

The tag is made by a pluggable signer (`Signer`: the signed bytes in, the 32-byte tag out).
Only the inner HMAC midstate can be captured; the outer pass runs inside the game's white box,
so `signer_for` returns None for every real key file. `runner_signer` asks the runner instead
(`nativ64-run --check --save-tag`), which maps the game image without starting the game and
calls the game's own signer. Gate (a), a recomputed tag equal to every stored one checked,
decides whether a signer may write.

Nothing here prints or keeps key material or the document outside the objects it returns;
their reprs show sizes only."""

from __future__ import annotations

import os
import re
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import save_crypto as crypto
from . import save_jsav as jsav
from . import save_keys as sk
from . import save_lz4 as lz4
from . import save_tag as tag

HEADER_LEN = sk.HEADER_LEN
TAG_LEN = sk.TAG_LEN
LZ4_END_AT = 24
JSAV_END_AT = 28
TIME_AT = 32
LENGTH_AT = 360
H_LENGTH_AT = 4
H_TIME_AT = 16
H_SIZES_AT = 28
MAX_JSAV = 64 << 20


Signer = Callable[[bytes], bytes]


class CodecError(ValueError):
    pass


NO_SIGNER = ("Writing needs the save's signature, which the runner makes with the game's own signer. "
             "The runner isn't built yet, or is too old to sign: rebuild it, then open the save again.")


@dataclass
class Decoded:
    header: bytes  # D's first 368 bytes
    direction: int  # the key object that opened it
    lz4: bytes = field(repr=False)
    jsav_bytes: bytes = field(repr=False)
    doc: jsav.Jsav = field(repr=False)
    tag: bytes = field(repr=False)
    tag_ok: bool | None = None  # None: no signer to check with

    def __repr__(self) -> str:
        return f"<decoded save: {len(self.jsav_bytes)} byte document, tag {self.tag_ok}>"


def _word(b: bytes, at: int) -> int:
    return struct.unpack_from("<I", b, at)[0]


def signer_for(keys: sk.KeyFile) -> Signer | None:
    """HMAC from both captured midstates, or None (the usual case: only the inner one can be
    captured)."""
    states = keys.tag_states
    if states is None:
        return None
    inner, outer = states
    return lambda signed: tag.hmac(inner, outer, signed)


def runner_signer(binary: Path, exe: Path, timeout: float = 60.0) -> Signer:
    """Signs with `nativ64-run --check --save-tag <exe> -`: the game image mapped, its signer called,
    the game not started. Raises CodecError with the runner's one-line reason on any failure."""
    env = {k: v for k, v in os.environ.items() if k != "NATIV64_D3D12"}  # no engine starts

    def sign(signed: bytes) -> bytes:
        try:
            r = subprocess.run([str(binary), "--check", "--save-tag", str(exe), "-"], input=signed, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise CodecError("The runner did not finish signing in time") from None
        except OSError as e:
            raise CodecError(f"The runner could not be started to sign ({e.strerror or type(e).__name__})") from None
        out = r.stdout.strip()
        if r.returncode == 0 and re.fullmatch(rb"[0-9a-f]{64}", out):
            return bytes.fromhex(out.decode())
        lines = r.stderr.decode(errors="replace").strip().splitlines()
        raise CodecError("The runner could not sign the save" + (f": {lines[-1][:200]}" if lines else ""))
    return sign


def decode(data: bytes, keys: sk.KeyFile, cipher: crypto.ExeCipher, signer: Signer | None = None) -> Decoded:
    opened = sk.open_body(data, keys, cipher)
    if isinstance(opened, str):
        raise CodecError(opened)
    want = _word(data, JSAV_END_AT) - HEADER_LEN
    if not 16 <= want <= MAX_JSAV:
        raise CodecError("Document size in the header is not plausible")
    try:
        raw = lz4.decompress(opened.plaintext, limit=MAX_JSAV, expected=want)
        doc = jsav.parse(raw)
    except (lz4.LZ4Error, jsav.JsavError) as e:
        raise CodecError(f"The document did not decode ({e})") from None
    end = len(data)
    t = data[end - TAG_LEN:end]
    expect = signer(data[:end - TAG_LEN]) if signer else None
    return Decoded(bytes(data[:HEADER_LEN]), opened.direction, opened.plaintext, raw, doc, bytes(t),
                   None if expect is None else expect == t)


def _lz4_for(raw: bytes) -> bytes:
    """A block for `raw` whose length is not a multiple of 16: the game's PKCS#7 always adds a
    block, and the viewer's size rule (and the game's, as far as six saves show) expects
    368 + LZ4 length + padding + 32 to round the LZ4 length up, never to add a whole block."""
    out = lz4.compress(raw)
    if len(out) % 16:
        return out
    alt = lz4.compress(raw, skip_last_match=True)
    if len(alt) % 16:
        return alt
    raise CodecError("The document compresses to a length the save format cannot hold")


def encode(dec: Decoded, doc: jsav.Jsav, keys: sk.KeyFile, cipher: crypto.ExeCipher,
           header: bytes | None = None, save_time: int | None = None, recompress: bool = False,
           signer: Signer | None = None) -> bytes:
    """A new data blob holding `doc`. `header` (368 bytes, default the decoded one) supplies the
    fields a copy changes; sizes, `save_time` (None keeps it), the length and the hash are set
    here. Needs a signer unless nothing the tag covers changed (then the stored tag is reused)."""
    raw = jsav.build(doc)
    block = dec.lz4 if raw == dec.jsav_bytes and not recompress else _lz4_for(raw)
    h = bytearray(header if header is not None else dec.header)
    if len(h) != HEADER_LEN:
        raise CodecError("The header has the wrong size")
    body = crypto.ctr(cipher, dec.direction, keys.keys[dec.direction], sk.pkcs7_pad(block))
    struct.pack_into("<I", h, LZ4_END_AT, HEADER_LEN + len(block))
    struct.pack_into("<I", h, JSAV_END_AT, HEADER_LEN + len(raw))
    if save_time is not None:
        struct.pack_into("<Q", h, TIME_AT, save_time)
    struct.pack_into("<I", h, LENGTH_AT, HEADER_LEN + len(body) + TAG_LEN)
    sk.fix_header_hash(h)
    signed = bytes(h) + body
    if signer is not None:
        t = signer(signed)
    elif bytes(h) == dec.header and block is dec.lz4:
        t = dec.tag
    else:
        raise CodecError(NO_SIGNER)
    return signed + t


def mirror_header(h: bytes, d: bytes) -> bytes:
    """The header blob H with D's sizes, time and length copied in (save_payload.examine's mirrors)."""
    out = bytearray(h)
    struct.pack_into("<I", out, H_LENGTH_AT, len(d))
    out[H_SIZES_AT:H_SIZES_AT + 8] = d[LZ4_END_AT:LZ4_END_AT + 8]
    out[H_TIME_AT:H_TIME_AT + 8] = d[TIME_AT:TIME_AT + 8]
    return bytes(out)


def now() -> int:
    return int(time.time())


# Gates -------------------------------------------------------------------------------------

def gate_tags(saves: list[bytes], signer: Signer | None) -> bool | None:
    """Gate (a), deferred until a signer exists: every save's stored tag equals the recomputed
    one. None without a signer; False on any mismatch or with no save to check against. Writing
    is allowed only for a signer that passed it."""
    if signer is None:
        return None
    if not saves:
        return False
    return all(signer(d[:len(d) - TAG_LEN]) == d[len(d) - TAG_LEN:] for d in saves)


def gate_roundtrip(data: bytes, keys: sk.KeyFile, cipher: crypto.ExeCipher,
                   signer: Signer | None = None) -> str | None:
    """Gate (b) and (c) for one save: None when it holds, else why not.
    - the JSAV rebuilds byte for byte from its parse,
    - the LZ4 compressor round-trips the document,
    - re-encoding the unchanged document reproduces the original blob byte for byte,
    - a freshly compressed copy decodes to the same document."""
    dec = decode(data, keys, cipher, signer)
    if jsav.build(dec.doc) != dec.jsav_bytes:
        return "the document does not rebuild byte for byte"
    if lz4.decompress(lz4.compress(dec.jsav_bytes)) != dec.jsav_bytes:
        return "the compressor does not round-trip the document"
    if encode(dec, dec.doc, keys, cipher) != data:
        return "re-encoding the unchanged save differs from the original"
    if signer is not None:
        try:
            again = encode(dec, dec.doc, keys, cipher, recompress=True, signer=signer)
        except CodecError as e:
            return str(e)
        back = decode(again, keys, cipher, signer)
        if back.jsav_bytes != dec.jsav_bytes or back.tag_ok is not True:
            return "a freshly compressed copy does not decode to the same document"
    return None
