"""LZ4 block format (no frame, no size prefix), as the game's saves hold their JSAV document.

`decompress` is the reference decoder with bounds checks. `compress` is a greedy hash-table
compressor that writes a valid block any LZ4 decoder reads: the last five bytes are always
literals and no match starts in the last twelve, as the format requires."""

from __future__ import annotations

MIN_MATCH = 4
LAST_LITERALS = 5
MF_LIMIT = 12  # no match may start within this many bytes of the end
MAX_OFFSET = 0xFFFF
HASH_LOG = 16


class LZ4Error(ValueError):
    pass


def decompress(src: bytes, limit: int = 64 << 20, expected: int | None = None) -> bytes:
    """The block `src` decoded. `limit` bounds the output; `expected`, when given, must equal its
    length."""
    out = bytearray()
    i, n = 0, len(src)
    try:
        while True:
            token = src[i]
            i += 1
            lit = token >> 4
            if lit == 15:
                while True:
                    b = src[i]
                    i += 1
                    lit += b
                    if b != 255:
                        break
            if i + lit > n:
                raise LZ4Error("literals run past the block")
            out += src[i:i + lit]
            i += lit
            if i == n:
                break  # the last sequence has literals only
            off = src[i] | (src[i + 1] << 8)
            i += 2
            if off == 0 or off > len(out):
                raise LZ4Error("match offset outside the output")
            ml = token & 15
            if ml == 15:
                while True:
                    b = src[i]
                    i += 1
                    ml += b
                    if b != 255:
                        break
            ml += MIN_MATCH
            if len(out) + ml > limit:
                raise LZ4Error("output larger than allowed")
            start = len(out) - off
            if off >= ml:
                out += out[start:start + ml]
            else:  # overlapping copy: the last `off` bytes repeated
                period = bytes(out[start:])
                out += (period * (ml // off + 1))[:ml]
    except IndexError:
        raise LZ4Error("block ends inside a sequence") from None
    if len(out) > limit:
        raise LZ4Error("output larger than allowed")
    if expected is not None and len(out) != expected:
        raise LZ4Error("decoded size differs from the header")
    return bytes(out)


def _length(n: int, out: bytearray) -> None:
    while n >= 255:
        out.append(255)
        n -= 255
    out.append(n)


def _sequence(out: bytearray, src: bytes, lit_start: int, lit_end: int, off: int, ml: int) -> None:
    lit = lit_end - lit_start
    token_lit = 15 if lit >= 15 else lit
    if ml:
        m = ml - MIN_MATCH
        token = (token_lit << 4) | (15 if m >= 15 else m)
    else:
        token = token_lit << 4
    out.append(token)
    if lit >= 15:
        _length(lit - 15, out)
    out += src[lit_start:lit_end]
    if ml:
        out.append(off & 0xFF)
        out.append(off >> 8)
        if ml - MIN_MATCH >= 15:
            _length(ml - MIN_MATCH - 15, out)


def compress(src: bytes, skip_last_match: bool = False) -> bytes:
    """`src` as one LZ4 block. `skip_last_match` ends the block with a longer literal run (the
    same data, a slightly different length), for callers that must avoid one length."""
    n = len(src)
    out = bytearray()
    if n < MF_LIMIT + 1:
        _sequence(out, src, 0, n, 0, 0)
        return bytes(out)
    table: dict[bytes, int] = {}
    anchor = 0
    i = 0
    match_limit = n - MF_LIMIT  # a match may start before this
    end_limit = n - LAST_LITERALS  # and must end at or before this
    seqs: list[tuple[int, int, int, int]] = []
    while i < match_limit:
        key = src[i:i + MIN_MATCH]
        cand = table.get(key)
        table[key] = i
        if cand is None or i - cand > MAX_OFFSET:
            i += 1
            continue
        # extend forward
        ml = MIN_MATCH
        while i + ml < end_limit and src[cand + ml] == src[i + ml]:
            ml += 1
        # extend backward into pending literals
        while i > anchor and cand > 0 and src[i - 1] == src[cand - 1]:
            i -= 1
            cand -= 1
            ml += 1
        seqs.append((anchor, i, i - cand, ml))
        # index a few positions inside the match for later matches
        stop = min(i + ml, match_limit)
        for p in range(i + 1, stop, 3):
            table[src[p:p + MIN_MATCH]] = p
        i += ml
        anchor = i
    if skip_last_match and seqs:
        anchor = seqs.pop()[0]
    for lit_start, lit_end, off, ml in seqs:
        _sequence(out, src, lit_start, lit_end, off, ml)
    _sequence(out, src, anchor, n, 0, 0)
    return bytes(out)
