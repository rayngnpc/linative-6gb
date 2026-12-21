"""The game's save document (JSAV v3) and edits to it that keep every other byte as it was.

Layout (public research, confirmed on real saves): a 16-byte header ("JSAV", u32 version 3,
u32 code-block count, u32 script-block count), then one 20-byte index entry per block (u32 hash
id, u32 flag 1, u32 reserved 0, u32 absolute offset of the block in the JSAV, u32 its length),
zero padding to 16 bytes, the JSON body `{"CodeSaveBlocks":[...],"ScriptSaveBlocks":[...]}`, and
NUL padding to a 16-byte boundary (a NUL terminator, then 1 to 16 more). Each indexed span is one block's
JSON object, whose first key is "$0x%08x" of the entry's hash.

Edits replace the text of scalar values (numbers, booleans, strings) in place; the index is
then moved by the size changes, so an unedited document rebuilds byte for byte."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass

MAGIC = b"JSAV"
VERSION = 3
ENTRY = 20
BODY_START = b'{"CodeSaveBlocks":['


class JsavError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    hash: int
    flag: int
    reserved: int
    offset: int  # absolute, in the JSAV
    length: int


@dataclass
class Jsav:
    code: int  # code-block count
    script: int  # script-block count
    entries: list[Entry]
    body_at: int
    text: str  # the JSON body, without its NUL padding

    def __repr__(self) -> str:  # never the document
        return f"<JSAV v3, {self.code}+{self.script} blocks, {len(self.text)} characters>"


def _align(n: int) -> int:
    return (n + 15) // 16 * 16


def parse(data: bytes) -> Jsav:
    if len(data) < 16 or data[:4] != MAGIC:
        raise JsavError("not a JSAV document")
    version, code, script = struct.unpack_from("<III", data, 4)
    if version != VERSION:
        raise JsavError(f"JSAV version {version}, not {VERSION}")
    count = code + script
    if count > 100_000 or 16 + count * ENTRY > len(data):
        raise JsavError("index larger than the document")
    entries = [Entry(*struct.unpack_from("<5I", data, 16 + i * ENTRY)) for i in range(count)]
    body_at = _align(16 + count * ENTRY)
    if any(data[16 + count * ENTRY:body_at]):
        raise JsavError("padding after the index is not zero")
    end = len(data)
    while end > body_at and data[end - 1] == 0:
        end -= 1
    if end == len(data):
        raise JsavError("body has no NUL padding")
    raw = data[body_at:end]
    if not raw.startswith(BODY_START):
        raise JsavError("body does not start as a save document")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise JsavError("body is not UTF-8") from None
    doc = Jsav(code, script, entries, body_at, text)
    _check_index(doc, raw)
    return doc


def _check_index(doc: Jsav, raw: bytes) -> None:
    for e in doc.entries:
        a = e.offset - doc.body_at
        if a < 0 or a + e.length > len(raw):
            raise JsavError("an index entry points outside the body")
        head = raw[a:a + 16]
        if not head.startswith(b"{") or (b'"$0x%08x"' % e.hash) not in raw[a:a + 64]:
            raise JsavError("an index entry does not point at its block")


def build(doc: Jsav) -> bytes:
    """The JSAV bytes of `doc` (inverse of `parse`)."""
    body = doc.text.encode("utf-8")
    out = bytearray(MAGIC + struct.pack("<III", VERSION, doc.code, doc.script))
    for e in doc.entries:
        out += struct.pack("<5I", e.hash, e.flag, e.reserved, e.offset, e.length)
    out += bytes(doc.body_at - len(out))
    out += body
    # The game's padding: a NUL terminator, then 1 to 16 more bytes up to a 16-byte boundary
    # (a full 16 when the terminator already ends on one, as real saves show).
    out += bytes(1 + 16 - (len(out) + 1) % 16)
    return bytes(out)


# Scalars and their places in the text ------------------------------------------------------

_TOKEN = re.compile(r'[ \t\r\n]*(?:"((?:[^"\\]|\\.)*)"|(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
                    r'|(true|false|null)|([{}\[\]:,]))', re.S)

INT, FLOAT, BOOL, NULL, STRING = "int", "float", "bool", "null", "string"


@dataclass(frozen=True)
class Scalar:
    path: tuple  # keys (str) and array indexes (int) from the root
    kind: str
    start: int  # the value's text span in Jsav.text (strings include their quotes)
    end: int


def scalars(text: str) -> list[Scalar]:
    """Every scalar value in the document with its path and text span. Raises JsavError when
    the text is not the JSON shape a save holds."""
    out: list[Scalar] = []
    stack: list[list] = []  # [container kind, current key or index, expecting key]
    pos, n = 0, len(text)
    key_pending: str | None = None
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            if text[pos:].strip() == "":
                break
            raise JsavError("document is not JSON at one place")
        pos = m.end()
        s, num, lit, punct = m.groups()
        if punct:
            if punct in "{[":
                if stack:
                    _advance(stack, key_pending)
                    key_pending = None
                stack.append(["o" if punct == "{" else "a", -1 if punct == "[" else None, punct == "{"])
            elif punct in "}]":
                if not stack:
                    raise JsavError("unbalanced document")
                stack.pop()
            elif punct == ":":
                pass
            elif punct == ",":
                if stack and stack[-1][0] == "o":
                    stack[-1][2] = True
            continue
        if stack and stack[-1][0] == "o" and stack[-1][2]:
            if s is None:
                raise JsavError("object key is not a string")
            key_pending = json.loads('"' + s + '"')
            stack[-1][2] = False
            continue
        if not stack:
            raise JsavError("scalar outside the document")
        _advance(stack, key_pending)
        key_pending = None
        path = tuple(c[1] for c in stack)
        start = m.start(1) - 1 if s is not None else m.start(2) if num is not None else m.start(3)
        if s is not None:
            kind = STRING
        elif num is not None:
            kind = FLOAT if any(c in num for c in ".eE") else INT
        else:
            kind = BOOL if lit in ("true", "false") else NULL
        out.append(Scalar(path, kind, start, m.end()))
    if stack:
        raise JsavError("document ends inside a value")
    return out


def _advance(stack: list[list], key: str | None) -> None:
    top = stack[-1]
    if top[0] == "a":
        top[1] += 1
    else:
        if key is None:
            raise JsavError("object value without a key")
        top[1] = key


def value_of(text: str, sc: Scalar):
    return json.loads(text[sc.start:sc.end])


def format_value(sc: Scalar, original: str, value) -> str:
    """The text for `value` in the place of `sc`, in the document's style; raises ValueError when
    it does not fit the scalar's kind."""
    if sc.kind == INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("a whole number is needed")
        if not -(1 << 63) <= value < (1 << 64):
            raise ValueError("the number is out of range")
        if not original.startswith("-") and value < 0:
            raise ValueError("this value is never negative in the save")
        return str(value)
    if sc.kind == FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("a number is needed")
        value = float(value)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("the number is not finite")
        decimals = len(original.split(".", 1)[1]) if "." in original and "e" not in original.lower() else 6
        while decimals < 9 and float(f"{value:.{decimals}f}") != value:
            decimals += 1  # never round away what was typed (the game writes six)
        return f"{value:.{decimals}f}"
    if sc.kind == BOOL:
        if not isinstance(value, bool):
            raise ValueError("true or false is needed")
        return "true" if value else "false"
    if sc.kind == STRING:
        if not isinstance(value, str):
            raise ValueError("text is needed")
        return json.dumps(value, ensure_ascii=not _has_raw_non_ascii(original))
    raise ValueError("this value cannot be edited")


def _has_raw_non_ascii(s: str) -> bool:
    return any(ord(c) > 127 for c in s)


def apply_edits(doc: Jsav, edits: list[tuple[Scalar, str]]) -> Jsav:
    """`doc` with each scalar's text replaced, the index moved to match. `edits` holds
    (scalar, new text); spans must not overlap."""
    if not edits:
        return doc
    ordered = sorted(edits, key=lambda e: e[0].start)
    for (a, _), (b, _) in zip(ordered, ordered[1:]):
        if b.start < a.end:
            raise JsavError("two edits overlap")
    parts, pos = [], 0
    # byte-level deltas, since the index counts UTF-8 bytes
    byte_edits: list[tuple[int, int, int]] = []  # (byte start, byte end, delta)
    for sc, new in ordered:
        parts.append(doc.text[pos:sc.start])
        parts.append(new)
        pos = sc.end
        b_start = len(doc.text[:sc.start].encode("utf-8"))
        old_len = len(doc.text[sc.start:sc.end].encode("utf-8"))
        byte_edits.append((b_start, b_start + old_len, len(new.encode("utf-8")) - old_len))
    parts.append(doc.text[pos:])
    text = "".join(parts)
    entries = []
    for e in doc.entries:
        a = e.offset - doc.body_at
        b = a + e.length
        shift = sum(d for s, t, d in byte_edits if t <= a)
        grow = sum(d for s, t, d in byte_edits if s >= a and t <= b)
        if any(s < a < t or s < b < t for s, t, _ in byte_edits):
            raise JsavError("an edit crosses a block boundary")
        entries.append(Entry(e.hash, e.flag, e.reserved, e.offset + shift, e.length + grow))
    out = Jsav(doc.code, doc.script, entries, doc.body_at, text)
    _check_index(out, text.encode("utf-8"))
    return out


def path_text(path: tuple) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (("." if out else "") + p)
    return out
