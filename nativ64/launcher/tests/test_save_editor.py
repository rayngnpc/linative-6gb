"""The offline save editor: LZ4, JSAV, the tag, the codec and its gates, the copy re-encode and
the Edit… window. Synthetic data only: made-up white-box tables, a made-up HMAC key, made-up
documents. Never the game's keys, tables or saves."""

import hashlib
import hmac as std_hmac
import json
import logging
import os
import random
import stat
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from nativ64_launcher import save_codec as codec  # noqa: E402
from nativ64_launcher import save_copy as cp  # noqa: E402
from nativ64_launcher import save_editor as ed  # noqa: E402
from nativ64_launcher import save_jsav as jsav  # noqa: E402
from nativ64_launcher import save_keys as sk  # noqa: E402
from nativ64_launcher import save_list as sv  # noqa: E402
from nativ64_launcher import save_lz4 as lz4  # noqa: E402
from nativ64_launcher import save_payload as sp  # noqa: E402
from nativ64_launcher import save_tag as tag  # noqa: E402
import test_save_keys as tk  # noqa: E402
import test_save_viewer as tv  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

MADE_UP_KEY = b"a made-up HMAC key, never the game's"
INNER, OUTER = tag.midstates(MADE_UP_KEY)


def signer(signed: bytes) -> bytes:
    return tag.hmac(INNER, OUTER, signed)


def make_jsav(code: list[dict], script: list[dict]) -> bytes:
    """A JSAV v3 document holding the blocks (each a one-key object named "$0x%08x")."""
    text = json.dumps({"CodeSaveBlocks": code, "ScriptSaveBlocks": script}, separators=(",", ":"))
    count = len(code) + len(script)
    body_at = (16 + 20 * count + 15) // 16 * 16
    entries, pos = [], 0
    for block in code + script:
        piece = json.dumps(block, separators=(",", ":"))
        at = text.index(piece, pos)
        pos = at + len(piece)
        h = int(next(iter(block))[3:], 16)
        entries.append(jsav.Entry(h, 1, 0, body_at + len(text[:at].encode()), len(piece.encode())))
    return jsav.build(jsav.Jsav(len(code), len(script), entries, body_at, text))


JASON = 0xC0000003 - (1 << 32)
LUCIA = 0xC0000002 - (1 << 32)
DOC = make_jsav(
    [{"$0x7a47cb05": {"$0xd3f59a5e": {"$0x789bdd41": [
        {"$0x3e226822": JASON, "$0x11111111": {"$data": [250, 3]}},
        {"$0x3e226822": LUCIA, "$0x11111111": {"$data": [75]}}]}}},
     {"$0x00000abc": {"$0x22222222": 1.500000, "$0x33333333": True, "$0x44444444": "Town"}}],
    [{"$0x00000def": {"$0x55555555": [1, 2, 3], "$0x66666666": None}}])


def slot_container(name: bytes, doc: bytes = DOC, sign=signer, obj=tk.KEY) -> bytes:
    """A gameplay save the viewer recognises, holding `doc` the way the game stores it."""
    block = codec._lz4_for(doc)
    body = tk.reference_ctr(sk.pkcs7_pad(block), obj)
    length = sk.HEADER_LEN + len(body) + sk.TAG_LEN
    d, h = tv.asav_pair(name, "slot", length=length)
    d, h = bytearray(d[:sk.HEADER_LEN]), bytearray(h)
    struct.pack_into("<I", d, 24, sk.HEADER_LEN + len(block))
    struct.pack_into("<I", d, 28, sk.HEADER_LEN + len(doc))
    struct.pack_into("<I", d, 360, length)
    h[28:36] = d[24:32]
    sk.fix_header_hash(d)
    signed = bytes(d) + body
    t = sign(signed) if sign else bytes(random.Random(3).randrange(256) for _ in range(32))
    return tv.container(name, [(sp.DATA, signed + t), (sp.HEADER, bytes(h))])


def data_of(container: bytes) -> bytes:
    from nativ64_launcher import save_container as sc
    env = sc.parse(container)
    b = env.blob(sp.DATA)
    return container[b.offset:b.offset + b.size]


def keys(with_tag=(), stamp=tk.STAMP) -> sk.KeyFile:
    return sk.parse(key_file_bytes(with_tag, stamp))


def key_file_bytes(with_tag=(), stamp=tk.STAMP, extra=b"", extra_count=0) -> bytes:
    entries = [(1, sk.ALGORITHM, sk.KEY_ID, tk.KEY)]
    states = {sk.TAG_INNER: INNER, sk.TAG_OUTER: OUTER}
    for d in with_tag:
        entries.append((d, sk.TAG_ALGORITHM, 0, states[d]))
    out = sk.MAGIC + struct.pack("<III", *stamp, len(entries) + extra_count)
    for d, a, k, data in entries:
        out += struct.pack("<BBHI", d, a, k, len(data)) + data
    return out + extra


class LZ4(unittest.TestCase):
    def test_round_trips(self):
        rnd = random.Random(5)
        samples = [b"", b"a", bytes(12), bytes(13), b"abcd" * 3000, bytes(100_000), DOC,
                   bytes(rnd.randrange(256) for _ in range(5000)),
                   bytes(rnd.choice(b"ab") for _ in range(20_000))]
        for s in samples:
            for skip in (False, True):
                self.assertEqual(lz4.decompress(lz4.compress(s, skip_last_match=skip)), s)

    def test_bad_blocks_are_refused(self):
        good = lz4.compress(b"hello hello hello hello hello")
        for bad in (good[:-3], b"\x10\x41\x05\x00", b"\xf0\x05"):
            with self.assertRaises(lz4.LZ4Error):
                lz4.decompress(bad)
        with self.assertRaises(lz4.LZ4Error):
            lz4.decompress(lz4.compress(bytes(1000)), limit=100)
        with self.assertRaises(lz4.LZ4Error):
            lz4.decompress(good, expected=3)

    def test_length_never_a_whole_block(self):
        for n in range(0, 400, 7):
            self.assertTrue(len(codec._lz4_for(bytes(random.Random(n).randrange(4) for _ in range(n)) * 3)) % 16)


class Document(unittest.TestCase):
    def test_parse_and_build_are_inverse(self):
        doc = jsav.parse(DOC)
        self.assertEqual((doc.code, doc.script, len(doc.entries)), (2, 1, 3))
        self.assertEqual(jsav.build(doc), DOC)
        self.assertNotIn("Town", repr(doc))

    def test_padding_follows_the_game(self):
        # one NUL, then 1..16 more to a 16-byte boundary: 17 when the NUL lands on one
        for n in range(40):
            doc = jsav.parse(make_jsav([{"$0x00000001": {"$0x2": "x" * n}}], []))
            raw = jsav.build(doc)
            end = doc.body_at + len(doc.text.encode())
            self.assertEqual(len(raw) % 16, 0)
            self.assertEqual(len(raw) - end, 1 + 16 - (end + 1) % 16)

    def test_scalars_have_paths_kinds_and_spans(self):
        doc = jsav.parse(DOC)
        scs = jsav.scalars(doc.text)
        by = {jsav.path_text(s.path): s for s in scs}
        owner = by["CodeSaveBlocks[0].$0x7a47cb05.$0xd3f59a5e.$0x789bdd41[1].$0x3e226822"]
        self.assertEqual((owner.kind, jsav.value_of(doc.text, owner)), (jsav.INT, LUCIA))
        self.assertEqual(by["CodeSaveBlocks[1].$0x00000abc.$0x22222222"].kind, jsav.FLOAT)
        self.assertEqual(by["CodeSaveBlocks[1].$0x00000abc.$0x33333333"].kind, jsav.BOOL)
        self.assertEqual(by["CodeSaveBlocks[1].$0x00000abc.$0x44444444"].kind, jsav.STRING)
        self.assertEqual(by["ScriptSaveBlocks[0].$0x00000def.$0x66666666"].kind, jsav.NULL)
        self.assertEqual(len([s for s in scs if s.path[-1] == 2 and "$0x55555555" in s.path]), 1)

    def test_edits_move_the_index_and_keep_the_rest(self):
        doc = jsav.parse(DOC)
        scs = jsav.scalars(doc.text)
        cash = next(s for s in scs if s.path[-2:] == ("$data", 0))
        flt = next(s for s in scs if s.path[-1] == "$0x22222222")
        new = jsav.apply_edits(doc, [(cash, jsav.format_value(cash, "250", 123456789)),
                                     (flt, jsav.format_value(flt, "1.5", 2.25))])
        raw = jsav.build(new)
        again = jsav.parse(raw)  # the index still points at every block
        body = json.loads(again.text)
        inv = body["CodeSaveBlocks"][0]["$0x7a47cb05"]["$0xd3f59a5e"]["$0x789bdd41"]
        self.assertEqual(inv[0]["$0x11111111"]["$data"], [123456789, 3])
        self.assertEqual(body["CodeSaveBlocks"][1]["$0x00000abc"]["$0x22222222"], 2.25)
        self.assertIn('"$0x22222222":2.2', again.text)
        self.assertEqual(again.entries[2].length, doc.entries[2].length)
        self.assertEqual(again.entries[2].offset - doc.entries[2].offset, 6 + 1)  # "250"->"123456789", "1.5"->"2.25"

    def test_values_are_type_checked(self):
        doc = jsav.parse(DOC)
        scs = {s.path[-1]: s for s in jsav.scalars(doc.text)}
        owner = scs["$0x3e226822"]
        with self.assertRaises(ValueError):
            jsav.format_value(owner, "1", 1.5)
        with self.assertRaises(ValueError):
            jsav.format_value(owner, "1", -1)  # never negative where the save has none
        self.assertEqual(jsav.format_value(owner, "-3", -4), "-4")
        with self.assertRaises(ValueError):
            jsav.format_value(scs["$0x33333333"], "true", 1)
        with self.assertRaises(ValueError):
            jsav.format_value(scs["$0x66666666"], "null", 1)
        self.assertEqual(jsav.format_value(scs["$0x44444444"], '"Town"', 'say "hi"'), '"say \\"hi\\""')
        with self.assertRaises(jsav.JsavError):
            jsav.parse(DOC[:16] + b"\x01" + DOC[17:])


class Tag(unittest.TestCase):
    def test_hmac_from_midstates_matches_hashlib(self):
        rnd = random.Random(9)
        for n in (0, 1, 55, 56, 63, 64, 65, 1000):
            msg = bytes(rnd.randrange(256) for _ in range(n))
            self.assertEqual(signer(msg), std_hmac.new(MADE_UP_KEY, msg, hashlib.sha256).digest())
        self.assertEqual(tag.resume(tag.IV, b"abc", absorbed=0), hashlib.sha256(b"abc").digest())
        with self.assertRaises(ValueError):
            tag.state_of(bytes(31))


class KeyFileTagStates(tk.TempHome):
    def test_inner_state_alone_is_kept_and_never_rejected(self):
        kf = keys((sk.TAG_INNER,))
        self.assertEqual(kf.keys[1], tk.KEY)
        self.assertEqual(kf.tag_parts, {sk.TAG_INNER: INNER})
        self.assertIsNone(kf.tag_states)
        self.assertIsNone(codec.signer_for(kf))
        self.assertIn("tag inner state", repr(kf))
        self.assertNotIn(INNER.hex(), repr(kf))

    def test_both_states_make_a_signer(self):
        kf = keys((sk.TAG_INNER, sk.TAG_OUTER))
        self.assertEqual(kf.tag_states, (INNER, OUTER))
        self.assertEqual(codec.signer_for(kf)(b"x"), signer(b"x"))

    def test_malformed_tag_entries_are_skipped(self):
        bad = struct.pack("<BBHI", 7, sk.TAG_ALGORITHM, 0, 5) + b"12345"
        kf = sk.parse(key_file_bytes((sk.TAG_INNER,), extra=bad, extra_count=1))
        self.assertEqual(set(kf.tag_parts), {sk.TAG_INNER})
        old = sk.parse(key_file_bytes())  # a key file from before tag states
        self.assertEqual(old.tag_parts, {})


class Codec(unittest.TestCase):
    def setUp(self):
        self.cipher = tk.cipher()
        self.data = data_of(slot_container(b"SARC0003"))

    def test_decode(self):
        dec = codec.decode(self.data, keys(), self.cipher)
        self.assertEqual(dec.jsav_bytes, DOC)
        self.assertIsNone(dec.tag_ok)
        self.assertTrue(codec.decode(self.data, keys(), self.cipher, signer).tag_ok)
        self.assertNotIn("Town", repr(dec))

    def test_gates_hold_without_and_with_a_signer(self):
        self.assertIsNone(codec.gate_roundtrip(self.data, keys(), self.cipher))
        self.assertIsNone(codec.gate_roundtrip(self.data, keys(), self.cipher, signer))
        self.assertIsNone(codec.gate_tags([self.data], None))
        self.assertTrue(codec.gate_tags([self.data], signer))
        self.assertFalse(codec.gate_tags([self.data], lambda b: bytes(32)))
        self.assertFalse(codec.gate_tags([], signer))

    def test_unchanged_reencode_is_byte_for_byte(self):
        dec = codec.decode(self.data, keys(), self.cipher)
        self.assertEqual(codec.encode(dec, dec.doc, keys(), self.cipher), self.data)

    def test_a_changed_save_needs_a_signer(self):
        dec = codec.decode(self.data, keys(), self.cipher)
        s = next(x for x in jsav.scalars(dec.doc.text) if x.path[-2:] == ("$data", 0))
        doc = jsav.apply_edits(dec.doc, [(s, "999")])
        with self.assertRaisesRegex(codec.CodecError, "signature"):
            codec.encode(dec, doc, keys(), self.cipher)
        out = codec.encode(dec, doc, keys(), self.cipher, save_time=1_900_000_000, signer=signer)
        back = codec.decode(out, keys(), self.cipher, signer)
        self.assertTrue(back.tag_ok)
        self.assertIn("[999,3]", back.doc.text)
        self.assertEqual(struct.unpack_from("<Q", out, codec.TIME_AT)[0], 1_900_000_000)
        self.assertEqual(struct.unpack_from("<I", out, codec.LENGTH_AT)[0], len(out))
        self.assertTrue(sk.header_hash_ok(out))


class SaveFolder(tk.SaveFolder):
    def setUp(self):
        super().setUp()
        self.put(b"SARC0003", slot_container(b"SARC0003"))
        self.exe = tk.fake_exe(self.root / "game.exe")
        self.key = sk.key_path(self.save_root, "game")

    def source(self, ref="Save 3"):
        rows = sv.scan(self.save_root, "game", tk.CONFIG)
        return next(r for r in rows if r.reference == ref).source

    def write_keys(self, with_tag=()):
        tk.write_key_file(self.key, key_file_bytes(with_tag))


class CopyRecode(SaveFolder):
    def test_edited_copy_goes_to_a_new_slot_and_reads_back_signed(self):
        self.write_keys()
        before = (self.prov / "SARC0003").read_bytes() if (self.prov / "SARC0003").exists() else None
        snap = self.snapshot()
        opened = ed.open_save(self.source(), self.key, self.exe, signer_from=lambda k: signer)
        self.assertTrue(opened.writable)
        i = next(n for n, s in enumerate(opened.scalars) if s.path[-2:] == ("$data", 0))
        opened.set_value(i, "777")
        copied = cp.copy_slot(self.save_root, opened.source, opened.token, 9, None, lambda: False,
                              recode=ed.recoder(opened), backup_label="before-edit")
        self.assertEqual(copied.reference, "Save 9")
        self.assertIn("before-edit", copied.backup.name)
        now = self.snapshot()
        for k, v in snap.items():  # every file that was there is unchanged
            if stat.S_ISREG(v[0]):
                self.assertEqual(now[k], v)
        rows = sv.scan(self.save_root, "game", tk.CONFIG)
        nine = next(r for r in rows if r.reference == "Save 9")
        self.assertTrue(nine.consistent)
        d = ed.read_source(nine.source)[0]
        back = codec.decode(d, keys(), tk.cipher(), signer)
        self.assertTrue(back.tag_ok)
        self.assertIn("[777,3]", back.doc.text)
        self.assertIsNone(before)

    def test_without_a_signer_nothing_is_written(self):
        self.write_keys((sk.TAG_INNER,))
        opened = ed.open_save(self.source(), self.key, self.exe)
        self.assertFalse(opened.writable)
        self.assertEqual(opened.why_read_only, codec.NO_SIGNER)
        i = next(n for n, s in enumerate(opened.scalars) if s.path[-2:] == ("$data", 0))
        opened.set_value(i, "777")
        snap = self.snapshot()
        with self.assertRaises(codec.CodecError):
            cp.copy_slot(self.save_root, opened.source, opened.token, 9, None, lambda: False,
                         recode=ed.recoder(opened))
        files = lambda m: {k: v for k, v in m.items() if stat.S_ISREG(v[0]) and "backups" not in k}  # noqa: E731
        self.assertEqual(files(self.snapshot()), files(snap))

    def fake_runner(self, script: str) -> Path:
        """A stand-in for `nativ64-run --check --save-tag <exe> -` (shell, no game)."""
        p = self.root / "fake-runner"
        p.write_text("#!/bin/sh\n" + script)
        p.chmod(0o700)
        return p

    def test_runner_signer_writes_through_the_runner(self):
        self.write_keys()
        helper = self.root / "sign.py"
        key_hex = MADE_UP_KEY.hex()
        helper.write_text(
            "import hmac, hashlib, sys\n"
            f"sys.stdout.write(hmac.new(bytes.fromhex('{key_hex}'), sys.stdin.buffer.read(), hashlib.sha256).hexdigest())\n")
        runner = self.fake_runner(f'[ "$1 $2" = "--check --save-tag" ] && [ "$4" = "-" ] || exit 64\n'
                                  f'exec "{sys.executable}" -I "{helper}"\n')
        opened = ed.open_save(self.source(), self.key, self.exe,
                              signer_from=lambda k: codec.runner_signer(runner, self.exe))
        self.assertTrue(opened.writable, opened.why_read_only)
        i = next(n for n, s in enumerate(opened.scalars) if s.path[-2:] == ("$data", 0))
        opened.set_value(i, "778")
        cp.copy_slot(self.save_root, opened.source, opened.token, 9, None, lambda: False,
                     recode=ed.recoder(opened), backup_label="before-edit")
        nine = next(r for r in sv.scan(self.save_root, "game", tk.CONFIG) if r.reference == "Save 9")
        back = codec.decode(ed.read_source(nine.source)[0], keys(), tk.cipher(), signer)
        self.assertTrue(back.tag_ok)
        self.assertIn("[778,3]", back.doc.text)

    def test_a_runner_that_cannot_sign_leaves_the_editor_read_only_with_its_reason(self):
        self.write_keys()
        runner = self.fake_runner('echo "unknown check --save-tag" >&2\nexit 64\n')
        opened = ed.open_save(self.source(), self.key, self.exe,
                              signer_from=lambda k: codec.runner_signer(runner, self.exe))
        self.assertFalse(opened.writable)
        self.assertIsNone(opened.signer)
        self.assertIn("unknown check --save-tag", opened.why_read_only)
        missing = codec.runner_signer(self.root / "absent", self.exe)
        with self.assertRaises(codec.CodecError):
            missing(b"x")

    def test_a_signer_that_fails_the_stored_tags_stays_read_only(self):
        self.write_keys()
        opened = ed.open_save(self.source(), self.key, self.exe, signer_from=lambda k: lambda b: bytes(32))
        self.assertFalse(opened.writable)


class Window(SaveFolder):
    def window(self, **kw):
        w = ed.SaveEditor(self.source(), "Save 3", self.key, self.exe, self.save_root, lambda: False, **kw)
        for _ in range(400):
            APP.processEvents()
            if w.opened is not None or "could not" in w.state.text():
                break
            import time
            time.sleep(0.01)
        return w

    def test_read_only_without_a_signer(self):
        self.write_keys((sk.TAG_INNER,))
        w = self.window()
        self.assertIsNotNone(w.opened)
        self.assertIn("Read only", w.state.text())
        self.assertFalse(w.copy_btn.isEnabled())
        self.assertEqual(w.copy_btn.toolTip(), codec.NO_SIGNER)
        self.assertGreater(w.table.rowCount(), 5)
        from PySide6.QtCore import Qt
        self.assertFalse(w.table.item(0, 2).flags() & Qt.ItemFlag.ItemIsEditable)
        labels = [w.known.itemAt(r, QtWidgets.QFormLayout.ItemRole.LabelRole).widget().text()
                  for r in range(w.known.rowCount())]
        self.assertIn("Character 1's inventory", labels)
        self.assertIn("Cash", labels)
        w.search.setText("$0x3e226822")
        self.assertEqual(w.table.rowCount(), 2)
        w.deleteLater()

    def test_edit_a_number_and_save_as_copy(self):
        self.write_keys()
        opener = lambda s, k, e: ed.open_save(s, k, e, signer_from=lambda kf: signer)  # noqa: E731
        w = self.window(opener=opener)
        self.assertIn("new slot", w.state.text())
        w.search.setText("$0x11111111.$data[0]")
        self.assertEqual(w.table.rowCount(), 2)
        w.table.item(0, 2).setText("not a number")
        self.assertIn("whole number", w.pending.text())
        self.assertFalse(w.copy_btn.isEnabled())
        w.table.item(0, 2).setText("4242")
        self.assertTrue(w.copy_btn.isEnabled())
        self.assertIn("1 value changed", w.pending.text())
        with patch.object(ed.SaveEditor, "ask_slot", return_value=12):
            w.copy_btn.click()
        self.assertIsNotNone(w.copied)
        self.assertEqual(w.copied.reference, "Save 12")
        d = ed.read_source(self.source("Save 12"))[0]
        self.assertIn("[4242,3]", codec.decode(d, keys(), tk.cipher(), signer).doc.text)
        w.deleteLater()

    def test_open_failure_is_plain(self):
        w = self.window()  # no key file
        self.assertIsNone(w.opened)
        self.assertIn("could not be opened", w.state.text())
        w.deleteLater()


DOC_B = make_jsav(
    [{"$0x7a47cb05": {"$0xd3f59a5e": {"$0x789bdd41": [
        {"$0x3e226822": JASON, "$0x11111111": {"$data": [251, 3, 9]}},
        {"$0x3e226822": LUCIA, "$0x11111111": {"$data": [75]}}]}}},
     {"$0x00000abc": {"$0x22222222": 1.500000, "$0x33333333": False}}],
    [{"$0x00000def": {"$0x55555555": [1, 2], "$0x66666666": None}}])


class Compare(SaveFolder):
    def setUp(self):
        super().setUp()
        self.put(b"SARC0004", slot_container(b"SARC0004", doc=DOC_B))
        self.put(b"SARC0005", slot_container(b"SARC0005"))

    def opened(self, ref):
        return ed.open_other(self.source(ref), self.key, self.exe)

    def test_changed_only_here_and_only_there(self):
        self.write_keys()
        a, b = self.opened("Save 3"), self.opened("Save 4")
        found = {jsav.path_text(d.path): d for d in ed.diff(a.text, a.scalars, b.text, b.scalars)}
        inv = "CodeSaveBlocks[0].$0x7a47cb05.$0xd3f59a5e.$0x789bdd41[0].$0x11111111.$data"
        self.assertEqual((found[inv + "[0]"].status, found[inv + "[0]"].here, found[inv + "[0]"].there),
                         (ed.CHANGED, "250", "251"))
        self.assertEqual(found[inv + "[2]"].status, ed.ONLY_THERE)  # the longer array's extra item
        self.assertIsNone(found[inv + "[2]"].index)
        self.assertEqual(found["CodeSaveBlocks[1].$0x00000abc.$0x33333333"].status, ed.CHANGED)
        self.assertEqual(found["CodeSaveBlocks[1].$0x00000abc.$0x44444444"].status, ed.ONLY_HERE)
        self.assertEqual(found["ScriptSaveBlocks[0].$0x00000def.$0x55555555[2]"].status, ed.ONLY_HERE)
        self.assertEqual(len(found), 5)  # nothing equal is listed
        here = found["CodeSaveBlocks[1].$0x00000abc.$0x44444444"]
        self.assertEqual(a.scalars[here.index].path, here.path)

    def test_identical_saves_have_no_differences(self):
        self.write_keys()
        a, b = self.opened("Save 3"), self.opened("Save 5")
        self.assertEqual(ed.diff(a.text, a.scalars, b.text, b.scalars), [])

    def test_other_saves_are_from_the_same_folder_without_this_one(self):
        self.write_keys()
        refs = [r for r, _ in ed.other_saves_in(self.save_root, self.source())]
        self.assertEqual(sorted(refs), ["Save 4", "Save 5"])

    def compare_window(self, ref="Save 4"):
        self.write_keys()
        w = Window.window(self)
        with patch.object(ed.SaveEditor, "ask_other",
                          return_value=(ref, self.source(ref))):
            w.compare_btn.click()
        for _ in range(400):
            APP.processEvents()
            if w.other_ref:
                break
            import time
            time.sleep(0.01)
        return w

    def test_window_lists_differences_and_double_click_selects_the_value(self):
        w = self.compare_window()
        self.assertEqual(w.tabs.currentIndex(), 1)
        self.assertEqual(w.diff_table.rowCount(), 5)
        self.assertIn("5 differences with Save 4", w.diff_count.text())
        w.search.setText("$data[0]")
        self.assertEqual(w.diff_table.rowCount(), 1)
        self.assertEqual([w.diff_table.item(0, c).text() for c in (2, 3, 4)], ["250", "251", ed.CHANGED])
        w.select_difference(0)
        self.assertEqual(w.tabs.currentIndex(), 0)
        cur = w.table.currentRow()
        self.assertGreaterEqual(cur, 0)
        i = w.table.item(cur, 0).data(Qt.ItemDataRole.UserRole)
        self.assertEqual(jsav.path_text(w.opened.scalars[i].path),
                         "CodeSaveBlocks[0].$0x7a47cb05.$0xd3f59a5e.$0x789bdd41[0].$0x11111111.$data[0]")
        w.search.setText("$0x11111111.$data[2]")  # only in the other save: nothing to select here
        w.tabs.setCurrentIndex(1)
        w.select_difference(0)
        self.assertIn("only in the other save", w.diff_count.text())
        w.deleteLater()

    def test_window_with_an_identical_save(self):
        w = self.compare_window("Save 5")
        self.assertEqual(w.diff_table.rowCount(), 0)
        self.assertIn("No differences with Save 5", w.diff_count.text())
        w.deleteLater()


class NoSecrets(SaveFolder):
    def test_nothing_secret_in_logs_or_reprs(self):
        self.write_keys((sk.TAG_INNER,))
        with self.assertLogs(level=logging.DEBUG) as logs:
            logging.getLogger("probe").debug("start")
            opened = ed.open_save(self.source(), self.key, self.exe)
        text = "\n".join(logs.output) + repr(opened) + repr(opened.decoded) + repr(opened.decoded.doc) + \
            repr(keys((sk.TAG_INNER,)))
        for secret in (INNER.hex(), tk.KEY[:16].hex(), "Town", "250"):
            self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main()
