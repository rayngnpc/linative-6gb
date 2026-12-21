"""The read-only save viewer: container reader, recognition rules and dialog.

Every container here is generated in code. The names, labels and payloads are made up; no
save bytes from any game are used."""

import os
import random
import struct
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

from nativ64_launcher import save_container as sc, save_payload as sp  # noqa: E402
from nativ64_launcher import save_list as sv  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

USER = "0009000000000001"
CONFIG = "00000000-0000-0000-0000-0000abcdef12"
LABEL = "Fictional label Zq"  # must never appear in what the viewer shows


def container(name: bytes, blobs: list[tuple[bytes, bytes]], display: bytes | None = None,
              magic: bytes = sc.MAGIC) -> bytes:
    """A container file as the runner writes it."""
    def field(b):
        return struct.pack("<I", len(b)) + b
    out = magic + field(name) + field(name if display is None else display) + struct.pack("<I", len(blobs))
    for n, d in blobs:
        out += field(n) + struct.pack("<Q", len(d))
    return out + b"".join(d for _, d in blobs)


def w(v):
    return struct.pack("<I", v)


def asav_pair(name: bytes, family: str = "slot", length: int | None = None, seed: int = 1):
    """A made-up D/H pair in the observed layout."""
    rnd = random.Random(seed)
    if family == "slot":
        length = length or 4096
        packed = length - 32 - rnd.randrange(0, 16)
        words = (1, 3, 384, 368)
    else:
        length = length or 2048
        packed = 0
        words = (2, 1, 0, 368)
    d = bytearray(length)
    d[0:4] = b"ASAV"
    d[4:8] = w(2)
    for i, v in enumerate(words):
        d[8 + 4 * i:12 + 4 * i] = w(v)
    d[24:28] = w(packed)
    d[28:32] = w(length if family != "slot" else 1_000_000)
    d[32:36] = w(0x5a5a1234)
    label = LABEL.encode("utf-16-le")
    d[40:40 + len(label)] = label
    d[296:296 + len(name)] = name
    d[340:344] = w(0x77)
    if family == "slot":
        d[348:352] = w(int(name[-4:]))
    d[360:364] = w(length)
    d[368:] = bytes(rnd.randrange(256) for _ in range(length - 368))
    d[sp.HEADER_HASH_AT:sp.HEADER_HASH_AT + 4] = w(sp.header_hash(bytes(d[:368])))
    h = bytearray(296)
    h[0:4] = w(6)
    h[4:8] = w(length)
    h[16:20] = d[32:36]
    h[24:28] = d[340:344]
    h[28:36] = d[24:32]
    h[36:292] = d[40:296]
    return bytes(d), bytes(h)


def save_file(name: bytes, family="slot", mutate=None, **kw) -> bytes:
    d, h = asav_pair(name, family, **kw)
    if mutate:
        d, h = mutate(bytearray(d), bytearray(h))
    return container(name, [(sp.DATA, bytes(d)), (sp.HEADER, bytes(h))])


class Escaping(unittest.TestCase):
    def test_round_trip(self):
        for name in (b"ABCD0001", b"a_b-c", b"with space/and.dot", bytes(range(256))):
            self.assertEqual(sc.unescape(sc.escape(name)), name)

    def test_refuses_text_the_runner_never_writes(self):
        for text in ("A", "^A", "^", "%4", "%4a", "%G0", "a.b", "~none"):
            self.assertIsNone(sc.unescape(text), text)

    def test_long_names_are_cut_into_levels(self):
        name = b"Z" * 150  # 300 escaped characters: one level and the file
        rel = sc.container_relpath(name)
        first, last = rel.split("/")
        self.assertEqual(first, "^z" * 100 + ".d")
        self.assertEqual(last, "^z" * 50 + ".sav")


class Envelope(unittest.TestCase):
    def test_empty_and_multiblob(self):
        e = sc.parse(container(b"n", []))
        self.assertEqual((e.name, e.blobs, e.payload), (b"n", (), 0))
        e = sc.parse(container(b"n", [(b"a", b"xyz"), (b"b", b""), (b"c", b"12")], display=b"\xff raw"))
        self.assertEqual([(b.name, b.size) for b in e.blobs], [(b"a", 3), (b"b", 0), (b"c", 2)])
        self.assertEqual(e.display, b"\xff raw")
        self.assertTrue(e.sorted_unique)
        self.assertEqual(e.blobs[2].offset, e.file_size - 2)

    def test_truncation_at_every_boundary(self):
        data = container(b"name", [(b"a", b"12345"), (b"b", b"6")])
        for cut in range(len(data)):
            with self.assertRaises(sc.ContainerError, msg=cut):
                sc.parse(data[:cut])

    def test_trailing_bytes(self):
        with self.assertRaisesRegex(sc.ContainerError, "length does not match"):
            sc.parse(container(b"n", [(b"a", b"1")]) + b"x")

    def test_unknown_version(self):
        with self.assertRaisesRegex(sc.ContainerError, "not a version 1"):
            sc.parse(container(b"n", [], magic=b"n64gsav\x02"))

    def test_oversized_count_and_field_and_overflow(self):
        head = sc.MAGIC + w(1) + b"n" + w(1) + b"n"
        with self.assertRaisesRegex(sc.ContainerError, "too many blobs"):
            sc.parse(head + w(sc.MAX_BLOBS + 1))
        with self.assertRaisesRegex(sc.ContainerError, "field too long"):
            sc.parse(sc.MAGIC + w(sc.MAX_FIELD + 1))
        huge = head + w(2) + w(1) + b"a" + struct.pack("<Q", 2**64 - 1) + w(1) + b"b" + struct.pack("<Q", 2)
        with self.assertRaisesRegex(sc.ContainerError, "overflow"):
            sc.parse(huge, file_size=2**64)

    def test_duplicate_or_unsorted_blobs_are_flagged(self):
        self.assertFalse(sc.parse(container(b"n", [(b"b", b""), (b"a", b"")])).sorted_unique)
        self.assertFalse(sc.parse(container(b"n", [(b"a", b""), (b"a", b"")])).sorted_unique)
        self.assertFalse(sc.parse(container(b"n", [(b"", b"")])).sorted_unique)


class HeaderHash(unittest.TestCase):
    def test_known_answers(self):
        # Jenkins' published one-at-a-time values (seed 0, ASCII so the signed add is moot).
        self.assertEqual(sp.one_at_a_time(b"a", 0), 0xCA2E9442)
        self.assertEqual(sp.one_at_a_time(b"The quick brown fox jumps over the lazy dog", 0), 0x519E91F5)

    def test_seed_is_the_initial_value_and_bytes_are_signed(self):
        def reference(data, seed):
            h = seed
            for (c,) in struct.iter_unpack("<b", data):
                h = (h + c) % 2**32
                h = (h + h * 1024) % 2**32
                h ^= h >> 6
            h = (h * 9) % 2**32
            h ^= h >> 11
            return (h + h * 32768) % 2**32
        rnd = random.Random(7)
        for _ in range(20):
            data = bytes(rnd.randrange(256) for _ in range(368))
            self.assertEqual(sp.one_at_a_time(data, sp.HEADER_HASH_SEED), reference(data, sp.HEADER_HASH_SEED))
        self.assertEqual(sp.one_at_a_time(b"", sp.HEADER_HASH_SEED),
                         reference(b"", 0x4BF672ED))
        # 0x80 added as -128, not +128.
        self.assertNotEqual(sp.one_at_a_time(b"\x80", 0), sp.one_at_a_time(b"\x80\x00", 0))
        self.assertEqual(sp.one_at_a_time(b"\x80", 0), reference(b"\x80", 0))

    def test_the_stored_field_is_ignored(self):
        h = bytearray(random.Random(3).randbytes(368))
        first = sp.header_hash(bytes(h))
        h[352:356] = b"\xff\xff\xff\xff"
        self.assertEqual(sp.header_hash(bytes(h)), first)
        h[367] ^= 1
        self.assertNotEqual(sp.header_hash(bytes(h)), first)
        self.assertEqual(sp.header_hash(bytes(h) + b"ignored"), sp.header_hash(bytes(h)))


class Recognition(unittest.TestCase):
    def read(self, data: bytes) -> sc.Read:
        env = sc.parse(data)
        return sc.Read(env, tuple(data[b.offset:b.offset + min(b.size, sc.PREFIX)] for b in env.blobs), 0.0)

    def test_gameplay_slot_passes_without_claiming_more(self):
        v = sp.examine(self.read(save_file(b"ABCD0003")))
        self.assertEqual((v.kind, v.reference, v.status, v.consistent), (sp.GAMEPLAY, "Save 3", sp.HEADER_OK, True))
        self.assertNotIn("safe", v.status.lower())
        self.assertNotIn("verified", v.status.lower())

    def test_header_checksum(self):
        v = sp.examine(self.read(save_file(b"ABCD0003")))
        self.assertIn("Header checksum OK", v.passed)
        bad = save_file(b"ABCD0003", mutate=lambda d, h: (d[:365] + bytes([d[365] ^ 1]) + d[366:], h))  # unmirrored
        v = sp.examine(self.read(bad))
        self.assertEqual((v.kind, v.consistent, v.status), (sp.GAMEPLAY, False, "Header checksum does not match"))
        body = save_file(b"ABCD0003", mutate=lambda d, h: (d[:2000] + bytes([d[2000] ^ 1]) + d[2001:], h))
        self.assertTrue(sp.examine(self.read(body)).consistent)  # the body is under the keyed tag, not this

    def test_settings_family_is_other_data(self):
        v = sp.examine(self.read(save_file(b"profile_x", family="settings")))
        self.assertEqual((v.kind, v.status, v.family), (sp.OTHER, sp.CONSISTENT, "settings"))

    def test_every_mirror_is_checked(self):
        cases = {
            "sizes": lambda d, h: (d, h[:28] + bytes([h[28] ^ 1]) + h[29:]),
            "time field": lambda d, h: (d, h[:16] + b"\0\0\0\0" + h[20:]),
            "label": lambda d, h: (d, h[:40] + b"!" + h[41:]),
            "reference field": lambda d, h: (d, h[:24] + b"\1\0\0\0" + h[28:]),
            "Recorded data length": lambda d, h: (d[:360] + w(1) + d[364:], h),
            "Name inside": lambda d, h: (d[:296] + b"WXYZ0003" + d[304:], h),
            "Number inside": lambda d, h: (d[:348] + w(9) + d[352:], h),
            "Packed size": lambda d, h: (d[:24] + w(1) + d[28:], h[:28] + w(1) + h[32:]),
        }
        for words, mutate in cases.items():
            v = sp.examine(self.read(save_file(b"ABCD0003", mutate=mutate)))
            self.assertFalse(v.consistent, words)
            self.assertIn(words, v.status)
            self.assertEqual(v.kind, sp.GAMEPLAY)

    def test_unknown_shapes(self):
        unknown = [
            container(b"ABCD0001", [(b"other", b"1")]),
            container(b"ABCD0001", [(sp.DATA, b"ASAV")]),
            save_file(b"ABCD0001", mutate=lambda d, h: (d[:8] + w(9) + d[12:], h)),
            save_file(b"ABCD0001", mutate=lambda d, h: (d, h + b"x")),
            save_file(b"ABCD0001", mutate=lambda d, h: (b"XXXX" + d[4:], h)),
        ]
        for data in unknown:
            v = sp.examine(self.read(data))
            self.assertEqual(v.kind, sp.OTHER)
            self.assertFalse(v.consistent)

    def test_slot_layout_under_another_name_is_not_a_save(self):
        d, h = asav_pair(b"ABCD0001")
        data = container(b"notaslot", [(sp.DATA, d), (sp.HEADER, h)])
        v = sp.examine(self.read(data))
        self.assertEqual(v.kind, sp.OTHER)
        self.assertFalse(v.consistent)


class Folder(TempHome):
    def setUp(self):
        super().setUp()
        self.save_root = self.root / "data" / "nativ64"
        self.gs = self.save_root / "game.gamesave"
        self.prov = self.gs / USER / CONFIG
        self.prov.mkdir(parents=True)
        (self.save_root / "game").mkdir()
        (self.save_root / "game" / "unrelated.txt").write_text("x")

    def put(self, name: bytes, data: bytes, prov: Path | None = None) -> Path:
        p = (prov or self.prov) / sc.container_relpath(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def snapshot(self):
        out = {}
        for dirpath, dirs, files in os.walk(self.save_root):
            for n in dirs + files:
                p = os.path.join(dirpath, n)
                st = os.lstat(p)
                out[p] = (st.st_mode, st.st_size, st.st_mtime_ns, st.st_ino)
        return out

    def everything_shown(self, rows):
        return "\n".join(" ".join([r.provider, r.kind, r.reference, r.status, *r.details]) for r in rows)

    def test_scan_lists_saves_and_other_data_without_names_or_ids(self):
        self.put(b"ABCD0001", save_file(b"ABCD0001", seed=1))
        self.put(b"ABCD0002", save_file(b"ABCD0002", seed=2))
        self.put(b"profile_x", save_file(b"profile_x", family="settings"))
        self.put(b"Z" * 150, container(b"Z" * 150, [(b"secret blob", b"1")]))
        (self.prov / "broken.sav").write_bytes(b"n64gsav\x01\xff")
        (self.prov / "half.tmp").write_bytes(b"x")
        (self.prov / "link.sav").symlink_to(self.prov / "broken.sav")
        before = self.snapshot()
        rows = sv.scan(self.save_root, "game", CONFIG)
        self.assertEqual(before, self.snapshot())  # read only
        refs = [(r.reference, r.status) for r in rows]
        self.assertIn(("Save 1", sp.HEADER_OK), refs)
        self.assertIn(("Save 2", sp.HEADER_OK), refs)
        self.assertTrue(all(r.provider == "Play runs" for r in rows))
        self.assertEqual(sum(r.kind == sp.GAMEPLAY for r in rows), 2)
        self.assertTrue(any(r.reference == "Unfinished write" for r in rows))
        self.assertTrue(any(r.status == "File ends inside its table" for r in rows))
        shown = self.everything_shown(rows)
        for secret in ("ABCD", "profile_x", "ZZZ", "secret blob", LABEL, USER, CONFIG, str(self.root), "link"):
            self.assertNotIn(secret, shown)

    def test_name_mismatch_and_noncanonical_path(self):
        self.put(b"ABCD0001", save_file(b"ABCD0002"))  # file at one name, names another
        p = self.prov / ("^z" * 50 + ".d")
        p.mkdir()
        (p / ("^z" * 10 + ".sav")).write_bytes(container(b"Z" * 60, []))  # the runner writes one file
        rows = sv.scan(self.save_root, "game", CONFIG)
        self.assertIn("Names another container", [r.status for r in rows])
        noncanon = [r for r in rows if "would not choose" in " ".join(r.details)]
        self.assertEqual(len(noncanon), 1)

    def test_providers_are_kept_apart(self):
        other = self.gs / USER / "~none"
        other.mkdir()
        self.put(b"ABCD0001", save_file(b"ABCD0001"))
        self.put(b"ABCD0001", save_file(b"ABCD0001"), prov=other)
        rows = sv.scan(self.save_root, "game", CONFIG)
        self.assertEqual(sorted(r.provider for r in rows), ["No configuration", "Play runs"])

    def test_missing_folders_are_not_created(self):
        empty = self.root / "nowhere" / "nativ64"
        self.assertEqual(sv.scan(empty, "game", CONFIG), [])
        self.assertFalse(empty.exists())
        self.assertEqual(sv.scan(self.save_root, "othertitle", CONFIG), [])

    def test_reader_does_not_follow_links_or_read_fifos(self):
        target = self.put(b"ABCD0001", save_file(b"ABCD0001"))
        with self.assertRaisesRegex(sc.ContainerError, "cannot be opened"):
            link = self.prov / "l.sav"
            link.symlink_to(target)
            sc.read_file(link)
        fifo = self.prov / "f.sav"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(sc.ContainerError, "not a regular file"):
            sc.read_file(fifo)

    def test_list(self):
        self.put(b"ABCD0001", save_file(b"ABCD0001"))
        self.put(b"profile_x", save_file(b"profile_x", family="settings"))
        d = sv.SaveList(self.save_root, "game", CONFIG, lambda: True)
        end = time.monotonic() + 10
        while d.scanning and time.monotonic() < end:
            APP.processEvents()
            time.sleep(0.01)
        self.assertFalse(d.scanning)
        self.assertEqual(d.running.text(), sv.RUN_UP_NOTE)
        texts = []
        it = QtWidgets.QTreeWidgetItemIterator(d.tree)
        while it.value():
            texts.append([it.value().text(c) for c in range(4)])
            it += 1
        self.assertIn("Gameplay saves", [t[0] for t in texts])
        self.assertIn("Other data", [t[0] for t in texts])
        save = next(t for t in texts if t[0] == "Save 1")
        self.assertEqual(save[3], sp.HEADER_OK)
        self.assertFalse(any(LABEL in " ".join(t) or "ABCD" in " ".join(t) for t in texts))
        self.assertEqual(d.gameplay_count(), 1)
        self.assertFalse(d.details_btn.isEnabled())
        item = d.tree.findItems("Save 1", QtCore.Qt.MatchFlag.MatchRecursive)[0]
        d.tree.setCurrentItem(item)
        self.assertTrue(d.details_btn.isEnabled())
        detail = d.details_text(d._chosen())
        self.assertIn("not proof", detail)
        self.assertNotIn("ABCD", detail)
        d.set_target(None, None, None, None)
        d.refresh()
        self.assertEqual(d.tree.topLevelItemCount(), 0)
        self.assertIn("No save folder", d.status.text())
        d.deleteLater()


class Page(TempHome):
    def test_saves_page_lists_the_title_saves(self):
        from nativ64_launcher import gui
        self.with_xdg()
        c, _ = self.core()
        game = self.fake_game(installed=True)
        (game / "MicrosoftGame.config").write_text(
            '<Game><TitleId>ABCDEF12</TitleId><ExecutableList><Executable Name="game.exe"/>'
            '</ExecutableList></Game>')
        page = gui.SavesPage(c, lambda: False)
        self.assertEqual(page.list.stem, "game")
        self.assertEqual(page.list.expected_config, CONFIG)
        self.assertEqual(page.list.save_root, c.save_root())
        self.assertIsNone(page.list.key_status)  # no save key kept
        self.assertEqual(page.keys_state.text(), "Not set up.")
        self.assertFalse(page.keys_check_btn.isEnabled())
        self.assertTrue(page.files.isHidden())
        page.all_files_btn.setChecked(True)
        self.assertFalse(page.files.isHidden())
        page.list.stop()
        page.deleteLater()


    def test_saves_page_fits_a_small_window(self):
        """900x600 with text at 140% (KDE scaling): nothing needs a horizontal scroll and no
        button is narrower than its text."""
        from nativ64_launcher import gui
        c, _ = self.core()
        page = gui.SavesPage(c, lambda: False)
        font = QtWidgets.QApplication.font()
        font.setPointSizeF(font.pointSizeF() * 1.4)
        page.setFont(font)
        page.resize(900, 600)
        page.show()
        APP.processEvents()
        scroll = page.findChild(QtWidgets.QScrollArea)
        self.assertLessEqual(scroll.widget().minimumSizeHint().width(), scroll.viewport().width())
        shown = [b for b in page.findChildren(QtWidgets.QPushButton) if b.isVisible()]
        self.assertGreaterEqual(len(shown), 10)
        for b in shown:
            self.assertGreaterEqual(b.width(), b.sizeHint().width(), b.text())
        page.hide()
        page.list.stop()
        page.deleteLater()


if __name__ == "__main__":
    unittest.main()
