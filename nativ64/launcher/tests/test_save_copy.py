"""Copying a gameplay save to a new slot (save_copy, alpha, developer flag).

Every container here is generated in code; no save bytes from any game are used."""

import errno
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6 import QtCore, QtWidgets  # noqa: E402

from nativ64_launcher import save_container as sc, save_copy as cp, save_fs as tx  # noqa: E402
from nativ64_launcher import save_payload as sp, save_list as sv, saves  # noqa: E402

from test_save_viewer import CONFIG, LABEL, USER, container, save_file  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

# The same bytes the runner's writer produces (crates/nativ64 xgamesave tests,
# the_launcher_save_encoder_matches_the_runner).
RUNNER_VECTOR = bytes.fromhex(
    "6e36346773617601080000004142434430303037080000004142434430303037020000000e000000"
    "536176652047616d652044617461040000000000000010000000536176652047616d65204865616465720200000000000000"
    "415341560600")


def blobs_of(data):
    env = sc.parse(data)
    return env, [data[b.offset:b.offset + b.size] for b in env.blobs]


def diff_ranges(a: bytes, b: bytes):
    out, start = [], None
    for i in range(len(a)):
        if a[i] != b[i] and start is None:
            start = i
        elif a[i] == b[i] and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(a)))
    return out


class Encoding(unittest.TestCase):
    def test_matches_the_runner(self):
        out = cp.encode(b"ABCD0007", b"ABCD0007", [(b"Save Game Data", b"ASAV"), (b"Save Game Header", b"\x06\0")])
        self.assertEqual(out, RUNNER_VECTOR)
        self.assertEqual(cp.relpath_for(b"ABCD0007"), "^a^b^c^d0007.sav")

    def test_round_trip_is_byte_identical(self):
        cases = [
            container(b"n", []),
            container(b"n", [(b"a", b"xyz"), (b"b", b""), (b"c", b"12")], display=b"\xff raw"),
            save_file(b"ABCD0003"),
            container(b"Z" * 256, [(b"blob", bytes(range(256)) * 3)]),
        ]
        for data in cases:
            env, blobs = blobs_of(data)
            self.assertEqual(cp.encode(env.name, env.display, list(zip([b.name for b in env.blobs], blobs))), data)

    def test_refuses_oversized_fields(self):
        with self.assertRaises(ValueError):
            cp.encode(b"x" * (sc.MAX_FIELD + 1), b"", [])


class Labels(unittest.TestCase):
    def test_round_trip_and_padding(self):
        for text in ("", "Fictional", "é ü ñ", "\U0001F600 non-BMP", "x" * cp.MAX_LABEL_UNITS):
            field = cp.encode_label(text)
            self.assertEqual(len(field), cp.LABEL_FIELD)
            self.assertEqual(field[-2:], b"\0\0")
            self.assertEqual(cp.decode_label(field), text)

    def test_limits(self):
        with self.assertRaisesRegex(cp.CopyRefused, "longer"):
            cp.encode_label("x" * (cp.MAX_LABEL_UNITS + 1))
        # A character outside the BMP takes two code units.
        cp.encode_label("\U0001F600" * (cp.MAX_LABEL_UNITS // 2))
        with self.assertRaisesRegex(cp.CopyRefused, "longer"):
            cp.encode_label("xx" + "\U0001F600" * (cp.MAX_LABEL_UNITS // 2))
        with self.assertRaisesRegex(cp.CopyRefused, "NUL"):
            cp.encode_label("a\0b")
        with self.assertRaisesRegex(cp.CopyRefused, "cannot be stored"):
            cp.encode_label("lone \ud800 surrogate")

    def test_undecodable_label_is_none(self):
        self.assertIsNone(cp.decode_label(b"\x00\xd8" + bytes(254)))  # lone high surrogate


class Build(unittest.TestCase):
    def test_only_the_name_and_number_change(self):
        old = save_file(b"ABCD0003")
        new = cp.build(old, b"ABCD0005", None)
        env_old, (d_old, h_old) = blobs_of(old)
        env_new, (d_new, h_new) = blobs_of(new)
        self.assertEqual((env_new.name, env_new.display), (b"ABCD0005", b"ABCD0005"))
        self.assertEqual(h_new, h_old)
        changed = diff_ranges(d_old, d_new)
        self.assertEqual(changed[:2], [(303, 304), (348, 349)])
        self.assertTrue(all(352 <= a and b <= 356 for a, b in changed[2:]))
        self.assertEqual(struct.unpack_from("<I", d_new, 348)[0], 5)
        self.assertEqual(struct.unpack_from("<I", d_new, 352)[0], sp.header_hash(d_new))
        self.assertNotEqual(d_new[352:356], d_old[352:356])
        self.assertEqual(d_new[-32:], d_old[-32:])  # the keyed tag is carried over unchanged
        v = sp.examine(sc.Read(env_new, tuple(x[:sc.PREFIX] for x in (d_new, h_new)), 0.0))
        self.assertEqual((v.reference, v.status), ("Save 5", sp.HEADER_OK))

    def test_new_label_changes_both_copies(self):
        old = save_file(b"ABCD0003")
        new = cp.build(old, b"ABCD0004", "Another \U0001F600")
        _, (d_old, h_old) = blobs_of(old)
        _, (d_new, h_new) = blobs_of(new)
        self.assertEqual(d_new[40:296], h_new[36:292])
        self.assertEqual(cp.decode_label(d_new[40:296]), "Another \U0001F600")
        self.assertTrue(all(36 <= a and b <= 292 for a, b in diff_ranges(h_old, h_new)))
        self.assertTrue(all(40 <= a and b <= 356 for a, b in diff_ranges(d_old, d_new)))
        self.assertEqual(struct.unpack_from("<I", d_new, 352)[0], sp.header_hash(d_new))
        self.assertEqual(d_new[368:], d_old[368:])
        self.assertEqual(cp.decode_label(cp.build(old, b"ABCD0004", "")[sc.parse(old).blobs[0].offset + 40:][:256]),
                         "")

    def test_refuses_an_inconsistent_source(self):
        bad = save_file(b"ABCD0003", mutate=lambda d, h: (d, h[:16] + b"\0\0\0\0" + h[20:]))
        with self.assertRaisesRegex(cp.CopyRefused, "time field"):
            cp.build(bad, b"ABCD0004", None)
        with self.assertRaisesRegex(cp.CopyRefused, "checks"):
            cp.build(save_file(b"profile_x", family="settings"), b"ABCD0004", None)

    def test_refuses_a_target_of_another_shape(self):
        for target in (b"ABCD00004", b"abcd0004", b"ABC0004"):
            with self.assertRaisesRegex(cp.CopyRefused, "shape"):
                cp.build(save_file(b"ABCD0003"), target, None)

    def test_check_refuses_a_stale_header_checksum(self):
        old = save_file(b"ABCD0003")
        env, (d, h) = blobs_of(cp.build(old, b"ABCD0005", None))
        d = bytearray(d)
        d[352:356] = blobs_of(old)[1][0][352:356]  # the source's checksum, not recomputed
        stale = cp.encode(env.name, env.display, [(sp.DATA, bytes(d)), (sp.HEADER, h)])
        with self.assertRaisesRegex(cp.CopyRefused, "checks|checksum"):
            cp.check(old, stale, b"ABCD0005", False)

    def test_alpha_note_warns_about_the_keyed_tag(self):
        self.assertIn("keyed tag", cp.ALPHA_NOTE)
        self.assertIn("refuse", cp.ALPHA_NOTE)

    def test_check_catches_a_change_outside_the_allowed_bytes(self):
        old = save_file(b"ABCD0003")
        env, (d, h) = blobs_of(cp.build(old, b"ABCD0005", None))
        d = bytearray(d)
        d[1000] ^= 1
        damaged = cp.encode(env.name, env.display, [(sp.DATA, bytes(d)), (sp.HEADER, h)])
        with self.assertRaisesRegex(cp.CopyRefused, "must keep"):
            cp.check(old, damaged, b"ABCD0005", False)


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "nativ64"
        self.prov = self.root / "game.gamesave" / USER / CONFIG
        self.prov.mkdir(parents=True)
        (self.root / "game").mkdir()
        (self.root / "game" / "unrelated.txt").write_text("x")
        self.src_path = self.put(b"ABCD0001", save_file(b"ABCD0001", seed=1))
        self.put(b"ABCD0002", save_file(b"ABCD0002", seed=2))
        self.up = False

    def put(self, name, data):
        p = self.prov / sc.container_relpath(name)
        p.write_bytes(data)
        return p

    def source(self):
        rows = sv.scan(self.root, "game", CONFIG)
        return next(r.source for r in rows if r.reference == "Save 1")

    def live(self):
        out = {}
        for dirpath, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if d != saves.BACKUPS]
            for n in files:
                p = Path(dirpath) / n
                out[str(p.relative_to(self.root))] = p.read_bytes()
        return out

    def backups(self):
        b = self.root / saves.BACKUPS
        return sorted(p.name for p in b.iterdir()) if b.is_dir() else []

    def copy(self, number=3, label=None, token=None):
        src = self.source()
        return cp.copy_slot(self.root, src, token or cp.token_of(src), number, label, lambda: self.up)

    def assert_unchanged(self, before):
        self.assertEqual(self.live(), before)
        self.assertEqual([n for n in os.listdir(self.root) if n.startswith(cp.WORK_PREFIX)], [])

    def test_rows_carry_a_source_only_for_consistent_gameplay_saves(self):
        self.put(b"ABCD0007", save_file(b"ABCD0007", mutate=lambda d, h: (d, h[:16] + b"\0\0\0\0" + h[20:])))
        self.put(b"profile_x", save_file(b"profile_x", family="settings"))
        rows = sv.scan(self.root, "game", CONFIG)
        with_source = sorted(r.reference for r in rows if r.source is not None)
        self.assertEqual(with_source, ["Save 1", "Save 2"])
        src = self.source()
        self.assertEqual(src.free_numbers()[:3], [3, 4, 5])
        self.assertNotIn(7, src.free_numbers())  # taken by the inconsistent save too
        self.assertEqual(len(src.free_numbers()), cp.LAST_SLOT - 3)
        self.assertNotIn("source", repr(rows[0]))

    def test_copy(self):
        original = self.src_path.read_bytes()
        mtime = self.src_path.stat().st_mtime_ns
        done = self.copy(3, "Copy label")
        self.assertEqual(done.reference, "Save 3")
        self.assertEqual((self.src_path.read_bytes(), self.src_path.stat().st_mtime_ns), (original, mtime))
        new = self.prov / cp.relpath_for(b"ABCD0003")
        self.assertEqual(new.read_bytes(), cp.build(original, b"ABCD0003", "Copy label"))
        rows = {r.reference: r for r in sv.scan(self.root, "game", CONFIG)}
        self.assertEqual(rows["Save 3"].status, sp.HEADER_OK)
        self.assertIn("Check: Header checksum OK", rows["Save 3"].details)
        self.assertIn("Keyed tag at the end of the data: not checked (needs the game's key)", rows["Save 3"].details)
        # The backup is a Restore-compatible snapshot taken before the copy existed.
        names = self.backups()
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].endswith("-" + cp.BACKUP_LABEL))
        self.assertEqual(done.backup, self.root / saves.BACKUPS / names[0])
        snap = done.backup / "game.gamesave" / USER / CONFIG
        self.assertEqual(sorted(os.listdir(snap)), sorted([cp.relpath_for(b"ABCD0001"), cp.relpath_for(b"ABCD0002")]))
        self.assertTrue((done.backup / "game" / "unrelated.txt").is_file())
        self.assertEqual([n for n in os.listdir(self.root) if n.startswith(cp.WORK_PREFIX)], [])

    def test_refused_while_a_run_is_up(self):
        before = self.live()
        self.up = True
        with self.assertRaisesRegex(cp.CopyRefused, "Close the game"):
            self.copy()
        self.assert_unchanged(before)
        self.assertEqual(self.backups(), [])

    def test_refused_when_the_slot_exists(self):
        before = self.live()
        with self.assertRaisesRegex(cp.CopyRefused, "Save 2 already exists"):
            self.copy(2)
        self.assert_unchanged(before)
        self.assertEqual(self.backups(), [])

    def test_a_slot_appearing_before_publish_is_not_replaced(self):
        before = self.live()
        real = tx.publish

        def racing(*a, **kw):
            self.put(b"ABCD0003", b"someone else's file")
            return real(*a, **kw)

        with patch.object(tx, "publish", racing):
            with self.assertRaisesRegex(cp.CopyRefused, "already exists") as e:
                self.copy(3)
        self.assertEqual((self.prov / cp.relpath_for(b"ABCD0003")).read_bytes(), b"someone else's file")
        self.assertIsNotNone(e.exception.backup)
        self.assertTrue(e.exception.backup.is_dir())
        (self.prov / cp.relpath_for(b"ABCD0003")).unlink()
        self.assert_unchanged(before)

    def test_refused_when_the_lock_is_busy(self):
        before = self.live()
        with tx.locked(self.root):
            with self.assertRaisesRegex(cp.CopyRefused, "busy"):
                self.copy()
        self.assert_unchanged(before)
        self.assertEqual(self.backups(), [])

    def test_refused_when_the_source_changed_since_review(self):
        src = self.source()
        token = cp.token_of(src)
        data = bytearray(self.src_path.read_bytes())
        data[-1] ^= 1
        self.src_path.write_bytes(bytes(data))
        before = self.live()
        with self.assertRaisesRegex(cp.CopyRefused, "changed since"):
            cp.copy_slot(self.root, src, token, 3, None, lambda: False)
        self.assert_unchanged(before)

    def test_backup_failure_writes_nothing(self):
        before = self.live()
        with patch.object(saves, "copy_backup", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaisesRegex(cp.CopyRefused, "backup failed"):
                self.copy()
        self.assert_unchanged(before)

    def test_damaged_staged_file_is_not_published(self):
        before = self.live()
        real = cp._write_all

        def damaging(fd, data):
            real(fd, data[:-1] + bytes([data[-1] ^ 1]))

        with patch.object(cp, "_write_all", damaging):
            with self.assertRaisesRegex(cp.CopyRefused, "read back intact") as e:
                self.copy()
        self.assert_unchanged(before)
        self.assertTrue(e.exception.backup.is_dir())

    def test_publish_failure_leaves_the_folder_unchanged(self):
        before = self.live()
        with patch.object(tx, "publish", side_effect=OSError(errno.EIO, "io")):
            with self.assertRaisesRegex(cp.CopyRefused, "could not be put in place") as e:
                self.copy()
        self.assert_unchanged(before)
        self.assertEqual(len(self.backups()), 1)
        self.assertIsNotNone(e.exception.backup)

    def test_bad_number_or_label_is_refused_before_any_backup(self):
        before = self.live()
        for number, label, why in ((0, None, "slot number"), (cp.LAST_SLOT + 1, None, "slot number"),
                                   (3, "x" * 200, "longer"), (3, "a\0", "NUL")):
            with self.assertRaisesRegex(cp.CopyRefused, why):
                self.copy(number, label)
        self.assert_unchanged(before)
        self.assertEqual(self.backups(), [])

    def test_inconsistent_source_is_refused(self):
        self.src_path.write_bytes(save_file(b"ABCD0001", mutate=lambda d, h: (d[:348] + struct.pack("<I", 9)
                                                                              + d[352:], h)))
        src = cp.Source(self.prov, self.src_path.name, b"ABCD0001", frozenset({b"ABCD0001", b"ABCD0002"}))
        before = self.live()
        with self.assertRaisesRegex(cp.CopyRefused, "Number inside"):
            cp.copy_slot(self.root, src, cp.token_of(src), 3, None, lambda: False)
        self.assert_unchanged(before)

    def test_source_outside_the_save_root_is_refused(self):
        src = cp.Source(Path(self.tmp.name), "x.sav", b"ABCD0001", frozenset())
        with self.assertRaisesRegex(cp.CopyRefused, "not in the save folder"):
            cp.copy_slot(self.root, src, cp.Token(0, 0, ""), 3, None, lambda: False)

    def test_a_leftover_workspace_is_reserved(self):
        (self.root / (cp.WORK_PREFIX + "abc")).mkdir()
        self.assertNotIn(cp.WORK_PREFIX + "abc", [p.name for p in saves.top_items(self.root)])
        self.assertNotIn(cp.WORK_PREFIX + "abc", [e.path for e in saves.listing(self.root)])
        self.assertIn("Unfinished save copy", saves.recovery_notice(self.root))
        done = self.copy()  # the backup skips it
        self.assertFalse((done.backup / (cp.WORK_PREFIX + "abc")).exists())


class Dialog(Folder):
    def dialog(self, flag: str | None):
        env = {} if flag is None else {sv.COPY_FLAG: flag}
        with patch.dict(os.environ, env, clear=False):
            if flag is None:
                os.environ.pop(sv.COPY_FLAG, None)
            d = sv.SaveList(self.root, "game", CONFIG, lambda: self.up)
        self.wait(d)
        return d

    def wait(self, d):
        end = time.monotonic() + 20
        while (d.scanning or d.copying) and time.monotonic() < end:
            APP.processEvents()
            time.sleep(0.01)
        APP.processEvents()
        self.assertFalse(d.scanning or d.copying)

    def select(self, d, ref):
        d.tree.setCurrentItem(d.tree.findItems(ref, QtCore.Qt.MatchFlag.MatchRecursive)[0])

    def test_copy_is_hidden_without_the_flag(self):
        for flag in (None, "0", "yes"):
            d = self.dialog(flag)
            self.assertFalse(d.allow_copy, flag)
            self.assertTrue(d.copy_btn.isHidden())
            self.assertTrue(d.alpha.isHidden())
            d.deleteLater()

    def test_copy_with_the_flag(self):
        d = self.dialog("1")
        self.assertFalse(d.copy_btn.isHidden())
        self.assertFalse(d.alpha.isHidden())
        self.assertIn("Alpha", d.alpha.text())
        self.assertFalse(d.copy_btn.isEnabled())
        self.select(d, "Save 1")
        self.assertTrue(d.copy_btn.isEnabled())
        seen = {}

        def ask(source, label):
            seen["label"] = label
            return 4, None

        def confirm(row, number, new_label):
            seen["review"] = sv.review_text(row, number, new_label)
            return True

        with patch.object(d, "ask_copy", ask), patch.object(d, "confirm_copy", confirm):
            d.copy_btn.click()
            self.wait(d)
        self.assertEqual(seen["label"], LABEL)  # only handed to the form's edit field
        self.assertIn("Copy Save 1 to Save 4.", seen["review"])
        self.assertIn("backs up the whole save folder", seen["review"])
        self.assertTrue((self.prov / cp.relpath_for(b"ABCD0004")).is_file())
        self.assertIn("Copied to Save 4", d.status.text())
        refs = []
        it = QtWidgets.QTreeWidgetItemIterator(d.tree)
        while it.value():
            refs.append(" ".join(it.value().text(c) for c in range(4)))
            it += 1
        self.assertIn("Save 4", " ".join(refs))
        self.assertFalse(any(LABEL in r or "ABCD" in r for r in refs))
        self.assertNotIn(str(Path.home()), d.status.text())
        d.deleteLater()

    def test_cancel_writes_nothing(self):
        d = self.dialog("1")
        self.select(d, "Save 1")
        before = self.live()
        with patch.object(d, "ask_copy", lambda s, l: (4, None)), patch.object(d, "confirm_copy", lambda *a: False):
            d.copy_btn.click()
        with patch.object(d, "ask_copy", lambda s, l: None):
            d.copy_btn.click()
        self.wait(d)
        self.assertEqual(self.live(), before)
        self.assertEqual(self.backups(), [])
        d.deleteLater()

    def test_refusal_is_shown(self):
        d = self.dialog("1")
        self.select(d, "Save 1")
        with patch.object(d, "ask_copy", lambda s, l: (4, None)), patch.object(d, "confirm_copy", lambda *a: True), \
                patch.object(saves, "copy_backup", side_effect=OSError(errno.ENOSPC, "full")):
            d.copy_btn.click()
            self.wait(d)
        self.assertIn("Not copied: The backup failed", d.status.text())
        d.deleteLater()

    def test_run_up_blocks_the_form(self):
        d = self.dialog("1")
        self.select(d, "Save 1")
        self.up = True
        with patch.object(d, "ask_copy", side_effect=AssertionError("form opened")):
            d.copy_btn.click()
        self.assertIn("Close the game", d.status.text())
        d.deleteLater()

    def test_form(self):
        src = self.source()
        form = sv.CopyForm(src, "Old", None)
        self.assertEqual(form.choice(), (3, None))
        self.assertFalse(form.label.isEnabled())
        form.change_label.setChecked(True)
        self.assertTrue(form.label.isEnabled())
        self.assertEqual(form.choice(), (3, None))  # unchanged text keeps the bytes
        form.label.setText("New")
        form.slot.setCurrentIndex(2)
        self.assertEqual(form.choice(), (5, "New"))
        form.label.setText("")
        self.assertEqual(form.choice(), (5, ""))
        self.assertEqual(form.label.maxLength(), cp.MAX_LABEL_UNITS)
        form.deleteLater()
        unknown = sv.CopyForm(src, None, None)
        self.assertIn("cannot be shown", unknown.change_label.text())
        unknown.deleteLater()


if __name__ == "__main__":
    unittest.main()
