"""Maintenance > Folders > Saves: the chosen folder reaches the run (NATIV64_SAVE_DIR) and every
launcher reader of saves, and choosing never moves, copies or deletes a save. Everything stays in
the test's temporary home; nothing starts the title."""

import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

from helpers import close_window

from nativ64_launcher import folders as fo
from nativ64_launcher import paths as paths_mod
from nativ64_launcher import save_keys as sk
from nativ64_launcher import ziplogs
from nativ64_launcher.core import Core

from test_folders import Base

STEM = "game"


class SavesBase(Base):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(os.environ, {"HOME": self.env["HOME"]}))
        os.environ.pop("XDG_DATA_HOME", None)
        os.environ.pop(paths_mod.SAVE_DIR_VAR, None)

    def a_save(self, root: Path, name: str = "slot", data: bytes = b"save") -> Path:
        p = root / f"{STEM}.gamesave" / "provider" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def snapshot(self, root: Path) -> dict:
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


class SavesFolder(SavesBase):
    def test_the_runner_variable_wins_like_the_runtime(self):
        cwd = self.root / "game"
        self.assertEqual(paths_mod.play_saves({"HOME": "/h"}, cwd), cwd / "/h/.local/share/nativ64")
        self.assertEqual(paths_mod.play_saves({"HOME": "/h", "NATIV64_SAVE_DIR": "/s"}, cwd), Path("/s"))
        self.assertEqual(paths_mod.play_saves({"HOME": "/h", "NATIV64_SAVE_DIR": "rel"}, cwd),
                         cwd / "/h/.local/share/nativ64")

    def test_default_then_a_chosen_folder_is_persisted_and_reset(self):
        self.assertEqual(self.paths.saves, self.paths.data / "nativ64")
        old = self.a_save(self.paths.default_saves)
        before = self.snapshot(self.paths.default_saves)
        dest = self.root / "saves"
        p = fo.plan("saves", dest, self.paths, self.env)
        self.assertEqual(p.modes, [fo.EMPTY])  # never a copy
        self.assertTrue(any("Nothing is moved or copied" in n for n in p.notes))
        fo.execute(p, fo.EMPTY, self.paths)
        self.reload()
        self.assertEqual(self.paths.saves, dest)
        self.assertTrue(dest.is_dir())
        self.assertEqual(os.listdir(dest), [])
        self.assertEqual(self.snapshot(self.paths.default_saves), before)
        self.assertTrue(old.is_file())
        data = json.loads((self.paths.config / fo.FILE).read_text())
        self.assertEqual(data["saves"], str(dest))
        self.assertNotIn("left", data)  # no "old copy" to delete for saves
        self.assertIsNone(fo.old_copy(self.paths, "saves"))
        back = fo.plan("saves", None, self.paths, self.env)
        self.assertEqual(back.modes, [fo.EXISTING])
        fo.execute(back, fo.EXISTING, self.paths)
        self.reload()
        self.assertEqual(self.paths.saves, self.paths.default_saves)
        self.assertNotIn("saves", json.loads((self.paths.config / fo.FILE).read_text()))
        self.assertEqual(self.snapshot(self.paths.default_saves), before)

    def test_a_folder_with_saves_is_used_as_it_is(self):
        dest = self.root / "elsewhere"
        self.a_save(dest, data=b"other")
        p = fo.plan("saves", dest, self.paths, self.env)
        self.assertEqual(p.modes, [fo.EXISTING])
        self.assertEqual(p.target, dest)
        fo.execute(p, fo.EXISTING, self.paths)
        self.reload()
        self.assertEqual(self.paths.saves, dest)
        # A folder with other files and no saves gets a child of its own.
        busy = self.root / "busy"
        (busy).mkdir()
        (busy / "notes.txt").write_text("x")
        self.assertEqual(fo.plan("saves", busy, self.paths, self.env).target, busy / "nativ64-saves")

    def test_unwritable_or_unsafe_folders_are_refused(self):
        ro = self.root / "ro"
        ro.mkdir()
        ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            if os.access(ro, os.W_OK):
                self.skipTest("running as a user that can write anywhere")
            with self.assertRaisesRegex(fo.FoldersError, "can't write"):
                fo.plan("saves", ro / "saves", self.paths, self.env)
        finally:
            ro.chmod(0o700)
        for bad in (self.paths.config / "x", self.paths.state, self.root / "missing" / "x"):
            with self.assertRaises(fo.FoldersError, msg=str(bad)):
                fo.plan("saves", bad, self.paths, self.env)
        # Another role can't go inside the saves folder.
        with self.assertRaises(fo.FoldersError):
            fo.plan("vkx_store", self.paths.default_saves / "store", self.paths, self.env)

    def test_the_run_and_every_reader_follow_the_choice(self):
        dest = self.root / "saves"
        dest.mkdir()
        self.set_folders(saves=dest)
        c = self.composed()
        self.assertEqual(c.set["NATIV64_SAVE_DIR"], str(dest))
        self.assertEqual(c.source["NATIV64_SAVE_DIR"], "folders")
        core = Core(self.paths)
        root = core.save_root()
        self.assertEqual(root, dest)  # the Saves page, Copy, the editor, backups
        self.assertEqual(sk.key_path(root, STEM).parent.parent, dest)  # save keys and the capture
        # Extra variables still win, as for the other folders.
        x = self.composed(extra=f"NATIV64_SAVE_DIR={self.root / 'x'}")
        self.assertEqual(x.set["NATIV64_SAVE_DIR"], str(self.root / "x"))
        self.assertEqual(x.source["NATIV64_SAVE_DIR"], "extra")

    def test_unset_leaves_the_child_environment_without_the_variable(self):
        self.assertNotIn("NATIV64_SAVE_DIR", self.composed().set)

    def test_a_missing_chosen_folder_stops_the_run(self):
        self.set_folders(saves=self.root / "gone")
        self.assertTrue(any("saves folder" in e for e in self.composed().errors))

    def test_log_zips_skip_both_the_chosen_and_the_default_saves(self):
        dest = self.root / "saves"
        dest.mkdir()
        self.set_folders(saves=dest)
        for folder in (dest, self.paths.default_saves):
            f = folder / "x.log"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
            self.assertTrue(ziplogs._inside(f, dest) or ziplogs._inside(f, self.paths.default_saves))
        run = self.paths.state / "nativ64-run-AAAAAA"
        run.mkdir(parents=True)
        (run / "title.log").write_text("t")
        (run / "chosen.log").symlink_to(dest / "x.log")
        names = [n for n, _ in ziplogs.members(run, self.paths)]
        self.assertIn("nativ64-run-AAAAAA/title.log", names)
        self.assertNotIn("nativ64-run-AAAAAA/chosen.log", names)


class SavesRow(SavesBase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_the_row_switches_and_says_where_the_saves_are(self):
        from nativ64_launcher.folders_page import FoldersPage, ReviewDialog
        self.a_save(self.paths.default_saves)
        core = Core(self.paths)
        page = FoldersPage(core, run_up=lambda: False)
        self.addCleanup(close_window, page)
        row = page.rows["saves"]
        self.assertEqual(row["source"].text(), "Default")
        self.assertTrue(row["choose"].isEnabled())
        dest = self.root / "saves"
        p = fo.plan("saves", dest, self.paths, self.env)
        dialog = ReviewDialog(p)
        self.addCleanup(close_window, dialog)
        self.assertEqual(list(dialog.choices), [fo.EMPTY])
        page.apply(p, fo.EMPTY, wait=True)
        self.app.processEvents()
        self.assertEqual(row["source"].text(), "Custom")
        self.assertTrue(row["old"].isHidden())
        page.refresh()
        self.assertIn("has no saves yet", page.status.text())
        self.assertIn("nothing was moved", page.status.text())
