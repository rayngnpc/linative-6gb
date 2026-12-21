"""Cached textures: Auto's rule (cores and free space), the store's folder checks and counts, the composed
environment, and the Cached Textures page. Nothing here starts the runner."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome, close_window  # noqa: E402

from nativ64_launcher import autosetup, inflate_store as st  # noqa: E402

GIB = 1 << 30


def fake_cpus(root: Path, cores: int, smt: bool, packages: int = 1) -> Path:
    """A /sys/devices/system/cpu with `cores` physical cores per package, two threads each with SMT."""
    cpu = root / "cpu"
    n = 0
    for pkg in range(packages):
        for core in range(cores):
            for _ in range(2 if smt else 1):
                topo = cpu / f"cpu{n}" / "topology"
                topo.mkdir(parents=True)
                (topo / "core_id").write_text(f"{core * 4}\n")  # core ids need not be dense
                (topo / "physical_package_id").write_text(f"{pkg}\n")
                (topo / "die_id").write_text("0\n")
                n += 1
    (cpu / "smt").mkdir(parents=True, exist_ok=True)
    (cpu / "smt" / "active").write_text("1\n" if smt else "0\n")
    return cpu


class Cores(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        autosetup.physical_cores.cache_clear()

    def test_physical_cores_count_cores_not_threads(self):
        for i, (cores, smt, packages, want) in enumerate([(6, True, 1, 6), (8, True, 1, 8), (8, False, 1, 8),
                                                           (12, True, 1, 12), (16, True, 1, 16), (8, True, 2, 16)]):
            with self.subTest(cores=cores, smt=smt, packages=packages):
                self.assertEqual(autosetup.physical_cores(fake_cpus(self.dir / str(i), cores, smt, packages)), want)

    def test_without_topology_the_logical_count_is_halved_unless_smt_is_off(self):
        on = self.dir / "on"
        (on / "smt").mkdir(parents=True)
        (on / "smt" / "active").write_text("1")
        self.assertEqual(autosetup.physical_cores(on, 16), 8)
        off = self.dir / "off"
        (off / "smt").mkdir(parents=True)
        (off / "smt" / "active").write_text("0")
        self.assertEqual(autosetup.physical_cores(off, 8), 8)
        self.assertEqual(autosetup.physical_cores(self.dir / "none", 12), 6, "no SMT file: halved")
        self.assertEqual(autosetup.physical_cores(self.dir / "one", 1), 1)


class Rule(unittest.TestCase):
    def test_on_for_eight_cores_or_fewer_with_room(self):
        for cores, on in ((6, True), (8, True), (12, False), (16, False)):
            with self.subTest(cores=cores):
                auto = autosetup.texture_store_auto(cores, 500 * GIB)
                self.assertEqual((auto.on, auto.why), (on, f"{cores} cores"))
        self.assertTrue(autosetup.texture_store_auto(8, None).on, "unknown free space is not held against it")

    def test_low_disk_keeps_it_off(self):
        auto = autosetup.texture_store_auto(6, 20 * GIB)
        self.assertEqual((auto.on, auto.why), (False, "6 cores, only 20 GB free"))
        self.assertTrue(autosetup.texture_store_auto(6, 30 * GIB).on)


class Store(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_the_folder_follows_the_runners_rule(self):
        env = {"HOME": "/home/somebody", "XDG_CACHE_HOME": "/c"}
        self.assertEqual(st.folder(env), Path("/c/nativ64/inflated-reads"))
        self.assertEqual(st.folder({**env, st.DIR_VAR: "/big/x"}), Path("/big/x"))
        self.assertIsNone(st.folder({**env, st.DIR_VAR: "rel"}))
        self.assertEqual(st.folder({"HOME": "/home/somebody", "XDG_CACHE_HOME": "rel"}),
                         Path("/home/somebody/.cache/nativ64/inflated-reads"))
        self.assertIsNone(st.default_dir({}))
        for value, on in (("", False), ("0", False), ("off", False), ("1", True), ("on", True), ("/old", True)):
            self.assertEqual(st.is_on({st.VAR: value}), on, value)
        self.assertEqual(st.max_bytes({}), 200 * GIB)
        self.assertEqual(st.max_bytes({st.MAX_VAR: "50"}), 50 * GIB)
        self.assertEqual(st.max_bytes({st.MAX_VAR: "0"}), 0)
        self.assertEqual(st.max_bytes({st.MAX_VAR: "x"}), 200 * GIB, "the runner's default for a bad value")

    def test_usage_and_delete_touch_only_the_stores_files(self):
        store = self.dir / "store"
        store.mkdir()
        (store / "a-1.seg").write_bytes(b"1" * 100)
        (store / "b-1.seg").write_bytes(b"2" * 50)
        (store / "c-1.seg.tmp").write_bytes(b"3" * 7)
        (store / ".lock").write_bytes(b"")
        (store / "other.bin").write_bytes(b"4" * 1000)
        target = self.dir / "elsewhere.seg"
        target.write_bytes(b"keep")
        (store / "link.seg").symlink_to(target)
        u = st.usage(store)
        self.assertEqual((u.segments, u.bytes), (2, 157))
        self.assertEqual(st.delete(store), 157)
        self.assertEqual(sorted(p.name for p in store.iterdir()), ["link.seg", "other.bin"])
        self.assertEqual(target.read_bytes(), b"keep")
        for p in store.iterdir():
            p.unlink()
        st.delete(store)
        self.assertFalse(store.exists(), "an empty folder goes too")

    def test_the_runs_counts_come_from_its_log(self):
        log = ("nativ64: inflate store: /c (0 MiB, cap 200 GiB); reads it lacks are written to it as the game plays\n"
               "nativ64-vkx: inflate store: 12 MiB on disk, hits 3 (1 MiB), misses 40, written 30 (11 MiB), "
               "queued 2 MiB, dropped 1, damaged 0\n"
               "nativ64-vkx: inflate store: 90 MiB on disk, hits 7 (2 MiB), misses 80, written 70 (80 MiB), "
               "queued 0 MiB, dropped 4, damaged 0, writing stopped: the store reached its size cap\n"
               "nativ64: inflate store: this run wrote 75 reads (85 MiB), dropped 4 (queue full)\n")
        c = st.run_counts(log)
        self.assertEqual((c.hits, c.hit_mib, c.written, c.written_mib, c.dropped), (7, 2, 75, 85, 4))
        self.assertEqual(c.note, "writing stopped: the store reached its size cap")
        self.assertIsNone(st.run_counts("nativ64: nothing about the store\n"))

    def test_the_open_files_counts_and_the_file_limit_in_a_log(self):
        log = ("nativ64-vkx: inflate store: 9 MiB on disk, hits 5 (1 MiB), misses 2, written 1 (0 MiB), queued 0 MiB, "
               "dropped 0, damaged 0, open files 64 of 64, reopened 17, reading only\n")
        c = st.run_counts(log)
        self.assertEqual((c.hits, c.open_limit, c.reopened, c.note), (5, 64, 17, "reading only"))
        self.assertFalse(st.file_limit_hit(log))
        self.assertTrue(st.file_limit_hit("nativ64: inflate store: /c: Too many open files (os error 24)\n"))
        self.assertTrue(st.file_limit_hit("open failed: os error 24\n"))
        self.assertFalse(st.file_limit_hit("os error 240\n"))


class Compose(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.c, _ = self.core()
        self.free = self.enterContext(patch("nativ64_launcher.inflate_store.free_bytes", return_value=500 * GIB))

    def var(self):
        return self.c.compose().environ({}).get(st.VAR)

    def test_auto_turns_it_on_for_eight_cores_or_fewer(self):
        for cores, want in ((6, "1"), (8, "1"), (12, None), (16, None)):
            with self.subTest(cores=cores):
                self.c.cpu_cores = lambda cores=cores: cores
                self.assertEqual(self.var(), want)
                t = self.c.texture_store()
                self.assertEqual(t.state, f"{'On' if want else 'Off'} (Auto: {cores} cores)")
                self.assertEqual(t.source, "auto")

    def test_the_players_choice_wins_both_ways(self):
        self.c.cpu_cores = lambda: 8
        self.c.store.set_many({st.VAR: "0"})
        self.assertEqual(self.var(), "0", "an explicit Off reaches the run as 0")
        self.assertEqual((self.c.texture_store().state, self.c.texture_store().source), ("Off", "you"))
        self.c.cpu_cores = lambda: 16
        self.c.store.set_many({st.VAR: "1"})
        self.assertEqual(self.var(), "1")
        self.assertEqual(self.c.texture_store().state, "On")
        self.c.store.set_many({st.VAR: ""}, extra=f"{st.VAR}=1")
        self.assertEqual(self.var(), "1")
        self.assertEqual(self.c.texture_store().source, "extra", "Extra variables win over Auto")

    def test_low_disk_keeps_auto_off(self):
        self.c.cpu_cores = lambda: 6
        self.free.return_value = 12 * GIB
        self.assertIsNone(self.var())
        self.assertEqual(self.c.texture_store().state, "Off (Auto: 6 cores, only 12 GB free)")

    def test_the_folder_and_limit_reach_the_run(self):
        self.c.store.set_many({st.VAR: "1", st.MAX_VAR: "50"})
        self.c.paths.folders = {**self.c.paths.folders, "textures": Path("/big/cache")}  # Maintenance > Folders
        env = self.c.compose().environ({})
        self.assertEqual((env[st.VAR], env[st.DIR_VAR], env[st.MAX_VAR]), ("1", "/big/cache", "50"))
        t = self.c.texture_store()
        self.assertEqual((t.folder, t.max_bytes), (Path("/big/cache"), 50 * GIB))


class Page(TempHome):
    def setUp(self):
        super().setUp()
        from PySide6 import QtWidgets
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.with_xdg()
        self.c, _ = self.core()
        self.c.cpu_cores = lambda: 8
        self.enterContext(patch("nativ64_launcher.inflate_store.free_bytes", return_value=500 * GIB))
        from nativ64_launcher.textures_page import TexturesPage
        self.page = TexturesPage(self.c)
        self.store = Path(os.environ["XDG_CACHE_HOME"]) / "nativ64" / "inflated-reads"

    def question(self, answer):
        from PySide6.QtWidgets import QMessageBox
        return patch.object(QMessageBox, "question", return_value=getattr(QMessageBox.StandardButton, answer))

    def test_the_page_shows_auto_and_the_players_choice(self):
        p = self.page
        self.assertEqual(p.mode.currentText(), "Auto")
        self.assertEqual(p.state.text(), "On (Auto: 8 cores)")
        self.assertIn("0 B in 0 files. Limit 200.0 GiB. 500.0 GiB free", p.info.text())
        self.assertEqual(p.last.text(), "No run with cached textures yet.")
        self.assertFalse(p.delete_btn.isEnabled())
        p.mode.setCurrentIndex(p.mode.findData("0"))
        p.mode.activated.emit(p.mode.currentIndex())
        self.assertEqual(self.c.store.values()[st.VAR], "0")
        self.assertEqual(p.state.text(), "Off")

    def test_the_last_runs_counts(self):
        run = self.c.paths.runs / "nativ64-run-x"
        run.mkdir(parents=True)
        (run / "title.log").write_text("nativ64-vkx: inflate store: 5 MiB on disk, hits 9 (3 MiB), misses 20, "
                                       "written 12 (4 MiB), queued 0 MiB, dropped 2, damaged 0\n")
        self.page.refresh()
        self.assertEqual(self.page.last.text(), "9 reads from the cache (3 MB), 12 written (4 MB), 2 dropped.")

    def test_the_folder_is_shown_and_chosen_in_folders(self):
        p = self.page
        self.assertIn("inflated-reads", p.folder.text())
        self.assertIn("Choose another drive in Maintenance > Folders", p.folder.text())
        self.c.paths.folders = {**self.c.paths.folders, "textures": self.root / "fast-disk"}
        p.refresh()
        self.assertIn("fast-disk (chosen in Maintenance > Folders)", p.folder.text())
        self.assertFalse(hasattr(p, "browse"), "no folder field here")

    def test_the_size_limit(self):
        p = self.page
        p.limit.setEditText("75 GB")
        p._limit_typed()
        self.assertEqual(self.c.store.values()[st.MAX_VAR], "75")
        self.assertIn("Limit 75.0 GiB", p.info.text())
        p.limit.setEditText("lots")
        p._limit_typed()
        self.assertIn("whole number", p.status.text())
        self.assertEqual(self.c.store.values()[st.MAX_VAR], "75")
        p.limit.setCurrentIndex(p.limit.findData("0"))
        p.limit.activated.emit(p.limit.currentIndex())
        self.assertIn("Limit read only", p.info.text())

    def test_the_open_files_setting(self):
        p = self.page
        self.assertEqual(p.open_files.currentText(), "64")
        p.open_files.setEditText("300")
        p._open_files_typed()
        self.assertEqual(self.c.store.values()[st.OPEN_VAR], "300")
        p.open_files.setEditText("4")
        p._open_files_typed()
        self.assertIn("at least 8", p.status.text())
        self.assertEqual(self.c.store.values()[st.OPEN_VAR], "300")
        p.open_files.setCurrentIndex(p.open_files.findData(""))
        p.open_files.activated.emit(p.open_files.currentIndex())
        self.assertEqual(self.c.store.values()[st.OPEN_VAR], "")
        self.assertNotIn(st.OPEN_VAR, self.c.compose().set)
        p.open_files.setCurrentIndex(p.open_files.findData("256"))
        p.open_files.activated.emit(p.open_files.currentIndex())
        self.assertEqual(self.c.compose().set.get(st.OPEN_VAR), "256")

    def test_the_open_file_limit_and_how_to_raise_it(self):
        p = self.page
        p.show_file_limit((1024, 524288))
        self.assertIn("524288 files per program", p.file_limit.text())
        self.assertIn("raises its limit from 1024", p.file_limit.text())
        self.assertNotIn("DefaultLimitNOFILE", p.file_limit.text())
        p.show_file_limit((1024, 4096))
        self.assertIn("That is low", p.file_limit.text())
        self.assertIn("DefaultLimitNOFILE=524288:1048576", p.file_limit.text())
        self.assertIn("prlimit --nofile=524288:1048576", p.file_limit.text())

    def test_the_last_runs_reopens_and_the_play_note(self):
        run = self.c.paths.runs / "nativ64-run-y"
        run.mkdir(parents=True)
        (run / "title.log").write_text(
            "nativ64-vkx: inflate store: 5 MiB on disk, hits 9 (3 MiB), misses 20, written 12 (4 MiB), queued 0 MiB, "
            "dropped 2, damaged 0, open files 3 of 64, reopened 6\n")
        self.page.refresh()
        self.assertIn("6 cache files opened again (up to 64 kept open)", self.page.last.text())
        self.assertEqual(self.c.file_limit_note(), "")
        with open(run / "title.log", "a") as f:
            f.write("nativ64: inflate store: /c: Too many open files (os error 24)\n")
        self.assertIn("open-file limit", self.c.file_limit_note())

    def test_delete_asks_and_refuses_while_a_run_is_up(self):
        self.store.mkdir(parents=True)
        (self.store / "a-1.seg").write_bytes(b"x" * 4096)
        self.page.refresh()
        self.assertTrue(self.page.delete_btn.isEnabled())
        with patch.object(type(self.c), "run_up", return_value=True), self.question("Yes"):
            self.page.delete_btn.click()
        self.assertIn("Wait for the game", self.page.status.text())
        self.assertTrue((self.store / "a-1.seg").exists())
        with self.question("Cancel"):
            self.page.delete_btn.click()
        self.assertTrue((self.store / "a-1.seg").exists())
        with self.question("Yes") as asked:
            self.page.delete_btn.click()
        self.assertIn("4.0 KiB", asked.call_args.args[2])
        self.assertFalse(self.store.exists())
        self.assertFalse(self.page.delete_btn.isEnabled())


class Window(TempHome):
    def test_the_page_is_in_the_navigation(self):
        from PySide6 import QtWidgets

        from nativ64_launcher import gui
        QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.with_xdg()
        c, _ = self.core()
        self.fake_game(installed=True)
        w = gui.MainWindow(c)
        try:
            names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
            self.assertIn("Cached Textures", names)
            w.tabs.setCurrentWidget(w.textures_page)
            self.assertEqual(w.page_title.text(), "Cached Textures")
            # Settings > Developer and the page share the stored value.
            c.store.set_many({st.VAR: "1"})
            w.settings.changed.emit()
            self.assertEqual(w.textures_page.mode.currentText(), "On")
        finally:
            close_window(w)

    def test_closing_under_the_appimage_waits_for_the_game(self):
        from PySide6 import QtWidgets

        from nativ64_launcher import gui
        QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.with_xdg()
        c, _ = self.core()
        self.fake_game(installed=True)
        w = gui.MainWindow(c)
        try:
            w.show()
            with patch.dict(os.environ, {"APPIMAGE": "/x/launcher.AppImage"}), \
                    patch.object(w, "run_up", return_value=True):
                self.assertFalse(w.close())
                self.assertIn("Keep the launcher open", w.state.text())
                self.assertTrue(w.keep_open_asked)
            with patch.dict(os.environ, {"APPIMAGE": "/x/launcher.AppImage"}), \
                    patch.object(w, "run_up", return_value=False):
                self.assertTrue(w.close())
        finally:
            close_window(w)


if __name__ == "__main__":
    unittest.main()
