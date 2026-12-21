"""Maintenance > Folders: the resolver, the run's variables, moving a folder and the page.
Everything stays in the test's temporary home; nothing starts the title."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import TempHome, close_window

from nativ64_launcher import compose
from nativ64_launcher import folders as fo
from nativ64_launcher import history, paths as paths_mod, shader_cache, ziplogs
from nativ64_launcher.core import Core
from nativ64_launcher.settings import load_table

RUN = "/RUN-DIR"


class Base(TempHome):
    def setUp(self):
        super().setUp()
        self.env["XDG_CACHE_HOME"] = str(self.root / "cache")
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": self.env["XDG_CACHE_HOME"]}))

    def reload(self):
        self.paths.folders = fo.custom_folders(self.paths.config)

    def set_folders(self, **values):
        data = {"version": 1, "generation": 1, **{k: str(v) for k, v in values.items()}}
        self.paths.config.mkdir(parents=True, exist_ok=True)
        (self.paths.config / fo.FILE).write_text(json.dumps(data))
        self.reload()

    def composed(self, extra: str = ""):
        table = load_table()
        return compose.compose(self.paths, table, {s.id: s.default for s in table.switches}, extra, RUN)

    def files(self, folder: Path, names: dict[str, bytes]):
        for rel, data in names.items():
            p = folder / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    def tree(self, folder: Path) -> dict[str, bytes]:
        return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


class Resolver(Base):
    def test_no_file_keeps_every_default(self):
        self.assertEqual(self.paths.folders, {})
        self.assertEqual(self.paths.runs, self.paths.state)
        self.assertEqual(self.paths.driver_caches, self.paths.state / "larp-cache")
        self.assertEqual(fo.default_vkx_store(self.env), self.root / "cache/nativ64/vkx-pipelines")
        self.assertEqual(fo.default_vkx_store({"HOME": str(self.home), "XDG_CACHE_HOME": "rel"}),
                         self.home / ".cache/nativ64/vkx-pipelines")

    def test_chosen_folders_are_read_from_folders_json(self):
        runs, drivers, store = (self.root / n for n in ("r", "d", "s"))
        self.set_folders(runs=runs, drivers=drivers, vkx_store=store)
        again = paths_mod.load(self.env, drm=self.root / "drm", pci_ids=self.root / "pci.ids")
        self.assertEqual(again.runs, runs)
        self.assertEqual(again.driver_caches, drivers)
        self.assertEqual(again.folders["vkx_store"], store)

    def test_relative_values_and_newer_versions_are_ignored(self):
        self.paths.config.mkdir(parents=True)
        (self.paths.config / fo.FILE).write_text(json.dumps({"version": 1, "runs": "relative/dir"}))
        self.reload()
        self.assertEqual(self.paths.folders, {})
        (self.paths.config / fo.FILE).write_text(json.dumps({"version": 9, "runs": str(self.root / "r")}))
        self.reload()
        self.assertEqual(self.paths.folders, {})
        s = fo.read(self.paths.config)
        self.assertFalse(s.writable)
        with self.assertRaisesRegex(fo.FoldersError, "newer launcher"):
            fo.write(self.paths.config, s, {"runs": "/x"})
        (self.paths.config / fo.FILE).write_text("{not json")
        self.assertFalse(fo.read(self.paths.config).writable)

    def test_write_is_private_keeps_unknown_keys_and_refuses_a_stale_generation(self):
        self.set_folders()
        data = json.loads((self.paths.config / fo.FILE).read_text())
        data["future"] = {"x": 1}
        (self.paths.config / fo.FILE).write_text(json.dumps(data))
        s = fo.read(self.paths.config)
        out = fo.write(self.paths.config, s, {"runs": str(self.root / "r")}, expect=s.generation)
        self.assertEqual(out.generation, 2)
        written = json.loads((self.paths.config / fo.FILE).read_text())
        self.assertEqual(written["future"], {"x": 1})
        self.assertEqual(os.stat(self.paths.config / fo.FILE).st_mode & 0o777, 0o600)
        with self.assertRaisesRegex(fo.FoldersError, "another launcher"):
            fo.write(self.paths.config, s, {"runs": None}, expect=s.generation)

    def test_typed_paths_are_checked(self):
        for bad in ("", " /x", "/x ", "rel/dir", "/a/../b", "/", "/a\nb"):
            with self.assertRaises(fo.FoldersError, msg=bad):
                fo.check_text(bad)
        self.assertEqual(fo.check_text("~/caches"), Path(os.path.expanduser("~/caches")))
        self.assertEqual(fo.check_text("/a b/ü"), Path("/a b/ü"))


class Environment(Base):
    def test_unset_folders_leave_the_child_environment_byte_identical(self):
        old = self.composed()
        self.set_folders()  # a valid file with no choices
        new = self.composed()
        self.assertEqual(new.environ({"HOME": "/h"}), old.environ({"HOME": "/h"}))
        self.assertEqual(new.unset, old.unset)
        self.assertNotIn("NATIV64_VKX_PIPELINE_CACHE", new.set)
        self.assertEqual(new.set["__GL_SHADER_DISK_CACHE_PATH"],
                         str(self.paths.state / "larp-cache" / "nvidia-glcache"))

    def test_choices_reach_only_the_child_environment(self):
        drivers, store = self.root / "drv", self.root / "store"
        drivers.mkdir()
        store.mkdir()
        self.set_folders(drivers=drivers, vkx_store=store)
        before = dict(os.environ)
        vkx = self.composed()
        self.assertEqual(vkx.errors, [])
        env = vkx.environ({"HOME": "/h"})
        self.assertEqual(env["NATIV64_VKX_PIPELINE_CACHE"], str(store))
        self.assertEqual(env["__GL_SHADER_DISK_CACHE_PATH"], str(drivers / "nvidia-glcache"))
        self.assertEqual(vkx.source["__GL_SHADER_DISK_CACHE_PATH"], "folders")
        self.assertEqual(env["HOME"], "/h")
        for k in ("XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"):
            self.assertNotIn(k, vkx.set)
        self.assertEqual(dict(os.environ), before)

    def test_amd_cards_get_the_mesa_folder(self):
        drivers = self.root / "drv"
        drivers.mkdir()
        self.set_folders(drivers=drivers)
        self.assertEqual(compose.driver_cache(self.paths.state, "amd", drivers)[0],
                         ("MESA_SHADER_CACHE_DIR", str(drivers / "mesa-cache")))

    def test_extra_variables_still_win(self):
        drivers, store = self.root / "drv", self.root / "store"
        drivers.mkdir()
        store.mkdir()
        self.set_folders(drivers=drivers, vkx_store=store)
        got = self.composed("NATIV64_VKX_PIPELINE_CACHE=/elsewhere\n__GL_SHADER_DISK_CACHE_PATH=/gl")
        self.assertEqual(got.set["NATIV64_VKX_PIPELINE_CACHE"], "/elsewhere")
        self.assertEqual(got.set["__GL_SHADER_DISK_CACHE_PATH"], "/gl")

    def test_a_missing_chosen_folder_stops_the_run_instead_of_writing_elsewhere(self):
        self.set_folders(drivers=self.root / "gone", vkx_store=self.root / "gone2")
        got = self.composed()
        self.assertEqual(len(got.errors), 2)
        self.assertIn("Maintenance > Folders", got.errors[0])

    def test_runs_and_zips_use_the_run_logs_folder(self):
        runs = self.root / "runs"
        runs.mkdir()
        self.set_folders(runs=runs)
        d = runs / "nativ64-run-AAAAAA"
        self.files(d, {"title.log": b"x\n", "run.env": b"A=1\n"})
        (self.paths.state).mkdir(parents=True)
        self.files(self.paths.state / "nativ64-run-OLDOLD", {"title.log": b"old\n"})
        self.assertEqual(history.run_dirs(self.paths.runs), [d])
        dest, _ = ziplogs.write(self.paths)
        self.assertEqual(dest, runs / "nativ64-run-AAAAAA-logs.zip")

    def test_a_run_starts_in_the_run_logs_folder(self):
        core, _ = self.core()
        runs = self.root / "runs"
        runs.mkdir()
        self.set_folders(runs=runs)
        core.paths.folders = self.paths.folders
        rec = core.play()
        self.assertEqual(Path(rec.dir).parent, runs)
        self.assertEqual(list(self.paths.state.glob("nativ64-run-*")), [])

    def test_a_missing_run_logs_folder_is_not_created(self):
        from nativ64_launcher.runs import RunError
        core, _ = self.core()
        self.set_folders(runs=self.root / "unplugged")
        core.paths.folders = self.paths.folders
        with self.assertRaisesRegex(Exception, "run logs folder"):
            core.play()
        self.assertFalse((self.root / "unplugged").exists())
        del RunError


class Clearing(Base):
    def test_clearing_follows_the_chosen_driver_folder(self):
        drivers = self.root / "drv"
        self.files(drivers, {"nvidia-glcache/a": b"1" * 100, "mesa-cache/b": b"2" * 100, "keep.txt": b"k"})
        self.set_folders(drivers=drivers)
        store = self.root / "store"
        self.files(store, {"pipelines.bin.idx": b"i", "pipelines.capture": b"c"})
        protected = (self.paths.saves, self.paths.config)
        got = shader_cache.inspect_vkx(self.paths, store, protected)
        names = sorted(n for n, _ in got.entries)
        self.assertEqual(names, ["driver-caches/mesa-cache", "driver-caches/nvidia-glcache",
                                 "vkx-pipelines/pipelines.bin.idx"])
        shader_cache.inspect_vkx(self.paths, store, protected, got)
        self.assertEqual(sorted(os.listdir(drivers)), ["keep.txt"])
        self.assertEqual(sorted(os.listdir(store)), ["pipelines.capture"])


class Moving(Base):
    def store(self) -> Path:
        store = fo.default_vkx_store(self.env)
        self.files(store, {"pipelines.bin.idx": b"i" * 3000, "pipelines.bin.dat": b"d" * 70000,
                           "vk_pipeline_cache.bin": b"v" * 500, "sub/x.bin": b"z"})
        (store / "pipelines.bin.lock").write_bytes(b"")
        (store / "nativ64.lock").write_bytes(b"")
        return store

    def test_copy_and_switch_the_vkx_store(self):
        store = self.store()
        before = self.tree(store)
        dest = self.root / "disk2"
        dest.mkdir()
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        self.assertEqual(p.target, dest)
        self.assertEqual(p.modes, [fo.COPY, fo.EMPTY])
        self.assertEqual(p.count, 4)
        seen = []
        fo.execute(p, fo.COPY, self.paths, progress=lambda d, t: seen.append((d, t)))
        self.reload()
        self.assertEqual(self.paths.folders["vkx_store"], dest)
        copied = self.tree(dest)
        self.assertEqual(copied, {k: v for k, v in before.items() if not k.endswith(".lock")})
        self.assertEqual(self.tree(store), before, "the old copy stays")
        self.assertEqual(seen[-1], (p.size, p.size))
        self.assertFalse([n for n in os.listdir(dest) if n.startswith(fo.STAGE)])
        self.assertEqual(oct(os.stat(dest / "pipelines.bin.dat").st_mode & 0o777), "0o600")
        self.assertEqual(os.stat(dest / "pipelines.bin.dat").st_mtime_ns,
                         os.stat(store / "pipelines.bin.dat").st_mtime_ns)
        old = fo.old_copy(self.paths, "vkx_store")
        self.assertEqual(old[0], store)
        # Removing the old copy deletes exactly what was copied; lock files stay.
        n = fo.remove_old_copy(self.paths, "vkx_store", dest)
        self.assertEqual(n, 4)
        self.assertEqual(sorted(os.listdir(store)), ["nativ64.lock", "pipelines.bin.lock"])
        self.assertIsNone(fo.old_copy(self.paths, "vkx_store"))
        self.assertEqual(self.tree(dest), copied)
        vkx = self.composed()
        self.assertEqual(vkx.set["NATIV64_VKX_PIPELINE_CACHE"], str(dest))

    def test_a_folder_with_other_files_gets_a_dedicated_child(self):
        self.store()
        dest = self.root / "disk2"
        self.files(dest, {"photos/a.jpg": b"j"})
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        self.assertEqual(p.target, dest / "vkx-pipelines")
        fo.execute(p, fo.COPY, self.paths)
        self.assertTrue((dest / "vkx-pipelines" / "pipelines.bin.idx").is_file())
        self.assertEqual(self.tree(dest / "photos"), {"a.jpg": b"j"})

    def test_a_folder_that_already_holds_a_store_is_used_as_it_is(self):
        self.store()
        dest = self.root / "disk2"
        self.files(dest, {"pipelines.bin.idx": b"other"})
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        self.assertEqual(p.modes, [fo.EXISTING])
        fo.execute(p, fo.EXISTING, self.paths)
        self.assertEqual(self.tree(dest), {"pipelines.bin.idx": b"other"})
        self.reload()
        self.assertEqual(self.paths.folders["vkx_store"], dest)

    def test_start_empty_moves_nothing(self):
        store = self.store()
        dest = self.root / "fresh"
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        fo.execute(p, fo.EMPTY, self.paths)
        self.assertEqual(os.listdir(dest), [])
        self.assertTrue((store / "pipelines.bin.idx").exists())

    def test_cancel_leaves_the_old_folder_in_use_and_no_partial_copy(self):
        self.store()
        dest = self.root / "disk2"
        dest.mkdir()
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        calls = [0]

        def poll():
            calls[0] += 1
            if calls[0] > 3:
                raise fo.Cancelled("cancelled")
        with self.assertRaises(fo.Cancelled):
            fo.execute(p, fo.COPY, self.paths, poll=poll)
        self.assertEqual(os.listdir(dest), [])
        self.reload()
        self.assertEqual(self.paths.folders, {})
        self.assertFalse((self.paths.config / fo.FILE).exists())

    def test_a_copy_that_does_not_read_back_is_not_switched(self):
        self.store()
        dest = self.root / "new"  # made by the move, removed again on failure
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        with patch.object(fo, "_hash", return_value="0" * 64):
            with self.assertRaisesRegex(fo.FoldersError, "does not match"):
                fo.execute(p, fo.COPY, self.paths)
        self.assertFalse(dest.exists())
        self.reload()
        self.assertEqual(self.paths.folders, {})

    def test_a_failure_halfway_through_publishing_removes_what_was_put_in_place(self):
        self.store()
        dest = self.root / "disk2"
        dest.mkdir()
        p = fo.plan("vkx_store", dest, self.paths, self.env)
        real = fo._rename_noreplace
        count = [0]

        def flaky(a, b):
            count[0] += 1
            if count[0] == 3:
                raise OSError(28, "No space left on device")
            real(a, b)
        with patch.object(fo, "_rename_noreplace", flaky):
            with self.assertRaises(OSError):
                fo.execute(p, fo.COPY, self.paths)
        self.assertEqual(os.listdir(dest), [])
        self.reload()
        self.assertEqual(self.paths.folders, {})

    def test_a_source_that_changed_since_the_review_is_refused(self):
        store = self.store()
        p = fo.plan("vkx_store", self.root / "new", self.paths, self.env)
        (store / "samplers.bin").write_bytes(b"s")
        with self.assertRaisesRegex(fo.FoldersError, "changed since the review"):
            fo.execute(p, fo.COPY, self.paths)
        self.assertFalse((self.root / "new").exists())

    def test_a_held_runner_lock_blocks_the_move(self):
        import fcntl
        store = self.store()
        p = fo.plan("vkx_store", self.root / "new", self.paths, self.env)
        with open(store / "pipelines.bin.lock", "rb") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            with self.assertRaisesRegex(fo.FoldersError, "using that folder"):
                fo.execute(p, fo.COPY, self.paths)
        with shader_cache.launch_lock(self.paths.state):
            with self.assertRaisesRegex(fo.FoldersError, "Another launcher"):
                fo.execute(p, fo.COPY, self.paths)

    def test_unsafe_destinations_are_refused(self):
        self.store()
        game = self.fake_game()
        self.paths.saves.mkdir(parents=True)
        cases = [game / "x", self.paths.saves, self.paths.config / "x", self.paths.state,
                 fo.default_vkx_store(self.env) / "inner", self.root / "missing-parent" / "x"]
        link = self.root / "link"
        link.symlink_to(self.root)
        cases.append(link)
        for bad in cases:
            with self.assertRaises(fo.FoldersError, msg=str(bad)):
                fo.plan("vkx_store", bad, self.paths, self.env)
        # The home folder holds other files, so the store gets a child of its own there.
        self.assertEqual(fo.plan("vkx_store", self.home, self.paths, self.env).target, self.home / "vkx-pipelines")
        runs = self.root / "runs"
        runs.mkdir()
        self.set_folders(runs=runs)
        with self.assertRaisesRegex(fo.FoldersError, "run logs"):
            fo.plan("vkx_store", runs / "store", self.paths, self.env)

    def test_driver_caches_move_as_their_two_vendor_folders(self):
        cache = self.paths.state / "larp-cache"
        self.files(cache, {"nvidia-glcache/GLCache/a": b"n" * 10, "mesa-cache/b": b"m",
                           "shaders/s": b"s", "prepare-stamp.txt": b"t"})
        dest = self.root / "drv"
        p = fo.plan("drivers", dest, self.paths, self.env)
        self.assertEqual([e.name for e in p.entries], ["mesa-cache", "nvidia-glcache"])
        fo.execute(p, fo.COPY, self.paths)
        self.reload()
        self.assertEqual(self.paths.driver_caches, dest)
        self.assertEqual(sorted(os.listdir(dest)), ["mesa-cache", "nvidia-glcache"])
        self.assertTrue((cache / "shaders/s").exists())
        fo.remove_old_copy(self.paths, "drivers", dest)
        self.assertEqual(sorted(os.listdir(cache)), ["prepare-stamp.txt", "shaders"])

    def test_run_logs_move_and_come_back_merging_by_name(self):
        state = self.paths.state
        self.files(state, {"nativ64-run-AAAAAA/title.log": b"a", "nativ64-run-AAAAAA/frames/f.png": b"p",
                           "nativ64-run-BBBBBB/title.log": b"b", "nativ64-run-AAAAAA-logs.zip": b"z",
                           "larp-cache/x": b"x", "launcher/current-run.json": b"{}"})
        dest = self.root / "runs"
        p = fo.plan("runs", dest, self.paths, self.env, running=str(state / "nativ64-run-BBBBBB"))
        self.assertEqual([e.name for e in p.entries], ["nativ64-run-AAAAAA", "nativ64-run-AAAAAA-logs.zip"])
        fo.execute(p, fo.COPY, self.paths, running=str(state / "nativ64-run-BBBBBB"))
        self.reload()
        self.assertEqual(self.paths.runs, dest)
        self.files(dest, {"nativ64-run-CCCCCC/title.log": b"c"})
        back = fo.plan("runs", None, self.paths, self.env)
        self.assertTrue(back.to_default)
        self.assertEqual(back.present, ["nativ64-run-AAAAAA", "nativ64-run-AAAAAA-logs.zip"])
        self.assertEqual(back.count, 1)
        fo.execute(back, fo.COPY, self.paths)
        self.reload()
        self.assertEqual(self.paths.runs, state)
        self.assertEqual((state / "nativ64-run-CCCCCC/title.log").read_bytes(), b"c")
        self.assertEqual((state / "nativ64-run-AAAAAA/title.log").read_bytes(), b"a")
        self.assertNotIn("runs", json.loads((self.paths.config / fo.FILE).read_text()))

    def test_links_inside_a_folder_stop_the_copy(self):
        store = self.store()
        (store / "evil").symlink_to("/etc/passwd")
        with self.assertRaisesRegex(fo.FoldersError, "link"):
            fo.plan("vkx_store", self.root / "new", self.paths, self.env)


class Textures(Base):
    def test_cached_textures_move_like_the_other_caches(self):
        from nativ64_launcher import inflate_store as st
        store = fo.default_folder("textures", self.paths, self.env)
        self.assertEqual(store, Path(self.env["XDG_CACHE_HOME"]) / "nativ64" / "inflated-reads")
        self.files(store, {"a-1-2-0.seg": b"s" * 5000, "b-1-2-0.seg": b"t" * 300, "c-1-2-0.seg.tmp": b"u"})
        (store / ".lock").write_bytes(b"")
        self.assertTrue(fo.looks_like("textures", store))
        self.assertEqual(fo.unit_names("textures", store), ["a-1-2-0.seg", "b-1-2-0.seg"],
                         "an unfinished segment and the lock stay behind")
        dest = self.root / "disk2"
        dest.mkdir()
        p = fo.plan("textures", dest, self.paths, self.env)
        self.assertEqual((p.target, p.count), (dest, 2))
        fo.execute(p, fo.COPY, self.paths)
        self.reload()
        self.assertEqual(self.paths.folders["textures"], dest)
        self.assertEqual(sorted(os.listdir(dest)), ["a-1-2-0.seg", "b-1-2-0.seg"])
        env = compose.compose(self.paths, load_table(), {"card": "nvidia"}, "", RUN).environ({})
        self.assertEqual(env[st.DIR_VAR], str(dest), "the run gets the chosen folder")


class Page(Base):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_the_page_shows_defaults_then_a_moved_folder(self):
        from nativ64_launcher.folders_page import FoldersPage
        self.paths.state.mkdir(parents=True)
        self.files(self.paths.state, {"nativ64-run-AAAAAA/title.log": b"a"})
        core = Core(self.paths)
        page = FoldersPage(core, run_up=lambda: False)
        self.addCleanup(close_window, page)
        self.assertEqual(page.rows["runs"]["source"].text(), "Default")
        self.assertTrue(page.rows["runs"]["choose"].isEnabled())
        self.assertFalse(page.rows["runs"]["reset"].isEnabled())
        self.assertTrue(page.rows["runs"]["old"].isHidden())
        dest = self.root / "runs"
        p = fo.plan("runs", dest, self.paths, dict(os.environ))
        page.apply(p, fo.COPY, wait=True)
        self.app.processEvents()
        self.assertEqual(page.rows["runs"]["source"].text(), "Custom")
        self.assertEqual(core.paths.runs, dest)
        self.assertTrue(page.rows["runs"]["reset"].isEnabled())
        self.assertFalse(page.rows["runs"]["old"].isHidden())
        self.assertIn("old copy", page.status.text())
        page.remove_old("runs", confirm=False, wait=True)
        self.app.processEvents()
        self.assertFalse((self.paths.state / "nativ64-run-AAAAAA").exists())
        self.assertTrue((dest / "nativ64-run-AAAAAA/title.log").is_file())

    def test_the_review_offers_the_plan_s_choices_with_copy_first(self):
        from nativ64_launcher.folders_page import ReviewDialog
        self.files(self.paths.state, {"nativ64-run-AAAAAA/title.log": b"a"})
        p = fo.plan("runs", self.root / "runs", self.paths, dict(os.environ))
        d = ReviewDialog(p)
        self.addCleanup(close_window, d)
        self.assertEqual(list(d.choices), [fo.COPY, fo.EMPTY])
        self.assertEqual(d.mode(), fo.COPY)
        self.assertTrue(d.apply_btn.isEnabled())

    def test_a_running_game_disables_changes(self):
        from nativ64_launcher.folders_page import FoldersPage
        page = FoldersPage(Core(self.paths), run_up=lambda: True)
        self.addCleanup(close_window, page)
        self.assertFalse(page.rows["vkx_store"]["choose"].isEnabled())
        self.assertIn("Close the game", page.status.text())


if __name__ == "__main__":
    unittest.main()
