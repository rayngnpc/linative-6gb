"""Prepare: the line forms, the stamp, the CLI and the window, with a fake prepare program.

The fake prints the lines `nativ64-run --prepare` documents and does no work; nothing here
starts the real program or the title.
"""

import fcntl
import io
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import close_window, TempHome, fake_name, wait_for  # noqa: E402

from nativ64_launcher import cli, procs  # noqa: E402
from nativ64_launcher import prepare as prep  # noqa: E402
from nativ64_launcher.core import Core  # noqa: E402
from nativ64_launcher.prepare import Preparer  # noqa: E402
from nativ64_launcher.runs import RunError  # noqa: E402

# FAKE_PREPARE: done (default) | hold (progress until SIGTERM) | fail
FAKE_PREPARE = r'''#!{python}
import os, signal, sys, time
mode = os.environ.get("FAKE_PREPARE", "done")
args = sys.argv[1:]
assert args == ["--prepare"], args
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
def say(t):
    print("prepare: " + t, flush=True)
def end(word, done, why=""):
    say(f"end {{word}} base=vkx seconds=2 pipelines_made={{done}} pipelines_there=0 pipelines_failed=1 "
        f"pipelines_refused=3 pipelines_guessed=0 stages=40 captured_descriptions=0" + (f" why={{why}}" if why else ""))
say("begin base=vkx threads=2")
say("host Fake GPU")
say("step pipelines total=20")
print("err: a library line on standard error", file=sys.stderr, flush=True)
print("1f:info:a_driver_init: a library's info line", file=sys.stderr, flush=True)
say("failed pipeline 6b82bc7d22016cb5 LDS over the host's 8192")
if mode == "fail":
    end("failed", 0, "no host device")
    sys.exit(3)
done = 0
while True:
    if stop:
        say("stopping asked to stop")
        end("stopped", done, "asked to stop")
        sys.exit(4)
    if done < 20:
        done += 5
        say(f"pipelines {{done}}/20 made={{done - 1}} failed=1 refused=0 compiled={{done}} there=0")
    elif mode != "hold":
        break
    time.sleep(0.05)
stamp = os.environ.get("FAKE_STAMP")
if stamp:
    b = os.environ["FAKE_BINARY"]
    st = os.stat(b)
    os.makedirs(os.path.dirname(stamp), exist_ok=True)
    with open(os.path.join(os.path.dirname(stamp), "vk_pipeline_cache.bin"), "wb") as f:
        f.write(b"\0" * 64)
    with open(stamp, "w") as f:
        f.write(f"base=vkx\nbinary={{b}}\nbinary_size={{st.st_size}}\nbinary_mtime={{int(st.st_mtime)}}\n"
                f"host=Fake {{os.environ.get('NATIV64_GPU', '')}}\nend=done\nfinished={{int(time.time())}}\nseconds=2\npipelines_made=19\n"
                f"pipelines_there=0\npipelines_failed=1\npipelines_refused=3\n")
end("done", 19)
'''


class PrepareHome(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.c, self.name = self.core()
        # A repository of its own, so that the runner is a file of the test's.
        repo = self.root / "repo"
        self.paths.repo = repo
        self.binary = self.paths.runner_binary
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"#!/bin/sh\n# a play binary\nexit 0\n")
        self.binary.chmod(0o755)
        pname = "fkp-" + fake_name()[6:]
        script = self.root / pname
        script.write_text(FAKE_PREPARE.format(python=sys.executable), encoding="utf-8")
        script.chmod(0o755)
        self.preparer = Preparer(self.paths, command=[str(script)], process_name=pname)
        self.c = Core(self.paths, runner=self.c.runner, preparer=self.preparer)
        self.mode("done")

    def mode(self, mode: str) -> None:
        self.c.store.set_many({}, extra=f"FAKE_PREPARE={mode} FAKE_STAMP={self.preparer.stamp} "
                                         f"FAKE_BINARY={self.binary}")

    def tearDown(self):
        self.preparer.stop(kill=True)
        wait_for(lambda: not self.preparer.running())
        for p in self.preparer._children:
            if p.poll() is None:
                p.kill()
            p.wait()
        super().tearDown()

    def run_cli(self, *argv):
        out = io.StringIO()
        code = cli.main(list(argv), core=self.c, out=out)
        return code, out.getvalue()


class Lines(unittest.TestCase):
    def test_progress_and_end_lines_are_read(self):
        p = prep.Progress()
        p.feed("prepare: begin base=vkx threads=16")
        self.assertEqual(p.status(), "Starting…")
        p.feed("prepare: step pipelines total=25000")
        self.assertEqual((p.step, p.total, p.done), ("pipelines", 25000, 0))
        p.feed("prepare: pipelines 1200/25000 made=1190 failed=5 refused=5 compiled=1100 there=30")
        self.assertEqual(p.status(), "Shaders: 1200 of 25000 (1190 built, 5 failed)")
        self.assertAlmostEqual(p.fraction(), 1200 / 25000)
        p.feed("prepare: failed pipeline 6b82bc7d22016cb5 LDS")
        p.feed("prepare: end stopped base=vkx seconds=12 pipelines_made=4 pipelines_there=5 pipelines_failed=6 "
               "pipelines_refused=7 why=a play run started")
        p.feed("exit 4")
        self.assertEqual((p.end, p.exit, p.failures), ("stopped", 4, 1))
        self.assertEqual(p.status(), "Prepare stopped in 12 s. Shaders: 4 built, 6 failed, 7 without a translation. "
                                     "(a play run started)")
        self.assertTrue(prep.has_shader_failures(p.summary))
        self.assertFalse(prep.has_shader_failures({"pipelines_failed": "0"}))
        r = prep.Progress()
        r.feed("prepare: refused a play run is up (pid 7): prepare once it has ended")
        self.assertEqual(r.status(), "Not started: a play run is up (pid 7): prepare once it has ended")
        # Issue 35: an RTX 3060 on a driver without VK_EXT_descriptor_heap; vkx says so in a line of its own.
        d = prep.Progress()
        for line in ("E +0000.000179 f-      ld-linux-x86-64/7128       gpu.init_failed        type=missing_extension "
                     "ext=VK_EXT_descriptor_heap gpu=NVIDIA GeForce RTX 3060 hint=update_the_graphics_driver",
                     "vkx: the graphics driver cannot run vkx: NVIDIA 580.95.05 does not have VK_EXT_descriptor_heap, "
                     "which vkx needs. NVIDIA drivers from the 595 series have it (595.45.04 and 620 are known to work).",
                     "prepare: refused vkx device: the Vulkan device did not start", "exit 5"):
            d.feed(line)
        self.assertEqual(d.status(), "Not started: the graphics driver can't run vkx. NVIDIA 580.95.05 does not have "
                                     "VK_EXT_descriptor_heap, which vkx needs. NVIDIA drivers from the 595 series have "
                                     "it (595.45.04 and 620 are known to work).")

    def test_prepares_are_never_titles(self):
        run = ["/x/release/nativ64-run", "--timeout", "0", "--data", "/g", "/g/t.exe"]
        self.assertFalse(procs.is_prepare_any(run))
        self.assertTrue(procs.is_prepare(["/x/nativ64-run", "--prepare", "--pipelines", "used"]))
        self.assertTrue(procs.is_prepare_any(["/x/nativ64-run", "--prepare-child", "shaders"]))
        self.assertFalse(procs.is_prepare(["/x/nativ64-run", "--prepare-child", "shaders"]))
        self.assertEqual(procs.args_of(["/usr/bin/python3.14", "/t/fkp", "--prepare"]), ["/t/fkp", "--prepare"])
        # The AppImage starts the runner through its bundled loader (issue 37).
        loaded = ["/tmp/.mount_x/rt/lib/ld-linux-x86-64.so.2", "--library-path", "/tmp/.mount_x/rt/lib",
                  "--argv0", "/tmp/.mount_x/bin/nativ64-run", "/tmp/.mount_x/bin/nativ64-run.bin", "--prepare"]
        self.assertEqual(procs.args_of(loaded), ["/tmp/.mount_x/bin/nativ64-run.bin", "--prepare"])
        self.assertTrue(procs.is_prepare(procs.args_of(loaded)))
        self.assertFalse(procs.is_prepare_any(procs.args_of(loaded[:5] + [loaded[5], "--timeout", "0"])))

    def test_a_runner_started_through_the_loader_is_found_by_name(self):
        import shutil, subprocess, time
        loader = next((p for p in ("/usr/lib/ld-linux-x86-64.so.2", "/lib64/ld-linux-x86-64.so.2")
                       if os.path.exists(p)), None)
        sleep = shutil.which("sleep")
        if not loader or not sleep:
            self.skipTest("no x86-64 loader")
        child = subprocess.Popen([loader, "--argv0", "/x/sleep", sleep, "30"])
        try:
            deadline = time.monotonic() + 5
            while procs.read(child.pid) is None or procs.read(child.pid).comm != "ld-linux-x86-64":
                if time.monotonic() > deadline:
                    self.skipTest("the loader kept its program's name")
                time.sleep(0.02)
            self.assertIn(child.pid, [p.pid for p in procs.named("sleep")])
            self.assertNotIn(child.pid, [p.pid for p in procs.named("other")])
        finally:
            child.kill()
            child.wait()


class Stamp(TempHome):
    def test_shader_readiness_distinguishes_why_prepare_is_needed(self):
        binary = self.root / "runner"
        self.assertEqual(prep.shader_state(binary, {}), "missing-binary")
        binary.touch()
        self.assertEqual(prep.shader_state(binary, {}), "never")
        stamp = dict(binary=str(binary), binary_size="0", binary_mtime=str(int(binary.stat().st_mtime)))
        self.assertEqual(prep.shader_state(binary, stamp), "ready")
        self.assertEqual(prep.shader_state(binary, dict(stamp, binary_size="1")), "earlier-build")
        self.assertEqual(prep.shader_state(binary, dict(stamp, host="AMD"), "NVIDIA"), "other-card")

    def test_a_store_set_aside_for_the_selected_card_is_not_another_card(self):
        def store(name, vendor, device, records=1):
            head = prep.STORE_MAGIC + (3).to_bytes(4, "little") + vendor.to_bytes(4, "little") \
                + device.to_bytes(4, "little")
            (folder / name).write_bytes(head.ljust(64, b"\0") + b"\1" * 48 * records)
        folder = self.root / "vkx-pipelines"
        folder.mkdir()
        binary = self.root / "runner"
        binary.touch()
        (folder / "prepare-stamp.txt").write_text(
            f"binary={binary}\nbinary_size=0\nbinary_mtime={int(binary.stat().st_mtime)}\n"
            "host=AMD Radeon RX 9070 XT (RADV GFX1201)\nend=done\nstore=binary\n")
        store("pipelines.bin.idx", 0x1002, 0x7550)
        (folder / "pipelines.bin.dat").write_bytes(b"\0" * 64)
        store("pipelines.bin.idx.0123456789abcdef", 0x10de, 0x2b85)
        store("pipelines.bin.idx.fedcba9876543210", 0x10de, 0x2d04, records=0)  # a header only: nothing kept
        self.assertEqual(prep.store_cards(folder), {(0x1002, 0x7550), (0x10de, 0x2b85)})
        p = Preparer(self.paths)
        p.vkx_cache = lambda: folder
        p.card = lambda: "GeForce RTX 5090"
        p.card_ids = lambda: (0x10de, 0x2b85)
        self.assertEqual(p.readiness(binary), "ready")
        p.card_ids = lambda: (0x10de, 0x2d04)  # another GeForce: its store holds nothing
        self.assertEqual(p.readiness(binary), "other-card")
        p.card_ids = lambda: None
        self.assertEqual(p.readiness(binary), "other-card")

    def test_the_translator_decides_when_both_name_one(self):
        binary = self.root / "runner"
        binary.touch()
        stamp = dict(binary=str(binary), binary_size="0", binary_mtime=str(int(binary.stat().st_mtime)),
                     translator="xlat-86-cb6658f947461038")
        rebuilt = dict(stamp, binary_size="1")
        self.assertEqual(prep.shader_state(binary, stamp, translator="xlat-86-cb6658f947461038"), "ready")
        self.assertEqual(prep.shader_state(binary, rebuilt, translator="xlat-86-cb6658f947461038"), "ready",
                         "a rebuild with the same translator keeps the store warm")
        self.assertEqual(prep.shader_state(binary, stamp, translator="xlat-86-ee226a9f69cd7aae"), "other-translator")
        self.assertTrue(prep.unprepared(binary, stamp, translator="xlat-86-ee226a9f69cd7aae"))
        self.assertEqual(prep.shader_state(binary, dict(stamp, host="AMD"), "NVIDIA",
                                           translator="xlat-86-cb6658f947461038"), "other-card", "the card first")
        no_field = {k: v for k, v in rebuilt.items() if k != "translator"}
        self.assertEqual(prep.shader_state(binary, no_field, translator="xlat-86-cb6658f947461038"), "earlier-build",
                         "a stamp from before the field: the build decides")
        self.assertEqual(prep.shader_state(binary, rebuilt, translator=None), "earlier-build",
                         "a runner that cannot say: the build decides")
        self.assertEqual(prep.shader_state(binary, stamp, translator=None), "ready")

    def test_the_runner_is_asked_once_per_build(self):
        calls = self.root / "calls"
        binary = self.root / "nativ64-run"

        def runner(body: str) -> None:
            binary.write_text(f"#!/bin/sh\necho \"$@\" >> '{calls}'\n{body}\n")
            binary.chmod(0o755)
            st = binary.stat()
            os.utime(binary, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # a new build

        runner('echo xlat-86-cb6658f947461038')
        self.assertEqual(prep.runner_translator(binary), "xlat-86-cb6658f947461038")
        self.assertEqual(prep.runner_translator(binary), "xlat-86-cb6658f947461038")
        self.assertEqual(calls.read_text().splitlines(), ["--check --translator-fingerprint"], "asked once")
        runner('echo "usage: nativ64-run" >&2; exit 64')
        self.assertIsNone(prep.runner_translator(binary), "an older runner does not know the question")
        runner('echo "engines: vkx"')
        self.assertIsNone(prep.runner_translator(binary), "an answer that is no fingerprint")
        runner('sleep 5')
        self.assertIsNone(prep.runner_translator(binary, timeout=0.2), "no answer in time")
        self.assertIsNone(prep.runner_translator(self.root / "missing"))
        self.assertEqual(len(calls.read_text().splitlines()), 4)
        # With code patch records the digest has their table's 16 hex digits after it.
        runner('echo xlat-86-cb6658f947461038a1b2c3d4e5f60718')
        self.assertEqual(prep.runner_translator(binary), "xlat-86-cb6658f947461038a1b2c3d4e5f60718")

    def test_an_appimage_runner_is_the_same_in_every_mount(self):
        """The AppImage mounts at a new /tmp/.mount_* folder each start; a stamp of the same
        runner in an earlier mount still counts, a runner elsewhere does not."""
        same = prep.same_binary
        now = Path("/tmp/.mount_nativ6Ab12Cd/app/nativ64/target/larp/release/nativ64-run")
        before = "/tmp/.mount_nativ6Zz99Yy/app/nativ64/target/larp/release/nativ64-run"
        self.assertTrue(same(str(now), now, ""))
        self.assertTrue(same(before, now, "/tmp/.mount_nativ6Ab12Cd"))
        self.assertFalse(same(before, now, ""), "not in an AppImage: the path must match")
        self.assertFalse(same("/opt/release/app/nativ64/target/larp/release/nativ64-run", now,
                              "/tmp/.mount_nativ6Ab12Cd"), "the same tail outside a mount")
        self.assertFalse(same(before.replace("/larp/", "/larp-diag/"), now, "/tmp/.mount_nativ6Ab12Cd"))
        self.assertFalse(same(None, now, "/tmp/.mount_nativ6Ab12Cd"))
        self.assertFalse(same(before, Path("/elsewhere/nativ64-run"), "/tmp/.mount_nativ6Ab12Cd"))

    def test_the_hint_follows_the_binary(self):
        b = self.root / "nativ64-run"
        self.assertFalse(prep.unprepared(b, {}), "no binary: nothing to prepare")
        b.write_bytes(b"one")
        self.assertTrue(prep.unprepared(b, {}))
        st = b.stat()
        stamp = {"binary": str(b), "binary_size": str(st.st_size), "binary_mtime": str(int(st.st_mtime))}
        self.assertFalse(prep.unprepared(b, stamp))
        os.utime(b, (st.st_atime, st.st_mtime + 60))
        self.assertTrue(prep.unprepared(b, stamp), "rebuilt after the prepare")
        self.assertTrue(prep.unprepared(b, {**stamp, "binary": "/elsewhere/nativ64-run"}))
        path = self.root / "prepare-stamp.txt"
        path.write_text("# a comment\nbinary=/b\nkey=00ff\n")
        self.assertEqual(prep.read_stamp(path), {"binary": "/b", "key": "00ff"})
        self.assertEqual(prep.read_stamp(self.root / "none.txt"), {})


class Cli(PrepareHome):
    def test_prepare_shows_its_progress_and_returns_its_code(self):
        code, out = self.run_cli("--prepare")
        self.assertEqual(code, 0, out)
        self.assertIn("prepare: begin base=vkx threads=2", out)
        self.assertIn("prepare: pipelines 20/20 made=19 failed=1", out)
        self.assertIn("prepare: end done", out)
        self.assertIn("err: a library line", out)
        self.assertFalse(self.preparer.unprepared(), "the stamp names this binary")
        self.mode("fail")
        code, out = self.run_cli("--prepare")
        self.assertEqual(code, 3, out)
        self.assertIn("why=no host device", out)

    def test_stop_stops_a_prepare_and_play_waits_for_it(self):
        self.mode("hold")
        self.c.prepare()
        self.assertTrue(wait_for(lambda: self.preparer.procs()))
        self.assertTrue(wait_for(lambda: "pipelines 20/20" in self.preparer.log.read_text()))
        self.assertEqual(self.c.runner.title_up(), [], "a prepare is not a title")
        code, out = self.run_cli("--play")
        self.assertEqual(code, 1)
        self.assertIn("a prepare is running", out)
        with self.assertRaises(RunError):
            self.c.play()
        with self.assertRaises(prep.PrepareError):
            self.c.prepare()
        code, out = self.run_cli("--stop")
        self.assertEqual(code, 0, out)
        self.assertIn("SIGTERM sent to the prepare", out)
        self.assertTrue(wait_for(lambda: self.preparer.progress().exit == 4))
        self.assertEqual(self.preparer.progress().end, "stopped")
        self.assertTrue(wait_for(lambda: not self.preparer.running()))

    def test_a_prepare_started_elsewhere_holds_play_and_is_not_signalled(self):
        import subprocess
        env = dict(os.environ, FAKE_PREPARE="hold")
        other = subprocess.Popen([*self.preparer.command, "--prepare"], env=env, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(wait_for(lambda: self.preparer.procs()))
            self.assertTrue(self.preparer.running())
            self.assertFalse(self.preparer.ours())
            code, out = self.run_cli("--stop")
            self.assertEqual(code, 1)
            self.assertIn("not started by the launcher", out)
            self.assertIsNone(other.poll(), "not signalled")
            with self.assertRaises(RunError):
                self.c.play()
        finally:
            other.kill()
            other.wait()

    def test_no_prepare_while_a_run_is_up(self):
        self.c.store.set_many({}, extra="FAKE_MODE=hold")
        rec = self.c.play()
        self.assertTrue(wait_for(lambda: self.c.runner.titles_of(rec)))
        code, out = self.run_cli("--prepare")
        self.assertEqual(code, 1)
        self.assertIn("a run is up", out)
        self.c.runner.stop(rec, kill=True)
        wait_for(lambda: not self.c.runner.running(rec))


class Rebuild(PrepareHome):
    """What a rebuild deletes under vkx is test_engines' (clearing under vkx); here: when it may start."""

    def test_refuses_game_prepare_and_locked_store_after_preview(self):
        store = self.preparer.stamp.parent
        store.mkdir(parents=True)
        marker = self.preparer.stamp
        marker.write_text("keep")
        plan = self.c.cache_inventory()
        for target, method in ((self.c, "run_up"), (self.preparer, "running")):
            with patch.object(target, method, return_value=True), self.assertRaisesRegex(prep.PrepareError, "finish"):
                self.c.prepare(clear=plan)
        with (store / "pipelines.bin.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(prep.PrepareError, "using the shader cache"):
                self.c.prepare(clear=plan)
        self.assertEqual(marker.read_text(), "keep")
        self.assertFalse(self.preparer.log.exists())

    def test_launcher_cannot_start_play_while_rebuild_owns_start_lock(self):
        from nativ64_launcher.shader_cache import launch_lock
        with launch_lock(self.paths.state):
            with self.assertRaisesRegex(RunError, "rebuilding shaders"):
                self.c.play()
            with self.assertRaisesRegex(prep.PrepareError, "rebuilding shaders"):
                self.c.prepare()

    def test_refuses_a_link_and_new_entries_after_preview(self):
        store = self.preparer.stamp.parent
        store.mkdir(parents=True)
        (store / "vk_pipeline_cache.bin").symlink_to(self.root)
        with self.assertRaisesRegex(prep.PrepareError, "file type"):
            self.c.cache_inventory()
        (store / "vk_pipeline_cache.bin").unlink()
        plan = self.c.cache_inventory()
        self.preparer.stamp.touch()
        with self.assertRaisesRegex(prep.PrepareError, "changed"):
            self.c.prepare(clear=plan)


class Window(PrepareHome):
    def setUp(self):
        super().setUp()
        from PySide6 import QtWidgets

        from nativ64_launcher import gui
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.fake_game(installed=True)
        self.w = gui.MainWindow(self.c)

    def tearDown(self):
        rec = self.c.runner.current()
        if rec and self.c.runner.running(rec):
            self.c.runner.stop(rec, kill=True)
            wait_for(lambda: not self.c.runner.running(rec))
        close_window(self.w)
        super().tearDown()

    def pump(self, pred=lambda: False, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if pred():
                return True
            time.sleep(0.02)
        self.app.processEvents()
        return pred()

    def ticked(self, pred):
        return self.pump(lambda: (self.w.tick() or True) and pred())

    def test_last_prepare_without_stamp(self):
        self.assertFalse(self.preparer.stamp.exists())
        self.assertEqual(self.w.prepare_page.last.text(), "never")

    def test_shader_details_warn_only_for_failures(self):
        page, play = self.w.prepare_page, self.w.run_page
        self.preparer.stamp.parent.mkdir(parents=True, exist_ok=True)
        self.preparer.log.parent.mkdir(parents=True, exist_ok=True)
        for failed in (1, 0):
            with self.subTest(failed=failed):
                self.preparer.stamp.write_text(f"base=vkx\nfinished=1\npipelines_refused=232\npipelines_failed={failed}\n")
                page.show_stamp()
                play.show_shaders("ready", True, None, page.stamp)
                self.preparer.log.write_text(f"prepare: end done base=vkx pipelines_refused=232 pipelines_failed={failed}\n")
                page.follow()
                for label in (page.last, page.status):
                    self.assertIn(f"{failed} failed, 232 without a translation", label.text())
                    self.assertEqual(bool(label.styleSheet()), bool(failed))
                self.assertIn(f"{failed} failed.", play.shaders.text())
                self.assertEqual(play.badges["Shaders"].text(), "check" if failed else "ok")
                self.assertIn("without a translation", play.shader_details.toolTip())

    def test_last_prepare_without_valid_finish_time(self):
        self.preparer.stamp.parent.mkdir(parents=True, exist_ok=True)
        for entry in ("finished=0", "binary=/fixture", "finished=unknown", "finished=1e999"):
            with self.subTest(entry=entry):
                self.preparer.stamp.write_text(entry + "\n")
                self.w.prepare_page.show_stamp()
                self.assertEqual(self.w.prepare_page.last.text(), "never")

    def test_last_prepare_with_unreadable_stamp(self):
        self.preparer.stamp.mkdir(parents=True)
        self.w.prepare_page.show_stamp()
        self.assertEqual(self.w.prepare_page.last.text(), "never")

    def test_both_rebuild_actions_confirm_before_deleting(self):
        from PySide6.QtWidgets import QMessageBox
        self.preparer.stamp.parent.mkdir(parents=True)
        self.preparer.stamp.write_text("keep")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as confirm:
            self.w.run_page.rebuild.trigger()
            self.w.prepare_page.rebuild.click()
        self.assertEqual(confirm.call_count, 2)
        prompt = confirm.call_args.args[2]
        for text in ("prepare-stamp.txt", "on disk", "several minutes", "stutter"):
            self.assertIn(text, prompt)
        self.assertEqual(self.preparer.stamp.read_text(), "keep")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.w.prepare_page.rebuild.click()
        self.preparer.finish()
        self.assertIn("end done", self.preparer.log.read_text())

    def test_the_prepare_page_follows_a_prepare_and_play_waits(self):
        page = self.w.prepare_page
        self.assertTrue(self.w.run_page.hint.isVisibleTo(self.w.run_page), "no stamp yet: the hint shows")
        self.assertIn("has not prepared its shaders", self.w.run_page.hint.text())
        self.mode("hold")
        self.w.tabs.setCurrentWidget(self.w.settings)
        page.start_btn.click()
        self.assertIs(self.w.tabs.currentWidget(), self.w.settings)
        self.assertTrue(self.ticked(lambda: "Shaders: 20 of 20" in page.status.text()), page.status.text())
        self.assertEqual(page.bar.value(), 1000)
        self.assertIn("prepare: failed pipeline 6b82bc7d22016cb5", page.log.toPlainText())
        self.assertNotIn("1f:info:", page.log.toPlainText(), "driver info lines are left out")
        self.assertFalse(self.w.play_btn.isEnabled())
        self.assertIn("A prepare is running: Play is off", self.w.state.text())
        self.assertFalse(page.start_btn.isEnabled())
        self.assertTrue(page.stop_btn.isEnabled())
        page.stop_btn.click()
        self.assertTrue(self.ticked(lambda: "Prepare stopped" in page.status.text()), page.status.text())
        self.assertTrue(self.ticked(lambda: self.w.play_btn.isEnabled()))
        self.mode("done")
        page.start_btn.click()
        self.assertTrue(self.ticked(lambda: "Prepare done" in page.status.text()), page.status.text())
        self.assertTrue(self.ticked(lambda: "has not prepared" not in self.w.run_page.hint.text()))
        self.assertIn("19 shaders built", page.last.text())

    def test_prepare_is_off_while_a_run_is_up(self):
        self.c.store.set_many({}, extra="FAKE_MODE=hold")
        self.w.play_btn.click()
        self.assertTrue(self.ticked(lambda: self.w.stop_btn.isEnabled()))
        page = self.w.prepare_page
        self.assertFalse(page.start_btn.isEnabled())
        self.assertEqual(page.why.text(), "A run is up: Prepare is off until it ends.")


if __name__ == "__main__":
    unittest.main()
