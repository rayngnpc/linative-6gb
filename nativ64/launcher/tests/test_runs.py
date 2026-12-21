"""Play, stop, the hang watcher and the check, all with a fake run command."""

import json
import os
import signal
import subprocess
import unittest

from helpers import TempHome, wait_for

from nativ64_launcher import history, procs
from nativ64_launcher.core import Core
from nativ64_launcher.runs import RunError, Runner


class Play(TempHome):
    def tearDown(self):
        for pid in self.started:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        super().tearDown()

    def ended(self, core, rec):
        return wait_for(lambda: not core.runner.running(rec) and rec.log.read_text().rstrip().endswith(
            tuple(f"exit {n}" for n in range(256))), timeout=15)

    def test_a_run_writes_its_folder_and_exit_line(self):
        core, name = self.core()
        core.store.set_many({}, extra="FAKE_EXIT=3 FAKE_SHOW=NATIV64_VKX_DSP_GAIN")
        core.store.set("NATIV64_VKX_DSP_GAIN", "1")
        rec = core.play()
        d = rec.log.parent
        self.assertTrue(d.name.startswith("nativ64-run-") and len(d.name) == len("nativ64-run-") + 6)
        self.assertEqual(d.parent, self.paths.state)
        self.assertFalse((d / "frames").exists(), "larp's frame captures went with it")
        self.assertTrue(self.ended(core, rec))
        log = rec.log.read_text()
        self.assertIn("env NATIV64_VKX_DSP_GAIN=1", log)
        self.assertTrue(log.endswith("exit 3\n"))
        env = (d / "run.env").read_text()
        self.assertIn("# differs: NATIV64_VKX_DSP_GAIN=1", env)
        self.assertNotIn("LARP_CAPTURE=", env)
        self.assertEqual(history.parse_run_env(d / "run.env")[0], "NATIV64_VKX_DSP_GAIN=1    [launcher]")
        run = history.load_run(d, core.cache)
        self.assertEqual(run.exit, 3)
        self.assertEqual(run.summary["world"]["median"], 10.5)
        self.assertEqual(run.summary["front"]["median"], 30.0)
        self.assertEqual(run.summary["saves"], 1)
        current = json.loads(core.runner.current_file.read_text())
        self.assertEqual(current["dir"], str(d))
        self.assertFalse((d / "watch.log").exists())

    def test_input_variables_never_reach_the_run(self):
        core, name = self.core()
        core.store.set_many({}, extra="FAKE_SHOW=NATIV64_INPUT_SOCKET")
        os.environ["NATIV64_INPUT_SOCKET"] = "/tmp/should-not-pass"
        try:
            rec = core.play()
        finally:
            del os.environ["NATIV64_INPUT_SOCKET"]
        self.assertTrue(self.ended(core, rec))
        self.assertIn("env NATIV64_INPUT_SOCKET=<unset>", rec.log.read_text())

    def test_stop_terms_only_the_title_of_this_run(self):
        core, name = self.core()
        core.store.set_many({}, extra="FAKE_MODE=hold")
        # A process of the same name that this run did not start.
        decoy = subprocess.Popen(core.runner.command, env={**os.environ, "FAKE_MODE": "hold"},
                                 stdout=subprocess.DEVNULL, start_new_session=True)
        self.started.append(decoy.pid)
        wait_for(lambda: procs.named(name))
        with self.assertRaises(RunError):
            core.play()  # a title of that name is already up
        decoy_record = procs.read(decoy.pid)
        # Let the run start: only our decoy blocks it, so take the check away for a moment.
        title_up = core.runner.title_up
        core.runner.title_up = lambda: []
        try:
            rec = core.play()
        finally:
            core.runner.title_up = title_up
        titles = wait_for(lambda: core.runner.titles_of(rec))
        self.assertEqual(len(titles), 1)
        self.assertNotEqual(titles[0].pid, decoy.pid)
        with self.assertRaises(RunError):
            core.play()
        sent = core.runner.stop(rec)
        self.assertEqual(sent, [titles[0].pid])
        self.assertTrue(self.ended(core, rec))
        self.assertTrue(rec.log.read_text().endswith("exit 143\n"))
        self.assertTrue(procs.alive(decoy.pid, decoy_record.start), "the decoy was touched")
        decoy.kill()
        decoy.wait()

    def test_kill_is_a_separate_step(self):
        core, name = self.core()
        core.store.set_many({}, extra="FAKE_MODE=hold")
        rec = core.play()
        titles = wait_for(lambda: core.runner.titles_of(rec))
        os.kill(titles[0].pid, signal.SIGSTOP)  # stopped: a TERM waits, a KILL does not
        self.started.append(titles[0].pid)
        core.runner.stop(rec)
        self.assertTrue(core.runner.running(rec))
        core.runner.stop(rec, kill=True)
        self.assertTrue(self.ended(core, rec))
        self.assertTrue(rec.log.read_text().endswith("exit 137\n"))

    def test_early_vulkan_progress_and_thread_fallback(self):
        from nativ64_launcher.hangwatch import LogCounter, thread_states
        log = self.root / "vkx-progress.log"
        log.write_bytes(b"I gpu.device name=test\nI gfx.boot_compute_drain stage=begin\nI metrics.fra")
        state = LogCounter(log)
        state.poll()
        self.assertTrue(state.begun)
        self.assertEqual(state.count, 1)
        with log.open("ab") as f:
            f.write(b"mes n=1 fps=60.00\naudio: 5.0 seconds\n")
        state.poll()
        self.assertEqual(state.count, 2)
        state.poll()
        self.assertEqual(state.count, 2)
        self.assertIn(f"\n{os.getpid()} ".encode(), thread_states(os.getpid()))

    def test_hang_watcher_writes_stacks_then_ends(self):
        core, name = self.core(watch_args=["--interval", "0.1", "--still", "0.5", "--dump", "echo", "stacks of {pid}"])
        core.store.set_many({"hang-watch": "on"}, extra="FAKE_MODE=hang FAKE_SHOW=NATIV64_HANG_TRACER")
        rec = core.play()
        d = rec.log.parent
        titles = wait_for(lambda: core.runner.titles_of(rec))
        # The title lets the launcher's own children attach (gdb under ptrace_scope=1, issue 51).
        self.assertTrue(wait_for(lambda: f"env NATIV64_HANG_TRACER={os.getpid()}" in rec.log.read_text()))
        self.assertTrue(wait_for(lambda: (d / "stacks-2.txt").exists(), timeout=15))
        self.assertIn(f"stacks of {titles[0].pid}", (d / "stacks-1.txt").read_text())
        self.assertFalse((d / "stacks-3.txt").exists())
        core.runner.stop(rec)
        self.assertTrue(self.ended(core, rec))
        self.assertTrue(wait_for(lambda: "stacks written" in (d / "watch.log").read_text()))
        # The watcher ends once the run is gone.
        self.assertTrue(wait_for(lambda: not [p for p in procs.all_procs()
                                              if p.comm.startswith("python") and p.sid != os.getsid(0)
                                              and str(d) in _cmdline(p.pid)], timeout=10))

    def test_no_watcher_when_off(self):
        core, name = self.core()
        core.store.set_many({"hang-watch": "off"}, extra="FAKE_SHOW=NATIV64_HANG_TRACER")
        rec = core.play()
        self.assertTrue(self.ended(core, rec))
        self.assertFalse((rec.log.parent / "watch.log").exists())
        self.assertIn("env NATIV64_HANG_TRACER=<unset>", rec.log.read_text())

    def test_errors_in_the_extra_line_refuse(self):
        core, name = self.core()
        core.store.set_many({}, extra="not-a-var")
        with self.assertRaises(RunError):
            core.play()
        self.assertEqual(list(self.paths.state.glob("nativ64-run-*")), [])


class Check(TempHome):
    def test_check_runs_the_check_command_without_a_display(self):
        self.fake_game()
        script = self.root / "check.sh"
        script.write_text('#!/bin/sh\necho "args $*"\n'
                          'echo "wl=${WAYLAND_DISPLAY:-none} d3d=$NATIV64_D3D12 run=$NATIV64_RUN"\n'
                          'exit 4\n')
        script.chmod(0o755)
        r = Runner(self.paths, check_command=[str(script), "--check"])
        engine = {"NATIV64_RUN": "/b/nativ64-run", "NATIV64_D3D12": "vkx"}
        code, out = r.check(engine, {"WAYLAND_DISPLAY": "wayland-0", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 4)
        self.assertIn("args --check", out)
        self.assertIn("wl=none d3d=vkx run=/b/nativ64-run", out)

    def test_the_check_takes_the_checkouts_runner(self):
        """Core.check: the checkout's runner by default; a missing one is code -1 with how to build it."""
        self.fake_game()
        script = self.root / "check.sh"
        script.write_text('#!/bin/sh\necho "run=$NATIV64_RUN d3d=$NATIV64_D3D12 gpu=$NATIV64_GPU"\n')
        script.chmod(0o755)
        core = Core(self.paths, runner=Runner(self.paths, check_command=[str(script)]))
        self.fake_repo()
        code, out = core.check({"PATH": os.environ["PATH"]})
        self.assertEqual(code, -1)
        self.assertIn("./build.sh", out)
        binary = self.fake_runner()
        code, out = core.check({"PATH": os.environ["PATH"]})
        self.assertEqual((code, out.strip()), (0, f"run={binary} d3d=vkx gpu=NVIDIA"))

    def test_check_honors_an_explicitly_unset_renderer(self):
        self.fake_repo()
        self.fake_runner()
        self.fake_game()
        runner = Runner(self.paths, check_command=["/bin/sh", "-c", 'test -z "${NATIV64_D3D12+x}"'])
        core = Core(self.paths, runner=runner)
        core.store.set_many({}, extra="-u NATIV64_D3D12")
        self.assertEqual(core.check({"NATIV64_D3D12": "victory"}), (0, ""))

    def test_default_check_command_is_run_native_check(self):
        r = Runner(self.paths)
        self.assertEqual(r.check_command, [str(self.paths.game / "run-native.sh"), "--check"])
        self.assertEqual(r.command, ["./run-native.sh"])


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


if __name__ == "__main__":
    unittest.main()
