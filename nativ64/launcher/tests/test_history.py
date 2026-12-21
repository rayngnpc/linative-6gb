"""Run summaries from synthetic logs, both run.env formats, and the cache."""

import os
import unittest
from unittest import mock

from helpers import TempHome

from nativ64_launcher import history

LOG = """\
nativ64: audio: started
2026-03-01T10:00:00.100000Z  INFO nativ64_larp: start
2026-03-01T10:00:05.000000Z  INFO larp_gpu::host: 30.0 fps, 33.3 ms/frame (a), 12 draws/frame, b
2026-03-01T10:00:10.000000Z  INFO larp_gpu::host: 29.0 fps, 34.4 ms/frame (a), 6 draws/frame, b
2026-03-01T10:00:15.000000Z  INFO larp_gpu::host: 8.0 fps, 125.0 ms/frame (a), 3000 draws/frame, b
2026-03-01T10:00:20.000000Z  INFO larp_gpu::host: 10.0 fps, 100.0 ms/frame (a), 501 draws/frame, b
2026-03-01T10:00:25.000000Z  INFO larp_gpu::host: 20.0 fps, 50.0 ms/frame (a), 300 draws/frame, b
2026-03-01T10:00:30.000000Z  INFO larp_gpu::host: 12.0 fps, 83.3 ms/frame (a), 4000 draws/frame, b
2026-03-01T10:00:35.000000Z  INFO larp_gpu::host: 6.0 fps, 166.6 ms/frame (a), 5000 draws/frame, b
nativ64: XGameSave saved SARC0001 (2 blobs, 10 bytes, 10 new)
2026-03-01T10:06:00.000000Z  INFO larp_gpu::host: last line
exit 143
"""


class Summary(TempHome):
    def run_dir(self, name="nativ64-run-abcdef", log=LOG, env=None):
        d = self.paths.state / name
        d.mkdir(parents=True)
        (d / "title.log").write_text(log)
        if env is not None:
            (d / "run.env").write_text(env)
        return d

    def test_vkx_rendered_and_generated_are_distinct(self):
        d = self.run_dir(log="""I +0004.0 f25 gfx_present/4 metrics.frames fps=30.01 cpu_ms=33.3
I +0005.0 f55 gfx_present/4 metrics.frames n=2 fps=15.00 cpu_ms=66.6
I gpu.dlss_status what=fg_frames mode=2x count=1 rendered_fps=30.00 real=150 displayed_fps=30.00 total=150 generated=0 skipped=150
I gpu.dlss_status what=fg_frames mode=2x count=1 rendered_fps=15.00 real=75 displayed_fps=30.00 total=150 generated=75 skipped=0
[frames] 150 presents in 5.0 s | reflex(id=8 sim_to_gpu=0.00ms in_to_gpu=0.00ms)
[frames] 75 presents in 5.0 s | reflex(id=9 sim_to_gpu=179.23ms in_to_gpu=0.00ms)
exit 0
""")
        s = history.summarize(d / "title.log")
        self.assertEqual(s["last_fps"], 15)
        self.assertEqual(s["vkx"]["n"], 2)
        self.assertEqual(s["fg_real"]["n"], 1)
        self.assertEqual(s["sim_gpu"]["n"], 1)
        timing = history.vkx_timing(s)
        self.assertIn("15.0 rendered fps, 30.0 including generated", timing)
        self.assertIn("simulation to GPU median 179.2 ms", timing)

    def test_summary(self):
        d = self.run_dir()
        s = history.summarize(d / "title.log")
        self.assertEqual(s["front"]["n"], 2)
        self.assertEqual(s["front"]["median"], 29.5)
        w = s["world"]
        self.assertEqual((w["n"], w["median"], w["min"]), (4, 9.0, 6.0))
        self.assertEqual((w["p25"], w["p75"]), (7.5, 10.5))
        self.assertEqual(s["saves"], 1)
        self.assertEqual(s["exit"], 143)
        self.assertEqual(s["last"] - s["first"], 360)
        self.assertEqual(s["last_fps"], 6.0)

    def test_no_exit_line_while_running(self):
        d = self.run_dir(log=LOG.replace("exit 143\n", ""))
        self.assertIsNone(history.summarize(d / "title.log")["exit"])

    def test_play_run_formats(self):
        d = self.run_dir(env="# play-run.sh A=1 B=2\n# extra: A=1 B=2\n# menu file /x/victory-settings.txt:"
                             " NATIV64_VKX_DSP_GAIN=1 unset: -u VICTORY_DLSS_PRESET -u VICTORY_X\n")
        self.assertEqual(history.parse_run_env(d / "run.env"),
                         ["A=1", "B=2", "NATIV64_VKX_DSP_GAIN=1    [settings file]",
                          "-u VICTORY_DLSS_PRESET    [settings file]", "-u VICTORY_X    [settings file]"])
        d2 = self.run_dir("nativ64-run-b", env="# play-run.sh \n# extra: \n# menu file /x/s.txt: (no settings)\n")
        self.assertEqual(history.parse_run_env(d2 / "run.env"), [])
        d3 = self.run_dir("nativ64-run-c", env="# play-run.sh \n# extra: \n")
        self.assertEqual(history.parse_run_env(d3 / "run.env"), [])
        d4 = self.run_dir("nativ64-run-d")
        self.assertIsNone(history.parse_run_env(d4 / "run.env"))

    def test_retired_engine_run_keeps_its_recorded_settings(self):
        setting = "NATIV64_VKX_DSP_GAIN=1    [launcher]"
        folder = self.run_dir(env=f"# nativ64-launcher run\n# engine: Legacy renderer\n# differs: {setting}\n")
        cache = history.Cache(self.root / "history.json")
        runs = history.load_all(self.paths.state, cache)
        self.assertEqual([r.dir for r in runs], [folder])
        self.assertEqual(history.load_run(folder, cache).differs, [setting])

    def test_launcher_format(self):
        d = self.run_dir(env="# nativ64-launcher run\n# started x\n# differs: A=1    [extra]\n"
                             "# differs: hang watcher off\nA=1\n")
        self.assertEqual(history.parse_run_env(d / "run.env"), ["A=1    [extra]", "hang watcher off"])
        d2 = self.run_dir("nativ64-run-e", env="# nativ64-launcher run\n# differs: (nothing)\n")
        self.assertEqual(history.parse_run_env(d2 / "run.env"), [])

    def test_cache_is_keyed_by_size_and_mtime(self):
        d = self.run_dir()
        cache = history.Cache(self.paths.own_state / "history-cache.json")
        history.load_all(self.paths.state, cache)
        self.assertTrue((self.paths.own_state / "history-cache.json").is_file())
        again = history.Cache(self.paths.own_state / "history-cache.json")
        with mock.patch.object(history, "summarize", side_effect=AssertionError("parsed again")):
            runs = history.load_all(self.paths.state, again)
        self.assertEqual(runs[0].summary["world"]["median"], 9.0)
        with open(d / "title.log", "a") as f:
            f.write("2026-03-01T10:07:00.000000Z  INFO larp_gpu::host: 40.0 fps, 25.0 ms/frame (a), 9000 draws/frame\n")
        runs = history.load_all(self.paths.state, again)
        self.assertEqual(runs[0].summary["world"]["n"], 5)
        self.assertIsNone(runs[0].summary["exit"])

    def test_folders_without_a_log_are_left_out_and_order_is_newest_first(self):
        self.run_dir("victory-world-old", log=LOG.replace("larp_gpu", "victory_gpu"))
        os.utime(self.paths.state / "victory-world-old" / "title.log", (1, 1))
        self.run_dir("nativ64-run-new")
        (self.paths.state / "nativ64-run-empty").mkdir()
        (self.paths.state / "other-folder").mkdir()
        names = [d.name for d in history.run_dirs(self.paths.state)]
        self.assertEqual(names, ["nativ64-run-new", "victory-world-old"])

    def test_one_line(self):
        d = self.run_dir()
        r = history.load_run(d, history.Cache(self.root / "c.json"))
        line = history.one_line(r)
        self.assertIn("exit 143", line)
        self.assertIn("world median 9.0 fps", line)
        self.assertIn("1 save(s) written", line)


if __name__ == "__main__":
    unittest.main()
