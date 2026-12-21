"""The Play page's frame-rate row (gui.LogTail): read from vkx's log lines. Nothing here starts the title."""

import os
import tempfile
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from nativ64_launcher.gui import LogTail  # noqa: E402

METRICS = ("I +0160.138678 f6201   gfx_present/687274         metrics.frames         n=152 fps={fps} cpu_ms=35.765 "
           "gpu_ms=35.758 interval_frames=29 frames=6200 last_present_us=160107994 src=vk_frame_profile.cpp:4\n")
FG = ("I +0161.000000 f6230   gfx_present/687274         gfx.frame_generation what=fg_frames mode=dlss "
      "rendered_fps=55.2 real=55 displayed_fps=110.4 total=110 generated=55 src=x.cpp:1\n")


class FrameRateRow(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.log = Path(self._tmp.name) / "title.log"
        self.log.write_text("")
        self.tail = LogTail(self.log)
        self.tail.poll()

    def tearDown(self):
        self._tmp.cleanup()

    def add(self, text: str) -> None:
        with open(self.log, "a") as f:
            f.write(text)
        self.tail.poll()

    def test_vkx_metrics_line(self):
        self.add(METRICS.format(fps="27.96"))
        self.assertEqual(self.tail.fps, "28.0 fps, 35.8 ms/frame")

    def test_frame_generation_shows_both_rates_and_does_not_flip(self):
        self.add(METRICS.format(fps="55.0") + FG)
        self.assertEqual(self.tail.fps, "110.4 fps shown, 55.2 rendered")
        self.add(METRICS.format(fps="56.0"))
        self.assertEqual(self.tail.fps, "110.4 fps shown, 56.0 rendered")
        # FG off: after a few metrics lines without an fg_frames line, the plain wording comes back.
        for _ in range(3):
            self.add(METRICS.format(fps="60.0"))
        self.assertEqual(self.tail.fps, "60.0 fps, 16.7 ms/frame")

    def test_fg_off_line_is_not_a_rate(self):
        self.add(METRICS.format(fps="30.0") +
                 "I +1 f1 x/1 gfx.frame_generation what=fg_frames mode=off count=0 src=x.cpp:1\n")
        self.assertEqual(self.tail.fps, "30.0 fps, 33.3 ms/frame")

    def test_older_runner_line(self):
        self.add("[perf] 59.9 fps, 16.7 ms/frame, 1234 draws/frame\n")
        self.assertTrue(self.tail.fps.startswith("59.9 fps, 16.7 ms/frame"))


if __name__ == "__main__":
    unittest.main()
