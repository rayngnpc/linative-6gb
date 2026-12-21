"""Auto's "Screen" size: the screen the game opens on, not Qt's primary."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nativ64_launcher import autosetup, core  # noqa: E402

# The setup that showed it: a 2560x720 side panel is Qt's primary, the game opens on the 3440x1440 monitor.
SIDE_PANEL = [(2560, 720, 1.0), (3440, 1440, 1.0), (1920, 1080, 1.0), (2743, 1714, 2.0)]


class GameScreen(unittest.TestCase):
    def test_largest_by_desktop_area_not_primary(self):
        self.assertEqual(autosetup.game_screen(SIDE_PANEL), (3440, 1440))
        sizes = ["1920x1080", "2560x1080", "3440x1440", "3840x2160"]
        self.assertEqual(autosetup.fit_output(autosetup.game_screen(SIDE_PANEL), sizes), "3440x1440")
        # What the primary alone gave: nothing of its shape fits under 720 lines.
        self.assertEqual(autosetup.fit_output((2560, 720), sizes), "1920x1080")

    def test_device_pixels_of_a_scaled_screen(self):
        self.assertEqual(autosetup.game_screen([(1920, 1080, 2.0)]), (3840, 2160))
        self.assertEqual(autosetup.game_screen([(1280, 800, 1.5), (1024, 768, 1.0)]), (1920, 1200))

    def test_no_screen(self):
        self.assertIsNone(autosetup.game_screen([]))
        self.assertIsNone(autosetup.game_screen([(0, 0, 1.0)]))

    def test_probe_lines(self):
        text = "2560 720 1.0\n3440 1440 1.0\nqt.qpa: a warning\n2743 1714 2.0\n"
        self.assertEqual(core.parse_screens(text), [(2560, 720, 1.0), (3440, 1440, 1.0), (2743, 1714, 2.0)])
        self.assertEqual(autosetup.game_screen(core.parse_screens(text)), (3440, 1440))
        self.assertEqual(core.parse_screens(""), [])


if __name__ == "__main__":
    unittest.main()
