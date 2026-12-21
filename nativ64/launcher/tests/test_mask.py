"""The user's name is not in what the launcher shows: paths under the home folder read `~`."""

import io
import os
import unittest

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import close_window, TempHome  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from nativ64_launcher import cli, gui  # noqa: E402
from nativ64_launcher.paths import mask_user  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
HOME = "/home/somebody"


class Mask(unittest.TestCase):
    def test_the_home_folder_reads_as_a_tilde(self):
        self.assertEqual(mask_user(f"{HOME}/.local/state/x/title.log", HOME), "~/.local/state/x/title.log")
        self.assertEqual(mask_user(f"cache from: {HOME}/a/b.cache.", HOME), "cache from: ~/a/b.cache.")
        self.assertEqual(mask_user(f"A={HOME} B={HOME}/x:{HOME}/y", HOME), "A=~ B=~/x:~/y")
        self.assertEqual(mask_user(f"'{HOME}/'", f"{HOME}/"), "'~/'")

    def test_another_users_folder_and_other_paths_stay(self):
        self.assertEqual(mask_user("/home/somebody2/x /home/somebody.old/y", HOME), "/home/somebody2/x /home/somebody.old/y")
        self.assertEqual(mask_user("/srv/games/game/nativ64-run somebody said", HOME), "/srv/games/game/nativ64-run somebody said")

    def test_the_name_as_a_folder_elsewhere_is_masked(self):
        self.assertEqual(mask_user("/run/media/somebody/disk/f /var/lib/somebody", HOME), "/run/media/user/disk/f /var/lib/user")

    def test_no_home_changes_nothing(self):
        self.assertEqual(mask_user("/home/somebody/x", "/"), "/home/somebody/x")

    def test_the_default_home_is_the_environments(self):
        old = os.environ.get("HOME")
        os.environ["HOME"] = HOME
        try:
            self.assertEqual(mask_user(f"{HOME}/x"), "~/x")
        finally:
            if old is None:
                del os.environ["HOME"]
            else:
                os.environ["HOME"] = old


class Shown(TempHome):
    """The window's labels and text boxes, and the command line's log lines."""

    def setUp(self):
        super().setUp()
        self.old = os.environ.get("HOME")
        os.environ["HOME"] = str(self.home)

    def tearDown(self):
        if self.old is None:
            del os.environ["HOME"]
        else:
            os.environ["HOME"] = self.old
        super().tearDown()

    def test_labels_and_text_boxes_mask(self):
        label = gui.Label(f"Save folder: {self.home}/saves")
        self.assertEqual(label.text(), "Save folder: ~/saves")
        label.setText(f"{self.home}/run")
        self.assertEqual(label.text(), "~/run")
        box = gui.TextView()
        box.setPlainText(f"loading {self.home}/cache\nNATIV64_RUN={self.home}/bin")
        self.assertEqual(box.toPlainText(), "loading ~/cache\nNATIV64_RUN=~/bin")

    def test_the_window_shows_no_home_path_and_opens_the_real_run_folder(self):
        self.with_xdg()
        core, _ = self.core()
        w = gui.MainWindow(core)
        try:
            for label in w.findChildren(QtWidgets.QLabel):
                self.assertNotIn(str(self.home), label.text())
            w.run_page.folder.setText(f"{self.home}/state/run-1")
            w.run_page.folder_path = f"{self.home}/state/run-1"
            self.assertEqual(w.run_page.folder.text(), "~/state/run-1")
            opened = []
            real, gui.open_path = gui.open_path, lambda p: opened.append(str(p))
            try:
                w.run_page.open_btn.setEnabled(True)
                w.run_page.open_btn.click()
            finally:
                gui.open_path = real
            self.assertEqual(opened, [f"{self.home}/state/run-1"])
        finally:
            close_window(w)

    def test_print_env_keeps_real_paths(self):
        core, _ = self.core()
        out = io.StringIO()
        cli.main(["--print-env"], core=core, out=out, err=io.StringIO())
        self.assertIn(str(self.home), out.getvalue())


if __name__ == "__main__":
    unittest.main()
