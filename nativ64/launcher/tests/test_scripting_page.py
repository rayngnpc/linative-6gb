"""About > Scripting: the guide's text matches the launcher's options and the shipped examples, and the
buttons open the right folders. Nothing here starts the runner."""

import os
import re
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome  # noqa: E402

from nativ64_launcher import cli, scripting_page  # noqa: E402
from nativ64_launcher.paths import SHIPPED_SCRIPTS  # noqa: E402

GUIDE = scripting_page.HELP_FILE.read_text(encoding="utf-8")


class Guide(unittest.TestCase):
    def test_every_option_of_the_guide_is_an_option_of_the_launcher(self):
        known = {o for a in cli.parser()._actions for o in a.option_strings}
        named = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", GUIDE))
        self.assertGreaterEqual(len(named), 10, named)
        self.assertEqual(named - known, set())

    def test_the_examples_it_names_are_shipped(self):
        for name in set(re.findall(r"`([a-z_]+\.lua)`", GUIDE)):
            self.assertTrue((SHIPPED_SCRIPTS / name).is_file(), name)

    def test_it_names_the_console_and_help(self):
        for part in ("Lua console", 'help("world")', "Settings > Sound and game > Cheats", "--script-console"):
            self.assertIn(part, GUIDE)

    def test_no_local_details(self):
        for forbidden in ("/home", "/mnt", "192.168", "@", "~/."):
            self.assertNotIn(forbidden, GUIDE)


class Page(TempHome):
    def setUp(self):
        super().setUp()
        from PySide6 import QtWidgets
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.with_xdg()
        self.c, _ = self.core()
        self.page = scripting_page.ScriptingPage(self.c)

    def test_the_page_shows_the_guide(self):
        text = self.page.text.toPlainText()
        self.assertIn("Lua console", text)
        self.assertIn("--script-start FILE", text)

    def test_the_scripts_button_makes_and_opens_the_folder_the_game_lists(self):
        folder = self.c.paths.state / "scripts"
        self.assertFalse(folder.exists())
        with patch.object(scripting_page, "open_path") as opened:
            self.page.open_scripts.click()
        self.assertTrue(folder.is_dir())
        opened.assert_called_once_with(folder)

    def test_the_examples_button_opens_the_shipped_scripts(self):
        with patch.object(scripting_page, "open_path") as opened:
            self.page.open_examples.click()
        opened.assert_called_once_with(SHIPPED_SCRIPTS)


if __name__ == "__main__":
    unittest.main()
