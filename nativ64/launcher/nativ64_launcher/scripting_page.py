"""About > Scripting: how to run Lua scripts from the F10 console and the command line.

The text is scripting_help.md beside this file. The buttons open the player's scripts folder, the one
the game's Scripts row lists first (the state folder's `scripts`), and the shipped examples.
"""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtWidgets

from .gui import open_path
from .paths import SHIPPED_SCRIPTS

HELP_FILE = Path(__file__).with_name("scripting_help.md")
# The folder of the player's scripts, in the state folder: the game reads it beside its bookmark file.
USER_FOLDER = "scripts"


class ScriptingPage(QtWidgets.QWidget):
    def __init__(self, core):
        super().__init__()
        self.core = core
        layout = QtWidgets.QVBoxLayout(self)
        self.text = QtWidgets.QTextBrowser()
        self.text.setObjectName("scriptingHelp")
        self.text.setOpenExternalLinks(True)
        self.text.setMarkdown(HELP_FILE.read_text(encoding="utf-8"))
        layout.addWidget(self.text, 1)
        row = QtWidgets.QHBoxLayout()
        self.open_scripts = QtWidgets.QPushButton("Open scripts folder")
        self.open_scripts.setToolTip("Your .lua files: the F10 Scripts row lists them first")
        self.open_scripts.clicked.connect(self.show_scripts)
        self.open_examples = QtWidgets.QPushButton("Open examples")
        self.open_examples.setToolTip("The example scripts that come with the launcher")
        self.open_examples.clicked.connect(lambda: open_path(SHIPPED_SCRIPTS))
        self.open_examples.setEnabled(SHIPPED_SCRIPTS.is_dir())
        row.addWidget(self.open_scripts)
        row.addWidget(self.open_examples)
        row.addStretch()
        layout.addLayout(row)

    def scripts_folder(self) -> Path:
        return self.core.paths.state / USER_FOLDER

    def show_scripts(self) -> None:
        folder = self.scripts_folder()
        folder.mkdir(parents=True, exist_ok=True)
        open_path(folder)
