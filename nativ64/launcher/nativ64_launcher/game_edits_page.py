"""Saves > Edit in game: in-game edits for the next Play (alpha).

The runner applies them once, after your save has loaded; you then save in the game, and the
game writes the save itself. Nothing here opens or writes a save file. The values stay in this
launcher's memory and go to one Play only (`game_edits`)."""

from __future__ import annotations

from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from . import game_edits, theme
from .gui import Label

ABOUT = ("Applied in the game once your save has loaded. Save in the game before you quit to keep "
         "it. The value is used by the next Play only and is cleared once that run starts.")
# The Saves page shows one alpha notice for its whole editing area (Edit in game, Save keys).
ALPHA = ("Alpha: these tools are new and have not been tested much. Keep a backup of your saves "
         "before you use them.")
CASH_HELP = ("The cash your character should have. Only raising is supported: if you already "
             "have more, nothing changes. Leave it empty to keep your cash.")


def alpha_badge() -> Label:
    badge = Label("ALPHA")
    badge.setObjectName("alphaBadge")
    badge.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
    return badge


class InGameEdits(QtWidgets.QWidget):
    """Saves page > Edit in game: the Cash field and what the next Play will apply."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        about = Label(ABOUT)
        about.setWordWrap(True)

        self.cash = QtWidgets.QLineEdit()
        self.cash.setPlaceholderText("Keep my cash")
        self.cash.setClearButtonEnabled(True)
        self.cash.setMaxLength(20)
        self.cash.setMaximumWidth(260)
        self.cash.textEdited.connect(self._edited)
        self.cash.setToolTip(CASH_HELP)
        cash_help = Label(CASH_HELP)
        cash_help.setWordWrap(True)
        cash_help.setObjectName("subtitle")
        self.error = Label("")
        self.error.setWordWrap(True)
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Cash ($)", self.cash)
        form.addRow("", cash_help)
        form.addRow("", self.error)

        self.next_play = Label("")
        self.next_play.setWordWrap(True)
        self.next_play.setTextFormat(Qt.TextFormat.PlainText)
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.next_play, 1)
        bottom.addWidget(self.clear_btn)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(about)
        lay.addLayout(form)
        lay.addLayout(bottom)
        self.refresh()

    def _edited(self, text: str) -> None:
        try:
            self.core.edits.cash = game_edits.parse_cash(text)
            self.error.setText("")
        except ValueError as e:
            # A value that does not parse is never sent.
            self.core.edits.cash = None
            self.error.setText(f"{e} Not applied.")
        self._show_next()

    def _show_next(self) -> None:
        edits = self.core.edits
        self.next_play.setText(f"Next Play: {edits.summary()}." if edits.any() else "Next Play: no in-game edits.")
        self.clear_btn.setEnabled(edits.any() or bool(self.cash.text()))

    def clear(self) -> None:
        self.core.edits.clear()
        self.cash.clear()
        self.error.setText("")
        self._show_next()

    def refresh(self) -> None:
        """Show the core's edits (after a Play took them, the fields are empty again)."""
        edits = self.core.edits
        if edits.cash is None and not self.error.text():
            self.cash.setText("")
        elif edits.cash is not None:
            self.cash.setText(str(edits.cash))
        self._show_next()
