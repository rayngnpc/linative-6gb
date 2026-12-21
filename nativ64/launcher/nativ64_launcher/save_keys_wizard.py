"""Save keys: the guided capture of the save cipher's key, for the Saves page.

The guide backs up the saves, starts one game run with the runner's capture switched on, waits
for the player to load a save, make one manual save and quit, then reads that run's log and
checks every gameplay save with the captured key on a worker thread. A new key replaces the
kept one only once it opens a save. The player does everything in the game; nothing here sends
input to it."""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtWidgets

from . import save_keys as sk

ALPHA = ("Alpha: the save editor is experimental. Keep backups of your saves, and keep a copy of a "
         "save you care about outside the save folder.")
WHAT = ("The game encrypts each save. The key is not stored in the game files: the game builds it "
        "while it runs. This guide starts the game once with a capture switched on. When the game "
        "loads or writes a save, the runner writes the game's key object to a private file on this PC.\n\n"
        "The key stays on this PC. It is never included in log zips, issue reports, backups or "
        "exports, and the launcher never sends it anywhere.")
STEPS = ("1. Press Start the game.\n"
         "2. In the game, load any save.\n"
         "3. Make one manual save.\n"
         "4. Quit the game.\n\n"
         "The guide continues when the game has closed. Play normally: nothing is pressed for you.")
RUN_UP = "The game is running. Close it first: the capture needs a fresh start."

# Results.
VERIFIED = "Keys verified"
CAPTURED_UNCHECKED = "Keys captured, not checked"


class SaveKeysWizard(QtWidgets.QDialog):
    """`verify(path)` loads a key file and opens every gameplay save with it: (the key file or
    why it is unusable, the per-save results). `start_play(env)` starts one run with `env`
    added and returns its record (with `.log`), or None when it did not start."""

    def __init__(self, key_file: Path, run_up: Callable[[], bool], back_up: Callable[[], str],
                 start_play: Callable[[dict], object], verify: Callable[[Path], tuple], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save keys")
        self.key_file = key_file
        self.new_file = key_file.with_name(key_file.name + ".new")
        self.run_up = run_up
        self.back_up = back_up
        self.start_play = start_play
        self.verify = verify
        self.record = None
        self.backed_up = False
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.checking = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.result = ""

        self.pages = QtWidgets.QStackedWidget()
        self.pages.addWidget(self._intro())
        self.pages.addWidget(self._backup_page())
        self.pages.addWidget(self._run_page())
        self.pages.addWidget(self._result_page())
        alpha = QtWidgets.QLabel(ALPHA)
        alpha.setWordWrap(True)
        alpha.setStyleSheet("font-weight: bold")
        self.back_btn = QtWidgets.QPushButton("Back")
        self.next_btn = QtWidgets.QPushButton("Next")
        self.close_btn = QtWidgets.QPushButton("Cancel")
        self.back_btn.clicked.connect(lambda: self.go(self.pages.currentIndex() - 1))
        self.next_btn.clicked.connect(lambda: self.go(self.pages.currentIndex() + 1))
        self.close_btn.clicked.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(alpha)
        lay.addWidget(self.pages, 1)
        bar = QtWidgets.QHBoxLayout()
        bar.addStretch(1)
        for b in (self.back_btn, self.next_btn, self.close_btn):
            bar.addWidget(b)
        lay.addLayout(bar)
        self.resize(640, 460)
        self.go(0)

    # Pages

    @staticmethod
    def _text(text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        return label

    def _intro(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(self._text(WHAT))
        self.existing = self._text("")
        lay.addWidget(self.existing)
        self.check_btn = QtWidgets.QPushButton("Check the kept keys")
        self.check_btn.clicked.connect(self.check_kept)
        lay.addWidget(self.check_btn, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        lay.addStretch(1)
        return w

    def _backup_page(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(self._text("Back up your saves before the capture run. The manual save you make in "
                                 "the game writes to your save folder like any other save."))
        self.backup_btn = QtWidgets.QPushButton("Back up now")
        self.backup_btn.clicked.connect(self._backup)
        lay.addWidget(self.backup_btn, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.backup_status = self._text("")
        lay.addWidget(self.backup_status)
        self.skip_backup = QtWidgets.QCheckBox("Continue without a new backup")
        self.skip_backup.toggled.connect(self._buttons)
        lay.addWidget(self.skip_backup)
        lay.addStretch(1)
        return w

    def _run_page(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(self._text(STEPS))
        self.start_btn = QtWidgets.QPushButton("Start the game")
        self.start_btn.clicked.connect(self.start)
        lay.addWidget(self.start_btn, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.run_status = self._text("")
        lay.addWidget(self.run_status)
        lay.addStretch(1)
        return w

    def _result_page(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.headline = self._text("")
        self.headline.setStyleSheet("font-weight: bold")
        lay.addWidget(self.headline)
        self.explain = self._text("")
        lay.addWidget(self.explain)
        self.slots = QtWidgets.QTreeWidget()
        self.slots.setHeaderLabels(["Save reference", "Provider", "Result"])
        self.slots.setRootIsDecorated(False)
        lay.addWidget(self.slots, 1)
        self.retry_btn = QtWidgets.QPushButton("Try again")
        self.retry_btn.clicked.connect(lambda: self.go(2))
        lay.addWidget(self.retry_btn, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        return w

    # Flow

    def go(self, index: int) -> None:
        if index == 0:
            kept = self.key_file.exists()
            self.existing.setText(
                "Keys were captured before. Check them against your saves, or go on to capture them again."
                if kept else "No keys have been captured yet.")
            self.check_btn.setVisible(kept)
        if index == 2:
            self.run_status.setText(RUN_UP if self.run_up() else "")
        self.pages.setCurrentIndex(max(0, min(index, self.pages.count() - 1)))
        self._buttons()

    def _buttons(self) -> None:
        i = self.pages.currentIndex()
        waiting = self.record is not None or self.checking
        self.back_btn.setVisible(i in (1, 2))
        self.back_btn.setEnabled(not waiting)
        self.next_btn.setVisible(i in (0, 1))
        self.next_btn.setEnabled(i == 0 or self.backed_up or self.skip_backup.isChecked())
        self.start_btn.setEnabled(not waiting and not self.run_up())
        self.retry_btn.setVisible(i == 3 and self.result != VERIFIED and not self.checking)
        self.close_btn.setText("Close" if i == 3 and not self.checking else "Cancel")

    def _backup(self) -> None:
        text = self.back_up() or ""
        self.backed_up = text.startswith("Backed up")
        self.backup_status.setText(text if self.backed_up else (text or "Backup failed."))
        self._buttons()

    def start(self) -> None:
        if self.run_up():
            self.run_status.setText(RUN_UP)
            self._buttons()
            return
        try:
            sk.prepare_dir(self.new_file)
            sk.remove(self.new_file)
        except OSError as e:
            self.run_status.setText(f"The key folder could not be prepared ({e.strerror}).")
            return
        record = self.start_play({sk.CAPTURE_ENV: str(self.new_file)})
        if record is None:
            self.run_status.setText("The game did not start. See the Play page for the reason.")
            self._buttons()
            return
        self.record = record
        self.run_status.setText("The game is running with the capture on. Load a save, make one manual save, "
                                "then quit the game.")
        self._buttons()
        self.timer.start(1000)

    def _tick(self) -> None:
        if self.checking:
            self._poll()
            return
        if self.record is not None and not self.run_up():
            self.timer.stop()
            self._finished_run()

    def _finished_run(self) -> None:
        record, self.record = self.record, None
        try:
            text = Path(record.log).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        state, detail = sk.capture_outcome(text)
        self.go(3)
        if state == "captured" and self.new_file.exists():
            self._check(self.new_file, fresh=True)
            return
        sk.remove(self.new_file)
        self.result = "failed"
        self.slots.clear()
        self.headline.setText("No keys were captured")
        if state == "failed":
            self.explain.setText(f"The runner said: {detail}.\n\nThe capture works with this game version only.")
        else:
            self.explain.setText("The run's log has no capture line. The game may have closed before it loaded "
                                 "or wrote a save. Try again, and load a save and make one manual save before quitting.")
        self._buttons()

    def check_kept(self) -> None:
        self.go(3)
        self._check(self.key_file, fresh=False)

    def _check(self, path: Path, fresh: bool) -> None:
        self.checking = True
        self.fresh = fresh
        self.headline.setText("Checking your saves with the keys…")
        self.explain.setText("")
        self.slots.clear()
        self._buttons()

        def work():
            try:
                self.events.put(self.verify(path))
            except Exception as e:  # noqa: BLE001 - shown as a plain failure, never with key bytes
                self.events.put((f"the check failed ({type(e).__name__})", []))

        threading.Thread(target=work, daemon=True, name="save-keys-check").start()
        self.timer.start(100)

    def _poll(self) -> None:
        try:
            keys, results = self.events.get_nowait()
        except queue.Empty:
            return
        self.timer.stop()
        self.checking = False
        for r in results:
            QtWidgets.QTreeWidgetItem(self.slots, [r.reference, r.provider, r.status])
        opened = sum(1 for r in results if r.ok)
        if isinstance(keys, str):
            self.result = "failed"
            self.headline.setText("The keys cannot be used")
            self.explain.setText(f"The key file {keys}.")
            if self.fresh:
                sk.keep_failed(self.new_file, f"The key file {keys}.")
        elif opened:
            self.result = VERIFIED
            if self.fresh:
                os.replace(self.new_file, self.key_file)
            self.headline.setText(VERIFIED)
            self.explain.setText(f"{opened} of {len(results)} gameplay saves open with the captured key. "
                                 "The key is kept on this PC for the save editor.")
        elif not results:
            self.result = CAPTURED_UNCHECKED
            if self.fresh:
                os.replace(self.new_file, self.key_file)
            self.headline.setText(CAPTURED_UNCHECKED)
            self.explain.setText("There are no gameplay saves to check the key against. It is kept; check it "
                                 "after your next save with Check the kept keys.")
        else:
            self.result = "failed"
            if self.fresh:
                sk.keep_failed(self.new_file, "No save opened: " + "; ".join(
                    f"{r.reference}: {r.status}" for r in results))
            self.headline.setText("No save opened with the captured key")
            self.explain.setText("The key was captured but did not open any of your saves, so the editor won't use "
                                 "it. It is set aside on this PC with the reason, so it can be checked "
                                 "again after an update without another capture.")
        self._buttons()

    def done(self, result: int) -> None:
        self.timer.stop()
        if self.record is None and not self.checking:
            sk.remove(self.new_file)
        super().done(result)


def make_verify(save_root: Path, stem: str, expected_config: str | None, exe: Path | None) -> Callable[[Path], tuple]:
    """The guide's `verify`: load the key file, read the save cipher from the game, check the key
    objects against it, open the saves."""
    def verify(path: Path):
        try:
            keys = sk.load(path)
        except FileNotFoundError:
            return "is missing", []
        except sk.KeyFileError as e:
            return str(e), []
        if exe is None:
            return "cannot be checked: the game's executable was not found", []
        try:
            cipher = sk.exe_cipher(exe)
        except (OSError, ValueError) as e:
            return f"cannot be checked: {e}", []
        why = sk.usable(keys, cipher)
        if why:
            return why, []
        return keys, sk.check_root(save_root, stem, expected_config, keys, cipher)
    return verify
