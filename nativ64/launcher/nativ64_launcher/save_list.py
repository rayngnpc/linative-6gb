"""Your saves: the list of game save containers on the Saves page.

The scan runs on a worker thread and reports through a queue the widget polls. Viewing writes
nothing; backups, folders and save keys belong to the Saves page. With the developer flag
NATIV64_SAVE_COPY=1, an alpha Copy… action copies a gameplay save to a new slot (save_copy)."""

from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtWidgets

from . import save_container as sc
from . import save_copy
from . import save_payload as sp
from .paths import mask_user

READ_ONLY_NOTE = ("Read only: viewing does not change any file. Back up and Restore work on the whole "
                  "save folder, including files that are not listed here.")
RUN_UP_NOTE = "A run is up: the list can change while the game saves."
# The copy pipeline is built for value editing; until that exists it stays a developer option.
COPY_FLAG = "NATIV64_SAVE_COPY"


def copy_enabled() -> bool:
    return os.environ.get(COPY_FLAG) == "1"


def scan(save_root: Path, stem: str | None, expected_config: str | None) -> list[sp.Row]:
    """The viewer's rows for the save folder `save_root`. With `stem`, only that title's
    `<stem>.gamesave` folder is read; without it, every such folder."""
    dirs = sc.gamesave_dirs(save_root)
    if stem is not None:
        dirs = [d for d in dirs if d.name == f"{stem}.gamesave"]
    out: list[sp.Row] = []
    for n, d in enumerate(dirs, 1):
        rows = sp.rows(sc.providers(d), expected_config)
        if len(dirs) > 1:
            for r in rows:
                r.provider = f"Title folder {n} · {r.provider}"
        out += rows
    return out


def _key_checked(rows: list[sp.Row], opened: dict) -> None:
    """Marks the rows whose game data the captured save key opens (Save keys)."""
    for r in rows:
        status = opened.get((r.provider, r.reference))
        if status and r.consistent:
            r.status = status
            r.details.append(f"Check: {status}")


def _size(n: int | None) -> str:
    if n is None:
        return ""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def _when(t: float | None) -> str:
    return "" if t is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


class SaveList(QtWidgets.QWidget):
    """The Saves page's "Your saves" list: one line per save container, grouped as gameplay
    saves and other data, with Details and (developer flag) Copy beside it. The page owns
    backups, folders and the save keys; it sets the target with `set_target`."""

    ROLE = QtCore.Qt.ItemDataRole.UserRole
    scanned = QtCore.Signal()  # a scan's rows are shown (the page reads `rows`)

    def __init__(self, save_root: Path | None, stem: str | None, expected_config: str | None,
                 run_up: Callable[[], bool], parent=None, allow_copy: bool | None = None):
        super().__init__(parent)
        self.allow_copy = copy_enabled() if allow_copy is None else allow_copy
        self.copy_events: queue.SimpleQueue = queue.SimpleQueue()
        self.copying = False
        self.note_after_scan = ""
        self.save_root = save_root
        self.stem = stem
        self.expected_config = expected_config
        self.run_up = run_up
        # Save keys: {(provider, reference): status} for saves the captured key opens.
        self.key_status: Callable[[], dict] | None = None
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.generation = 0
        self.scanning = False
        self.rows: list[sp.Row] = []
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)

        self.running = QtWidgets.QLabel("")
        self.running.setWordWrap(True)
        self.running.setVisible(False)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Save", "Modified", "Size", "Status"])
        self.tree.setMinimumHeight(140)
        self.tree.itemSelectionChanged.connect(self._controls)
        self.tree.itemDoubleClicked.connect(lambda *_: self._double())
        # The page's editor for a gameplay save (Saves > Edit…); None: double-click shows Details.
        self.on_edit: Callable[[sp.Row], None] | None = None
        self.status = QtWidgets.QLabel("")
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.details_btn = QtWidgets.QPushButton("Details")
        self.details_btn.setToolTip("The checks that passed for the chosen save, and its sizes.")
        self.copy_btn = QtWidgets.QPushButton("Copy… (alpha)")
        self.copy_btn.setToolTip("Copy the chosen gameplay save to a new slot, after backing up the save folder.")
        self.copy_btn.setVisible(self.allow_copy)
        self.copy_btn.clicked.connect(self._copy)
        self.details_btn.clicked.connect(self._details)
        self.alpha = QtWidgets.QLabel(save_copy.ALPHA_NOTE)
        self.alpha.setWordWrap(True)
        self.alpha.setVisible(self.allow_copy)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.running)
        lay.addWidget(self.alpha)
        lay.addWidget(self.tree, 1)
        lay.addWidget(self.status)
        self.refresh()

    def set_target(self, save_root: Path | None, stem: str | None, expected_config: str | None,
                   key_status: Callable[[], dict] | None) -> None:
        """What the next scan reads; the page calls this on each of its refreshes."""
        self.save_root, self.stem, self.expected_config = save_root, stem, expected_config
        self.key_status = key_status

    # Scanning

    def refresh(self) -> None:
        self.generation += 1
        gen = self.generation
        up = self.run_up()
        self.running.setText(RUN_UP_NOTE if up else "")
        self.running.setVisible(up)
        if self.save_root is None:
            self.scanning = False
            self.rows = []
            self.tree.clear()
            self.status.setText("No save folder to read.")
            self._controls()
            return
        self.scanning = True
        self.status.setText("Reading the save folder…")
        args = (self.save_root, self.stem, self.expected_config)

        key_status = self.key_status

        def work():
            try:
                rows = scan(*args)
                if key_status is not None:
                    _key_checked(rows, key_status())
                self.events.put((gen, rows, None))
            except Exception as e:  # noqa: BLE001 - shown as a plain failure, never with paths
                self.events.put((gen, [], type(e).__name__))

        threading.Thread(target=work, daemon=True, name="save-list-scan").start()
        self.timer.start(75)
        self._controls()

    def _poll(self) -> None:
        try:
            while True:
                result, error = self.copy_events.get_nowait()
                self._copied(result, error)
        except queue.Empty:
            pass
        try:
            while True:
                gen, rows, error = self.events.get_nowait()
                if gen != self.generation:
                    continue  # an older scan finished after Refresh
                self.scanning = False
                if not self.copying:
                    self.timer.stop()
                self._show(rows, error)
        except queue.Empty:
            pass

    def _show(self, rows: list[sp.Row], error: str | None) -> None:
        self.rows = rows
        self.tree.clear()
        if error:
            self.status.setText(f"Could not read the save folder ({error}).")
            self._controls()
            self.scanned.emit()
            return
        providers = list(dict.fromkeys(r.provider for r in rows))
        for prov in providers:
            parent = self.tree.invisibleRootItem()
            if len(providers) > 1:
                parent = QtWidgets.QTreeWidgetItem([prov])
                self.tree.addTopLevelItem(parent)
                parent.setExpanded(True)
            for kind in (sp.GAMEPLAY, sp.OTHER):
                mine = [i for i, r in enumerate(rows) if r.provider == prov and r.kind == kind]
                if not mine:
                    continue
                group = QtWidgets.QTreeWidgetItem(["Gameplay saves" if kind == sp.GAMEPLAY else "Other data"])
                parent.addChild(group)
                group.setExpanded(kind == sp.GAMEPLAY)
                for i in mine:
                    r = rows[i]
                    item = QtWidgets.QTreeWidgetItem([r.reference, _when(r.mtime), _size(r.payload), r.status])
                    item.setData(0, self.ROLE, i)
                    item.setTextAlignment(2, QtCore.Qt.AlignmentFlag.AlignRight)
                    group.addChild(item)
        for c in range(3):
            self.tree.resizeColumnToContents(c)
        gameplay = sum(r.kind == sp.GAMEPLAY for r in rows)
        if not rows:
            self.status.setText("No game saves yet: the game has not saved in this save folder.")
        else:
            self.status.setText(f"{gameplay} gameplay save(s), {len(rows) - gameplay} other item(s). "
                                "Viewing changes nothing.")
        if self.note_after_scan:
            self.status.setText(self.note_after_scan + "\n" + self.status.text())
            self.note_after_scan = ""
        self._controls()
        self.scanned.emit()

    def gameplay_count(self) -> int:
        return sum(r.kind == sp.GAMEPLAY for r in self.rows)

    # Actions

    def _chosen(self) -> sp.Row | None:
        items = self.tree.selectedItems()
        if not items:
            return None
        i = items[0].data(0, self.ROLE)
        return self.rows[i] if isinstance(i, int) and 0 <= i < len(self.rows) else None

    def _controls(self) -> None:
        row = self._chosen()
        busy = self.scanning or self.copying
        self.details_btn.setEnabled(row is not None)
        self.copy_btn.setEnabled(self.allow_copy and not busy and row is not None and row.source is not None)

    def details_text(self, row: sp.Row) -> str:
        lines = [f"{row.reference}", *row.details]
        if row.mtime is not None:
            lines.append(f"Modified: {_when(row.mtime)}")
        lines.append("A passing check is not proof that the game will load the save.")
        return "\n".join(lines)

    def chosen(self) -> sp.Row | None:
        return self._chosen()

    def _double(self) -> None:
        row = self._chosen()
        if row is not None and row.source is not None and self.on_edit is not None:
            self.on_edit(row)
        else:
            self._details()

    def _details(self) -> None:
        row = self._chosen()
        if row is None:
            return
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Information, "Save details",
                                    self.details_text(row), QtWidgets.QMessageBox.StandardButton.Close, self)
        box.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        box.exec()

    # Copy (alpha, developer flag)

    def ask_copy(self, source: save_copy.Source, label: str | None) -> tuple[int, str | None] | None:
        """The slot and label for a copy, from the form; None if cancelled."""
        form = CopyForm(source, label, self)
        try:
            return form.choice() if form.exec() == QtWidgets.QDialog.DialogCode.Accepted else None
        finally:
            form.deleteLater()

    def confirm_copy(self, row: sp.Row, number: int, new_label: bool) -> bool:
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Warning, "Copy save (alpha)",
                                    review_text(row, number, new_label), parent=self)
        box.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        go = box.addButton("Back up and copy", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is go

    def _copy(self) -> None:
        row = self._chosen()
        if not self.allow_copy or row is None or row.source is None or self.copying:
            return
        if self.run_up():
            self.status.setText("Close the game before copying a save.")
            return
        source: save_copy.Source = row.source
        try:
            token = save_copy.token_of(source)
            label = self._label_of(source)
        except save_copy.CopyRefused as e:
            self.status.setText(str(e))
            return
        if not source.free_numbers():
            self.status.setText(f"No free slot from {save_copy.FIRST_SLOT} to {save_copy.LAST_SLOT}.")
            return
        choice = self.ask_copy(source, label)
        if choice is None:
            return
        number, new_label = choice
        if not self.confirm_copy(row, number, new_label is not None):
            return
        self.copying = True
        self.status.setText("Backing up the save folder and copying…")
        args = (self.save_root, source, token, number, new_label, self.run_up)

        def work():
            try:
                self.copy_events.put((save_copy.copy_slot(*args), None))
            except save_copy.CopyRefused as e:
                self.copy_events.put((None, e))
            except Exception as e:  # noqa: BLE001 - shown as a plain failure, never with paths
                self.copy_events.put((None, save_copy.CopyRefused(f"The copy failed ({type(e).__name__}).")))

        threading.Thread(target=work, daemon=True, name="save-copy").start()
        self.timer.start(75)
        self._controls()

    def _label_of(self, source: save_copy.Source) -> str | None:
        """The source's label text for the form's edit field only (never logged or listed)."""
        parent = os.open(source.provider, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            read = sc.read_file(Path(source.relpath), dir_fd=parent)
        except sc.ContainerError:
            raise save_copy.CopyRefused("The save can no longer be read. Refresh the list.") from None
        finally:
            os.close(parent)
        return save_copy.decode_label(read.prefixes[0][40:296])

    def _copied(self, result: save_copy.Copied | None, error: save_copy.CopyRefused | None) -> None:
        self.copying = False
        if error is not None:
            text = f"Not copied: {error}"
            if error.backup is not None:
                text += f" Backup made before the attempt: {error.backup}"
            self.status.setText(mask_user(text))
            self._controls()
            return
        self.note_after_scan = mask_user(f"Copied to {result.reference}. Backup made first: {result.backup}")
        self.refresh()

    def stop(self) -> None:
        """Drops a scan still running (the page is going away)."""
        if not self.copying:
            self.generation += 1
            self.timer.stop()


def review_text(row: sp.Row, number: int, new_label: bool) -> str:
    return "\n".join([
        f"Copy {row.reference} to Save {number}.",
        "Label: " + ("replaced with the text you typed." if new_label else "kept."),
        "The original save is not changed. Before writing, the launcher backs up the whole save folder, "
        "including files that are not listed here; Restore can take it back.",
        "",
        save_copy.ALPHA_NOTE,
    ])


class CopyForm(QtWidgets.QDialog):
    """Slot number and label for a copy."""

    def __init__(self, source: save_copy.Source, label: str | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Copy save (alpha)")
        note = QtWidgets.QLabel(save_copy.ALPHA_NOTE)
        note.setWordWrap(True)
        self.slot = QtWidgets.QComboBox()
        for n in source.free_numbers():
            self.slot.addItem(f"Save {n}", n)
        self.change_label = QtWidgets.QCheckBox("Change the label" if label is not None
                                                else "Replace the label (the current one cannot be shown)")
        self.label = QtWidgets.QLineEdit(label or "")
        self.label.setMaxLength(save_copy.MAX_LABEL_UNITS)
        self.label.setEnabled(False)
        self.change_label.toggled.connect(self.label.setEnabled)
        self.original = label
        form = QtWidgets.QFormLayout()
        form.addRow("Copy to", self.slot)
        form.addRow(self.change_label)
        form.addRow("Label", self.label)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.next_btn = buttons.addButton("Next…", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(note)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def choice(self) -> tuple[int, str | None]:
        new = self.label.text() if self.change_label.isChecked() else None
        if new is not None and new == self.original:
            new = None  # unchanged text keeps the original bytes
        return self.slot.currentData(), new
