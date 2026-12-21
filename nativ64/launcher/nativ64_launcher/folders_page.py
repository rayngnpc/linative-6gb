"""Maintenance > Folders: the vkx pipeline cache, the drivers' shader caches and the run logs.

Each row shows the folder in use (paths masked), where the choice comes from, how much the
role's files take (measured in a thread) and the free space. Choose… and Use default open a
review first; the copy runs in a thread with a Cancel button, and nothing switches until every
copied file is checked."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt, Signal

from . import folders as fo
from .gui import Label, human_size, open_path, run_in_thread
from .paths import mask_user

MODE_LABELS = {
    fo.COPY: "Copy the files there, then switch (the old copy stays until you remove it)",
    fo.EMPTY: "Start empty there (the old files stay where they are)",
    fo.EXISTING: "Use what is already there",
}
SAVES_MODE_LABELS = {
    fo.EMPTY: "Start with no saves there (your saves stay where they are)",
    fo.EXISTING: "Use the saves already there",
}
BUSY = "Close the game and wait for Prepare to finish before changing folders."


class Signals(QtCore.QObject):
    sized = Signal(int, str, object, object)  # generation, key, bytes, free
    planned = Signal(object, object)  # Plan or None, error text
    progress = Signal(object, object)  # done, total
    applied = Signal(str, str)  # key, message


class ReviewDialog(QtWidgets.QDialog):
    """Old → new, what would be copied, the choices. Cancel is the default button."""

    def __init__(self, plan: fo.Plan, parent=None):
        super().__init__(parent)
        r = fo.role(plan.key)
        self.setWindowTitle(f"{r.label}: review")
        lay = QtWidgets.QVBoxLayout(self)
        where = "the default folder" if plan.to_default else "a new folder"
        head = f"Use {where} for the saves." if plan.key == "saves" else f"Move the {r.label.lower()} to {where}."
        text = (f"{head}\n\n"
                f"Now: {mask_user(str(plan.source)) if plan.source else '(none)'}\n"
                f"New: {mask_user(str(plan.target))}\n\n")
        if plan.key == "saves":
            text += "Saves are never moved or copied. Only the folder the game uses changes."
        elif plan.entries:
            text += f"To copy: {plan.count} files, {human_size(plan.size)}."
        else:
            text += "There is nothing to copy."
        for note in plan.notes:
            text += "\n" + mask_user(note)
        info = QtWidgets.QLabel(text)
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.PlainText)
        lay.addWidget(info)
        self.choices: dict[str, QtWidgets.QRadioButton] = {}
        for mode in plan.modes:
            b = QtWidgets.QRadioButton(SAVES_MODE_LABELS[mode] if plan.key == "saves" else MODE_LABELS[mode])
            self.choices[mode] = b
            lay.addWidget(b)
        if plan.modes:
            self.choices[plan.modes[0]].setChecked(True)
        buttons = QtWidgets.QDialogButtonBox()
        self.apply_btn = buttons.addButton("Apply", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        cancel.setDefault(True)
        self.apply_btn.setEnabled(bool(plan.modes))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def mode(self) -> str | None:
        return next((m for m, b in self.choices.items() if b.isChecked()), None)


class FoldersPage(QtWidgets.QWidget):
    def __init__(self, core, run_up=None):
        super().__init__()
        self.core = core
        self.run_up = run_up or core.run_up
        self.signals = Signals()
        self.signals.sized.connect(self._sized)
        self.signals.planned.connect(self._planned)
        self.signals.progress.connect(self._progress)
        self.signals.applied.connect(self._applied)
        self.cancel = threading.Event()
        self.generation = 0
        self.busy = False
        self.pending_key = ""
        intro = Label("Where the launcher keeps its larger files and where the game keeps its saves. Changing a "
                      "cache or log folder copies the files there and checks each copy before it switches. "
                      "Changing the saves folder never moves or copies saves: the game uses that folder from "
                      "the next run. Your settings are not moved.")
        intro.setWordWrap(True)
        self.grid = QtWidgets.QGridLayout()
        self.rows: dict[str, dict] = {}
        for i, r in enumerate(fo.ROLES):
            name = Label(f"<b>{r.label}</b>")
            name.setToolTip(r.about)
            path = Label("")
            path.setTextFormat(Qt.TextFormat.PlainText)
            path.setWordWrap(True)
            path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            source = Label("")
            size = Label("…")
            choose = QtWidgets.QPushButton("Choose…")
            opener = QtWidgets.QPushButton("Open folder")
            reset = QtWidgets.QPushButton("Use default")
            old = QtWidgets.QPushButton("Remove old copy…")
            choose.clicked.connect(lambda _=False, k=r.key: self.choose(k))
            opener.clicked.connect(lambda _=False, k=r.key: self._open(k))
            reset.clicked.connect(lambda _=False, k=r.key: self.start_plan(k, None))
            old.clicked.connect(lambda _=False, k=r.key: self.remove_old(k))
            self.grid.addWidget(name, i * 2, 0)
            self.grid.addWidget(source, i * 2, 1)
            self.grid.addWidget(size, i * 2, 2)
            line = QtWidgets.QHBoxLayout()
            for b in (choose, opener, reset, old):
                line.addWidget(b)
            self.grid.addLayout(line, i * 2, 3)
            self.grid.addWidget(path, i * 2 + 1, 0, 1, 4)
            self.rows[r.key] = dict(path=path, source=source, size=size, choose=choose, open=opener,
                                    reset=reset, old=old, folder=None)
        self.grid.setColumnStretch(0, 1)
        self.status = Label("")
        self.status.setWordWrap(True)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.hide()
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel.set)
        self.cancel_btn.hide()
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.status, 1)
        bar.addWidget(self.progress_bar)
        bar.addWidget(self.cancel_btn)
        bar.addWidget(self.refresh_btn)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(self.grid)
        self.stretch_at = lay.count()
        lay.addStretch(1)
        lay.addLayout(bar)
        self.refresh()

    def add_section(self, title: str, widget: QtWidgets.QWidget) -> QtWidgets.QGroupBox:
        """Another tool shown on this page under the folders (the game files check), in its own box."""
        box = QtWidgets.QGroupBox(title)
        inner = QtWidgets.QVBoxLayout(box)
        inner.addWidget(widget)
        lay = self.layout()
        # An empty row between the folders and the box.
        lay.insertSpacing(self.stretch_at, self.fontMetrics().lineSpacing())
        self.stretch_at += 1
        lay.insertWidget(self.stretch_at, box, 1)
        lay.takeAt(self.stretch_at + 1)  # the stretch: the box takes the room now
        self.stretch_at += 1
        return box

    # What each row shows

    def _env(self) -> dict:
        return dict(os.environ)

    def describe(self, key: str) -> tuple[Path | None, str, bool]:
        """(folder in use, source, can change here). Extra variables win over this page."""
        paths = self.core.paths
        c = self.core.compose()
        if key == "vkx_store":
            folder = self.core.vkx_pipeline_cache()
            var = "NATIV64_VKX_PIPELINE_CACHE"
            extra = c.source.get(var) == "extra"
        elif key == "textures":
            from .inflate_store import DIR_VAR
            folder = self.core.texture_store().folder
            extra = c.source.get(DIR_VAR) == "extra"
        elif key == "drivers":
            folder = paths.driver_caches
            extra = any(c.source.get(v) == "extra" for v in ("__GL_SHADER_DISK_CACHE_PATH", "MESA_SHADER_CACHE_DIR"))
        elif key == "saves":
            folder = paths.saves
            extra = any(c.source.get(v) == "extra" for v in ("NATIV64_SAVE_DIR", "XDG_DATA_HOME"))
            if extra:
                try:
                    folder = self.core.save_root(c)
                except ValueError:
                    pass
        else:
            folder, extra = paths.runs, False
        if extra:
            return folder, "Extra variables", False
        if folder is None:
            return None, "Off", False
        return folder, "Custom" if paths.folders.get(key) else "Default", True

    def refresh(self) -> None:
        self.core.paths.folders = fo.custom_folders(self.core.paths.config)
        self.generation += 1
        gen = self.generation
        stopped = not self.busy_now()
        settings = fo.read(self.core.paths.config)
        running = self._running_dir()
        for key, row in self.rows.items():
            folder, source, changeable = self.describe(key)
            row["folder"] = folder
            row["path"].setText(str(folder) if folder else "(off)")
            row["source"].setText(source)
            row["size"].setText("…")
            ok = changeable and stopped and not self.busy and settings.writable
            row["choose"].setEnabled(ok)
            row["reset"].setEnabled(ok and bool(self.core.paths.folders.get(key)))
            row["open"].setEnabled(bool(folder) and folder.is_dir())
            row["old"].setVisible(fo.old_copy(self.core.paths, key) is not None)
            row["old"].setEnabled(stopped and not self.busy)
            if source == "Extra variables":
                row["choose"].setToolTip("Set in the Extra variables. Remove it there to choose a folder here.")
            else:
                row["choose"].setToolTip("")

            def measure(key=key, folder=folder):
                size = fo.size_of(key, folder, running)
                try:
                    free = fo.free_space(folder) if folder else None
                except OSError:
                    free = None
                self.signals.sized.emit(gen, key, size, free)
            run_in_thread(measure)
        if not self.busy:
            self.status.setText(settings.note or (BUSY if not stopped else "") or self.saves_note())

    def saves_note(self) -> str:
        """Plain words when the chosen saves folder is empty and the default one has saves."""
        paths = self.core.paths
        chosen = paths.folders.get("saves")
        if chosen and not fo.has_saves(chosen) and fo.has_saves(paths.default_saves):
            return (f"The saves folder {mask_user(str(chosen))} has no saves yet. Your earlier saves are still in "
                    f"{mask_user(str(paths.default_saves))}; nothing was moved.")
        return ""

    def _sized(self, gen: int, key: str, size, free) -> None:
        if gen != self.generation:
            return
        text = human_size(size or 0)
        if free is not None:
            text += f" ({human_size(free)} free)"
        self.rows[key]["size"].setText(text)

    def busy_now(self) -> bool:
        try:
            return bool(self.run_up()) or self.core.preparer.running()
        except Exception:
            return True

    def _running_dir(self) -> str | None:
        try:
            rec = self.core.current_run()
        except Exception:
            return None
        return rec.dir if rec else None

    def _open(self, key: str) -> None:
        folder = self.rows[key]["folder"]
        if folder and folder.is_dir():
            open_path(folder)

    # Changing a folder

    def choose(self, key: str) -> None:
        start = self.rows[key]["folder"]
        picked = QtWidgets.QFileDialog.getExistingDirectory(
            self, f"Choose a folder for the {fo.role(key).label.lower()}",
            str(start.parent if start else Path.home()))
        if picked:
            self.start_plan(key, picked)

    def start_plan(self, key: str, picked: str | None) -> None:
        if self.busy:
            return
        if self.busy_now():
            self.status.setText(BUSY)
            return
        try:
            chosen = fo.check_text(picked) if picked is not None else None
        except fo.FoldersError as e:
            self.status.setText(str(e))
            return
        self.busy = True
        self.pending_key = key
        self.status.setText("Checking what is there…")
        paths, env, running = self.core.paths, self._env(), self._running_dir()

        def work():
            try:
                self.signals.planned.emit(fo.plan(key, chosen, paths, env, running), None)
            except (fo.FoldersError, OSError) as e:
                self.signals.planned.emit(None, str(e))
        run_in_thread(work)

    def review(self, plan: fo.Plan) -> str | None:
        dialog = ReviewDialog(plan, self)
        return dialog.mode() if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted else None

    def _planned(self, plan, error) -> None:
        self.busy = False
        if plan is None:
            self.status.setText(mask_user(error or "Could not check that folder."))
            self.refresh()
            return
        self.status.setText("")
        mode = self.review(plan)
        if mode:
            self.apply(plan, mode)
        else:
            self.refresh()

    def apply(self, plan: fo.Plan, mode: str, wait: bool = False) -> None:
        if self.busy_now():
            self.status.setText(BUSY)
            return
        self.busy = True
        self.cancel.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(mode == fo.COPY)
        self.cancel_btn.setVisible(mode == fo.COPY)
        self.status.setText("Copying…" if mode == fo.COPY else "Switching…")
        for row in self.rows.values():
            for b in ("choose", "reset", "old"):
                row[b].setEnabled(False)
        expect = fo.read(self.core.paths.config).generation
        paths, running = self.core.paths, self._running_dir()

        def poll():
            if self.cancel.is_set():
                raise fo.Cancelled("Cancelled. The old folder is still in use.")

        def work():
            try:
                fo.execute(plan, mode, paths, running=running, expect=expect, poll=poll,
                           progress=lambda d, t: self.signals.progress.emit(d, t))
                where = "the default folder" if plan.to_default else mask_user(str(plan.target))
                msg = f"The {fo.role(plan.key).label.lower()} now use {where}."
                if fo.old_copy(paths, plan.key) is not None:
                    msg += " The old copy is still there: remove it when you no longer need it."
            except (fo.FoldersError, OSError) as e:
                msg = mask_user(str(e))
            self.signals.applied.emit(plan.key, msg)
        if wait:
            work()
        else:
            run_in_thread(work)

    def _progress(self, done, total) -> None:
        if total:
            self.progress_bar.setValue(int(1000 * done / total))
            self.status.setText(f"Copying… {human_size(done)} of {human_size(total)}")

    def _applied(self, key: str, message: str) -> None:
        self.busy = False
        self.progress_bar.hide()
        self.cancel_btn.hide()
        self.refresh()
        self.status.setText(message)

    def remove_old(self, key: str, confirm: bool = True, wait: bool = False) -> None:
        found = fo.old_copy(self.core.paths, key)
        if found is None or self.busy:
            self.refresh()
            return
        if self.busy_now():
            self.status.setText(BUSY)
            return
        folder, names, size = found
        if confirm:
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("Delete the old copy?")
            box.setText(f"Delete the old copy of the {fo.role(key).label.lower()} in\n{mask_user(str(folder))}?\n\n"
                        f"{len(names)} items, about {human_size(size)}. Only what was copied away is deleted.")
            yes = box.addButton("Delete", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
            no = box.addButton(QtWidgets.QMessageBox.StandardButton.No)
            box.setDefaultButton(no)
            box.exec()
            if box.clickedButton() is not yes:
                return
        self.busy = True
        self.status.setText("Deleting the old copy…")
        paths, current = self.core.paths, self.rows[key]["folder"]

        def work():
            try:
                n = fo.remove_old_copy(paths, key, current)
                msg = f"Removed {n} items of the old copy."
            except (fo.FoldersError, OSError) as e:
                msg = mask_user(str(e))
            self.signals.applied.emit(key, msg)
        if wait:
            work()
        else:
            run_in_thread(work)
