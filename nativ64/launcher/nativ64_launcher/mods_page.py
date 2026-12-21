"""Game > Mods: mods built on VISE, and Villain Wear with its add-on NSFWear (mods.py).

The switch, the source (the VISE this launcher ships, or a folder the player picked) and that folder are stored in
mods.json. With mods on, the next Play loads that VISE: its plugins (.so) and Luau scripts (.luau). Add mod… copies a
plugin, a script or a mod archive into the folder; Remove deletes one; ticking one off moves it into its `.disabled`
folder, VISE's own way. Villain Wear is a choice of its own (Off, On, On with NSFWear), loaded by the runner while
Mods are on; with the VISE choice Off, it loads without VISE. Benchmarks and Prepare never load mods.
"""

from __future__ import annotations

import html
import threading
from pathlib import Path

from PySide6 import QtWidgets
from PySide6.QtCore import Qt, Signal

from . import mods, theme, wear_pictures
from .gui import Label, open_path
from .paths import mask_user

RELEASES = "https://github.com/letilav0/VISE/releases"
ADD_FILTER = "VISE mods (*.so *.luau *.zip *.tar.gz *.tgz *.tar.xz *.tar);;All files (*)"


class ModsPage(QtWidgets.QWidget):
    changed = Signal()  # the mods a run loads changed (the Play page's note follows)
    pictures_progress = Signal(int, int)  # Villain Wear's pictures: bytes so far, in all (from the download's thread)
    pictures_done = Signal(int, str)  # pictures installed, or an error

    # Replaced by tests: wear_pictures.install(home, progress, cancelled).
    install_pictures = staticmethod(wear_pictures.install)

    ABOUT = ("Mods built on <a href=\"https://github.com/letilav0/VISE\">VISE</a>, an open script extender: plugins "
             "and Luau scripts. The launcher includes VISE. Turn Mods on, then add mods with <b>Add mod…</b>: a "
             "plugin (.so), a Luau script (.luau) or a mod's archive. Mods run inside the game, so add only mods you "
             "trust. The launcher also includes <a href=\"https://github.com/Villain-GH/Villain-Wear\">Villain Wear</a>, "
             "an outfit and look studio, with its adult add-on "
             "<a href=\"https://github.com/Villain-GH/NSFWear\">NSFWear</a> as a separate choice. "
             "Benchmarks and Prepare never load mods.")

    def __init__(self, core):
        super().__init__()
        self.core = core
        about = Label(self.ABOUT)
        about.setWordWrap(True)
        about.setTextFormat(Qt.TextFormat.RichText)
        about.setOpenExternalLinks(True)
        self.mode = QtWidgets.QComboBox()
        self.mode.setAccessibleName("Mods")
        self.mode.addItem("Off", False)
        self.mode.addItem("On", True)
        self.mode.activated.connect(self._mode_picked)
        self.source = QtWidgets.QComboBox()
        self.source.setAccessibleName("VISE")
        self.source.activated.connect(self._source_picked)
        self.wear = QtWidgets.QComboBox()
        self.wear.setAccessibleName("Villain Wear")
        self.wear.addItem("Off", mods.WEAR_OFF)
        self.wear.addItem("On", mods.WEAR_ON)
        self.wear.addItem("On, with NSFWear (adult content)", mods.WEAR_NSFW)
        self.wear.activated.connect(self._wear_picked)
        self.wear_note = Label("")
        self.wear_note.setWordWrap(True)
        self.pictures = Label("")
        self.pictures.setWordWrap(True)
        self.pictures.setTextFormat(Qt.TextFormat.RichText)
        self.pictures.setOpenExternalLinks(True)
        self.pictures_btn = QtWidgets.QPushButton("")
        self.pictures_btn.clicked.connect(self._pictures_clicked)
        self._pictures_cancel: threading.Event | None = None
        self._pictures_error = ""
        self.pictures_progress.connect(self._pictures_progress)
        self.pictures_done.connect(self._pictures_finished)
        self.folder = Label("")
        self.folder.setWordWrap(True)
        self.folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.choose = QtWidgets.QPushButton("Choose…")
        self.choose.clicked.connect(self.choose_folder)
        self.open_btn = QtWidgets.QPushButton("Open folder")
        self.open_btn.clicked.connect(lambda: self._folder() and open_path(self._folder()))
        self.bundle = Label("")
        self.bundle.setWordWrap(True)
        self.bundle.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.bundle.setOpenExternalLinks(True)
        self.plugins = self._list("Plugins")
        self.scripts = self._list("Luau scripts")
        self.log_btn = QtWidgets.QPushButton("Open VISE log")
        self.log_btn.setToolTip("vise.log in the VISE folder: what VISE loaded, and why a mod did not start")
        self.log_btn.clicked.connect(lambda: self._folder() and open_path(self._folder() / mods.LOG))
        self.add_btn = QtWidgets.QPushButton("Add mod…")
        self.add_btn.setToolTip("Copy a plugin (.so), a Luau script (.luau) or a mod archive into the VISE folder")
        self.add_btn.clicked.connect(self.add_mod)
        self.remove_btn = QtWidgets.QPushButton("Remove")
        self.remove_btn.setToolTip("Delete the selected plugin or script")
        self.remove_btn.clicked.connect(self.remove_mod)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh)
        self.status = Label("")
        self.status.setWordWrap(True)

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(self.mode)
        mode_row.addStretch(1)
        folder_row = QtWidgets.QHBoxLayout()
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(self.choose)
        folder_row.addWidget(self.open_btn)
        form = self.form = QtWidgets.QFormLayout()
        form.addRow("<b>Mods</b>", mode_row)
        form.addRow("<b>VISE</b>", self.source)
        form.addRow("<b>Folder</b>", folder_row)
        form.addRow("", self.bundle)
        wear_row = QtWidgets.QHBoxLayout()
        wear_row.addWidget(self.wear)
        wear_row.addStretch(1)
        form.addRow("<b>Villain Wear</b>", wear_row)
        form.addRow("", self.wear_note)
        pictures_row = QtWidgets.QHBoxLayout()
        pictures_row.addWidget(self.pictures, 1)
        pictures_row.addWidget(self.pictures_btn)
        self.pictures_row = form.rowCount()
        form.addRow("<b>Item pictures</b>", pictures_row)
        lists = QtWidgets.QHBoxLayout()
        for title, widget in (("Plugins (.so)", self.plugins), ("Luau scripts (.luau)", self.scripts)):
            box = QtWidgets.QGroupBox(title)
            QtWidgets.QVBoxLayout(box).addWidget(widget)
            lists.addWidget(box)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.add_btn)
        bar.addWidget(self.remove_btn)
        bar.addWidget(self.status, 1)
        bar.addWidget(self.refresh_btn)
        bar.addWidget(self.log_btn)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(about)
        lay.addLayout(form)
        lay.addLayout(lists, 1)
        lay.addLayout(bar)
        self.refresh()

    def _list(self, name: str) -> QtWidgets.QListWidget:
        w = QtWidgets.QListWidget()
        w.setAccessibleName(name)
        w.itemChanged.connect(self._item_changed)
        w.itemSelectionChanged.connect(lambda: self._selection_changed(w))
        return w

    def _selection_changed(self, widget: QtWidgets.QListWidget) -> None:
        if widget.selectedItems():
            other = self.scripts if widget is self.plugins else self.plugins
            other.blockSignals(True)
            other.clearSelection()
            other.blockSignals(False)
        self.remove_btn.setEnabled(self._selected() is not None)

    def _selected(self) -> tuple[str, str] | None:
        for widget in (self.plugins, self.scripts):
            for row in widget.selectedItems():
                kind = row.data(Qt.ItemDataRole.UserRole)
                if kind:
                    return kind, row.text()
        return None

    def _own(self) -> Path:
        return mods.mods_home(self.core.paths.data)

    def _shipped(self) -> mods.Shipped | None:
        return mods.shipped(self.core.paths.runner_binary).get("vise")

    def _settings(self) -> mods.Settings:
        return mods.read(self.core.paths.config)

    def _folder(self) -> Path | None:
        return self._settings().folder_in(self._own())

    def _save(self, changes: dict) -> None:
        try:
            mods.write(self.core.paths.config, changes)
        except (mods.ModsError, OSError) as e:
            self._say(str(e), theme.ORANGE)
        self.core.paths.vise = mods.enabled_folder(self.core.paths.config, self._own())
        self.core.paths.wear = mods.wear_mods(self.core.paths.config)
        self.changed.emit()
        self.refresh()

    def _say(self, text: str, color: str = "") -> None:
        self.status.setText(mask_user(text))
        self.status.setStyleSheet(f"color: {color}" if color else "")

    def refresh(self) -> None:
        s = self._settings()
        self.mode.setCurrentIndex(1 if s.on else 0)
        self.mode.setEnabled(s.writable)
        shipped = self._shipped()
        self.wear.setCurrentIndex(self.wear.findData(s.wear))
        self.wear.setEnabled(s.writable)
        self.wear_note.setText(self._wear_note(s))
        self._pictures_refresh()
        self.source.blockSignals(True)
        self.source.clear()
        self.source.addItem(f"Included (VISE {shipped.version})" if shipped else "Included", mods.BUNDLED)
        self.source.addItem("My own VISE folder", mods.FOLDER)
        self.source.addItem("Off (Villain Wear only)", mods.NONE)
        self.source.setCurrentIndex(self.source.findData(s.source))
        self.source.setEnabled(s.writable)
        self.source.blockSignals(False)
        self.choose.setVisible(s.source == mods.FOLDER)
        self.form.setRowVisible(2, s.source != mods.NONE)  # the Folder row
        self.choose.setEnabled(s.writable)
        folder = s.folder_in(self._own())
        if s.source == mods.BUNDLED and folder and not (folder / mods.CORE).is_file():
            self.folder.setText(mask_user(str(folder)) + (" (set up when you turn Mods on)" if shipped else ""))
        else:
            self.folder.setText(mask_user(str(folder)) if folder else "No folder chosen.")
        self.open_btn.setEnabled(bool(folder and folder.is_dir()))
        self.log_btn.setEnabled(bool(folder and (folder / mods.LOG).is_file()))
        if s.note:
            self._say(s.note, theme.ORANGE)
        b = mods.inspect(folder) if folder else None
        if s.source == mods.NONE:
            self.bundle.setText("VISE is off: its plugins and scripts do not load. Villain Wear still loads while Mods "
                                "are on.")
            self.bundle.setStyleSheet("")
        elif s.source == mods.BUNDLED and folder and not (folder / mods.CORE).is_file():
            b = None
            self.bundle.setText("Turn Mods on to set up the included VISE." if shipped else
                                "This launcher was built without VISE. Choose My own VISE folder, with VISE's "
                                f"<a href=\"{RELEASES}\">Linux runner bundle</a> extracted in it.")
            self.bundle.setStyleSheet("" if shipped else f"color: {theme.ORANGE}")
        elif b is None:
            self.bundle.setText(f"Pick the folder you extracted VISE's <a href=\"{RELEASES}\">Linux runner bundle</a> to.")
            self.bundle.setStyleSheet("")
        else:
            facts = (f"VISE {b.version or '(version unknown)'}"
                     + (f" for game build {b.target_build}" if b.target_build else "")
                     + (". Loads at the next Play." if s.on and b.usable else
                        ". Turn Mods on to load it." if b.usable else "."))
            lines = [facts] + b.problems + b.notes
            self.bundle.setText(mask_user("\n".join(lines)))
            self.bundle.setStyleSheet(f"color: {theme.ORANGE}" if b.problems else "")
        items = b.items if b and not b.problems else []
        for widget, kind in ((self.plugins, "plugins"), (self.scripts, "scripts")):
            widget.blockSignals(True)
            widget.clear()
            for item in (i for i in items if i.kind == kind):
                row = QtWidgets.QListWidgetItem(item.name)
                row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                row.setCheckState(Qt.CheckState.Checked if item.on else Qt.CheckState.Unchecked)
                row.setData(Qt.ItemDataRole.UserRole, kind)
                widget.addItem(row)
            if not widget.count():
                widget.addItem("(none)" if b and not b.problems else "")
            widget.blockSignals(False)
        self.add_btn.setEnabled(bool(b and b.usable))
        self.remove_btn.setEnabled(self._selected() is not None)

    def _wear_note(self, s: mods.Settings) -> str:
        all_shipped = mods.shipped(self.core.paths.runner_binary)
        wear, nsfw = all_shipped.get(mods.WEAR), all_shipped.get(mods.NSFWEAR)
        if not wear:
            return "This launcher was built without Villain Wear."
        text = (f"Villain Wear {wear.version}"
                + (f" and NSFWear {nsfw.version}" if nsfw and s.wear == mods.WEAR_NSFW else "")
                + ": change outfits, hair, face and body in game. F5 (or RB, then D-pad Left) opens its studio.")
        if s.wear != mods.WEAR_OFF and not s.on:
            text += " Turn Mods on to load it."
        return text

    def _pictures_refresh(self) -> None:
        self.form.setRowVisible(self.pictures_row, mods.WEAR in mods.shipped(self.core.paths.runner_binary))
        if self._pictures_cancel is not None:
            return  # the download's progress keeps the row
        home = self._own()
        if wear_pictures.installed(home):
            n = wear_pictures.count(home)
            text, button = (f"{n:,} pictures of clothes and accessories for Villain Wear's studio." if n else
                            "Villain Wear's studio has its pictures of clothes and accessories."), "Remove pictures"
        else:
            text = ("Pictures of clothes and accessories for Villain Wear's studio, from its "
                    f"<a href=\"{wear_pictures.UPSTREAM}\">asset repository</a>: a "
                    f"{wear_pictures.SIZE // 1_000_000} MB download, 19 MB on disk. Without them the studio shows "
                    "icons.")
            button = "Download pictures"
        if self._pictures_error:
            text = f"<span style=\"color: {theme.ORANGE}\">{html.escape(self._pictures_error)}</span> " + text
        self.pictures.setText(text)
        self.pictures_btn.setText(button)
        self.pictures_btn.setEnabled(True)

    def _pictures_clicked(self) -> None:
        if self._pictures_cancel is not None:
            self._pictures_cancel.set()
            self.pictures_btn.setEnabled(False)
            return
        home = self._own()
        self._pictures_error = ""
        if wear_pictures.installed(home):
            buttons = QtWidgets.QMessageBox.StandardButton
            if QtWidgets.QMessageBox.question(self, "Remove pictures?",
                                              "Delete Villain Wear's item pictures? You can download them again.",
                                              buttons.Yes | buttons.Cancel, buttons.Cancel) == buttons.Yes:
                wear_pictures.remove(home)
            self._pictures_refresh()
            return
        cancel = self._pictures_cancel = threading.Event()
        self.pictures.setText("Downloading…")
        self.pictures_btn.setText("Cancel")

        def work() -> None:
            try:
                n = self.install_pictures(home, lambda done, total: self.pictures_progress.emit(done, total),
                                          cancel.is_set)
                self.pictures_done.emit(n, "")
            except wear_pictures.Cancelled:
                self.pictures_done.emit(0, "")
            except (wear_pictures.PicturesError, OSError) as e:
                self.pictures_done.emit(0, str(e) or type(e).__name__)

        threading.Thread(target=work, daemon=True, name="wear-pictures").start()

    def _pictures_progress(self, done: int, total: int) -> None:
        if self._pictures_cancel is None or self._pictures_cancel.is_set():
            return
        total = total or wear_pictures.SIZE
        self.pictures.setText(f"Downloading… {done // 1_000_000} of {total // 1_000_000} MB")

    def _pictures_finished(self, _count: int, error: str) -> None:
        self._pictures_cancel = None
        self._pictures_error = mask_user(error)
        self._pictures_refresh()

    def _wear_picked(self, _index: int) -> None:
        self._say("")
        self._save({"wear": self.wear.currentData()})
        if self._settings().on:
            self._set_up()

    def _mode_picked(self, _index: int) -> None:
        on = bool(self.mode.currentData())
        s = self._settings()
        if on and s.source == mods.FOLDER and not s.chosen:
            self._say("Choose the VISE folder first.", theme.ORANGE)
            if not self.choose_folder():
                self.refresh()
                return
        self._say("")
        self._save({"vise_on": on})
        if on:
            self._set_up()

    def _set_up(self) -> None:
        """Copies the included VISE into the player's folder, or refreshes it (Core.install_mods does so at each Play
        too)."""
        if note := self.core.install_mods():
            self._say(note, theme.ORANGE)
        self.refresh()

    def _source_picked(self, _index: int) -> None:
        source = self.source.currentData()
        if source == mods.FOLDER and not self._settings().chosen and not self.choose_folder():
            self.refresh()
            return
        self._save({"vise_source": source})
        if self._settings().on:
            self._set_up()

    def add_mod(self) -> list[str]:
        folder = self._folder()
        if not folder:
            return []
        picked, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add VISE mods", str(self.core.paths.home), ADD_FILTER)
        added: list[str] = []
        for name in picked:
            try:
                added += mods.add(folder, Path(name))
            except (mods.ModsError, OSError) as e:
                self._say(str(e), theme.ORANGE)
                self.refresh()
                return added
        if added:
            self._say(f"Added {', '.join(added)}. "
                      + ("Loads at the next Play." if self._settings().on else "Turn Mods on to load it."))
        self.refresh()
        return added

    def remove_mod(self) -> None:
        folder, picked = self._folder(), self._selected()
        if not folder or not picked:
            return
        kind, name = picked
        buttons = QtWidgets.QMessageBox.StandardButton
        if QtWidgets.QMessageBox.question(self, "Remove mod?", f"Delete {name} from the VISE folder?",
                                          buttons.Yes | buttons.Cancel, buttons.Cancel) != buttons.Yes:
            return
        try:
            mods.remove(folder, kind, name)
            self._say(f"Removed {name}.")
        except mods.ModsError as e:
            self._say(str(e), theme.ORANGE)
        self.refresh()

    def choose_folder(self) -> bool:
        start = str(self._folder() or self.core.paths.home)
        picked = QtWidgets.QFileDialog.getExistingDirectory(self, "VISE folder (its Linux runner bundle)", start)
        if not picked:
            return False
        folder = Path(picked)
        b = mods.inspect(folder)
        self._say("" if b.usable else "This folder cannot be loaded yet: see VISE above.",
                  "" if b.usable else theme.ORANGE)
        self._save({"vise_dir": str(folder), "vise_source": mods.FOLDER})
        return True

    def _item_changed(self, row: QtWidgets.QListWidgetItem) -> None:
        folder = self._folder()
        kind = row.data(Qt.ItemDataRole.UserRole)
        if not folder or not kind:
            return
        on = row.checkState() == Qt.CheckState.Checked
        try:
            mods.toggle(folder, kind, row.text(), on)
            self._say(f"{row.text()} {'on' if on else 'off'} from the next Play.")
        except mods.ModsError as e:
            self._say(str(e), theme.ORANGE)
        self.refresh()
