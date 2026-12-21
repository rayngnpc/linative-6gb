"""The launcher window and its pages."""

from __future__ import annotations

import html
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from . import WINDOW_TITLE, autosetup, card_policy, checksums, dependencies, desktop, history, saves, theme, ziplogs
from . import core as core_mod
from . import prepare as prep
from .card_policy import dlss_fg_modes
from .compose import ANR_MODES, VKX_CUSTOM_ONLY, VKX_DLSS_SWITCHES
from .core import Core, PAD_PREFERENCE, picker_rows
from .issue_report import ReportDialog
from .larp_saves import Importer, Title
from .updates import StartupCheck, UpdateCard, release_url
from .save_export import Exporter
from .save_import_dialog import ExportDialog, ImportDialog, TransferDialog
from .save_list import SaveList
from .paths import mask_user, write_game_dir
from .runs import RunError, RunRecord

README = Path(__file__).resolve().parents[3] / "README.md"
try:
    PROJECT_URL = Path(__file__).with_name("release-site.txt").read_text(encoding="utf-8").strip()
except OSError:
    PROJECT_URL = ""

TAIL_START = 512 << 10  # bytes of an existing log read when following it
TAIL_MOST = 4 << 20  # most bytes read a tick; beyond, jump ahead
TAIL_LINES = 40
PLAYER_SIZE = (1200, 780)


class Label(QtWidgets.QLabel):
    """A label whose text never shows the user's name in a path (`mask_user`)."""

    def __init__(self, text: str = "", *args):
        super().__init__(mask_user(text), *args)

    def setText(self, text: str) -> None:
        super().setText(mask_user(text))


class StatusLabel(Label):
    """A small coloured tag: seafoam for ok, coral for missing, amber for anything to look at."""

    def __init__(self, text: str = "", *args):
        super().__init__(text, *args)

    def _palette(self, key: str) -> tuple[str, str, str]:
        if key == "ok":
            return theme.SIG_MINT, theme.OK_BG, theme.OK_LINE
        if key == "missing":
            return theme.SIG_BAD, theme.DANGER_BG, theme.DANGER_LINE
        return theme.SIG_WARN, theme.WARN_BG, theme.WARN_LINE

    def refresh_style(self) -> None:
        text = self.text()
        if not text:
            self.setStyleSheet("")
            return
        key = "ok" if text in {"ok", "saved"} else text
        color, bg, border = self._palette(key)
        self.setStyleSheet(f"color: {color}; background: {bg}; border: 1px solid {border};"
                           f" font-size: 8.5pt; letter-spacing: 0.3px;"
                           f" border-radius: {theme.TAG_RADIUS}px; padding: 2px 8px; font-weight: 600")

    def setText(self, text: str) -> None:
        super().setText(text)
        self.refresh_style()


class TextView(QtWidgets.QPlainTextEdit):
    """A read-only text box (log lines, differences) that masks paths the same way."""

    def setPlainText(self, text: str) -> None:
        super().setPlainText(mask_user(text))


def fixed_font() -> QtGui.QFont:
    return QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)


def open_path(path: Path) -> None:
    try:
        subprocess.Popen(["xdg-open", str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        pass


def human_size(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


WORKER = "launcher-worker"  # the name of run_in_thread's threads (the tests wait for them)


def run_in_thread(fn, *args) -> threading.Thread:
    t = threading.Thread(target=fn, args=args, daemon=True, name=WORKER)
    t.start()
    return t


class Bridge(QtCore.QObject):
    """Signals emitted from worker threads, delivered in the window's thread."""
    history_row = Signal(int, object)
    history_done = Signal(int)
    check_done = Signal(int, str)
    run_summary = Signal(object)
    files_progress = Signal(int, int, str)
    files_done = Signal(object, str)


# Settings


def fill_card_picker(combo, core):
    switch = core.table.by_id("card")
    with QtCore.QSignalBlocker(combo):
        combo.clear()
        combo.addItem(f"Automatic: {core.paths.card_name(switch.default)}", None)
        for choice in switch.choices:
            name = core.paths.card_name(choice.value)
            combo.addItem(f"{choice.label}: {name}" if name != choice.label else name, choice.value)
        pinned = core.store.own().values.get("card")
        combo.setCurrentIndex(max(0, combo.findData(pinned)) if pinned else 0)


class SettingsPage(QtWidgets.QWidget):
    changed = Signal()
    preset_changed = Signal()

    def __init__(self, core: Core):
        super().__init__()
        self.core = core
        self.combos: dict[str, QtWidgets.QComboBox] = {}
        # Each switch's widgets and each section's box with its switches (some hide for a card).
        self.rows: dict[str, list[QtWidgets.QWidget]] = {}
        self.section_boxes: list[tuple[QtWidgets.QGroupBox, list]] = []
        self._stamp = None
        self.pad_inventory = ""

        self.tabs = QtWidgets.QTabWidget()
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(self.tabs)
        self.graphics_sections = {}
        pages = {}
        for pid, label in core.table.pages:
            scroll = QtWidgets.QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            panel = QtWidgets.QWidget()
            scroll.setWidget(panel)
            layout = QtWidgets.QVBoxLayout(panel)
            pages[pid] = layout
            self.tabs.addTab(scroll, label)
            switches = [s for s in core.table.switches if s.page == pid]
            for section in dict.fromkeys(s.section for s in switches):
                box = QtWidgets.QGroupBox(section or label)
                if pid == "graphics":
                    self.graphics_sections[section] = box
                grid = QtWidgets.QGridLayout(box)
                grid.setColumnStretch(1, 1)
                layout.addWidget(box)
                row = 0
                for switch in switches:
                    if switch.section == section:
                        row = self._add_switch(grid, row, switch)
                self.section_boxes.append((box, [s for s in switches if s.section == section]))

        extra_box = QtWidgets.QGroupBox("Extra variables")
        ev = QtWidgets.QVBoxLayout(extra_box)
        self.extra = QtWidgets.QLineEdit()
        self.extra.setPlaceholderText("VAR=value VAR2=value (-u VAR unsets)")
        self.extra.setFont(fixed_font())
        self.extra.editingFinished.connect(self._extra_done)
        note = Label("Applied last. Card restrictions still apply to shaders. Input variables stay unset.")
        note.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        ev.addWidget(self.extra)
        ev.addWidget(note)
        self.errors = Label()
        self.errors.setWordWrap(True)
        ev.addWidget(self.errors)
        advanced = pages["advanced"]
        advanced.insertWidget(0, extra_box)
        self.tools = QtWidgets.QHBoxLayout()
        advanced.addLayout(self.tools)
        profiles = pages["profiles"]
        pbox = QtWidgets.QGroupBox("Presets")
        pg = QtWidgets.QGridLayout(pbox)
        self.preset = QtWidgets.QComboBox()
        self.load_btn = QtWidgets.QPushButton("Load")
        self.save_btn = QtWidgets.QPushButton("Save current as…")
        self.del_btn = QtWidgets.QPushButton("Delete")
        self.rename_btn = QtWidgets.QPushButton("Rename…")
        self.export_btn = QtWidgets.QPushButton("Export…")
        self.import_btn = QtWidgets.QPushButton("Import…")
        self.load_btn.clicked.connect(self._load_preset)
        self.save_btn.clicked.connect(self._save_preset)
        self.del_btn.clicked.connect(self._delete_preset)
        self.rename_btn.clicked.connect(self._rename_preset)
        self.export_btn.clicked.connect(self._export_preset)
        self.import_btn.clicked.connect(self._import_preset)
        self.preset.currentIndexChanged.connect(lambda _i: self._preset_buttons())
        pg.addWidget(self.preset, 0, 0, 1, 2)
        pg.addWidget(self.load_btn, 0, 2)
        pg.addWidget(self.save_btn, 1, 0, 1, 2)
        pg.addWidget(self.del_btn, 1, 2)
        pg.addWidget(self.rename_btn, 2, 0)
        pg.addWidget(self.export_btn, 2, 1)
        pg.addWidget(self.import_btn, 2, 2)
        self.profile_list = Label()
        self.profile_list.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        pg.addWidget(self.profile_list, 3, 0, 1, 3)
        self.profile_about = Label()
        self.profile_about.setWordWrap(True)
        pg.addWidget(self.profile_about, 4, 0, 1, 3)
        profiles.addWidget(pbox)
        self.defaults_btn = QtWidgets.QPushButton("Back to defaults")
        self.defaults_btn.clicked.connect(self._defaults)
        profiles.addWidget(self.defaults_btn)
        diff_label = Label("<b>Next run differs from the defaults in</b>")
        advanced.addWidget(diff_label)
        self.diff = TextView()
        self.diff.setReadOnly(True)
        self.diff.setFont(fixed_font())
        self.diff.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        advanced.addWidget(self.diff, 1)
        files = Label(f"Settings: {core.paths.own_settings}")
        files.setWordWrap(True)
        files.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        files.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        advanced.addWidget(files)
        for layout in pages.values():
            layout.addStretch()

        self.refresh()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll_files)
        self.timer.start(2000)

    def _add_switch(self, grid, row, s):
        name = html.escape(s.label)
        if s.experiment:
            name += f' <span style="color:{theme.ORANGE}">experiment</span>'
        title = Label(f"<b>{name}</b>")
        title.setWordWrap(True)
        text = s.description
        if s.apply == "card":
            text += " On this computer: " + ", ".join(
                f"{c.label} is the card whose name holds \u201c{self.core.paths.card_name(c.value)}\u201d"
                for c in s.choices) + "."
        desc = Label(text)
        desc.setWordWrap(True)
        desc.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        combo = QtWidgets.QComboBox()
        combo.setMinimumWidth(200)
        combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        for widget in (title, desc, combo):
            widget.setToolTip(f"{s.var or s.id}: stored in settings.json")
        # Choosing the already displayed card still pins the vendor.
        picked = combo.activated if s.apply == "card" else combo.currentIndexChanged
        picked.connect(lambda _i, sid=s.id: self._picked(sid))
        if s.free:
            # a value may be typed in; it is stored when the typing ends
            combo.setEditable(True)
            combo.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
            combo.lineEdit().editingFinished.connect(lambda sid=s.id: self._typed(sid))
        self.combos[s.id] = combo
        self.rows[s.id] = [title, desc, combo]
        grid.addWidget(title, row, 0, 1, 2)
        grid.addWidget(combo, row, 2, 2, 1, Qt.AlignmentFlag.AlignTop)
        grid.addWidget(desc, row + 1, 0, 1, 2)
        if s.section == "Effects":
            reset = QtWidgets.QPushButton("Reset")
            reset.setAccessibleName(f"Reset {s.label}")
            reset.clicked.connect(lambda: combo.setCurrentIndex(combo.findData(s.default)))
            self.rows[s.id].append(reset)
            grid.addWidget(reset, row, 3, 2, 1, Qt.AlignmentFlag.AlignTop)
        row += 2
        if s.id == PAD_PREFERENCE:
            self.detect_btn = QtWidgets.QPushButton("Detect controllers")
            self.show_devices = QtWidgets.QCheckBox("Show all devices")
            self.show_devices.toggled.connect(self.refresh)
            grid.addWidget(self.detect_btn, row, 0)
            grid.addWidget(self.show_devices, row, 1)
            self.rows[s.id] += [self.detect_btn, self.show_devices]
            row += 1
        return row

    def show_rows(self, card: str, custom: bool) -> None:
        """Hide unsupported rows without touching saved choices for the other card."""
        model = self.core.paths.card_name(card)
        for s in self.core.table.switches:
            # Card policy "only" rules: NVIDIA's switches on NVIDIA, Anti-Lag on AMD.
            visible = s.id in VKX_CUSTOM_ONLY or card_policy.offers(card, model, s.id)
            if not custom and s.id in VKX_CUSTOM_ONLY:
                visible = False
            for w in self.rows[s.id]:
                w.setVisible(visible)

    def _file_stamp(self):
        try:
            st = self.core.paths.own_settings.stat()
            return st.st_mtime_ns, st.st_size
        except FileNotFoundError:
            return None

    def _poll_files(self) -> None:
        if self._file_stamp() != self._stamp and not any(c.view().isVisible() for c in self.combos.values()):
            self.refresh()

    def refresh(self, profile: str | None = None) -> None:
        values = self.core.run_values()  # under Auto, Auto's choices: changing one starts Custom from them
        launch = self.core.compose()
        custom = launch.custom_shaders_available
        self.show_rows(values["card"], custom)
        for s in self.core.table.switches:
            combo = self.combos[s.id]
            if s.id == "NATIV64_VKX_UPSCALER":
                self.rows[s.id][1].setText("Off uses the game's upscaler. FSR 4 falls back to FSR 3.1 if unavailable."
                                           if values["card"] == "amd" else s.description)
            if s.apply == "card":
                fill_card_picker(combo, self.core)
                continue
            if s.id == "NATIV64_VKX_SHADERS":
                combo.setEnabled(custom)
                combo.lineEdit().setReadOnly(not custom)
                self.rows[s.id][1].setText(s.description if custom else
                    "This card uses Translated shaders. A custom shader folder requires a GeForce RTX 50-series card.")
                if not custom:
                    combo.blockSignals(True)
                    combo.clear()
                    combo.addItem("Translated", "off")
                    combo.blockSignals(False)
                    continue
            if s.id == "NATIV64_VKX_PROVEN_PATHS":
                fixed = launch.safe_vulkan_paths_fixed
                combo.setEnabled(not fixed)
                self.rows[s.id][1].setText(card_policy.why(launch.card, launch.set.get("NATIV64_GPU", ""), s.id)
                                           if fixed else s.description)
                if fixed:
                    combo.blockSignals(True)
                    combo.clear()
                    combo.addItem("On", "on")
                    combo.blockSignals(False)
                    continue
            if s.free and combo.lineEdit().hasFocus():
                continue  # being typed in
            combo.blockSignals(True)
            combo.clear()
            v = values[s.id]
            choices = s.choices
            if s.id == "NATIV64_VKX_MNK":
                choices = [c for c in choices if c.value]
                v = v or "1"
            if s.id == "NATIV64_CHEATS":
                self.rows[s.id][1].setText("Cheats are the last page of the F10 settings menu. Use arrows, Enter "
                                           "and Esc. Money can persist in your save.")
            if s.id == "NATIV64_VKX_DLSS_FG":
                supported = dlss_fg_modes(launch.set.get("NATIV64_GPU", ""))
                choices = [c for c in choices if c.value in supported]
                if v not in supported:
                    v = "off"
            if s.id == "NATIV64_VKX_MOTION_FG":
                provider = self.core.compose().environ(os.environ).get("NATIV64_VKX_UPSCALER", "off")
                allowed = self.core.interpolators(provider, values["card"], launch.set.get("NATIV64_GPU"))
                choices = [c for c in choices if c.value in allowed]
                if v not in allowed:
                    v = s.default
            if s.id == "NATIV64_VKX_UPSCALER":
                allowed = {"off", "dlss", "fsr4", "fsr"}
                if values["card"] == "amd":
                    allowed.discard("dlss")
                allowed.update(self.core.external_upscalers(values["card"]))
                choices = [c for c in choices if c.value in allowed]
                if not any(c.means(v) for c in choices):
                    v = s.default
            for c in choices:
                label = c.label + (" (default)" if c.means(s.default) else "")
                if s.id == "NATIV64_VKX_MNK" and c.value == "1":
                    label = "On (default)"
                tip = f"{s.var or s.id}={c.value}" if c.value else f"{s.var or s.id} not set"
                combo.addItem(label, c.value)
                combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
            if s.id == PAD_PREFERENCE:
                rows = picker_rows(self.pad_inventory, self.show_devices.isChecked())
                for pad in rows:
                    combo.addItem(pad.label, pad.key)
                    combo.model().item(combo.count() - 1).setEnabled(pad.usable)
                auto = next((p for p in rows if p.automatic), None)
                if auto:
                    combo.setItemText(0, f"Automatic: {auto.label}")
                if v and combo.findData(v) < 0:
                    combo.addItem("Saved controller (not in this list)", v)
                combo.setCurrentIndex(combo.findData(v))
                combo.blockSignals(False)
                continue
            if s.var == core_mod.DLSSNR_VAR:
                # "Not set" names the file the runner finds itself.
                combo.setItemText(0, core_mod.dlssnr_label(self.core.vkx_dlssnr()))
            chosen = s.choice_for(v)
            if chosen is None and s.free:
                combo.setCurrentIndex(-1)
                combo.setEditText(v)
            elif chosen is None:
                combo.addItem(f"Other: {v}", v)
                combo.setCurrentIndex(combo.count() - 1)
            else:
                combo.setCurrentIndex(choices.index(chosen))
            combo.blockSignals(False)
        if not self.extra.hasFocus():
            self.extra.setText(self.core.store.extra())
        self.fill_presets(profile if isinstance(profile, str) else None)
        self._stamp = self._file_stamp()
        self.update_diff()

    BUILTIN = " (built-in)"

    def fill_presets(self, chosen: str | None = None) -> None:
        """The user's presets and the built-in profiles, the built-ins marked. Each item's data
        is its name."""
        presets = self.core.presets
        card = self.core.store.values()["card"]
        names = self.core.visible_presets(card)
        cur = chosen or self.preset.currentData() or self.core.store.own().loaded_profile
        self.preset.blockSignals(True)
        self.preset.clear()
        for name in names:
            if presets.is_builtin(name):
                p = presets.profiles()[name]
                self.preset.addItem(name + self.BUILTIN, name)
                tip = "Built-in profile: it cannot be deleted."
                if p.played:
                    tip += " Played."
                if p.about:
                    tip = f"{p.about}\n{tip}"
            else:
                self.preset.addItem(name, name)
                tip = "Your preset" + (", in place of the built-in profile of this name"
                                       if name in presets.profiles() else "")
            self.preset.setItemData(self.preset.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        if cur not in names and card == "amd":
            cur = "AMD 1080p"
        if cur in names:
            self.preset.setCurrentIndex(names.index(cur))
        self.preset.blockSignals(False)
        self.profile_list.setText(f"Profiles for {card.upper()}")
        self._preset_buttons()

    def _preset_buttons(self) -> None:
        name = self.preset.currentData()
        builtin = self.core.presets.is_builtin(name)
        self.profile_about.setText(self.core.presets.profiles()[name].about if builtin else "")
        # Under Settings: Auto the profiles are off; Custom turns them back on.
        auto = self.core.store.auto_setup()
        self.load_btn.setEnabled(bool(name) and not auto)
        self.load_btn.setToolTip("Settings are on Auto: switch them to Custom to load a profile." if auto else "")
        self.del_btn.setEnabled(bool(name) and not builtin)
        self.rename_btn.setEnabled(bool(name) and not builtin)
        self.export_btn.setEnabled(bool(name))
        self.preset_changed.emit()

    def update_diff(self) -> None:
        c = self.core.compose().for_base(os.environ)
        # Match the runner after inherited variables and the extra line. Keep the
        # stored scale choice so switching back to TAA2 restores it.
        env = c.environ(os.environ)
        provider = env.get("NATIV64_VKX_UPSCALER", "off").strip().lower()
        fsr = provider in {"fsr", "fsr4", "2", "xess", "d4r"}
        interp = self.combos["NATIV64_VKX_MOTION_FG"]
        available = self.core.interpolators(provider, c.card, env.get("NATIV64_GPU"))
        if {interp.itemData(i) for i in range(interp.count())} != available:
            interp.blockSignals(True)
            interp.clear()
            for item in self.core.table.by_id("NATIV64_VKX_MOTION_FG").choices:
                if item.value in available:
                    interp.addItem(item.label, item.value)
            interp.setCurrentIndex(max(0, interp.findData(env.get("NATIV64_VKX_MOTION_FG", "off"))))
            interp.blockSignals(False)
        interp.setEnabled(len(available) > 1)
        smooth = "NVPRESENT_ENABLE_SMOOTH_MOTION"
        blocked = c.generates_frames(os.environ)
        self.combos[smooth].setEnabled(not blocked)
        self.rows[smooth][1].setText("Off for this run. Turn off vkx frame generation to use Smooth Motion."
                                     if blocked else self.core.table.by_id(smooth).description)
        anti = "NATIV64_VKX_ANTI_LAG"
        combo = self.combos[anti]
        # vkx's pacer (what On picks on RADV) keeps pacing while vkx generates frames; the driver's Anti-Lag 2 stops.
        # Only that choice's text changes, so the saved choice stays as it is.
        switch = self.core.table.by_id(anti)
        driver_idle = blocked and c.card == "amd"
        index = combo.findData("driver")
        if index >= 0:
            combo.setItemText(index, switch.choice_for("driver").label
                              + (" (stops during frame generation)" if driver_idle else ""))
        self.rows[anti][1].setText("The driver's Anti-Lag 2 stops while vkx generates frames. On and vkx pacer keep "
                                   "working." if driver_idle and combo.currentData() == "driver"
                                   else switch.description)
        fg = env.get("NATIV64_VKX_MOTION_FG", "off")
        for widget in self.rows["NATIV64_VKX_FG_PACING"]:
            widget.setVisible(c.card != "amd" or fg in ANR_MODES)
        for key in VKX_DLSS_SWITCHES:
            blocked_fg = key == "NATIV64_VKX_DLSS_FG" and (fg in {"xefg", *ANR_MODES} or self.combos[key].count() < 2)
            self.combos[key].setEnabled(not fsr and not blocked_fg)
        sections = {"DLSS options": provider in {"dlss", "1"},
                    "Ultrawide": env.get("NATIV64_VKX_RESOLUTION") in {"2560x1080", "3440x1440", "5120x1440"}}
        for box, switches in self.section_boxes:
            enabled = sections.get(box.title(), True) if box in self.graphics_sections.values() else True
            box.setVisible(enabled and any(not self.combos[s.id].isHidden() for s in switches))
        self.errors.setText("\n".join(c.errors))
        self.errors.setVisible(bool(c.errors))
        lines = [f"error: {e}" for e in c.errors] + [f"note: {n}" for n in c.notes]
        diffs = self.core.differences(c)
        lines += diffs or ["nothing: the next run uses the defaults"]
        self.diff.setPlainText("\n".join(lines))
        self.changed.emit()

    def _picked(self, sid: str) -> None:
        combo = self.combos[sid]
        if sid == PAD_PREFERENCE and not combo.model().item(combo.currentIndex()).isEnabled():
            self.refresh()
            return
        value = combo.currentData()
        self.core.store.set_many({sid: value})
        if sid == "card":
            self.refresh()
            return
        self._stamp = self._file_stamp()
        self.update_diff()

    def _typed(self, sid: str) -> None:
        combo = self.combos[sid]
        edit = combo.lineEdit()
        if not edit.isModified():
            return
        edit.setModified(False)
        value = edit.text().strip()
        for i in range(combo.count()):
            if combo.itemText(i) == value:
                value = combo.itemData(i)  # a choice's label, as shown: its value
                break
        # no item stays current for a typed value, so picking one from the list afterwards
        # is a change
        s = self.core.table.by_id(sid)
        chosen = s.choice_for(value)
        combo.blockSignals(True)
        combo.setCurrentIndex(-1 if chosen is None else s.choices.index(chosen))
        combo.setEditText(value if chosen is None else combo.currentText())
        combo.blockSignals(False)
        self.core.store.set(sid, value)
        self._stamp = self._file_stamp()
        self.update_diff()

    def _extra_done(self) -> None:
        if not self.extra.isModified():
            return
        self.extra.setModified(False)
        text = self.extra.text().strip()
        if text != self.core.store.extra():
            self.core.store.set_many({}, extra=text)
            self.refresh()  # NATIV64_GPU may have changed shader eligibility

    def _defaults(self) -> None:
        self.core.store.defaults()
        self.extra.setText("")
        self.refresh()

    def _save_preset(self) -> None:
        self._extra_done()
        name, ok = QtWidgets.QInputDialog.getText(self, "Save preset", "Name of the preset:",
                                                  text=self.preset.currentData() or "")
        name = name.strip()
        if ok and name:
            presets = self.core.presets
            if presets.is_builtin(name):
                question = (f"'{name}' is a built-in profile. Save your own preset under this name? "
                            "It takes the built-in's place in the list until you delete it.")
            elif name in presets.user():
                question = f"Replace the preset '{name}'?"
            else:
                question = None
            if question and QtWidgets.QMessageBox.question(self, "Save preset", question) \
                    != QtWidgets.QMessageBox.StandardButton.Yes:
                return
            presets.save(name, self.core.store.snapshot())
            self.refresh()
            self.fill_presets(name)

    def _load_preset(self) -> None:
        name = self.preset.currentData()
        if name:
            self.core.load_preset(name)
            self.extra.setText(self.core.store.extra())
            self.refresh()

    def _delete_preset(self) -> None:
        name = self.preset.currentData()
        if not name or self.core.presets.is_builtin(name):
            return
        after = " The built-in profile of this name comes back." if name in self.core.presets.profiles() else ""
        if QtWidgets.QMessageBox.question(self, "Delete preset", f"Delete the preset '{name}'?{after}") \
                == QtWidgets.QMessageBox.StandardButton.Yes:
            self.core.presets.delete(name)
            self.core.store.forget_profile(name)
            self.refresh()

    def _rename_preset(self) -> None:
        name = self.preset.currentData()
        if not name or self.core.presets.is_builtin(name):
            return
        new, ok = QtWidgets.QInputDialog.getText(self, "Rename preset", "New name:", text=name)
        if ok and new.strip() and new.strip() != name:
            try:
                self.core.presets.rename(name, new)
            except ValueError as e:
                QtWidgets.QMessageBox.warning(self, "Rename preset", str(e))
                return
            own = self.core.store.own()
            if own.loaded_profile == name:
                self.core.store.apply_snapshot(self.core.presets.get(new.strip()), profile=new.strip())
            self.refresh(new.strip())

    def _export_preset(self) -> None:
        name = self.preset.currentData()
        if not name:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export profile", f"{name}.json",
                                                        "Profiles (*.json)")
        if path:
            try:
                self.core.presets.export_to(name, Path(path))
            except (OSError, KeyError) as e:
                QtWidgets.QMessageBox.warning(self, "Export profile", str(e))

    def _import_preset(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import profile", "", "Profiles (*.json)")
        if path:
            self.import_profile(Path(path))

    def import_profile(self, path: Path) -> str | None:
        """Adds an exported profile to the list; a file that is not one is refused, said in a
        message box. Returns the name it got."""
        try:
            name = self.core.presets.import_from(path)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Import profile", str(e))
            return None
        self.refresh(name)
        return name


# Run


class LogTail:
    """Follows a growing log: its last lines and its latest frame-rate line."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = None
        self.rest = b""
        self.lines: deque[str] = deque(maxlen=TAIL_LINES)
        self.fps: str | None = None
        self.live_fps: float | None = None
        self.live_ms: float | None = None
        self.live_rendered: float | None = None
        self._shown: float | None = None
        self._fg_left = 0

    def poll(self) -> bool:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return False
        if self.offset is None or size < self.offset:
            self.offset = max(0, size - TAIL_START)
            self.rest = b""
            skip_partial = self.offset > 0
        else:
            skip_partial = False
        if size - self.offset > TAIL_MOST:
            self.offset = size - TAIL_START
            self.rest, skip_partial = b"", True
        if size == self.offset:
            return False
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        self.offset += len(data)
        parts = (self.rest + data).split(b"\n")
        self.rest = parts.pop()
        if skip_partial and parts:
            parts.pop(0)
        for raw in parts:
            self._frame_rate(raw)
            self.lines.append(raw.decode("utf-8", "replace")[:400])
        return True


    def _frame_rate(self, raw: bytes) -> None:
        """vkx's `metrics.frames` line every second; with frame generation, its `fg_frames` line adds the
        displayed rate (kept for the next few seconds, so the row does not flip between the two lines). An older
        runner's "N fps, M ms/frame" line still reads."""
        if b"metrics.frames" in raw:
            m = history.VKX_RATE.search(raw)
            if m and float(m[1]) > 0:
                fps = float(m[1])
                if self._fg_left > 0 and self._shown is not None:
                    self._fg_left -= 1
                    self.live_fps = self._shown
                    self.live_ms = 1000.0 / self._shown if self._shown > 0 else None
                    self.live_rendered = fps
                    self.fps = f"{self._shown:.1f} fps shown, {fps:.1f} rendered"
                else:
                    self.live_fps = fps
                    self.live_ms = 1000.0 / fps
                    self.live_rendered = None
                    self.fps = f"{fps:.1f} fps, {1000 / fps:.1f} ms/frame"
        elif b"what=fg_frames" in raw:
            m = history.VKX_FG.search(raw)
            if m:
                self._shown, self._fg_left = float(m[2]), 3
                rendered = float(m[1])
                self.live_fps = self._shown
                self.live_ms = 1000.0 / self._shown if self._shown > 0 else None
                self.live_rendered = rendered
                self.fps = f"{self._shown:.1f} fps shown, {rendered:.1f} rendered"
        elif b" fps, " in raw:
            fl = history.frame_line(raw)
            if fl:
                self.live_fps, self.live_ms, self.live_rendered = fl[0], fl[1], None
                d = f", {fl[2]} draws/frame" if fl[2] is not None else ""
                self.fps = f"{fl[0]:.1f} fps, {fl[1]:.1f} ms/frame{d}"


class PlayProfileRow(QtWidgets.QGridLayout):
    def __init__(self, settings: SettingsPage):
        super().__init__()
        self.settings = settings
        self.preset = QtWidgets.QComboBox()
        self.preset.setAccessibleName("Profile")
        # User preset names have no length limit. Keep the player window compact.
        self.preset.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset.setMinimumContentsLength(24)
        self.preset.setModel(settings.preset.model())
        self.preset.currentIndexChanged.connect(settings.preset.setCurrentIndex)
        self.load_btn = QtWidgets.QPushButton("Load")
        self.load_btn.clicked.connect(settings._load_preset)
        self.about = Label()
        self.about.setWordWrap(True)
        self.current = Label()
        self.current.setTextFormat(Qt.TextFormat.PlainText)
        # What to know about this card and runner: vkx cannot run, AMD, RTX 30/40, DLSS 5's file.
        self.note = Label()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        # Settings: Auto picks the graphics settings from the card; Custom runs the player's own.
        self.setup = QtWidgets.QComboBox()
        self.setup.setAccessibleName("Settings")
        self.setup.addItem("Auto (recommended)", True)
        self.setup.addItem("Custom", False)
        self.setup.setToolTip("Auto picks the graphics preset, upscaler, frame rate cap and texture quality for "
                              "your card. Changing one of them switches to Custom; profiles need Custom.")
        self.setup.activated.connect(self._pick_setup)
        self.target = QtWidgets.QComboBox()
        self.target.setAccessibleName("Resolution")
        self.target.setToolTip("The game's output size. Auto picks the upscaler quality for it.")
        self.target.activated.connect(self._pick_target)
        self.fps = QtWidgets.QComboBox()
        self.fps.setAccessibleName("Target fps")
        self.fps.setToolTip("The frame rate to aim for. Auto sets the frame cap and render scale for it.")
        for f in autosetup.TARGET_FPS:
            self.fps.addItem(f"{f} fps", f)
        self.fps.activated.connect(lambda i: self._pick_targets(fps=self.fps.itemData(i)))
        self.fg = QtWidgets.QComboBox()
        self.fg.setAccessibleName("Frame generation")
        self.fg.setToolTip("Generated frames for each rendered one. Auto lists what your card can run.")
        self.fg.activated.connect(lambda i: self._pick_targets(fg=self.fg.itemData(i)))
        self.auto_box = QtWidgets.QWidget()
        box = QtWidgets.QHBoxLayout(self.auto_box)
        box.setContentsMargins(0, 0, 0, 0)
        for text, w in (("Resolution", self.target), ("Target", self.fps), ("Frame generation", self.fg)):
            box.addWidget(Label(text))
            box.addWidget(w)
        box.addStretch(1)
        self.clear_stats = QtWidgets.QPushButton("Clear Auto stats")
        self.clear_stats.setToolTip("Auto learns from your recent runs: a lighter preset after a run that ran short "
                                    "of video memory, a lower render scale after one that missed the frame rate. "
                                    "Clearing starts it over from your card. Your run logs stay.")
        self.clear_stats.clicked.connect(self._clear_stats)
        box.addWidget(self.clear_stats)
        self.setup_note = Label()
        self.setup_note.setWordWrap(True)
        self.setup_note.setTextFormat(Qt.TextFormat.PlainText)
        self.run_up = False
        self.addWidget(self.note, 0, 0, 1, 5)
        self.addWidget(Label("Settings"), 1, 0)
        self.addWidget(self.setup, 1, 1)
        self.addWidget(self.setup_note, 2, 0, 1, 5)
        self.row_label = Label("Profile")
        self.addWidget(self.row_label, 3, 0)
        self.addWidget(self.preset, 3, 1)
        self.addWidget(self.auto_box, 3, 0, 1, 5)
        self.addWidget(self.load_btn, 3, 2)
        self.setColumnStretch(3, 1)
        self.addWidget(self.current, 3, 4)
        self.addWidget(self.about, 4, 0, 1, 5)
        settings.preset_changed.connect(self.refresh)
        settings.changed.connect(self.refresh)
        self.refresh()

    def set_run_up(self, up: bool) -> None:
        if up != self.run_up:
            self.run_up = up
            self.refresh()

    def _clear_stats(self) -> None:
        self.settings.core.store.clear_auto_history(time.time())
        self.settings.refresh()

    def _pick_setup(self, index: int) -> None:
        self.settings.core.store.set_auto_setup(bool(self.setup.itemData(index)))
        self.settings.refresh()
        self.settings._preset_buttons()

    def fill_target(self) -> None:
        core = self.settings.core
        sw = core.table.by_var("NATIV64_VKX_RESOLUTION")
        if sw is None:
            return
        current = core.store.values().get(sw.id, "")
        # Auto's pick for Screen (the size that fits, no taller than the preset's own); the screen without a card.
        fit = core.auto_choice().values.get("NATIV64_VKX_RESOLUTION", "") if core.auto_active() and not current else ""
        screen = core.display_size
        fit = fit or (f"{screen[0]}x{screen[1]}" if screen else "")
        items = [("", f"Screen ({fit})" if fit else "Screen")]
        items += [(c.value, c.label) for c in sw.choices if c.value]
        if current and not any(v == current for v, _ in items):
            items.append((current, current))
        self.target.blockSignals(True)
        self.target.clear()
        for value, label in items:
            self.target.addItem(label, value)
        self.target.setCurrentIndex(max(0, self.target.findData(current)))
        self.target.blockSignals(False)

    def fill_targets(self) -> None:
        core = self.settings.core
        fps, amount = core.store.auto_targets()
        self.fps.blockSignals(True)
        if self.fps.findData(fps) < 0:
            self.fps.addItem(f"{fps} fps", fps)
        self.fps.setCurrentIndex(self.fps.findData(fps))
        self.fps.blockSignals(False)
        gens = core.auto_frame_gen()
        self.fg.blockSignals(True)
        self.fg.clear()
        self.fg.addItem("Off", 1)
        for g in gens:
            self.fg.addItem(f"{g.amount}x", g.amount)
        self.fg.setCurrentIndex(max(0, self.fg.findData(amount)))
        self.fg.blockSignals(False)
        self.fg.setEnabled(bool(gens))

    def _pick_targets(self, fps: int | None = None, fg: int | None = None) -> None:
        self.settings.core.store.set_auto_targets(fps, fg)
        self.settings.refresh()

    def _pick_target(self, index: int) -> None:
        sw = self.settings.core.table.by_var("NATIV64_VKX_RESOLUTION")
        if sw is not None:
            self.settings.core.store.set(sw.id, self.target.itemData(index) or "")
            self.settings.refresh()

    def refresh_setup(self) -> None:
        core = self.settings.core
        auto = core.store.auto_setup()
        self.setup.setCurrentIndex(self.setup.findData(auto))
        text = core.setup_note()
        if auto and not text:
            text = "Auto needs the graphics card: none was found, so your saved settings run."
        self.setup_note.setText(text)
        self.setup_note.setStyleSheet("" if auto else f"color: {theme.ORANGE}")
        self.setup_note.setVisible(bool(text))

    def refresh_note(self) -> None:
        core = self.settings.core
        notes = []
        if note := core.vkx_note():
            notes.append(note)
        values = core.store.values()
        if card_notes := card_policy.notes(values["card"], core.compose().set.get("NATIV64_GPU", "")):
            notes += card_notes
        elif nr := core.vkx_dlssnr_note(values):
            notes.append(nr)
        if bug := core.driver_bug_note():
            notes.append(bug)
        if mods_note := core.mods_note():
            notes.append(mods_note)
        if files := core.file_limit_note():
            notes.append(files)
        if slow := core.diagnostics_note():
            notes.append(slow)
        self.note.setText("\n".join(notes))
        self.note.setVisible(bool(notes))

    def refresh(self) -> None:
        settings = self.settings
        self.refresh_note()
        self.refresh_setup()
        self.preset.setCurrentIndex(settings.preset.currentIndex())
        name = self.preset.currentData()
        auto = settings.core.store.auto_setup()
        self.load_btn.setEnabled(bool(name))
        # Under Auto the row holds the targets Auto plans for; under Custom it loads a profile.
        for w in (self.row_label, self.preset, self.load_btn, self.current):
            w.setVisible(not auto)
        self.auto_box.setVisible(auto)
        if auto:
            self.fill_target()
            self.fill_targets()
            self.clear_stats.setEnabled(settings.core.auto_history())
        about = settings.profile_about.text() or ("Your saved settings." if name else "")
        first, stop, _ = about.partition(". ")
        self.about.setText(first + stop.rstrip())
        self.about.setVisible(not auto and bool(self.about.text()))
        own = settings.core.store.own()
        active = f"Current: {'Auto' if settings.core.auto_active() else own.loaded_profile or 'Custom'}"
        self.current.setToolTip(active)
        self.current.setText(self.current.fontMetrics().elidedText(active, Qt.TextElideMode.ElideRight,
                                                                   self.preset.sizeHint().width()))


# The Play page's first line before any run.
FIRST_RUN = "First run? Prepare builds the shaders before you play, so the game loads in about a minute."


class LibraryNotice(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.message = Label()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.copy = QtWidgets.QPushButton("Copy install command")
        self.copy.clicked.connect(self.copy_command)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.message, 1)
        row.addWidget(self.copy)
        self.update_error("")

    def update_error(self, output: str) -> None:
        missing = dependencies.detect(output)
        self.command = missing.command if missing else ""
        self.message.setText(missing.message if missing else "")
        self.copy.setText("Copy install command")
        self.copy.setVisible(bool(self.command))
        self.setVisible(missing is not None)

    def copy_command(self) -> None:
        if self.command:
            QtWidgets.QApplication.clipboard().setText(self.command)
            self.copy.setText("Copied")


class RunPage(QtWidgets.QWidget):
    def __init__(self, core: Core, settings: SettingsPage):
        super().__init__()
        self.core = core
        form = QtWidgets.QFormLayout()
        self.state = Label("No run")
        self.elapsed = Label("")
        self.fps = Label("")
        self.folder = Label("")
        self.folder.setWordWrap(True)
        self.folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result = Label("")
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for name, w in (("State", self.state), ("Elapsed", self.elapsed), ("Frame rate", self.fps),
                        ("Run folder", self.folder), ("Result", self.result)):
            form.addRow(f"<b>{name}</b>", w)
        self.hint = Label("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(f"color: {theme.ORANGE}")
        self.hint.setVisible(False)
        self.log = TextView()
        self.log.setReadOnly(True)
        self.log.setFont(fixed_font())
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setPlaceholderText("The last lines of the run's title.log show here while a run is up.")
        self.open_btn = QtWidgets.QPushButton("Open run folder")
        self.open_btn.setEnabled(False)
        self.folder_path = ""  # the real path; the label shows it masked
        self.open_btn.clicked.connect(lambda: self.folder_path and open_path(Path(self.folder_path)))
        self.badges = {}
        self.game = Label()
        self.card = QtWidgets.QComboBox()
        self.card_note = Label()
        self.use_auto = QtWidgets.QPushButton()
        self.shaders = Label()
        self.controller = Label()
        for label in (self.game, self.card_note, self.shaders, self.controller):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.recheck = QtWidgets.QPushButton("Check folder again")
        self.choose = QtWidgets.QPushButton("Choose game folder…")
        self.shader_details = QtWidgets.QToolButton()
        self.shader_details.setText("Shader details…")
        self.shader_details.setToolTip(prep.SKIP_HINT)
        self.shader_details.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        menu = QtWidgets.QMenu(self.shader_details)
        self.open_prepare = menu.addAction("Open Prepare")
        self.rebuild = menu.addAction("Delete shader cache and prepare again…")
        self.shader_details.setMenu(menu)
        self.detect = QtWidgets.QPushButton("Detect controllers")
        for title in ("Game files", "Graphics card", "Shaders", "Controller"):
            badge = StatusLabel()
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.badges[title] = badge
        self.card.setMaximumWidth(360)
        self.card.setMinimumWidth(220)
        ready = theme.ListCard()
        ready.add_row("Game files", self.game, self.badges["Game files"], self.choose, self.recheck)
        ready.add_row("Graphics card", self.card_note, self.badges["Graphics card"], self.card, self.use_auto)
        ready.add_row("Shaders", self.shaders, self.badges["Shaders"], self.shader_details)
        ready.add_row("Controller", self.controller, self.badges["Controller"], self.detect)

        # The hero card: what happens next, with Play and Stop (MainWindow puts them in `actions`)
        # and a HUD-inspired live/last-run telemetry strip when metrics are available.
        hero = theme.Card()
        hero_outer = QtWidgets.QVBoxLayout(hero)
        hero_outer.setContentsMargins(20, 14, 18, 12)
        hero_outer.setSpacing(10)
        hero_lay = QtWidgets.QHBoxLayout()
        hero_lay.setContentsMargins(0, 0, 0, 0)
        hero_lay.setSpacing(14)
        words = QtWidgets.QVBoxLayout()
        words.setSpacing(3)
        self.headline = theme.label("Ready to play", "heroTitle")
        self.summary = Label(FIRST_RUN)
        self.summary.setObjectName("subtitle")
        self.summary.setWordWrap(True)
        # A newer release, from the check at launcher start (show_update).
        self.update_note = Label()
        self.update_note.setTextFormat(Qt.TextFormat.RichText)
        self.update_note.setOpenExternalLinks(True)
        self.update_note.setVisible(False)
        words.addWidget(self.headline)
        words.addWidget(self.summary)
        words.addWidget(self.update_note)
        hero_lay.addLayout(words, 1)
        self.actions = QtWidgets.QHBoxLayout()
        self.actions.setSpacing(8)
        hero_lay.addLayout(self.actions)
        hero_outer.addLayout(hero_lay)

        self.telemetry_strip = QtWidgets.QFrame()
        self.telemetry_strip.setObjectName("telemetryStrip")
        strip = QtWidgets.QHBoxLayout(self.telemetry_strip)
        strip.setContentsMargins(0, 10, 0, 0)
        strip.setSpacing(24)
        self.kpi_fps_label = theme.label("FPS", "kpiLabel")
        self.kpi_fps = theme.label("—", "kpiHero")
        self.kpi_fps_unit = theme.label("FPS", "kpiUnit")
        fps_row = QtWidgets.QHBoxLayout()
        fps_row.setContentsMargins(0, 0, 0, 0)
        fps_row.setSpacing(5)
        fps_row.addWidget(self.kpi_fps)
        fps_row.addWidget(self.kpi_fps_unit, 0, Qt.AlignmentFlag.AlignBottom)
        fps_box = QtWidgets.QVBoxLayout()
        fps_box.setSpacing(1)
        fps_box.addWidget(self.kpi_fps_label)
        fps_box.addLayout(fps_row)
        strip.addLayout(fps_box)

        def _kpi_col(title: str):
            lbl = theme.label(title, "kpiLabel")
            val = theme.label("—", "kpiValue")
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(1)
            col.addWidget(lbl)
            col.addWidget(val)
            strip.addLayout(col)
            return lbl, val

        self.kpi_ms_label, self.kpi_ms = _kpi_col("FRAME")
        self.kpi_third_label, self.kpi_third = _kpi_col("MEDIAN")
        self.kpi_fourth_label, self.kpi_fourth = _kpi_col("DURATION")
        strip.addStretch(1)
        self.telemetry_strip.setVisible(False)
        hero_outer.addWidget(self.telemetry_strip)

        profile_card = theme.Card()
        self.profiles = PlayProfileRow(settings)
        self.profiles.setContentsMargins(16, 10, 16, 10)
        self.profiles.setHorizontalSpacing(10)
        profile_card.setLayout(self.profiles)

        # The report card: one zip with a run's logs for a bug report.
        report = theme.Card("danger")
        rl = QtWidgets.QHBoxLayout(report)
        rl.setContentsMargins(18, 12, 18, 12)
        rl.setSpacing(14)
        self.danger_icon = theme.label("", "dangerIcon")
        self.danger_icon.setPixmap(theme.icon("alert", theme.SIG_WARN, 20).pixmap(20, 20))
        rl.addWidget(self.danger_icon, 0, Qt.AlignmentFlag.AlignTop)
        rtext = QtWidgets.QVBoxLayout()
        rtext.setSpacing(3)
        rtext.addWidget(theme.label("Game crashed or won't start?", "dangerTitle"))
        rtext.addWidget(theme.label("Preview a report and open the issue form in your browser. "
                                    "Check the latest run's logs before attaching them. No saves are included.", wrap=True))
        self.zip_result = Label("")
        self.zip_result.setObjectName("subtitle")
        self.zip_result.setWordWrap(True)
        self.zip_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.zip_result.setVisible(False)
        rtext.addWidget(self.zip_result)
        rl.addLayout(rtext, 1)
        self.zip_btn = QtWidgets.QPushButton("Zip logs for a report")
        self.zip_btn.setObjectName("dangerButton")
        self.zip_btn.clicked.connect(self.zip_logs)
        self.report_btn = QtWidgets.QPushButton("Preview issue report…")
        self.report_btn.clicked.connect(lambda: ReportDialog(
            PROJECT_URL, self.core.paths, self).open())
        report_actions = QtWidgets.QVBoxLayout()
        report_actions.setSpacing(6)
        report_actions.addWidget(self.report_btn)
        report_actions.addWidget(self.zip_btn)
        rl.addLayout(report_actions)

        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel)
        lay.setContentsMargins(24, 14, 24, 14)
        lay.setSpacing(10)
        lay.addWidget(hero)
        self.libraries = LibraryNotice()
        lay.addWidget(self.libraries)
        # The cached runner probe runs outside the portable wrapper. If the
        # wrapper can supply bundled libraries, wait for an actual launch error.
        bundled = core.paths.repo.parent / "lib/deps"
        if core.has_gpu and (not bundled.is_dir() or os.environ.get("NATIV64_SYSTEM_LIBS") == "1"):
            code, output, _ = core.runner_answer()
            if code:
                self.libraries.update_error(output)
        lay.addWidget(self.hint)
        lay.addWidget(profile_card)
        heading = QtWidgets.QHBoxLayout()
        heading.addWidget(theme.label("Ready to play?", "heading"), 1)
        self.more = QtWidgets.QPushButton("More settings…")
        heading.addWidget(self.more)
        lay.addLayout(heading)
        lay.addWidget(ready)
        details = QtWidgets.QGroupBox("Run")
        details.setLayout(form)
        lay.addWidget(details)
        details.setVisible(False)  # paths and the command line: the log and Advanced carry them
        lay.addWidget(report)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(theme.label("Log", "heading"), 1)
        self.log_toggle = QtWidgets.QPushButton()
        self.pending_log = None
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self.show_log)
        self.log.setMinimumHeight(240)
        self.log_toggle.setChecked(False)
        self.show_log(False)
        row.addWidget(self.log_toggle)
        row.addWidget(self.open_btn)
        lay.addLayout(row)
        lay.addWidget(self.log, 1)
        lay.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(panel)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setProperty("ownMargins", True)

    def show_update(self, tag: str) -> None:
        """One line under the summary: a newer release, with a link to its page."""
        url = release_url(PROJECT_URL, tag)
        self.update_note.setText(f'nativ64 {html.escape(tag)} is available. '
                                 f'<a href="{html.escape(url)}" style="color:{theme.TEAL}">Open the release page</a>')
        self.update_note.setVisible(True)

    def zip_logs(self) -> None:
        try:
            dest, put = ziplogs.write(self.core.paths)
        except ziplogs.ZipError:
            self.zip_result.setText("No run yet, so there are no logs to zip. Press Play first.")
        except OSError as e:
            self.zip_result.setText(f"Could not write the zip: {e}")
        else:
            kb = (dest.stat().st_size + 1023) // 1024
            self.zip_result.setText(f"Saved {dest} ({kb} KB, {len(put)} files).")
            self.folder_path = str(dest.parent)
            self.open_btn.setEnabled(True)
        self.zip_result.setVisible(True)

    def show_shaders(self, state: str, folder_ready: bool, progress: str | None, stamp: dict[str, str],
                     cache_note: str = "") -> None:
        """`cache_note`: under vkx, what its pipeline cache holds."""
        if progress is not None:
            badge, text = "busy", progress
        elif not folder_ready:
            badge, text = "later", "Needs the game folder first."
        else:
            badge, text = {
                "ready": ("ok", "Prepared for this card."),
                "never": ("to do", "Not prepared yet. Use Prepare before the first run."),
                "earlier-build": ("update", "Prepared for an earlier version. Prepare again to update the cache."),
                "other-card": ("check", prep.HINT_CARD),
                "other-translator": ("update", "Prepared with another shader translator. Prepare again before "
                                               "playing, or the first runs freeze while shaders compile."),
                "missing-binary": ("missing", "The runner is missing."),
            }[state]
            if state == "ready":
                text += f" {stamp.get('pipelines_failed', '0')} failed."
                if prep.has_shader_failures(stamp):
                    badge = "check"
            if cache_note:
                text += " " + cache_note
        self.badges["Shaders"].setText(badge)
        self.shaders.setText(text)

    def set_telemetry(self, fps_label: str, fps: float | None, ms: float | None,
                      third_label: str, third_val: str, fourth_label: str, fourth_val: str) -> None:
        self.kpi_fps_label.setText(fps_label)
        self.kpi_fps.setText(f"{fps:.0f}" if fps is not None and fps >= 99.95 else f"{fps:.1f}" if fps is not None else "—")
        self.kpi_ms.setText(f"{ms:.1f} ms" if ms is not None else "—")
        self.kpi_third_label.setText(third_label)
        self.kpi_third.setText(third_val or "—")
        self.kpi_fourth_label.setText(fourth_label)
        self.kpi_fourth.setText(fourth_val or "—")
        self.telemetry_strip.setVisible(True)

    def clear_telemetry(self) -> None:
        self.telemetry_strip.setVisible(False)

    def show_log(self, show: bool) -> None:
        self.log_toggle.setText("Hide log" if show else "Show log")
        self.log.setVisible(show)
        if show and self.pending_log is not None:
            tail = LogTail(self.pending_log)
            if tail.poll():
                self.log.setPlainText("\n".join(tail.lines))
            self.pending_log = None



# Prepare


class PreparePage(QtWidgets.QWidget):
    ABOUT = ("Prepare builds the game's shaders into vkx's pipeline cache without starting the game, "
             "so the game loads without building them.")

    def __init__(self, core: Core):
        super().__init__()
        self.core = core
        self._seen = None
        self.progress_state = prep.Progress()
        self.about = about = Label(self.ABOUT)
        about.setWordWrap(True)
        self.last = Label("")
        self.last.setWordWrap(True)
        self.last.setToolTip(prep.SKIP_HINT)
        self.last.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form = QtWidgets.QFormLayout()
        form.addRow("<b>Last prepare</b>", self.last)
        self.why = Label("")
        self.why.setWordWrap(True)
        self.why.setStyleSheet(f"color: {theme.ORANGE}")
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setFormat("")
        self.status = Label("No prepare has run from here yet.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setToolTip(prep.SKIP_HINT)
        self.log = TextView()
        self.log.setReadOnly(True)
        self.log.setFont(fixed_font())
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setPlaceholderText("The last lines of the prepare show here.")
        self.start_btn = QtWidgets.QPushButton("Prepare")
        f = self.start_btn.font()
        f.setBold(True)
        self.start_btn.setFont(f)
        self.start_btn.setMinimumWidth(120)
        self.rebuild = QtWidgets.QPushButton("Delete shader cache and prepare again…")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.why, 1)
        bar.addWidget(self.rebuild)
        bar.addWidget(self.stop_btn)
        bar.addWidget(self.start_btn)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(about)
        lay.addLayout(form)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        self.libraries = LibraryNotice()
        lay.addWidget(self.libraries)
        lay.addWidget(Label("<b>Last lines</b>"))
        lay.addWidget(self.log, 1)
        self.tip = tip = Label("Clear the shader cache only if a driver update or crash left it unusable. "
                               "Normal updates rebuild what changed.")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        lay.addLayout(bar)
        self.show_stamp()

    def show_stamp(self) -> None:
        self.stamp = st = prep.read_stamp(self.core.preparer.stamp)
        self.last.setStyleSheet(f"color: {theme.ORANGE}" if prep.has_shader_failures(st) else "")
        try:
            finished = float(st.get("finished", "0"))
            at = when(finished) if finished > 0 else None
        except (ValueError, OverflowError, OSError):
            at = None
        if at is None:
            self.last.setText("never")
            return
        readiness = self.core.preparer.readiness()
        if readiness == "other-card":
            stale = " (for another card than the chosen one)"
        elif readiness == "other-translator":
            stale = " (with another shader translator than the current build's)"
        elif readiness not in {"ready", "missing-binary"}:
            stale = " (for another build than the current one)"
        else:
            stale = ""
        self.last.setText(f"{at}{stale}: {prep.stamp_outcome(st)}")

    def follow(self) -> bool:
        """Reads the prepare's log again if it changed; whether it did."""
        log = self.core.preparer.log
        try:
            st = log.stat()
            seen = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            return False
        if seen == self._seen:
            return False
        self._seen = seen
        self.progress_state = prep.read_progress(log)
        text = log.read_text(encoding="utf-8", errors="replace")
        lines = [line for line in text.splitlines() if not prep.NOISE.match(line)]
        self.log.setPlainText("\n".join(lines[-TAIL_LINES:]))
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        p = self.progress_state
        self.bar.setValue(int(1000 * p.fraction()))
        self.bar.setFormat(f"{p.step} %p%" if p.step else "")
        failed = (prep.has_shader_failures(p.summary) if p.end else
                  bool(p.step) and prep.has_shader_failures(p.counts, ""))
        self.status.setStyleSheet(f"color: {theme.ORANGE}" if failed else "")
        self.status.setText(p.status())
        self.libraries.update_error(text if p.exit else "")
        return True

    def update_state(self, preparing: bool, run_up: bool) -> None:
        self.start_btn.setEnabled(not preparing and not run_up)
        self.stop_btn.setEnabled(preparing)
        if run_up:
            self.why.setText("A run is up: Prepare is off until it ends.")
        elif preparing:
            self.why.setText("A prepare is running: Play is off until it ends.")
        else:
            self.why.setText("")


# History


class PerformanceDialog(QtWidgets.QDialog):
    def __init__(self, folder: Path, parent):
        super().__init__(parent)
        self.setWindowTitle("Performance recordings")
        self.resize(660, 430)
        self.folder = folder
        self.data = b""
        layout = QtWidgets.QVBoxLayout(self)
        help_text = Label("Press Shift+F7 in vkx to start or stop a manual recording, up to 30 seconds. "
                          "Optional rolling history keeps up to 60 seconds per run. Both measure queue presents, "
                          "not monitor scanout. The 99th percentile needs 100 rendered intervals.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.files = QtWidgets.QComboBox()
        self.files.currentIndexChanged.connect(self.load)
        layout.addWidget(self.files)
        self.result = Label("")
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result.setWordWrap(True)
        layout.addWidget(self.result, 1)
        self.retention = Label("")
        self.retention.setWordWrap(True)
        layout.addWidget(self.retention)
        row = QtWidgets.QHBoxLayout()
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        row.addWidget(refresh)
        self.open_folder = QtWidgets.QPushButton("Open folder")
        self.open_folder.clicked.connect(lambda: open_path(self.folder))
        row.addWidget(self.open_folder)
        row.addStretch()
        self.export = QtWidgets.QPushButton("Export CSV")
        self.export.clicked.connect(self.save)
        row.addWidget(self.export)
        self.json = QtWidgets.QPushButton("Export JSON")
        self.json.setToolTip("Save the report, intervals, frame data and system samples together")
        self.json.clicked.connect(lambda: self.save(as_json=True))
        row.addWidget(self.json)
        layout.addLayout(row)
        self.refresh()

    def refresh(self):
        from . import performance
        self.files.blockSignals(True)
        self.files.clear()
        histories = list(self.folder.glob("vkx-*.ring"))
        paths = histories + list(self.folder.glob("vkx-*.csv"))
        for path in sorted(paths, reverse=True)[:256]:
            if not path.is_symlink() and path.is_file():
                kind = "Rolling" if path.suffix == ".ring" else "Manual"
                self.files.addItem(f"{kind}    {path.name}", str(path))
        self.files.blockSignals(False)
        self.open_folder.setEnabled(self.folder.is_dir())
        limit = performance.MAX_HISTORIES
        note = ("Rolling history full. Move old .ring files out of this folder before the next run."
                if len(histories) >= limit else f"Rolling history: {len(histories)} of {limit} saved runs. No automatic deletion.")
        if len(paths) > 256:
            note += " Showing only the latest 256 files."
        self.retention.setText(note)
        self.load()

    def load(self, *_):
        from . import performance
        self.data = b""
        name = self.files.currentData()
        if name:
            try:
                report, self.data = performance.read(Path(name))
                self.result.setText(report.text())
            except (OSError, ValueError) as error:
                self.result.setText(str(error))
        else:
            self.result.setText("No recordings yet.")
        self.export.setEnabled(bool(self.data))
        self.json.setEnabled(bool(self.data))

    def save(self, *, as_json=False):
        from . import performance
        if not self.data:
            return
        source = Path(self.files.currentData())
        ext = "json" if as_json else "csv"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export performance recording", f"{source.stem}-export.{ext}", f"{ext.upper()} files (*.{ext})",
            options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
        if name:
            try:
                data = performance.export_json(self.data) if as_json else self.data
                with open(name, "xb") as out:
                    out.write(data)
            except FileExistsError:
                QtWidgets.QMessageBox.warning(self, "Export failed", "Choose a new file name. The existing file was not changed.")
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.warning(self, "Export failed", mask_user(str(error)))


class HistoryPage(QtWidgets.QWidget):
    latest = Signal(object)
    COLUMNS = ["Run", "Start", "Length", "Exit", "Front end fps", "World fps", "World min",
               "World p25", "World p75", "Save", "Differs from defaults"]

    def __init__(self, core: Core, bridge: Bridge, running_dir):
        super().__init__()
        self.core = core
        self.bridge = bridge
        self.running_dir = running_dir
        self.generation = 0
        self.loading = False
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setWordWrap(False)
        self.status = Label("")
        self.status.setWordWrap(True)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.open_btn = QtWidgets.QPushButton("Open run folder")
        self.refresh_btn.clicked.connect(self.reload)
        self.open_btn.clicked.connect(lambda: self._open(""))
        self.performance_btn = QtWidgets.QPushButton("Performance")
        self.performance_btn.setToolTip("Analyze or export vkx Shift+F7 recordings")
        self.performance_btn.clicked.connect(lambda: PerformanceDialog(self.core.paths.state / "performance", self).exec())
        self.table.itemSelectionChanged.connect(self._selection)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.status, 1)
        for b in (self.refresh_btn, self.open_btn, self.performance_btn):
            bar.addWidget(b)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.table, 1)
        lay.addLayout(bar)
        bridge.history_row.connect(self._row)
        bridge.history_done.connect(self._done)
        self._selection()

    def reload(self) -> None:
        self.generation += 1
        gen = self.generation
        self.table.setRowCount(0)
        self.status.setText("Reading run logs…")
        self.loading = True
        running = self.running_dir()

        def work():
            try:
                history.load_all(self.core.paths.runs, self.core.cache, running,
                                 each=lambda r: self.bridge.history_row.emit(gen, r))
            finally:
                self.bridge.history_done.emit(gen)
        run_in_thread(work)

    def _row(self, gen: int, r: history.Run) -> None:
        if gen != self.generation:
            return
        s = r.summary
        w, f = s.get("world") or {}, s.get("front") or {}
        num = lambda d, k: f"{d[k]:.1f}" if k in d else ""  # noqa: E731
        if r.differs is None:
            diff, tip = "unknown (no run.env)", ""
        else:
            diff = "; ".join(d.split("    [")[0] for d in r.differs) or "nothing"
            tip = "\n".join(r.differs)
        cells = [r.name, time.strftime("%Y-%m-%d %H:%M", time.localtime(r.start)), history.fmt_length(r.length),
                 "running" if r.running else ("" if r.exit is None else str(r.exit)),
                 num(f, "median"), num(w, "median"), num(w, "min"), num(w, "p25"), num(w, "p75"),
                 "yes" if s.get("saves") else "no", diff]
        row = self.table.rowCount()
        if row == 0:
            self.latest.emit(r)
        self.table.insertRow(row)
        for col, text in enumerate(cells):
            item = QtWidgets.QTableWidgetItem(mask_user(text))
            if 2 <= col <= 8:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col == 10 and tip:
                item.setToolTip(mask_user(tip))
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, str(r.dir))
                item.setToolTip(mask_user(str(r.dir) + "\n" + history.vkx_timing(s)).rstrip())
            self.table.setItem(row, col, item)

    def _done(self, gen: int) -> None:
        if gen != self.generation:
            return
        self.loading = False
        self.table.resizeColumnsToContents()
        self.status.setText(f"{self.table.rowCount()} runs in {self.core.paths.runs}")

    def _selected(self) -> Path | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return Path(self.table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole))

    def _selection(self) -> None:
        d = self._selected()
        self.open_btn.setEnabled(d is not None)

    def _open(self, sub: str) -> None:
        d = self._selected()
        if d:
            open_path(d / sub if sub else d)


# Saves


class SavesPage(QtWidgets.QWidget):
    """Maintenance > Saves, top to bottom: Your saves (the list and what to do with a save),
    Editing (alpha: Edit in game and Save keys), Backups (restore, import, export)."""

    def __init__(self, core: Core, run_up):
        super().__init__()
        from .game_edits_page import ALPHA, InGameEdits, alpha_badge
        self.core = core
        self.run_up = run_up
        self.start_play = None  # the main window's play(once), for the Save keys guide
        self.recovery_notice = ''
        self.keys_wizard = None
        self.where = Label()
        self.where.setTextFormat(Qt.TextFormat.PlainText)
        self.where.setWordWrap(True)
        self.where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status = Label("")
        self.status.setWordWrap(True)

        # Your saves
        self.list = SaveList(None, None, None, run_up, self)
        self.list.scanned.connect(self._scanned)
        self.list.tree.itemSelectionChanged.connect(self._selection)
        self.backup_btn = QtWidgets.QPushButton("Back up now")
        self.backup_btn.setToolTip("Copy the whole save folder to a dated backup.")
        self.open_btn = QtWidgets.QPushButton("Open save folder")
        self.photos_btn = QtWidgets.QPushButton("Open photos folder")
        self.photos_btn.setToolTip("Pictures taken in the game's photo mode (vkx only)")
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.backup_btn.clicked.connect(self._backup)
        self.open_btn.clicked.connect(self._open)
        self.photos_btn.clicked.connect(self._open_photos)
        self.refresh_btn.clicked.connect(self.refresh)
        # Every file in the folder, as stored: hidden until asked for.
        self.files = QtWidgets.QTreeWidget()
        self.files.setHeaderLabels(["Name", "Size", "Modified"])
        self.files.setRootIsDecorated(False)
        self.files.setMinimumHeight(120)
        self.files.setVisible(False)
        self.all_files_btn = QtWidgets.QToolButton()
        self.all_files_btn.setText("Show every file in the save folder")
        self.all_files_btn.setCheckable(True)
        self.all_files_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.all_files_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.all_files_btn.setAutoRaise(True)
        self.all_files_btn.toggled.connect(self._show_files)
        saves_box = QtWidgets.QGroupBox("Your saves")
        sl = QtWidgets.QGridLayout(saves_box)
        sl.addWidget(self.list, 0, 0)
        side = QtWidgets.QVBoxLayout()
        self.edit_btn = QtWidgets.QPushButton("Edit…")
        self.edit_btn.setToolTip("Open the chosen gameplay save with your save key and see its values (alpha).")
        self.edit_btn.clicked.connect(lambda: self._edit(self.list.chosen()))
        self.list.on_edit = self._edit
        self.list.tree.itemSelectionChanged.connect(self._edit_controls)
        for w in (self.list.details_btn, self.edit_btn, self.list.copy_btn, self.backup_btn, self.open_btn,
                  self.photos_btn, self.refresh_btn):
            side.addWidget(w)
        side.addStretch(1)
        sl.addLayout(side, 0, 1)
        sl.addWidget(self.all_files_btn, 1, 0, 1, 2)
        sl.addWidget(self.files, 2, 0, 1, 2)
        sl.setColumnStretch(0, 1)

        # Editing (alpha): one notice for Edit in game and Save keys.
        edit_box = QtWidgets.QGroupBox("Editing")
        el = QtWidgets.QVBoxLayout(edit_box)
        head = QtWidgets.QHBoxLayout()
        self.alpha_note = Label(ALPHA)
        self.alpha_note.setWordWrap(True)
        head.addWidget(alpha_badge(), 0, Qt.AlignmentFlag.AlignTop)
        head.addWidget(self.alpha_note, 1)
        el.addLayout(head)
        edit_pointer = Label("To see a save's values, choose it in Your saves and press Edit… (needs Save keys, "
                             "below). Until the launcher can sign a changed save, the editor only reads; the Cash "
                             "field here changes cash in the game instead.")
        edit_pointer.setWordWrap(True)
        edit_pointer.setObjectName("subtitle")
        el.addWidget(edit_pointer)
        el.addWidget(Label("<b>Edit in game</b>"))
        self.edits = InGameEdits(core)
        el.addWidget(self.edits)
        el.addSpacing(6)
        el.addWidget(Label("<b>Save keys</b>"))
        keys_about = Label("The key the game encrypts its saves with, captured once from a guided run. It stays "
                           "on this PC: never in backups, exports, log zips or reports.")
        keys_about.setWordWrap(True)
        keys_about.setObjectName("subtitle")
        el.addWidget(keys_about)
        self.keys_state = Label("")
        self.keys_state.setWordWrap(True)
        self.keys_state.setTextFormat(Qt.TextFormat.PlainText)
        self.keys_btn = QtWidgets.QPushButton("Set up…")
        self.keys_btn.setToolTip("Capture the key the game encrypts its saves with (guided, alpha)")
        self.keys_btn.clicked.connect(self._save_keys)
        self.keys_check_btn = QtWidgets.QPushButton("Check again")
        self.keys_check_btn.setToolTip("Open every gameplay save with the kept key again.")
        self.keys_check_btn.clicked.connect(self.refresh)
        kr = QtWidgets.QHBoxLayout()
        kr.addWidget(self.keys_state, 1)
        kr.addWidget(self.keys_btn)
        kr.addWidget(self.keys_check_btn)
        el.addLayout(kr)

        # Backups, import and export
        self.backups = QtWidgets.QTreeWidget()
        self.backups.setHeaderLabels(["Backup", "Size", "Made"])
        self.backups.setRootIsDecorated(False)
        self.backups.setMinimumHeight(110)
        self.backups.itemSelectionChanged.connect(self._selection)
        self.restore_btn = QtWidgets.QPushButton("Restore…")
        self.restore_btn.setToolTip("Replace the save folder with the chosen backup. The saves there now are "
                                    "backed up first.")
        self.import_btn = QtWidgets.QPushButton("Import saves…")
        self.export_btn = QtWidgets.QPushButton("Export saves…")
        self.restore_btn.clicked.connect(self._restore)
        self.export_btn.clicked.connect(self._export_saves)
        self.import_btn.clicked.connect(self._import_saves)
        backups_box = QtWidgets.QGroupBox("Backups")
        bl = QtWidgets.QGridLayout(backups_box)
        bl.addWidget(self.backups, 0, 0)
        bside = QtWidgets.QVBoxLayout()
        for w in (self.restore_btn, self.import_btn, self.export_btn):
            bside.addWidget(w)
        bside.addStretch(1)
        bl.addLayout(bside, 0, 1)
        bl.setColumnStretch(0, 1)

        panel = QtWidgets.QWidget()
        panel.setObjectName("content")
        lay = QtWidgets.QVBoxLayout(panel)
        lay.addWidget(self.where)
        lay.addWidget(saves_box, 3)
        lay.addWidget(edit_box)
        lay.addWidget(backups_box, 2)
        lay.addWidget(self.status)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(panel)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setProperty("ownMargins", True)
        self.refresh()

    def _show_files(self, shown: bool) -> None:
        self.files.setVisible(shown)
        self.all_files_btn.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)

    def _open(self) -> None:
        try:
            open_path(self.core.save_root())
        except ValueError as e:
            self.status.setText(str(e))

    def _open_photos(self) -> None:
        try:
            folder = self.core.photo_dir()
        except (ValueError, OSError) as e:
            self.status.setText(str(e))
            return
        if folder.is_dir():
            open_path(folder)
        else:
            self.status.setText(f"No photos yet. Photos taken in the game's photo mode under vkx go to {folder}")

    def _title(self) -> tuple[str | None, str | None]:
        """The game's executable stem and configuration id; (None, None) without a readable game folder."""
        try:
            title = Title.read(self.core.paths.game)
            return title.stem, title.config_id
        except (ValueError, OSError):
            return None, None

    def refresh(self) -> None:
        self.recovery_notice = ''
        self.files.clear()
        self.backups.clear()
        try:
            root = self.core.save_root()
        except ValueError as e:
            self.where.setText(f"Cannot determine save folder: {e}")
            for b in (self.open_btn, self.photos_btn, self.backup_btn, self.restore_btn, self.import_btn,
                      self.export_btn, self.keys_btn, self.keys_check_btn):
                b.setEnabled(False)
            self.list.set_target(None, None, None, None)
            self.list.refresh()
            self.keys_state.setText("Needs a save folder.")
            self._edit_controls()
            return
        self.open_btn.setEnabled(True)
        self.photos_btn.setEnabled(True)
        self.import_btn.setEnabled(True)
        self.export_btn.setEnabled(bool(saves.top_items(root)))
        self.recovery_notice = saves.recovery_notice(root)
        self.where.setText(f'Save folder: {root}\n{self.recovery_notice}'.rstrip())
        for e in saves.listing(root):
            item = QtWidgets.QTreeWidgetItem([e.path + ("/" if e.is_dir else ""),
                                              "" if e.is_dir else human_size(e.size), when(e.mtime)])
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight)
            self.files.addTopLevelItem(item)
        if self.files.topLevelItemCount() == 0:
            self.files.addTopLevelItem(QtWidgets.QTreeWidgetItem(["(empty: the title has not saved yet)"]))
        for path, size, mtime in saves.list_backups(root / saves.BACKUPS):
            item = QtWidgets.QTreeWidgetItem([path.name, human_size(size), when(mtime)])
            item.setData(0, Qt.ItemDataRole.UserRole, str(path))
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight)
            self.backups.addTopLevelItem(item)
        for t in (self.files, self.backups):
            t.resizeColumnToContents(0)
            t.resizeColumnToContents(1)
        self.backup_btn.setEnabled(bool(saves.top_items(root)))
        # Your saves, read on the list's worker; with a kept save key it also opens each save.
        stem, config = self._title()
        key_status = None
        self.key_file = None
        if stem is not None:
            from .save_keys import find_exe, kept_status, key_path
            exe = find_exe(self.core.paths.game, stem)
            self.key_file = key_path(root, stem)
            key_status = (lambda: kept_status(root, stem, config, exe)) if self.key_file.is_file() else None
        self.keys_btn.setEnabled(stem is not None)
        self.keys_check_btn.setEnabled(key_status is not None)
        self.keys_state.setText("Checking…" if key_status is not None else
                                "Not set up." if stem is not None else "Needs a readable game folder.")
        self.keys_btn.setText("Set up again…" if key_status is not None else "Set up…")
        self.list.set_target(root, stem, config, key_status)
        self.list.refresh()
        self.edits.refresh()
        self._selection()
        self._edit_controls()

    def _edit_target(self):
        """(key file, executable, save root) when Edit… can open saves, else None."""
        try:
            root = self.core.save_root()
        except ValueError:
            return None
        stem, _ = self._title()
        if stem is None:
            return None
        from .save_keys import find_exe, key_path
        exe = find_exe(self.core.paths.game, stem)
        key = key_path(root, stem)
        return (key, exe, root) if exe is not None and key.is_file() else None

    def _edit_controls(self) -> None:
        row = self.list.chosen()
        target = self._edit_target()
        ok = row is not None and row.source is not None and target is not None
        self.edit_btn.setEnabled(ok)
        self.edit_btn.setToolTip("Open the chosen gameplay save with your save key and see its values (alpha)."
                                 if target is not None else "Set up Save keys first (Editing, below).")

    def _edit(self, row) -> None:
        target = self._edit_target()
        if row is None or row.source is None:
            return
        if target is None:
            self.status.setText("Edit… needs your save key: set it up under Editing > Save keys.")
            return
        from .save_editor import SaveEditor
        key, exe, root = target
        from .save_codec import runner_signer
        runner = self.core.paths.runner_binary
        dlg = SaveEditor(row.source, row.reference, key, exe, root, self.run_up, self,
                         signer_from=lambda _keys: runner_signer(runner, exe) if runner.is_file() else None)
        dlg.exec()
        if dlg.copied is not None:
            self.refresh()
        dlg.deleteLater()

    def _scanned(self) -> None:
        """The list's scan ended: the Save keys row says what the kept key opened."""
        if self.list.key_status is None:
            return
        from .save_keys import OPENS
        total = self.list.gameplay_count()
        opened = sum(r.status == OPENS for r in self.list.rows)
        if total == 0:
            self.keys_state.setText("Kept. There are no gameplay saves to check yet.")
        elif opened == 0:
            self.keys_state.setText("Kept, but it opens none of your saves. A game update can change the key: "
                                    "set it up again.")
        else:
            self.keys_state.setText(f"Verified: opens {opened} of {total} gameplay save(s).")

    def _chosen(self) -> Path | None:
        items = self.backups.selectedItems()
        return Path(items[0].data(0, Qt.ItemDataRole.UserRole)) if items else None

    def _selection(self) -> None:
        self.restore_btn.setEnabled(self._chosen() is not None and not self.run_up())
        self.list._controls()

    def _export_saves(self) -> None:
        try:
            dialog = ExportDialog(Exporter(self.core), self)
            dialog.exec()
            dialog.deleteLater()
        except (ValueError, RunError, OSError) as e:
            self.status.setText(f"Cannot export saves: {e}")

    def _import_saves(self) -> None:
        try:
            dialog = ImportDialog(Importer(self.core), self)
            dialog.exec()
            dialog.deleteLater()
        except (ValueError, RunError, OSError) as e:
            self.status.setText(f"Cannot import saves: {e}")
        self.refresh()

    def _backup(self) -> str:
        try:
            root = self.core.save_root()
            p = saves.backup(root, root / saves.BACKUPS)
            self.status.setText(f"Backed up to {p}")
        except (ValueError, OSError) as e:
            self.status.setText(f"Backup failed: {e}")
        self.refresh()
        return self.status.text()

    def _save_keys(self) -> None:
        from .save_keys import find_exe, key_path
        from .save_keys_wizard import SaveKeysWizard, make_verify
        try:
            root = self.core.save_root()
            title = Title.read(self.core.paths.game)
        except (ValueError, OSError) as e:
            self.status.setText(f"Save keys need a readable game folder and save folder: {e}")
            return
        exe = find_exe(self.core.paths.game, title.stem)
        self.keys_wizard = SaveKeysWizard(key_path(root, title.stem), self.run_up, self._backup,
                                          lambda env: self.start_play(env) if self.start_play else None,
                                          make_verify(root, title.stem, title.config_id, exe), self)
        self.keys_wizard.setModal(False)
        self.keys_wizard.finished.connect(lambda _r: self.refresh())
        self.keys_wizard.show()

    def _restore(self) -> None:
        chosen = self._chosen()
        if chosen is None:
            return
        if self.run_up():
            self.status.setText("A run is up: restore only with no run.")
            return
        try:
            root = self.core.save_root()
        except ValueError as e:
            self.status.setText(str(e))
            return
        answer = QtWidgets.QMessageBox.question(
            self, "Restore saves",
            f"Replace the saves in\n{root}\nwith the backup {chosen.name}?\n\n"
            "The saves there now are backed up first.",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel)
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            result = saves.restore(root, root / saves.BACKUPS, chosen, self.run_up)
            message = f"Restored {chosen.name}."
            if result.before:
                message += f" Backup available to Restore: {result.before}. Previous saves kept in {result.retained}."
            if result.notice_warning:
                message += f" {result.notice_warning}"
            self.status.setText(message)
        except (saves.RestoreRefused, ValueError, OSError) as e:
            self.status.setText(f"Restore failed: {e}")
        self.refresh()


# Files


class FilesPage(QtWidgets.QWidget):
    def __init__(self, core: Core, bridge: Bridge):
        super().__init__()
        self.core = core
        self.bridge = bridge
        self.cancel = threading.Event()
        self.busy = False
        self.info = Label()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.results = QtWidgets.QTreeWidget()
        self.results.setHeaderLabels(["File", "Result", "Detail"])
        self.results.setRootIsDecorated(False)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.summary = Label("")
        self.summary.setWordWrap(True)
        self.quick_btn = QtWidgets.QPushButton("Quick check (names and sizes)")
        self.full_btn = QtWidgets.QPushButton("Full check (SHA-256)")
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.quick_btn.clicked.connect(self._quick)
        self.full_btn.clicked.connect(self._full)
        self.cancel_btn.clicked.connect(self.cancel.set)
        bridge.files_progress.connect(self._progress)
        bridge.files_done.connect(self._done)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.summary, 1)
        for b in (self.quick_btn, self.full_btn, self.cancel_btn):
            bar.addWidget(b)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.info)
        lay.addWidget(self.results, 1)
        lay.addWidget(self.progress)
        lay.addLayout(bar)
        self.refresh()

    def entries(self):
        path = self.core.paths.checksums
        if not path.is_file():
            return None, []
        return checksums.parse(path)

    def refresh(self) -> None:
        path = self.core.paths.checksums
        entries, errors = self.entries()
        if entries is None:
            self.info.setText(f"No checksum list. Put it at\n{path}\n"
                              "(lines '<sha256> <bytes> <path>', '#' comments; paths relative to the game folder).")
        else:
            total = sum(e.size for e in entries)
            self.info.setText(f"Game folder: {self.core.paths.game}\nList: {path}: {len(entries)} files, "
                              f"{human_size(total)}" + (f"; {len(errors)} lines not read" if errors else ""))
        self.quick_btn.setEnabled(entries is not None and not self.busy)
        self.full_btn.setEnabled(entries is not None and not self.busy)

    def _show(self, results, text: str) -> None:
        self.results.clear()
        bad = [r for r in results if r.status != "ok"]
        for r in bad:
            self.results.addTopLevelItem(QtWidgets.QTreeWidgetItem([r.path, r.status, r.detail]))
        if not bad and results:
            self.results.addTopLevelItem(QtWidgets.QTreeWidgetItem(["(every file checked is as listed)", "ok", ""]))
        self.results.resizeColumnToContents(0)
        self.summary.setText(text)

    def _quick(self) -> None:
        entries, _ = self.entries()
        if entries is None:
            return
        results = checksums.quick(self.core.paths.game, entries)
        self.progress.setValue(1000)
        self._show(results, "Quick check: " + checksums.summary(results, len(entries)))

    def _full(self) -> None:
        entries, _ = self.entries()
        if entries is None:
            return
        self.busy = True
        self.cancel.clear()
        self.cancel_btn.setEnabled(True)
        self.refresh()
        self.progress.setValue(0)
        self.summary.setText("Full check under way (low I/O priority)…")
        last = [0.0]

        def progress(done, total, path):
            now = time.monotonic()
            if now - last[0] > 0.2 or done == total:
                last[0] = now
                self.bridge.files_progress.emit(done >> 20, max(1, total >> 20), path)

        def work():
            try:
                results = checksums.full(self.core.paths.game, entries, progress, self.cancel)
                text = ("Full check cancelled: " if self.cancel.is_set() else "Full check: ") + \
                    checksums.summary(results, len(entries))
            except Exception as e:  # shown, not raised in a thread
                results, text = [], f"Full check failed: {e}"
            self.bridge.files_done.emit(results, text)
        run_in_thread(work)

    def _progress(self, done: int, total: int, path: str) -> None:
        self.progress.setValue(int(1000 * done / total))
        self.summary.setText(f"{done} of {total} MiB: {path}")

    def _done(self, results, text: str) -> None:
        self.busy = False
        self.cancel_btn.setEnabled(False)
        self.refresh()
        self._show(results, text)


# The window


class HelpPage(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(28, 22, 28, 22)
        self.setProperty("ownMargins", True)
        card = theme.Card()
        inner = QtWidgets.QVBoxLayout(card)
        inner.setContentsMargins(26, 20, 26, 20)
        inner.setSpacing(6)
        inner.addWidget(theme.label(WINDOW_TITLE, "heroTitle"))
        inner.addWidget(theme.label("Runs an Xbox Series title natively on Linux without Wine or Proton.", "subtitle"))
        inner.addWidget(theme.label("Host library and loader: MIT or Apache-2.0. Game fixes ported from larp and "
                                    "VIctory: GPL-3.0-or-later.", "subtitle", wrap=True))
        link = QtWidgets.QLabel('<a href="README.md">Read the guide</a>')
        link.setTextInteractionFlags(Qt.TextBrowserInteraction)
        link.linkActivated.connect(lambda url: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(README))))
        inner.addSpacing(6)
        inner.addWidget(link)
        layout.addWidget(card)
        layout.addWidget(UpdateCard(PROJECT_URL))
        layout.addStretch()


class MainWindow(QtWidgets.QMainWindow):
    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and not getattr(self, "_follows_screen", False):
            # The game opens where the compositor puts it, normally the screen the player works on: this window's.
            self._follows_screen = True
            handle.screenChanged.connect(self.screen_changed)
            self.screen_changed(handle.screen())

    def screen_changed(self, screen: QtGui.QScreen | None) -> None:
        size = autosetup.game_screen([screen_facts(screen)]) if screen is not None else None
        if size and size != self.core.display_size:
            self.core.display_size = size
            self.run_page.profiles.refresh()

    def __init__(self, core: Core):
        super().__init__()
        self.core = core
        self.bridge = Bridge()
        self.rec: RunRecord | None = core.current_run()
        self.tail = LogTail(self.rec.log) if self.rec else None
        self.was_running = self.rec is not None
        self.term_sent = False
        self.keep_open_asked = False  # Close was refused under the AppImage during a run
        self.checking = False
        self.message = ""
        self.setWindowTitle(WINDOW_TITLE)
        self._theme_file = core.paths.own_settings.parent / "theme"
        saved_theme = "default"
        try:
            if self._theme_file.is_file():
                saved_theme = self._theme_file.read_text(encoding="utf-8").strip() or "default"
        except OSError:
            pass
        if saved_theme in theme.THEMES and saved_theme != theme.CURRENT:
            theme.set_theme(QtWidgets.QApplication.instance(), saved_theme)
        else:
            theme.apply(QtWidgets.QApplication.instance())
        self.resize(*PLAYER_SIZE)

        self.settings = SettingsPage(core)
        self.settings.detect_btn.clicked.connect(self.detect_controllers)
        self.run_page = RunPage(core, self.settings)
        self.run_page.card.activated.connect(self.pick_card)
        self.run_page.use_auto.clicked.connect(lambda: self.pick_card(0))
        self.run_page.recheck.clicked.connect(self.recheck_folder)
        self.run_page.choose.clicked.connect(self.choose_game_folder)
        self.run_page.detect.clicked.connect(self.detect_controllers)
        self.run_page.more.clicked.connect(lambda: self.tabs.setCurrentWidget(self.settings))
        self.run_page.shader_details.clicked.connect(lambda: self.open_tool(self.prepare_page))
        self.run_page.open_prepare.triggered.connect(lambda: self.open_tool(self.prepare_page))
        self.run_page.rebuild.triggered.connect(self.rebuild_shaders)
        self.files_ok = self.check_folder()
        self.prepare_page = PreparePage(core)
        self.preparing = core.preparer.running()
        self.prepare_page.rebuild.clicked.connect(self.rebuild_shaders)
        self.prepare_page.start_btn.clicked.connect(self.prepare)
        self.prepare_page.stop_btn.clicked.connect(self.stop_prepare)
        self.history = HistoryPage(core, self.bridge, self.running_dir)
        self.history.latest.connect(self.show_last_run)
        self.settings.changed.connect(self.settings_changed)
        self.settings_changed()
        self.saves = SavesPage(core, self.run_up)
        self.saves.start_play = self.play
        self.files = FilesPage(core, self.bridge)
        from .folders_page import FoldersPage
        self.folders = FoldersPage(core, self.run_up)
        from .bench_page import BenchPage
        self.bench_page = BenchPage(core, self.run_up)
        from .hardware_page import HardwarePage
        self.hardware_page = HardwarePage(core)
        from .textures_page import TexturesPage
        self.textures_page = TexturesPage(core)
        from .scripting_page import ScriptingPage
        self.scripting_page = ScriptingPage(core)
        from .mods_page import ModsPage
        self.mods_page = ModsPage(core)
        self.mods_page.changed.connect(self.settings_changed)
        self.textures_page.changed.connect(self.settings.refresh)
        self.settings.changed.connect(self.textures_page.refresh)
        self.tabs = theme.SideNav()
        extras = ()
        from .owner_addons import SWITCH, products_page
        if any(s.id == SWITCH for s in core.table.switches):
            self.products = products_page(core, self.settings)
            extras = ((self.products, "Owned products", "package", False),)
        groups = (("Game", ((self.run_page, "Play", "play", True),
                            (self.settings, "Settings", "gear", False),
                            (self.mods_page, "Mods", "puzzle", False),
                            *extras)),
                  ("Maintenance", ((self.prepare_page, "Prepare", "refresh", False),
                                   (self.history, "History", "clock", False),
                                   (self.bench_page, "Benchmark", "chart", False),
                                   (self.hardware_page, "Hardware", "chip", False),
                                   (self.textures_page, "Cached Textures", "layers", False),
                                   (self.saves, "Saves", "save", False),
                                   (self.folders, "Folders", "folder", False))),
                  ("About", ((self.scripting_page, "Scripting", "script", False),
                             (HelpPage(), "Help", "help", False))))
        self._nav_icons: list[tuple[int, str, bool]] = []
        for group, pages in groups:
            self.tabs.add_group(group)
            for page, name, icon_kind, accent in pages:
                color = theme.SIG_ACCENT if accent else (theme.MUTED if icon_kind == "help" else theme.SUBTEXT)
                self.tabs.addTab(page, name, theme.icon(icon_kind, color))
                self._nav_icons.append((self.tabs.nav.count() - 1, icon_kind, accent))
        # The game files check sits on the Folders page, under the folders, when a checksum list exists.
        if core.paths.checksums.is_file():
            self.files_box = self.folders.add_section("Game files", self.files)
        else:
            self.files_box = None
            self.files.setParent(self)
            self.files.hide()

        self.tabs.currentChanged.connect(self._page_shown)
        self.show_prepare_tools()
        self.state = Label("")
        self.state.setObjectName("footer")
        self.state.setWordWrap(True)
        self.pads_btn = QtWidgets.QPushButton("Controllers")
        self.pads_btn.clicked.connect(self.controllers)
        self.check_btn = QtWidgets.QPushButton("Check")
        self.check_btn.setToolTip("run-native.sh --check: the runner's windowless import check")
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.setObjectName("primary")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setObjectName("stop")
        self.play_btn.setMinimumWidth(150)
        self.check_btn.clicked.connect(self.check)
        self.play_btn.clicked.connect(self.play)
        self.stop_btn.clicked.connect(self.stop)
        self.run_page.actions.addWidget(self.stop_btn)
        self.run_page.actions.addWidget(self.play_btn)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(28, 6, 28, 10)
        bar.addWidget(self.state, 1)
        self.settings.tools.addWidget(self.pads_btn)
        self.settings.tools.addWidget(self.check_btn)

        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        side = QtWidgets.QVBoxLayout(sidebar)
        side.setContentsMargins(12, 18, 12, 14)
        side.setSpacing(2)
        side.addWidget(theme.label("nativ64", "appName"))
        side.addWidget(theme.label("LAUNCHER", "appTag"))
        side.addSpacing(6)
        side.addWidget(self.tabs.nav, 1)
        side_foot = QtWidgets.QHBoxLayout()
        side_foot.setContentsMargins(6, 4, 2, 0)
        version = theme.label(WINDOW_TITLE.rsplit(" ", 1)[-1], "subtitle")
        self.theme_btn = QtWidgets.QToolButton()
        self.theme_btn.setObjectName("themeToggle")
        self.theme_btn.setCheckable(True)
        self.theme_btn.setChecked(theme.CURRENT != "default")
        self.theme_btn.setAutoRaise(True)
        self.theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_btn.setIconSize(QtCore.QSize(15, 15))
        self.theme_btn.setAccessibleName("Switch color theme")
        self.theme_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.theme_btn.customContextMenuRequested.connect(self._show_theme_menu)
        self.theme_btn.clicked.connect(self.toggle_theme)
        self._refresh_theme_btn()
        side_foot.addWidget(version, 1)
        side_foot.addWidget(self.theme_btn)
        side.addLayout(side_foot)

        header = QtWidgets.QFrame()
        header.setObjectName("header")
        head = QtWidgets.QHBoxLayout(header)
        head.setContentsMargins(24, 10, 24, 10)
        self.pill = theme.Pill()
        self.page_title = theme.label(self.tabs.tabText(0), "pageTitle")
        head.addWidget(self.page_title, 1)
        head.addWidget(self.pill)

        content = QtWidgets.QWidget()
        content.setObjectName("content")
        right = QtWidgets.QVBoxLayout(content)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(header)
        right.addWidget(self.tabs, 1)
        right.addLayout(bar)

        central = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(sidebar)
        lay.addWidget(content, 1)
        self.setCentralWidget(central)

        self.bridge.check_done.connect(self._check_done)
        self.bridge.run_summary.connect(self._summary)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000)
        self.tick()
        self.history.reload()

    def _refresh_theme_btn(self) -> None:
        custom = theme.CURRENT != "default"
        label = theme.THEME_LABELS.get(theme.CURRENT, theme.CURRENT)
        idx = theme.THEME_ORDER.index(theme.CURRENT) if theme.CURRENT in theme.THEME_ORDER else 0
        nxt = theme.THEME_LABELS[theme.THEME_ORDER[(idx + 1) % len(theme.THEME_ORDER)]]
        self.theme_btn.setChecked(custom)
        self.theme_btn.setIcon(theme.icon("brush", theme.SIG_ACCENT if custom else theme.SUBTEXT, 20))
        self.theme_btn.setToolTip(f"Theme: {label} (click for {nxt}, right-click for menu)")

    def _show_theme_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self.theme_btn)
        for key in theme.THEME_ORDER:
            act = menu.addAction(theme.THEME_LABELS[key])
            act.setCheckable(True)
            act.setChecked(theme.CURRENT == key)
            act.triggered.connect(lambda _=False, k=key: self._pick_theme(k))
        menu.exec(self.theme_btn.mapToGlobal(pos))

    def _pick_theme(self, name: str) -> None:
        self.apply_theme(name)
        try:
            self._theme_file.parent.mkdir(parents=True, exist_ok=True)
            self._theme_file.write_text(theme.CURRENT + "\n", encoding="utf-8")
        except OSError:
            pass

    def apply_theme(self, name: str) -> None:
        theme.set_theme(QtWidgets.QApplication.instance(), name)
        self._refresh_theme_btn()
        for row, icon_kind, accent in self._nav_icons:
            color = theme.SIG_ACCENT if accent else (theme.MUTED if icon_kind == "help" else theme.SUBTEXT)
            item = self.tabs.nav.item(row)
            if item is not None:
                item.setIcon(theme.icon(icon_kind, color))
        self.run_page.danger_icon.setPixmap(theme.icon("alert", theme.SIG_WARN, 20).pixmap(20, 20))
        for badge in self.findChildren(StatusLabel):
            badge.refresh_style()
        self.run_page.profiles.refresh_setup()
        self.prepare_page.show_stamp()
        self.bench_page.chart.update()
        theme.polish(self.pill)

    def toggle_theme(self) -> None:
        order = theme.THEME_ORDER
        idx = order.index(theme.CURRENT) if theme.CURRENT in order else 0
        self._pick_theme(order[(idx + 1) % len(order)])

    def open_tool(self, page) -> None:
        self.tabs.setCurrentWidget(page)

    def _page_shown(self, index: int) -> None:
        self.page_title.setText(self.tabs.tabText(index))
        if self.tabs.currentWidget() is self.saves:
            self.saves.refresh()
        elif self.tabs.currentWidget() is self.folders and not self.folders.busy:
            self.folders.refresh()
        elif self.tabs.currentWidget() is self.bench_page:
            self.bench_page.reload()
        elif self.tabs.currentWidget() is self.hardware_page:
            self.hardware_page.reload()
        elif self.tabs.currentWidget() is self.textures_page:
            self.textures_page.refresh()

    # Under the AppImage the game's runner and libraries are files of the launcher's mount, which goes away when the
    # launcher quits. Code the game had not run yet then can't load, and the game crashes (SIGBUS).
    KEEP_OPEN = "Keep the launcher open while the game runs: the game loads its files from the launcher's AppImage."

    def closeEvent(self, event):
        if os.environ.get("APPIMAGE") and (self.run_up() or self.core.preparer.running()):
            self.keep_open_asked = True
            self.state.setText(self.KEEP_OPEN)
            self.showMinimized()
            event.ignore()
            return
        if self.bench_page.running():
            self.tabs.setCurrentWidget(self.bench_page)
            self.bench_page.state.setText("A benchmark is running. Stop it and wait for its report before closing.")
            event.ignore()
            return
        dialog = self.findChild(TransferDialog)
        if dialog is not None and dialog.isVisible():
            if dialog.scanning:
                dialog.request_cancel()
            else:
                dialog.status.setText('Read the result, then close this dialog before exiting.')
            dialog.raise_()
            event.ignore()
        else:
            super().closeEvent(event)

    def settings_changed(self) -> None:
        c = self.core.compose()
        self.run_warnings = c.errors + c.warnings
        self.prepare_binary = Path(c.set.get("NATIV64_RUN") or self.core.paths.runner_binary)
        fill_card_picker(self.run_page.card, self.core)
        self.show_prepare_tools()
        sole = self.core.paths.detected.sole_vendor()
        mismatch = bool(sole and sole != c.card)
        if mismatch:
            self.run_page.use_auto.setText(f"Use {sole.upper()}")
        self.run_page.use_auto.setVisible(mismatch)
        note = self.core.card_status(c)
        self.run_page.badges["Graphics card"].setText("check" if note else "ok")
        self.run_page.card_note.setText(note)
        self.run_page.card_note.setVisible(bool(note))
        pad = self.settings.combos[PAD_PREFERENCE]
        if pad.currentData():
            controller = pad.currentText()
            if controller.startswith("Saved controller"):
                controller += ": " + pad.currentData().split("/")[-1]
        elif self.settings.pad_inventory and pad.currentText().startswith("Automatic:"):
            controller = pad.currentText()
        else:
            controller = "Automatic. The game uses the first controller it finds."
        self.run_page.badges["Controller"].setText("saved" if pad.currentData() else "auto")
        self.run_page.controller.setText(controller)
        self.prepare_page.show_stamp()

    def show_prepare_tools(self) -> None:
        """Prepare's cache-clearing buttons (vkx's pipeline store's binaries and the driver caches) and the
        pipeline store the Prepare page shows."""
        self.run_page.rebuild.setVisible(True)
        self.prepare_page.rebuild.setVisible(True)
        self.prepare_page.tip.setVisible(True)
        self.vkx_cache = self.core.vkx_pipeline_cache()

    def _show_run_telemetry(self, run: history.Run) -> None:
        s = run.summary
        fg_total, fg_real = s.get("fg_total"), s.get("fg_real")
        stats = s.get("vkx") or s.get("world") or s.get("front")
        if fg_total and fg_real and "mean" in fg_total and "mean" in fg_real:
            fps = fg_total["mean"]
            ms = 1000.0 / fps if fps > 0 else None
            self.run_page.set_telemetry("LAST FPS", fps, ms, "RENDERED", f"{fg_real['mean']:.1f} FPS",
                                        "DURATION", history.fmt_length(run.length))
        elif stats and "mean" in stats:
            fps = stats["mean"]
            ms = 1000.0 / fps if fps > 0 else None
            third = f"{stats['median']:.1f} FPS" if "median" in stats else "—"
            self.run_page.set_telemetry("LAST AVG", fps, ms, "MEDIAN", third,
                                        "DURATION", history.fmt_length(run.length))

    def show_last_run(self, run: history.Run) -> None:
        if self.rec or self.checking or self.message:
            return
        page = self.run_page
        ended = ("closed" if run.exit == 0 else "no exit recorded" if run.exit is None
                 else f"ended with exit {run.exit}")
        page.summary.setText(self.last_run_text(run, ended))
        self._show_run_telemetry(run)
        page.folder_path = str(run.dir)
        page.open_btn.setEnabled(True)
        page.pending_log = run.dir / "title.log"
        page.show_log(page.log_toggle.isChecked())

    @staticmethod
    def last_run_text(run: history.Run, ended: str) -> str:
        text = f"Last run: {when(run.start)[:16]}, {ended}"
        if timing := history.vkx_timing(run.summary):
            return f"{text}, {timing}."
        stats = run.summary.get("world") or run.summary.get("front") or {}
        if "mean" in stats:
            where = "world" if run.summary.get("world") else "front end"
            text += f", {stats['mean']:.1f} fps average ({where})"
        return text + "."

    def pick_card(self, index: int) -> None:
        self.core.store.set_many({"card": self.run_page.card.itemData(index)})
        self.settings.refresh()

    def check_folder(self) -> bool:
        ok, text = self.core.title_files()
        self.run_page.badges["Game files"].setText("ok" if ok else "missing")
        self.run_page.game.setText(text)
        return ok

    def recheck_folder(self) -> None:
        self.files_ok = self.check_folder()
        self.tick()

    def choose_game_folder(self) -> None:
        start = str(self.core.paths.game) if self.core.paths.game.is_dir() else str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose the game folder (the one with MicrosoftGame.config)", start)
        if not folder:
            return
        write_game_dir(self.core.paths.config, folder)
        self.core.paths.game = Path(folder)
        self.recheck_folder()

    def running_dir(self) -> str | None:
        return self.rec.dir if self.rec and self.core.runner.running(self.rec) else None

    def run_up(self) -> bool:
        return bool(self.core.runner.title_up()) or self.core.runner.running(self.rec)

    def tick(self) -> None:
        running = self.core.runner.running(self.rec)
        preparing = self.core.preparer.running()
        self.prepare_page.follow()
        if self.preparing and not preparing:
            self.prepare_page.follow()
            self.prepare_page.show_stamp()
            self.message = self.prepare_page.progress_state.status()
        self.preparing = preparing
        others = [p for p in self.core.runner.title_up()
                  if not (self.rec and p in self.core.runner.titles_of(self.rec))]
        if self.rec and self.tail:
            if self.tail.poll():
                self.run_page.log.setPlainText("\n".join(self.tail.lines))
                self.run_page.log.verticalScrollBar().setValue(self.run_page.log.verticalScrollBar().maximum())
            self.run_page.fps.setText(self.tail.fps or "no frame-rate line yet")
            self.run_page.folder.setText(self.rec.dir)
            self.run_page.folder_path = str(self.rec.dir)
            self.run_page.open_btn.setEnabled(True)
        if running:
            titles = self.core.runner.titles_of(self.rec)
            el = history.fmt_length(time.time() - self.rec.started)
            self.run_page.elapsed.setText(el)
            what = f"running (pid {titles[0].pid})" if titles else "starting"
            if self.term_sent:
                what += ", SIGTERM sent"
            self.run_page.state.setText(what)
            fps = self.tail.fps if self.tail else None
            if self.tail and self.tail.live_fps is not None:
                third_l = "RENDERED" if self.tail.live_rendered is not None else "STATE"
                third_v = f"{self.tail.live_rendered:.1f} FPS" if self.tail.live_rendered is not None else "LIVE"
                self.run_page.set_telemetry("LIVE FPS", self.tail.live_fps, self.tail.live_ms,
                                            third_l, third_v, "ELAPSED", el)
            else:
                self.run_page.set_telemetry("LIVE FPS", None, None, "STATE", "STARTING", "ELAPSED", el)
            if self.term_sent:
                self.state.setText("Stop sent. Press Force stop if the game does not close.")
            else:
                self.state.setText(f"Running for {el}." + (f" {fps}" if fps else "")
                                   + (f" {self.KEEP_OPEN}" if self.keep_open_asked else ""))
        elif self.was_running and self.rec:
            self.was_running = False
            self.keep_open_asked = False
            self.run_page.state.setText("ended")
            self.message = "Run ended; reading its log…"
            self.state.setText(self.message)
            rec = self.rec
            run_in_thread(lambda: self.bridge.run_summary.emit(history.load_run(Path(rec.dir), self.core.cache)))
        elif others:
            self.state.setText(f"A {self.core.runner.name} not started here is up (pid {others[0].pid}): Play is off.")
        elif preparing and not self.core.preparer.ours():
            pids = ", ".join(str(p.pid) for p in self.core.preparer.procs())
            self.state.setText(f"A prepare started elsewhere is running (pid {pids}): Play is off until it ends.")
        elif preparing:
            self.state.setText(f"A prepare is running: Play is off until it ends. {self.prepare_page.progress_state.status()}")
        else:
            idle = "Ready." if self.files_ok else "Choose the game folder to play."
            self.state.setText(self.saves.recovery_notice or self.message or idle)
        run_up = running or bool(others)
        self.prepare_page.update_state(preparing, run_up)
        self.run_page.profiles.set_run_up(bool(run_up or preparing))
        if not self.files_ok:
            self.prepare_page.start_btn.setEnabled(False)
            self.prepare_page.why.setText("Choose the game folder before preparing shaders.")
        state = self.core.preparer.readiness(self.prepare_binary)
        progress = None
        if preparing:
            progress = self.prepare_page.progress_state.status() if self.core.preparer.ours() else "Preparing elsewhere."
        cache_note = core_mod.vkx_cache_note(self.vkx_cache) if not preparing else ""
        self.run_page.show_shaders(state, self.files_ok, progress, self.prepare_page.stamp, cache_note)
        lines = list(self.run_warnings)
        if not preparing and state not in {"ready", "missing-binary"}:
            lines.append({"other-card": prep.HINT_CARD, "other-translator": prep.HINT_TRANSLATOR}.get(state, prep.HINT))
        hint = "\n".join(lines)
        self.run_page.hint.setText(hint)
        self.run_page.hint.setVisible(bool(hint))
        self.play_btn.setEnabled(self.files_ok and not run_up and not self.checking and not preparing)
        if running:
            self.run_page.summary.setText(self.state.text())
        self.stop_btn.setEnabled(running)
        self.stop_btn.setText("Force stop" if running and self.term_sent else "Stop")
        self.check_btn.setEnabled(not running and not others and not self.checking)
        self.pads_btn.setEnabled(self.check_btn.isEnabled())
        self.settings.detect_btn.setEnabled(self.check_btn.isEnabled())
        self.run_page.detect.setEnabled(self.settings.detect_btn.isEnabled())
        if running:
            self.pill.show_state("Running", "running")
            self.run_page.headline.setText("Running")
        elif others:
            self.pill.show_state("Running elsewhere", "busy")
            self.run_page.headline.setText("Running elsewhere")
        elif preparing:
            self.pill.show_state("Preparing", "busy")
            self.run_page.headline.setText("Preparing shaders")
        else:
            self.pill.show_state("Stopped", "stopped")
            self.run_page.headline.setText("Ready to play" if self.play_btn.isEnabled() else "Not ready yet")
        self.saves._selection()

    def folder_allows_start(self) -> bool:
        self.files_ok = self.check_folder()
        if self.files_ok:
            return True
        self.message = ""
        self.tick()
        return False

    def not_started(self, reason: str) -> None:
        self.message = f"Not started: {reason}"
        self.state.setText(self.message)
        QtWidgets.QMessageBox.warning(self, "Not started", mask_user(reason))

    def play(self, once: dict | None = None) -> RunRecord | None:
        """Starts the game; `once` adds variables to this run only (Save keys)."""
        if not self.folder_allows_start():
            return None
        self.settings._extra_done()
        try:
            self.rec = self.core.play(once or None)
        except RunError as e:
            self.not_started(str(e))
            return None
        except OSError as e:
            self.not_started(f"Could not start the run: {e}")
            return None
        self.saves.edits.refresh()  # the started run took the in-game edits
        self.run_page.pending_log = None
        self.tail = LogTail(self.rec.log)
        self.was_running = True
        self.term_sent = False
        self.run_page.result.setText("")
        self.run_page.libraries.update_error("")
        self.run_page.log.clear()
        self.tick()
        return self.rec

    def rebuild_shaders(self) -> None:
        if not self.folder_allows_start():
            self.not_started("Choose the game folder before rebuilding shaders.")
            return
        self.settings._extra_done()
        try:
            inventory = self.core.cache_inventory()
        except (OSError, prep.PrepareError) as e:
            self.not_started(str(e))
            return
        names = "\n".join(name for name, _ in inventory.entries) or "No cache files found."
        where = f"{self.core.vkx_pipeline_cache() or 'the pipeline cache'} and {self.core.paths.driver_caches}"
        after = ("Prepare then rebuilds every pipeline the game has used. That takes several minutes. "
                 "Play without preparing and the first minutes stutter.")
        prompt = (f"Delete these entries in {where} ({human_size(inventory.size)} on disk)?"
                  f"\n\n{names}\n\n{after}")
        buttons = QtWidgets.QMessageBox.StandardButton
        if QtWidgets.QMessageBox.question(self, "Rebuild shader cache?", mask_user(prompt),
                                          buttons.Yes | buttons.Cancel, buttons.Cancel) == buttons.Yes:
            self._prepare(inventory)

    def prepare(self) -> None:
        self._prepare()

    def _prepare(self, inventory=None) -> None:
        if not self.folder_allows_start():
            return
        self.settings._extra_done()
        try:
            self.core.prepare(clear=inventory)
        except prep.PrepareError as e:
            self.not_started(str(e))
            return
        self.preparing = True
        self.prepare_page._seen = None
        self.prepare_page.libraries.update_error("")
        self.prepare_page.log.clear()
        self.prepare_page.status.setText("Starting…")
        self.prepare_page.bar.setValue(0)
        self.tick()

    def stop_prepare(self) -> None:
        sent = self.core.preparer.stop()
        self.prepare_page.status.setText(
            "Stopping: the item in hand finishes first." if sent else "No prepare process found; nothing sent.")
        self.tick()

    def stop(self) -> None:
        if not self.rec:
            return
        kill = self.term_sent
        sent = self.core.runner.stop(self.rec, kill=kill)
        if sent:
            self.term_sent = True
            self.run_page.result.setText(f"{'SIGKILL' if kill else 'SIGTERM'} sent to {', '.join(map(str, sent))}."
                                         + ("" if kill else " A second click on the button sends SIGKILL."))
        else:
            self.run_page.result.setText(f"No {self.rec.name} of this run found yet; nothing sent.")
        self.tick()

    def detect_controllers(self) -> None:
        self.settings._extra_done()
        self._start_check("Detect controllers", lambda: self.core.list_pads(picker=True))

    def controllers(self) -> None:
        self.settings._extra_done()
        self._start_check("Controllers", self.core.list_pads)

    def check(self) -> None:
        self._start_check("Check", self.core.check)

    def _start_check(self, label, action) -> None:
        self.checking = True
        self.check_label = label
        self.message = f"{label} under way…"
        self.tick()
        run_in_thread(lambda: self.bridge.check_done.emit(*action()))

    def _check_done(self, code: int, text: str) -> None:
        self.checking = False
        self.run_page.libraries.update_error(text if code else "")
        if self.check_label == "Detect controllers" and code == 0:
            self.settings.pad_inventory = text
            self.settings.refresh()
            rows = picker_rows(text, False)
            self.message = f"Found {len(rows)} usable controller(s)." if rows else "No usable controller found."
            self.tick()
            return
        last = [line for line in text.splitlines() if line.strip()][-12:]
        self.message = f"{self.check_label}: exit {code}" + (" (passed)" if code == 0 else " (failed)")
        self.run_page.result.setText(f"{self.check_label}: exit {code}")
        self.run_page.pending_log = None
        self.run_page.log.setPlainText(text[-200000:])
        self.run_page.summary.setText(self.message)
        self.run_page.log.setToolTip(mask_user("\n".join(last)))
        self.tick()

    def _summary(self, run: history.Run) -> None:
        line = history.one_line(run)
        self.run_page.result.setText(line)
        if run.exit and self.tail:
            self.run_page.libraries.update_error("\n".join(self.tail.lines))
        ended = ("You stopped the game" if self.term_sent else "The game closed" if run.exit == 0
                 else "The game stopped unexpectedly")
        self.message = f"{ended} after {history.fmt_length(run.length)}."
        self.run_page.summary.setText(self.last_run_text(run, ended.lower()))
        self._show_run_telemetry(run)
        self.state.setText(self.message)
        self.term_sent = False
        self.history.reload()
        self.saves.refresh()


def save_window_icon(path: Path) -> None:
    """The game window's icon as a picture: the theme's applications-games. vkx's SDL window can only send a
    picture (NATIV64_WINDOW_ICON_PNG), not an icon name."""
    icon = QtGui.QIcon.fromTheme("applications-games")
    if icon.isNull():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    icon.pixmap(256, 256).save(str(path), "PNG")


def screen_facts(screen: QtGui.QScreen) -> tuple[int, int, float]:
    size = screen.size()
    return size.width(), size.height(), screen.devicePixelRatio()


def display_size(app: QtWidgets.QApplication) -> tuple[int, int] | None:
    """Before the window is shown, the screen the game most likely opens on (autosetup.game_screen), in device
    pixels: the game's output size when Resolution is not set. MainWindow then follows its own screen."""
    return autosetup.game_screen(screen_facts(s) for s in app.screens())


def run_gui(core: Core) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName("nativ64-launcher")
    app.setDesktopFileName("nativ64-launcher" if desktop.has_entry(core.paths) else "")
    save_window_icon(core.paths.window_icon)
    core.display_size = display_size(app)
    w = MainWindow(core)
    w.show()
    # The release check, once per start; a newer release shows a line on the Play page.
    check = StartupCheck(PROJECT_URL, w)
    check.found.connect(w.run_page.show_update)
    QtCore.QTimer.singleShot(0, check.start)
    return app.exec()
