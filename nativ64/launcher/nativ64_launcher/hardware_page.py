"""Maintenance > Hardware: what the card offers and what vkx would choose on it (hardware.py).

The report comes from the runner in a thread the first time the page shows, and again when the card or the runner
changes or on Refresh. Sections: the card, its memory and where frame data lives, its queue families and the queues
vkx uses, and the features vkx checks. Copy report puts the raw text on the clipboard."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt, Signal

from . import card_policy, hardware, theme
from .gui import Label, run_in_thread


# The card policy's kinds in the order and words the Hardware page shows them.
DEFAULT_KINDS = {"fixed": "Always", "default": "Auto", "only": "Offered", "note": "Note", "engine": "Engine"}


class Signals(QtCore.QObject):
    done = Signal(int, str, str)  # generation, text, why


def _table(headers: list[str], rows: list[list[str]]) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(len(rows), len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
    t.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            t.setItem(r, c, QtWidgets.QTableWidgetItem(value))
    t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    t.setFixedHeight(t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(len(rows))) + 4)
    return t


class HardwarePage(QtWidgets.QWidget):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.signals = Signals()
        self.signals.done.connect(self._done)
        self.generation = 0
        self.busy = False
        self.text = ""
        self.shown_key = None
        self.pick: str | None = None  # another card of the system (a name or pci:ADDRESS); None: the one Play uses
        self.run_card: dict[str, str] = {}  # the card Play uses, from its report
        # With more than one card in the system: which one the page shows.
        self.card_box = QtWidgets.QComboBox()
        self.card_box.setAccessibleName("Graphics card")
        self.card_box.setToolTip("The cards in this computer. Play uses the one marked so (Settings > Graphics card).")
        self.card_box.activated.connect(self._pick_card)
        self.card_box.hide()
        intro = Label("What your graphics card offers and what the engine picks on it: memory, queues and the "
                      "features it uses. The launcher asks the runner, which opens the card briefly without "
                      "starting the game.")
        intro.setWordWrap(True)
        self.status = Label("")
        self.status.setWordWrap(True)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(lambda: self.load(refresh=True))
        self.copy_btn = QtWidgets.QPushButton("Copy report")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self.copy_report)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.card_box)
        bar.addWidget(self.status, 1)
        bar.addWidget(self.refresh_btn)
        bar.addWidget(self.copy_btn)
        self.body = QtWidgets.QWidget()
        self.sections = QtWidgets.QVBoxLayout(self.body)
        self.sections.setContentsMargins(0, 0, 0, 0)
        self.sections.setSpacing(10)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(self.body)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(bar)
        lay.addWidget(scroll, 1)

    # The report comes from the runner off the window's thread.
    def load(self, refresh: bool = False) -> None:
        if self.busy:
            return
        self.busy = True
        self.generation += 1
        gen = self.generation
        self.refresh_btn.setEnabled(False)
        self.status.setText("Asking the runner about the card…")

        pick = self.pick

        def work():
            try:
                text, why = self.core.hardware_report(refresh=refresh, pick=pick)
            except Exception as e:  # noqa: BLE001 - shown on the page
                text, why = "", str(e)
            self.signals.done.emit(gen, text, why)

        run_in_thread(work)

    def reload(self) -> None:
        """When the page shows: ask only if the card or runner changed since the shown report (another card the
        player picked stays shown)."""
        if self.pick is not None:
            return
        key = hardware.cache_key(self.core.hardware_gpu(), self.core.paths.runner_binary)
        if key != self.shown_key:
            self.load()

    def _done(self, gen: int, text: str, why: str) -> None:
        if gen != self.generation:
            return
        self.busy = False
        self.refresh_btn.setEnabled(True)
        if not text:
            self.status.setText(f"No hardware report: {why}")
            return
        if self.pick is None:
            self.shown_key = hardware.cache_key(self.core.hardware_gpu(), self.core.paths.runner_binary)
            self.run_card = hardware.parse(text).card
        self.show_report(text)
        self._fill_cards()
        self.status.setText("")

    def _is_run_card(self, gpu: dict[str, str]) -> bool:
        if self.run_card.get("pci") and gpu.get("pci"):
            return gpu["pci"] == self.run_card["pci"]
        return gpu.get("name") == self.run_card.get("name")

    def _fill_cards(self) -> None:
        """The card list from the report: shown only when the system has more than one Vulkan device."""
        r = hardware.parse(self.text)
        gpus = r.gpus
        self.card_box.blockSignals(True)
        self.card_box.clear()
        for g in gpus:
            label = hardware.gpu_label(g) + (" - Play uses this card" if self._is_run_card(g) else "")
            self.card_box.addItem(label, g)
        shown = next((i for i, g in enumerate(gpus) if (g.get("pci") and g.get("pci") == r.card.get("pci")) or
                      (not g.get("pci") and g.get("name") == r.card.get("name"))), 0)
        self.card_box.setCurrentIndex(shown)
        self.card_box.blockSignals(False)
        self.card_box.setVisible(len(gpus) > 1)

    def _pick_card(self, index: int) -> None:
        gpus = [self.card_box.itemData(i) for i in range(self.card_box.count())]
        g = gpus[index]
        self.pick = None if self._is_run_card(g) else hardware.gpu_pick(g, gpus)
        self.load()

    def copy_report(self) -> None:
        if self.text:
            QtWidgets.QApplication.clipboard().setText(self.text)
            self.status.setText("Report copied.")

    def _clear(self) -> None:
        while self.sections.count():
            item = self.sections.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _section(self, title: str) -> QtWidgets.QVBoxLayout:
        card = theme.Card()
        v = QtWidgets.QVBoxLayout(card)
        v.setContentsMargins(18, 12, 18, 14)
        v.addWidget(theme.label(title, "heading"))
        self.sections.addWidget(card)
        return v

    def _defaults(self, name: str, vram: str) -> None:
        """Defaults for this card: every card policy rule (card_policy.txt) that matches it, with its reason."""
        try:
            mib = int(vram)
        except ValueError:
            mib = 0
        rules = [r for r in card_policy.rules_for(card_policy.vendor_of(name), name)
                 if not (r.min_vram_mib and mib and mib < r.min_vram_mib)]
        if not name or not rules:
            return
        v = self._section("Defaults for this card")
        intro = Label("What the launcher and engine decide from this card. Always: you can't change it. Auto: what "
                      "Settings: Auto picks; you can change it under Custom. Offered: options only some cards get.")
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        v.addWidget(intro)
        grid = QtWidgets.QFormLayout()
        for kind in DEFAULT_KINDS:
            for r in (r for r in rules if r.kind == kind):
                why = Label(r.why)
                why.setWordWrap(True)
                why.setToolTip(r.id)
                grid.addRow(Label(DEFAULT_KINDS[kind]), why)
        v.addLayout(grid)

    def show_report(self, text: str) -> None:
        self.text = text
        self.copy_btn.setEnabled(True)
        r = hardware.parse(text)
        self._clear()
        c = r.card
        v = self._section("Card")
        rows = [("Name", c.get("name", "?")),
                ("Driver", f"{c.get('driver', '')} {c.get('driver_version', '')}".strip() or "?"),
                ("Vulkan", c.get("vulkan", "?")),
                ("Video memory", hardware.mib_text(c.get("video_memory_mib", ""))),
                ("Type", c.get("type", "?")),
                ("PCI", c.get("pci", "?"))]
        grid = QtWidgets.QFormLayout()
        for k, val in rows:
            value = Label(val)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addRow(Label(k), value)
        v.addLayout(grid)

        m = r.memory
        v = self._section("Memory")
        sentence = Label(hardware.arena_sentence(r))
        sentence.setWordWrap(True)
        v.addWidget(sentence)
        rebar = "Yes" if m.get("rebar") == "yes" else "No"
        if m.get("rebar") == "yes":
            rebar += f", {hardware.mib_text(m.get('bar_mib', ''))} window"
            if m.get("full_bar") == "0":
                rebar += " (smaller than the card's memory)"
        v.addWidget(Label(f"Resizable BAR: {rebar}"))
        if m.get("requirements", "ok") != "ok":
            need = Label(f"The engine can't start on this card: {m['requirements']}")
            need.setWordWrap(True)
            need.setObjectName("warn")
            v.addWidget(need)
        v.addWidget(_table(["Heap", "Size", "Budget", "On the card"],
                           [[h["index"], hardware.mib_text(h.get("size_mib", "")),
                             hardware.mib_text(h["budget_mib"]) if "budget_mib" in h else "-",
                             "yes" if h.get("device_local") == "1" else "no"] for h in r.heaps]))
        v.addWidget(_table(["Type", "Heap", "Properties", "Buffers"],
                           [[t["index"], t.get("heap", "?"), t.get("flags", "").replace(",", ", ").replace("_", " "),
                             "yes" if t.get("buffers") == "1" else "no"] for t in r.types]))

        v = self._section("Queues")
        line = Label(hardware.queue_sentence(r))
        line.setWordWrap(True)
        v.addWidget(line)
        v.addWidget(_table(["Family", "Can do", "Queues", "Timestamp bits"],
                           [[f["index"], f.get("flags", "").replace(",", ", ").replace("_", " "), f.get("count", "?"),
                             f.get("timestamp_bits", "?")] for f in r.families]))

        v = self._section("Features")
        grid = QtWidgets.QGridLayout()
        flags = [(n, val) for n, val in r.features if val in ("yes", "no")]
        sizes = {n: val for n, val in r.features if val not in ("yes", "no")}
        half = (len(flags) + 1) // 2
        for i, (name, val) in enumerate(flags):
            mark = Label(("✓ " if val == "yes" else "✗ ") + hardware.feature_label(name))
            mark.setObjectName("ok" if val == "yes" else "muted")
            grid.addWidget(mark, i % half, i // half)
        v.addLayout(grid)
        if sizes.get("subgroup_min"):
            v.addWidget(Label(f"Wave size: {sizes['subgroup_min']} to {sizes.get('subgroup_max', '?')} lanes"))

        self._defaults(c.get("name", ""), c.get("video_memory_mib", ""))
        self.sections.addStretch(1)
