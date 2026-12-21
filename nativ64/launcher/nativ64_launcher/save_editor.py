"""Saves page > Edit…: open a gameplay save with the captured key and show its document (alpha).

The save is decrypted, decompressed and parsed in memory (save_codec); nothing is written
while the window is open. A changed save must carry the game's signature, which the runner makes
with the game's own signer (save_codec.runner_signer). Writing is on only when that signer
reproduces the opened save's stored tag (gate a); "Save as copy…" then writes the edited save to
a new slot through the Copy path (backup first, never over the original), after checking that
the new blob decodes to the edited document and carries a valid tag.

"Compare with…" opens another gameplay save from the same folder read-only and lists every value
that differs, aligned by path (diff): the way to find which hashed field holds what.

Values from the save are shown in the window only: never logged, reported or written
anywhere else."""

from __future__ import annotations

import queue
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import save_codec as codec
from . import save_container as sc
from . import save_copy
from . import save_jsav as jsav
from . import save_keys as sk
from . import save_payload as sp

ALPHA = ("Alpha: the editor is new. It reads your save in memory and never changes it; a changed save "
         "is only ever written to a new slot, after a backup of the whole save folder.")
MAX_ROWS = 2000  # rows the value list shows for one search

# The character inventories (public research: owners c0000003 Character 1, c0000002 Character 2), confirmed
# in real saves at CodeSaveBlocks[].$0x7a47cb05.$0xd3f59a5e.$0x789bdd41[] with the owner, a signed
# 32-bit int, in $0x3e226822.
INVENTORIES = ("$0x7a47cb05", "$0xd3f59a5e", "$0x789bdd41")
OWNER_KEY = "$0x3e226822"
OWNERS = {0xC0000003 - (1 << 32): "Character 1", 0xC0000002 - (1 << 32): "Character 2"}
# Header facts (D offsets): save time (u64 unix seconds) and total completion % (public research).
TIME_AT = codec.TIME_AT
PERCENT_AT = 0x158


@dataclass
class Known:
    label: str
    value: str  # shown text; never logged
    note: str = ""


@dataclass
class Opened:
    """A save open in the editor: the document and what may be done with it."""
    source: save_copy.Source
    token: save_copy.Token
    decoded: codec.Decoded = field(repr=False)
    scalars: list[jsav.Scalar] = field(repr=False)
    signer: codec.Signer | None = field(repr=False)
    writable: bool
    why_read_only: str
    edits: dict[int, str] = field(default_factory=dict, repr=False)  # scalar index -> new text

    def __repr__(self) -> str:
        return f"<open save: {len(self.scalars)} values, writable {self.writable}>"

    @property
    def text(self) -> str:
        return self.decoded.doc.text

    def original(self, i: int) -> str:
        s = self.scalars[i]
        return self.text[s.start:s.end]

    def shown(self, i: int) -> str:
        return self.edits.get(i, self.original(i))

    def set_value(self, i: int, typed: str) -> str:
        """Stage `typed` for scalar `i`; returns the stored text. Raises ValueError on a value that
        does not fit the scalar's type."""
        s = self.scalars[i]
        value = parse_typed(s.kind, typed)
        new = jsav.format_value(s, self.original(i), value)
        if new == self.original(i):
            self.edits.pop(i, None)
        else:
            self.edits[i] = new
        return new

    def edited_doc(self) -> jsav.Jsav:
        return jsav.apply_edits(self.decoded.doc, [(self.scalars[i], t) for i, t in self.edits.items()])

    def known(self) -> list[Known]:
        out = []
        h = self.decoded.header
        out.append(Known("Saved", QtCore.QDateTime.fromSecsSinceEpoch(struct.unpack_from("<Q", h, TIME_AT)[0])
                         .toString("yyyy-MM-dd HH:mm"), "from the save's header"))
        found = inventories(self.text, self.scalars)
        for owner in OWNERS.values():
            out.append(Known(f"{owner}'s inventory", "found" if owner in found else "not in this save"))
        out.append(Known("Cash", "not located yet",
                         "Cash is an item in each character's inventory; its item code is not mapped yet, so "
                         "use the value list below or Edit in game."))
        return out


def parse_typed(kind: str, typed: str):
    t = typed.strip()
    if kind == jsav.INT:
        try:
            return int(t, 10)
        except ValueError:
            raise ValueError("Type a whole number.") from None
    if kind == jsav.FLOAT:
        try:
            return float(t)
        except ValueError:
            raise ValueError("Type a number.") from None
    if kind == jsav.BOOL:
        if t.lower() in ("true", "false"):
            return t.lower() == "true"
        raise ValueError("Type true or false.")
    if kind == jsav.STRING:
        return typed
    raise ValueError("This value cannot be edited.")


def inventories(text: str, scalars: list[jsav.Scalar]) -> dict[str, tuple]:
    """{owner name: the inventory's path} for the characters' inventories."""
    out: dict[str, tuple] = {}
    n = len(INVENTORIES)
    for s in scalars:
        p = s.path
        if s.kind == jsav.INT and p and p[-1] == OWNER_KEY and len(p) >= n + 4 and p[2:2 + n] == INVENTORIES:
            owner = OWNERS.get(int(text[s.start:s.end]))
            if owner:
                out.setdefault(owner, p[:-1])
    return out


CHANGED, ONLY_HERE, ONLY_THERE = "changed", "only here", "only there"
COMPARE_HELP = ("Save, change one thing in game (for example spend some cash), save to another slot, "
                "then compare the two.")


@dataclass(frozen=True)
class Difference:
    """One value that differs between this save and the other. Texts are the JSON value texts."""
    path: tuple
    kind: str
    here: str | None = field(repr=False)  # None: not in this save
    there: str | None = field(repr=False)  # None: not in the other save
    status: str
    index: int | None  # this save's scalar index, for selecting it


def diff(here_text: str, here: list[jsav.Scalar], there_text: str,
         there: list[jsav.Scalar]) -> list[Difference]:
    """Every scalar whose path is in only one save, or whose kind or text differs. Aligned by path
    (array items by index, so a longer array shows its extra items as only here / only there).
    Linear in the number of values; this save's order first, then the other's leftovers."""
    others = {sc_.path: sc_ for sc_ in there}
    out: list[Difference] = []
    for i, a in enumerate(here):
        b = others.pop(a.path, None)
        a_text = here_text[a.start:a.end]
        if b is None:
            out.append(Difference(a.path, a.kind, a_text, None, ONLY_HERE, i))
            continue
        b_text = there_text[b.start:b.end]
        if a.kind != b.kind or a_text != b_text:
            out.append(Difference(a.path, a.kind if a.kind == b.kind else f"{a.kind} / {b.kind}",
                                  a_text, b_text, CHANGED, i))
    for b in others.values():
        out.append(Difference(b.path, b.kind, None, there_text[b.start:b.end], ONLY_THERE, None))
    return out


def other_saves_in(save_root: Path, source: save_copy.Source) -> list[tuple[str, save_copy.Source]]:
    """(reference, source) for the other gameplay saves in the same provider folder."""
    from . import save_list as sv
    out = []
    for r in sv.scan(save_root, None, None):
        src = r.source
        if src is None or src.provider != source.provider or src.relpath == source.relpath:
            continue
        out.append((r.reference, src))
    return out


def open_other(source: save_copy.Source, key_file: Path, exe: Path) -> Opened:
    """The other save for a comparison: decoded only, never writable."""
    return open_save(source, key_file, exe, signer_from=lambda _keys: None)


def read_source(source: save_copy.Source) -> tuple[bytes, save_copy.Token]:
    """The container's data blob and the file's identity (for a later copy)."""
    token = save_copy.token_of(source)
    data = (source.provider / source.relpath).read_bytes()
    env = sc.parse(data)
    b = env.blob(sp.DATA)
    return data[b.offset:b.offset + b.size], token


def open_save(source: save_copy.Source, key_file: Path, exe: Path,
              signer_from: Callable[[sk.KeyFile], codec.Signer | None] = codec.signer_for,
              other_saves: Callable[[], list[bytes]] = lambda: []) -> Opened:
    """Read, decrypt and parse the save. Raises codec.CodecError (or the key file's errors) with
    a plain reason."""
    keys = sk.load(key_file)
    cipher = sk.exe_cipher(exe)
    why = sk.usable(keys, cipher)
    if why:
        raise codec.CodecError(f"The key file {why}")
    d, token = read_source(source)
    dec = codec.decode(d, keys, cipher)
    scalars = jsav.scalars(dec.doc.text)
    signer = signer_from(keys)
    writable, why = False, codec.NO_SIGNER
    if signer is not None:
        try:
            gate = codec.gate_tags([d] + other_saves(), signer)
        except codec.CodecError as e:
            gate, why = None, f"{e}. Writing stays off."
        if gate is True:
            writable, why = True, ""
        elif gate is False:
            why = "The signature check failed against your saves, so writing stays off."
        if not writable:
            signer = None
    opened = Opened(source, token, dec, scalars, signer, writable, why)
    opened.keys, opened.cipher = keys, cipher  # for the re-encode; never shown
    return opened


def recoder(opened: Opened) -> save_copy.Recode:
    """The Copy path's re-encode for the edited document."""
    doc = opened.edited_doc()

    def recode(d: bytes) -> bytes:
        out = codec.encode(opened.decoded, doc, opened.keys, opened.cipher, header=d[:codec.HEADER_LEN],
                           save_time=codec.now(), recompress=True, signer=opened.signer)
        # Never publish a blob that doesn't read back as the edited document with a valid tag.
        back = codec.decode(out, opened.keys, opened.cipher, opened.signer)
        if back.jsav_bytes != jsav.build(doc) or (opened.signer is not None and back.tag_ok is not True):
            raise codec.CodecError("The edited save did not read back correctly, so nothing was written")
        return out
    return recode


# The window ----------------------------------------------------------------------------------

class SaveEditor(QtWidgets.QDialog):
    def __init__(self, source: save_copy.Source, reference: str, key_file: Path, exe: Path,
                 save_root: Path, run_up: Callable[[], bool], parent=None, opener=open_save,
                 signer_from: Callable[[sk.KeyFile], codec.Signer | None] | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Edit {reference} (alpha)")
        self.resize(900, 640)
        self.source, self.reference, self.save_root, self.run_up = source, reference, save_root, run_up
        self.opened: Opened | None = None
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.copied: save_copy.Copied | None = None

        from .game_edits_page import alpha_badge
        head = QtWidgets.QHBoxLayout()
        note = QtWidgets.QLabel(ALPHA)
        note.setWordWrap(True)
        head.addWidget(alpha_badge(), 0, Qt.AlignmentFlag.AlignTop)
        head.addWidget(note, 1)
        self.state = QtWidgets.QLabel("Opening the save…")
        self.state.setWordWrap(True)
        self.state.setTextFormat(Qt.TextFormat.PlainText)
        self.known = QtWidgets.QFormLayout()
        known_box = QtWidgets.QGroupBox("Known fields")
        known_box.setLayout(self.known)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Find a value by path, e.g. $0x3e226822")
        self.search.textChanged.connect(self._fill)
        self.search.textChanged.connect(self._fill_diff)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Path", "Type", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._changed)
        self.count = QtWidgets.QLabel("")
        values_tab = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(values_tab)
        vl.addWidget(self.table, 1)
        vl.addWidget(self.count)

        # Compare with another save
        self.key_file, self.exe = key_file, exe
        self.other: Opened | None = None
        self.other_ref = ""
        self.differences: list[Difference] = []
        self.compare_events: queue.SimpleQueue = queue.SimpleQueue()
        help_text = QtWidgets.QLabel(COMPARE_HELP)
        help_text.setWordWrap(True)
        self.compare_btn = QtWidgets.QPushButton("Compare with…")
        self.compare_btn.setEnabled(False)
        self.compare_btn.clicked.connect(self._compare)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(help_text, 1)
        top.addWidget(self.compare_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.diff_table = QtWidgets.QTableWidget(0, 5)
        self.diff_table.setHorizontalHeaderLabels(["Path", "Type", "This save", "Other save", "Status"])
        self.diff_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.diff_table.verticalHeader().setVisible(False)
        self.diff_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.diff_table.cellDoubleClicked.connect(lambda row, _col: self.select_difference(row))
        self.diff_count = QtWidgets.QLabel("Not compared yet.")
        self.diff_count.setWordWrap(True)
        diff_tab = QtWidgets.QWidget()
        dl = QtWidgets.QVBoxLayout(diff_tab)
        dl.addLayout(top)
        dl.addWidget(self.diff_table, 1)
        dl.addWidget(self.diff_count)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(values_tab, "All values")
        self.tabs.addTab(diff_tab, "Differences")
        values_box = QtWidgets.QWidget()
        vb = QtWidgets.QVBoxLayout(values_box)
        vb.setContentsMargins(0, 0, 0, 0)
        vb.addWidget(self.search)
        vb.addWidget(self.tabs, 1)
        self.pending = QtWidgets.QLabel("")
        self.pending.setWordWrap(True)
        self.copy_btn = QtWidgets.QPushButton("Save as copy…")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self._save_copy)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.pending, 1)
        buttons.addWidget(self.copy_btn)
        buttons.addWidget(close)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(head)
        lay.addWidget(self.state)
        lay.addWidget(known_box)
        lay.addWidget(values_box, 1)
        lay.addLayout(buttons)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)

        def work():
            try:
                self.events.put(opener(source, key_file, exe) if signer_from is None
                                else opener(source, key_file, exe, signer_from=signer_from))
            except (codec.CodecError, sk.KeyFileError, save_copy.CopyRefused, OSError, ValueError) as e:
                self.events.put(str(e) or type(e).__name__)
            except Exception as e:  # noqa: BLE001 - shown as a plain failure, never with save bytes
                self.events.put(f"The save could not be opened ({type(e).__name__})")

        threading.Thread(target=work, daemon=True, name="save-editor-open").start()
        self.timer.start(50)

    # loading

    def _poll(self) -> None:
        try:
            got = self.events.get_nowait()
        except queue.Empty:
            return
        self.timer.stop()
        if isinstance(got, str):
            self.state.setText(f"The save could not be opened: {got}")
            return
        self.opened = got
        self.state.setText("Opened with your save key. " + (
            "Edits go to a copy in a new slot." if got.writable else f"Read only. {got.why_read_only}"))
        for k in got.known():
            text = QtWidgets.QLabel(k.value + (f"  ({k.note})" if k.note else ""))
            text.setWordWrap(True)
            text.setTextFormat(Qt.TextFormat.PlainText)
            self.known.addRow(k.label, text)
        self._fill()
        self._buttons()
        self.compare_btn.setEnabled(True)

    def _fill(self) -> None:
        o = self.opened
        if o is None:
            return
        needle = self.search.text().strip().lower()
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        shown = 0
        total = 0
        for i, s in enumerate(o.scalars):
            p = jsav.path_text(s.path)
            if needle and needle not in p.lower():
                continue
            total += 1
            if shown >= MAX_ROWS:
                continue
            r = self.table.rowCount()
            self.table.insertRow(r)
            path = QtWidgets.QTableWidgetItem(p)
            path.setFlags(path.flags() & ~Qt.ItemFlag.ItemIsEditable)
            path.setData(Qt.ItemDataRole.UserRole, i)
            kind = QtWidgets.QTableWidgetItem(s.kind)
            kind.setFlags(kind.flags() & ~Qt.ItemFlag.ItemIsEditable)
            val = QtWidgets.QTableWidgetItem(_display(s, o.shown(i)))
            if not o.writable or s.kind == jsav.NULL:
                val.setFlags(val.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, path)
            self.table.setItem(r, 1, kind)
            self.table.setItem(r, 2, val)
            shown += 1
        self.table.blockSignals(False)
        more = f" (first {MAX_ROWS} shown: narrow the search)" if total > shown else ""
        self.count.setText(f"{total} values{more}")

    def _changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        o = self.opened
        if o is None or item.column() != 2:
            return
        i = self.table.item(item.row(), 0).data(Qt.ItemDataRole.UserRole)
        try:
            stored = o.set_value(i, item.text())
            self.pending.setText("")
        except ValueError as e:
            stored = o.shown(i)
            self.pending.setText(str(e))
        self.table.blockSignals(True)
        item.setText(_display(o.scalars[i], stored))
        self.table.blockSignals(False)
        self._buttons()

    def _buttons(self) -> None:
        o = self.opened
        n = len(o.edits) if o else 0
        self.copy_btn.setEnabled(bool(o and o.writable and n))
        if o and o.writable:
            self.copy_btn.setToolTip("")
            if not self.pending.text() or self.pending.text().endswith("changed."):
                self.pending.setText(f"{n} value{'s' if n != 1 else ''} changed." if n else "")
        elif o:
            self.copy_btn.setToolTip(o.why_read_only)

    # comparing

    def ask_other(self) -> tuple[str, save_copy.Source] | None:
        choices = other_saves_in(self.save_root, self.source)
        if not choices:
            self.diff_count.setText("There is no other gameplay save in this folder to compare with.")
            return None
        name, ok = QtWidgets.QInputDialog.getItem(self, "Compare with", f"Compare {self.reference} with:",
                                                  [ref for ref, _ in choices], 0, False)
        return next(c for c in choices if c[0] == name) if ok else None

    def _compare(self) -> None:
        if self.opened is None:
            return
        chosen = self.ask_other()
        if chosen is None:
            return
        ref, src = chosen
        self.compare_btn.setEnabled(False)
        self.diff_count.setText(f"Opening {ref}…")
        self.tabs.setCurrentIndex(1)

        def work():
            try:
                other = open_other(src, self.key_file, self.exe)
                found = diff(self.opened.text, self.opened.scalars, other.text, other.scalars)
                self.compare_events.put((ref, other, found))
            except (codec.CodecError, sk.KeyFileError, OSError, ValueError) as e:
                self.compare_events.put(str(e) or type(e).__name__)
            except Exception as e:  # noqa: BLE001 - plain failure, never with save bytes
                self.compare_events.put(f"The save could not be opened ({type(e).__name__})")

        threading.Thread(target=work, daemon=True, name="save-editor-compare").start()
        self.compare_timer = QtCore.QTimer(self)
        self.compare_timer.timeout.connect(self._poll_compare)
        self.compare_timer.start(50)

    def _poll_compare(self) -> None:
        try:
            got = self.compare_events.get_nowait()
        except queue.Empty:
            return
        self.compare_timer.stop()
        self.compare_btn.setEnabled(True)
        if isinstance(got, str):
            self.diff_count.setText(f"The other save could not be opened: {got}")
            return
        self.show_differences(*got)

    def show_differences(self, ref: str, other: Opened | None, found: list[Difference]) -> None:
        self.other, self.other_ref, self.differences = other, ref, found
        self.diff_table.setHorizontalHeaderItem(2, QtWidgets.QTableWidgetItem(self.reference))
        self.diff_table.setHorizontalHeaderItem(3, QtWidgets.QTableWidgetItem(ref))
        self._fill_diff()

    def _fill_diff(self) -> None:
        if not self.other_ref:
            return
        needle = self.search.text().strip().lower()
        self.diff_table.setRowCount(0)
        shown = total = 0
        for n, d in enumerate(self.differences):
            p = jsav.path_text(d.path)
            if needle and needle not in p.lower():
                continue
            total += 1
            if shown >= MAX_ROWS:
                continue
            r = self.diff_table.rowCount()
            self.diff_table.insertRow(r)
            path = QtWidgets.QTableWidgetItem(p)
            path.setData(Qt.ItemDataRole.UserRole, n)
            here = "" if d.here is None else _text_value(d.kind, d.here)
            there = "" if d.there is None else _text_value(d.kind, d.there)
            for col, text in enumerate((None, d.kind, here, there, d.status)):
                self.diff_table.setItem(r, col, path if col == 0 else QtWidgets.QTableWidgetItem(text))
            shown += 1
        what = f"{total} difference{'s' if total != 1 else ''} with {self.other_ref}"
        if not self.differences:
            what = f"No differences with {self.other_ref}."
        elif total > shown:
            what += f" (first {MAX_ROWS} shown: narrow the search)"
        self.diff_count.setText(what + (". Double-click one to find it in All values." if shown else ""))

    def select_difference(self, row: int) -> None:
        """Show the difference's value in All values, selected, so it can be edited."""
        item = self.diff_table.item(row, 0)
        if item is None:
            return
        d = self.differences[item.data(Qt.ItemDataRole.UserRole)]
        if d.index is None:
            self.diff_count.setText("That value is only in the other save, so there is nothing to select here.")
            return
        self.tabs.setCurrentIndex(0)
        self.search.setText(jsav.path_text(d.path))
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) == d.index:
                self.table.setCurrentCell(r, 2)
                self.table.scrollToItem(self.table.item(r, 2))
                return

    # writing

    def ask_slot(self) -> int | None:
        free = self.source.free_numbers()
        if not free:
            self.pending.setText(f"No free slot from {save_copy.FIRST_SLOT} to {save_copy.LAST_SLOT}.")
            return None
        n, ok = QtWidgets.QInputDialog.getItem(self, "Save as copy", "New slot for the edited save:",
                                               [f"Save {x}" for x in free], 0, False)
        return int(n.split()[1]) if ok else None

    def _save_copy(self) -> None:
        o = self.opened
        if o is None or not o.writable or not o.edits:
            return
        if self.run_up():
            self.pending.setText("Close the game before saving a copy.")
            return
        number = self.ask_slot()
        if number is None:
            return
        try:
            self.copied = save_copy.copy_slot(self.save_root, self.source, o.token, number, None, self.run_up,
                                              recode=recoder(o), backup_label="before-edit")
        except save_copy.CopyRefused as e:
            self.pending.setText(str(e))
            return
        except (codec.CodecError, jsav.JsavError) as e:
            self.pending.setText(f"The edited save could not be written: {e}")
            return
        self.pending.setText(f"Written to {self.copied.reference}. Your original is unchanged; a backup of the "
                             "save folder was made first.")
        o.edits.clear()
        self._buttons()


def _display(s: jsav.Scalar, text: str) -> str:
    return _text_value(s.kind, text)


def _text_value(kind: str, text: str) -> str:
    if kind == jsav.STRING:
        try:
            import json
            return json.loads(text)
        except ValueError:
            return text
    return text
