"""Local owner switch. Never infer ownership from a profile or the parent process."""

import re
import subprocess
from dataclasses import replace

SWITCH = "owner-durables"
ENV = "NATIV64_VKX_OWNED_DURABLES"


def capable(binary):
    try:
        result = subprocess.run([binary, "--check", "--build-features"], capture_output=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and SWITCH.encode() in result.stdout.splitlines()


def visible_table(table, paths):
    # The editor must also be available before the first product is added.
    if capable(paths.runner_binary):
        return table
    return replace(table, switches=[s for s in table.switches if s.id != SWITCH])


def apply(c, paths, table, values):
    # Base mode wins even over a stale saved extra line or inherited environment.
    c.set.pop(ENV, None)
    if ENV not in c.unset:
        c.unset.append(ENV)
    c.source[ENV] = "launcher"
    if values.get(SWITCH) != "owned" or not any(s.id == SWITCH for s in table.switches):
        return
    if not (paths.config / "owned-addons.txt").exists():
        return
    if c.set.get("NATIV64_RUN") != str(paths.runner_binary):
        c.warnings.append("Owned add-ons requires the checkout's installed runner; base game only.")
        return
    path = paths.config / "owned-addons.txt"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    except (OSError, UnicodeError) as e:
        c.errors.append(f"Cannot read {path}: {e}. Enter the store IDs of your add-ons, separated by commas.")
        return
    ids = [part.strip() for part in text.split(",") if part.strip()]
    if not all(re.fullmatch(r"[A-Za-z0-9]+", item) for item in ids):
        c.errors.append(f"Expected comma-separated alphanumeric store IDs in {path}.")
    elif len(",".join(ids)) > 4096:
        c.errors.append("Owned product list is too long. Use at most 4096 characters.")
    elif ids:
        c.set[ENV] = ",".join(ids)
        c.unset.remove(ENV)


def product_ids(text):
    """Normalize pasted IDs without changing case or accepting URLs and keys."""
    ids = list(dict.fromkeys(part.strip() for part in re.split(r"[,\r\n]+", text) if part.strip()))
    for i, item in enumerate(ids, 1):
        if not re.fullmatch(r"[A-Za-z0-9]+", item):
            raise ValueError(f"Entry {i} must contain only letters and numbers.")
    if len(",".join(ids)) > 4096:
        raise ValueError("The product list exceeds 4096 characters.")
    return ids


def products_page(core, settings):
    # CLI users don't need Qt.
    from PySide6 import QtCore, QtWidgets
    from . import theme
    from .settings import _atomic_write

    class ProductsPage(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.path = core.paths.config / "owned-addons.txt"
            self.original = None
            layout = QtWidgets.QVBoxLayout(self)
            layout.setSpacing(12)
            layout.addWidget(theme.label("Enter the Store product IDs of add-ons you own. Use one per line or "
                                         "separate them with commas. Do not enter purchase keys or account details.",
                                         wrap=True))
            box = QtWidgets.QGroupBox("Offline add-ons")
            stack = QtWidgets.QVBoxLayout(box)
            self.mode = QtWidgets.QCheckBox("Use my owned add-ons on the next launch")
            self.mode.setChecked(core.store.values()[SWITCH] == "owned")
            self.mode.toggled.connect(self.change_mode)
            settings.changed.connect(self.sync_mode)
            stack.addWidget(self.mode)
            self.editor = QtWidgets.QPlainTextEdit()
            self.editor.setAccessibleName("Store product IDs")
            self.editor.setPlaceholderText("Paste product IDs here")
            self.editor.setMinimumHeight(130)
            self.editor.textChanged.connect(self.validate)
            stack.addWidget(self.editor)
            self.status = theme.label("", wrap=True)
            self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            stack.addWidget(self.status)
            layout.addWidget(box, 1)
            buttons = QtWidgets.QHBoxLayout()
            self.reload_btn = QtWidgets.QPushButton("Reload saved list")
            self.reload_btn.clicked.connect(self.reload)
            buttons.addWidget(self.reload_btn)
            buttons.addStretch()
            self.save_btn = QtWidgets.QPushButton("Save product IDs")
            self.save_btn.setObjectName("primary")
            self.save_btn.clicked.connect(self.save)
            buttons.addWidget(self.save_btn)
            layout.addLayout(buttons)
            layout.addWidget(theme.label("The list stays on this computer. "
                                         "Turn off offline add-ons to play the base game without removing IDs.",
                                         "subtitle", wrap=True))
            self.reload()

        def sync_mode(self):
            with QtCore.QSignalBlocker(self.mode):
                self.mode.setChecked(core.store.values()[SWITCH] == "owned")

        def change_mode(self, checked):
            core.store.set(SWITCH, "owned" if checked else "base")
            settings.refresh()
            settings.changed.emit()

        def read(self):
            if self.path.is_symlink():
                raise ValueError("The product list is a symbolic link. Edit the original file instead.")
            try:
                return self.path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return ""

        def reload(self):
            try:
                self.original = self.read()
            except (OSError, ValueError) as e:
                self.original = None
                self.editor.setReadOnly(True)
                self.save_btn.setEnabled(False)
                self.status.setText(f"Cannot load the saved list: {e}")
                return
            self.editor.setReadOnly(False)
            self.editor.setPlainText("\n".join(s.strip() for s in self.original.split(",") if s.strip()))
            self.editor.document().setModified(False)
            self.validate()

        def validate(self):
            try:
                ids = product_ids(self.editor.toPlainText())
            except ValueError as e:
                self.status.setText(str(e))
                self.save_btn.setEnabled(False)
                return
            changed = self.editor.document().isModified()
            self.save_btn.setEnabled(changed and self.original is not None)
            self.save_btn.setText("Clear saved IDs" if changed and not ids else "Save product IDs")
            state = "Unsaved changes" if changed else "Saved locally" if ids else "No saved products"
            self.status.setText(f"{state} · {len(ids)} unique product ID{'s' if len(ids) != 1 else ''}")

        def save(self):
            try:
                ids = product_ids(self.editor.toPlainText())
                if self.original is None or self.read() != self.original:
                    self.status.setText("The saved list changed elsewhere. Reload it before saving.")
                    return
                _atomic_write(self.path, ",".join(ids) + ("\n" if ids else ""))
            except (OSError, ValueError) as e:
                self.status.setText(f"Could not save product IDs: {e}")
                return
            self.reload()
            settings.changed.emit()

    return ProductsPage()
