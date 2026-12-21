"""Local report preview and a separate, empty browser form. No submission API."""

from __future__ import annotations

import os
import re
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from . import WINDOW_TITLE, bus, hardware, theme, ziplogs
from .paths import Paths, mask_user
from .updates import PROJECT


def mask_report(text: str, home: Path) -> str:
    """Also cover bare logins and filenames containing the login outside HOME."""
    text = mask_user(text, home)
    names = {home.name, os.environ.get("USER"), os.environ.get("LOGNAME")} - {None, ""}
    if not names:
        return text
    pattern = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    login = re.compile(pattern, re.IGNORECASE)
    word = re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)

    def hide(match):
        token = match.group()
        return (login if "/" in token or "\\" in token else word).sub("user", token)

    return re.sub(r"\S+", hide, text)


def diagnostics(paths: Paths) -> str:
    """Describe the optional attachment without reading its contents or making a zip."""
    system = os.uname()
    lines = [WINDOW_TITLE, f"System: {QtCore.QSysInfo.prettyProductName()}, {system.release}, {system.machine}",
             f"Qt: {QtCore.qVersion()} ({QtGui.QGuiApplication.platformName()})", "Engine: vkx"]
    for device in paths.detected.devices:
        memory = f", {device.vram // (1 << 20)} MiB" if device.vram else ""
        lines.append(f"GPU: {device.vendor} {device.model or device.pci_name} ({device.address}{memory})")
        found = bus.read(device.sysfs) if device.sysfs else None
        if found:
            lines.append(f"  {found.describe()}")
    if not paths.detected.devices:
        lines.append("No supported GPU detected.")
    report = hardware.load(paths.state).strip()
    if report:
        lines.append("\nHardware report (Maintenance > Hardware, last asked):")
        lines.extend(report.splitlines())
    try:
        run = ziplogs.pick_run(paths.runs)
        files = ziplogs.members(run, paths)
        lines.append(f"\nLatest run: {run}\nFiles available for a separate log archive:")
        lines.extend(f"- {name}" for name, _ in files)
        lines.append(f"- {ziplogs.KERNEL_NAME} (the graphics driver's kernel messages around the run)")
        if (vise := ziplogs.run_vise(run)) is not None:
            lines.append(f"- {ziplogs.MODS_LIST} and {ziplogs.MODS_LOG} (this run loaded mods: VISE from {vise})")
    except ziplogs.ZipError:
        lines.append("\nNo run logs yet.")
    except (OSError, RuntimeError):
        lines.append("\nCould not list the latest run's logs.")
    return mask_report("\n".join(lines), paths.home)


class ReportDialog(QtWidgets.QDialog):
    def __init__(self, project: str, paths: Paths, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Preview issue report")
        self.resize(700, 610)
        self.home = paths.home
        self.details = diagnostics(paths)
        self.form = f"{project}/issues/new" if PROJECT.fullmatch(project) else ""
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(theme.label("What went wrong?", "heading"))
        self.description = QtWidgets.QPlainTextEdit()
        self.description.setPlaceholderText("Steps to reproduce, what you expected and what happened instead")
        layout.addWidget(self.description, 1)
        layout.addWidget(theme.label("Report preview", "heading"))
        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview, 2)
        self.status = theme.label(wrap=True)
        self.description.textChanged.connect(self.refresh)
        self.refresh()
        layout.addWidget(theme.label(
            "For full diagnostics use Play > Zip logs for a report or nativ64-launcher --zip-logs. "
            "The archive includes settings and run.env. Check both the report and the archive for names "
            "and secrets before sharing.",
            "subtitle", wrap=True))
        layout.addWidget(theme.label(
            "The launcher sends nothing. Paste the report, attach logs if needed and submit in your browser.",
            wrap=True))
        self.consent = QtWidgets.QCheckBox(f"Open the public form at {self.form}" if self.form else
                                           "No valid project URL configured")
        self.consent.setEnabled(bool(self.form))
        layout.addWidget(self.consent)
        row = QtWidgets.QHBoxLayout()
        self.copy = QtWidgets.QPushButton("Copy report")
        self.copy.clicked.connect(self.copy_report)
        self.browser = QtWidgets.QPushButton("Open issue form")
        self.browser.setEnabled(False)
        self.consent.toggled.connect(self.browser.setEnabled)
        self.browser.clicked.connect(self.open_form)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.reject)
        for button in (self.copy, self.browser, close):
            button.setAutoDefault(False)
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(self.status)

    def refresh(self):
        self.status.clear()
        text = mask_report(self.description.toPlainText().strip(), self.home)
        self.preview.setPlainText(f"{text}\n\n{self.details}".lstrip())

    def copy_report(self):
        QtWidgets.QApplication.clipboard().setText(self.preview.toPlainText())
        self.status.setText("Preview copied. No files copied.")

    def open_form(self):
        if self.form and self.consent.isChecked():
            self.consent.setChecked(False)
            if not QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.form)):
                self.status.setText("Could not open the browser. Use the address above.")
