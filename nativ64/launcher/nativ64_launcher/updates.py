"""Public release checks: one at each launcher start (StartupCheck) and the Help page's button. The launcher's
project URL is the only trust anchor.

Release metadata is not a signed manifest. Never use it to download or install files.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from http import client

from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__, theme

MAX_BYTES = 1 << 20
MAX_PAGES = 10
# One canonical spelling shared by the API and both browser handoffs. No userinfo,
# port, escapes, query, fragment, dot segments or extra path components.
PROJECT = re.compile(r"https://([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)/"
                     r"([A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*)")
VERSION = re.compile(r"v?([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})(?:-(alpha|beta|rc)\.?([0-9]{1,9}))?")


def version_key(tag: str) -> tuple[int, ...] | None:
    match = VERSION.fullmatch(tag)
    if not match:
        return None
    major, minor, patch, stage, number = match.groups()
    return (int(major), int(minor), int(patch), ("alpha", "beta", "rc", None).index(stage), int(number or 0))


def latest_release(project: str, include_prereleases: bool) -> str | None:
    """Return a recognized tag, never a URL from a response. Fail closed on partial results."""
    import ssl  # Optional in some bundled Python builds.

    match = PROJECT.fullmatch(project)
    if not match:
        raise ValueError("Invalid project URL")
    host, repo = match.groups()
    context = ssl.create_default_context()
    candidates = {}
    for page in range(1, MAX_PAGES + 1):
        # Direct HTTPS uses the system trust store. No proxy credentials, cookies,
        # netrc lookup, redirect handler or server-supplied pagination destinations.
        conn = client.HTTPSConnection(host, timeout=8, context=context)
        try:
            conn.request("GET", f"/api/v1/repos/{repo}/releases?limit=50&page={page}",
                         headers={"Accept": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ValueError("Release request failed")
                data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES or response.length:
                    raise ValueError("Oversized or incomplete release list")
                releases = json.loads(data.decode("utf-8"))
                more = 'rel="next"' in response.getheader("Link", "")
        finally:
            conn.close()
        if not isinstance(releases, list):
            raise ValueError("Invalid release list")
        for release in releases:
            if not isinstance(release, dict) or release.get("draft") is not False:
                continue
            tag = release.get("tag_name")
            key = version_key(tag) if isinstance(tag, str) else None
            if key is None or not isinstance(release.get("prerelease"), bool):
                continue
            if not include_prereleases and (release["prerelease"] or "-" in tag):
                continue
            candidates[key] = tag
        if not more:
            return candidates[max(candidates)] if candidates else None
    raise ValueError("Too many pages of releases")


def newer_release(tag: str | None) -> str:
    """`tag` when it is a newer release than this launcher; empty otherwise (no tag, or one it cannot compare)."""
    installed, latest = version_key(__version__), version_key(tag) if tag else None
    return tag if tag and installed and latest and latest > installed else ""


def release_url(project: str, tag: str) -> str:
    return f"{project}/releases/tag/{tag}"


class StartupCheck(QtCore.QObject):
    """The release check at launcher start, once, on a thread of its own. `found` carries a newer release's tag; a
    failed check, or no newer release, emits nothing. A prerelease build also looks at prereleases."""
    found = QtCore.Signal(str)

    def __init__(self, project: str, parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self.project = project
        self.started = False

    def start(self) -> bool:
        if self.started:
            return False
        self.started = True
        include = "-" in __version__

        def worker():
            try:
                tag = newer_release(latest_release(self.project, include))
            except (OSError, client.HTTPException, ValueError, RecursionError, ImportError) as e:
                print(f"nativ64-launcher: release check failed: {type(e).__name__}", file=sys.stderr)
                return
            if tag:
                try:
                    self.found.emit(tag)
                except RuntimeError:
                    pass  # The window closed during the request.

        threading.Thread(target=worker, name="release-check", daemon=True).start()
        return True


class UpdateCard(theme.Card):
    finished = QtCore.Signal(object)

    def __init__(self, project: str):
        super().__init__()
        self.project = project
        self.tag = ""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 20)
        layout.addWidget(theme.label("Launcher updates", "heading"))
        layout.addWidget(theme.label("Check the project above for releases. Download updates in your browser "
                                     "and install them manually. The launcher never replaces files.",
                                     "subtitle", wrap=True))
        row = QtWidgets.QHBoxLayout()
        self.prereleases = QtWidgets.QCheckBox("Include prereleases")
        self.prereleases.toggled.connect(self.reset)
        self.check = QtWidgets.QPushButton("Check for updates")
        self.check.clicked.connect(self.start)
        self.download = QtWidgets.QPushButton("Open release in browser")
        self.download.clicked.connect(self.open_release)
        row.addWidget(self.prereleases)
        row.addStretch()
        row.addWidget(self.check)
        row.addWidget(self.download)
        layout.addLayout(row)
        self.status = theme.label(wrap=True)
        layout.addWidget(self.status)
        self.finished.connect(self.done)
        self.reset()

    def reset(self):
        self.tag = ""
        self.download.setEnabled(False)
        self.status.setText(f"Installed: {__version__}. No check yet.")

    def start(self):
        self.reset()
        self.check.setEnabled(False)
        self.prereleases.setEnabled(False)
        self.status.setText("Checking public releases…")
        include = self.prereleases.isChecked()

        def worker():
            try:
                tag = latest_release(self.project, include)
            except (OSError, client.HTTPException, ValueError, RecursionError, ImportError):
                tag = ""
            try:
                self.finished.emit(tag)
            except RuntimeError:
                pass  # The window closed during the request.

        threading.Thread(target=worker, daemon=True).start()

    def done(self, tag: str | None):
        self.check.setEnabled(True)
        self.prereleases.setEnabled(True)
        installed = version_key(__version__)
        latest = version_key(tag) if tag else None
        if tag is None:
            self.status.setText("No matching releases found.")
        elif not latest:
            self.status.setText("Could not check releases. Try again later or visit the project page.")
        elif not installed:
            self.status.setText(f"Latest release: {tag}. Cannot compare this build.")
        elif latest > installed:
            self.tag = tag
            self.status.setText(f"Update available: {tag}. Installed: {__version__}.")
            self.download.setEnabled(True)
        else:
            self.status.setText(f"No newer release found. Latest: {tag}. Installed: {__version__}.")

    def open_release(self):
        if self.tag and not QtGui.QDesktopServices.openUrl(QtCore.QUrl(release_url(self.project, self.tag))):
            self.status.setText("Could not open the browser. Visit the project page for downloads.")
