"""Background save transfers for the Saves page."""

import queue
import threading
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from .larp_saves import FAMILY_PATHS
from .paths import mask_user


class TransferDialog(QtWidgets.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.events = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.scanning = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.finished.connect(lambda _: self.cancelled.set())
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.stop = QtWidgets.QPushButton('Cancel')
        self.stop.clicked.connect(self.request_cancel)
        self.close_btn = QtWidgets.QPushButton('Close')
        self.close_btn.clicked.connect(self.reject)

    def request_cancel(self):
        self.cancelled.set()
        self.status.setText('Cancellation requested. Waiting for the result; the final move cannot be interrupted.')

    def reject(self):
        if self.scanning:
            self.request_cancel()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.scanning:
            self.request_cancel()
            event.ignore()
        else:
            super().closeEvent(event)


class ScanProgress:
    """One writer. The UI samples the latest count and path, never a queue of every folder."""
    latest = (0, '')

    def __call__(self, path):
        self.latest = (self.latest[0] + 1, path)


class ImportDialog(TransferDialog):
    def __init__(self, importer, parent=None):
        super().__init__(parent)
        self.importer = importer
        self.setWindowTitle('Import saves from larp, Victory or VictoryX')
        self.sources = QtWidgets.QComboBox()
        self.sources.setPlaceholderText("Choose a source")
        self.browse = QtWidgets.QPushButton('Choose folder…')
        self.rescan = QtWidgets.QPushButton('Scan again')
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.checking = QtWidgets.QLabel()
        self.checking.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.checking.setWordWrap(True)
        self.counts = QtWidgets.QLabel()
        self.searching = False
        self.transferring = False
        self.after_scan = None
        self.scan_cancel = threading.Event()
        self.finished.connect(lambda _: self.scan_cancel.set())
        self.overwrite = QtWidgets.QCheckBox('Replace matching saves after backing up')
        self.origin = QtWidgets.QLabel()
        self.origin.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.origin.setWordWrap(True)
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.preview = QtWidgets.QPushButton('Preview import')
        self.apply = QtWidgets.QPushButton('Import')
        self.apply.setEnabled(False)
        self.hits = {}
        layout = QtWidgets.QVBoxLayout(self)
        destination = QtWidgets.QLabel(mask_user(f'Destination: {importer.destination}'))
        destination.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        destination.setWordWrap(True)
        layout.addWidget(QtWidgets.QLabel('Close both games first. Choose your saves, then preview the changes.'))
        layout.addWidget(self.sources)
        layout.addWidget(self.origin)
        layout.addWidget(destination)
        bar = QtWidgets.QHBoxLayout()
        for b in [self.browse, self.rescan, self.stop]:
            bar.addWidget(b)
        layout.addLayout(bar)
        for w in [self.progress, self.checking, self.counts, self.status, self.overwrite, self.report]:
            layout.addWidget(w)
        actions = QtWidgets.QHBoxLayout()
        for b in [self.preview, self.apply, self.close_btn]:
            actions.addWidget(b)
        layout.addLayout(actions)
        self.rescan.clicked.connect(lambda: self._scan())
        self.browse.clicked.connect(self._browse)
        self.sources.currentIndexChanged.connect(self._invalidate)
        self.overwrite.toggled.connect(self._invalidate)
        self.preview.clicked.connect(lambda: self._run(True))
        self.apply.clicked.connect(lambda: self._run(False))
        self.resize(800, 560)
        self._scan()

    def _controls(self):
        # Preview is read-only and can run alongside discovery. Only Import
        # needs to wait for the scan worker to release its source files.
        self.scanning = self.searching or self.transferring
        ready = not self.transferring and self.after_scan is None
        self.rescan.setEnabled(not self.scanning)
        self.browse.setEnabled(ready)
        self.stop.setEnabled(self.scanning)
        self.sources.setEnabled(ready)
        self.overwrite.setEnabled(ready)
        self.preview.setEnabled(ready and self.sources.currentIndex() >= 0)
        if self.scanning:
            self.timer.start(75)
        else:
            self.timer.stop()

    def _invalidate(self):
        path = self.sources.currentData()
        self.origin.setText(mask_user(f'From: {path}') if path else '')
        self.report.clear()
        self.apply.setEnabled(False)
        self._controls()

    def request_cancel(self):
        self.after_scan = None
        if self.searching:
            self.scan_cancel.set()
            self.checking.setText('Stopping scan…')
        if self.transferring:
            super().request_cancel()

    def _browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Wine prefix, build, data, title or saves folder')
        if path:
            self._after_search(lambda: self._scan(Path(path)))

    def _after_search(self, action):
        if not self.searching:
            action()
            return
        self.after_scan = action
        self.scan_cancel.set()
        self.apply.setEnabled(False)
        self.checking.setText('Stopping scan…')
        self._controls()

    def _scan(self, folder=None):
        self.searching = True
        self.scan_cancel.clear()
        self.stats = ScanProgress()
        if folder is None:
            self.hits.clear()
            self.sources.clear()
        else:
            self.sources.setCurrentIndex(-1)
        self._invalidate()
        self.progress.show()
        self.checking.show()
        self.checking.setText('Checking known save locations…' if folder is None else 'Checking chosen folder…')
        self.status.clear()
        self._show_progress()
        events, cancel, importer, stats = self.events, self.scan_cancel, self.importer, self.stats

        def worker():
            chosen = []
            error = ''
            try:
                for walk in ((False, True) if folder is None else (False,)):
                    if cancel.is_set():
                        break
                    options = {'folder': folder} if folder else {}
                    for hit in importer.discover(walk, stats, cancel.is_set, **options):
                        events.put(('hit', hit))
                        if folder:
                            chosen.append(hit.path)
                if folder and not chosen:
                    error = 'No saves found in that folder. Try Choose folder… again.'
            except Exception as e:
                error = str(e)
            events.put(('done', (chosen, error)))

        threading.Thread(target=worker, daemon=True).start()

    def _show_progress(self):
        count, path = self.stats.latest
        if path and not self.scan_cancel.is_set():
            self.checking.setText(mask_user(f'Checking {path}…'))
        found = len(self.hits)
        self.counts.setText(f'{count} {"folder" if count == 1 else "folders"} checked, '
                            f'{found} {"save set" if found == 1 else "save sets"} found')

    def _add_hit(self, hit):
        if hit.path in self.hits:
            return
        position = sum(h.newest >= hit.newest for h in self.hits.values())
        self.hits[hit.path] = hit
        # Inserting above the current row must not invalidate its preview.
        with QtCore.QSignalBlocker(self.sources):
            selected = self.sources.currentData()
            self.sources.insertItem(position, mask_user(hit.description().splitlines()[0]), str(hit.path))
            self.sources.setCurrentIndex(self.sources.findData(selected) if selected else -1)
        if len(self.hits) == 1:
            self.sources.setCurrentIndex(0)

    def _scan_done(self, chosen, error):
        self._show_progress()
        self.searching = False
        self.progress.hide()
        self.checking.hide()
        action, self.after_scan = self.after_scan, None
        self._controls()
        if action:
            action()
            return
        if self.transferring or self.report.toPlainText():
            return  # Keep a live preview and its confirmation button intact.
        if self.scan_cancel.is_set():
            message = 'Scan cancelled. You can use the results already listed.'
        elif error:
            message = error
        elif not self.hits:
            message = ('No saves found in known prefixes, Linux caches, your home folder or mounted drives. '
                       'Use Choose folder… to check another location.')
        else:
            message = 'Scan complete. Choose a source to preview.'
        if not error and len(chosen) == 1:
            self.sources.setCurrentIndex(self.sources.findData(str(chosen[0])))
        self.status.setText(mask_user(message))

    def _poll(self):
        while not self.events.empty():
            event, value = self.events.get()
            if event == 'hit':
                self._add_hit(value)
            elif event == 'done':
                self._scan_done(*value)
            elif event == 'result':
                self.transferring = False
                self._result(*value)
        if self.searching:
            self._show_progress()

    def _run(self, preview):
        if not preview and self.searching:
            self._after_search(lambda: self._run(False))
            return
        source = Path(self.sources.currentData())
        overwrite = self.overwrite.isChecked()
        self.transferring = True
        self.cancelled.clear()
        self._invalidate()
        self.status.setText('Previewing…' if preview else 'Importing…')
        events, cancel, importer = self.events, self.cancelled, self.importer

        def worker():
            try:
                ok, text = importer.run(source, preview, overwrite, None, cancel.is_set)
            except Exception as e:  # Always deliver a terminal event to the waiting dialog.
                ok, text = False, str(e)
            events.put(('result', (preview, ok, text)))

        threading.Thread(target=worker, daemon=False).start()

    def _result(self, preview, ok, text):
        self._invalidate()
        self.report.setPlainText(mask_user(text))
        changes = any(line.endswith((': would import', ': would overwrite')) for line in text.splitlines())
        if not ok:
            self.status.setText('Preview failed' if preview else 'Import failed. See report below.')
        elif preview and not changes:
            self.status.setText('Nothing to import. To replace matching saves, check the box and preview again.')
        else:
            self.status.setText('Preview only. Import backs up your current saves first.' if preview else 'Import finished')
        self.apply.setEnabled(ok and preview and changes)


class ExportDialog(TransferDialog):
    def __init__(self, exporter, parent=None):
        super().__init__(parent)
        self.exporter = exporter
        self.setWindowTitle('Export saves')
        layout = QtWidgets.QVBoxLayout(self)
        self.status.setText(mask_user(f'From: {exporter.source}'))
        layout.addWidget(self.status)
        layout.addWidget(QtWidgets.QLabel('Close the game first. Export never replaces existing saves.'))
        layout.addWidget(QtWidgets.QLabel('larp, Victory and VictoryX use the same save format.'))
        layout.addWidget(QtWidgets.QLabel('For a Wine or Proton prefix, choose the build folder:'))
        self.family = QtWidgets.QComboBox()
        for family, parts in FAMILY_PATHS.items():
            self.family.addItem(f'{family}  ({"/".join(parts)})', family)
        layout.addWidget(self.family)
        self.folder = QtWidgets.QPushButton('Export to a prefix or a new folder…')
        self.portable = QtWidgets.QPushButton('Save native containers as a ZIP…')
        self.folder.clicked.connect(lambda: self._choose(False))
        self.portable.clicked.connect(lambda: self._choose(True))
        for button in (self.folder, self.portable, self.stop, self.close_btn):
            layout.addWidget(button)
        self.stop.setEnabled(False)
        self.resize(550, 240)

    def _choose(self, portable):
        if portable:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, 'New ZIP file', 'saves.zip', 'ZIP files (*.zip)',
                options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
            if path and not path.lower().endswith('.zip'):
                path += '.zip'
        else:
            path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Wine or Proton prefix, or folder for the save tree')
        if not path:
            return
        self.scanning = True
        self.cancelled.clear()
        self.stop.setEnabled(True)
        family = self.family.currentData()
        self.family.setEnabled(False)
        self.folder.setEnabled(False)
        self.portable.setEnabled(False)
        self.status.setText('Exporting saves…')
        self.timer.start(75)
        exporter, events, cancel = self.exporter, self.events, self.cancelled

        def worker():
            try:
                events.put(exporter.run(Path(path), portable, cancel.is_set, family=family))
            except Exception as e:
                events.put(f'Export failed: {e}')

        threading.Thread(target=worker, daemon=False).start()

    def _poll(self):
        if self.events.empty():
            return
        self.timer.stop()
        self.scanning = False
        self.stop.setEnabled(False)
        self.family.setEnabled(True)
        self.folder.setEnabled(True)
        self.portable.setEnabled(True)
        self.status.setText(mask_user(self.events.get()))
