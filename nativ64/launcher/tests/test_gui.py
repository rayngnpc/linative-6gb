"""The window, offscreen (QT_QPA_PLATFORM=offscreen): no window opens on the desktop."""

import os
import threading
from pathlib import Path
import time
import threading
import unittest
from unittest.mock import ANY, Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import close_window, TempHome, wait_for  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from nativ64_launcher import gui  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pump(pred=lambda: False, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        APP.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    APP.processEvents()
    return pred()


class Window(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.c, self.name = self.core()
        self.fake_game(installed=True)
        self.w = gui.MainWindow(self.c)

    def tearDown(self):
        rec = self.c.runner.current()
        if rec and self.c.runner.running(rec):
            self.c.runner.stop(rec, kill=True)
            wait_for(lambda: not self.c.runner.running(rec))
        close_window(self.w)
        super().tearDown()

    def test_auto_screen_follows_the_window_screen(self):
        # Auto's Screen size is the window's screen (where the game opens), not Qt's primary.
        screen = APP.primaryScreen()
        size = screen.size()
        want = (round(size.width() * screen.devicePixelRatio()), round(size.height() * screen.devicePixelRatio()))
        self.c.display_size = (2560, 720)
        self.w.show()
        pump(lambda: self.c.display_size == want, 2.0)
        self.assertEqual(self.c.display_size, want)
        self.c.display_size = (2560, 720)
        self.w.screen_changed(screen)
        self.assertEqual(self.c.display_size, want)
        self.assertEqual(gui.display_size(APP), want)

    def test_every_visible_button_on_every_page_stays_round_with_a_small_font(self):
        # Qt draws a button square when its radius is more than half its height (theme.pill_min_height).
        from nativ64_launcher import theme
        from test_theme import button_radius
        app = QtWidgets.QApplication.instance()
        self.addCleanup(theme.apply, app)
        app.setStyleSheet(app.styleSheet() + " QWidget { font-size: 6pt; }")
        self.w.resize(1400, 900)
        self.w.show()
        seen = 0
        for i in range(self.w.tabs.count()):
            self.w.tabs.setCurrentIndex(i)
            APP.processEvents()
            for b in self.w.tabs.widget(i).findChildren(QtWidgets.QAbstractButton):
                if isinstance(b, (QtWidgets.QPushButton, QtWidgets.QToolButton)) and b.isVisible():
                    seen += 1
                    self.assertGreaterEqual(b.height(), 2 * button_radius(b),
                                            f"{self.w.tabs.tabText(i)}: {b.text()!r} would be square")
        self.assertGreater(seen, 20)

    def test_import_scans_both_phases_live_preview_keeps_selection_cancel_and_rescan(self):
        from nativ64_launcher.larp_saves import Hit
        older = Hit('Bottles', self.home / 'older', 3, 10)
        newer = Hit('Proton 42', self.home / 'newer', 1, 100)
        phases, threads = [], []
        release = threading.Event()

        def discover(walk, checked, cancelled):
            threads.append(threading.current_thread())
            phases.append(walk)
            if not walk:
                checked(str(self.home / 'known'))
                yield older
            elif len(phases) == 2:
                checked(str(self.home / 'drive'))
                while not cancelled() and not release.wait(.01):
                    pass
                if not cancelled():
                    checked(str(self.home / 'drive/second'))
                    yield older  # Found again on the drive, not a second set.
                    yield newer
                while not cancelled():
                    time.sleep(.005)

        importer = Mock()
        importer.discover.side_effect = discover
        results = iter([(True, 'Slot: would import'), (True, 'Slot: would overwrite'),
                        (False, 'Import failed; Backup: /save/copy')])

        def run(*args):
            threads.append(threading.current_thread())
            return next(results)

        importer.run.side_effect = run
        dialog = gui.ImportDialog(importer)
        dialog.show()
        try:
            self.assertTrue(pump(lambda: dialog.sources.count() == 1 and 'drive' in dialog.checking.text()))
            self.assertEqual(phases, [False, True])
            self.assertTrue(dialog.progress.isVisible())
            self.assertEqual((dialog.progress.minimum(), dialog.progress.maximum()), (0, 0))
            self.assertEqual(dialog.checking.text(), 'Checking ~/drive…')
            self.assertEqual(dialog.counts.text(), '2 folders checked, 1 save set found')
            self.assertTrue(dialog.sources.isEnabled())
            self.assertFalse(dialog.rescan.isEnabled())
            self.assertEqual(dialog.sources.currentData(), str(older.path))
            self.assertTrue(dialog.preview.isEnabled())
            dialog.preview.click()
            self.assertTrue(pump(dialog.apply.isEnabled))
            self.assertTrue(dialog.scanning)
            importer.run.assert_called_with(older.path, True, False, None, ANY)
            release.set()
            self.assertTrue(pump(lambda: dialog.sources.count() == 2))
            self.assertEqual(dialog.sources.itemData(0), str(newer.path))
            self.assertEqual(dialog.sources.currentData(), str(older.path))
            self.assertEqual(dialog.counts.text(), '3 folders checked, 2 save sets found')
            self.assertTrue(dialog.apply.isEnabled())
            dialog.stop.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertFalse(dialog.progress.isVisible())
            self.assertEqual(dialog.sources.count(), 2)
            self.assertTrue(dialog.apply.isEnabled())
            self.assertIn('would import', dialog.report.toPlainText())
            dialog.overwrite.click()
            self.assertFalse(dialog.apply.isEnabled())
            dialog.preview.click()
            self.assertTrue(pump(dialog.apply.isEnabled))
            dialog.apply.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            importer.run.assert_called_with(older.path, False, True, None, ANY)
            self.assertIn('Import failed', dialog.status.text())
            self.assertIn('Backup:', dialog.report.toPlainText())
            self.assertEqual(dialog.rescan.text(), 'Scan again')
            dialog.rescan.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertEqual(phases, [False, True, False, True])
            self.assertEqual(dialog.sources.count(), 1)
            self.assertEqual(dialog.sources.currentData(), str(older.path))
            self.assertEqual(dialog.counts.text(), '1 folder checked, 1 save set found')
            self.assertNotIn(threading.current_thread(), threads)
        finally:
            dialog.request_cancel()
            release.set()
            pump(lambda: not dialog.scanning)
            close_window(dialog)

    def test_import_cancel_in_known_phase_keeps_hits_and_skips_drive_walk(self):
        from nativ64_launcher.larp_saves import Hit
        importer = Mock()

        def discover(walk, checked, cancelled):
            yield Hit('Wine', self.home / 'prefix', 1, 20)
            while not cancelled():
                time.sleep(.005)
            raise ValueError('Cancelled')

        importer.discover.side_effect = discover
        dialog = gui.ImportDialog(importer)
        try:
            self.assertTrue(pump(lambda: dialog.sources.count() == 1))
            dialog.stop.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertEqual(importer.discover.call_count, 1)
            self.assertIn('cancelled', dialog.status.text())
            self.assertTrue(dialog.preview.isEnabled())
            self.assertEqual(dialog.sources.currentData(), str(self.home / 'prefix'))
        finally:
            dialog.request_cancel()
            pump(lambda: not dialog.scanning)
            close_window(dialog)

    def test_apply_during_drive_scan_stops_search_before_install(self):
        from nativ64_launcher.larp_saves import Hit
        importer = Mock()
        stopped = threading.Event()

        def discover(walk, checked, cancelled):
            if not walk:
                yield Hit('Wine', self.home / 'prefix', 1, 20)
            else:
                while not cancelled():
                    time.sleep(.005)
                stopped.set()

        def run(source, preview, overwrite, config, cancelled):
            if preview:
                return True, 'Slot: would import'
            return stopped.is_set() and not cancelled(), 'Slot: imported'

        importer.discover.side_effect = discover
        importer.run.side_effect = run
        dialog = gui.ImportDialog(importer)
        try:
            self.assertTrue(pump(lambda: dialog.sources.count() == 1))
            dialog.sources.setCurrentIndex(0)
            dialog.preview.click()
            self.assertTrue(pump(dialog.apply.isEnabled))
            dialog.apply.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertTrue(stopped.is_set())
            self.assertEqual(dialog.status.text(), 'Import finished')
        finally:
            dialog.request_cancel()
            pump(lambda: not dialog.scanning)
            close_window(dialog)

    def test_choose_folder_interrupts_automatic_scan_without_losing_live_hits(self):
        from nativ64_launcher.larp_saves import Hit
        importer = Mock()
        selected = self.root / 'picked'
        ended = threading.Event()

        def discover(walk, progress, cancelled, folder=None):
            if folder:
                if not ended.is_set() or cancelled():
                    raise ValueError('Previous walk still active')
                yield Hit('Chosen folder', folder, 2, 10)
            elif walk:
                while not cancelled():
                    time.sleep(.005)
                ended.set()
            else:
                yield Hit('Wine', self.home / 'prefix', 1, 100)

        importer.discover.side_effect = discover
        dialog = gui.ImportDialog(importer)
        try:
            self.assertTrue(pump(lambda: dialog.sources.count() == 1 and importer.discover.call_count == 2))
            with patch.object(QtWidgets.QFileDialog, 'getExistingDirectory', return_value=str(selected)):
                dialog.browse.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertEqual(dialog.sources.count(), 2)
            self.assertEqual(dialog.sources.currentData(), str(selected))
            self.assertTrue(dialog.preview.isEnabled())
        finally:
            dialog.request_cancel()
            pump(lambda: not dialog.scanning)
            close_window(dialog)

    def test_browse_prefix_inspects_sources_and_selects_only_match_without_id_box(self):
        from nativ64_launcher.larp_saves import Hit
        importer = Mock()
        folder = self.root / 'prefix'
        hit = Hit('Chosen folder', folder / 'data/title/saves', 2, 200)
        importer.discover.side_effect = [[], [], [hit]]
        dialog = gui.ImportDialog(importer)
        try:
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertIn('No saves found', dialog.status.text())
            self.assertIn('mounted drives', dialog.status.text())
            self.assertIn('Choose folder', dialog.status.text())
            self.assertFalse(any(not w.isReadOnly() for w in dialog.findChildren(QtWidgets.QPlainTextEdit)))
            with patch.object(QtWidgets.QFileDialog, 'getExistingDirectory', return_value=str(folder)):
                dialog.browse.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertEqual(importer.discover.call_args.kwargs['folder'], folder)
            self.assertEqual(dialog.sources.currentData(), str(hit.path))
            self.assertIn('2 saves', dialog.sources.currentText())
            dialog._result(True, True, 'Slot: skipped (exists)')
            self.assertIn('Nothing to import', dialog.status.text())
            self.assertTrue(dialog.preview.isEnabled())
            self.assertFalse(dialog.apply.isEnabled())
        finally:
            close_window(dialog)

    def test_export_dialog_selects_zip_or_larp_destination(self):
        exporter = Mock()
        exporter.run.return_value = 'Exported 2 saves'
        dialog = gui.ExportDialog(exporter, self.w)
        try:
            with patch.object(QtWidgets.QFileDialog, 'getSaveFileName', return_value=(str(self.root / 'test'), '')):
                dialog.portable.click()
            self.assertTrue(pump(lambda: not dialog.scanning))
            exporter.run.assert_called_with(self.root / 'test.zip', True, ANY, family='larp')
            self.assertIn('Exported 2 saves', dialog.status.text())
            self.assertEqual(dialog.family.count(), 3)
            for family in ('larp', 'Victory', 'VictoryX'):
                dialog.family.setCurrentIndex(dialog.family.findData(family))
                with patch.object(QtWidgets.QFileDialog, 'getExistingDirectory', return_value=str(self.root)):
                    dialog.folder.click()
                self.assertTrue(pump(lambda: not dialog.scanning))
                exporter.run.assert_called_with(self.root, False, ANY, family=family)
        finally:
            close_window(dialog)

    def test_close_and_launcher_exit_wait_for_publish_outcome(self):
        from nativ64_launcher.larp_saves import Hit
        from nativ64_launcher.save_import_dialog import ImportDialog
        entered, finish = threading.Event(), threading.Event()
        importer = Mock()
        importer.discover.return_value = [Hit('Wine', Path('/prefix'), 1, 100)]
        def publish(*args):
            entered.set()
            finish.wait(5)
            return True, 'Backup: /drive/backup'
        importer.run.side_effect = publish
        self.w.show()
        dialog = ImportDialog(importer, self.w)
        dialog.show()
        try:
            self.assertTrue(pump(lambda: not dialog.scanning))
            dialog._run(False)
            self.assertTrue(entered.wait(2))
            dialog.close_btn.click()
            self.assertFalse(dialog.close())
            self.assertFalse(self.w.close())
            self.assertTrue(dialog.isVisible())
            self.assertTrue(dialog.cancelled.is_set())
            self.assertIn('Waiting', dialog.status.text())
            finish.set()
            self.assertTrue(pump(lambda: not dialog.scanning))
            self.assertFalse(self.w.close())
            self.assertIn('/drive/backup', dialog.report.toPlainText())
            self.assertTrue(dialog.close())
        finally:
            finish.set()
            pump(lambda: not dialog.scanning)
            close_window(dialog)

    def test_every_button_fits_its_text_at_the_minimum_window_size(self):
        # Under KDE at 140% a window can open near its minimum; one row of five Saves buttons
        # made that 1161 px and cut their text.
        self.assertLessEqual(self.w.minimumSizeHint().width(), 900)
        self.w.show()
        self.w.resize(self.w.minimumSizeHint())
        nav = self.w.findChild(gui.theme.SideNav)
        for i in range(nav.count()):
            nav.setCurrentIndex(i)
            APP.processEvents()
            for b in nav.currentWidget().findChildren(QtWidgets.QPushButton):
                if b.isVisible():
                    self.assertGreaterEqual(b.width(), b.sizeHint().width(), (nav.tabText(i), b.text()))

    def test_window_title(self):
        self.assertEqual(self.w.windowTitle(), "nativ64 launcher 1.8.6")

    def test_choose_game_folder_writes_config_and_rechecks(self):
        game = self.root / "picked"
        game.mkdir()
        (game / "MicrosoftGame.config").write_text(
            '<Game><ExecutableList><Executable Name="game.exe"/></ExecutableList></Game>')
        (game / "game.exe").write_bytes(b"MZ")
        with patch.object(gui.QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(game)):
            self.w.choose_game_folder()
        self.assertEqual(str(self.c.paths.game), str(game))
        self.assertTrue(self.w.files_ok)
        self.assertIn(f'game_dir = "{game}"', (self.c.paths.config / "config.toml").read_text())

    def test_help_is_the_last_tab_with_no_menu_bar(self):
        self.assertIsNone(self.w.menuWidget())  # menuBar() would create one.
        tabs = self.w.tabs
        self.assertEqual([tabs.tabText(i) for i in range(tabs.count())],
                         ["Play", "Settings", "Mods", "Prepare", "History", "Benchmark", "Hardware", "Cached Textures", "Saves", "Folders",
                          "Scripting", "Help"])
        tabs.setCurrentIndex(tabs.count() - 1)
        labels = tabs.currentWidget().findChildren(QtWidgets.QLabel)
        text = "\n".join(label.text() for label in labels)
        for part in (self.w.windowTitle(), "Xbox Series", "Linux without Wine or Proton",
                     "MIT or Apache-2.0", "GPL-3.0-or-later"):
            self.assertIn(part, text)
        for forbidden in ("/home", "/mnt", "192.168", "@"):
            self.assertNotIn(forbidden, text)
        url = "README.md"
        link = next(label for label in labels if f'href="{url}"' in label.text())
        with patch.object(gui.QtGui.QDesktopServices, "openUrl") as open_url:
            link.linkActivated.emit(url)
            open_url.assert_called_once_with(gui.QtCore.QUrl.fromLocalFile(str(gui.README)))

    def test_a_combo_change_is_written_and_shown_in_the_diff(self):
        combo = self.w.settings.combos["NATIV64_VKX_DSP_GAIN"]
        self.assertEqual(combo.currentData(), "")
        self.assertIn("nothing", self.w.settings.diff.toPlainText())
        combo.setCurrentIndex([combo.itemData(i) for i in range(combo.count())].index("1"))
        self.assertEqual(self.c.store.own().values["NATIV64_VKX_DSP_GAIN"], "1")
        self.assertIn("NATIV64_VKX_DSP_GAIN=1", self.w.settings.diff.toPlainText())
        self.w.settings.defaults_btn.click()
        self.assertEqual(self.w.settings.combos["NATIV64_VKX_DSP_GAIN"].currentData(), "")
        self.assertNotIn("NATIV64_VKX_DSP_GAIN", self.c.store.own().values)

    def test_an_outside_change_of_the_file_shows(self):
        self.c.store.set_many({"NATIV64_VKX_DSP_CONVOLVE": "0", "NATIV64_VKX_DSP_GAIN": "0.7"})
        self.w.settings._poll_files()
        self.assertEqual(self.w.settings.combos["NATIV64_VKX_DSP_CONVOLVE"].currentData(), "0")
        self.assertEqual(self.w.settings.combos["NATIV64_VKX_DSP_GAIN"].currentText(), "Other: 0.7")

    def test_the_screen_is_typed_in(self):
        combo = self.w.settings.combos["NATIV64_OUTPUT"]
        self.assertTrue(combo.isEditable())
        self.assertEqual(combo.currentData(), "")
        self.assertFalse(self.w.settings.combos["NATIV64_WINDOW"].isEditable())
        edit = combo.lineEdit()

        def type_in(text):
            edit.setText(text)
            edit.setModified(True)
            edit.editingFinished.emit()

        type_in(" HDMI-A-3 ")
        self.assertEqual(self.c.store.values()["NATIV64_OUTPUT"], "HDMI-A-3")
        self.assertIn("NATIV64_OUTPUT=HDMI-A-3", self.w.settings.diff.toPlainText())
        self.w.settings.refresh()
        self.assertEqual(combo.currentText(), "HDMI-A-3")
        # the default's label as shown means the default
        type_in(combo.itemText(0))
        self.assertEqual(self.c.store.values()["NATIV64_OUTPUT"], "")
        # picking the default from the list after a typed value
        type_in("DP-4")
        self.assertEqual(self.c.store.values()["NATIV64_OUTPUT"], "DP-4")
        self.assertEqual(combo.currentIndex(), -1)
        combo.setCurrentIndex(0)
        self.assertEqual(self.c.store.values()["NATIV64_OUTPUT"], "")
        type_in("DP-4")
        type_in("")
        self.assertNotIn("NATIV64_OUTPUT", self.c.compose().set)
        self.w.settings.refresh()
        self.assertEqual(combo.currentData(), "")

    def test_play_follow_stop(self):
        self.w.tabs.setCurrentWidget(self.w.settings)
        self.c.store.set_many({}, extra="FAKE_MODE=hold")
        self.w.settings.refresh()
        self.w.play_btn.click()
        rec = self.w.rec
        self.assertIsNotNone(rec)
        self.assertIs(self.w.tabs.currentWidget(), self.w.settings)
        self.assertTrue(pump(lambda: (self.w.tick() or True) and "12.5 fps" in self.w.run_page.fps.text()))
        self.assertTrue(self.w.stop_btn.isEnabled())
        self.assertFalse(self.w.play_btn.isEnabled())
        self.assertIn("draws/frame", self.w.run_page.log.toPlainText())
        self.w.stop_btn.click()
        self.assertTrue(pump(lambda: (self.w.tick() or True) and "exit 143" in self.w.run_page.result.text()))
        self.assertTrue(self.w.play_btn.isEnabled())
        self.assertTrue(pump(lambda: not self.w.history.loading and self.w.history.table.rowCount() == 1))
        self.assertEqual(self.w.history.table.item(0, 3).text(), "143")

    def test_controllers_button_shows_the_inventory_without_a_run(self):
        with patch.object(self.c, "list_pads", return_value=(0, "SDL3 fakepad chosen=yes")) as inventory:
            self.w.pads_btn.click()
            self.assertTrue(pump(lambda: "Controllers: exit 0" in self.w.state.text()))
            inventory.assert_called_once()
        self.assertIs(self.w.tabs.currentWidget(), self.w.run_page)
        self.assertIn("fakepad chosen=yes", self.w.run_page.log.toPlainText())
        self.assertIsNone(self.c.runner.current())

    def test_detect_and_save_controller_without_starting_a_run(self):
        rows = ("PAD\tyes\tyes\tinput4\tSDL3/1234:abcd//Pad One\tmapped\n"
                "PAD\tyes\tno\tinput4\tevdev/1234:abcd//Pad One\tsame input\n"
                "PAD\texplicit-only\tno\tinput5\tjoydev/9876:aaaa//Flight\tambiguous joystick\n"
                "PAD\tdiagnostic-only\tno\tinput6\tevdev/1111:2222//Keyboard\tno axes\n")
        thread = threading.get_ident()

        def inventory(picker):
            self.assertTrue(picker)
            self.assertNotEqual(thread, threading.get_ident())
            return 0, rows

        page = self.w.settings
        combo = page.combos[gui.PAD_PREFERENCE]
        with patch.object(self.c, "list_pads", side_effect=inventory):
            page.detect_btn.click()
            self.assertTrue(pump(lambda: not self.w.checking))
        self.assertIn("Automatic: Pad One (1234:abcd, SDL3; auto-picked)", combo.currentText())
        self.assertEqual(combo.count(), 2)  # Automatic and one pad, not its evdev sibling
        page.show_devices.setChecked(True)
        self.assertEqual(combo.count(), 5)
        self.assertFalse(combo.model().item(4).isEnabled())
        combo.setCurrentIndex(4)
        self.assertNotIn(gui.PAD_PREFERENCE, self.c.compose().set)
        combo.setCurrentIndex(3)
        self.assertEqual(self.c.compose().set[gui.PAD_PREFERENCE], "joydev/9876:aaaa//Flight")
        page.refresh()
        self.assertIn("Flight", combo.currentText())
        combo.setCurrentIndex(0)
        self.assertNotIn(gui.PAD_PREFERENCE, self.c.compose().set)
        self.assertIsNone(self.c.runner.current())

    def test_controller_locations_distinguish_duplicates_or_disable_saving(self):
        rows = gui.picker_rows("\n".join(
            f"PAD\tautomatic\tno\t\tSDL3/aaaa:bbbb/{port}/Twin\tmapped"
            for port in ("usb-3.1", "usb-3.2", "", "")), True)
        self.assertIn("3.1", rows[0].label)
        self.assertIn("3.2", rows[1].label)
        self.assertEqual([p.usable for p in rows], [True, True, False, False])

    def test_runner_probe_does_not_suggest_replacing_bundled_libraries(self):
        error = "runner: error while loading shared libraries: liburing.so.2: cannot open shared object file: No such file or directory"
        self.c.has_gpu = True
        self.c._answer = (127, error, "cannot load runtime libraries")
        bundled = self.c.paths.repo.parent / "lib/deps"
        bundled.mkdir(parents=True)
        for policy, hidden in (("0", True), ("1", False)):
            with self.subTest(policy=policy), patch.dict(os.environ, NATIV64_SYSTEM_LIBS=policy):
                window = gui.MainWindow(self.c)
                try:
                    self.assertEqual(window.run_page.libraries.isHidden(), hidden)
                finally:
                    close_window(window)

    def test_copy_missing_dependency_and_clear_after_retry(self):
        error = "runner: error while loading shared libraries: libSDL3.so.0: cannot open shared object file: No such file or directory"
        script = self.root / "missing-library.sh"
        script.write_text(f"#!/bin/sh\nprintf '%s\\n' '{error}' >&2\nexit 127\n")
        script.chmod(0o755)
        self.c.runner.check_command = [str(script)]
        with patch("platform.freedesktop_os_release", return_value={"ID": "ubuntu"}):
            self.w.check_btn.click()
            self.assertTrue(pump(lambda: "Check: exit 127" in self.w.state.text()))
            notice = self.w.run_page.libraries
            self.assertFalse(notice.isHidden())
            self.assertIn("libSDL3.so.0", notice.message.text())
            self.assertFalse(notice.copy.isHidden())
            with patch.object(QtWidgets.QApplication, "clipboard") as clipboard:
                notice.copy.click()
                clipboard.return_value.setText.assert_called_once_with("sudo apt install libsdl3-0")
            self.w._check_done(0, "Check passed")
            self.assertTrue(notice.isHidden())
            self.assertFalse(notice.command)
            log = self.c.preparer.log
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(f"{error}\nexit 127\n")
            self.w.prepare_page.follow()
            self.assertEqual(self.w.prepare_page.libraries.command, "sudo apt install libsdl3-0")
        with patch("platform.freedesktop_os_release", return_value={"ID": "other"}):
            self.w._check_done(127, error)
            self.assertFalse(notice.isHidden())
            self.assertTrue(notice.copy.isHidden())
            self.assertFalse(notice.command)

    def test_check_button(self):
        script = self.root / "check.sh"
        script.write_text("#!/bin/sh\necho import check ok\nexit 0\n")
        script.chmod(0o755)
        self.c.runner.check_command = [str(script)]
        self.w.check_btn.click()
        self.assertTrue(pump(lambda: "Check: exit 0" in self.w.state.text()))
        self.assertIn("import check ok", self.w.run_page.log.toPlainText())

    def test_files_page_without_a_list(self):
        self.assertIn("No checksum list", self.w.files.info.text())
        self.assertIn(str(self.c.paths.checksums), self.w.files.info.text())
        self.assertFalse(self.w.files.full_btn.isEnabled())

    def test_launcher_reports_displaced_import_and_restore_saves_on_open(self):
        work = self.c.paths.saves / '.import-work-interrupted'
        work.mkdir(parents=True)
        old = self.c.paths.saves / '.restore-old-interrupted'
        old.mkdir()
        reopened = gui.MainWindow(self.c)
        try:
            self.assertIn(str(work), reopened.state.text())
            self.assertIn(str(old), reopened.state.text())
        finally:
            close_window(reopened)

    def test_window_drops_startup_partial_notice_after_restore(self):
        root = self.c.paths.saves
        root.mkdir(parents=True)
        (root / 'slot').touch()
        gui.saves.backup(root, root / gui.saves.BACKUPS)
        (root / (gui.saves.PARTIAL_RESTORE + 'empty')).mkdir()
        reopened = gui.MainWindow(self.c)
        try:
            self.assertIn('Partial restore', reopened.state.text())
            page = reopened.saves
            page.backups.setCurrentItem(page.backups.topLevelItem(0))
            with patch.object(QtWidgets.QMessageBox, 'question', return_value=QtWidgets.QMessageBox.StandardButton.Yes):
                page.restore_btn.click()
            reopened.tick()
            self.assertNotIn('Partial restore', reopened.state.text())
            self.assertNotIn('Partial restore', page.where.text())
            self.assertIn('Previous saves from restore', page.where.text())
        finally:
            close_window(reopened)

    def test_completed_restore_reports_notice_cleanup_failure(self):
        root = self.c.paths.saves
        root.mkdir(parents=True)
        slot = root / 'slot'
        slot.write_text('snapshot')
        chosen = gui.saves.backup(root, root / gui.saves.BACKUPS)
        slot.write_text('current')
        stale = gui.saves.PARTIAL_RESTORE + 'earlier'
        (root / stale).mkdir()
        page = self.w.saves
        page.refresh()
        page.backups.setCurrentItem(page.backups.topLevelItem(0))
        rmdir = os.rmdir
        def fail_cleanup(path, **kwargs):
            if path == stale:
                raise OSError('injected removal error')
            rmdir(path, **kwargs)
        with patch.object(os, 'rmdir', fail_cleanup), patch.object(
                QtWidgets.QMessageBox, 'question', return_value=QtWidgets.QMessageBox.StandardButton.Yes):
            page.restore_btn.click()
        self.assertEqual(slot.read_text(), 'snapshot')
        self.assertIn(f'Restored {chosen.name}', page.status.text())
        self.assertIn('injected removal error', page.status.text())
        self.assertIn('notice', page.status.text())
        self.assertNotIn('Partial restore', page.where.text())
        self.assertIn('Restore succeeded', gui.saves.recovery_notice(root))
        gui.saves.restore(root, chosen.parent, chosen, lambda: False)
        self.assertFalse((root / stale).exists())
        self.assertNotIn('could not be cleared', gui.saves.recovery_notice(root))

    def test_saves_page_lists_opens_backs_up_and_restores_effective_folder(self):
        root = self.root / 'drive/nativ64'
        self.c.store.set_many({}, extra=f'XDG_DATA_HOME={root.parent}')
        work = root / '.import-work-crash'
        work.mkdir(parents=True)
        (root / 'slot').write_text('before')
        page = self.w.saves
        self.w.tabs.setCurrentWidget(page)
        self.assertIn(str(work), page.where.text())
        self.assertEqual(page.files.topLevelItem(0).text(0), 'slot')
        with patch.object(gui, 'open_path') as opened:
            page.open_btn.click()
            opened.assert_called_once_with(root)
        page.backup_btn.click()
        self.assertEqual(page.backups.topLevelItemCount(), 1)
        page.backups.setCurrentItem(page.backups.topLevelItem(0))
        (root / 'slot').write_text('after')
        with patch.object(QtWidgets.QMessageBox, 'question', return_value=QtWidgets.QMessageBox.StandardButton.Yes):
            page.restore_btn.click()
        self.assertEqual((root / 'slot').read_text(), 'before')
        self.assertTrue(work.exists())
        self.assertFalse(self.c.paths.saves.exists())

    def test_saves_page(self):
        s = self.c.paths.saves / "title.gamesave"
        s.mkdir(parents=True)
        (s / "x.sav").write_bytes(b"1")
        self.w.saves.refresh()
        self.w.saves.backup_btn.click()
        self.assertEqual(self.w.saves.backups.topLevelItemCount(), 1)
        self.assertIn("Backed up", self.w.saves.status.text())


if __name__ == "__main__":
    unittest.main()
