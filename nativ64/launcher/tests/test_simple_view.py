"""The player layout, using only a temporary home and fixture commands."""

import json
import os
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome, close_window, wait_for
from PySide6 import QtWidgets
from nativ64_launcher import gui

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class SimpleWindow(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.core_, _ = self.core()
        self.w = gui.MainWindow(self.core_)

    def tearDown(self):
        self.close(self.w)
        super().tearDown()

    def close(self, window):
        self.assertTrue(wait_for(lambda: (APP.processEvents(), not window.history.loading)[1]))
        close_window(window)

    def test_tabs_keep_player_controls_reachable(self):
        settings = self.w.settings
        tabs = settings.tabs
        labels = [tabs.tabText(i) for i in range(tabs.count())]
        self.assertEqual(labels, ["Graphics", "Display", "Controls", "Sound and game", "Profiles", "Advanced", "Developer"])
        def on_tab(widget, label):
            return tabs.widget(labels.index(label)).isAncestorOf(widget)
        for sid, tab in [("card", "Graphics"), ("NATIV64_WINDOW", "Display"),
                         ("NATIV64_PAD_PREFERRED", "Controls"), ("NATIV64_VKX_DSP_GAIN", "Sound and game"),
                         ("NATIV64_CHEATS", "Sound and game"), ("hang-watch", "Advanced")]:
            self.assertTrue(on_tab(settings.combos[sid], tab), sid)
        self.assertTrue(on_tab(settings.extra, "Advanced"))
        self.assertTrue(on_tab(settings.load_btn, "Profiles"))
        # Once developer-only: the way back to defaults and what the next run changes.
        self.assertTrue(on_tab(settings.defaults_btn, "Profiles") and not settings.defaults_btn.isHidden())
        self.assertTrue(on_tab(settings.diff, "Advanced") and not settings.diff.isHidden())
        self.assertNotIn("(default)", settings.combos["card"].currentText())
        self.assertFalse(self.paths.own_settings.exists(), "opening the window saves nothing")

    def test_graphics_sections_follow_selected_options(self):
        page = self.w.settings
        def shown(sid):
            return page.combos[sid].isVisibleTo(page.tabs.widget(0))
        self.assertFalse(shown("NATIV64_VKX_DLSS_PRESET"))
        self.assertFalse(shown("NATIV64_VKX_HUD_PLACEMENT"))
        self.core_.store.set_many({"NATIV64_VKX_UPSCALER": "fsr4", "NATIV64_VKX_RESOLUTION": "3440x1440"})
        page.refresh()
        self.assertFalse(shown("NATIV64_VKX_DLSS_PRESET"))
        self.assertTrue(shown("NATIV64_VKX_HUD_PLACEMENT"))
        self.core_.store.set("NATIV64_VKX_UPSCALER", "dlss")
        page.refresh()
        self.assertTrue(shown("NATIV64_VKX_DLSS_PRESET"))

    def test_profile_description_and_extra_line_errors_are_visible_without_diff(self):
        page = self.w.settings
        self.core_.store.set("card", "amd")
        page.refresh()
        page.preset.setCurrentIndex(page.preset.findData("AMD 1440p FSR 4 (experimental)"))
        self.assertIn("FSR 4 (experimental) Quality at 1440p", page.profile_about.text())
        self.assertNotIn("never run", page.preset.currentData(gui.Qt.ItemDataRole.ToolTipRole))
        self.core_.store.set_many({}, extra="typo")
        page.refresh()
        self.assertIn("typo", page.errors.text())

    def test_play_profile_list_tracks_settings_save_load_and_delete(self):
        page, row = self.w.settings, self.w.run_page.profiles

        def entries(combo):
            return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]

        self.assertEqual(entries(row.preset), entries(page.preset))
        self.assertIn(("Diagnostics (built-in)", "Diagnostics"), entries(row.preset))
        self.assertEqual(row.preset.findData("AMD diagnostics"), -1)
        with patch.object(QtWidgets.QInputDialog, "getText", return_value=("My preset", True)):
            page.save_btn.click()
        self.assertEqual(entries(row.preset), entries(page.preset))
        self.assertEqual(row.preset.currentText(), "My preset")
        self.assertEqual(row.current.text(), "Current: Custom", "saving does not load")
        row.load_btn.click()
        self.assertEqual(row.current.text(), "Current: My preset")
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Yes):
            page.del_btn.click()
        self.assertEqual(entries(row.preset), entries(page.preset))
        self.assertEqual(row.preset.findData("My preset"), -1)
        self.assertEqual(row.current.text(), "Current: Custom")

    def test_long_preset_name_does_not_widen_play(self):
        name = "My settings " * 40 + "v2"
        self.core_.presets.save(name, {})
        self.core_.load_preset(name)
        self.w.settings.refresh()
        row = self.w.run_page.profiles
        row.preset.setCurrentIndex(row.preset.findData(name))
        self.w.show()
        APP.processEvents()
        self.assertLessEqual(self.w.width(), gui.PLAYER_SIZE[0])
        self.assertLess(len(row.current.text()), len(name))
        self.assertIn(name, row.current.toolTip())

    def test_play_load_applies_settings_load_environment(self):
        row, page = self.w.run_page.profiles, self.w.settings
        name = "AMD 1440p FSR 4 (experimental)"
        self.core_.store.set("card", "amd")
        self.core_.store.set_auto_setup(False)  # profiles need Setup: Custom
        page.refresh()
        page.preset.setCurrentIndex(page.preset.findData(name))
        self.assertEqual(row.preset.currentData(), name)
        page.load_btn.click()
        expected = self.core_.compose().environ({})
        self.assertEqual(expected["NATIV64_VKX_UPSCALER"], "fsr4")
        self.core_.store.defaults()
        self.core_.store.set("card", "amd")
        self.core_.store.set_auto_setup(False)
        page.refresh()
        self.assertNotEqual(self.core_.compose().environ({}), expected)
        row.load_btn.click()
        self.assertEqual(self.core_.compose().environ({}), expected)
        self.assertEqual(page.combos["card"].currentData(), "amd")
        self.assertEqual(row.current.text(), f"Current: {name}")

    def test_auto_swaps_the_profile_row_for_its_targets(self):
        row, page = self.w.run_page.profiles, self.w.settings
        self.core_.display_size = (2560, 1440)
        self.core_.store.set_auto_setup(True)
        page.refresh()
        self.assertTrue(row.row_label.isHidden() and row.preset.isHidden() and row.load_btn.isHidden())
        self.assertFalse(row.auto_box.isHidden())
        self.assertTrue(row.about.isHidden(), "a profile's description does not belong to Auto")
        self.assertEqual(row.target.currentText(), "Screen (2560x1440)")
        self.assertEqual(row.fps.currentData(), 60)
        self.assertEqual(row.fg.currentData(), 1)
        self.assertFalse(page.load_btn.isEnabled())
        i = row.target.findData("3840x2160")
        row.target.setCurrentIndex(i)
        row.target.activated.emit(i)
        i = row.fps.findData(120)
        row.fps.setCurrentIndex(i)
        row.fps.activated.emit(i)
        self.assertTrue(self.core_.store.auto_setup())  # the targets keep Auto
        self.assertEqual(self.core_.store.values()["NATIV64_VKX_RESOLUTION"], "3840x2160")
        self.assertEqual(self.core_.store.auto_targets(), (120, 1))
        self.assertEqual(self.core_.auto_output(self.core_.store.values()), (3840, 2160))
        row.setup.activated.emit(row.setup.findData(False))
        self.assertFalse(row.row_label.isHidden() or row.preset.isHidden())
        self.assertTrue(row.auto_box.isHidden())
        self.assertEqual(page.load_btn.isEnabled(), bool(page.preset.currentData()))

    def test_current_profile_survives_restart_until_game_settings_change(self):
        name = "1080p native"
        self.core_.load_preset(name)
        self.core_.store.set_ui("some_ui_preference", True)
        self.core_.store.set("card", "nvidia")  # Already pinned by the profile.
        window = gui.MainWindow(self.core_)
        try:
            row = window.run_page.profiles
            self.assertEqual(row.current.text(), f"Current: {name}")
            self.assertEqual(row.preset.currentData(), name)
            choice = window.settings.combos["NATIV64_WINDOW"]
            choice.setCurrentIndex(choice.findData("windowed"))
            self.assertEqual(row.current.text(), "Current: Custom")
            self.assertIsNone(self.core_.store.own().loaded_profile)
        finally:
            self.close(window)

    def test_profile_filter_uses_saved_card_not_the_name(self):
        row, page = self.w.run_page.profiles, self.w.settings
        self.core_.load_preset("1440p DLSS")
        page.refresh()
        self.assertEqual(row.preset.findData("AMD 1440p FSR 4 (experimental)"), -1)
        self.core_.presets.save("AMD 1440p FSR 4 (experimental)", {"values": {"card": "nvidia"}})
        page.refresh()
        row.preset.setCurrentIndex(row.preset.findData("AMD 1440p FSR 4 (experimental)"))
        self.assertEqual(page.preset.currentData(), "AMD 1440p FSR 4 (experimental)")
        self.assertEqual(row.current.text(), "Current: 1440p DLSS")
        self.assertNotIn("FSR", row.about.text())
        self.core_.store.set("card", "amd")
        page.refresh()
        self.assertEqual(row.preset.findData("AMD 1440p FSR 4 (experimental)"), -1)
        self.assertEqual(page.preset.findData("1440p DLSS"), -1)
        self.assertGreaterEqual(row.preset.findData("AMD 1080p FSR 3.1"), 0)

    def test_old_settings_remain_intact_and_show_custom(self):
        path = self.paths.own_settings
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.dumps({"values": {"card": "amd"}, "extra": "FOO=1"})
        path.write_text(old)
        self.w.settings.refresh()
        self.assertEqual(self.w.run_page.profiles.current.text(), "Current: Custom")
        self.assertEqual(self.w.settings.combos["card"].currentData(), "amd")
        self.assertEqual(self.w.settings.extra.text(), "FOO=1")
        self.assertEqual(path.read_text(), old)

    def test_play_opens_first_with_readiness_and_a_folded_log(self):
        page = self.w.run_page
        self.assertIs(self.w.tabs.currentWidget(), page)
        self.assertEqual(self.w.tabs.tabText(0), "Play")
        self.assertEqual([self.w.tabs.tabText(i) for i in range(self.w.tabs.count())],
                         ["Play", "Settings", "Mods", "Prepare", "History", "Benchmark", "Hardware", "Cached Textures", "Saves", "Folders",
                          "Scripting", "Help"])
        self.assertEqual(self.w.page_title.text(), "Play")
        page.shader_details.click()
        self.assertIs(self.w.tabs.currentWidget(), self.w.prepare_page)
        self.assertEqual(self.w.page_title.text(), "Prepare")
        self.w.tabs.setCurrentWidget(page)
        self.assertIn("First run?", page.summary.text())
        self.assertEqual(page.badges["Game files"].frameShape(), QtWidgets.QFrame.Shape.NoFrame)
        self.assertNotEqual(page.badges["Game files"].styleSheet(), page.badges["Controller"].styleSheet())
        self.assertIn("MicrosoftGame.config", page.game.text())
        self.assertFalse(self.w.play_btn.isEnabled())
        self.assertFalse(self.w.prepare_page.start_btn.isEnabled())
        self.assertIn("No NVIDIA or AMD", page.card_note.text())
        self.assertIn("game folder", page.shaders.text())
        self.assertIn("Automatic", page.controller.text())
        self.assertEqual(page.badges["Game files"].text(), "missing")
        self.assertEqual(page.badges["Shaders"].text(), "later")
        self.assertTrue(page.log.isHidden())
        page.log_toggle.click()
        self.assertFalse(page.log.isHidden())
        self.assertEqual(self.w.tabs.indexOf(self.w.files), -1)
        self.assertIsNone(self.w.files_box, "no checksum list: no game files check on Folders")

    def test_title_file_check_and_recheck_before_actions(self):
        from unittest.mock import patch
        game = self.paths.game
        config = game / "MICROSOFTGAME.CONFIG"
        config.write_text("<Game>")
        self.assertFalse(self.core_.title_files()[0])
        config.write_text('<Game><ExecutableList><Executable Name="test.exe"/></ExecutableList></Game>')
        self.assertIn("test.exe", self.core_.title_files()[1])
        (game / "test.exe").touch()
        self.w.run_page.recheck.click()
        self.assertTrue(self.w.play_btn.isEnabled())
        self.assertEqual(self.w.run_page.badges["Game files"].text(), "ok")
        self.assertTrue(self.w.prepare_page.start_btn.isEnabled())
        self.assertIn("Not prepared", self.w.run_page.shaders.text())
        game.rename(game.with_name("unmounted"))
        with patch.object(self.core_, "play") as play, patch.object(self.core_, "prepare") as prepare:
            self.w.play()
            self.w.prepare()
            play.assert_not_called()
            prepare.assert_not_called()
        self.assertIn("mounted", self.w.run_page.game.text())
        self.assertFalse(self.w.play_btn.isEnabled())

    def test_card_picker_pins_and_returns_to_automatic_in_both_places(self):
        card = self.w.run_page.card
        settings = self.w.settings.combos["card"]
        self.assertTrue(card.currentText().startswith("Automatic:"))
        card.setCurrentIndex(card.findData("amd"))
        card.activated.emit(card.currentIndex())
        self.assertEqual(self.core_.store.own().values["card"], "amd")
        self.assertEqual(settings.currentData(), "amd")
        self.assertIn("No AMD card matched", self.w.run_page.card_note.text())
        settings.setCurrentIndex(0)
        settings.activated.emit(0)
        self.assertNotIn("card", self.core_.store.own().values)
        self.assertTrue(card.currentText().startswith("Automatic:"))

    def test_files_check_on_folders_with_a_list(self):
        self.paths.checksums.parent.mkdir(parents=True)
        self.paths.checksums.touch()
        window = gui.MainWindow(self.core_)
        try:
            self.assertEqual(window.tabs.indexOf(window.files), -1, "no Files page of its own")
            self.assertIsNotNone(window.files_box)
            self.assertTrue(window.folders.isAncestorOf(window.files), "the check sits on the Folders page")
            names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
            self.assertNotIn("Files", names)
        finally:
            self.close(window)

    def test_sidebar_switches_pages_and_skips_group_headings(self):
        nav = self.w.tabs.nav
        headings = [nav.item(r).text() for r in range(nav.count()) if not nav.item(r).flags()]
        self.assertEqual(headings, ["Game", "Maintenance", "About"])
        row = next(r for r in range(nav.count()) if nav.item(r).text() == "Saves")
        nav.setCurrentRow(row)
        self.assertIs(self.w.tabs.currentWidget(), self.w.saves)
        self.w.tabs.setCurrentWidget(self.w.settings)
        self.assertEqual(nav.currentItem().text(), "Settings")
        self.assertEqual(self.w.pill.text(), "Stopped")
        self.assertEqual(self.w.run_page.headline.text(), "Not ready yet")

    def test_report_card_zips_the_latest_run(self):
        page = self.w.run_page
        page.zip_btn.click()
        self.assertIn("No run yet", page.zip_result.text())
        run = self.paths.state / "nativ64-run-zip"
        run.mkdir(parents=True, exist_ok=True)
        (run / "title.log").write_text("exit 0\n")
        page.zip_btn.click()
        self.assertIn("nativ64-run-zip-logs.zip", page.zip_result.text())
        self.assertTrue((self.paths.state / "nativ64-run-zip-logs.zip").is_file())
        self.assertEqual(page.folder_path, str(self.paths.state))

    def test_play_shows_latest_history_without_starting_a_run(self):
        run = self.paths.state / "nativ64-run-test"
        run.mkdir(parents=True, exist_ok=True)
        (run / "title.log").write_text("2026-01-03T12:00:00Z mock run output 20.0 fps, 50.0 ms/frame\nexit 0\n")
        self.w.history.reload()
        self.assertTrue(wait_for(lambda: (APP.processEvents(), not self.w.history.loading)[1]))
        self.assertIn("Last run: 2026-01-", self.w.run_page.summary.text())
        self.assertIn("closed, 20.0 fps average", self.w.run_page.summary.text())
        self.assertFalse(self.w.run_page.telemetry_strip.isHidden())
        self.assertEqual(self.w.run_page.kpi_fps.text(), "20.0")
        self.assertEqual(self.w.run_page.kpi_ms.text(), "50.0 ms")
        self.assertEqual(self.w.run_page.folder_path, str(run))
        self.w.run_page.log_toggle.click()
        self.assertIn("mock run output", self.w.run_page.log.toPlainText())

    def test_card_mismatch_can_be_fixed_without_pinning_the_sole_vendor(self):
        from nativ64_launcher.cards import Device
        self.paths.detected.devices = [Device("amd", "addr", True, "AMD", "AMD", False, 0)]
        self.core_.table.by_id("card").default = "amd"
        self.core_.store.set("card", "nvidia")
        self.w.settings.refresh()
        page = self.w.run_page
        self.assertIn("only AMD", page.card_note.text())
        self.assertFalse(page.use_auto.isHidden())
        page.use_auto.click()
        self.assertNotIn("card", self.core_.store.own().values)
        self.assertTrue(page.use_auto.isHidden())

    def test_refused_run_keeps_the_reason_after_dismissing_the_dialog(self):
        from unittest.mock import patch
        with (patch.object(self.core_, "title_files", return_value=(True, str(self.paths.game))),
              patch.object(self.core_, "play", side_effect=gui.RunError("Runner not installed")),
              patch.object(gui.QtWidgets.QMessageBox, "warning")):
            self.w.play()
        self.w.tick()
        self.assertIn("Runner not installed", self.w.state.text())

    def test_theme_button_cycles_themes_and_persists_selection(self):
        from nativ64_launcher import theme
        self.addCleanup(theme.set_theme, APP, "default")
        self.assertEqual(theme.CURRENT, "default")
        self.w.theme_btn.click()
        self.assertEqual(theme.CURRENT, "vice")
        self.assertEqual((self.paths.own_settings.parent / "theme").read_text().strip(), "vice")
        self.w.theme_btn.click()
        self.assertEqual(theme.CURRENT, "amber")
        self.w.theme_btn.click()
        self.assertEqual(theme.CURRENT, "default")
