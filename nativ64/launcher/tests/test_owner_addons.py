from helpers import TempHome
from nativ64_launcher.core import Core
from nativ64_launcher.owner_addons import ENV, SWITCH


class LocalAddons(TempHome):
    def setUp(self):
        super().setUp()
        self.binary = self.fake_runner('#!/bin/sh\n[ "$*" = "--check --build-features" ] && echo owner-durables\n')
        self.path = self.paths.config / 'owned-addons.txt'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text('SKU1,SKU2\n')

    def test_visible_only_with_a_capable_runner_even_before_first_save(self):
        core = Core(self.paths)
        self.assertEqual(core.table.by_id(SWITCH).page, "advanced")
        self.path.unlink()
        core = Core(self.paths)
        self.assertEqual(core.table.by_id(SWITCH).page, "advanced")
        self.assertNotIn(ENV, core.compose().set)
        self.assertFalse(core.compose().warnings)
        self.path.write_text('SKU1,SKU2\n')
        self.binary.write_text('#!/bin/sh\necho owner-durables\nexit 1\n')
        self.hidden()
        self.binary.unlink()
        self.hidden()

    def hidden(self):
        core = Core(self.paths)
        with self.assertRaises(KeyError):
            core.table.by_id(SWITCH)
        c = core.compose()
        self.assertNotIn(ENV, c.environ({ENV: 'inherited'}))
        self.assertFalse(c.errors)
        self.assertFalse(c.warnings)

    def test_owned_is_the_default(self):
        self.assertEqual(Core(self.paths).compose().set[ENV], 'SKU1,SKU2')

    def test_product_list_is_local_not_in_exported_presets_or_run_logs(self):
        import json
        from nativ64_launcher import runs, ziplogs
        core = Core(self.paths)
        launch = core.compose()
        self.assertEqual(launch.environ({})[ENV], "SKU1,SKU2")
        self.assertNotIn("SKU1", json.dumps(core.store.snapshot()))
        log = self.root / "run.env"
        runs.write_run_env(log, launch, core.differences(launch), 0)
        self.assertNotIn("SKU1", log.read_text())
        self.assertNotIn(b"SKU1", ziplogs.masked(b"NATIV64_VKX_OWNED_DURABLES=SKU1,SKU2", self.home))

    def test_reads_only_local_ids_and_base_unsets(self):
        core = Core(self.paths)
        core.store.set_many({SWITCH: 'owned'}, extra=f'{ENV}=stale')
        self.assertEqual(core.compose().set[ENV], 'SKU1,SKU2')
        self.path.write_text('SKU1\nSKU2')
        self.assertTrue(core.compose().errors)
        self.path.write_text('SKU1, SKU2\n')
        self.assertEqual(core.compose().set[ENV], 'SKU1,SKU2')
        core.store.set(SWITCH, 'base')
        c = core.compose()
        self.assertFalse(c.errors)
        self.assertNotIn(ENV, c.environ({ENV: 'inherited'}))

    def test_file_removed_after_start_falls_back_to_base(self):
        core = Core(self.paths)
        self.path.unlink()
        c = core.compose()
        self.assertFalse(c.warnings)
        self.assertNotIn(ENV, c.environ({ENV: 'inherited'}))

    def window(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from nativ64_launcher import gui
        from helpers import close_window
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.binary.write_text('#!/bin/sh\ncase "$*" in\n*--build-features) echo owner-durables;;\n*--engines) echo "engines: vkx";;\nesac\n')
        self.paths.cards["amd"] = "Radeon RX 9070 XT"
        w = gui.MainWindow(Core(self.paths))
        self.addCleanup(close_window, w)
        w.show()
        w.tabs.setCurrentWidget(w.products)
        self.app.processEvents()
        self.assertEqual(w.page_title.text(), "Owned products")
        self.assertTrue(w.products.editor.isVisible())
        return w

    def test_sidebar_edits_and_reuses_ids(self):
        self.path.unlink()
        w = self.window()
        page = w.products
        self.assertFalse(self.path.exists())
        page.editor.insertPlainText("SKU1, SKU2\nSKU1")
        self.assertTrue(page.save_btn.isEnabled())
        self.assertFalse(self.path.exists())
        page.save_btn.click()
        self.assertEqual(self.path.read_text(), "SKU1,SKU2\n")
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(w.core.compose().set[ENV], "SKU1,SKU2")
        page.mode.click()
        self.assertNotIn(ENV, w.core.compose().environ({ENV: "inherited"}))
        self.assertEqual(self.path.read_text(), "SKU1,SKU2\n")
        page.mode.click()
        self.assertEqual(w.core.compose().set[ENV], "SKU1,SKU2")
        page.editor.selectAll()
        page.editor.textCursor().removeSelectedText()
        page.save_btn.click()
        self.assertEqual(self.path.read_text(), "")
        self.assertNotIn(ENV, w.core.compose().set)

    def test_sidebar_validation_and_conflict_do_not_overwrite(self):
        w = self.window()
        page = w.products
        self.assertEqual(page.editor.toPlainText(), "SKU1\nSKU2")
        page.editor.insertPlainText("invalid!")
        self.assertFalse(page.save_btn.isEnabled())
        self.assertEqual(self.path.read_text(), "SKU1,SKU2\n")
        page.reload_btn.click()
        page.editor.insertPlainText("SKU3\n")
        self.path.write_text("SKU4\n")
        page.save_btn.click()
        self.assertIn("changed elsewhere", page.status.text())
        self.assertEqual(self.path.read_text(), "SKU4\n")
        page.reload_btn.click()
        self.assertEqual(page.editor.toPlainText(), "SKU4")
