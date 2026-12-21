"""The Save editor page's in-game edits: parsing, the one Play that takes them, the page."""

import os
import signal
import unittest
from types import SimpleNamespace

from helpers import TempHome, wait_for

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6 import QtWidgets  # noqa: E402

from nativ64_launcher import game_edits  # noqa: E402
from nativ64_launcher.game_edits import CASH_MAX, CASH_VAR, Edits, parse_cash  # noqa: E402
from nativ64_launcher.runs import RunError  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class ParseCash(unittest.TestCase):
    def test_whole_dollars_with_separators(self):
        self.assertIsNone(parse_cash(""))
        self.assertIsNone(parse_cash("   "))
        self.assertEqual(parse_cash("0"), 0)
        self.assertEqual(parse_cash(" 250000 "), 250_000)
        self.assertEqual(parse_cash("1,000,000"), 1_000_000)
        self.assertEqual(parse_cash("1_000 000"), 1_000_000)
        self.assertEqual(parse_cash(str(CASH_MAX)), CASH_MAX)

    def test_refuses_anything_else(self):
        for bad in ["-5", "12.5", "1e6", "$100", "abc", "١٢٣", str(CASH_MAX + 1), "9" * 30]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cash(bad)

    def test_env_only_when_set(self):
        e = Edits()
        self.assertEqual(e.env(), [])
        self.assertFalse(e.any())
        e.cash = 0
        self.assertEqual(e.env(), [(CASH_VAR, "0")])
        self.assertIn("$0", e.summary())
        e.clear()
        self.assertEqual(e.env(), [])

    def test_runner_limit_matches(self):
        # The runner refuses above its own CASH_MAX; the launcher must never send more.
        crates = os.path.join(os.path.dirname(__file__), "..", "..", "crates")
        # nativ64-title holds the cheats since larp went; nativ64-larp before.
        src = next(p for p in (os.path.join(crates, c, "src", "hle", "cheats", "edit.rs")
                               for c in ("nativ64-title", "nativ64-larp")) if os.path.exists(p))
        with open(src, encoding="utf-8") as f:
            self.assertIn(f"pub const CASH_MAX: u32 = {CASH_MAX:_};", f.read())


class OnePlay(TempHome):
    def tearDown(self):
        for pid in self.started:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        super().tearDown()

    def ended(self, core, rec):
        return wait_for(lambda: not core.runner.running(rec) and rec.log.read_text().rstrip().endswith(
            tuple(f"exit {n}" for n in range(256))), timeout=15)

    def test_the_next_play_takes_the_edit_and_a_later_one_does_not(self):
        core, _ = self.core()
        core.store.set_many({}, extra=f"FAKE_SHOW={CASH_VAR}")
        core.edits.cash = 250_000
        self.assertNotIn(CASH_VAR, core.compose().set, "only Play sends it, not Prepare or a check")
        rec = core.play()
        self.assertTrue(self.ended(core, rec))
        self.assertIn(f"env {CASH_VAR}=250000", rec.log.read_text())
        env = (rec.log.parent / "run.env").read_text()
        self.assertIn("# save editor: Cash set to $250,000 after your save loads", env)
        self.assertFalse(core.edits.any(), "cleared once the run started")
        rec = core.play()
        self.assertTrue(self.ended(core, rec))
        self.assertIn(f"env {CASH_VAR}=<unset>", rec.log.read_text())

    def test_a_play_that_does_not_start_keeps_the_edit(self):
        core, _ = self.core()
        core.edits.cash = 5
        core.runner.title_up = lambda: [SimpleNamespace(pid=1)]  # a title already up
        with self.assertRaises(RunError):
            core.play()
        self.assertEqual(core.edits.cash, 5)


class Page(TempHome):
    def test_typing_sets_and_bad_input_sends_nothing(self):
        from nativ64_launcher.game_edits_page import InGameEdits
        core, _ = self.core()
        page = InGameEdits(core)
        self.assertIn("no in-game edits", page.next_play.text())
        page.cash.setText("1,500")
        page._edited(page.cash.text())
        self.assertEqual(core.edits.cash, 1500)
        self.assertIn("$1,500", page.next_play.text())
        page._edited("-3")
        self.assertIsNone(core.edits.cash)
        self.assertIn("Not applied", page.error.text())
        self.assertIn("no in-game edits", page.next_play.text())
        page._edited("7")
        core.edits.clear()  # what a started Play does
        page.refresh()
        self.assertEqual(page.cash.text(), "")
        self.assertIn("no in-game edits", page.next_play.text())
        page.cash.setText("9")
        page._edited("9")
        page.clear()
        self.assertIsNone(core.edits.cash)
        self.assertEqual(page.cash.text(), "")
        page.deleteLater()

    def test_saves_page_has_one_alpha_notice_for_editing(self):
        from nativ64_launcher import gui
        from nativ64_launcher.game_edits_page import ALPHA
        core, _ = self.core()
        page = gui.SavesPage(core, lambda: False)
        texts = [w.text() for w in page.findChildren(QtWidgets.QLabel)]
        self.assertEqual(texts.count("ALPHA"), 1)
        self.assertEqual(texts.count(ALPHA), 1)
        self.assertIs(page.edits.core, core)
        self.assertTrue(game_edits.CASH_MAX > 0)
        page.list.stop()
        page.deleteLater()


if __name__ == "__main__":
    unittest.main()
