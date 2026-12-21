"""The Benchmark page, offscreen: history, chart data, compare, delete and the worker, with fake
benchmarks of both API shapes. Nothing here starts the title or a runner."""

import json
import os
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from nativ64_launcher import bench, bench_page  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pump(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        APP.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    APP.processEvents()
    return pred()


def write_report(root: Path, name: str, *, fps=60.0, low=50.0, p99=20.0, card="GeForce RTX 5090",
                 label="", date="2026-12-16T10:00:00+0000", verdict="completed", up=("NATIV64_VKX_UPSCALER",
                                                                                      "dlss"), extra=None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    report = {"format": "nativ64-bench-1", "verdict": verdict, "date": date, "label": label,
              "phases_s": {"first_present": 6.5},
              "window": {"fps_rendered": fps, "low_1pct_fps": low, "low_01pct_fps": low - 5, "hitches": 2,
                         "frame_ms": {"p50": 16.6, "p99": p99},
                         "telemetry": {"nv_util_pct": {"mean": 97.0}, "nv_mem_util_pct": {"mean": 40.0}}},
              "log": {"facts": {"gpu": {"name": card, "driver": "620.85.02"},
                                "swapchain": {"extent": "2560x1440"}}},
              "system": {"settings": [f"{up[0]}={up[1]}", f"{up[0]}_SCALE=0.67"]},
              "shots": [{"name": "first", "file": "shots/first.png"}]}
    report.update(extra or {})
    (d / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with zipfile.ZipFile(d.with_suffix(".zip"), "w") as z:
        z.writestr(f"{name}/report.json", json.dumps(report))
    return d


class FakeCore:
    def __init__(self, state: Path):
        self.paths = SimpleNamespace(state=state)
        self.run_up = Mock(return_value=False)
        self.preparer = SimpleNamespace(running=Mock(return_value=False), stop=Mock(return_value=[1]))
        self.runner = SimpleNamespace(running=Mock(return_value=True), stop=Mock(return_value=[1]))


class FakeBench:
    """The Bench shape: say and progress callbacks, Options.cancel. It runs until `finish` is set
    or the page sets cancel, then writes a report ("completed" or "cancelled")."""
    finish = threading.Event()
    fail = False
    refuse = False

    def __init__(self, core, opts, say=print, progress=None):
        self.core, self.opts, self.say, self.progress = core, opts, say, progress
        self.dir = core.paths.state / "benchmarks" / ("20261216-120000-" + (opts.label or "x"))

    def run(self) -> int:
        if self.fail:
            raise RuntimeError("boom")
        if self.refuse:
            self.say("a run or a prepare is up: benchmark once it has ended")
            return 1
        self.say("scene: game")
        self.progress({"state": "nav", "elapsed_s": 12.0, "phase_s": 3.0, "window_s": 60, "fps_last_s": None})
        self.say("warming up 30 s, then measuring 60 s")
        self.progress({"state": "measure", "elapsed_s": 40.0, "phase_s": 1.0, "window_s": 60, "fps_last_s": 88.0})
        end = time.monotonic() + 10
        while time.monotonic() < end and not self.finish.is_set() and not self.opts.cancel.is_set():
            time.sleep(0.02)
        verdict = "cancelled" if self.opts.cancel.is_set() else "completed"
        write_report(self.dir.parent, self.dir.name, label=self.opts.label, verdict=verdict, extra=NAV_EXTRA)
        return 0 if verdict == "completed" else 2


NAV_EXTRA = {"scene": "game",
             "nav": [{"step": 1, "kind": "lit", "took_s": 40.0}, {"step": 2, "kind": "press", "arg": "A", "took_s": 1.0},
                     {"step": 3, "kind": "steady", "took_s": 50.0}, {"step": "end", "picture": "ok"}],
             "input": [[41.0, "press A"], [42.0, "release A"], [100.0, "stick rx 0.6"]]}


def fake_module():
    return SimpleNamespace(Options=bench.Options, Bench=FakeBench, load_report=bench.load_report,
                           list_reports=bench.list_reports, compare=Mock(return_value="report  verdict\n"))


class History(TempHome):
    def setUp(self):
        super().setUp()
        self.bench_root = self.root / "state" / "benchmarks"
        write_report(self.bench_root, "20261214-100000-a", fps=50.0, card="Radeon RX 9070 XT", label="radeon",
                     date="2026-12-14T10:00:00+0000", up=("LARP_UPSCALER", "fsr"))
        write_report(self.bench_root, "20261216-100000-b", fps=90.0, label="dlss", date="2026-12-16T10:00:00+0000")
        write_report(self.bench_root, "20261215-100000-c", fps=70.0, date="2026-12-15T10:00:00+0000")
        broken = self.bench_root / "20261216-110000-broken"
        broken.mkdir()
        (broken / "report.json").write_text("{not json", encoding="utf-8")
        (self.bench_root / "20261213-090000-empty").mkdir()

    def test_rows_come_newest_first_and_unreadable_ones_stay_listed(self):
        rows = bench_page.history_rows(self.bench_root, fake_module())
        self.assertEqual([r["path"].name for r in rows],
                         ["20261216-110000-broken", "20261216-100000-b", "20261215-100000-c",
                          "20261214-100000-a", "20261213-090000-empty"])
        self.assertEqual(rows[0]["verdict"], "unreadable")
        self.assertEqual(rows[0]["error"], "report.json can't be read")
        self.assertEqual(rows[-1]["verdict"], "unreadable")
        b = rows[1]
        self.assertEqual((b["fps"], b["low_1pct"], b["p99"], b["hitches"], b["gpu_util"]), (90.0, 50.0, 20.0, 2, 97.0))
        self.assertEqual((b["card"], b["output"], b["upscaler"], b["label"]),
                         ("GeForce RTX 5090", "2560x1440", "dlss 0.67", "dlss"))
        self.assertEqual(b["zip"], self.bench_root / "20261216-100000-b.zip")
        self.assertEqual(rows[3]["upscaler"], "fsr 0.67")  # an older report's larp-era names

    def test_folders_list_reports_skips_still_show_as_unreadable(self):
        rows = bench_page.history_rows(self.bench_root)
        errors = {r["path"].name: r["error"] for r in rows if r["error"]}
        self.assertEqual(errors, {"20261216-110000-broken": "report.json can't be read",
                                  "20261213-090000-empty": "no report.json"})
        self.assertEqual(bench_page.history_rows(self.root / "missing"), [])

    def test_scene_and_nav_show_when_present(self):
        d = write_report(self.bench_root, "20261216-120000-s", extra=NAV_EXTRA)
        row = bench_page.report_row(bench.load_report(d), d)
        self.assertEqual(row["scene"], "game")
        self.assertEqual(row["nav_summary"],
                         "3 steps in 91 s, 1 button press, 3 inputs sent, picture in game: ok")
        self.assertEqual(bench_page.report_row({}, d)["scene"], "")
        self.assertEqual(bench_page.nav_summary({"nav": [{"step": 1, "kind": "lit", "took_s": 300.0}]}),
                         "1 steps in 300 s, stopped before reaching the game")
        self.assertEqual(bench_page.nav_summary({"nav": None, "input": []}), "")

    def test_filter_by_card_and_text(self):
        rows = bench_page.history_rows(self.bench_root, fake_module())
        self.assertEqual([r["label"] for r in bench_page.filter_rows(rows, card="Radeon RX 9070 XT")], ["radeon"])
        self.assertEqual([r["label"] for r in bench_page.filter_rows(rows, text="DLS")], ["dlss"])
        self.assertEqual(len(bench_page.filter_rows(rows, text="rtx 5090")), 2)
        rows[1]["scene"] = "game"
        self.assertEqual(len(bench_page.filter_rows(rows, text="game")), 1)
        self.assertEqual(len(bench_page.filter_rows(rows)), 5)

    def test_delete_run_refuses_anything_outside_the_folder(self):
        outside = self.root / "elsewhere"
        outside.mkdir()
        with self.assertRaises(ValueError):
            bench_page.delete_run(self.bench_root, outside)
        bench_page.delete_run(self.bench_root, self.bench_root / "20261215-100000-c")
        self.assertFalse((self.bench_root / "20261215-100000-c").exists())
        self.assertFalse((self.bench_root / "20261215-100000-c.zip").exists())
        self.assertTrue(outside.is_dir())


class Trend(TempHome):
    def test_points_spread_runs_and_scale_from_zero(self):
        low, high, pts = bench_page.trend_points([[10.0, 20.0, None], [5.0, None, 8.0]], 100, 50, pad=0)
        self.assertEqual((low, high), (0.0, 22.0))
        self.assertEqual([p[0] for p in pts[0][:2]], [0.0, 50.0])
        self.assertIsNone(pts[0][2])
        self.assertAlmostEqual(pts[0][1][1], 50 * (1 - 20 / 22))
        self.assertAlmostEqual(pts[1][2][0], 100.0)
        _, _, one = bench_page.trend_points([[30.0]], 100, 50, pad=0)
        self.assertEqual(one[0][0][0], 50.0)  # a single run sits in the middle
        self.assertEqual(bench_page.trend_points([[None]], 100, 50)[1], 1.0)

    def test_chart_keeps_runs_with_a_frame_rate_oldest_first_and_finds_the_hovered_one(self):
        chart = bench_page.TrendChart()
        chart.resize(400, 140)
        rows = [{"fps": 90.0, "low_1pct": 80.0, "when": 3, "label": "c", "card": "", "path": Path("c"), "p99": 1.0},
                {"fps": None, "low_1pct": None, "when": 2, "label": "b", "card": "", "path": Path("b"), "p99": None},
                {"fps": 60.0, "low_1pct": 50.0, "when": 1, "label": "a", "card": "", "path": Path("a"), "p99": 2.0}]
        chart.set_rows(rows)
        self.assertEqual([r["label"] for r in chart.rows], ["a", "c"])
        _, _, pts = chart.geometry_for()
        self.assertEqual(chart.nearest(chart.LEFT + pts[0][1][0]), 1)
        self.assertIsNone(chart.nearest(chart.LEFT + (pts[0][0][0] + pts[0][1][0]) / 2))
        self.assertIn("Avg fps 90.0", chart.tip(1))
        chart.grab()  # paints without error


class Page(TempHome):
    def setUp(self):
        super().setUp()
        self.state = self.root / "state"
        self.bench_root = self.state / "benchmarks"
        self.core = FakeCore(self.state)
        FakeBench.finish = threading.Event()
        FakeBench.fail = FakeBench.refuse = False

    def page(self, module=None):
        p = bench_page.BenchPage(self.core, module=module or fake_module())
        self.addCleanup(p.deleteLater)
        self.addCleanup(p.timer.stop)
        return p

    def test_table_lists_newest_first_and_compare_needs_two_readable_runs(self):
        write_report(self.bench_root, "20261214-100000-a", date="2026-12-14T10:00:00+0000")
        write_report(self.bench_root, "20261216-100000-b", date="2026-12-16T10:00:00+0000")
        (self.bench_root / "20261217-000000-broken").mkdir()
        mod = fake_module()
        p = self.page(mod)
        p.reload(wait=True)
        self.assertTrue(pump(lambda: p.table.rowCount() == 3))
        self.assertEqual([p.table.item(r, 0).data(bench_page.Qt.ItemDataRole.UserRole).rsplit("/", 1)[1]
                          for r in range(3)], ["20261217-000000-broken", "20261216-100000-b", "20261214-100000-a"])
        p.table.selectRow(0)
        p.table.selectionModel().select(p.table.model().index(1, 0),
                                        bench_page.QtCore.QItemSelectionModel.SelectionFlag.Select
                                        | bench_page.QtCore.QItemSelectionModel.SelectionFlag.Rows)
        self.assertFalse(p.compare_btn.isEnabled())  # one of the two is unreadable
        p.table.selectAll()
        self.assertTrue(p.compare_btn.isEnabled())
        self.assertFalse(p.compare_card.isHidden())
        self.assertIn("Avg FPS", p.compare_metrics)
        self.assertNotEqual(p.compare_metrics["Avg FPS"][1].text(), "")
        p.compare()
        mod.compare.assert_called_once()
        self.assertEqual(sorted(x.name for x in mod.compare.call_args[0][0]),
                         ["20261214-100000-a", "20261216-100000-b"])
        p.compare_dialog.close()
        self.assertIn("3 benchmarks", p.history_status.text())

    def test_filters_narrow_table_and_chart(self):
        write_report(self.bench_root, "20261214-100000-a", card="Radeon RX 9070 XT", label="amd")
        write_report(self.bench_root, "20261216-100000-b", label="nv")
        p = self.page()
        p.reload(wait=True)
        self.assertTrue(pump(lambda: p.card_filter.count() == 3))
        p.card_filter.setCurrentIndex(p.card_filter.findData("Radeon RX 9070 XT"))
        self.assertEqual(p.table.rowCount(), 1)
        self.assertEqual(len(p.chart.rows), 1)
        p.card_filter.setCurrentIndex(0)
        p.text_filter.setText("nv")
        self.assertEqual(p.table.rowCount(), 1)
        self.assertIn("1 of 2", p.history_status.text())

    def test_delete_asks_first(self):
        d = write_report(self.bench_root, "20261216-100000-b")
        p = self.page()
        p.reload(wait=True)
        self.assertTrue(pump(lambda: p.table.rowCount() == 1))
        p.table.selectRow(0)
        no, yes = QtWidgets.QMessageBox.StandardButton.No, QtWidgets.QMessageBox.StandardButton.Yes
        with patch.object(QtWidgets.QMessageBox, "question", return_value=no) as ask:
            p.delete()
        ask.assert_called_once()
        self.assertTrue(d.is_dir())
        with patch.object(QtWidgets.QMessageBox, "question", return_value=yes):
            p.delete()
        self.assertFalse(d.exists())
        self.assertFalse(d.with_suffix(".zip").exists())
        self.assertTrue(pump(lambda: p.table.rowCount() == 0))

    def test_run_is_off_while_the_game_or_a_prepare_is_up(self):
        p = self.page()
        self.assertTrue(p.run_btn.isEnabled())
        self.core.run_up.return_value = True
        p.tick()
        self.assertFalse(p.run_btn.isEnabled())
        self.assertIn("Play page", p.state.text())
        p.start()
        self.assertIsNone(p.worker)
        self.core.run_up.return_value = False
        self.core.preparer.running.return_value = True
        p.tick()
        self.assertFalse(p.run_btn.isEnabled())
        self.assertIn("Prepare is running", p.state.text())
        self.core.preparer.running.return_value = False
        p.tick()
        self.assertTrue(p.run_btn.isEnabled())
        self.assertEqual(p.state.text(), "")
        window_run = Mock(return_value=True)
        p2 = bench_page.BenchPage(self.core, run_up=window_run, module=fake_module())
        self.addCleanup(p2.timer.stop)
        self.assertFalse(p2.run_btn.isEnabled())

    def test_a_run_shows_progress_and_its_result(self):
        p = self.page()
        p.label.setText("first-try")
        p.scene.setCurrentIndex(p.scene.findData("game"))
        p.advanced_btn.setChecked(True)
        p.turn.setValue(12.0)
        ended = []
        p.finished.connect(ended.append)
        p.start()
        self.assertEqual((p.worker.bench.opts.scene, p.worker.bench.opts.turn, p.worker.bench.opts.label),
                         ("game", 12.0, "first-try"))
        self.assertTrue(pump(lambda: p.worker.last_progress.get("state") == "measure"))
        self.assertTrue(p.stop_btn.isEnabled())
        self.assertFalse(p.run_btn.isEnabled())
        self.assertFalse(p.scene.isEnabled())
        p.tick()
        self.assertTrue(p.state.text().startswith("Measuring, 0:0"), p.state.text())
        self.assertIn("88 fps", p.state.text())
        FakeBench.finish.set()
        self.assertTrue(pump(lambda: ended))
        self.assertEqual(Path(ended[0]).name, "20261216-120000-first-try")
        self.assertTrue(p.result_card.isVisibleTo(p))
        self.assertEqual(p.verdict.text(), "Completed")
        self.assertIn(bench_page.theme.GREEN, p.verdict.styleSheet())
        self.assertEqual(p.result_scene.text(), "Where: In game. Getting into the game: 3 steps in 91 s, "
                                                "1 button press, 3 inputs sent, picture in game: ok")
        self.assertEqual(p.stat_values["Avg fps"].text(), "60.0")
        self.assertEqual(p.stat_values["GPU load"].text(), "97%")
        self.assertEqual(p.state.text(), "Finished.")
        self.assertTrue(pump(lambda: p.table.rowCount() == 1))
        self.assertEqual(p.table.item(0, bench_page.COLUMNS.index("Scene")).text(), "In game")
        self.assertTrue(p.run_btn.isEnabled())

    def test_stop_sets_cancel_and_the_report_says_cancelled(self):
        p = self.page()
        ended = []
        p.finished.connect(ended.append)
        p.start()
        self.assertTrue(pump(lambda: "warming up" in p.log.toPlainText()))
        p.stop()
        self.assertTrue(p.worker.bench.opts.cancel.is_set())
        p.tick()
        self.assertTrue(p.state.text().startswith("Stopping"))
        self.assertFalse(p.stop_btn.isEnabled())
        self.assertTrue(pump(lambda: ended))
        self.core.runner.stop.assert_not_called()
        self.assertEqual(p.verdict.text(), "Cancelled")
        self.assertIn(bench_page.theme.YELLOW, p.verdict.styleSheet())
        self.assertEqual(p.state.text(), "Ended early. The report says why.")

    def test_by_hand_trigger_turns_off_scene_and_warmup(self):
        p = self.page()
        self.assertEqual(p.scene.currentData(), bench.Options.scene)
        self.assertIn("save of play", p.trigger_hint.text())
        p.scene.setCurrentIndex(p.scene.findData("title"))
        self.assertIn("No input", p.trigger_hint.text())
        p.trigger.setCurrentIndex(p.trigger.findData("shift-f7"))
        self.assertFalse(p.scene.isEnabled())
        self.assertFalse(p.warmup.isEnabled())
        self.assertIn("You play", p.trigger_hint.text())
        self.assertFalse(p.advanced.isVisibleTo(p))
        p.advanced_btn.setChecked(True)
        self.assertTrue(p.advanced.isVisibleTo(p))
        p.nav.setText("")
        self.assertEqual(p.options().nav, bench.Options.nav)
        p.nav.setText("wait:5")
        p.nav_reset.click()
        self.assertEqual(p.nav.text(), bench.Options.nav)

    def test_a_benchmark_that_refuses_to_start_shows_why(self):
        FakeBench.refuse = True
        p = self.page()
        p.start()
        self.assertTrue(pump(lambda: "did not start" in p.state.text()))
        self.assertIn("a run or a prepare is up", p.log.toPlainText())
        self.assertFalse(p.result_card.isVisibleTo(p))

    def test_a_crash_in_the_benchmark_is_reported(self):
        FakeBench.fail = True
        p = self.page()
        p.start()
        self.assertTrue(pump(lambda: "failed" in p.state.text()))
        self.assertIn("RuntimeError: boom", p.state.text())
        self.assertIsNone(p.worker)
        self.assertTrue(p.run_btn.isEnabled())
