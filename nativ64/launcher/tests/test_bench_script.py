"""A Lua script as a benchmark: --bench-script, the events file and the report, against a stand-in title that
writes the events a script would send. Nothing here starts the title."""
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from nativ64_launcher import bench, bench_script, cli
from test_bench import start_bench


class StandInTitle:
    """The title's side of a script: `script start` writes the events in `plan` to events.jsonl, `script stop`
    and `script status` answer. `plan` is a list of (kind, fields); times run on from the start command."""

    def __init__(self, folder: Path, plan, refuse_start=None, answer_status="file=s.lua state=failed"):
        self.path, self.plan, self.refuse_start = folder / "events.jsonl", plan, refuse_start
        self.commands, self.status = [], answer_status
        self.path.write_text("", encoding="utf-8")

    def emit(self, kind, **fields):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.monotonic(), "kind": kind, **fields}) + "\n")

    def command(self, text):
        self.commands.append(text)
        verb = " ".join(text.split()[:2])
        if verb == "script start":
            if self.refuse_start:
                return False, self.refuse_start
            for kind, fields in self.plan:
                if kind == "script_end":
                    fields = {"file": text.split()[2], **fields}
                self.emit(kind, **fields)
                time.sleep(0.002)
            return True, "started"
        if verb == "script stop":
            self.emit("script_end", file="s.lua", reason="stop")
            return True, "stopped s.lua"
        if verb == "script status":
            return True, self.status
        return True, "done"


def script_file(tmp: Path, text="bench.measure('a', 1)\n", name="s.lua") -> Path:
    p = tmp / name
    p.write_text(text, encoding="utf-8")
    return p


SECTION = [("section_begin", {"name": "still"}), ("section_end", {"name": "still"}), ("shot", {"name": "script-end"}),
           ("note", {"text": "hello"}), ("script_end", {"reason": "finished"})]


class ScriptRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.file = script_file(self.tmp)

    def run_script(self, title, shots=None, limit=5) -> bench_script.ScriptRun:
        """Runs the script on this thread: `done`, or `failed` with the reason."""
        events = bench_script.EventReader(title.path)
        run = bench_script.ScriptRun(str(self.file), title.command, events.read,
                                     (shots if shots is not None else []).append, limit)
        run.run()
        return run

    def test_events_become_sections_and_pictures_between_them(self):
        title, shots = StandInTitle(self.tmp, SECTION), []
        run = self.run_script(title, shots)
        self.assertTrue(run.done, run.failed)
        self.assertEqual([x.name for x in run.sections], ["still"])
        self.assertLess(run.sections[0].start, run.sections[0].end)
        self.assertEqual(shots, ["script-end"])
        self.assertEqual((run.notes, run.ended, run.count), (["hello"], "finished", 5))
        self.assertTrue(title.commands[0].startswith("script start s.lua alone\nbench.measure('a', 1)"))

    def test_a_picture_asked_inside_a_section_fails_the_run(self):
        title, shots = StandInTitle(self.tmp, [("section_begin", {"name": "still"}), ("shot", {"name": "bad"})]), []
        run = self.run_script(title, shots)
        self.assertIn("picture 'bad' inside the section 'still'", run.failed)
        self.assertEqual(shots, [], "no picture was taken")
        self.assertIn("script stop", title.commands)

    def test_sections_that_overlap_or_end_wrongly_fail(self):
        for plan, why in (([("section_begin", {"name": "a"}), ("section_begin", {"name": "b"})], "inside 'a'"),
                          ([("section_end", {"name": "a"})], "not the open one")):
            with self.subTest(why):
                self.assertIn(why, self.run_script(StandInTitle(self.tmp, plan)).failed)

    def test_a_script_error_gives_its_text_in_the_verdict(self):
        plan = [("section_begin", {"name": "a"}), ("script_end", {"file": "s.lua", "reason": "error"})]
        title = StandInTitle(self.tmp, plan, answer_status="file=s.lua state=failed\nlast error: s.lua:3: boom")
        run = self.run_script(title)
        self.assertIn("ended with a script error: s.lua:3: boom", run.failed)
        self.assertEqual(run.error, "s.lua:3: boom")

    def test_a_limit_or_a_stop_by_someone_else_is_named(self):
        for reason, word in (("limit", "a limit of the engine"), ("stop", "a stop"),
                             ("player-change", "a change of the player")):
            with self.subTest(reason):
                plan = [("script_end", {"file": "s.lua", "reason": reason})]
                self.assertIn(word, self.run_script(StandInTitle(self.tmp, plan)).failed)

    def test_a_script_that_ends_without_a_section_fails_with_that_reason(self):
        plan = [("note", {"text": "x"}), ("script_end", {"file": "s.lua", "reason": "finished"})]
        self.assertIn("ended without a measured section", self.run_script(StandInTitle(self.tmp, plan)).failed)

    def test_a_script_that_never_ends_is_stopped_at_the_limit(self):
        title = StandInTitle(self.tmp, [("section_begin", {"name": "a"}), ("section_end", {"name": "a"})])
        started = time.monotonic()
        with mock.patch.object(bench_script, "EVENTS_POLL", 0.02):
            run = self.run_script(title, limit=0.3)
        self.assertIn("did not end within 0.3 s: stopped", run.failed)
        self.assertLess(time.monotonic() - started, 3)
        self.assertIn("script stop", title.commands)
        self.assertEqual([x.name for x in run.sections], ["a"], "what was measured stays")

    def test_a_refused_start_gives_the_titles_reason(self):
        title = StandInTitle(self.tmp, [], refuse_start="s.lua:1: unexpected symbol near <eof>")
        self.assertIn("script refused: s.lua:1: unexpected symbol", self.run_script(title).failed)

    def test_lost_events_and_bad_lines_fail(self):
        run = self.run_script(StandInTitle(self.tmp, [("dropped", {"count": 4})]))
        self.assertIn("lost 4 script events", run.failed)
        title = StandInTitle(self.tmp, [])
        title.path.write_text("not json\n", encoding="utf-8")
        with self.assertRaisesRegex(bench_script.ScriptFailed, "not JSON"):
            bench_script.EventReader(title.path).read()

    def test_events_of_an_earlier_script_are_not_taken(self):
        title = StandInTitle(self.tmp, SECTION)
        title.emit("script_end", file="old.lua", reason="stop")  # before the start, as a late event would be
        self.assertTrue(self.run_script(title).done)

    def test_the_end_of_a_replaced_script_is_not_the_end_of_this_one(self):
        title = StandInTitle(self.tmp, [("script_end", {"file": "free_camera.lua", "reason": "replace"}), *SECTION])
        run = self.run_script(title)
        self.assertTrue(run.done, run.failed)
        self.assertEqual(len(run.sections), 1)

    def test_the_reader_waits_for_the_end_of_a_half_line(self):
        path = self.tmp / "e.jsonl"
        reader = bench_script.EventReader(path)
        self.assertEqual(reader.read(), [])
        path.write_text('{"t": 1, "kind": "a"}\n{"t": 2, "ki', encoding="utf-8")
        self.assertEqual([e["kind"] for e in reader.read()], ["a"])
        with open(path, "a", encoding="utf-8") as f:
            f.write('nd": "b"}\n')
        self.assertEqual([e["kind"] for e in reader.read()], ["b"])

    def test_the_options_go_in_front_of_the_first_line_and_pictures_keep_their_names(self):
        title, shots = StandInTitle(self.tmp, SECTION), []
        events = bench_script.EventReader(title.path)
        run = bench_script.ScriptRun(str(self.file), title.command, events.read, shots.append,
                                     options={"seconds": 60, "turn": -6.5})
        run.run()
        self.assertTrue(run.done, run.failed)
        self.assertIsNotNone(run.finished_at)
        self.assertEqual(title.commands[0].split("\n")[1],
                         "bench.options = {seconds = 60.0, turn = -6.5} bench.measure('a', 1)")
        self.assertEqual(bench_script.options_prefix({}), "")
        for bad in ({"a b": 1}, {"x": float("nan")}, {"x": True}, {"x": "1; os.exit()"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                bench_script.options_prefix(bad)

    def test_the_file_and_the_limit_are_checked(self):
        self.assertEqual(bench_script.check("five_places.lua", 600).name, "five_places.lua")
        with self.assertRaisesRegex(ValueError, "script file not found"):
            bench_script.check("no_such_script.lua", 600)
        with self.assertRaisesRegex(ValueError, "outside 1..3600"):
            bench_script.check("five_places.lua", 0)


def report(**extra) -> dict:
    r = {"format": bench.FORMAT, "verdict": "completed", "outcome": "completed", "label": "", "options": {},
         "phases_s": {"first_present": 4.0}, "window": None, "whole_run": None, "shots": [], "notes": [],
         "log": {"facts": {"gpu": {"name": "Card", "driver": "1"}, "swapchain": {"extent": "3440x1440"}},
                 "exit": "0", "problems": {}, "fatal_lines": []},
         "system": {"cpu": {}, "memory": {}, "os": {}, "kernel": "k", "session": {}}}
    r.update(extra)
    return r


class BenchTest(unittest.TestCase):
    def saves(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        saves = Path(tmp.name) / "saves"
        (saves / "t.gamesave" / "s").mkdir(parents=True)
        (saves / "t.gamesave" / "s" / "game1.sav").write_bytes(b"x")
        return saves

    def test_the_script_is_copied_and_the_cheat_hook_is_on(self):
        saves = self.saves()
        f = script_file(saves.parent, "bench.measure('a', 1)\n", "my_script.lua")
        b, once, _ = start_bench(self, {}, saves=saves, scene="game", script=f)
        self.assertEqual(once["NATIV64_CHEATS"], "1")
        self.assertEqual((b.dir / "scripts" / "my_script.lua").read_text(), "bench.measure('a', 1)\n")
        self.assertIn("script my_script.lua copied to the report folder", " ".join(b.notes))

    def test_a_wrong_script_leaves_no_copy_of_the_saves(self):
        saves = self.saves()
        made = []
        with mock.patch.object(bench, "save_copy", lambda *a: made.append(a) or []):
            with self.assertRaises(ValueError):
                start_bench(self, {}, saves=saves, scene="game", script=str(saves / "missing.lua"))
        self.assertEqual(made, [])

    def test_the_game_scene_runs_the_default_script_and_the_title_scene_none(self):
        b, once, _ = start_bench(self, {}, saves=self.saves(), scene="game")
        self.assertEqual(once["NATIV64_CHEATS"], "1")
        self.assertTrue((b.dir / "scripts" / "default_benchmark.lua").is_file())
        b, once, _ = start_bench(self, {}, scene="title")
        self.assertNotIn("NATIV64_CHEATS", once)
        self.assertFalse(b.scripted)
        b, once, _ = start_bench(self, {}, scene="title", trigger="shift-f7")
        self.assertTrue(b.scripted, "the Shift+F7 press starts the default script")
        self.assertEqual(once["NATIV64_CHEATS"], "1")

    def test_the_last_error_is_that_of_the_benchmark_script(self):
        run = bench_script.ScriptRun.__new__(bench_script.ScriptRun)
        other = "\nfile=b.lua state=failed\nlast error: b.lua:1: other"
        run.command = lambda text: (True, "file=a.lua state=running" + other)
        self.assertIsNone(run._last_error())
        run.command = lambda text: (True, "file=a.lua state=failed\nlast error: a.lua:2: own" + other)
        self.assertEqual(run._last_error(), "a.lua:2: own")

    def test_a_build_without_scripts_or_too_old_is_named_with_the_fix(self):
        b = bench.Bench(mock.MagicMock(), bench.Options(), say=lambda t: None)
        b.command = lambda text: (True, "script=no")
        why = b.check_script()
        self.assertIn("cannot run the benchmark script (check answered script=no)", why)
        self.assertIn("default features", why)
        b.command = lambda text: (True, "script=yes")
        self.assertEqual(b.check_script(), "")
        b.command = lambda text: (False, "this nativ64-run is older than the script commands: build a current one")
        self.assertIn("older than the script commands", b.check_script())

    def test_the_default_script_gets_the_values_and_its_window_is_the_reports(self):
        b = bench.Bench(mock.MagicMock(), bench.Options(seconds=20, turn=-3), say=lambda t: None)
        b.dir, b.t0 = Path("/nonexistent"), time.monotonic()
        sent = []
        with mock.patch.object(bench_script.ScriptRun, "start", lambda run: sent.append(run) or run):
            self.assertEqual(b.start_script(warmup=0, turn=0), "script")
        run = sent[0]
        self.assertEqual(run.prefix, "bench.options = {seconds = 20.0, warmup = 0.0, turn = 0.0} ")
        self.assertEqual(Path(run.file).name, "default_benchmark.lua")
        self.assertEqual(run.limit, bench_script.SCRIPT_TIMEOUT + 20)
        self.assertIsNone(b.script_window())
        run.sections = [bench_script.Section("still", 1.0, 2.0), bench_script.Section("window", 3.0, 23.0)]
        self.assertEqual(b.script_window(), (3.0, 23.0))
        self.assertEqual(run.shot, b.shot_now, "the title waits for the picture under the name in its event")

    def test_compare_names_a_stick_run_against_a_script_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, rep in (("stick", report(scene="game", options={"pan": 0.6})),
                              ("lua", report(scene="game", window={"measured_by": "script"}))):
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / "report.json").write_text(json.dumps(rep), encoding="utf-8")
                paths.append(Path(tmp) / name)
            text = bench.compare(paths)
        self.assertIn("stick ", text)
        self.assertIn("script*", text)

    def test_the_sections_go_into_the_report_the_markdown_and_the_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            b = bench.Bench(mock.MagicMock(), bench.Options(script=Path("five_places.lua")), say=lambda t: None)
            b.dir, b.t0 = tmp, time.monotonic()
            title = StandInTitle(tmp, SECTION)
            b.script = bench_script.ScriptRun("five_places.lua", title.command,
                                              bench_script.EventReader(title.path).read, lambda name: None)
            b.script.run()
            self.assertTrue(b.script.done, b.script.failed)
            sec = b.script.sections[0]
            frames = [(int(sec.start * 1e6) + i * 100, i, 1920, 1080, 0, 0) for i in range(-50, 300)]
            sc = b.script_report(frames, lambda t: int(t * 1e6), mock.MagicMock(rows=[]))
            self.assertEqual([s["name"] for s in sc["sections"]], ["still"])
            self.assertEqual(sc["overall"]["fps_rendered"], sc["sections"][0]["stats"]["fps_rendered"])
            self.assertEqual((sc["notes"], sc["ended"], sc["failed"]), (["hello"], "finished", None))
            r = report(script=sc, resolution={"render": "3440x1440"})
            r["log"]["facts"]["cheats"] = True
            md = bench.markdown(r)
            self.assertIn("## Script five_places.lua", md)
            self.assertIn("| still |", md)
            paths = []
            for name, rep in (("plain", report(resolution={"render": "3440x1440"})), ("script", r)):
                (tmp / name).mkdir()
                (tmp / name / "report.json").write_text(json.dumps(rep), encoding="utf-8")
                paths.append(tmp / name)
            text = bench.compare(paths)
        self.assertIn("on*", text)  # the script run had the cheat hook on, the first did not
        self.assertIn(f"{sc['overall']['fps_rendered']:.2f}", text)  # the script's row is its overall mean
        self.assertIn("script  still", text)

    def test_the_history_row_of_a_script_run(self):
        try:
            from nativ64_launcher import bench_page
        except ImportError:
            self.skipTest("PySide6 is not installed")
        r = report(script={"overall": {"fps_rendered": 61.0, "low_1pct_fps": 40.0,
                                       "frame_ms": {"p50": 16.0, "p99": 25.0}}}, verdict="script-failed")
        row = bench_page.report_row(r, Path("x"))
        self.assertEqual((row["fps"], row["low_1pct"], row["p99"]), (61.0, 40.0, 25.0))
        self.assertIn("script-failed", bench_page.VERDICTS)


class CliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        try:
            code = cli.main(list(argv), core=mock.MagicMock(), out=out, err=err)
        except SystemExit as e:
            code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_the_options_need_bench(self):
        with mock.patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(self.run_cli("--bench-script", "a.lua")[0], 2)
            self.assertEqual(self.run_cli("--bench", "--bench-script-limit", "5")[0], 2)
        self.assertIn("--bench-script requires --bench", err.getvalue())
        self.assertIn("--bench-script-limit requires --bench-script", err.getvalue())

    def test_a_missing_file_or_the_title_scene_is_refused_before_the_game_starts(self):
        code, _, err = self.run_cli("--bench", "--bench-script", "no_such_script.lua")
        self.assertEqual(code, 2)
        self.assertIn("--bench-script: script file not found: no_such_script.lua", err)
        code, _, err = self.run_cli("--bench", "--bench-script", "five_places.lua", "--bench-scene", "title")
        self.assertEqual(code, 2)
        self.assertIn("--bench-script: needs the game scene", err)


if __name__ == "__main__":
    unittest.main()
