"""Script files in the running game: --script-start, --script-reload, --script-stop, --script-status, --script-log
and --script-watch against the stand-in game (helpers.FAKE in console mode). Nothing here starts the title."""

import io
import os
import unittest
from pathlib import Path

import test_console

from nativ64_launcher import cli, console, paths, scripts


class Scripts(test_console.Console):
    def run_cli(self, core, *args) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(list(args), core=core, out=out, err=err)
        return code, out.getvalue(), err.getvalue()

    def script_file(self, name: str, text: str) -> Path:
        p = self.root / name
        p.write_text(text, encoding="utf-8")
        return p

    def received(self, rec) -> str:
        return (Path(rec.dir) / "control" / "received.log").read_text(encoding="utf-8")

    def test_start_sends_the_content_and_not_the_path(self):
        core, rec = self.play()
        f = self.script_file("run.lua", "print one\nprint two\n")
        self.assertEqual(self.run_cli(core, "--script-start", str(f)), (0, "started run.lua\n", ""))
        got = self.received(rec)
        self.assertIn("script start run.lua\nprint one\nprint two", got)
        self.assertNotIn(str(self.root), got, "the message names no path")
        self.assertEqual(self.run_cli(core, "--script-log"), (0, "one\ntwo\n", ""))

    def test_start_values_go_after_the_name(self):
        core, rec = self.play()
        f = self.script_file("run.lua", "print one\n")
        code, out, _ = self.run_cli(core, "--script-start", str(f), "--script-arg", "point=3", "--script-arg", "seconds=12.5")
        self.assertEqual((code, out), (0, "started run.lua\n"))
        self.assertIn("script start run.lua point=3 seconds=12.5\nprint one", self.received(rec))
        for bad in (["--script-start", str(f), "--script-arg", "1x=2"], ["--script-start", str(f), "--script-arg", "k="],
                    ["--script-arg", "point=3", "--script-status"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.run_cli(core, *bad)

    def test_two_scripts_run_and_stop_takes_one_or_all(self):
        core, _ = self.play()
        a, b = self.script_file("a.lua", "print a"), self.script_file("b.lua", "print b")
        self.run_cli(core, "--script-start", str(a))
        self.assertEqual(self.run_cli(core, "--script-start", str(b)),
                         (0, "started b.lua\n", ""))
        self.assertEqual(self.run_cli(core, "--script-start", str(b)), (0, "started b.lua again\n", ""))
        self.assertEqual(self.run_cli(core, "--script-stop", str(a)), (0, "stopped a.lua\n", ""))
        self.assertEqual(self.run_cli(core, "--script-stop"), (0, "stopped b.lua\n", ""))

    def test_reload_reads_the_changed_file_and_needs_no_name_after_a_start(self):
        core, rec = self.play()
        f = self.script_file("run.lua", "print old")
        self.assertEqual(self.run_cli(core, "--script-reload"), (1, "", "no script was started by the launcher in this run: give a file\n"))
        self.run_cli(core, "--script-start", str(f))
        f.write_text("print new", encoding="utf-8")
        self.assertEqual(self.run_cli(core, "--script-reload"), (0, "reloaded run.lua\n", ""))
        self.assertIn("script reload run.lua\nprint new", self.received(rec))
        self.assertEqual(self.run_cli(core, "--script-log")[1], "old\nnew\n")
        # A file name after the option names another file.
        g = self.script_file("other.lua", "print x")
        code, out, err = self.run_cli(core, "--script-reload", str(g))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("the script is run.lua", err)

    def test_names_sends_the_name_file(self):
        core, rec = self.play()
        f = self.script_file("n.tsv", "my_a 0x1\nmy_b 0x2")
        self.assertEqual(self.run_cli(core, "--script-names", str(f)), (0, "2 names from n.tsv\n", ""))
        self.assertIn("script names n.tsv\nmy_a 0x1\nmy_b 0x2", self.received(rec))
        self.assertIn("script file not found", self.run_cli(core, "--script-names", str(self.root / "no.tsv"))[2])

    def test_stop_and_status(self):
        core, _ = self.play()
        self.assertEqual(self.run_cli(core, "--script-stop"), (0, "no script is running\n", ""))
        f = self.script_file("run.lua", "print one")
        self.run_cli(core, "--script-start", str(f))
        code, out, _ = self.run_cli(core, "--script-status")
        self.assertEqual(code, 0)
        self.assertIn("file=run.lua state=running threads=1", out)
        self.assertIn("mean_ms=", out)
        self.assertEqual(self.run_cli(core, "--script-stop"), (0, "stopped run.lua\n", ""))
        self.assertIn("state=stopped", self.run_cli(core, "--script-status")[1])

    def test_a_script_error_is_printed_with_file_and_line_and_exit_code_1(self):
        core, _ = self.play()
        f = self.script_file("bad.lua", "error('x')")
        self.assertEqual(self.run_cli(core, "--script-start", str(f)), (1, "", "bad.lua:1: boom\n"))
        self.assertIn("state=failed", self.run_cli(core, "--script-status")[1])

    def test_problems_of_the_file_are_named_before_anything_is_sent(self):
        core, rec = self.play()
        code, out, err = self.run_cli(core, "--script-start", str(self.root / "none.lua"))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("script file not found", err)
        bad = self.root / "bin.lua"
        bad.write_bytes(b"\xff\xfe")
        self.assertIn("not UTF-8", self.run_cli(core, "--script-start", str(bad))[2])
        self.assertIn("is empty", self.run_cli(core, "--script-start", str(self.script_file("e.lua", " \n")))[2])
        self.assertFalse((Path(rec.dir) / "control" / "received.log").exists(), "nothing reached the game")

    def test_a_bare_name_is_the_users_file_first_then_a_shipped_one(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        self.assertEqual(scripts.find_script("hello.lua"), paths.SHIPPED_SCRIPTS / "hello.lua")
        self.assertTrue((paths.SHIPPED_SCRIPTS / "hello.lua").is_file())
        self.script_file("hello.lua", "print mine")
        self.assertEqual(scripts.find_script("hello.lua"), Path("hello.lua"))
        self.assertEqual(scripts.find_script("./hello.lua"), Path("./hello.lua"))
        self.assertEqual(scripts.find_script("nothing.lua"), Path("nothing.lua"))

    def test_the_shipped_world_example_is_found_by_its_bare_name(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        found = scripts.find_script("noon_view.lua")
        self.assertEqual(found, paths.SHIPPED_SCRIPTS / "noon_view.lua")
        text = found.read_text()
        for word in ("world.time(12, 0, { freeze = true })", 'world.weather("clear")', "player.look(90, 0)",
                     "player.position()", "player.heading()", "Wait(10000)"):
            self.assertIn(word, text)

    def test_no_game_or_a_runner_without_scripts_is_named(self):
        core, _ = self.core()
        f = self.script_file("run.lua", "print one")
        self.assertEqual(self.run_cli(core, "--script-start", str(f)), (1, "", console.NOT_UP + "\n"))
        core, _ = self.play("FAKE_MODE=console FAKE_SCRIPTS=no")
        code, out, err = self.run_cli(core, "--script-status")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("built without the cargo feature `scripting`", err)

    def test_watch_reloads_after_a_change_and_prints_the_new_lines(self):
        core, rec = self.play()
        f = self.script_file("w.lua", "print first")
        out, err = io.StringIO(), io.StringIO()
        steps = []

        def sleep(_):
            steps.append(1)
            if len(steps) == 2:
                f.write_text("print second", encoding="utf-8")

        code = scripts.watch(core, str(f), out, err, interval=0, sleep=sleep, done=lambda: len(steps) >= 4)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue(), "started w.lua\nfirst\nw.lua changed: started w.lua again\nsecond\n")
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(self.received(rec).count("script start w.lua"), 2, "one start for one change")

    def test_watch_waits_until_the_file_is_complete(self):
        core, rec = self.play()
        f = self.script_file("w.lua", "print first")
        texts = ["print sec", "print second"]

        def sleep(_):
            if texts:
                f.write_text(texts.pop(0), encoding="utf-8")
            else:
                done.append(1)

        done = []
        out = io.StringIO()
        scripts.watch(core, str(f), out, out, interval=0, sleep=sleep, done=lambda: len(done) >= 2)
        self.assertEqual(out.getvalue(), "started w.lua\nfirst\nw.lua changed: started w.lua again\nsecond\n")

    def test_watch_starts_a_file_that_was_broken_at_first_while_another_script_runs(self):
        core, rec = self.play()
        self.run_cli(core, "--script-start", str(self.script_file("a.lua", "print a")))
        f = self.script_file("w.lua", "error('x')")
        out, err = io.StringIO(), io.StringIO()
        steps = []

        def sleep(_):
            steps.append(1)
            if len(steps) == 1:
                f.write_text("print fixed", encoding="utf-8")

        scripts.watch(core, str(f), out, err, interval=0, sleep=sleep, done=lambda: len(steps) >= 3)
        self.assertIn("w.lua changed: started w.lua\n", out.getvalue())
        self.assertIn("boom", err.getvalue())

    def test_watch_keeps_going_after_a_broken_edit_and_ends_when_the_game_ends(self):
        core, rec = self.play()
        f = self.script_file("w.lua", "print first")
        out, err = io.StringIO(), io.StringIO()
        steps = []

        def sleep(_):
            steps.append(1)
            if len(steps) == 1:
                f.write_text("error('x')", encoding="utf-8")
            if len(steps) == 3:
                f.write_text("print fixed", encoding="utf-8")
            if len(steps) == 5:
                core.runner.stop(rec, True)

        scripts.watch(core, str(f), out, err, interval=0, sleep=sleep)
        self.assertIn("w.lua:1: boom", err.getvalue())
        self.assertIn("fixed", out.getvalue())
        self.assertTrue(out.getvalue().endswith("the game ended: no more watching\n"), out.getvalue())

    def test_the_options_exclude_each_other(self):
        core, _ = self.core()
        with self.assertRaises(SystemExit):
            cli.main(["--script-stop", "--script-status"], core=core, out=io.StringIO(), err=io.StringIO())


if __name__ == "__main__":
    unittest.main()
