"""The Lua console: --play --script-console and --lua against the stand-in game (helpers.FAKE in
console mode answers the control folder as nativ64-run does). Nothing here starts the title."""

import io
import tempfile
import threading
import time
import unittest
from pathlib import Path

from helpers import TempHome

from nativ64_launcher import cli, console


class SendCommand(unittest.TestCase):
    def test_an_answer_of_several_lines_comes_back_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl = Path(tmp) / "ctl"
            ctl.mkdir()

            def serve():
                end = time.monotonic() + 5
                while time.monotonic() < end:
                    for req in ctl.glob("*.req"):
                        text = req.read_text(encoding="utf-8").strip()
                        req.unlink()
                        (ctl / f"{req.stem}.tmp").write_text(f"ok a\nb\n{text[4:]}\n", encoding="utf-8")
                        (ctl / f"{req.stem}.tmp").rename(ctl / f"{req.stem}.done")
                        return
                    time.sleep(0.01)

            threading.Thread(target=serve, daemon=True).start()
            self.assertEqual(console.send_command(ctl, "x", "lua return 'café'", 5),
                             (True, "a\nb\nreturn 'café'"))

    def test_an_old_runner_takes_the_command_as_a_picture_and_no_file_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl, shots = Path(tmp) / "ctl", Path(tmp) / "shots"
            ctl.mkdir()
            shots.mkdir()

            def serve():  # a runner before the commands: every request is a screenshot
                end = time.monotonic() + 5
                while time.monotonic() < end:
                    for req in ctl.glob("*.req"):
                        req.unlink()
                        (shots / f"{req.stem}.png").write_bytes(b"png")
                        (ctl / f"{req.stem}.done").write_text("0 12.5\n", encoding="ascii")
                        return
                    time.sleep(0.01)

            threading.Thread(target=serve, daemon=True).start()
            self.assertEqual(console.send_command(ctl, "cmd-0001", "check", 5), (False, console.TOO_OLD))
            self.assertEqual((list(ctl.iterdir()), list(shots.iterdir())), ([], []))


class Console(TempHome):
    def play(self, extra: str = "FAKE_MODE=console", script_console: bool = True):
        core, _ = self.core()
        core.display_size = (1280, 720)
        core.store.set_many({}, extra=extra)
        args = ["--play", "--script-console"] if script_console else ["--play"]
        self.assertEqual(cli.main(args, core=core, out=io.StringIO(), err=io.StringIO()), 0)
        rec = core.current_run()
        self.assertIsNotNone(rec)
        self.addCleanup(core.runner.stop, rec, True)
        return core, rec

    def lua(self, core, line: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(["--lua", line], core=core, out=out, err=err)
        return code, out.getvalue(), err.getvalue()

    def test_a_line_goes_to_the_running_game_and_its_answer_is_printed(self):
        core, rec = self.play()
        env = (Path(rec.dir) / "run.env").read_text(encoding="utf-8")
        self.assertIn(f"NATIV64_BENCH_DIR={rec.dir}/control\n", env)
        self.assertIn("NATIV64_CHEATS=1\n", env)
        self.assertEqual(self.lua(core, "return 1 + 2"), (0, "printed\nreturn 1 + 2\n", ""))
        self.assertEqual(self.lua(core, "error()"), (1, "", "lua:1: boom\n"))
        self.assertEqual(list((Path(rec.dir) / "control" / "ctl").glob("*.done")), [], "no answer files are left")

    def test_a_runner_without_scripts_is_named(self):
        core, _ = self.play("FAKE_MODE=console FAKE_SCRIPTS=no")
        code, out, err = self.lua(core, "return 1")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("built without the cargo feature `scripting`", err)

    def test_no_game_or_a_run_without_a_control_folder_is_named(self):
        core, _ = self.core()
        self.assertEqual(self.lua(core, "return 1"), (1, "", console.NOT_UP + "\n"))
        core, _ = self.play("FAKE_MODE=hold", script_console=False)
        self.assertEqual(self.lua(core, "return 1"), (1, "", console.NO_FOLDER + "\n"))

    def test_the_console_needs_play(self):
        core, _ = self.core()
        with self.assertRaises(SystemExit):
            cli.main(["--script-console"], core=core, out=io.StringIO(), err=io.StringIO())


if __name__ == "__main__":
    unittest.main()
