"""`--zip-logs`: what goes in a run's zip, masked, and what never does."""

import io
import os
import zipfile

from helpers import TempHome

from nativ64_launcher import cli, ziplogs
from nativ64_launcher.core import Core


class ZipLogs(TempHome):
    def make_run(self, name: str, mtime: float) -> "Path":  # noqa: F821
        d = self.paths.state / name
        (d / "frames").mkdir(parents=True)
        (d / "title.log").write_bytes(f"start {self.home}/game\n\xff\xfe raw\nexit 0\n".encode("latin-1"))
        (d / "run.env").write_text(f"NATIV64_VKX_DLSS_PATH={self.home}/.local/state/x\n")
        (d / "stacks-1.txt").write_text("stacks\n")
        (d / "frames" / "0001.png").write_bytes(b"\x89PNG")
        (d / "picture.png").write_bytes(b"\x89PNG")
        os.utime(d / "title.log", (mtime, mtime))
        return d

    def test_the_newest_runs_text_files_and_the_settings_masked_without_saves(self):
        older = self.make_run("nativ64-run-AAAAAA", 1_000_000)
        newest = self.make_run("nativ64-run-BBBBBB", 2_000_000)
        # a save, and a link to it in the run folder: neither goes in
        self.paths.saves.mkdir(parents=True)
        (self.paths.saves / "SARC0001.log").write_text("a save\n")
        (newest / "linked.log").symlink_to(self.paths.saves / "SARC0001.log")
        Core(self.paths).store.set("NATIV64_VKX_DSP_GAIN", "1")
        out = io.StringIO()
        code = cli.main(["--zip-logs"], core=Core(self.paths), out=out)
        self.assertEqual(code, 0, out.getvalue())
        dest = self.paths.state / "nativ64-run-BBBBBB-logs.zip"
        with zipfile.ZipFile(dest) as z:
            names = z.namelist()
            self.assertEqual(names, ["nativ64-run-BBBBBB/run.env", "nativ64-run-BBBBBB/stacks-1.txt",
                                     "nativ64-run-BBBBBB/title.log", "settings/settings.json",
                                     "kernel/gpu-driver.log"])
            self.assertIn(b"No graphics driver lines in this time.", z.read("kernel/gpu-driver.log"))
            log = z.read("nativ64-run-BBBBBB/title.log")
            self.assertEqual(log, b"start ~/game\n\xff\xfe raw\nexit 0\n")
            self.assertNotIn(str(self.home).encode(), z.read("nativ64-run-BBBBBB/run.env"))
        text = out.getvalue()
        for name in names:
            self.assertIn(f"in the zip: {name} (", text)
        self.assertIn("no saves", text)
        self.assertNotIn(str(self.home), text)
        # a run named: that one
        dest, put = ziplogs.write(self.paths, older.name)
        self.assertEqual(dest.name, "nativ64-run-AAAAAA-logs.zip")
        self.assertIn(("nativ64-run-AAAAAA/stacks-1.txt", 7), put)

    def test_no_run_is_said(self):
        out = io.StringIO()
        self.assertEqual(cli.main(["--zip-logs"], core=Core(self.paths), out=out), 1)
        self.assertIn("no zip: no run folder", out.getvalue())
        out = io.StringIO()
        self.assertEqual(cli.main(["--zip-logs", "nativ64-run-nothere"], core=Core(self.paths), out=out), 1)
        self.assertIn("not a run folder", out.getvalue())
