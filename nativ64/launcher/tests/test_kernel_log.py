"""The graphics driver's kernel messages: what is kept from the journal, the NVIDIA bug's signature,
the log ZIP's file and the Play page's note."""

import json
import os
import subprocess
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from helpers import TempHome

from nativ64_launcher import kernel_log, ziplogs
from nativ64_launcher.core import Core

BOOT = "82047538c8624ae393edc392e92f862b"
BUG_LINE = "NVRM: intermapRegisterDmaMapping: Failed to insert new mapping node for range 0x401000-0x402FFF!"


def entry(message, t=1_797_544_256_677_095, boot=BOOT):
    return json.dumps({"__REALTIME_TIMESTAMP": str(t), "_BOOT_ID": boot, "MESSAGE": message})


def journal(*messages):
    return "\n".join(entry(m) for m in messages) + "\n"


class Parse(unittest.TestCase):
    def test_graphics_driver_lines_and_hung_tasks_are_kept_other_lines_not(self):
        out = journal("usb 1-2: new high-speed USB device", BUG_LINE,
                      "amdgpu 0000:03:00.0: amdgpu: GPU reset begin!",
                      "INFO: task kwin_wayland:1234 blocked for more than 122 seconds.",
                      "EXT4-fs (nvme0n1p2): mounted filesystem")
        lines = kernel_log.parse(out)
        self.assertEqual(len(lines), 3, lines)
        self.assertTrue(lines[0].endswith(BUG_LINE))
        self.assertIn(f"boot {BOOT[:8]} ", lines[0])
        self.assertFalse(any("USB" in x or "EXT4" in x for x in lines))

    def test_a_message_the_journal_gives_as_bytes_is_decoded(self):
        raw = json.dumps({"__REALTIME_TIMESTAMP": "1", "_BOOT_ID": BOOT, "MESSAGE": list(b"NVRM: Xid \xff 79")})
        self.assertIn("NVRM: Xid", kernel_log.parse(raw)[0])

    def test_garbage_lines_are_skipped(self):
        self.assertEqual(kernel_log.parse("not json\n{\n"), [])


class Signature(unittest.TestCase):
    def test_the_failed_insert_and_the_unlink_in_a_trace_are_the_bug(self):
        self.assertTrue(kernel_log.driver_bug([f"x boot 1 {BUG_LINE}"]))
        self.assertTrue(kernel_log.driver_bug(["RIP: 0010:btreeUnlink+0x167/0x570 [nvidia] intermapDelDmaMapping+0x83"]))

    def test_other_driver_lines_are_not(self):
        self.assertFalse(kernel_log.driver_bug(["NVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus."]))
        self.assertFalse(kernel_log.driver_bug([]))


class Read(unittest.TestCase):
    def fake(self, stdout="", stderr="", code=0, error=None):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            if error:
                raise error
            return subprocess.CompletedProcess(cmd, code, stdout, stderr)
        return run, calls

    def test_the_window_goes_to_journalctl_and_only_kernel_messages_are_asked(self):
        run, calls = self.fake(journal(BUG_LINE))
        got = kernel_log.read(1000.4, 2000.9, run=run)
        self.assertEqual(len(got.lines), 1)
        self.assertEqual(got.problem, "")
        cmd = calls[0]
        self.assertEqual(cmd[:2], ["journalctl", "_TRANSPORT=kernel"])
        self.assertIn("@1000", cmd)
        self.assertIn("@2000", cmd)
        # No host name: only the message and the boot are asked for.
        self.assertIn("--output-fields=MESSAGE,_BOOT_ID", cmd)

    def test_no_permission_says_how_to_get_it(self):
        run, _ = self.fake(stderr="No journal files were opened due to insufficient permissions.", code=1)
        got = kernel_log.read(0, 1, run=run)
        self.assertEqual(got.lines, [])
        self.assertIn("systemd-journal or adm group", got.problem)

    def test_no_journalctl_or_no_answer_is_said(self):
        run, _ = self.fake(error=FileNotFoundError("journalctl"))
        self.assertIn("no systemd journal", kernel_log.read(0, 1, run=run).problem)
        run, _ = self.fake(error=subprocess.TimeoutExpired("journalctl", 15))
        self.assertIn("did not answer", kernel_log.read(0, 1, run=run).problem)


class RunWindow(TempHome):
    def make_run(self, start=1_000_000.0, end=1_003_600.0):
        d = self.paths.runs / "nativ64-run-KKKKKK"
        d.mkdir(parents=True)
        (d / "run.env").write_text("NATIV64_D3D12=vkx\n")
        (d / "title.log").write_text(f"start {self.home}/game\nexit 0\n")
        os.utime(d / "run.env", (start, start))
        os.utime(d / "title.log", (end, end))
        return d

    def test_from_the_runs_start_to_a_while_after_its_log_stopped(self):
        d = self.make_run()
        self.assertEqual(kernel_log.window(d), (1_000_000.0 - kernel_log.BEFORE_S, 1_003_600.0 + kernel_log.AFTER_S))

    def test_the_zip_carries_the_lines_masked_and_names_the_bug(self):
        self.make_run()
        lines = [f"2026-12-17 21:00:00 boot 82047538 {BUG_LINE}",
                 f"2026-12-17 21:00:01 boot 82047538 nvidia-modeset: loaded from {self.home}/.local/lib"]
        with patch.object(kernel_log, "read", lambda since, until, run=None: kernel_log.Lines(lines)):
            dest, put = ziplogs.write(self.paths)
        self.assertIn(ziplogs.KERNEL_NAME, [n for n, _ in put])
        with zipfile.ZipFile(dest) as z:
            text = z.read(ziplogs.KERNEL_NAME).decode()
        self.assertIn("Found: the NVIDIA driver's \"Failed to insert new mapping node\" bug", text)
        self.assertIn(BUG_LINE, text)
        self.assertIn("2 lines.", text)
        self.assertNotIn(str(self.home), text)
        self.assertIn("~/.local/lib", text)

    def test_an_unreadable_journal_is_said_in_the_file_and_the_zip_still_comes(self):
        self.make_run()
        problem = "The journal could not be read in full: other boots' kernel messages need the systemd-journal or adm group on this system."
        with patch.object(kernel_log, "read", lambda since, until, run=None: kernel_log.Lines([], problem)):
            dest, _ = ziplogs.write(self.paths)
        with zipfile.ZipFile(dest) as z:
            text = z.read(ziplogs.KERNEL_NAME).decode()
            self.assertIn("nativ64-run-KKKKKK/title.log", z.namelist())
        self.assertIn(problem, text)
        self.assertIn("No graphics driver lines in this time.", text)

    def test_the_play_note_shows_after_a_run_with_the_bug_and_reads_the_journal_once(self):
        d = self.make_run()
        calls = []

        def read(since, until, run=None):
            calls.append((since, until))
            return kernel_log.Lines([f"x boot 1 {BUG_LINE}"])
        core = Core(self.paths)
        with patch.object(kernel_log, "read", read):
            self.assertEqual(core.driver_bug_note(), kernel_log.FREEZE_NOTE)
            self.assertEqual(core.driver_bug_note(), kernel_log.FREEZE_NOTE)
            self.assertEqual(len(calls), 1)
            # A new run: read again, and no note when its lines are clean.
            later = d.parent / "nativ64-run-LLLLLL"
            later.mkdir()
            (later / "title.log").write_text("exit 0\n")
            os.utime(later / "title.log", (2_000_000, 2_000_000))
        with patch.object(kernel_log, "read", lambda since, until, run=None: kernel_log.Lines(["x NVRM: loaded"])):
            self.assertEqual(core.driver_bug_note(), "")

    def test_no_run_no_note(self):
        self.assertEqual(Core(self.paths).driver_bug_note(), "")


if __name__ == "__main__":
    unittest.main()
