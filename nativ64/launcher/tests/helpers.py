"""Temporary homes and a fake run command for the tests. Nothing here starts the title."""

from __future__ import annotations

import os
import random
import string
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nativ64_launcher import paths as paths_mod  # noqa: E402
from nativ64_launcher.core import Core  # noqa: E402
from nativ64_launcher.prepare import Preparer  # noqa: E402
from nativ64_launcher.runs import Runner  # noqa: E402

# Auto's cached textures rule reads this machine's cores: tests see a 16-core machine (Auto off) unless they set
# their own, so the composed environment does not depend on the computer that runs them.
Core.cpu_cores = staticmethod(lambda: 16)

# The fake title: writes log lines in the title's format, then exits or waits for SIGTERM.
# FAKE_MODE: exit (default) | hold | hang (stops writing after 'decoration bake') | console (answers the
# control folder's `lua` commands as nativ64-run does; FAKE_SCRIPTS=no: as a runner without the feature).
FAKE = r'''#!{python}
import os, signal, sys, time
mode = os.environ.get("FAKE_MODE", "exit")
print("2026-01-01T10:00:00.000001Z  INFO nativ64: fake start", flush=True)
for v in ("FAKE_SHOW", ):
    if os.environ.get(v):
        print("env " + os.environ[v] + "=" + os.environ.get(os.environ[v], "<unset>"), flush=True)
for i in range(3):
    print(f"2026-01-01T10:00:0{{i+1}}.000001Z  INFO larp_gpu::host: 30.0 fps, 33.3 ms/frame (x), 12 draws/frame, y", flush=True)
if mode == "hang":
    print("2026-01-01T10:00:05.000001Z  INFO larp_gpu: decoration bake 1", flush=True)
    while True:
        time.sleep(0.05)
if mode == "console":
    ctl = os.path.join(os.environ["NATIV64_BENCH_DIR"], "ctl")
    os.makedirs(ctl, exist_ok=True)
    state = dict()
    lines = []
    while True:
        for name in sorted(os.listdir(ctl)):
            if not name.endswith(".req"):
                continue
            req = os.path.join(ctl, name)
            with open(req, encoding="utf-8") as f:
                text = f.read().strip()
            os.unlink(req)
            if not text.startswith(("lua ", "script ")):
                said = 'refused unknown command "' + text.split()[0] + '"'
            elif os.environ.get("FAKE_SCRIPTS") == "no":
                said = "refused this build has no scripts: nativ64-run was built without the cargo feature `scripting`"
            elif text.startswith("script "):
                # Records the message, then answers as the title's script verbs do.
                with open(os.path.join(ctl, "..", "received.log"), "a", encoding="utf-8") as f:
                    f.write(text + "\n---\n")
                head, _, body = text.partition("\n")
                words = head.split()
                verb = words[1]
                if verb in ("start", "reload"):
                    name = words[2]
                    if verb == "reload" and name not in state:
                        said = "refused the script is " + list(state)[-1] if state else "refused no script was started: use start"
                    elif "error(" in body:
                        if "running" not in state.values():
                            state[name] = "failed"
                        said = "refused " + name + ":1: boom"
                    else:
                        again = " again" if state.pop(name, "") == "running" else ""
                        state[name] = "running"
                        for line in body.splitlines():
                            if line.startswith("print "):
                                lines.append(line[6:])
                        said = "ok reloaded " + name if verb == "reload" else "ok started " + name + again
                elif verb == "names":
                    said = "ok " + str(len(body.split("\n"))) + " names from " + words[2]
                elif verb == "stop":
                    ended = [n for n in state if state[n] == "running" and words[2:] in ([], [n])]
                    state.update((n, "stopped") for n in ended)
                    said = "ok stopped " + ", ".join(ended) if ended else "ok no script is running"
                elif verb == "status":
                    name = list(state)[-1] if state else "none"
                    said = "ok file=" + name + " state=" + state.get(name, "stopped") + " threads=1 ticks=3 mean_ms=0.020 max_ms=0.100"
                elif verb == "log":
                    after = int(words[2]) if len(words) > 2 else 0
                    said = "ok " + "\n".join(str(i + 1) + " " + t for i, t in enumerate(lines) if i + 1 > after)
                else:
                    said = "refused script: unknown verb"
            elif text == "lua error()":
                said = "refused lua:1: boom"
            else:
                said = "ok printed\n" + text[4:]
            with open(req[:-4] + ".tmp", "w", encoding="utf-8") as f:
                f.write(said + "\n")
            os.rename(req[:-4] + ".tmp", req[:-4] + ".done")
        time.sleep(0.02)
for i in range(4):
    print(f"2026-01-01T10:01:0{{i}}.000001Z  INFO larp_gpu::host: {{9.0 + i}} fps, 100.0 ms/frame (x), 4000 draws/frame, y", flush=True)
print("nativ64: XGameSave saved SARC0001 (2 blobs, 100 bytes, 100 new)", flush=True)
if mode == "hold":
    n = 0
    while True:
        n += 1
        print(f"2026-01-01T10:02:00.000001Z  INFO larp_gpu::host: 12.5 fps, 80.0 ms/frame (x), 3000 draws/frame, n {{n}}", flush=True)
        time.sleep(0.05)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
'''


# A runner that answers `--check --engines` as one with vkx does.
VKX_RUNNER = '#!/bin/sh\n[ "$*" = "--check --engines" ] && echo "engines: vkx"\nexit 0\n'


def fake_name() -> str:
    return "fkn64-" + "".join(random.choice(string.ascii_lowercase) for _ in range(6))


class TempHome(unittest.TestCase):
    """Each test gets its own HOME and XDG folders under a temporary directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="n64l-")
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.env = {"HOME": str(self.home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        self.paths = paths_mod.load(self.env, drm=self.root / "drm", pci_ids=self.root / "pci.ids")
        self.started: list[int] = []
        self.runners: list[Runner] = []
        # vkx's pipeline store follows XDG_CACHE_HOME: never the computer's own store, whatever a test does.
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")}))
        # The computer's own kernel journal never reaches a test: no kernel lines unless a test says so.
        from nativ64_launcher import kernel_log
        self.enterContext(patch.object(kernel_log, "read", lambda since, until, run=None: kernel_log.Lines([])))

    def tearDown(self):
        # Children of this test only: fake runs and their watchers.
        for r in self.runners:
            for p in r._children:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, 9)
                    except (ProcessLookupError, PermissionError):
                        p.kill()
                p.wait()
        # The window's workers (run logs read in the background) may still write into this test's
        # folders: let them finish before the folders go.
        for t in threading.enumerate():
            if t.name == "launcher-worker" and t is not threading.current_thread():
                t.join(timeout=10)
        self._tmp.cleanup()

    def with_xdg(self):
        """Separate XDG_* folders instead of the HOME defaults."""
        self.env.update({"XDG_STATE_HOME": str(self.root / "state"), "XDG_DATA_HOME": str(self.root / "data"),
                         "XDG_CONFIG_HOME": str(self.root / "config")})
        self.enterContext(patch.dict(os.environ, self.env))
        self.paths = paths_mod.load(self.env, drm=self.root / "drm", pci_ids=self.root / "pci.ids")

    def fake_game(self, installed: bool = False) -> Path:
        game = self.root / "game"
        game.mkdir(exist_ok=True)
        if installed:
            # What the launcher checks before Play: a config that names a readable executable.
            (game / "MicrosoftGame.config").write_text(
                '<Game><ExecutableList><Executable Name="game.exe"/></ExecutableList></Game>')
            (game / "game.exe").write_bytes(b"MZ")
        self.paths.game = game
        return game

    def fake_repo(self) -> Path:
        """A launcher checkout of its own, so no real binary is found."""
        repo = self.root / "checkout" / "nativ64"
        self.paths.repo = repo
        return repo

    def fake_runner(self, text: str = VKX_RUNNER) -> Path:
        """A runner in the fake checkout that says it has vkx. Runs start a fake title instead, so the
        script itself runs only when a test or the launcher asks it something."""
        self.fake_repo()
        path = self.paths.runner_binary
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
        return path

    def fake_command(self, name: str | None = None) -> tuple[list[str], str]:
        name = name or fake_name()
        p = self.root / name
        p.write_text(FAKE.format(python=sys.executable), encoding="utf-8")
        p.chmod(0o755)
        return [str(p)], name

    def core(self, mode_env: dict | None = None, **runner_kw) -> tuple[Core, str]:
        """A Core with a fake game and runner."""
        self.fake_game()
        self.fake_runner()
        command, name = self.fake_command()
        runner = Runner(self.paths, command=command, process_name=name,
                        **runner_kw)
        self.runners.append(runner)
        # (A prepare of a name of its own: a real prepare on this computer is not the test's.)
        core = Core(self.paths, runner=runner, preparer=Preparer(self.paths, process_name="fkp-" + name[6:]))
        return core, name


def close_window(window) -> None:
    """Destroy the window and its polling timers before the fixture removes its files."""
    from PySide6.QtCore import QCoreApplication, QEvent
    window.close()
    window.deleteLater()
    # These tests pump events without exec(), so deferred deletes need explicit delivery.
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def wait_for(pred, timeout: float = 10.0, step: float = 0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(step)
    return pred()
