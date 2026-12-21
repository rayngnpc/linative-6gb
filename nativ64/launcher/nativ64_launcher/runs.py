"""Starting, following and stopping a play run.

A run is started detached (its own session), so it outlives the launcher: a bash
wrapper runs the run command with its output in <run dir>/title.log and appends
`exit N` when it ends. The launcher remembers the wrapper (pid and start time) in
current-run.json and stops only the title processes of that run.
"""

from __future__ import annotations

import json
import os
import random
import signal
import string
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from . import procs
from .compose import INPUT_VARS, Composed, make_driver_cache
from .paths import Paths, play_saves
from . import save_fs

# $1: the log; the rest: the command. The exit line is what history reads.
WRAPPER = '"${@:2}" > "$1" 2>&1; echo "exit $?" >> "$1"'
HANGWATCH = Path(__file__).with_name("hangwatch.py")
# The process (with its children) the title lets attach a debugger while the hang watcher is on.
HANG_TRACER = "NATIV64_HANG_TRACER"


class RunError(Exception):
    pass


@dataclass
class RunRecord:
    dir: str
    wrapper_pid: int
    wrapper_start: int
    started: float
    name: str = procs.TITLE

    @property
    def log(self) -> Path:
        return Path(self.dir) / "title.log"


def new_run_dir(state: Path) -> Path:
    """nativ64-run-XXXXXX, as `mktemp -d` makes it."""
    state.mkdir(parents=True, exist_ok=True)
    letters = string.ascii_letters + string.digits
    for _ in range(100):
        d = state / ("nativ64-run-" + "".join(random.choice(letters) for _ in range(6)))
        try:
            d.mkdir(mode=0o700)
            return d
        except FileExistsError:
            continue
    raise RunError("could not make a run folder")


def write_run_env(path: Path, composed: Composed, diffs: list[str], started: float) -> None:
    lines = [
        "# nativ64-launcher run",
        "# started " + time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
    ]
    lines += [f"# differs: {d}" for d in diffs] or ["# differs: (nothing)"]
    lines += [f"# hang watcher: {'on' if composed.hang_watch else 'off'}"]
    lines += [f"# {h}" for h in composed.header]
    lines += composed.lines()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class Runner:
    def __init__(self, paths: Paths, *, command: list[str] | None = None,
                 check_command: list[str] | None = None, process_name: str = procs.TITLE,
                 watch_args: list[str] | None = None):
        self.paths = paths
        # The public tree's run script when run.sh names it, else the game folder's.
        self.command = command or ([str(paths.run_native)] if os.environ.get("NATIV64_RUN_TITLE")
                                   else ["./run-native.sh"])
        self.check_command = check_command or [str(paths.run_native), "--check"]
        self.name = process_name
        self.watch_args = watch_args or []
        self._children: list[subprocess.Popen] = []

    @property
    def current_file(self) -> Path:
        return self.paths.own_state / "current-run.json"

    # Finding runs

    def title_up(self) -> list[procs.Proc]:
        return procs.titles(self.name)

    def current(self) -> RunRecord | None:
        try:
            data = json.loads(self.current_file.read_text(encoding="utf-8"))
            return RunRecord(**data)
        except (FileNotFoundError, ValueError, TypeError):
            return None

    def titles_of(self, rec: RunRecord) -> list[procs.Proc]:
        return procs.descendants_named(rec.wrapper_pid, rec.wrapper_start, rec.name)

    def running(self, rec: RunRecord | None) -> bool:
        self.reap()
        if rec is None:
            return False
        return procs.alive(rec.wrapper_pid, rec.wrapper_start) or bool(self.titles_of(rec))

    def reap(self) -> None:
        self._children = [p for p in self._children if p.poll() is None]

    # Starting

    def start(self, make: Callable[[str], Composed], diffs: Callable[[Composed], list[str]],
              base_env: dict | None = None, keep_input: tuple[str, ...] = ()) -> RunRecord:
        """`keep_input`: input variables of INPUT_VARS this run keeps (the benchmark's scripted
        input); every other run takes manual input only."""
        up = self.title_up()
        if up:
            raise RunError(f"a {self.name} is already up (pid {up[0].pid}); not starting another")
        rec = self.current()
        if self.running(rec):
            raise RunError(f"the last run is still up: {rec.dir}")
        probe = make("<run dir>")
        if probe.errors:
            raise RunError("; ".join(probe.errors))

        if self.paths.folders.get("runs") and not self.paths.runs.is_dir():
            raise RunError(f"The run logs folder {self.paths.runs} is missing. Connect its drive, "
                           "or choose another folder in Maintenance > Folders.")
        d = new_run_dir(self.paths.runs)
        base = os.environ if base_env is None else base_env
        composed = make(str(d)).for_base(base)
        log = d / "title.log"
        started = time.time()
        write_run_env(d / "run.env", composed, diffs(composed), started)
        env = composed.environ(base)
        for k in INPUT_VARS:
            if k not in keep_input:
                env.pop(k, None)
        env.pop(HANG_TRACER, None)
        if composed.hang_watch:
            # The watcher's debugger is no ancestor of the title: under Yama's ptrace_scope=1 the title has to
            # name the launcher, whose children the watcher and its gdb are (issue 51).
            env[HANG_TRACER] = str(os.getpid())

        make_driver_cache(env)
        try:
            with save_fs.locked(play_saves(env, self.paths.game), create=True) as lock:
                wrapper = subprocess.Popen(
                    ["bash", "-c", WRAPPER, "nativ64-play", str(log), *self.command],
                    cwd=self.paths.game, env=env, start_new_session=True, close_fds=True, pass_fds=(lock,),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (ValueError, OSError) as e:
            raise RunError(f'Cannot start Play: {e}') from e
        self._children.append(wrapper)
        info = procs.read(wrapper.pid)
        rec = RunRecord(str(d), wrapper.pid, info.start if info else 0, started, self.name)
        self.paths.own_state.mkdir(parents=True, exist_ok=True)
        self.current_file.write_text(json.dumps(asdict(rec)) + "\n", encoding="utf-8")

        if composed.hang_watch:
            with open(d / "watch.log", "wb") as out:
                self._children.append(subprocess.Popen(
                    [sys.executable, "-I", str(HANGWATCH), "--dir", str(d), "--pid", str(rec.wrapper_pid),
                     "--start", str(rec.wrapper_start), "--name", self.name, *self.watch_args],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    start_new_session=True, close_fds=True))
        return rec

    # Stopping

    def stop(self, rec: RunRecord, kill: bool = False) -> list[int]:
        """SIGTERM (or SIGKILL) to the title processes of this run only."""
        sig = signal.SIGKILL if kill else signal.SIGTERM
        sent = []
        for p in self.titles_of(rec):
            try:
                os.kill(p.pid, sig)
                sent.append(p.pid)
            except ProcessLookupError:
                pass
        return sent

    # The windowless import check

    def check_env(self, runner_env: dict[str, str], base_env: dict | None = None) -> dict:
        """Run the import check without a display or scripted input."""
        env = dict(os.environ if base_env is None else base_env)
        for k in (*INPUT_VARS, "WAYLAND_DISPLAY", "DISPLAY", "NATIV64_D3D12", "NATIV64_GPU"):
            env.pop(k, None)
        env.update(runner_env)
        return env

    def check(self, runner_env: dict[str, str], base_env: dict | None = None, timeout: float = 600) -> tuple[int, str]:
        try:
            r = subprocess.run(self.check_command, cwd=self.paths.game, env=self.check_env(runner_env, base_env),
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=timeout)
        except subprocess.TimeoutExpired as e:
            out = e.output.decode("utf-8", "replace") if e.output else ""
            return -1, out + f"\n(check stopped after {timeout:.0f} s)"
        except OSError as e:
            return -1, str(e)
        return r.returncode, r.stdout.decode("utf-8", "replace")
