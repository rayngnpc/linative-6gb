"""Prepare: `nativ64-run --prepare` with the environment of the next run.

It fills vkx's pipeline store with the game's shipped shader stages, so the game loads without
compiling them, and writes prepare-stamp.txt beside the store (base=vkx). The stamp names the
runner's shader translator and the card: another translator or another card means prepare again.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import procs
from .compose import INPUT_VARS, RUN_NATIVE_GPU, Composed, make_driver_cache
from .paths import Paths
from .runs import WRAPPER


# Exit codes of the program.
DONE, FAILED, STOPPED, REFUSED, USAGE = 0, 3, 4, 5, 64
EXIT_WORDS = {DONE: "done", FAILED: "failed", STOPPED: "stopped", REFUSED: "refused", USAGE: "wrong use"}

PROGRESS = re.compile(r"^prepare: (shaders|pipelines) (\d+)/(\d+) (.*)$")
STEP = re.compile(r"^prepare: step (shaders|pipelines) (.*)$")
END = re.compile(r"^prepare: end (done|stopped|failed) (.*)$")
EXIT = re.compile(r"^exit (-?\d+)$")
# Driver info and fixme lines in the log (errors and warnings are kept in the window's box).
# vkx's sentence when the graphics driver lacks an extension it needs (vkx host/gfx/driver_advice.h).
DRIVER_PREFIX = "vkx: the graphics driver cannot run vkx: "
NOISE = re.compile(r"^[0-9a-f]+:(info|fixme):")


def words(text: str) -> dict[str, str]:
    """The key=value words of a line (a `why=` takes the rest of the line)."""
    out: dict[str, str] = {}
    head, sep, why = text.partition(" why=")
    for w in head.split():
        k, eq, v = w.partition("=")
        if eq:
            out[k] = v
    if sep:
        out["why"] = why
    return out


SKIP_HINT = ("Shaders without a translation are ones vkx does not translate yet. "
             "The Prepare log names any shader that failed.")


def has_shader_failures(counts: dict[str, str], prefix: str = "pipelines_") -> bool:
    try:
        return int(counts.get(prefix + "failed", "0")) > 0
    except ValueError:
        return False


def stamp_outcome(stamp: dict[str, str]) -> str:
    """What the last prepare did, for the Prepare page's line."""
    g = lambda k: stamp.get(k, "0")  # noqa: E731
    return (f"{g('pipelines_made')} shaders built, {g('pipelines_failed')} failed, "
            f"{g('pipelines_refused')} without a translation, {stamp.get('seconds', '?')} s")


@dataclass
class Progress:
    """What the lines read so far say."""
    step: str = ""  # shaders | pipelines
    done: int = 0
    total: int = 0
    counts: dict[str, str] = field(default_factory=dict)
    end: str | None = None  # done | stopped | failed
    summary: dict[str, str] = field(default_factory=dict)
    exit: int | None = None
    refused: str | None = None
    driver: str | None = None  # why the driver cannot run vkx, from vkx's own line
    failures: int = 0

    def feed(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if m := PROGRESS.match(line):
            self.step, self.done, self.total = m[1], int(m[2]), int(m[3])
            self.counts = words(m[4])
        elif m := STEP.match(line):
            self.step, self.done, self.counts = m[1], 0, {}
            w = words(m[2])
            self.total = int(w.get("todo", w.get("total", "0")) or 0)
        elif m := END.match(line):
            self.end, self.summary = m[1], words(m[2])
        elif line.startswith(DRIVER_PREFIX):
            self.driver = line.removeprefix(DRIVER_PREFIX)
        elif line.startswith("prepare: refused "):
            self.refused = line.removeprefix("prepare: refused ")
        elif line.startswith("prepare: failed "):
            self.failures += 1
        elif m := EXIT.match(line):
            self.exit = int(m[1])

    def fraction(self) -> float:
        return self.done / self.total if self.total else (1.0 if self.end else 0.0)

    def status(self) -> str:
        """One line for the window and the terminal."""
        if self.refused and self.driver:
            return f"Not started: the graphics driver can't run vkx. {self.driver}"
        if self.refused:
            return f"Not started: {self.refused}"
        if self.end:
            return summary_text(self.end, self.summary)
        if not self.step:
            return "Starting…"
        c = self.counts
        return f"Shaders: {self.done} of {self.total} ({c.get('made', '0')} built, {c.get('failed', '0')} failed)"


def summary_text(end: str, s: dict[str, str]) -> str:
    g = lambda k: s.get(k, "0")  # noqa: E731
    text = (f"Prepare {end} in {g('seconds')} s. Shaders: {g('pipelines_made')} built, "
            f"{g('pipelines_failed')} failed, {g('pipelines_refused')} without a translation.")
    return text + (f" ({s['why']})" if s.get("why") else "")


def read_progress(log: Path) -> Progress:
    p = Progress()
    try:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            p.feed(line)
    except FileNotFoundError:
        pass
    return p


# The stamp


def read_stamp(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


STORE_MAGIC = b"VKX6PBN1"


def store_cards(folder: Path) -> set[tuple[int, int]]:
    """The cards (PCI vendor, device) that have a pipeline store in `folder` holding at least one record: the
    active one and those vkx set aside for another card (pipelines.bin.idx.<suffix>, swapped back in when that
    card starts). The header is vkx's StoreHeader: magic, format, vendor, device."""
    found = set()
    try:
        names = [p for p in folder.iterdir() if p.name == "pipelines.bin.idx" or p.name.startswith("pipelines.bin.idx.")]
    except OSError:
        return found
    for path in names:
        try:
            with path.open("rb") as f:
                head = f.read(64)
            if len(head) == 64 and head[:8] == STORE_MAGIC and path.stat().st_size >= 64 + 48:
                found.add((int.from_bytes(head[12:16], "little"), int.from_bytes(head[16:20], "little")))
        except OSError:
            continue
    return found


def vkx_store_present(folder: Path, stamp: dict[str, str]) -> bool:
    """The active store may grow after Prepare. A missing or truncated file invalidates its stamp."""
    if stamp.get("end") != "done" or stamp.get("partial") == "1":
        return False
    try:
        def size(name: str) -> int:
            path = folder / name
            return path.stat().st_size if path.is_file() else 0

        kind = stamp.get("store")
        if not kind:  # Previous runners didn't name the backend.
            kind = "binary" if any((folder / f"pipelines.bin.{suffix}").exists() for suffix in ("idx", "dat")) else "driver"
        if kind == "driver":
            return size("vk_pipeline_cache.bin") > 32
        if kind == "binary":
            index = size("pipelines.bin.idx")
            if (index < max(112, int(stamp.get("index_bytes", 0))) or (index - 64) % 48
                    or size("pipelines.bin.dat") < max(65, int(stamp.get("data_bytes", 0)))):
                return False
            # The first 64 bytes identify a matched pair. Switching providers can
            # replace both files with larger files from a different shader store.
            if expected := stamp.get("store_header"):
                for name in ("pipelines.bin.idx", "pipelines.bin.dat"):
                    with (folder / name).open("rb") as f:
                        if f.read(64).hex() != expected:
                            return False
            return True
    except (OSError, ValueError):
        return False
    return False


def other_card(stamp: dict[str, str], card: str | None) -> bool:
    """Whether the stamp was made for another card than `card` (the run's NATIV64_GPU): its
    `host=` does not hold that name. A stamp without `host=` cannot tell: False."""
    if not card or "host" not in stamp or card in stamp["host"]:
        return False
    # Some stamps carry pci.ids' combined model string ("[Radeon RX 9070/9070 XT]").
    if card.startswith("Radeon RX "):
        for group in re.findall(r"\[(Radeon RX [^]]+)\]", stamp["host"]):
            if card.removeprefix("Radeon RX ") in group.removeprefix("Radeon RX ").split("/"):
                return False
    return True


def same_binary(recorded: str | None, binary: Path, appdir: str | None = None) -> bool:
    """Whether a stamp's `binary=` names `binary`. The AppImage mounts itself in a new folder at
    each start ($APPDIR, /tmp/.mount_<name><random>): there the path inside the mount counts."""
    if recorded == str(binary):
        return True
    appdir = os.environ.get("APPDIR") if appdir is None else appdir
    if not recorded or not appdir:
        return False
    try:
        inner = binary.relative_to(appdir).parts
    except ValueError:
        return False
    rec = Path(recorded).parts
    n = len(inner)
    return 0 < n < len(rec) and rec[-n:] == inner and rec[-n - 1].startswith(".mount_")


# The runner's translator fingerprint by (path, size, mtime): one question per build.
_FINGERPRINTS: dict[tuple[str, int, int], str | None] = {}


def runner_translator(binary: Path, timeout: float = 5.0) -> str | None:
    """`nativ64-run --check --translator-fingerprint`: the shader translator the runner carries
    ("xlat-<version>-<digest>", the digest followed by the code patch table's when the translator
    has one), or None when it cannot say (no runner, or an older one).
    Asked once per build."""
    try:
        st = binary.stat()
    except OSError:
        return None
    key = (str(binary), st.st_size, st.st_mtime_ns)
    if key in _FINGERPRINTS:
        return _FINGERPRINTS[key]
    env = {k: v for k, v in os.environ.items() if k != "NATIV64_D3D12"}  # no engine starts
    answer = None
    try:
        r = subprocess.run([binary, "--check", "--translator-fingerprint"], env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
                           timeout=timeout)
        line = r.stdout.strip()
        if r.returncode == 0 and re.fullmatch(r"xlat-\d+-[0-9a-f]+", line):
            answer = line
    except (OSError, subprocess.TimeoutExpired):
        pass
    _FINGERPRINTS[key] = answer
    return answer


def shader_state(binary: Path, stamp: dict[str, str], card: str | None = None,
                 translator: str | None = None) -> str:
    """`translator`: the runner's fingerprint (runner_translator). With it and a stamp that
    records one, the translator decides: the same keeps the store warm across rebuilds, another
    empties it ("other-translator"). Without either, a rebuilt runner is an "earlier-build"."""
    try:
        st = binary.stat()
    except OSError:
        return "missing-binary"
    if not stamp:
        return "never"
    if other_card(stamp, card):
        return "other-card"
    if translator and stamp.get("translator"):
        return "ready" if stamp["translator"] == translator else "other-translator"
    if (not same_binary(stamp.get("binary"), binary) or stamp.get("binary_size") != str(st.st_size)
            or stamp.get("binary_mtime") != str(int(st.st_mtime))):
        return "earlier-build"
    return "ready"


def unprepared(binary: Path, stamp: dict[str, str], card: str | None = None,
               translator: str | None = None) -> bool:
    return shader_state(binary, stamp, card, translator) not in {"ready", "missing-binary"}


HINT = "This build has not prepared its shaders: the first run will stutter more. The Prepare page does it."
HINT_TRANSLATOR = ("This build translates shaders differently from the last Prepare, so the first runs will "
                   "freeze while shaders compile. Press Prepare before playing.")
HINT_CARD = ("The shader cache was prepared for another card. Check Settings > Graphics card, "
             "then press Prepare for the selected card.")


# Starting, finding and stopping


class PrepareError(Exception):
    pass


@dataclass
class PrepareRecord:
    wrapper_pid: int
    wrapper_start: int
    started: float
    log: str
    card: str = ""  # the prepare's NATIV64_GPU
    base: str = "vkx"  # what the stamp's `base=` says


class Preparer:
    def __init__(self, paths: Paths, *, command: list[str] | None = None, process_name: str = procs.TITLE):
        self.paths = paths
        self.command = command  # None: the run's binary
        self.name = process_name
        # The run's NATIV64_GPU, for the stamp's card (Core sets it; None: not checked).
        self.card: Callable[[], str | None] = lambda: None
        # The selected card's PCI (vendor, device) (Core sets it; None: unknown).
        self.card_ids: Callable[[], tuple[int, int] | None] = lambda: None
        # vkx's pipeline store (Core sets it): the stamp is beside it.
        self.vkx_cache: Callable[[], Path | None] = lambda: None
        self._children: list[subprocess.Popen] = []

    @property
    def stamp(self) -> Path:
        store = self.vkx_cache()
        # No store (the pipeline cache is off): a stamp that is never there.
        return store / "prepare-stamp.txt" if store else self.paths.own_state / "no-vkx-pipeline-cache"

    @property
    def log(self) -> Path:
        return self.paths.own_state / "prepare.log"

    @property
    def current_file(self) -> Path:
        return self.paths.own_state / "current-prepare.json"

    def procs(self) -> list[procs.Proc]:
        """Live prepares (their own processes), whoever started them."""
        return [p for p in procs.named(self.name) if procs.is_prepare(procs.args_of(procs.cmdline(p.pid)))]

    def current(self) -> PrepareRecord | None:
        try:
            record = json.loads(self.current_file.read_text(encoding="utf-8"))
            if isinstance(record, dict):
                record.pop("pipelines", None)  # Older running prepares.
            return PrepareRecord(**record)
        except (FileNotFoundError, ValueError, TypeError):
            return None

    def ours(self) -> bool:
        """Whether the prepare this launcher started last is still up."""
        rec = self.current()
        return rec is not None and procs.alive(rec.wrapper_pid, rec.wrapper_start)

    def running(self) -> bool:
        self._children = [p for p in self._children if p.poll() is None]
        rec = self.current()
        return bool(self.procs()) or (rec is not None and procs.alive(rec.wrapper_pid, rec.wrapper_start))

    def finish(self, timeout: float = 5.0) -> None:
        """After the exit line: waits for the wrapper to end."""
        end = time.monotonic() + timeout
        while self.ours() and time.monotonic() < end:
            time.sleep(0.05)

    def readiness(self, binary: Path | None = None) -> str:
        card = self.card()
        path = self.stamp
        stamp = read_stamp(path)
        binary = binary or self.paths.runner_binary
        # The runner is asked only when the stamp names a translator.
        translator = runner_translator(binary) if stamp.get("translator") else None
        state = shader_state(binary, stamp, card, translator)
        if state == "other-card":
            # The stamp is the last Prepare's, for one card; the selected card may have its own store beside it.
            ids = self.card_ids()
            if ids and ids in store_cards(path.parent):
                return shader_state(binary, stamp, None, translator)
            return state
        if state == "ready" and not vkx_store_present(path.parent, stamp):
            return "never"
        return state

    def unprepared(self) -> bool:
        return self.readiness() not in {"ready", "missing-binary"}

    def other_card(self) -> bool:
        return self.readiness() == "other-card"

    def start(self, composed: Composed, *, base_env: dict | None = None,
              run_up: bool = False) -> PrepareRecord:
        if run_up:
            raise PrepareError("a run is up: prepare once it has ended")
        if self.running():
            raise PrepareError("a prepare is already running")
        if composed.errors:
            raise PrepareError("; ".join(composed.errors))
        env = composed.environ(os.environ if base_env is None else base_env)
        for k in INPUT_VARS:
            env.pop(k, None)
        env.pop("NATIV64_VISE_DIR", None)  # Prepare never loads mods (mods.py)
        if not env.get("NATIV64_GPU"):
            # run-native.sh's default: the prepare must name the card the run will.
            env["NATIV64_GPU"] = RUN_NATIVE_GPU
        program = self.command or [env.get("NATIV64_RUN") or str(self.paths.runner_binary)]
        if self.command is None and not os.access(program[0], os.X_OK):
            raise PrepareError(f"no play binary at {program[0]}")
        self.paths.own_state.mkdir(parents=True, exist_ok=True)
        log = self.log
        # The last prepare's log is kept beside (and never read as this one's).
        if log.exists():
            os.replace(log, log.with_name(log.name + ".1"))
        make_driver_cache(env)
        wrapper = subprocess.Popen(
            ["bash", "-c", WRAPPER, "nativ64-prepare", str(log), *program, "--prepare"],
            cwd=self.paths.game if self.paths.game.is_dir() else None, env=env, start_new_session=True,
            close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._children.append(wrapper)
        info = procs.read(wrapper.pid)
        rec = PrepareRecord(wrapper.pid, info.start if info else 0, time.time(), str(log),
                            env["NATIV64_GPU"])
        self.current_file.write_text(json.dumps(asdict(rec)) + "\n", encoding="utf-8")
        return rec

    def own_procs(self) -> list[procs.Proc]:
        """The prepare processes of the prepare this launcher started last."""
        rec = self.current()
        if rec is None:
            return []
        return [p for p in procs.descendants_named(rec.wrapper_pid, rec.wrapper_start, self.name)
                if procs.is_prepare(procs.args_of(procs.cmdline(p.pid)))]

    def stop(self, kill: bool = False) -> list[int]:
        """SIGTERM (or SIGKILL) to the prepare this launcher started (it lets the item in hand
        finish). A prepare started elsewhere is not signalled."""
        sig = signal.SIGKILL if kill else signal.SIGTERM
        sent = []
        for p in self.own_procs():
            try:
                os.kill(p.pid, sig)
                sent.append(p.pid)
            except ProcessLookupError:
                pass
        return sent

    def progress(self) -> Progress:
        return read_progress(self.log)
