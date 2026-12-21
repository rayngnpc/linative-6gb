"""`nativ64-launcher --zip-logs [RUN]`: one run's logs in a zip to attach to a bug report, with
the user's name masked as the launcher shows paths (`paths.mask_user`). The port of larp's
`larp zip-logs`, for the launcher's run folders.

What goes in: the run folder's own files of the kinds a run writes as text (title.log,
run.env, watch.log, stacks-N.txt, crumbs-*.txt, bcpack-requests.tsv, amdgpu.jsonl and the
like), not its subfolders (frames/, shots/: pictures), the launcher's settings file
(settings.json) and the graphics driver's kernel messages around the run
(kernel/gpu-driver.log, `kernel_log.report`) and, for a run that loaded mods, the mod list and the end of
VISE's own log (mods/vise.txt, mods/vise.log). Never a save: nothing is read from the save folder, a file that
lies there (through a link) is left out, and links are not followed."""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

from . import kernel_log, mods
from .history import run_dirs
from .paths import Paths, mask_user

KINDS = (".log", ".txt", ".env", ".tsv", ".jsonl")


class ZipError(Exception):
    pass


def pick_run(state: Path, which: str = "") -> Path:
    """The run folder `which` names (a folder name under the run logs folder, or a path); the
    newest run with nothing named."""
    if not which:
        runs = run_dirs(state)
        if not runs:
            raise ZipError(f"no run folder in {state}")
        return runs[0]
    d = Path(which).expanduser()
    if not d.is_absolute() and not d.exists():
        d = state / which
    if not (d / "title.log").is_file():
        raise ZipError(f"{which}: not a run folder (no title.log)")
    return d


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def members(run: Path, paths: Paths) -> list[tuple[str, Path]]:
    """(name in the zip, file) of what goes in, in order."""
    found: list[tuple[str, Path]] = []
    for f in sorted(run.iterdir()):
        if f.is_symlink() or not f.is_file() or f.suffix not in KINDS:
            continue
        found.append((f"{run.name}/{f.name}", f))
    settings = paths.own_settings
    if settings.is_file() and not settings.is_symlink():
        found.append((f"settings/{settings.name}", settings))
    # Never a save cipher key file (Save keys), wherever one ended up.
    return [(name, f) for name, f in found
            if not _inside(f, paths.saves) and not _inside(f, paths.default_saves)
            and f.suffix != ".keys" and "save-keys" not in f.resolve().parts]


def masked(data: bytes, home: Path) -> bytes:
    """`data` with the home folder and the user's name masked; other bytes as they were."""
    text = data.decode("utf-8", "surrogateescape")
    # Older launchers logged the offline list in run.env, including the diff.
    text = re.sub(r"(NATIV64_VKX_OWNED_DURABLES=)[A-Za-z0-9,]+", r"\1<local list>", text)
    text = re.sub(r'(store: offline durable licences.*?ids=)\[[^\n]*?\]', r'\1<local list>', text)
    text = re.sub(r'(store: durable query.*?store_id=)[A-Za-z0-9]+', r'\1<local>', text)
    return mask_user(text, home).encode("utf-8", "surrogateescape")


KERNEL_NAME = "kernel/gpu-driver.log"


MODS_LIST = "mods/vise.txt"
MODS_LOG = "mods/vise.log"


def run_vise(run: Path) -> Path | None:
    """The VISE folder a run was given (NATIV64_VISE_DIR in its run.env), or None."""
    try:
        lines = (run / "run.env").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith(mods.VAR + "="):
            value = line.split("=", 1)[1].strip()
            return Path(value) if value.startswith("/") else None
    return None


def mod_members(run: Path) -> list[tuple[str, str]]:
    """For a run that loaded mods: the mod list and the end of VISE's own log."""
    folder = run_vise(run)
    if folder is None:
        return []
    out = [(MODS_LIST, mods.inventory(folder))]
    if tail := mods.log_tail(folder):
        out.append((MODS_LOG, tail))
    return out


def write(paths: Paths, which: str = "", dest: Path | None = None,
          kernel=kernel_log.report) -> tuple[Path, list[tuple[str, int]]]:
    """Zips the run `which` names (the newest by default) into `dest` (default: <run name>-logs.zip
    in the run logs folder); the zip and what is in it (name, bytes)."""
    run = pick_run(paths.runs, which)
    dest = dest or paths.runs / f"{run.name}-logs.zip"
    put: list[tuple[str, int]] = []
    tmp = dest.with_name(dest.name + f".{os.getpid()}.part")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name, f in members(run, paths):
                try:
                    data = masked(f.read_bytes(), paths.home)
                except OSError:
                    continue
                z.writestr(name, data)
                put.append((name, len(data)))
            for name, text in mod_members(run):
                data = masked(text.encode("utf-8", "surrogateescape"), paths.home)
                z.writestr(name, data)
                put.append((name, len(data)))
            if kernel is not None:
                try:
                    data = masked(kernel(run).encode("utf-8", "surrogateescape"), paths.home)
                except (OSError, ValueError, RuntimeError) as e:
                    data = f"The kernel messages could not be read: {e}\n".encode()
                z.writestr(KERNEL_NAME, data)
                put.append((KERNEL_NAME, len(data)))
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest, put
