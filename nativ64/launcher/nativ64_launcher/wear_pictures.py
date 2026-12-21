"""Villain Wear's item pictures: the optional card pack its studio shows for clothes and accessories.

Upstream keeps the pack in its own repository (Villain-GH/villain-wear-assets), and its release's download-assets
script fetches one pinned commit of it and checks the archive's SHA-256. This does the same on the player's request:
it downloads that archive over HTTPS, checks the hash, and unpacks only the `villain-wear-captures-cutout` folder into
Villain Wear's own folder (<mods home>/.pengvin/data/villain-wear), where the studio reads it. The pictures are never
shipped with the launcher.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
from collections.abc import Callable
from http import client
from pathlib import Path, PurePosixPath

from . import mods

UPSTREAM = "https://github.com/Villain-GH/villain-wear-assets"
COMMIT = "28d993c904c8234f6fde4f93315d665062313305"
HOST = "codeload.github.com"
PATH = f"/Villain-GH/villain-wear-assets/tar.gz/{COMMIT}"
SHA256 = "116f151fd58f83b77ed3c49946b516942a886e6abdd1a1814f1d54a8139bdccc"
SIZE = 134_435_449  # the archive; the progress uses it when the server gives no length
MAX_BYTES = 512 * 1024 * 1024
DIR = "villain-wear-captures-cutout"
PACK = "cards.pack"
INDEX = "index.tsv"
STAMP = ".nativ64-download"
STAGE = ".pictures-download"
MAX_FILE = 128 * 1024 * 1024
CHUNK = 1 << 20

Progress = Callable[[int, int], None]  # bytes so far, bytes in all (0: unknown)


class PicturesError(Exception):
    pass


class Cancelled(PicturesError):
    pass


def folder(home: Path) -> Path:
    """Where Villain Wear reads the pictures: beside its other files in its data folder."""
    return mods.data_dir(home, mods.WEAR) / DIR


def installed(home: Path) -> bool:
    return (folder(home) / PACK).is_file()


def count(home: Path) -> int:
    """How many pictures the installed pack lists (rows of its index)."""
    try:
        text = (folder(home) / INDEX).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    return sum(1 for line in text.splitlines() if line.strip() and not line.startswith("#"))


def download(dest: Path, progress: Progress, cancelled: Callable[[], bool]) -> None:
    """The pinned archive into `dest`: HTTPS with the system's trust store, no redirects, at most MAX_BYTES."""
    import ssl  # optional in some bundled Python builds

    conn = client.HTTPSConnection(HOST, timeout=30, context=ssl.create_default_context())
    try:
        conn.request("GET", PATH, headers={"Accept": "application/gzip"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise PicturesError(f"The download failed (HTTP {response.status}).")
            total = response.length or 0
            if total > MAX_BYTES:
                raise PicturesError("The download is larger than expected.")
            done = 0
            with open(dest, "wb") as out:
                while chunk := response.read(CHUNK):
                    if cancelled():
                        raise Cancelled("Download cancelled.")
                    done += len(chunk)
                    if done > MAX_BYTES:
                        raise PicturesError("The download is larger than expected.")
                    out.write(chunk)
                    progress(done, total)
    except (OSError, client.HTTPException) as e:
        raise PicturesError(f"The download failed: {e}") from e
    finally:
        conn.close()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _unpack(archive: Path, into: Path) -> None:
    """The archive's `<top>/villain-wear-captures-cutout/<file>` regular files into `into`; nothing else."""
    into.mkdir()
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts
                if len(parts) != 3 or parts[1] != DIR or not member.isfile():
                    continue
                name = parts[2]
                if name in (".", "..") or name.startswith(".") or "\\" in name:
                    continue
                if member.size > MAX_FILE:
                    raise PicturesError(f"{name} in the archive is larger than expected.")
                src = tar.extractfile(member)
                if src is None:
                    continue
                with src, open(into / name, "wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
    except (tarfile.TarError, EOFError, OSError) as e:
        raise PicturesError(f"The archive cannot be read: {e}") from e


def install(home: Path, progress: Progress = lambda _done, _total: None,
            cancelled: Callable[[], bool] = lambda: False,
            fetch: Callable[[Path, Progress, Callable[[], bool]], None] = download,
            sha256: str = SHA256) -> int:
    """Downloads, checks and installs the pack; replaces an older one only once the new one is complete. The number
    of pictures."""
    data = mods.data_dir(home, mods.WEAR)
    data.mkdir(parents=True, exist_ok=True)
    stage = data / STAGE
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    try:
        archive = stage / "pack.tar.gz"
        fetch(archive, progress, cancelled)
        if cancelled():
            raise Cancelled("Download cancelled.")
        if _sha256(archive) != sha256:
            raise PicturesError("The download does not match the expected checksum; nothing was installed.")
        unpacked = stage / DIR
        _unpack(archive, unpacked)
        archive.unlink()
        if not (unpacked / PACK).is_file() or not (unpacked / INDEX).is_file():
            raise PicturesError(f"The archive has no {DIR}/{PACK}; nothing was installed.")
        (unpacked / STAMP).write_text(f"{UPSTREAM}\n{COMMIT}\n", encoding="utf-8")
        target = folder(home)
        old = stage / "old"
        if target.exists():
            target.rename(old)
        try:
            unpacked.rename(target)
        except OSError:
            if old.exists():
                old.rename(target)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return count(home)


def remove(home: Path) -> None:
    shutil.rmtree(folder(home), ignore_errors=True)
