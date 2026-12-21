"""Export a single title, never backups, workspaces or other user data."""

import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

from . import save_fs as tx
from .core import find_runner
from .larp_saves import FAMILY_PATHS, Title, check_cancel, invoke


def child(parent, name):
    """Use existing Windows casing. Never create a second case variant."""
    if parent.is_dir():
        matches = [p for p in parent.iterdir() if p.name.lower() == name.lower()]
        if len(matches) > 1:
            raise ValueError(f'More than one spelling of {name} in {parent}')
        if matches:
            if matches[0].is_symlink():
                raise ValueError(f'Linked export folder: {matches[0]}')
            return matches[0]
    return parent / name


def upstream_destination(folder, title, family='larp'):
    """Accept a compatdata app, prefix or ordinary output folder."""
    if (folder / 'pfx/drive_c').is_dir():
        folder = child(folder, 'pfx')
    if (folder / 'drive_c').is_dir():
        users = child(child(folder, 'drive_c'), 'users')
        profiles = [p for p in users.iterdir() if p.is_dir() and not p.is_symlink()
                    and p.name.lower() not in ('public', 'default', 'default user', 'all users')]
        if len(profiles) != 1:
            raise ValueError(f'Cannot choose a Wine user. Select a {family} data folder or a new folder.')
        folder = profiles[0]
        for part in ('AppData', 'Local', *FAMILY_PATHS[family]):
            folder = child(folder, part)
    return child(child(folder, title.id), 'saves')


def archive(title, native, output, cancelled):
    records = []
    mount = tx.mount_id(native)

    def visit(folder, relative, depth):
        for name in sorted(os.listdir(folder)):
            check_cancel(cancelled)
            if depth >= 2 and not name.endswith(('.sav', '.d')):
                continue
            if not re.fullmatch(r'[A-Za-z0-9_%^~-]+(?:\.d|\.sav)?', name):
                raise ValueError(f'Unexpected name in saves: {name}')
            path = relative / name
            if depth < 2 or name.endswith('.d'):
                if depth >= 5:
                    raise ValueError('Unexpected save folder depth')
                with tx.opened(name, tx.DIR, folder) as sub:
                    if tx.mount_id(sub) != mount:
                        raise ValueError(f'Mount inside saves: {path}')
                    visit(sub, path, depth + 1)
                continue
            with tx.opened(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, folder) as fd:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or tx.mount_id(fd) != mount:
                    raise ValueError(f'Not a regular save: {path}')
                digest = hashlib.sha256()
                with z.open(str(path), 'w') as dst, open(fd, 'rb', closefd=False) as src:
                    while chunk := src.read(1024 * 1024):
                        check_cancel(cancelled)
                        digest.update(chunk)
                        dst.write(chunk)
                records.append(dict(path=str(path), modified_ns=info.st_mtime_ns,
                                    size=info.st_size, sha256=digest.hexdigest()))

    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        visit(native, Path(title.stem + '.gamesave'), 0)
        if not records:
            raise ValueError('No native saves to export')
        z.writestr('manifest.json', json.dumps(dict(format='nativ64-saves-1', title_id=title.id,
                                                 containers=records), indent=2))
    with output.open('rb') as f:
        os.fsync(f.fileno())
    return len(records)


class Exporter:
    def __init__(self, core):
        self.core = core
        self.title = Title.read(core.paths.game)
        self.composed = core.compose()
        self.root = core.save_root(self.composed)
        self.source = self.root / (self.title.stem + '.gamesave')

    def run(self, destination, portable=False, cancelled=lambda: False, family='larp'):
        check_cancel(cancelled)
        if self.core.run_up():
            raise ValueError('Close the running game before exporting saves')
        dest = destination.expanduser().absolute()
        if dest.name == '..':
            dest = dest.resolve()
        elif '..' in dest.parts:
            dest = dest.parent.resolve() / dest.name
        if not portable:
            dest = upstream_destination(dest, self.title, family)
        if dest.exists() or dest.is_symlink():
            raise ValueError(f'{dest} already exists. Choose a new file or folder. Nothing was replaced.')
        base = dest.parent
        while not base.exists():
            if base.is_symlink():
                raise ValueError(f'Linked export folder: {base}')
            base = base.parent
        with tx.locked(self.root) as root, tx.opened(self.source.name, tx.DIR, root) as native, \
                tx.directory(base) as parent, ExitStack() as stack:
            mounts = tx.mount_table()
            dev, target = tx.storage_location(parent, mounts)
            if any(d == dev and target.is_relative_to(path) for d, path in tx.storage_roots(root, mounts)):
                raise ValueError('Export outside the native save and backup folders')
            if tx.mount_id(root) != tx.mount_id(native):
                raise ValueError('Mount at native title folder')
            with tempfile.TemporaryDirectory(prefix='.export-work-', dir=tx.fdpath(parent)) as tmp, \
                    tx.opened(Path(tmp).name, tx.DIR, parent) as work:
                staged = tx.fdpath(work) / 'new'
                if portable:
                    count = archive(self.title, native, staged, cancelled)
                else:
                    binary, _ = find_runner(self.core.paths, self.composed)
                    out = invoke(binary, '--export-larp-saves', [self.title.id, tx.fdpath(native), '--stage', staged],
                                 cancelled, (native, work))
                    match = re.fullmatch(rb'larp-export-2 ([1-9][0-9]*)\n', out)
                    if not match or not staged.is_dir() or staged.is_symlink():
                        raise ValueError('Unexpected save export result. Rebuild nativ64-run.')
                    count = int(match[1])
                staged.chmod(0o600 if portable else 0o700)
                check_cancel(cancelled)
                for part in dest.parent.relative_to(base).parts:
                    tx.mkdir(parent, part)
                    parent = stack.enter_context(tx.opened(part, tx.DIR, parent))
                tx.publish(work, 'new', parent, dest.name, False)
                tx.sync_move_dirs(parent, work)
        return f'Exported {count} {"save" if count == 1 else "saves"} to {dest}'
