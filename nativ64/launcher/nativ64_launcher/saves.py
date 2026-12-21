"""The save folder ($XDG_DATA_HOME/nativ64): listing, backups and restore.

Backup and restore share the save-root lock. Backups live under backups/."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import tempfile
import time
import uuid

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import save_fs as tx

BACKUPS = "backups"
PARTIAL_RESTORE = '.restore-partial-'
UNCONFIRMED_RESTORE = '.restore-unconfirmed-'
COMPLETED_RESTORE = '.restore-complete'


@dataclass
class Entry:
    path: str  # relative to the save folder
    size: int
    mtime: float
    is_dir: bool


# The title's photo mode pictures (<title>.photos) sit beside its saves but are not saves: no
# backup, restore or import takes or replaces them.
PHOTOS_SUFFIX = ".photos"
# The save editor stages a copied save here (save_copy.WORK_PREFIX); it is never a live save.
COPY_WORK = ".copy-work-"
# The save cipher keys the Save keys guide captures (save_keys.KEYS_DIR): never listed, backed
# up, restored over or exported.
KEYS_DIR = "save-keys"


def _skip(name: str) -> bool:
    return (name in (BACKUPS, KEYS_DIR) or name.startswith((".restore-", ".import-", COPY_WORK))
            or name.endswith(PHOTOS_SUFFIX))


def listing(root: Path) -> list[Entry]:
    out: list[Entry] = []
    if not root.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        if rel == ".":
            dirnames[:] = [d for d in dirnames if not _skip(d)]
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            p = os.path.join(dirpath, name)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            is_dir = name in dirnames
            if rel == "." and _skip(name):
                continue
            out.append(Entry(os.path.normpath(os.path.join(rel, name)), 0 if is_dir else st.st_size,
                             st.st_mtime, is_dir))
    return out


def top_items(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if not _skip(p.name))


def tree_size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    total = 0
    for dirpath, _, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


def backup(root: Path, backups: Path, label: str = "") -> Path:
    if backups != root / BACKUPS:
        raise ValueError(f'not the backup folder for {root}: {backups}')
    with tx.locked(root) as fd:
        items = live_entries(fd)
        if not items:
            raise FileNotFoundError('nothing to back up')
        with backup_parent(fd, items) as parent:
            return copy_backup(fd, parent, items, backup_name(label))


def backup_name(label):
    return time.strftime("%Y-%m-%d_%H-%M-%S") + '-' + uuid.uuid4().hex + (f'-{label}' if label else '')


def pending_imports(root):
    return sorted(root.glob('.import-work-*'))


def _regular_marker(path, fd=None):
    try:
        mode = os.lstat(path, dir_fd=fd).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise OSError(f'Expected a regular file at {path}')
    return True


def _has_regular_marker(path):
    try:
        return _regular_marker(path)
    except OSError:
        return False  # An unreadable or invalid marker proves nothing.


@contextmanager
def _snapshot(parent, name):
    if name.startswith('.'):
        raise RestoreRefused(f'Not a backup: {name}')
    with tx.opened(name, tx.DIR, parent) as snapshot:
        entries = sorted(os.listdir(snapshot))
        if not entries or any(_skip(entry) for entry in entries):
            raise RestoreRefused('empty backup or reserved save name')
        yield snapshot, entries


def _backup_notice(root, name, *, unconfirmed):
    path = root / BACKUPS / name
    try:
        with tx.opened(root, tx.DIR) as fd, tx.opened(BACKUPS, tx.DIR, fd) as parent, _snapshot(parent, name):
            return f'Safety backup: {path}' if unconfirmed else f'Backup available to Restore: {path}'
    except (OSError, RestoreRefused) as e:
        if unconfirmed:
            return 'No usable safety backup was found at the recorded location.'
        if isinstance(e, FileNotFoundError):
            return f'Backup not found at {path}. Reconnect the drive or locate the backup.'
        return f'The backup at {path} cannot be used.'


def recovery_notice(root):
    notices = [f'Import workspace: {work}. Check next and prior for previous saves.'
               for work in pending_imports(root)]
    notices.extend(f'Previous saves from restore: {old}' for old in sorted(root.glob('.restore-old-*')))
    notices.extend(f'Unfinished save copy: {work}. It holds no live save and can be deleted.'
                   for work in sorted(root.glob(COPY_WORK + '*')))
    if _has_regular_marker(root / COMPLETED_RESTORE):
        notices.append('Restore succeeded. The recovery notice could not be cleared.')
        return '\n'.join(notices)
    uncertain = [p for p in sorted(root.glob(UNCONFIRMED_RESTORE + '*')) if _has_regular_marker(p)]
    partials = sorted(root.glob(PARTIAL_RESTORE + '*'))
    if uncertain:
        notices.append('Restore completion could not be confirmed.')
    for marker in uncertain + partials:
        name = marker.name.removeprefix(UNCONFIRMED_RESTORE).removeprefix(PARTIAL_RESTORE)
        if name.endswith('-before-restore'):
            detail = _backup_notice(root, name, unconfirmed=bool(uncertain))
        else:
            detail = 'The save folder was empty before restore.'
        notices.append(detail if uncertain else f'Partial restore. {detail}')
    return '\n'.join(notices)


@contextmanager
def backup_parent(fd, items, *, sources=(), forbidden=(), create=True):
    if create:
        tx.mkdir(fd, BACKUPS)
    with tx.opened(BACKUPS, tx.DIR, fd) as parent:
        if tx.ident(os.fstat(parent)) in forbidden:
            raise ValueError('Alias at backup directory')
        # A bind mount may put a new snapshot inside its own input, or in a
        # part of a Wine prefix that the converter never needed to visit.
        mounts = tx.mount_table()
        outputs = set(tx.storage_roots(parent, mounts))
        live_mount = tx.mount_id(fd)
        for path, base in [(s, None) for s in sources] + [(n, fd) for n in items]:
            with tx.opened(path, os.O_PATH | os.O_NOFOLLOW, base) as entry:
                locations = list(tx.storage_roots(entry, mounts))
                if base is not None and (len(locations) > 1 or tx.mount_id(entry) != live_mount):
                    raise ValueError(f'Mount inside destination: {path}')
                for dev, tree in locations:
                    if any(d == dev and (p.is_relative_to(tree) or tree.is_relative_to(p)) for d, p in outputs):
                        raise ValueError('Backup directory overlaps source or live saves')
        yield parent


def live_entries(fd):
    return sorted(name for name in os.listdir(fd) if not _skip(name))


def copy_backup(root_fd, parent, items, name, *, title=None, title_fd=None, poll=lambda: None):
    tmp = '.partial-' + name
    mount = tx.mount_id(root_fd)
    path = tx.fdpath(parent).readlink() / name
    os.mkdir(tmp, 0o700, dir_fd=parent)
    try:
        with tx.opened(tmp, tx.DIR, parent) as dst:
            for item in items:
                if item == title and title_fd is not None:
                    tx.mkdir(dst, item)
                    with tx.opened(item, tx.DIR, dst) as tree:
                        for entry in os.listdir(title_fd):
                            tx.copy_item(title_fd, tree, entry, mount=mount, poll=poll)
                        shutil.copystat(tx.fdpath(title_fd), tx.fdpath(tree))
                        os.fsync(tree)
                else:
                    tx.copy_item(root_fd, dst, item, mount=mount, poll=poll)
            os.fsync(dst)
        os.rename(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
        try:
            os.fsync(parent)
        except OSError as e:
            raise OSError(f'Backup available to Restore: {path}. Could not sync its folder: {e}') from e
    except BaseException:
        shutil.rmtree(tmp, dir_fd=parent, ignore_errors=True)
        raise
    return path


def list_backups(backups: Path) -> list[tuple[Path, int, float]]:
    if not backups.is_dir():
        return []
    out = [(p, tree_size(p), p.stat().st_mtime) for p in backups.iterdir()
           if p.is_dir() and not p.name.startswith(".")]
    return sorted(out, key=lambda t: t[0].name, reverse=True)


class RestoreRefused(Exception):
    pass


def _rollback_restore(fd, previous, retained, displaced, forward_synced):
    notes = []
    put_back = False
    for name in displaced:
        try:
            tx.publish(previous, name, fd, name, False)
            put_back = True
        except OSError:
            continue  # Leave it in previous and try the other names.
    if put_back or (displaced and not forward_synced):
        try:
            tx.sync_move_dirs(fd, previous)
        except OSError as e:
            notes.append(f'Could not sync saves after rollback: {e}.')
    try:
        os.rmdir(retained.name, dir_fd=fd)
    except OSError as e:
        if e.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            notes.append(f'Could not remove the restore folder: {e}.')
        notes.append(f'Check {retained} for saves not put back.')
    else:
        try:
            os.fsync(fd)
        except OSError as e:
            notes.append(f'Could not sync the save folder after cleanup: {e}.')
    return notes


def _publish_restore(fd, new, entries, before):
    # Reserve the notice before publishing: the failure itself may be ENOSPC.
    # Its name is enough for recovery; no marker contents or links are followed.
    suffix = before.name if before else uuid.uuid4().hex
    marker = partial = PARTIAL_RESTORE + suffix
    os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd))
    published = False
    try:
        os.fsync(fd)
        for name in entries:
            # Once the last move is possible a read-only drive may prevent any
            # further marker updates. Persist the neutral state before that move.
            if name == entries[-1]:
                os.rename(partial, UNCONFIRMED_RESTORE + suffix, src_dir_fd=fd, dst_dir_fd=fd)
                marker = UNCONFIRMED_RESTORE + suffix
                os.fsync(fd)
            try:
                tx.publish(new, name, fd, name, False)
            except OSError:
                if published and marker != partial:
                    try:
                        os.rename(marker, partial, src_dir_fd=fd, dst_dir_fd=fd)
                    except OSError:
                        pass  # The neutral notice still names the safety backup.
                raise
            published = True
        os.fsync(fd)
    finally:
        if not published:
            os.unlink(marker, dir_fd=fd)
    # Published names are never removed by rollback. Keep the marker until
    # staging cleanup has also succeeded.
    return marker


@dataclass
class RestoreResult:
    before: Path | None
    retained: Path | None
    notice_warning: str = ''


def _clear_restore_notices(fd, marker=None):
    complete = _regular_marker(COMPLETED_RESTORE, fd)
    receipt = COMPLETED_RESTORE
    if marker is not None and not complete:
        try:
            os.rename(marker, COMPLETED_RESTORE, src_dir_fd=fd, dst_dir_fd=fd)
        except OSError:
            # Even a drive too full to rename the marker may allow removal.
            receipt = marker
    # The receipt supersedes every partial notice in this root. Do not remove
    # it until those removals are durable, including when retrying after EIO.
    try:
        for name in os.listdir(fd):
            if name != receipt and name.startswith((PARTIAL_RESTORE, UNCONFIRMED_RESTORE)):
                # Older launchers reserved empty directories for partial notices.
                if stat.S_ISREG(os.lstat(name, dir_fd=fd).st_mode):
                    os.unlink(name, dir_fd=fd)
                else:
                    os.rmdir(name, dir_fd=fd)
    finally:
        os.fsync(fd)
    try:
        os.unlink(receipt, dir_fd=fd)
    except FileNotFoundError:
        return
    os.fsync(fd)


def restore(root: Path, backups: Path, chosen: Path, title_up: Callable[[], bool]) -> RestoreResult:
    """Report notice cleanup separately once the chosen snapshot is live and synced."""
    with tx.locked(root) as fd:
        if title_up():
            raise RestoreRefused('a run is up: restore only with no run')
        if backups != root / BACKUPS or chosen.parent != backups:
            raise RestoreRefused(f'not a backup in {backups}: {chosen}')
        live = live_entries(fd)
        with backup_parent(fd, live, create=False) as parent, _snapshot(parent, chosen.name) as (snapshot, entries):
            if _regular_marker(COMPLETED_RESTORE, fd):
                # No new partial attempt may be hidden by an earlier receipt.
                _clear_restore_notices(fd)
            before = copy_backup(fd, parent, live, backup_name('before-restore')) if live else None
            retained = None
            # Only staged copies may be cleaned up. Nothing that was ever live
            # goes into this directory, even if a move fails halfway through.
            with tempfile.TemporaryDirectory(prefix='.restore-new-', dir=tx.fdpath(fd)) as tmp, \
                    tx.opened(Path(tmp).name, tx.DIR, fd) as new:
                mount = tx.mount_id(snapshot)
                for name in entries:
                    tx.copy_item(snapshot, new, name, mount=mount, publish_dir=True)
                with ExitStack() as stack:
                    displaced = []
                    forward_synced = False
                    if live:
                        old = '.restore-old-' + uuid.uuid4().hex
                        os.mkdir(old, 0o700, dir_fd=fd)
                        retained = tx.fdpath(fd).readlink() / old
                        previous = stack.enter_context(tx.opened(old, tx.DIR, fd))
                    try:
                        if live:
                            for name in live:
                                tx.publish(fd, name, previous, name, False)
                                displaced.append(name)
                            tx.sync_move_dirs(previous, fd)
                            forward_synced = True
                        marker = _publish_restore(fd, new, entries, before)
                    except OSError as e:
                        if retained is None:
                            raise
                        if displaced:
                            detail = f'{e}.'
                        else:
                            detail = f'Could not move {name} without replacing files: {e}. No current saves were moved.'
                        notes = _rollback_restore(fd, previous, retained, displaced, forward_synced)
                        raise OSError(' '.join([detail, *notes, f'Backup available to Restore: {before}'])) from e
            result = RestoreResult(before, retained)
            try:
                _clear_restore_notices(fd, marker)
            except OSError as e:
                result.notice_warning = f'The recovery notice could not be cleared: {e}'
            return result
