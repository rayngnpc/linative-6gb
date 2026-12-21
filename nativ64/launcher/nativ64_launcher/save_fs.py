"""Linux save transactions: pinned directories, durable copies and a Play/import lock."""

import ctypes
import fcntl
import os
import re
import shutil
import stat
from contextlib import contextmanager, ExitStack
from pathlib import Path

DIR = os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def opened(name, flags, parent=None):
    fd = os.open(name, flags, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def mkdir(parent, name):
    try:
        os.mkdir(name, 0o700, dir_fd=parent)
    except FileExistsError:
        return
    os.fsync(parent)


@contextmanager
def directory(path, create=False, forbidden=()):
    with ExitStack() as stack:
        # HOME and XDG_DATA_HOME can contain links. Only the save root itself
        # (and entries accessed through its fd) is a no-follow boundary.
        path = path.parent.resolve() / path.name
        fd = stack.enter_context(opened('/', os.O_DIRECTORY))
        for index, part in enumerate(path.parts[1:], 2):
            if create:
                mkdir(fd, part)
            flags = DIR if index == len(path.parts) else os.O_DIRECTORY
            fd = stack.enter_context(opened(part, flags, fd))
            if ident(os.fstat(fd)) in forbidden:
                raise ValueError('Source and destination directories overlap')
        yield fd


@contextmanager
def locked(root, create=False, forbidden=()):
    with directory(root, create, forbidden) as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise BlockingIOError('Save directory is busy (Play, backup or import)') from e
        # Closing the last fd releases flock. Play passes it to its detached wrapper.
        yield fd


def fdpath(fd):
    return Path(f'/proc/self/fd/{fd}')


def mount_id(fd):
    return next(line for line in Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines() if line.startswith('mnt_id:'))


def storage_location(fd, mounts):
    path = fdpath(fd).readlink()
    try:
        dev, at, point = mounts[mount_id(fd).split()[-1]]
    except KeyError as e:
        raise ValueError(f'Mount changed during save operation: {path}') from e
    return dev, at / path.relative_to(point)


def storage_roots(fd, mounts):
    # Include mounted subtrees without walking a whole prefix. Use mountinfo's
    # filesystem coordinates, not an alternate pathname that may be inaccessible.
    path = fdpath(fd).readlink()
    yield storage_location(fd, mounts)
    for dev, at, point in mounts.values():
        if point != path and point.is_relative_to(path):
            yield dev, at


def mount_aliases(path, mounts):
    """Other visible names for a directory, including bind mounts above it.

    mountinfo's root is relative to the filesystem, not the namespace. Confirm
    each constructed alias by inode: an overmount can hide the apparent name.
    For a missing destination compare its deepest existing ancestor.
    """
    path = path.resolve()
    base = path
    while not base.exists():
        base = base.parent
    with opened(base, DIR) as fd:
        dev, location = storage_location(fd, mounts)
        identity = ident(os.fstat(fd))
    names = {path}
    for device, at, point in mounts.values():
        if device == dev and location.is_relative_to(at):
            other = point / location.relative_to(at)
            try:
                if ident(other.stat()) == identity:
                    names.add(other / path.relative_to(base))
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                pass
    return names


def mount_table():
    def path(s):
        return Path(re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), s))
    mounts = {}
    for line in Path('/proc/self/mountinfo').read_text(errors='surrogateescape').splitlines():
        mount, _, dev, root, point, _ = line.split(' ', 5)
        mounts[mount] = dev, path(root), path(point)
    return mounts

def copy_chunks(src, dst, poll):
    while True:
        poll()
        chunk = src.read(1024 * 1024)
        if not chunk:
            break
        dst.write(chunk)


def copy_item(src, dst, name, ancestors=frozenset(), mount=None, forbidden=(), poll=lambda: None, sync_source=False,
              *, publish_dir=False):
    """Both parents are pinned. Never open a symlink target or block on a FIFO."""
    poll()
    if mount is not None:
        with opened(name, os.O_PATH | os.O_NOFOLLOW, src) as entry:
            if mount_id(entry) != mount:
                raise ValueError(f'Mount inside destination: {name}')
    info = os.stat(name, dir_fd=src, follow_symlinks=False)
    if stat.S_ISLNK(info.st_mode):
        os.symlink(os.readlink(name, dir_fd=src), name, dir_fd=dst)
    elif stat.S_ISDIR(info.st_mode):
        with opened(name, DIR, src) as child:
            identity = ident(os.fstat(child))
            if identity in forbidden:
                raise ValueError(f'Source overlaps destination subtree: {name}')
            if identity in ancestors:
                raise ValueError(f'Filesystem loop at {name}')
            os.mkdir(name, 0o700, dir_fd=dst)
            with opened(name, DIR, dst) as new:
                for entry in os.listdir(child):
                    copy_item(child, new, entry, ancestors | {identity}, mount, forbidden, poll, sync_source)
                if sync_source:
                    os.fsync(child)
                shutil.copystat(fdpath(child), fdpath(new))
                # Moving a directory to a new parent needs write access to update '..'.
                if publish_dir:
                    mode = stat.S_IMODE(os.fstat(new).st_mode)
                    if not mode & stat.S_IWUSR:
                        os.fchmod(new, mode | stat.S_IWUSR)
                os.fsync(new)
    elif stat.S_ISREG(info.st_mode):
        with opened(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, src) as f:
            if not stat.S_ISREG(os.fstat(f).st_mode):
                raise ValueError(f'Not a regular save file: {name}')
            with open(fdpath(dst) / name, 'xb') as out, open(fdpath(f), 'rb') as data:
                copy_chunks(data, out, poll)
                if sync_source:
                    os.fsync(f)
                out.flush()
                shutil.copystat(fdpath(f), fdpath(out.fileno()))
                os.fsync(out.fileno())
    else:
        raise ValueError(f'Cannot back up special file: {name}')


def ident(st):
    return st.st_dev, st.st_ino


def publish(work, pending, parent, title, exists):
    """One namespace operation for every changed slot (Linux renameat2)."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(work, os.fsencode(pending), parent, os.fsencode(title), 2 if exists else 1):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def sync_move_dirs(destination, source):
    try:
        os.fsync(destination)
    finally:
        os.fsync(source)


def install_file(new, staged, relative, overwrite, poll=lambda: None):
    with ExitStack() as stack:
        parent = new
        for part in relative.parts[:-1]:
            mkdir(parent, part)
            parent = stack.enter_context(opened(part, DIR, parent))
        name = relative.name
        if overwrite:
            try:
                os.unlink(name, dir_fd=parent)
            except FileNotFoundError:
                pass
        with open(staged / relative, 'rb') as src, open(fdpath(parent) / name, 'xb') as dst:
            copy_chunks(src, dst, poll)
            dst.flush()
            shutil.copystat(fdpath(src.fileno()), fdpath(dst.fileno()))
            os.fsync(dst.fileno())
        os.fsync(parent)
