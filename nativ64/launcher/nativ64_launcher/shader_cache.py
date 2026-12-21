"""Inventory and clear only the renderer's private caches. Never follow a link."""

import fcntl
import os
import stat
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path

from . import save_fs as fs
from .compose import driver_cache
from .paths import DRIVER_CACHES
from .prepare import PrepareError


@dataclass(frozen=True)
class Inventory:
    entries: tuple[tuple[str, int], ...]

    @property
    def size(self):
        return sum(size for _, size in self.entries)


@contextmanager
def launch_lock(state):
    """Exclude Play/Prepare starts from the check-delete-spawn interval."""
    state.mkdir(parents=True, exist_ok=True)
    with fs.opened(state, os.O_DIRECTORY) as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise BlockingIOError('Another launcher is starting a run or rebuilding shaders.') from e
        yield


def _walk(parent, name, mount, remove, *, directory=None):
    st = os.stat(name, dir_fd=parent, follow_symlinks=False)
    is_dir = stat.S_ISDIR(st.st_mode)
    if directory is not None and not (is_dir if directory else stat.S_ISREG(st.st_mode)):
        raise PrepareError(f'Unexpected file type for {name}; cache not cleared.')
    size = st.st_blocks * 512
    if is_dir:
        with fs.opened(name, fs.DIR, parent) as fd:
            if fs.mount_id(fd) != mount:
                raise PrepareError(f'{name} is a separate mount; cache not cleared.')
            for child in os.listdir(fd):
                size += _walk(fd, child, mount, remove)
        if remove:
            os.rmdir(name, dir_fd=parent)
    elif remove:
        os.unlink(name, dir_fd=parent)
    return size


# vkx's pipeline store: the compiled binaries and the driver's pipeline cache go; the runs'
# graphics descriptions (pipelines.capture) and use lists stay, so Prepare rebuilds them all.
# Lock files are never touched (the runner flocks them).
VKX_STORE_FILES = ('pipelines.bin.idx', 'pipelines.bin.dat', 'vk_pipeline_cache.bin', 'samplers.bin',
                   'prepare-stamp.txt')
VKX_STORE_PREFIXES = ('pipelines.bin.idx.', 'pipelines.bin.dat.')


def _try_lock(stack, parent, name, create, busy):
    try:
        lock = stack.enter_context(fs.opened(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, parent))
    except FileNotFoundError:
        if not create:
            return
        lock = os.open(name, os.O_CREAT | os.O_EXCL | os.O_RDONLY | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        stack.callback(os.close, lock)
    if not stat.S_ISREG(os.fstat(lock).st_mode):
        raise PrepareError(f'Unexpected {name}; cache not cleared.')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise PrepareError(busy) from e


def inspect_vkx(paths, store, protected, confirmed=None):
    """vkx: preview its pipeline store's binaries and both drivers' shader caches, or delete the
    confirmed list again under their locks. Labels: `vkx-pipelines/<name>`, `driver-caches/<name>`."""
    reserved = [p.resolve() for p in protected]
    groups = []
    if store is not None:
        store = store.parent.resolve() / store.name
        if any(store.is_relative_to(p) or p.is_relative_to(store) for p in reserved):
            raise PrepareError('The pipeline cache overlaps a protected folder; cache not cleared.')
        groups.append((store, 'vkx-pipelines', 'pipelines.bin.lock', None))
    drivers = [Path(driver_cache(paths.state, card)[0][1]).name for card in ('amd', 'nvidia')]
    custom = paths.folders.get('drivers')  # Maintenance > Folders: the drivers' caches elsewhere
    # The default folder's prepare.lock may be made here; a folder of the player's own is left as it is.
    groups.append((custom or paths.state / DRIVER_CACHES, 'driver-caches', 'prepare.lock', drivers))
    with ExitStack() as stack:
        found, present = [], []
        for folder, label, lock, names in groups:
            if not os.path.lexists(folder):
                continue
            fd = stack.enter_context(fs.directory(folder))
            mount = fs.mount_id(fd)
            _try_lock(stack, fd, lock, confirmed is not None and label == 'driver-caches' and not custom,
                      'A run or prepare is using the shader cache; wait until it finishes.')
            listing = os.listdir(fd)
            if names is None:
                chosen = [n for n in listing if n in VKX_STORE_FILES or n.startswith(VKX_STORE_PREFIXES)]
                directory = False
            else:
                chosen = [n for n in names if n in listing]
                directory = True
            for name in sorted(chosen):
                if any((folder.resolve() / name).is_relative_to(p) for p in reserved):
                    raise PrepareError(f'{label}/{name} overlaps a protected folder; cache not cleared.')
                found.append((f'{label}/{name}', _walk(fd, name, mount, False, directory=directory)))
                present.append((fd, name, mount, directory))
        inventory = Inventory(tuple(found))
        if confirmed is not None:
            if confirmed != inventory:
                raise PrepareError('The shader cache changed. Check its size and try again.')
            for fd, name, mount, directory in present:
                _walk(fd, name, mount, True, directory=directory)
        return inventory
