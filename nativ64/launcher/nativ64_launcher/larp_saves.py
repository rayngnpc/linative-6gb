"""Find upstream save trees, preview conversion, then back up and install staged saves."""

from __future__ import annotations

import errno
import os
from contextlib import ExitStack
import re
import subprocess
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from . import saves, save_fs as tx
from .core import find_runner


PROTOCOL = 'larp-import-4'

# All three use the same XGameSave containers. VictoryX's launcher keeps
# its game data apart from the standalone runtime's earlier store.
FAMILY_PATHS = {'larp': ('larp', 'data'), 'Victory': ('victory', 'data'),
                'VictoryX': ('VictoryX', 'game', 'data')}
DATA_PATHS = (*FAMILY_PATHS.items(), ('VictoryX', ('VictoryX', 'data')))
DATA_ENV = {f'{family.upper()}_DATA_DIR': family for family in FAMILY_PATHS}
SHARED_FORMAT = ' / '.join(FAMILY_PATHS)


def data_family(data):
    parts = tuple(p.lower() for p in data.parts[-3:])
    for family, suffix in DATA_PATHS:
        if parts[-len(suffix):] == tuple(p.lower() for p in suffix):
            return family
    return None


@dataclass(frozen=True)
class Title:
    id: str
    stem: str

    @classmethod
    def read(cls, game):
        config = next((p for p in game.iterdir() if p.name.lower() == 'microsoftgame.config'), None)
        if config is None:
            raise ValueError(f'No MicrosoftGame.config in {game}')
        try:
            root = ET.parse(config).getroot()
        except ET.ParseError as e:
            raise ValueError(f'Cannot read {config.name}: {e}') from e
        title = (root.findtext('{*}TitleId') or '').strip().upper()
        exes = root.findall('{*}ExecutableList/{*}Executable')
        if not re.fullmatch('[0-9A-F]{8}', title) or len(exes) != 1:
            raise ValueError('Expected one executable and an eight-digit TitleId in MicrosoftGame.config')
        stem = PureWindowsPath(exes[0].get('Name', '')).stem
        if not stem or stem in ('.', '..'):
            raise ValueError('Missing executable name')
        return cls(title, stem)

    @property
    def config_id(self):
        """The configuration id the title gives XGameSaveInitializeProvider: its TitleId in a
        zero GUID (nativ64's provider folder in every play run, 00000000-...-00007952987a)."""
        return f'00000000-0000-0000-0000-0000{self.id.lower()}'


@dataclass(frozen=True)
class Hit:
    kind: str
    path: Path
    count: int
    newest: int
    problems: tuple = ()
    family: str = SHARED_FORMAT

    def description(self):
        unit = 'save' if self.count == 1 else 'saves'
        stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.newest))
        summary = f'{self.count} {unit} | Newest: {stamp}' if self.count else 'No readable saves'
        return f'{self.family} | {self.kind} | {summary} | {self.path}' + ''.join(f'\n{p}' for p in self.problems)


def check_cancel(cancelled):
    if cancelled():
        raise ValueError('Cancelled')


def children(path, cancelled):
    try:
        yield from children_strict(path, cancelled)
    except OSError:
        return


def matching(parent, name, cancelled):
    # Windows path spelling can differ on a case-sensitive Linux filesystem.
    for child in children(parent, cancelled):
        if child.name.lower() == name.lower() and child.is_dir():
            yield child


def matching_path(base, parts, cancelled):
    if not parts:
        yield base
        return
    for child in matching(base, parts[0], cancelled):
        yield from matching_path(child, parts[1:], cancelled)


def family_data(base, cancelled):
    # Enumerate each cache or AppData root just once, even on a large prefix.
    for child in children(base, cancelled):
        for _, parts in DATA_PATHS:
            if child.name.lower() == parts[0].lower():
                yield from matching_path(child, parts[1:], cancelled)


def prefix_data(prefix, cancelled):
    for base in (prefix, prefix / 'pfx'):
        for user in children(base / 'drive_c/users', cancelled):
            for local in matching_path(user, ('AppData', 'Local'), cancelled):
                yield from family_data(local, cancelled)


def title_dirs(data, title, cancelled):
    for d in matching(data, title, cancelled):
        yield from matching(d, 'saves', cancelled)


def resolve_all(src, title, cancelled=lambda: False):
    src = src.expanduser().resolve(strict=True)
    if src.name.lower() == 'saves' and re.fullmatch('[0-9a-fA-F]{8}', src.parent.name):
        if src.parent.name.upper() != title:
            raise ValueError(f'Wrong title ID {src.parent.name}; expected {title}')
        return [src]
    hits = set()
    for p in matching(src, 'saves', cancelled):
        if re.fullmatch('[0-9a-fA-F]{8}', src.name) and src.name.upper() != title:
            raise ValueError(f'Wrong title ID {src.name}; expected {title}')
        if src.name.upper() == title:
            hits.add(p.resolve())
    stores = [src, *matching(src, 'data', cancelled), *prefix_data(src, cancelled)]
    if src.name.lower() == 'victoryx':
        stores.extend(matching_path(src, ('game', 'data'), cancelled))
    for data in stores:
        hits.update(p.resolve() for p in title_dirs(data, title, cancelled))
    if not hits:
        raise ValueError(f'No saves for this game under {src}. Choose a prefix, build folder or save folder.')
    return sorted(hits)


def resolve(src, title, cancelled=lambda: False):
    hits = resolve_all(src, title, cancelled)
    if len(hits) > 1:
        raise ValueError('Multiple users or builds; choose a saves folder:\n' + '\n'.join(map(str, hits)))
    return hits[0]


def libraries(home, data_home=None):
    roots = [home / '.steam/steam', home / '.steam/root', home / '.local/share/Steam',
             home / '.var/app/com.valvesoftware.Steam/.local/share/Steam',
             home / '.var/app/com.valvesoftware.Steam/data/Steam']
    if data_home:
        roots.append(data_home / 'Steam')
    for root in roots.copy():
        try:
            vdf = (root / 'steamapps/libraryfolders.vdf').read_text()
        except (OSError, UnicodeError):
            continue
        for path in re.findall(r'"(?:path|\d+)"\s*"(/(?:\\.|[^"\\])*)"', vdf, re.I):
            roots.append(Path(path.replace(r'\\', '\\').replace(r'\"', '"')))
    return dict.fromkeys(roots)


def known(home, env, title, cancelled, game=None, checked=lambda _: None):
    def probe(path):
        check_cancel(cancelled)
        checked(str(path))
        return path

    data_home = Path(env.get('XDG_DATA_HOME') or home / '.local/share')
    for key in DATA_ENV:
        if env.get(key):
            for p in title_dirs(probe(Path(env[key]).expanduser()), title, cancelled):
                yield key, p
    if env.get('VICTORY_HOME'):
        for p in title_dirs(probe(Path(env['VICTORY_HOME']).expanduser() / 'data'), title, cancelled):
            yield 'VICTORY_HOME', p

    bases = [('Linux cache', home / '.cache')]
    for key in ('XDG_CACHE_HOME', 'LOCALAPPDATA'):
        if env.get(key) and Path(env[key]).is_absolute():
            bases.append((key, Path(env[key])))
    if game:
        bases.extend([('Beside the game', game), ('Beside the game', game.parent)])
        for p in title_dirs(probe(game / 'data'), title, cancelled):
            yield 'Beside the game', p
    for kind, base in bases:
        for data in family_data(probe(base), cancelled):
            for p in title_dirs(data, title, cancelled):
                yield kind, p

    def prefixes():
        if env.get('STEAM_COMPAT_DATA_PATH'):
            yield 'Proton', Path(env['STEAM_COMPAT_DATA_PATH'])
        for steam in libraries(home, data_home):
            for app in children(probe(steam / 'steamapps/compatdata'), cancelled):
                yield f'Proton {app.name}', app
        for kind, base in [('Bottles', home / '.local/share/bottles/bottles'),
                           ('Bottles', data_home / 'bottles/bottles'),
                           ('Bottles', home / '.var/app/com.usebottles.bottles/data/bottles/bottles'),
                           ('Lutris', home / 'Games'), ('Heroic', home / 'Games/Heroic/Prefixes'),
                           ('Heroic', home / 'Games/Heroic/Prefixes/default'),
                           ('Wine prefix', home / '.local/share/wineprefixes'),
                           ('Wine prefix', data_home / 'wineprefixes')]:
            for path in children(probe(base), cancelled):
                yield kind, path
        yield 'Wine prefix', home / '.wine'
        if env.get('WINEPREFIX'):
            yield 'Wine prefix', Path(env['WINEPREFIX']).expanduser()

    for kind, prefix in prefixes():
        for data in prefix_data(probe(prefix), cancelled):
            for path in title_dirs(data, title, cancelled):
                yield kind, path


def scan_roots(home):
    roots = [home, Path('/mnt'), Path('/media'), Path('/run/media') / (os.environ.get('USER') or home.name)]
    try:
        lines = Path('/proc/self/mountinfo').read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        mount, _, fs = line.partition(' - ')
        point = Path(re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), mount.split()[4]))
        # The walk stays on one device. Start separately on mounted libraries.
        if fs.split(' ', 1)[0] in ('ntfs', 'ntfs3', 'fuseblk') or point.parent in roots[1:4]:
            roots.append(point)
    return list(dict.fromkeys(roots))


def deep(roots, own, title, progress, cancelled):
    """Bound the walk by depth and device. An inaccessible subtree is not a failed scan."""
    # Below .cache descend only through the known family/title paths, never
    # into shader caches, unrelated applications or their links.
    cache_paths = [tuple(part.lower() for part in (*parts, title, 'saves')) for _, parts in DATA_PATHS]

    def visit(d, level, device, allowed=None):
        if cancelled():
            return
        if d.is_relative_to(own) or d in (Path('/proc'), Path('/sys'), Path('/dev')) or d.name in {'node_modules', '.git'}:
            return
        try:
            if d.is_symlink() or d.lstat().st_dev != device:
                return
            progress(str(d))
            if d.name.lower() == 'saves' and d.parent.name.upper() == title:
                data = d.parent.parent
                install = data.parent
                user = d / '0009000000000001'
                if data_family(data):
                    yield 'Drive scan', d
                elif (data.name.lower() == 'data' and not (install / 'bin').is_symlink()
                      and not (install / 'bin/larp.exe').is_symlink() and (install / 'bin/larp.exe').is_file()):
                    yield 'beside larp', d
                elif not user.is_symlink() and user.is_dir():
                    yield 'Exported saves', d
                return
            # A Proton prefix inside a secondary Steam library can be 16 levels deep.
            if level < 20:
                if d.name == '.cache':
                    allowed = cache_paths
                with os.scandir(d) as entries:
                    for e in entries:
                        if cancelled():
                            return
                        below = None
                        if allowed is not None:
                            below = [parts[1:] for parts in allowed if parts and e.name.lower() == parts[0]]
                            if not below:
                                continue
                        if e.is_dir(follow_symlinks=False):
                            yield from visit(Path(e.path), level + 1, device, below)
        except OSError:
            return

    for root in roots:
        try:
            yield from visit(root, 0, root.lstat().st_dev)
        except OSError:
            continue


def children_strict(path, cancelled):
    with os.scandir(path) as entries:
        for entry in entries:
            check_cancel(cancelled)
            yield Path(entry.path)


def source_trees(selected, src, cancelled):
    # Path equality misses bind mounts. Include the directories a read-only
    # source link can lead the converter into, down to committed versions.
    roots = {selected, src.resolve(strict=True)}
    identities = {tx.ident(p.stat()) for p in roots}
    def visit(path, depth):
        check_cancel(cancelled)
        identity = tx.ident(path.stat())
        if path.is_symlink():
            roots.add(path.resolve(strict=True))
        if identity in identities:
            return
        identities.add(identity)
        if depth:
            for child in children_strict(path, cancelled):
                if child.is_dir():
                    visit(child, depth - 1)
    user = src / '0009000000000001'
    if user.is_dir():
        visit(user, 3)
    return identities, roots


def reject_aliases(root, src, forbidden):
    for path in (root, *root.parents):
        if path.exists() and tx.ident(path.stat()) in forbidden:
            raise ValueError('Source and destination directories overlap')
    for path in (root, root / saves.BACKUPS):
        if path.exists() and tx.ident(path.stat()) in (forbidden | {tx.ident(p.stat()) for p in src.parents}):
            raise ValueError('Source and destination directories overlap')


@dataclass(frozen=True)
class Row:
    label: str
    relative: Path
    newest: int
    error: str


def invoke(binary, action, args, cancelled, fds=()):
    check_cancel(cancelled)
    with subprocess.Popen([binary, '--check', action, *args],
                          pass_fds=fds, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            while True:
                check_cancel(cancelled)
                try:
                    out, err = proc.communicate(timeout=.1)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    if proc.returncode:
        raise ValueError(f'Save converter failed ({proc.returncode}): ' + err.decode(errors='replace').strip())
    return out


class Importer:
    def __init__(self, core):
        self.core = core
        self.title = Title.read(core.paths.game)
        composed = core.compose()
        self.root = core.save_root(composed)
        self.composed = composed
        self.binary, _ = find_runner(core.paths, composed)
        self.destination = self.root / (self.title.stem + '.gamesave')

    def _invoke(self, args, cancelled, fds=()):
        return invoke(self.binary, '--convert-larp-saves', args, cancelled, fds)

    def check_converter(self, cancelled):
        if self._invoke(['--protocol'], cancelled) != (PROTOCOL + '\0').encode():
            raise ValueError('Outdated or broken save converter; rebuild nativ64-run')

    def convert(self, src, stage=None, config=None, overwrite=False, scan=False, inspect=False, cancelled=lambda: False, native=None, fds=()):
        cmd = [self.title.id, src, native or self.destination]
        if stage is not None:
            cmd.extend(['--stage', stage])
        if inspect:
            cmd.append('--inspect')
        if scan:
            cmd.append('--deep')
        if overwrite:
            cmd.append('--overwrite')
        if config is not None:
            for choice in ([config] if isinstance(config, str) else config):
                cmd.extend(['--config', choice])
        fields = self._invoke(cmd, cancelled, fds).decode().split('\0')
        if len(fields) < 2 or fields.pop(0) != PROTOCOL or fields.pop() != '' or len(fields) % 4:
            raise ValueError('Unexpected save converter output; rebuild nativ64-run')
        rows = []
        for label, rel, newest, error in zip(*[iter(fields)] * 4):
            path = Path(rel)
            if not error and not inspect and (path.is_absolute() or '..' in path.parts or path.suffix != '.sav'):
                raise ValueError('Unsafe path from converter')
            rows.append(Row(label, path, int(newest), error))
        return rows

    def discover(self, walk=False, progress=lambda _: None, cancelled=lambda: False, roots=None, folder=None,
                 diagnostic=None):
        paths = self.core.paths
        self.check_converter(cancelled)
        found = set()
        if folder is not None:
            progress(str(folder))
            candidates = (('Chosen folder', p) for p in resolve_all(folder, self.title.id, cancelled))
        elif walk:
            candidates = deep(roots if roots is not None else scan_roots(paths.home), self.root.resolve(),
                              self.title.id, progress, cancelled)
        else:
            candidates = known(paths.home, self.composed.environ(os.environ), self.title.id, cancelled, paths.game, progress)
        for kind, p in candidates:
            if cancelled():
                break
            try:
                path = p.resolve(strict=True)
            except (OSError, RuntimeError) as e:
                (diagnostic or progress)(f'{p}: {e}')
                continue
            if path in found:
                continue
            found.add(path)
            rows = self.convert(path, scan=walk, inspect=True, cancelled=cancelled)
            if rows:
                readable = [r for r in rows if not r.error]
                family = DATA_ENV.get(kind) or data_family(p.parent.parent)
                if kind == 'VICTORY_HOME':
                    family = 'Victory'
                elif kind == 'beside larp':
                    family = 'larp'
                yield Hit(kind, path, len(readable), max((r.newest for r in readable), default=0),
                          tuple(f'{r.label}: {r.error}' for r in rows if r.error), family or SHARED_FORMAT)

    def run(self, source, dry_run=False, overwrite=False, config=None, cancelled=lambda: False):
        if not config:
            # Older default-only trees must land in the provider the game opens here.
            config = [f'default={self.title.config_id}']
        src = resolve(source, self.title.id, cancelled)
        root = self.root
        native = root.resolve()
        selected = source.expanduser().resolve()
        mounts = tx.mount_table()
        sources = tx.mount_aliases(selected, mounts) | tx.mount_aliases(src, mounts)
        if root.is_symlink() or any(a.is_relative_to(b) or b.is_relative_to(a)
                                    for a in tx.mount_aliases(native, mounts) for b in sources):
            raise ValueError('Source and native save trees overlap or the save root is a symlink')
        forbidden, source_roots = source_trees(selected, src, cancelled)
        reject_aliases(root, src, forbidden)
        self.check_converter(cancelled)
        if dry_run:
            return self._install(self.convert(src, config=config, overwrite=overwrite, cancelled=cancelled), overwrite)
        if self.core.run_up():
            raise ValueError('Close the running title before importing saves')
        result = None
        with tx.locked(root, create=True, forbidden=forbidden) as fd, ExitStack() as stack:
            reject_aliases(tx.fdpath(fd), src, forbidden)
            forbidden |= {tx.ident(p.stat()) for p in src.parents}
            title = self.destination.name
            try:
                old = stack.enter_context(tx.opened(title, tx.DIR, fd))
            except FileNotFoundError:
                old = None
            except NotADirectoryError:
                return False, f'Destination: {self.destination}\nNot a directory or a symbolic link; no saves installed.'
            if old is not None and (tx.ident(os.fstat(old)) in forbidden or tx.mount_id(old) != tx.mount_id(fd)):
                raise ValueError('Alias or mount at destination title directory')
            # This workspace can acquire a live directory through RENAME_EXCHANGE.
            # Never give it to TemporaryDirectory or recursively remove it.
            name = Path(tempfile.mkdtemp(prefix='.import-work-', dir=tx.fdpath(fd))).name
            work = stack.enter_context(tx.opened(name, tx.DIR, fd))
            def cleanup():
                nonlocal result
                try:
                    if (tx.fdpath(work) / 'converted').is_dir():
                        shutil.rmtree('converted', dir_fd=work)
                    os.rmdir(name, dir_fd=fd)
                except OSError as e:
                    if result is None:
                        raise
                    result = False, f'{result[1]}\nWorkspace retained: {tx.fdpath(work).readlink()} ({e})'
            stack.callback(cleanup)
            stage = tx.fdpath(work) / 'converted'
            native = tx.fdpath(old) if old is not None else tx.fdpath(work) / 'absent'
            rows = self.convert(src, stage, config=config, overwrite=overwrite, cancelled=cancelled,
                                native=native, fds=(work, old) if old is not None else (work,))
            if self.core.run_up():
                raise ValueError('Close the running title before importing saves')
            result = self._install(rows, overwrite, stage, fd, work, old, forbidden, cancelled, source_roots)
        return result

    def _install(self, rows, overwrite, stage=None, fd=None, work=None, old=None, forbidden=(), cancelled=lambda: False, sources=()):
        root = self.root
        destination = self.destination if old is None else tx.fdpath(old)
        changes, lines = [], []
        added = replaced = kept = 0
        success = True
        for row in rows:
            dest = destination / row.relative
            try:
                if row.error:
                    raise ValueError(row.error)
                if any(p.is_symlink() for p in (dest, *dest.parents) if p.is_relative_to(destination) and not (old is not None and p == destination)):
                    raise ValueError('destination contains a symbolic link')
                exists = dest.exists()
                if exists and not dest.is_file():
                    raise ValueError('not a regular save file')
                if exists and not overwrite:
                    kept += 1
                    lines.append(f'{row.label} -> {self.destination / row.relative}: skipped (exists)')
                elif stage is None:
                    if exists:
                        replaced += 1
                    else:
                        added += 1
                    action = 'overwrite' if exists else 'import'
                    lines.append(f'{row.label} -> {self.destination / row.relative}: would {action}')
                else:
                    changes.append(row)
            except (OSError, ValueError) as e:
                success = False
                lines.append(f'{row.label}: failed ({e})')

        header = f'Destination: {self.destination}\n'
        if stage is None and success and rows:
            header = f'{added} to add, {replaced} to replace, {kept} to keep.\n' + header
        if not success or not changes:
            if not success:
                lines.append('Preflight failed. No saves installed.')
            return success, header + ('\n'.join(lines) or 'No containers found')

        backup = None
        published = False
        old_in_workspace = False
        title = self.destination.name
        workspace = tx.fdpath(work).readlink()
        poll = lambda: check_cancel(cancelled)
        try:
            with ExitStack() as pins, ExitStack() as private:
                tx.mkdir(work, 'next')
                private.callback(shutil.rmtree, 'next', dir_fd=work)
                with tx.opened('next', tx.DIR, work) as new:
                    if old is not None:
                        mount = tx.mount_id(old)
                        for entry in os.listdir(old):
                            tx.copy_item(old, new, entry, mount=mount, forbidden=forbidden,
                                         poll=poll, sync_source=True)
                        os.fsync(old)
                    for row in changes:
                        poll()
                        tx.install_file(new, stage, row.relative, overwrite, poll)
                    os.fsync(new)

                # Restore replaces the whole root. Preserve its other entries too.
                items = saves.live_entries(fd)
                prior = None
                if items:
                    backups = pins.enter_context(saves.backup_parent(fd, items, sources=sources, forbidden=forbidden))
                    name = saves.backup_name('before-import')
                    # Test the actual move while prior is empty. A subvolume can
                    # reject rename even when both directories have one mount ID.
                    probe = '.partial-' + name
                    os.mkdir('prior', 0o700, dir_fd=work)
                    try:
                        tx.publish(work, 'prior', backups, probe, False)
                    except OSError as e:
                        os.rmdir('prior', dir_fd=work)
                        if e.errno != errno.EXDEV:
                            raise
                        backup = saves.copy_backup(fd, backups, items, name, title=title, title_fd=old, poll=poll)
                    else:
                        # Keep the displaced title in the known workspace until
                        # the complete backup can be published in a single move.
                        try:
                            os.rename(probe, 'prior', src_dir_fd=backups, dst_dir_fd=work)
                        except OSError:
                            os.rmdir(probe, dir_fd=backups)  # Still empty.
                            raise
                        private.callback(shutil.rmtree, 'prior', dir_fd=work)
                        prior = pins.enter_context(tx.opened('prior', tx.DIR, work))
                        for item in items:
                            if item != title:
                                tx.copy_item(fd, prior, item, mount=tx.mount_id(fd), forbidden=forbidden, poll=poll)
                        os.fsync(prior)
                os.fsync(work)
                os.fsync(fd)
                if old is not None and not os.path.samestat(os.fstat(old), os.stat(title, dir_fd=fd, follow_symlinks=False)):
                    raise ValueError('Destination moved during import')
                with tx.directory(root) as named:
                    if not os.path.samestat(os.fstat(fd), os.fstat(named)):
                        raise ValueError('Save root moved during import')
                poll()
                # From here onwards neither next nor prior is ever disposable.
                private.pop_all()
                tx.publish(work, 'next', fd, title, old is not None)
                published = True
                old_in_workspace = old is not None
                os.fsync(fd)
                os.fsync(work)
                if old is not None:
                    if not os.path.samestat(os.fstat(old), os.stat('next', dir_fd=work, follow_symlinks=False)):
                        raise ValueError(f'Exchanged directory identity changed; kept {self.destination} and {workspace / "next"}')
                    if prior is not None:
                        os.rename('next', title, src_dir_fd=work, dst_dir_fd=prior)
                        os.fsync(prior)
                    else:
                        original = '.import-original-' + backup.name
                        tx.publish(work, 'next', fd, original, False)
                        old_in_workspace = False
                        lines.append(f'Original directory: {tx.fdpath(fd).readlink() / original}')
                        os.fsync(fd)
                    os.fsync(work)
                if prior is not None:
                    tx.publish(work, 'prior', backups, name, False)
                    old_in_workspace = False
                    backup = tx.fdpath(backups).readlink() / name
                    os.fsync(backups)
                    os.fsync(work)
                lines.extend(f'{row.label}: imported' for row in changes)
        except (OSError, ValueError) as e:
            if old_in_workspace:
                state = f'New saves installed. Previous saves kept in workspace {workspace}'
            else:
                state = 'New saves installed' if published else 'No saves installed'
            lines.append(f'Import failed: {e}. {state}.')
            success = False
        if backup:
            lines.append(f'Backup available to Restore: {backup}')
        return success, header + '\n'.join(lines)
