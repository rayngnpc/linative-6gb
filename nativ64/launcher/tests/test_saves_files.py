"""Saves (backup, restore) and the game-file checks, in temporary folders."""

import errno
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import threading
import unittest

from helpers import TempHome

from nativ64_launcher import checksums, saves, save_fs as tx


class Saves(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        root = self.paths.saves
        (root / "title" / "settings:").mkdir(parents=True)
        (root / "title" / "settings:" / "settings.xml").write_text("one")
        (root / "title.gamesave").mkdir()
        (root / "title.gamesave" / "a.sav").write_bytes(b"save-1")

    def test_photos_are_not_saves(self):
        photos = self.paths.saves / "title.photos"
        photos.mkdir()
        (photos / "photo-20261215-163811.png").write_bytes(b"png")
        self.assertNotIn(photos, saves.top_items(self.paths.saves))
        self.assertFalse(any(e.path.startswith("title.photos") for e in saves.listing(self.paths.saves)))
        snapshot = saves.backup(self.paths.saves, self.paths.backups)
        self.assertFalse((snapshot / "title.photos").exists())
        self.assertTrue((snapshot / "title.gamesave" / "a.sav").exists())
        app, _ = self.core()
        (self.paths.game / "MicrosoftGame.config").write_text(
            '<Game><TitleId>0000ABCD</TitleId><ExecutableList><Executable Name="title.exe"/>'
            '</ExecutableList></Game>')
        with patch.dict(os.environ, self.env, clear=True):
            self.assertEqual(app.photo_dir(), photos)

    def test_backup_syncs_contents_before_publication_and_parent_last(self):
        order = []
        sync = os.fsync
        def observe(fd):
            order.append(os.readlink(tx.fdpath(fd)))
            sync(fd)
        with patch.object(os, 'fsync', side_effect=observe):
            saves.backup(self.paths.saves, self.paths.backups)
        self.assertTrue(any(p.endswith('/a.sav') for p in order))
        self.assertTrue(any('/.partial-' in p and p.endswith('.gamesave') for p in order))
        self.assertEqual(order[-1], str(self.paths.backups))

    def test_backup_parent_sync_error_identifies_published_copy(self):
        sync = os.fsync
        def fail(fd):
            if tx.fdpath(fd).resolve() == self.paths.backups and saves.list_backups(self.paths.backups):
                raise OSError('final sync failed')
            sync(fd)
        with patch.object(os, 'fsync', fail), self.assertRaises(OSError) as caught:
            saves.backup(self.paths.saves, self.paths.backups)
        snapshot, = saves.list_backups(self.paths.backups)
        self.assertIn(str(snapshot[0]), str(caught.exception))

    def test_play_and_backup_refuse_import_lock(self):
        app, _ = self.core()
        from nativ64_launcher.runs import RunError
        with tx.locked(self.paths.saves), patch.dict(os.environ, self.env, clear=True):
            with self.assertRaisesRegex(RunError, 'busy'):
                app.play()
            with self.assertRaisesRegex(BlockingIOError, 'busy'):
                saves.backup(self.paths.saves, self.paths.backups)

    def test_detached_play_wrapper_keeps_effective_root_locked(self):
        app, _ = self.core()  # fake title command
        chosen = self.root / 'drive'
        app.store.set_many({}, extra=f'XDG_DATA_HOME={chosen} FAKE_MODE=hold')
        with patch.dict(os.environ, self.env, clear=True):
            app.play()
        with self.assertRaisesRegex(BlockingIOError, 'busy'):
            with tx.locked(chosen / 'nativ64'):
                self.fail('wrapper released the lock while the fake title was running')

    def test_trusted_home_and_data_links_allow_play_lock_but_root_link_does_not(self):
        physical = self.root / 'var/home/somebody'
        physical.mkdir(parents=True)
        home = self.root / 'home-link'
        home.symlink_to(physical.parent)
        data = self.root / 'xdg-link'
        data.symlink_to(physical)
        for linked in (home / 'user/.local/share', data):
            with tx.locked(linked / 'nativ64', create=True) as fd:
                self.assertTrue(os.path.samestat(os.fstat(fd), (linked.resolve() / 'nativ64').stat()))
        (data / 'root-link').symlink_to(data / 'nativ64')
        with self.assertRaises(NotADirectoryError), tx.locked(data / 'root-link'):
            self.fail('accepted a link at the lock boundary')

    def test_unreadable_alternate_mount_does_not_block_alias_check(self):
        path = self.paths.saves
        table = tx.mount_table()
        with tx.opened(path, tx.DIR) as fd:
            dev, at, point = table[tx.mount_id(fd).split()[-1]]
        blocked = self.root / 'blocked'
        table['extra'] = dev, at / path.relative_to(point), blocked
        stat = Path.stat
        def guarded(p, *a, **k):
            if p == blocked:
                raise PermissionError('unreadable')
            return stat(p, *a, **k)
        with patch.object(Path, 'stat', guarded):
            self.assertIn(path, tx.mount_aliases(path, table))

    def test_manual_backup_allows_separate_mount(self):
        # Feed mountinfo for an independent backup device, leaving the mount
        # identities of the live files alone.
        self.paths.backups.mkdir()
        table = tx.mount_table() | {'other': ('0:999', Path('/'), self.paths.backups)}
        mount = tx.mount_id
        def separate(fd):
            return 'other' if tx.fdpath(fd).readlink() == self.paths.backups else mount(fd)
        with patch.object(tx, 'mount_id', separate), patch.object(tx, 'mount_table', return_value=table):
            self.assertTrue(saves.backup(self.paths.saves, self.paths.backups).is_dir())

    def test_listing_and_backup(self):
        names = [e.path for e in saves.listing(self.paths.saves)]
        self.assertIn("title.gamesave/a.sav", names)
        b = saves.backup(self.paths.saves, self.paths.backups)
        self.assertEqual(b.parent, self.paths.backups)
        self.assertEqual((b / "title.gamesave" / "a.sav").read_bytes(), b"save-1")
        self.assertNotIn("backups", [e.path for e in saves.listing(self.paths.saves)])
        b2 = saves.backup(self.paths.saves, self.paths.backups)
        self.assertNotEqual(b, b2)
        self.assertFalse((b2 / "backups").exists(), "a backup never holds the backups")
        self.assertEqual(len(saves.list_backups(self.paths.backups)), 2)

    def test_restore_backs_up_first_and_replaces(self):
        b = saves.backup(self.paths.saves, self.paths.backups)
        (self.paths.saves / "title.gamesave" / "a.sav").write_bytes(b"save-2")
        (self.paths.saves / "new-thing").write_text("x")
        result = saves.restore(self.paths.saves, self.paths.backups, b, lambda: False)
        self.assertEqual((self.paths.saves / "title.gamesave" / "a.sav").read_bytes(), b"save-1")
        self.assertFalse((self.paths.saves / "new-thing").exists())
        self.assertEqual((result.before / "title.gamesave" / "a.sav").read_bytes(), b"save-2")
        self.assertTrue((result.before / "new-thing").exists())
        self.assertEqual((result.retained / 'new-thing').read_text(), 'x')
        self.assertIn(str(result.retained), saves.recovery_notice(self.paths.saves))
        self.assertNotIn('Partial restore', saves.recovery_notice(self.paths.saves))

    def test_restore_reports_failed_save_root_sync_after_notice_removal(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        (root / 'snapshot-absent').touch()
        removed = False
        sync, unlink = os.fsync, os.unlink
        def observe(path, **kwargs):
            nonlocal removed
            unlink(path, **kwargs)
            if str(path).startswith('.restore-') and not str(path).startswith('.restore-new-'):
                removed = True
        def fail_sync(fd):
            if removed and tx.fdpath(fd).readlink() == root:
                raise OSError('notice sync failed')
            sync(fd)
        with patch.object(os, 'unlink', observe), patch.object(os, 'fsync', fail_sync):
            result = saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertFalse((root / 'snapshot-absent').exists())
        self.assertIn('notice sync failed', result.notice_warning)
        self.assertTrue((result.retained / 'snapshot-absent').exists())

    def test_restore_clears_notices_if_completion_receipt_cannot_be_renamed(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        (root / (saves.PARTIAL_RESTORE + 'earlier')).mkdir()
        rename = os.rename
        def no_receipt(src, dst, **kwargs):
            if dst == saves.COMPLETED_RESTORE:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            rename(src, dst, **kwargs)
        with patch.object(os, 'rename', no_receipt):
            result = saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertNotIn('Partial restore', saves.recovery_notice(root))
        self.assertIn(str(result.retained), saves.recovery_notice(root))

    def test_read_only_cleanup_leaves_completion_unconfirmed(self):
        root = self.paths.saves
        chosen = saves.backup(root, self.paths.backups)
        slot = root / 'title.gamesave/a.sav'
        slot.write_bytes(b'current')
        earlier = saves.backup(root, self.paths.backups, 'before-restore')
        (root / (saves.PARTIAL_RESTORE + earlier.name)).touch()
        rename, unlink = os.rename, os.unlink
        def no_receipt(src, dst, **kwargs):
            if dst == saves.COMPLETED_RESTORE:
                raise OSError(errno.EROFS, 'Read-only file system')
            rename(src, dst, **kwargs)
        def no_removal(name, **kwargs):
            if str(name).startswith('.restore-'):
                raise OSError(errno.EROFS, 'Read-only file system')
            unlink(name, **kwargs)
        with patch.object(os, 'rename', no_receipt), patch.object(os, 'unlink', no_removal):
            result = saves.restore(root, self.paths.backups, chosen, lambda: False)
        self.assertIn('Read-only', result.notice_warning)
        self.assertEqual(slot.read_bytes(), b'save-1')
        notice = saves.recovery_notice(root)
        self.assertIn('could not be confirmed', notice)
        self.assertIn(f'Safety backup: {result.before}', notice.splitlines())
        self.assertIn(f'Safety backup: {earlier}', notice.splitlines())
        self.assertNotIn('Partial restore', notice)
        self.assertNotIn('available to Restore', notice)

        moved = result.before.rename(self.root / 'moved-backup')
        for replacement in ('missing', 'symlink', 'empty'):
            with self.subTest(replacement=replacement):
                if replacement == 'symlink':
                    result.before.symlink_to(moved)
                elif replacement == 'empty':
                    result.before.unlink()
                    result.before.mkdir()
                reopened = subprocess.check_output([sys.executable, '-c',
                    'import sys; from pathlib import Path; from nativ64_launcher import saves; '
                    'print(saves.recovery_notice(Path(sys.argv[1])))', root], text=True, env=self.env)
                self.assertEqual(reopened.splitlines(), [
                    f'Previous saves from restore: {result.retained}',
                    'Restore completion could not be confirmed.',
                    'No usable safety backup was found at the recorded location.',
                    f'Safety backup: {earlier}',
                ])
        saves.restore(root, self.paths.backups, chosen, lambda: False)
        self.assertNotIn('could not be confirmed', saves.recovery_notice(root))

    def test_restore_pins_root_and_snapshot_across_safety_backup(self):
        root = self.paths.saves
        backup = saves.backup(root, self.paths.backups)
        other = self.root / 'elsewhere' / root.name
        other.mkdir(parents=True)
        (other / 'keep').write_text('untouched')
        ancestor = self.root / 'linked-data'
        ancestor.symlink_to(root.parent)
        linked = ancestor / root.name
        slot = Path('title.gamesave/a.sav')
        (root / slot).write_bytes(b'current')
        original = (root / slot).stat()
        copy_backup = saves.copy_backup
        def retarget(*args):
            before = copy_backup(*args)
            backup.rename(backup.with_name('moved'))
            backup.mkdir()
            (backup / 'wrong').touch()
            ancestor.unlink()
            ancestor.symlink_to(other.parent)
            return before
        with patch.object(saves, 'copy_backup', retarget):
            result = saves.restore(linked, linked / 'backups', linked / 'backups' / backup.name, lambda: False)
        self.assertEqual(list(other.iterdir()), [other / 'keep'])
        self.assertEqual((other / 'keep').read_text(), 'untouched')
        self.assertEqual((root / slot).read_bytes(), b'save-1')
        self.assertTrue(os.path.samestat(original, (result.retained / slot).stat()))
        self.assertEqual((result.before / slot).read_bytes(), b'current')

    def test_restore_crash_between_move_loops_reports_displaced_saves(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        (root / 'extra').write_text('current')
        result = subprocess.run([sys.executable, '-c', """
import os, sys
from pathlib import Path
from nativ64_launcher import saves, save_fs as tx
publish = tx.publish
def interrupt(src, *args):
    if tx.fdpath(src).readlink().name.startswith('.restore-new-'):
        os._exit(42)
    return publish(src, *args)
tx.publish = interrupt
root, backup = map(Path, sys.argv[1:])
saves.restore(root, backup.parent, backup, lambda: False)
""", root, b], env=self.env | {'PYTHONPATH': str(Path(saves.__file__).resolve().parents[1])})
        self.assertEqual(result.returncode, 42)
        old, = root.glob('.restore-old-*')
        self.assertEqual((old / 'extra').read_text(), 'current')
        self.assertIn(str(old), saves.recovery_notice(root))

    def test_restore_rejects_mounts_in_live_or_snapshot_before_moves(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        mount = tx.mount_id
        for base in (root, b):
            nested = base / 'title/settings:'
            def separate(fd):
                return 'other' if tx.fdpath(fd).readlink() == nested else mount(fd)
            with patch.object(tx, 'mount_id', separate), self.assertRaisesRegex(ValueError, 'Mount'):
                saves.restore(root, self.paths.backups, b, lambda: False)
            self.assertFalse(list(root.glob('.restore-old-*')))
            self.assertEqual((root / 'title/settings:/settings.xml').read_text(), 'one')

    def test_restore_refuses_reserved_entries_and_linked_snapshot(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        link = self.paths.backups / 'link'
        link.symlink_to(b)
        with self.assertRaises(NotADirectoryError):
            saves.restore(root, self.paths.backups, link, lambda: False)
        (b / 'backups').mkdir()
        with self.assertRaisesRegex(saves.RestoreRefused, 'reserved'):
            saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertFalse(list(root.glob('.restore-old-*')))

    def test_restore_publishes_read_only_slot_without_changing_snapshot_mode(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        slot = Path('title.gamesave')
        (root / slot / 'a.sav').write_bytes(b'current')
        (b / slot).chmod(0o555)
        saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertEqual((root / slot / 'a.sav').read_bytes(), b'save-1')
        self.assertEqual((b / slot).stat().st_mode & 0o777, 0o555)

    def test_restore_drive_rejects_all_no_replace_moves(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        originals = {p: p.stat() for p in saves.top_items(root)}
        for code in (errno.EOPNOTSUPP, errno.EINVAL):
            with self.subTest(code=code):
                def reject(src, name, dst, target, exists):
                    self.assertFalse(exists)
                    raise OSError(code, os.strerror(code))
                with patch.object(tx, 'publish', side_effect=reject) as move, self.assertRaises(OSError) as caught:
                    saves.restore(root, self.paths.backups, b, lambda: False)
                for path, original in originals.items():
                    self.assertTrue(os.path.samestat(path.stat(), original))
                move.assert_called_once()
                self.assertEqual(list(root.glob('.restore-old-*')), [])
                self.assertIn('No current saves were moved', str(caught.exception))
                self.assertIn(os.strerror(code), str(caught.exception))

    def test_restore_undoes_partial_displacement(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        settings = root / 'title/settings:/settings.xml'
        original = settings.stat()
        publish = tx.publish
        def fail_second(src, name, *args):
            if tx.fdpath(src).readlink() == root and name == 'title.gamesave':
                raise OSError('injected move failure')
            return publish(src, name, *args)
        with patch.object(tx, 'publish', fail_second), self.assertRaisesRegex(OSError, 'injected') as caught:
            saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertTrue(os.path.samestat(settings.stat(), original))
        self.assertEqual(list(root.glob('.restore-old-*')), [])
        self.assertNotIn('.restore-old-', str(caught.exception))
        self.assertEqual(saves.recovery_notice(root), '')

    def test_partial_publication_notice_survives_reopen(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        slot = 'a-snapshot-only-slot'
        (b / slot).write_bytes(b'snapshot')
        original = (root / 'title').stat()
        publish = tx.publish
        def fail_second(src, name, *args):
            if tx.fdpath(src).readlink().name.startswith('.restore-new-') and name != slot:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            return publish(src, name, *args)
        with patch.object(tx, 'publish', fail_second), self.assertRaises(OSError):
            saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertEqual((root / slot).read_bytes(), b'snapshot')
        self.assertTrue(os.path.samestat((root / 'title').stat(), original))
        self.assertEqual(list(root.glob('.restore-old-*')), [])
        before, = self.paths.backups.glob('*-before-restore')
        notice = subprocess.check_output([sys.executable, '-c',
            'import sys; from pathlib import Path; from nativ64_launcher import saves; '
            'print(saves.recovery_notice(Path(sys.argv[1])))', root], text=True, env=self.env)
        self.assertIn('partial restore', notice.lower())
        self.assertIn(str(before), notice)

    def test_restoring_named_backup_retires_partial_not_retained_notices(self):
        root = self.paths.saves
        before = saves.backup(root, self.paths.backups, 'before-restore')
        (root / (saves.PARTIAL_RESTORE + before.name)).mkdir()
        (root / (saves.PARTIAL_RESTORE + 'empty')).mkdir()
        old = root / '.restore-old-earlier'
        old.mkdir()
        (old / 'original').write_text('keep')
        (root / 'snapshot-only-slot').touch()
        saves.restore(root, self.paths.backups, before, lambda: False)
        self.assertFalse((root / 'snapshot-only-slot').exists())
        self.assertNotIn('Partial restore', saves.recovery_notice(root))
        self.assertIn(str(old), saves.recovery_notice(root))
        self.assertEqual((old / 'original').read_text(), 'keep')

    def test_invalid_completion_marker_preserves_partial_restore(self):
        root = self.paths.saves
        before = saves.backup(root, self.paths.backups, 'before-restore')
        partial = root / (saves.PARTIAL_RESTORE + before.name)
        partial.mkdir()
        receipt = root / saves.COMPLETED_RESTORE
        expected = saves.recovery_notice(root)
        self.assertIn(f'Backup available to Restore: {before}', expected)
        for kind in ('directory link', 'file link', 'directory', 'fifo'):
            with self.subTest(kind=kind):
                if kind == 'directory':
                    receipt.mkdir()
                elif kind == 'fifo':
                    os.mkfifo(receipt)
                else:
                    receipt.symlink_to(before if kind == 'directory link' else before / 'title.gamesave/a.sav')
                self.assertEqual(saves.recovery_notice(root), expected)
                original = receipt.lstat()
                with self.assertRaises(OSError):
                    saves.restore(root, self.paths.backups, before, lambda: False)
                self.assertTrue(os.path.samestat(original, receipt.lstat()))
                self.assertTrue(partial.is_dir())
                self.assertEqual(list(self.paths.backups.iterdir()), [before])
                if kind == 'directory':
                    receipt.rmdir()
                else:
                    receipt.unlink()

    def test_partial_notice_tracks_safety_backup_availability(self):
        root = self.paths.saves
        before = saves.backup(root, self.paths.backups, 'before-restore')
        (root / (saves.PARTIAL_RESTORE + before.name)).mkdir()
        self.assertIn(f'Backup available to Restore: {before}', saves.recovery_notice(root))
        moved = before.rename(self.root / 'offline-backup')
        notice = saves.recovery_notice(root)
        self.assertIn(str(before), notice)
        self.assertIn('not found', notice)
        self.assertNotIn('available to Restore', notice)
        before.symlink_to(moved)  # Restore does not accept a link in place of the snapshot.
        self.assertNotIn('available to Restore', saves.recovery_notice(root))
        before.unlink()
        moved.rename(before)
        self.assertIn(f'Backup available to Restore: {before}', saves.recovery_notice(root))

    def test_partial_notice_does_not_offer_ineligible_backup(self):
        root = self.paths.saves
        before = self.paths.backups / 'safety-before-restore'
        before.mkdir(parents=True)
        (root / (saves.PARTIAL_RESTORE + before.name)).touch()
        for entry in (None, 'backups', '.restore-old-slot', '.import-work-slot'):
            with self.subTest(entry=entry):
                if entry:
                    (before / entry).touch()
                with self.assertRaises(saves.RestoreRefused):
                    saves.restore(root, self.paths.backups, before, lambda: False)
                notice = saves.recovery_notice(root)
                self.assertIn(str(before), notice)
                self.assertNotIn('available to Restore', notice)
                self.assertIn('cannot be used', notice)
                if entry:
                    (before / entry).unlink()

    def test_guide_qualifies_the_before_restore_instruction(self):
        guide = Path(__file__).resolve().parents[2] / 'docs' / 'launcher.md'
        instructions = guide.read_text().split('## Saves page', 1)[1].split('### Import', 1)[0]
        self.assertIn('If the save folder previously contained saves, choose the `before-restore` backup',
                      ' '.join(instructions.split()))

    def test_partial_publication_into_empty_root_has_no_safety_backup(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        for item in saves.top_items(root):
            item.rename(self.root / item.name)
        publish = tx.publish
        def fail_second(src, name, *args):
            if name == 'title.gamesave':
                raise OSError('injected move failure')
            return publish(src, name, *args)
        with patch.object(tx, 'publish', fail_second), self.assertRaisesRegex(OSError, 'injected'):
            saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertTrue((root / 'title').is_dir())
        self.assertEqual(list(self.paths.backups.iterdir()), [b])
        self.assertIn('empty before restore', saves.recovery_notice(root))

    def test_failed_restore_returns_vacant_slot_and_keeps_conflicting_entry(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        slot = Path('title.gamesave/a.sav')
        original = (root / slot).stat()
        conflict = root / 'title'
        publish = tx.publish
        sync = os.fsync
        synced = set()
        def observe(fd):
            if conflict.exists() and not list(conflict.iterdir()) and (root / slot).exists():
                synced.add(tx.fdpath(fd).readlink())
            sync(fd)
        def fail_stage(src, *args):
            if tx.fdpath(src).readlink().name.startswith('.restore-new-'):
                conflict.mkdir()  # Even an empty directory must not be overwritten.
                raise OSError('injected move failure')
            return publish(src, *args)
        with patch.object(tx, 'publish', fail_stage), patch.object(os, 'fsync', observe), self.assertRaises(OSError) as caught:
            saves.restore(root, self.paths.backups, b, lambda: False)
        old, = root.glob('.restore-old-*')
        before, = self.paths.backups.glob('*-before-restore')
        self.assertIn(str(old), saves.recovery_notice(root))
        self.assertEqual(synced, {root, old})
        self.assertIn(str(old), str(caught.exception))
        self.assertIn(str(before), str(caught.exception))
        self.assertEqual(list(conflict.iterdir()), [])
        self.assertEqual((old / conflict.name / 'settings:/settings.xml').read_text(), 'one')
        self.assertTrue(os.path.samestat((root / slot).stat(), original))

    def test_partial_displacement_syncs_retention_when_rollback_is_blocked(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        first = root / 'title'
        original = first.stat()
        publish, sync = tx.publish, os.fsync
        synced = []
        def block_return(src, name, *args):
            if tx.fdpath(src).readlink() == root:
                if name != first.name:
                    raise PermissionError('second displacement failed')
                publish(src, name, *args)
                first.write_text('conflict')
            else:
                publish(src, name, *args)
        def fail_first_sync(fd):
            if first.is_file():
                synced.append(tx.fdpath(fd).readlink())
                if len(synced) == 1:
                    raise OSError('directory sync failed')
            sync(fd)
        with patch.object(tx, 'publish', block_return), patch.object(os, 'fsync', fail_first_sync), self.assertRaises(OSError) as caught:
            saves.restore(root, self.paths.backups, b, lambda: False)
        old, = root.glob('.restore-old-*')
        before, = self.paths.backups.glob('*-before-restore')
        self.assertCountEqual(synced, [root, old])
        self.assertTrue(os.path.samestat((old / first.name).stat(), original))
        self.assertEqual(first.read_text(), 'conflict')
        for detail in ('second displacement failed', 'directory sync failed', str(old), str(before)):
            self.assertIn(detail, str(caught.exception))

    def test_rollback_sync_error_identifies_safety_backup(self):
        root = self.paths.saves
        b = saves.backup(root, self.paths.backups)
        publish, sync = tx.publish, os.fsync
        rolled_back = False
        def fail_stage(src, *args):
            nonlocal rolled_back
            source = tx.fdpath(src).readlink()
            if source.name.startswith('.restore-new-'):
                raise OSError('stage failed')
            publish(src, *args)
            if source.name.startswith('.restore-old-'):
                rolled_back = True
        synced = set()
        def fail_sync(fd):
            if rolled_back:
                path = tx.fdpath(fd).readlink()
                synced.add(path)
                if path == root:
                    raise OSError('live sync failed')
            sync(fd)
        with patch.object(tx, 'publish', fail_stage), patch.object(os, 'fsync', fail_sync), self.assertRaises(OSError) as caught:
            saves.restore(root, self.paths.backups, b, lambda: False)
        self.assertIn(root, synced)
        self.assertTrue(any(p.name.startswith('.restore-old-') for p in synced))
        before, = self.paths.backups.glob('*-before-restore')
        for detail in ('stage failed', 'live sync failed', str(before)):
            self.assertIn(detail, str(caught.exception))

    def test_restore_refused_while_a_run_is_up(self):
        b = saves.backup(self.paths.saves, self.paths.backups)
        (self.paths.saves / "title.gamesave" / "a.sav").write_bytes(b"save-2")
        with self.assertRaises(saves.RestoreRefused):
            saves.restore(self.paths.saves, self.paths.backups, b, lambda: True)
        self.assertEqual((self.paths.saves / "title.gamesave" / "a.sav").read_bytes(), b"save-2")
        self.assertEqual(len(saves.list_backups(self.paths.backups)), 1)

    def test_restore_takes_only_backups(self):
        with self.assertRaises(saves.RestoreRefused):
            saves.restore(self.paths.saves, self.paths.backups, self.root, lambda: False)


class Files(TempHome):
    def setUp(self):
        super().setUp()
        self.game = self.fake_game()
        (self.game / "sub").mkdir()
        self.files = {"a.bin": b"alpha", "sub/b.dll": b"beta" * 1000, "c.rpf": b"gamma"}
        for name, data in self.files.items():
            (self.game / name).write_bytes(data)

    def write_list(self, extra=""):
        lines = ["# a comment", ""]
        for name, data in self.files.items():
            lines.append(f"{hashlib.sha256(data).hexdigest()} {len(data)} {name.replace('/', chr(92))}")
        path = self.root / "list.txt"
        path.write_text("\n".join(lines) + "\n" + extra)
        return path

    def test_parse(self):
        entries, errors = checksums.parse(self.write_list("nonsense line\n" + "0" * 64 + " 1 ../escape\n"))
        self.assertEqual([e.path for e in entries], ["a.bin", "sub/b.dll", "c.rpf"])
        self.assertEqual(len(errors), 2)

    def test_quick_and_full(self):
        entries, _ = checksums.parse(self.write_list())
        self.assertTrue(all(r.status == "ok" for r in checksums.quick(self.game, entries)))
        (self.game / "c.rpf").write_bytes(b"gammA")  # same size, other bytes
        (self.game / "a.bin").unlink()
        quick = {r.path: r.status for r in checksums.quick(self.game, entries)}
        self.assertEqual(quick, {"a.bin": "missing", "sub/b.dll": "ok", "c.rpf": "ok"})
        seen = []
        full = checksums.full(self.game, entries, lambda d, t, p: seen.append((d, t)))
        self.assertEqual({r.path: r.status for r in full}, {"a.bin": "missing", "sub/b.dll": "ok", "c.rpf": "hash"})
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertIn("1 missing, 1 hash", checksums.summary(full, len(entries)))

    def test_cancel(self):
        entries, _ = checksums.parse(self.write_list())
        stop = threading.Event()
        stop.set()
        self.assertEqual(checksums.full(self.game, entries, None, stop), [])


if __name__ == "__main__":
    unittest.main()
