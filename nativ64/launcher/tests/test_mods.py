"""Mods built on VISE: the Mods page's settings, what the launcher reads from a VISE folder, the run's
variable, and the log zip's mod files."""

import io
import json
import os
import zipfile
from pathlib import Path

from helpers import TempHome

from nativ64_launcher import cli, compose, mods, wear_pictures, ziplogs
from nativ64_launcher.core import Core


def linux_bundle(root: Path, version: str = "0.7.1") -> Path:
    folder = root / "VISE-Linux-Runner-Bundle"
    (folder / "plugins" / ".disabled").mkdir(parents=True)
    (folder / "scripts" / ".disabled").mkdir(parents=True)
    os.chmod(folder, 0o755)
    (folder / mods.CORE).write_bytes(b"\x7fELF")
    os.chmod(folder / mods.CORE, 0o755)
    (folder / mods.MANIFEST).write_text(json.dumps({
        "schema": "vise.bundle_manifest.v1", "version": version, "platform": "linux-x64",
        "target_build": "1.0.2.1", "abi": "1.7", "entry_proxy": mods.CORE, "core_library": mods.CORE}))
    (folder / "plugins" / "libvise-luau.so").write_bytes(b"\x7fELF")
    (folder / "plugins" / ".disabled" / "libold.so").write_bytes(b"\x7fELF")
    (folder / "plugins" / "readme.txt").write_text("not a plugin\n")
    (folder / "scripts" / "hello.luau").write_text("print('hi')\n")
    (folder / "scripts" / ".disabled" / "off.luau").write_text("print('off')\n")
    return folder


def shipped_vise(repo: Path, version: str = "0.7.1", build: str = "") -> Path:
    """What tools/mods/build-mods.sh leaves beside the runner."""
    root = (repo / "target/larp/release/mods")
    folder = root / "vise"
    (folder / "plugins").mkdir(parents=True, exist_ok=True)
    (folder / "profiles").mkdir(exist_ok=True)
    (folder / "scripts").mkdir(exist_ok=True)
    (folder / mods.CORE).write_bytes(b"\x7fELF" + version.encode() + build.encode())
    os.chmod(folder / mods.CORE, 0o755)
    (folder / "plugins" / "libvise-luau.so").write_bytes(b"\x7fELF" + version.encode())
    (folder / "profiles" / "1.0.2.1.json").write_text("{}")
    (folder / "vise.ini").write_text("[vise]\nlog_level = info\n")
    (folder / mods.MANIFEST).write_text(json.dumps({
        "schema": "vise.bundle_manifest.v1", "version": version, "platform": "linux-x64", "target_build": "1.0.2.1"}))
    (root / mods.SHIPPED_INDEX).write_text(json.dumps([{"name": "vise", "title": "VISE", "version": version,
                                                         "upstream": "u", "commit": "c" + version}
                                                        | ({"build": build} if build else {})]))
    return folder


def shipped_wear(repo: Path, version: str = "0.2.1") -> None:
    """Villain Wear and NSFWear beside the runner, added to bundled.json."""
    root = repo / "target/larp/release/mods"
    for name, lib in ((mods.WEAR, "libvillain_wear.so"), (mods.NSFWEAR, "libnsfwear.so")):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "mod.toml").write_text(f'library = "{lib}"\n')
        (folder / lib).write_bytes(b"\x7fELF" + version.encode())
    index = root / mods.SHIPPED_INDEX
    entries = json.loads(index.read_text()) if index.is_file() else []
    entries = [e for e in entries if e["name"] not in (mods.WEAR, mods.NSFWEAR)]
    entries += [{"name": mods.WEAR, "title": "Villain Wear", "version": version, "upstream": "u", "commit": "w" + version},
                {"name": mods.NSFWEAR, "title": "NSFWear", "version": "0.1.0", "upstream": "u", "commit": "n"}]
    index.write_text(json.dumps(entries))


def archive(path: Path, members: dict[str, bytes], links: tuple[str, ...] = ()) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
        for name in links:
            info = zipfile.ZipInfo(name)
            info.external_attr = (0o120777 << 16)
            z.writestr(info, "/etc/passwd")
    return path


def pictures_archive(path: Path, pack: bool = True) -> str:
    """An archive laid out like villain-wear-assets' (one top folder), with members that must not be unpacked.
    Its SHA-256."""
    import hashlib
    import tarfile
    top = "villain-wear-assets-c0ffee"
    cut = f"{top}/{wear_pictures.DIR}"
    files = {f"{top}/README.md": b"readme", f"{top}/villain-wear-meshpatch/a-mr1.bin": b"mesh",
             f"{cut}/{wear_pictures.INDEX}": b"# header\na\t1\nb\t2\nc\t3\n", f"{cut}/cutout-map.tsv": b"map",
             f"{cut}/.hidden": b"no", f"{cut}/../../evil": b"no", f"{cut}/sub/deep.bin": b"no"}
    if pack:
        files[f"{cut}/{wear_pictures.PACK}"] = b"VWCPACK1" + b"x" * 100
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo(f"{cut}/link.tsv")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_fetch(archive: Path):
    def fetch(dest: Path, progress, cancelled) -> None:
        data = archive.read_bytes()
        dest.write_bytes(data)
        progress(len(data), len(data))
    return fetch


class Settings(TempHome):
    def test_off_with_no_file_and_written_private(self):
        self.assertFalse(mods.read(self.paths.config).on)
        self.assertIsNone(mods.enabled_folder(self.paths.config))
        folder = linux_bundle(self.root)
        mods.write(self.paths.config, {"vise_dir": str(folder)})
        self.assertIsNone(mods.enabled_folder(self.paths.config), "a folder alone loads nothing")
        mods.write(self.paths.config, {"vise_on": True})
        self.assertEqual(mods.enabled_folder(self.paths.config), folder)
        self.assertEqual(os.stat(self.paths.config / mods.FILE).st_mode & 0o777, 0o600)

    def test_a_newer_file_keeps_mods_off_and_unchanged(self):
        self.paths.config.mkdir(parents=True, exist_ok=True)
        (self.paths.config / mods.FILE).write_text(json.dumps({"version": 9, "vise_on": True, "vise_dir": "/x"}))
        s = mods.read(self.paths.config)
        self.assertFalse(s.on)
        self.assertIn("newer launcher", s.note)
        with self.assertRaises(mods.ModsError):
            mods.write(self.paths.config, {"vise_on": False})


class Bundle(TempHome):
    def test_a_linux_bundle_lists_its_plugins_and_scripts(self):
        b = mods.inspect(linux_bundle(self.root))
        self.assertTrue(b.usable, b.problems)
        self.assertEqual((b.version, b.platform, b.target_build), ("0.7.1", "linux-x64", "1.0.2.1"))
        self.assertEqual([(i.kind, i.name, i.on) for i in b.items],
                         [("plugins", "libvise-luau.so", True), ("plugins", "libold.so", False),
                          ("scripts", "hello.luau", True), ("scripts", "off.luau", False)])

    def test_the_windows_bundle_is_refused_with_what_to_get(self):
        folder = self.root / "win"
        folder.mkdir()
        (folder / "xinput1_4.dll").write_bytes(b"MZ")
        b = mods.inspect(folder)
        self.assertFalse(b.usable)
        self.assertIn("Linux-Runner-Bundle", b.problems[0])

    def test_a_folder_without_the_library_or_writable_by_anyone_is_refused(self):
        empty = self.root / "empty"
        empty.mkdir()
        self.assertIn(mods.CORE, mods.inspect(empty).problems[0])
        folder = linux_bundle(self.root)
        os.chmod(folder / mods.CORE, 0o777)
        self.assertTrue(any("anyone" in p for p in mods.inspect(folder).problems))
        os.chmod(folder / mods.CORE, 0o755)
        self.assertTrue(any("another user" in p for p in mods.inspect(folder, uid=os.getuid() + 1).problems))

    def test_windows_plugins_and_another_build_are_noted(self):
        folder = linux_bundle(self.root)
        (folder / "plugins" / "menu.asi").write_bytes(b"MZ")
        data = json.loads((folder / mods.MANIFEST).read_text())
        data["target_build"] = "1.0.3.0"
        (folder / mods.MANIFEST).write_text(json.dumps(data))
        b = mods.inspect(folder)
        self.assertTrue(b.usable)
        self.assertTrue(any("menu.asi" in n for n in b.notes))
        self.assertTrue(any("1.0.3.0" in n for n in b.notes))

    def test_toggle_moves_in_and_out_of_disabled_and_refuses_the_rest(self):
        folder = linux_bundle(self.root)
        mods.toggle(folder, "scripts", "hello.luau", False)
        self.assertTrue((folder / "scripts" / ".disabled" / "hello.luau").is_file())
        mods.toggle(folder, "plugins", "libold.so", True)
        self.assertTrue((folder / "plugins" / "libold.so").is_file())
        for kind, name in (("scripts", "../x.luau"), ("plugins", "readme.txt"), ("saves", "a.so"),
                           ("scripts", "missing.luau")):
            with self.assertRaises(mods.ModsError, msg=name):
                mods.toggle(folder, kind, name, True)
        # never over another file of the same name
        (folder / "scripts" / "hello.luau").write_text("a new copy\n")
        with self.assertRaises(mods.ModsError):
            mods.toggle(folder, "scripts", "hello.luau", True)

    def test_run_problem_reads_the_runners_lines(self):
        log = ("nativ64-mods: VISE started from /x\n"
               "nativ64-mods: VISE active: 2 plugins loaded, 0 failed, Luau scripts watched\n")
        self.assertIsNone(mods.run_problem(log))
        self.assertEqual(mods.run_problem("nativ64-mods: VISE not started: no libvise_core.so\n"),
                         "VISE not started: no libvise_core.so")


class Run(TempHome):
    def test_the_run_gets_the_folder_only_with_mods_on(self):
        folder = linux_bundle(self.root)
        core = Core(self.paths)
        self.assertNotIn(mods.VAR, core.compose().set)
        mods.write(self.paths.config, {"vise_dir": str(folder), "vise_on": True})
        self.paths.vise = mods.enabled_folder(self.paths.config)
        c = core.compose()
        self.assertEqual(c.set[mods.VAR], str(folder))
        self.assertEqual(c.source[mods.VAR], "mods")

    def test_vise_off_runs_villain_wear_alone(self):
        mods.write(self.paths.config, {"vise_on": True, "vise_source": mods.NONE, "wear": mods.WEAR_ON})
        self.assertIsNone(mods.enabled_folder(self.paths.config, self.root / "own"))
        self.assertEqual(mods.wear_mods(self.paths.config), [mods.WEAR])
        self.paths.vise = mods.enabled_folder(self.paths.config, self.root / "own")
        self.paths.wear = mods.wear_mods(self.paths.config)
        c = Core(self.paths).compose()
        self.assertNotIn(mods.VAR, c.set)
        self.assertEqual(c.set[mods.PENGVIN_MODS_VAR], mods.WEAR)

    def test_a_missing_folder_warns_and_a_preloaded_copy_is_noted(self):
        self.paths.vise = self.root / "gone"
        c = compose.compose(self.paths, Core(self.paths).table, {}, "LD_PRELOAD=/opt/vise/libvise_core.so")
        self.assertTrue(any("missing" in w for w in c.warnings))
        self.assertTrue(any("LD_PRELOAD" in n for n in c.notes))

    def test_prepare_never_loads_mods(self):
        from nativ64_launcher import prepare
        src = Path(prepare.__file__).read_text()
        self.assertIn('env.pop("NATIV64_VISE_DIR", None)', src)

    def test_play_note_when_mods_did_not_start(self):
        core = Core(self.paths)
        run = self.paths.runs / "nativ64-run-AAAAAA"
        run.mkdir(parents=True)
        (run / "title.log").write_text("nativ64-mods: VISE not started: the library x can be written by anyone\n")
        self.assertIn("VISE not started", core.mods_note())
        self.assertIn("Mods page", core.mods_note())


class LogZip(TempHome):
    def test_a_modded_run_carries_the_mod_list_and_vise_log_masked(self):
        folder = linux_bundle(self.root)
        (folder / mods.LOG).write_text(f"[INFO] libvise_core.so bootstrap started; root={self.home}/vise\n")
        run = self.paths.state / "nativ64-run-CCCCCC"
        run.mkdir(parents=True)
        (run / "title.log").write_text("exit 0\n")
        (run / "run.env").write_text(f"{mods.VAR}={folder}\n")
        out = io.StringIO()
        self.assertEqual(cli.main(["--zip-logs"], core=Core(self.paths), out=out), 0, out.getvalue())
        with zipfile.ZipFile(self.paths.state / "nativ64-run-CCCCCC-logs.zip") as z:
            listed = z.read(ziplogs.MODS_LIST).decode()
            log = z.read(ziplogs.MODS_LOG).decode()
        self.assertIn("on  hello.luau", listed)
        self.assertIn("off libold.so", listed)
        self.assertIn("version: 0.7.1", listed)
        self.assertNotIn(str(self.home), log)

    def test_a_plain_run_has_no_mod_files(self):
        run = self.paths.state / "nativ64-run-DDDDDD"
        run.mkdir(parents=True)
        (run / "title.log").write_text("exit 0\n")
        (run / "run.env").write_text("NATIV64_D3D12=vkx\n")
        self.assertEqual(ziplogs.mod_members(run), [])


class Shipped(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.paths.repo = self.root / "repo"
        self.core = Core(self.paths)
        self.own = mods.mods_home(self.paths.data) / "vise"

    def test_turned_on_the_included_vise_is_set_up_and_refreshed_keeping_the_players_files(self):
        self.assertEqual(mods.read(self.paths.config).source, mods.BUNDLED)
        shipped_vise(self.paths.repo)
        self.assertEqual(self.core.install_mods(), "", "off: nothing to do")
        self.assertFalse(self.own.exists())
        mods.write(self.paths.config, {"vise_on": True})
        self.assertEqual(mods.enabled_folder(self.paths.config, mods.mods_home(self.paths.data)), self.own)
        self.assertEqual(self.core.install_mods(), "")
        self.assertEqual((self.own / mods.CORE).read_bytes(), b"\x7fELF0.7.1")
        self.assertTrue(mods.inspect(self.own).usable)
        # The player's changes: settings, a script, the Luau plugin off.
        (self.own / "vise.ini").write_text("[vise]\nlog_level = debug\n")
        (self.own / "scripts" / "mine.luau").write_text("print(1)\n")
        mods.toggle(self.own, "plugins", "libvise-luau.so", False)
        self.assertFalse(mods.install(mods.shipped(self.paths.runner_binary)["vise"], self.own), "same version")
        shipped_vise(self.paths.repo, "0.8.0")
        self.core.install_mods()
        self.assertEqual((self.own / mods.CORE).read_bytes(), b"\x7fELF0.8.0")
        self.assertIn("debug", (self.own / "vise.ini").read_text())
        self.assertTrue((self.own / "scripts" / "mine.luau").is_file())
        self.assertEqual((self.own / "plugins" / ".disabled" / "libvise-luau.so").read_bytes(), b"\x7fELF0.8.0")
        self.assertFalse((self.own / "plugins" / "libvise-luau.so").exists())
        # A new build of the same version (a build fix) is copied again; the same build is not.
        shipped_vise(self.paths.repo, "0.8.0", "tlsdesc")
        self.assertTrue(mods.install(mods.shipped(self.paths.runner_binary)["vise"], self.own), "new build")
        self.assertEqual((self.own / mods.CORE).read_bytes(), b"\x7fELF0.8.0tlsdesc")
        self.assertFalse(mods.install(mods.shipped(self.paths.runner_binary)["vise"], self.own), "same build")

    def test_without_an_included_vise_it_says_so(self):
        mods.write(self.paths.config, {"vise_on": True})
        self.assertIn("built without VISE", self.core.install_mods())

    def test_play_sets_it_up(self):
        shipped_vise(self.paths.repo)
        mods.write(self.paths.config, {"vise_on": True})
        from unittest.mock import patch
        with patch.object(Core, "run_compose", side_effect=RuntimeError("stop here")):
            with self.assertRaises(RuntimeError):
                self.core.play()
        self.assertTrue((self.own / mods.CORE).is_file())

    def test_adding_and_removing_mods(self):
        shipped_vise(self.paths.repo)
        mods.write(self.paths.config, {"vise_on": True})
        self.core.install_mods()
        script = self.root / "dl" / "emotes.luau"
        script.parent.mkdir()
        script.write_text("print('emotes')\n")
        self.assertEqual(mods.add(self.own, script), ["scripts/emotes.luau"])
        fake = self.root / "dl" / "fake.so"
        fake.write_text("not a library")
        with self.assertRaisesRegex(mods.ModsError, "not a Linux library"):
            mods.add(self.own, fake)
        good = archive(self.root / "dl" / "pack.zip", {
            "Pack-1.0/README.md": b"hi", "Pack-1.0/plugins/libpack.so": b"\x7fELFpack",
            "Pack-1.0/scripts/pack/main.luau": b"print('pack')", "Pack-1.0/scripts/pack/data.json": b"{}",
            "../../escape.luau": b"x"})
        added = mods.add(self.own, good)
        self.assertEqual(sorted(added), ["plugins/libpack.so", "scripts/pack/data.json", "scripts/pack/main.luau"],
                         "the readme and a member reaching outside are left out")
        self.assertFalse((self.root / "escape.luau").exists())
        self.assertTrue(os.access(self.own / "plugins" / "libpack.so", os.X_OK))
        with self.assertRaisesRegex(mods.ModsError, "link"):
            mods.add(self.own, archive(self.root / "dl" / "link.zip", {"scripts/a.luau": b"x"},
                                       links=("plugins/evil.so",)))
        with self.assertRaisesRegex(mods.ModsError, "VISE build or a Windows mod"):
            mods.add(self.own, archive(self.root / "dl" / "vise.zip", {"libvise_core.so": b"\x7fELF",
                                                                         "plugins/x.so": b"\x7fELF"}))
        with self.assertRaisesRegex(mods.ModsError, "no plugins"):
            mods.add(self.own, archive(self.root / "dl" / "none.zip", {"README.md": b"x"}))
        mods.remove(self.own, "plugins", "libpack.so")
        self.assertFalse((self.own / "plugins" / "libpack.so").exists())
        mods.toggle(self.own, "scripts", "emotes.luau", False)
        mods.remove(self.own, "scripts", "emotes.luau")
        self.assertFalse((self.own / "scripts" / ".disabled" / "emotes.luau").exists())
        with self.assertRaises(mods.ModsError):
            mods.remove(self.own, "scripts", "../x.luau")


class Wear(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.paths.repo = self.root / "repo"
        self.core = Core(self.paths)
        self.home = mods.mods_home(self.paths.data)

    def test_the_choice_picks_the_mods_and_needs_mods_on(self):
        self.assertEqual(mods.wear_mods(self.paths.config), [])
        mods.write(self.paths.config, {"wear": mods.WEAR_NSFW})
        self.assertEqual(mods.wear_mods(self.paths.config), [], "Mods off")
        mods.write(self.paths.config, {"vise_on": True})
        self.assertEqual(mods.wear_mods(self.paths.config), [mods.WEAR, mods.NSFWEAR])
        mods.write(self.paths.config, {"wear": mods.WEAR_ON})
        self.assertEqual(mods.wear_mods(self.paths.config), [mods.WEAR])
        mods.write(self.paths.config, {"wear": "something else"})
        self.assertEqual(mods.wear_mods(self.paths.config), [])

    def test_play_installs_them_and_the_run_gets_the_folder_and_the_list(self):
        shipped_vise(self.paths.repo)
        shipped_wear(self.paths.repo)
        mods.write(self.paths.config, {"vise_on": True, "wear": mods.WEAR_ON})
        self.assertEqual(self.core.install_mods(), "")
        self.assertTrue((self.home / mods.WEAR / "libvillain_wear.so").is_file())
        self.assertTrue((self.home / ".pengvin" / "data" / mods.WEAR).is_dir(), "its data folder before a first Play")
        self.assertTrue((self.home / "vise" / "plugins").is_dir())
        self.assertTrue((self.home / "vise" / "scripts").is_dir())
        self.assertFalse((self.home / mods.NSFWEAR).exists(), "NSFWear only when chosen")
        self.paths.wear = mods.wear_mods(self.paths.config)
        c = self.core.compose()
        self.assertEqual(c.set[mods.PENGVIN_DIR_VAR], str(self.home))
        self.assertEqual(c.set[mods.PENGVIN_MODS_VAR], mods.WEAR)
        mods.write(self.paths.config, {"wear": mods.WEAR_NSFW})
        self.core.install_mods()
        self.assertTrue((self.home / mods.NSFWEAR / "libnsfwear.so").is_file())
        self.paths.wear = mods.wear_mods(self.paths.config)
        self.assertEqual(self.core.compose().set[mods.PENGVIN_MODS_VAR], "villain-wear,nsfwear")
        # A new version replaces the library.
        shipped_wear(self.paths.repo, "0.2.2")
        self.core.install_mods()
        self.assertEqual((self.home / mods.WEAR / "libvillain_wear.so").read_bytes(), b"\x7fELF0.2.2")

    def test_without_them_it_says_so_and_a_run_warns(self):
        mods.write(self.paths.config, {"vise_on": True, "wear": mods.WEAR_ON})
        self.assertIn("built without villain-wear", self.core.install_mods())
        self.paths.wear = [mods.WEAR]
        self.assertTrue(any("not installed" in w for w in self.core.compose().warnings))


class Pictures(TempHome):
    def setUp(self):
        super().setUp()
        self.home = self.root / "mods"
        self.archive = self.root / "dl" / "a.tar.gz"
        self.archive.parent.mkdir()
        self.sha = pictures_archive(self.archive)

    def test_it_installs_only_the_card_folder_of_a_checked_archive(self):
        n = wear_pictures.install(self.home, fetch=fake_fetch(self.archive), sha256=self.sha)
        self.assertEqual(n, 3)
        target = wear_pictures.folder(self.home)
        self.assertEqual(target, self.home / ".pengvin" / "data" / mods.WEAR / wear_pictures.DIR)
        self.assertTrue(wear_pictures.installed(self.home))
        self.assertEqual(sorted(p.name for p in target.iterdir()),
                         sorted([wear_pictures.PACK, wear_pictures.INDEX, "cutout-map.tsv", wear_pictures.STAMP]))
        self.assertIn(wear_pictures.COMMIT, (target / wear_pictures.STAMP).read_text())
        data = target.parent
        self.assertEqual(sorted(p.name for p in data.iterdir()), [wear_pictures.DIR], "no stage, mesh or readme left")
        self.assertFalse((self.root / "evil").exists())

    def test_a_wrong_checksum_installs_nothing_and_keeps_the_pictures_there(self):
        wear_pictures.install(self.home, fetch=fake_fetch(self.archive), sha256=self.sha)
        with self.assertRaises(wear_pictures.PicturesError) as e:
            wear_pictures.install(self.home, fetch=fake_fetch(self.archive), sha256="0" * 64)
        self.assertIn("checksum", str(e.exception))
        self.assertEqual(wear_pictures.count(self.home), 3)
        self.assertFalse((wear_pictures.folder(self.home).parent / wear_pictures.STAGE).exists())

    def test_a_new_download_replaces_the_old_folder_and_remove_deletes_it(self):
        old = wear_pictures.folder(self.home)
        old.mkdir(parents=True)
        (old / "stale.bin").write_bytes(b"old")
        wear_pictures.install(self.home, fetch=fake_fetch(self.archive), sha256=self.sha)
        self.assertFalse((old / "stale.bin").exists())
        wear_pictures.remove(self.home)
        self.assertFalse(old.exists())
        self.assertFalse(wear_pictures.installed(self.home))

    def test_cancelled_or_without_the_pack_nothing_is_installed(self):
        with self.assertRaises(wear_pictures.Cancelled):
            wear_pictures.install(self.home, fetch=fake_fetch(self.archive), sha256=self.sha, cancelled=lambda: True)
        bare = self.root / "dl" / "bare.tar.gz"
        sha = pictures_archive(bare, pack=False)
        with self.assertRaises(wear_pictures.PicturesError) as e:
            wear_pictures.install(self.home, fetch=fake_fetch(bare), sha256=sha)
        self.assertIn("cards.pack", str(e.exception))
        self.assertFalse(wear_pictures.folder(self.home).exists())


class Page(TempHome):
    def setUp(self):
        super().setUp()
        from PySide6 import QtWidgets
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.paths.repo = self.root / "repo"

    def test_the_page_turns_vise_off(self):
        from nativ64_launcher.mods_page import ModsPage
        core = Core(self.paths)
        page = ModsPage(core)
        page.source.setCurrentIndex(page.source.findData(mods.NONE))
        page._source_picked(2)
        self.assertEqual(mods.read(core.paths.config).source, mods.NONE)
        self.assertIn("VISE is off", page.bundle.text())
        self.assertFalse(page.add_btn.isEnabled())

    def test_the_included_vise_on_add_a_mod_and_remove_it(self):
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from nativ64_launcher.mods_page import ModsPage
        self.with_xdg()
        self.paths.repo = self.root / "repo"
        shipped_vise(self.paths.repo)
        core = Core(self.paths)
        page = ModsPage(core)
        shipped_wear(self.paths.repo)
        page.refresh()
        self.assertEqual(page.wear.currentData(), mods.WEAR_OFF)
        self.assertIn("Villain Wear 0.2.1", page.wear_note.text())
        page.wear.setCurrentIndex(page.wear.findData(mods.WEAR_NSFW))
        page._wear_picked(page.wear.currentIndex())
        self.assertEqual(mods.read(self.paths.config).wear, mods.WEAR_NSFW)
        self.assertIn("Turn Mods on", page.wear_note.text())
        self.assertEqual(core.paths.wear, [], "Mods still off")
        self.assertEqual(page.source.currentText(), "Included (VISE 0.7.1)")
        self.assertIn("Turn Mods on", page.bundle.text())
        self.assertFalse(page.add_btn.isEnabled())
        self.assertFalse(mods.mods_home(self.paths.data).exists(), "nothing before Mods are on")
        page.mode.setCurrentIndex(1)
        page._mode_picked(1)
        own = mods.mods_home(self.paths.data) / "vise"
        for folder in (own / "scripts", own / "plugins", mods.mods_home(self.paths.data) / mods.WEAR,
                       mods.data_dir(mods.mods_home(self.paths.data), mods.WEAR)):
            self.assertTrue(folder.is_dir(), f"{folder} made when Mods are turned on")
        self.assertEqual(core.paths.vise, own)
        self.assertIn("VISE 0.7.1", page.bundle.text())
        self.assertTrue(page.add_btn.isEnabled())
        script = self.root / "emotes.luau"
        script.write_text("print('emotes')\n")
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([str(script)], "")):
            self.assertEqual(page.add_mod(), ["scripts/emotes.luau"])
        self.assertIn("Loads at the next Play", page.status.text())
        names = [page.scripts.item(i).text() for i in range(page.scripts.count())]
        self.assertEqual(names, ["emotes.luau"])
        page.scripts.item(0).setSelected(True)
        self.assertTrue(page.remove_btn.isEnabled())
        yes = QtWidgets.QMessageBox.StandardButton.Yes
        with patch.object(QtWidgets.QMessageBox, "question", return_value=yes):
            page.remove_mod()
        self.assertFalse((own / "scripts" / "emotes.luau").exists())
        self.assertIn("Removed emotes.luau", page.status.text())

    def test_choose_turn_on_and_tick_a_script_off(self):
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from PySide6.QtCore import Qt
        from nativ64_launcher.mods_page import ModsPage
        folder = linux_bundle(self.root)
        core = Core(self.paths)
        page = ModsPage(core)
        self.assertEqual(page.mode.currentText(), "Off")
        self.assertIn("built without VISE", page.bundle.text())
        # My own VISE folder asks for one first.
        with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(folder)):
            page.source.setCurrentIndex(page.source.findData(mods.FOLDER))
            page._source_picked(1)
        self.assertEqual(mods.read(core.paths.config).source, mods.FOLDER)
        page.mode.setCurrentIndex(1)
        page._mode_picked(1)
        self.assertEqual(core.paths.vise, folder)
        self.assertEqual(page.mode.currentText(), "On")
        self.assertIn("VISE 0.7.1", page.bundle.text())
        self.assertEqual([page.scripts.item(i).text() for i in range(page.scripts.count())], ["hello.luau", "off.luau"])
        page.scripts.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertTrue((folder / "scripts" / ".disabled" / "hello.luau").is_file())
        page.mode.setCurrentIndex(0)
        page._mode_picked(0)
        self.assertIsNone(core.paths.vise)

    def test_the_page_downloads_villain_wears_pictures_and_removes_them(self):
        import functools
        import threading
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from nativ64_launcher.mods_page import ModsPage
        self.with_xdg()
        self.paths.repo = self.root / "repo"  # with_xdg points it at the real checkout
        shipped_wear(self.paths.repo)
        archive = self.root / "dl" / "a.tar.gz"
        archive.parent.mkdir()
        sha = pictures_archive(archive)
        page = ModsPage(Core(self.paths))
        self.assertTrue(page.form.isRowVisible(page.pictures_row))
        self.assertEqual(page.pictures_btn.text(), "Download pictures")
        self.assertIn("134 MB download", page.pictures.text())

        def click_and_wait():
            page.pictures_btn.click()
            for _ in range(500):
                self.app.processEvents()
                if page._pictures_cancel is None:
                    return
                threading.Event().wait(0.01)
            self.fail("the download did not finish")

        page.install_pictures = functools.partial(wear_pictures.install, fetch=fake_fetch(archive), sha256="0" * 64)
        click_and_wait()
        self.assertIn("checksum", page.pictures.text())
        self.assertEqual(page.pictures_btn.text(), "Download pictures")
        page.install_pictures = functools.partial(wear_pictures.install, fetch=fake_fetch(archive), sha256=sha)
        click_and_wait()
        self.assertIn("3 pictures of clothes", page.pictures.text())
        self.assertNotIn("checksum", page.pictures.text())
        self.assertEqual(page.pictures_btn.text(), "Remove pictures")
        yes = QtWidgets.QMessageBox.StandardButton.Yes
        with patch.object(QtWidgets.QMessageBox, "question", return_value=yes):
            page.pictures_btn.click()
        self.assertFalse(wear_pictures.installed(mods.mods_home(self.paths.data)))
        self.assertEqual(page.pictures_btn.text(), "Download pictures")

    def test_without_villain_wear_there_is_no_pictures_row(self):
        from nativ64_launcher.mods_page import ModsPage
        page = ModsPage(Core(self.paths))
        self.assertFalse(page.form.isRowVisible(page.pictures_row))
