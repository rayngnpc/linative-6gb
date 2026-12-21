"""The command-line options and the desktop entry, against temporary homes."""

import io
import os
import shlex
import subprocess
import sys
import unittest
from unittest.mock import patch

from helpers import TempHome, wait_for

from nativ64_launcher import cli, paths
from nativ64_launcher.core import Core

SCRIPT = paths.LAUNCHER_DIR / "nativ64-launcher"


class Cli(TempHome):
    def run_cli(self, *argv, core=None):
        out = io.StringIO()
        code = cli.main(list(argv), core=core or Core(self.paths), out=out)
        return code, out.getvalue()

    def fail_gui_import(self, error):
        real_import = __import__

        def importing(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 1 and name == "gui" and "run_gui" in fromlist:
                raise error
            return real_import(name, globals, locals, fromlist, level)

        return patch("builtins.__import__", importing)

    def test_missing_libraries_use_distro_package_names_only(self):
        from nativ64_launcher.dependencies import detect
        def failure(soname):
            return f"runner: error while loading shared libraries: {soname}: cannot open shared object file: No such file or directory"
        output = "\n".join(map(failure, ["libvulkan.so.1", "libstdc++.so.6", "libgcc_s.so.1", "libvulkan.so.1"]))
        for distro, expected in [
            ({"ID": "cachyos"}, "sudo pacman -S --needed vulkan-icd-loader gcc-libs"),
            ({"ID": "fedora"}, "sudo dnf install vulkan-loader libstdc++ libgcc"),
            ({"ID": "mint", "ID_LIKE": "ubuntu debian"}, "sudo apt install libvulkan1 libstdc++6 libgcc-s1"),
        ]:
            with self.subTest(distro=distro), patch("platform.freedesktop_os_release", return_value=distro):
                self.assertEqual(detect(output).command, expected)
                self.assertFalse(detect(failure("libunknown.so.1")).command)
        with patch("platform.freedesktop_os_release", side_effect=OSError):
            missing = detect(output)
            self.assertFalse(missing.command)
            self.assertIn("Fedora: vulkan-loader", missing.message)
        self.assertIsNone(detect(failure("libvulkan.so.1; touch bad")))
        self.assertIsNone(detect(failure("libSDL3.so.0").replace("No such file or directory", "Permission denied")))
        self.assertIsNone(detect("libSDL3.so.0: version `SDL3_3.4.0' not found"))

    @patch("platform.freedesktop_os_release", return_value={"ID": "arch"})
    def test_missing_library_in_probe_check_and_gui_import(self, _):
        self.with_xdg()
        core, _ = self.core()
        error = "liburing.so.2: cannot open shared object file: No such file or directory"
        self.fake_runner(f"#!/bin/sh\nprintf '%s\\n' 'runner: error while loading shared libraries: {error}' >&2\nexit 127\n")
        self.assertIn("runtime libraries", core.runner_answer()[2])
        with patch.object(core, "check", return_value=(127, error)):
            code, out = self.run_cli("--check", core=core)
            self.assertEqual(code, 1)
            self.assertIn("sudo pacman -S --needed liburing", out)
            self.assertIn("check: exit 127", out)
        err = io.StringIO()
        with self.fail_gui_import(ImportError(error.replace("liburing.so.2", "libGL.so.1"))):
            self.assertEqual(cli.main([], core=core, err=err), 1)
        self.assertIn("sudo pacman -S --needed libglvnd", err.getvalue())

    def test_window_explains_missing_pyside6(self):
        core = Core(self.paths)
        for name in ("PySide6", "PySide6.QtWidgets"):
            with self.subTest(name=name):
                err = io.StringIO()
                missing = ModuleNotFoundError(name=name)
                with self.fail_gui_import(missing):
                    code = cli.main([], core=core, err=err)
                self.assertEqual(code, 1)
                for hint in ("PySide6", "Python 3.11", "sudo pacman -S pyside6",
                             "sudo dnf install python3-pyside6", "sudo apt install python3-pyside6.qtwidgets",
                             "python3 -m pip install --user PySide6", "./run.sh --help"):
                    self.assertIn(hint, err.getvalue())

    def test_window_propagates_other_import_errors(self):
        core = Core(self.paths)
        for name in ("PySide6_tools", None):
            with self.subTest(name=name):
                error = ImportError(name=name)
                with self.fail_gui_import(error), self.assertRaises(ImportError) as raised:
                    cli.main([], core=core)
                self.assertIs(raised.exception, error)

    def test_version(self):
        self.with_xdg()
        r = subprocess.run([sys.executable, str(SCRIPT), "--version"], env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "nativ64 launcher 1.8.6")

    def test_retired_engine_is_rejected_before_changing_settings(self):
        r = subprocess.run([sys.executable, str(SCRIPT), "--engine", "larp", "--card", "amd"],
                           env=self.env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unrecognized arguments: --engine", r.stderr)
        self.assertFalse(self.paths.own_settings.exists())

    def test_print_env_by_the_script(self):
        self.with_xdg()
        # The script checks the selected binary even when it only prints the environment.
        binary = self.fake_runner()
        store = Core(self.paths).store
        store.set_many({}, extra=f"NATIV64_RUN={shlex.quote(str(binary))}")
        r = subprocess.run([sys.executable, str(SCRIPT), "--print-env"], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = r.stdout.splitlines()
        self.assertIn("-u NATIV64_INPUT_SCRIPT", lines)
        self.assertIn("NATIV64_D3D12=vkx", lines)
        self.assertFalse(any(line.startswith(("LARP_", "LD_PRELOAD=", "VKD3D_")) for line in lines))
        self.assertFalse(any(line.startswith("VICTORY_MENU_FILE=") for line in lines))
        self.assertFalse((self.root / "state").exists(), "--print-env wrote something")

    def test_print_env_resolves_inherited_upscaler_in_diagnostics(self):
        self.fake_runner()
        core = Core(self.paths)
        core.store.apply_snapshot(core.presets.get("AMD diagnostics"))
        with patch.dict(os.environ, {"NATIV64_VKX_UPSCALER": "2"}):
            code, out = self.run_cli("--print-env", core=core)
        self.assertEqual(code, 0, out)
        self.assertIn("NATIV64_D3D12=vkx", out.splitlines())

    def test_config_file_sets_the_game_folder(self):
        self.with_xdg()
        cfg = self.root / "config" / "nativ64-launcher"
        cfg.mkdir(parents=True)
        (cfg / "config.toml").write_text('game_dir = "/some/game"\ntree = "other"\n')
        p = paths.load(self.env)
        self.assertEqual(str(p.game), "/some/game")
        self.assertTrue(str(p.runner_binary).endswith("target/larp/release/nativ64-run"))
        self.assertEqual(str(paths.load(self.env, game="/x").game), "/x")
        self.assertEqual(paths.load({"HOME": str(self.home)}).game, paths.REPO_DIR.parent)

    def test_an_old_developer_flag_or_key_is_ignored(self):
        # Developer options are always shown: older desktop entries and configs still start.
        self.with_xdg()
        self.paths.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.paths.config_file.write_text("developer = true\n")
        self.assertFalse(hasattr(Core(paths.load(self.env)), "developer"))
        with patch("nativ64_launcher.gui.run_gui", return_value=0) as run:
            self.assertEqual(cli.main(["--developer"]), 0)
        run.assert_called_once()
        self.assertFalse(self.paths.own_settings.exists())

    def test_play_history_stop(self):
        core, name = self.core()
        core.store.set_many({}, extra="FAKE_MODE=hold")
        code, out = self.run_cli("--stop", core=core)
        self.assertEqual(code, 1)
        code, out = self.run_cli("--play", core=core)
        self.assertEqual(code, 0, out)
        d = out.strip()
        self.assertTrue(os.path.isdir(d))
        rec = core.runner.current()
        wait_for(lambda: core.runner.titles_of(rec))
        code, out = self.run_cli("--play", core=core)
        self.assertEqual(code, 1)
        self.assertIn("already up", out)
        wait_for(lambda: "draws/frame" in rec.log.read_text())
        code, out = self.run_cli("--history", core=core)
        self.assertIn(os.path.basename(d), out)
        self.assertIn(" up ", out)
        code, out = self.run_cli("--stop", core=core)
        self.assertEqual(code, 0, out)
        self.assertIn("SIGTERM sent", out)
        wait_for(lambda: not core.runner.running(rec))
        code, out = self.run_cli("--history", core=core)
        self.assertIn("143", out)
        self.assertIn("FAKE_MODE=hold", out)

    def test_install_desktop_entry_in_a_temporary_data_home(self):
        self.with_xdg()
        r = subprocess.run([sys.executable, str(SCRIPT), "--install-desktop-entry"], env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        target = self.root / "data" / "applications" / "nativ64-launcher.desktop"
        self.assertEqual(r.stdout.strip(), str(target))
        text = target.read_text()
        self.assertIn(f"Exec={SCRIPT.resolve()}", text)
        self.assertIn("Type=Application", text)
        self.assertIn("Name=nativ64 launcher", text)
        if subprocess.run(["which", "desktop-file-validate"], capture_output=True).returncode == 0:
            v = subprocess.run(["desktop-file-validate", str(target)], capture_output=True, text=True)
            self.assertEqual(v.returncode, 0, v.stdout + v.stderr)

    def test_install_desktop_entry_preserves_release_wrapper(self):
        self.with_xdg()
        wrapper = self.root / "Game Drive" / "run.sh"
        with patch.dict(os.environ, {"NATIV64_LAUNCHER_SCRIPT": str(wrapper)}):
            code, out = self.run_cli("--install-desktop-entry")
        self.assertEqual(code, 0, out)
        lines = (self.paths.applications / "nativ64-launcher.desktop").read_text().splitlines()
        self.assertIn(f'Exec="{wrapper}"', lines)
        self.assertIn(f"Path={wrapper.parent}", lines)

    def test_desktop_working_directory_with_spaces_is_not_an_exec_argument(self):
        from nativ64_launcher.desktop import text
        script = self.root / "My Drive" / "launcher"
        lines = text(script).splitlines()
        self.assertIn(f'Exec="{script}"', lines)
        self.assertIn(f"Path={script.parent}", lines)

    def test_exec_quoting(self):
        from nativ64_launcher.desktop import _exec_arg
        self.assertEqual(_exec_arg("/a b/c"), '"/a b/c"')
        self.assertEqual(_exec_arg("/plain/path"), "/plain/path")

    def test_has_entry_follows_installed_desktop_file(self):
        from nativ64_launcher import desktop
        self.with_xdg()
        with patch.dict(os.environ, {"XDG_DATA_DIRS": str(self.root / "sysdata")}):
            self.assertFalse(desktop.has_entry(self.paths))
            desktop.install(self.paths, SCRIPT)
            self.assertTrue(desktop.has_entry(self.paths))


if __name__ == "__main__":
    unittest.main()
