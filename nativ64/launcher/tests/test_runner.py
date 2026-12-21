"""The runner: its binary, its environment and its prepare. Tests use fake binaries."""

import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import VKX_RUNNER, TempHome, fake_name, wait_for  # noqa: E402
from test_prepare import FAKE_PREPARE  # noqa: E402

from nativ64_launcher import cli, compose, history  # noqa: E402
from nativ64_launcher import prepare as prep  # noqa: E402
from nativ64_launcher.core import Core, RUNNER_BUILD, VKX_LABEL, controller_env  # noqa: E402
from nativ64_launcher.prepare import PrepareError, Preparer  # noqa: E402
from nativ64_launcher.runs import Runner, RunError  # noqa: E402
from nativ64_launcher.settings import load_table  # noqa: E402

RUN = "/RUN-DIR"
CHEATS = "NATIV64_CHEATS"


class RunnerHome(TempHome):
    def binary(self, path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
        return path

    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.fake_repo()

    def runner_binary(self, text: str = VKX_RUNNER) -> Path:
        return self.binary(self.paths.runner_binary, text)

    def runner_core(self, preparer: Preparer | None = None) -> Core:
        """A core whose run and prepare have names of their own (a real run or prepare on this
        computer is not the test's)."""
        name = fake_name()
        runner = Runner(self.paths, command=["/bin/false"], process_name=name)
        self.runners.append(runner)
        preparer = preparer or Preparer(self.paths, process_name="fkp-" + name[6:])
        return Core(self.paths, runner=runner, preparer=preparer)


class Default(RunnerHome):
    def test_the_default_environment(self):
        core = Core(self.paths)
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_RUN"], str(self.paths.runner_binary))
        self.assertEqual(c.set["NATIV64_D3D12"], "vkx")
        self.assertEqual(c.set["__GL_SHADER_DISK_CACHE_PATH"],
                         str(self.paths.state / "larp-cache" / "nvidia-glcache"), "the drivers' caches stay where they were")
        self.assertNotIn("LD_PRELOAD", c.set)
        self.assertEqual(c.unset[:2], list(compose.INPUT_VARS))
        self.assertEqual(core.differences(c), [])

    def test_the_stamp_is_beside_vkx_pipeline_store(self):
        core = Core(self.paths)
        self.assertEqual(core.preparer.stamp, core.vkx_pipeline_cache() / "prepare-stamp.txt")
        self.assertTrue(str(core.preparer.stamp).startswith(str(self.root)), "a test's store, never the computer's")


class Composition(RunnerHome):
    def test_input_choices_do_not_change_profiles_or_pick_a_pad(self):
        core = self.runner_core()
        self.assertEqual(core.table.by_id("NATIV64_VKX_PROMPTS").choices[0].label, "Use environment (normally stock)")
        selected = {"NATIV64_VKX_MNK": "1", "NATIV64_VKX_PROMPTS": "keys"}
        for name, choices in {"NATIV64_VKX_MNK": ["", "0", "1"],
                              "NATIV64_VKX_PROMPTS": ["", "xbox", "keys", "playstation", "auto"]}.items():
            self.assertEqual([c.value for c in core.table.by_id(name).choices], choices)
        for profile in core.presets.profiles():
            core.store.apply_snapshot(core.presets.get(profile))
            chosen = core.compose(RUN).set
            # Prompts default to auto; no profile picks a style of its own.
            self.assertEqual(chosen.get("NATIV64_VKX_PROMPTS", "auto"), "auto", profile)
        core.store.defaults()
        default = core.compose(RUN).set
        core.store.set_many(selected)
        self.assertEqual(core.compose(RUN).set, {**default, **selected})
        # Explicit Off and Stock override both the saved On and inherited requests.
        core.store.set_many({"NATIV64_VKX_MNK": "0", "NATIV64_VKX_PROMPTS": "xbox"})
        env = self.runner_core().compose(RUN).environ(selected)
        self.assertEqual((env["NATIV64_VKX_MNK"], env["NATIV64_VKX_PROMPTS"]), ("0", "xbox"))

    def test_the_extra_line_still_wins_and_the_input_variables_stay_unset(self):
        core = self.runner_core()
        core.store.set_many({}, extra="NATIV64_RUN=/own/nativ64-run NATIV64_VKX_UPSCALER=fsr NATIV64_INPUT_SCRIPT=/s")
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_RUN"], c.source["NATIV64_RUN"]), ("/own/nativ64-run", "extra"))
        self.assertEqual(c.set["NATIV64_D3D12"], "vkx")
        self.assertEqual(c.set["NATIV64_VKX_UPSCALER"], "fsr")
        for k in compose.INPUT_VARS:
            self.assertNotIn(k, c.set)
            self.assertIn(k, c.unset)
        env = c.environ({"NATIV64_INPUT_SOCKET": "/x", "HOME": "/h"})
        self.assertEqual({k for k in compose.INPUT_VARS if k in env}, set())

    def test_the_extra_line_cannot_pick_another_engine(self):
        core = self.runner_core()
        core.store.set_many({}, extra="NATIV64_D3D12=larp")
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_D3D12"], "vkx")
        self.assertIn("NATIV64_D3D12=larp ignored: vkx is the only engine", c.warnings)

    def test_an_old_name_typed_in_the_extra_line_reaches_its_variable(self):
        core = self.runner_core()
        core.store.set_many({}, extra="LARP_UPSCALER=fsr")
        self.assertEqual(core.store.extra(), "NATIV64_VKX_UPSCALER=fsr", "read back under the new name")
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_UPSCALER"], c.source["NATIV64_VKX_UPSCALER"]), ("fsr", "extra"))
        self.assertNotIn("LARP_UPSCALER", c.set)


class Runs(RunnerHome):
    def test_list_pads_uses_only_the_check_and_current_pad_selection(self):
        self.runner_binary('#!/bin/sh\nprintf "%s %s %s\\n" "$#" "$1" "$NATIV64_PAD_NAME"\n')
        core = self.runner_core()
        core.store.set_many({}, extra="NATIV64_PAD_NAME=8BitDo")
        out = io.StringIO()
        self.assertEqual(cli.main(["--list-pads"], core=core, out=out), 0)
        self.assertIn("1 --list-pads 8BitDo", out.getvalue())
        self.assertIsNone(core.current_run())

    def test_cli_detect_lists_usable_choices_and_stores_the_same_key_for_play(self):
        key = "SDL3/2dc8:310b//Pad One"
        self.runner_binary(f'#!/bin/sh\ntest "$1 $2" = "--list-pads --picker" || exit 5\n'
                         f'printf "PAD\\tyes\\tyes\\tinput3\\t{key}\\tmapped\\n"\n'
                         'printf "PAD\\tno\\tno\\tinput4\\tevdev/0000:0001//Keyboard\\tno axes\\n"\n')
        core = self.runner_core()
        out = io.StringIO()
        self.assertEqual(cli.main(["--detect-controllers"], core=core, out=out), 0)
        self.assertIn(key, out.getvalue())
        self.assertNotIn("Keyboard", out.getvalue())
        self.assertEqual(cli.main(["--detect-controllers", "--show-all-devices"], core=core, out=out), 0)
        self.assertIn("Keyboard", out.getvalue())
        self.assertEqual(cli.main(["--controller", "evdev/0000:0001//Keyboard"], core=core), 1)
        self.assertEqual(cli.main(["--controller", key], core=core), 0)
        reopened = self.runner_core()
        self.assertEqual(reopened.run_compose()(RUN).set["NATIV64_PAD_PREFERRED"], key)
        self.assertEqual(cli.main(["--controller", "auto"], core=reopened), 0)
        self.assertNotIn("NATIV64_PAD_PREFERRED", core.compose().set)

    def test_controllers_uses_the_release_library_directory_before_inherited_paths(self):
        self.runner_binary('#!/bin/sh\nprintf "%s\\n" "$LD_LIBRARY_PATH"\n')
        deps = self.paths.repo.parent / "lib/deps"
        deps.mkdir(parents=True)
        core = self.runner_core()
        core.store.set_many({}, extra="NATIV64_SYSTEM_LIBS=0 LD_LIBRARY_PATH=/existing")
        code, output = core.list_pads()
        self.assertEqual(code, 0)
        self.assertIn(f"{deps}:/existing", output.splitlines())

    def test_auto_uses_bundled_libraries_only_for_missing_dependencies(self):
        deps = self.paths.repo.parent / "lib/deps"
        deps.mkdir(parents=True)
        binary = self.paths.runner_binary
        with patch("nativ64_launcher.core.subprocess.run") as probe:
            self.assertNotIn("LD_LIBRARY_PATH", controller_env(deps, binary, {"NATIV64_SYSTEM_LIBS": "1"}))
            probe.assert_not_called()
            probe.return_value = subprocess.CompletedProcess([], 0, stdout="libxyz => /lib/libxyz")
            self.assertNotIn("LD_LIBRARY_PATH", controller_env(deps, binary, {}))
            probe.return_value.stdout = "libxyz => not found"
            self.assertEqual(controller_env(deps, binary, {})["LD_LIBRARY_PATH"], str(deps))

    def test_a_run_says_which_engine_ran(self):
        core, _ = self.core()
        binary = self.runner_binary()
        core.store.set_many({}, extra="FAKE_SHOW=NATIV64_D3D12")
        self.assertEqual(cli.main(["--play"], core=core, out=io.StringIO(), err=io.StringIO()), 0)
        rec = core.runner.current()
        wait_for(lambda: not core.runner.running(rec), timeout=15)
        self.assertTrue(Path(rec.dir).name.startswith("nativ64-run-"), "the folder naming is kept")
        env = (Path(rec.dir) / "run.env").read_text().splitlines()
        self.assertIn(f"# engine: {VKX_LABEL}", env)
        self.assertIn(f"# engine binary: {binary} (the launcher's checkout)", env)
        self.assertIn(f"NATIV64_RUN={binary}", env)
        self.assertIn("NATIV64_D3D12=vkx", env)
        self.assertFalse(any("vkd3d" in line for line in env))
        self.assertIn("env NATIV64_D3D12=vkx", (Path(rec.dir) / "title.log").read_text())
        differs = history.parse_run_env(Path(rec.dir) / "run.env")
        self.assertEqual(differs, ["FAKE_SHOW=NATIV64_D3D12    [extra]"])

    def test_no_binary_no_run_and_the_message_says_how_to_build_it(self):
        core, _ = self.core()
        self.paths.runner_binary.unlink()
        with self.assertRaises(RunError) as e:
            core.play()
        self.assertEqual(str(e.exception).splitlines(), [
            f"The runner {self.paths.runner_binary} (the launcher's checkout) is not there.",
            f"Build it in {self.paths.repo.parent} with {RUNNER_BUILD}.",
        ])
        self.assertEqual(list(self.paths.state.glob("nativ64-run-*")), [])
        out = io.StringIO()
        self.assertEqual(cli.main(["--play"], core=core, out=out, err=io.StringIO()), 1)
        self.assertIn("not started: The runner", out.getvalue())
        self.binary(self.paths.runner_binary, "").chmod(0o644)
        with self.assertRaisesRegex(RunError, "is not executable"):
            core.play()

    def test_print_env_shows_the_binary_or_why_there_is_none(self):
        core = self.runner_core()
        out = io.StringIO()
        self.assertEqual(cli.main(["--print-env"], core=core, out=out, err=io.StringIO()), 1)
        self.assertIn(f"# Build it in {self.paths.repo.parent} with {RUNNER_BUILD}.", out.getvalue().splitlines())
        binary = self.runner_binary()
        out = io.StringIO()
        self.assertEqual(cli.main(["--print-env"], core=core, out=out, err=io.StringIO()), 0)
        lines = out.getvalue().splitlines()
        self.assertIn(f"# engine binary: {binary} (the launcher's checkout)", lines)
        self.assertIn("NATIV64_D3D12=vkx", lines)
        self.assertFalse(any("vkd3d" in line for line in lines))


class Prepare(RunnerHome):
    def test_it_gets_the_runs_binary_and_values(self):
        core = self.runner_core()
        binary = self.runner_binary()
        core.store.set_many({}, extra="NATIV64_VKX_UPSCALER=fsr NATIV64_GPU=RTX_4090")
        core.runner_answer()  # asked before Popen is a mock (subprocess.run uses it too)
        with patch("nativ64_launcher.prepare.subprocess.Popen") as popen:
            popen.return_value.pid = 1 << 30  # no such process
            core.prepare()
        args, kw = popen.call_args
        self.assertEqual(args[0][5:], [str(binary), "--prepare"])
        env = kw["env"]
        run = core.run_compose()(RUN).environ(os.environ)
        for k in ("NATIV64_RUN", "NATIV64_D3D12", "NATIV64_GPU", "NATIV64_VKX_UPSCALER", "__GL_SHADER_DISK_CACHE_PATH"):
            self.assertEqual(env.get(k), run.get(k), k)
        self.assertEqual(env["NATIV64_GPU"], "RTX_4090")
        self.assertTrue((self.paths.state / "larp-cache" / "nvidia-glcache").is_dir())
        for k in compose.INPUT_VARS:
            self.assertNotIn(k, env)

    def test_a_card_left_out_of_the_extra_line_is_run_native_shs_default(self):
        core = self.runner_core()
        self.runner_binary()
        core.store.set_many({}, extra="-u NATIV64_GPU")
        core.runner_answer()  # asked before Popen is a mock (subprocess.run uses it too)
        with patch("nativ64_launcher.prepare.subprocess.Popen") as popen:
            popen.return_value.pid = 1 << 30
            core.prepare()
        self.assertEqual(popen.call_args[1]["env"]["NATIV64_GPU"], "RTX 5090", "as run-native.sh gives the run")

    def test_no_binary_no_prepare(self):
        core = self.runner_core()
        with self.assertRaises(PrepareError) as e:
            core.prepare()
        self.assertIn(RUNNER_BUILD, str(e.exception))
        out = io.StringIO()
        self.assertEqual(cli.main(["--prepare"], core=core, out=out, err=io.StringIO()), 1)
        self.assertIn("not started: The runner", out.getvalue())
        self.assertFalse(core.preparer.log.exists())
        self.assertFalse(core.preparer.current_file.exists())

    def test_a_prepare_of_the_binary_in_the_extra_line_writes_its_stamp_beside_the_store(self):
        self.fake_game()
        pname = "fkp-" + fake_name()[6:]
        script = self.root / pname
        script.write_text(FAKE_PREPARE.format(python=sys.executable), encoding="utf-8")
        script.chmod(0o755)
        preparer = Preparer(self.paths, process_name=pname)
        core = self.runner_core(preparer=preparer)
        stamp = core.preparer.stamp
        core.store.set_many({}, extra=f"NATIV64_RUN={script} FAKE_STAMP={stamp} FAKE_BINARY={script}")
        try:
            out = io.StringIO()
            self.assertEqual(cli.main(["--prepare"], core=core, out=out, err=io.StringIO()), 0, out.getvalue())
            self.assertIn("prepare: end done", out.getvalue())
        finally:
            preparer.stop(kill=True)
            wait_for(lambda: not preparer.running())
            for p in preparer._children:
                p.wait()
        self.assertEqual(prep.read_stamp(stamp)["binary"], str(script))
        self.assertFalse((self.paths.state / "larp-cache" / "prepare-stamp.txt").exists())


class CheatsSwitch(RunnerHome):
    """NATIV64_CHEATS: the F10 menu's Cheats page. Off unless chosen, in no built-in profile."""

    def test_the_switch_is_off_or_on_and_off_by_default(self):
        s = load_table().by_var(CHEATS)
        self.assertEqual((s.id, s.group, s.label, s.default, s.apply, s.experiment, s.free),
                         (CHEATS, "gameplay", "Cheats", "", "env", False, False))
        self.assertEqual([(c.value, c.label) for c in s.choices], [("", "Off"), ("1", "On")])
        for words in ("F10 menu", "stays in your save"):
            self.assertIn(words, s.description)

    def test_no_built_in_profile_turns_it_on(self):
        from nativ64_launcher.settings import load_profiles
        for name, p in load_profiles().items():
            self.assertNotIn(CHEATS, p.values, name)
            self.assertNotIn(CHEATS, p.extra, name)

    def test_off_puts_nothing_in_the_environment(self):
        c = self.runner_core().compose(RUN)
        self.assertNotIn(CHEATS, c.set)
        self.assertFalse(any(CHEATS in line for line in c.lines()))

    def test_on_is_in_the_environment_with_no_warning(self):
        core = self.runner_core()
        core.store.set(CHEATS, "1")
        c = core.compose(RUN)
        self.assertEqual(c.set[CHEATS], "1")
        self.assertFalse(any(CHEATS in note for note in c.notes))


if __name__ == "__main__":
    unittest.main()
