"""vkx: its settings, profiles, cards and runtimes, as the launcher composes them for a run.
The runners here are scripts of the tests that answer `--check --engines`; nothing starts a
title. sysfs, pci.ids and the config folder are the test's own (a temporary home)."""
import threading
import json
import os
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import close_window, wait_for  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402
from test_card import CARDS_HERE, PCI_IDS, CardHome  # noqa: E402

from nativ64_launcher import card_policy, compose  # noqa: E402
from nativ64_launcher import core as core_mod  # noqa: E402
from nativ64_launcher.core import Core  # noqa: E402
from nativ64_launcher.settings import RENAMED, load_profiles, load_table  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
RUN = "/RUN-DIR"
NVIDIA_ONLY = tuple(c for c in CARDS_HERE if c[2] == 0x10de)
AMD_ONLY = tuple(c for c in CARDS_HERE if c[2] == 0x1002)
VKX_RUNNER = '#!/bin/sh\n[ "$*" = "--check --engines" ] && echo "engines: vkx"\nexit 0\n'
# A runner from before larp went, built without vkx, and one too old to know the question.
NO_VKX_RUNNER = '#!/bin/sh\n[ "$*" = "--check --engines" ] && echo "engines: larp"\nexit 0\n'
OLD_RUNNER = '#!/bin/sh\necho "nativ64-run: unknown option $1" >&2\nexit 2\n'
TABLE = load_table()
OLD_NAMES = {new: old for old, new in RENAMED.items() if new}


RADEON_CHECKS = ("NATIV64_VKX_AMDGPU_STEER", "NATIV64_VKX_CARRY_GUARD")

class EngineHome(CardHome):
    def machine(self, nodes, runner=VKX_RUNNER, where=None) -> Core:
        self.machines = getattr(self, "machines", 0) + 1
        self.fake_machine(nodes=nodes, where=where or f"machine{self.machines}")
        c, _ = self.core()
        self.fake_runner(runner)
        return c


class TheRunner(EngineHome):
    """The runner says whether it can start vkx (`--check --engines`); one built without it gets a line."""

    def test_a_runner_with_vkx_needs_no_line(self):
        for name, nodes in (("NVIDIA only", NVIDIA_ONLY), ("AMD only", AMD_ONLY), ("both", CARDS_HERE), ("none", ())):
            with self.subTest(machine=name):
                c = self.machine(nodes, where=f"sys-{name.replace(' ', '-')}")
                self.assertEqual(core_mod.vkx_of(c.runner_answer()), (True, ""))
                self.assertEqual(c.vkx_note(), "")
                self.assertEqual(c.compose(RUN).set["NATIV64_D3D12"], "vkx")

    def test_a_runner_without_vkx_is_named(self):
        for runner in (NO_VKX_RUNNER, OLD_RUNNER):
            with self.subTest(runner=runner.splitlines()[1]):
                c = self.machine(NVIDIA_ONLY, runner, where=f"sys-{len(runner)}")
                self.assertEqual(core_mod.vkx_of(c.runner_answer()), (False, core_mod.NO_VKX_RUNNER))
                self.assertEqual(c.vkx_note(), "This runner was built without vkx, so the game cannot start.")
                self.assertIn(c.vkx_note(), c.compose(RUN).notes)
        c = self.machine(NVIDIA_ONLY, where="sys-missing")
        self.paths.runner_binary.unlink()
        ok, why = core_mod.vkx_of(c.runner_answer())
        self.assertFalse(ok)
        self.assertIn("not built", why)
        self.assertEqual(c.vkx_note(), "", "a missing runner has its own message when a run starts")

    def test_the_query_once_per_launcher(self):
        c = self.machine(NVIDIA_ONLY)
        self.assertTrue(core_mod.vkx_of(c.runner_answer())[0])
        self.paths.runner_binary.write_text(NO_VKX_RUNNER)  # not asked again
        self.assertTrue(core_mod.vkx_of(c.runner_answer())[0])

    def test_amd_named_in_config_without_drm(self):
        self.machine(())
        self.config('card_amd = "RX 9070"\ncard_amd_pci = "0000:05:00.0"\n')
        c = Core(self.paths)
        self.assertEqual(c.card(), "RX 9070")
        self.assertEqual(c.compose().set["DRI_PRIME"], "pci-0000_05_00_0!")


NR_FOUND = ('#!/bin/sh\n[ "$*" = "--check --engines" ] && printf "engines: vkx\\n'
            'vkx dlss-nr: /pkg/lib/dlss-nr/nvngx_dlssnr.dll\\n"\nexit 0\n')
NR_NONE = ('#!/bin/sh\n[ "$*" = "--check --engines" ] && printf "engines: vkx\\n'
           'vkx dlss-nr: none (/pkg/lib/dlss-nr/nvngx_dlssnr.dll, /home/somebody/.local/share/nativ64/dlss-nr/nvngx_dlssnr.dll)\\n"'
           '\nexit 0\n')


class DlssNr(EngineHome):
    """DLSS 5's file: the launcher shows the one the runner finds (its own search, one place)."""

    def test_the_runners_answer(self):
        self.assertEqual(core_mod.dlssnr_of((0, "engines: vkx\nvkx dlss-nr: /a/nvngx_dlssnr.dll\n", "")),
                         ("/a/nvngx_dlssnr.dll", ""))
        self.assertEqual(core_mod.dlssnr_of((0, "engines: vkx\nvkx dlss-nr: none (/a, /b)\n", "")),
                         (None, "/a, /b"))
        self.assertEqual(core_mod.dlssnr_of((0, "engines: vkx\n", "")), (None, ""), "an older runner")
        self.assertEqual(core_mod.dlssnr_label(("/a/x.dll", "")), "Found: /a/x.dll")
        env = {"HOME": "/home/somebody"}
        self.assertEqual(core_mod.dlssnr_label(("/home/somebody/.local/share/nativ64/dlss-nr/nvngx_dlssnr.dll", ""), env),
                         "Found: dlss-nr/nvngx_dlssnr.dll", "inside nativ64's folder: the part after it")
        self.assertEqual(core_mod.dlssnr_label(("/home/somebody/games/nvngx_dlssnr.dll", ""), env),
                         "Found: ~/games/nvngx_dlssnr.dll", "elsewhere: no user name")
        self.assertEqual(core_mod.dlssnr_label(("/data/nvngx_dlssnr.dll", ""), {**env, "XDG_DATA_HOME": "/data"}),
                         "Found: /data/nvngx_dlssnr.dll")
        self.assertEqual(core_mod.dlssnr_label(("/data/nativ64/x.dll", ""), {**env, "XDG_DATA_HOME": "/data"}),
                         "Found: x.dll")
        self.assertEqual(core_mod.dlssnr_label((None, "/a, /b")), "Not set: no nvngx_dlssnr.dll found")
        self.assertEqual(core_mod.dlssnr_label((None, "")), "Not set")

    def test_found_needs_no_note(self):
        c = self.machine(NVIDIA_ONLY, NR_FOUND)
        self.assertEqual(core_mod.vkx_of(c.runner_answer()), (True, ""))
        self.assertEqual(c.vkx_dlssnr(), ("/pkg/lib/dlss-nr/nvngx_dlssnr.dll", ""))
        self.assertEqual(c.vkx_dlssnr_note({"NATIV64_VKX_DLSS_NR": "on", core_mod.DLSSNR_VAR: ""}), "")

    def test_none_found_says_where_it_looked_when_neural_rendering_is_on(self):
        c = self.machine(NVIDIA_ONLY, NR_NONE)
        self.assertEqual(c.vkx_dlssnr_note({"NATIV64_VKX_DLSS_NR": "off", core_mod.DLSSNR_VAR: ""}), "")
        self.assertEqual(c.vkx_dlssnr_note({"NATIV64_VKX_DLSS_NR": "on", core_mod.DLSSNR_VAR: "/my.dll"}), "")
        note = c.vkx_dlssnr_note({"NATIV64_VKX_DLSS_NR": "on", core_mod.DLSSNR_VAR: ""})
        from nativ64_launcher.paths import mask_user
        self.assertIn(mask_user("/home/somebody/.local/share/nativ64/dlss-nr/nvngx_dlssnr.dll"), note, "as shown: no user name")


class RunnerReadsTheSwitches(unittest.TestCase):
    """Every variable the launcher shows under vkx is one the runner's vkx settings read."""

    def test_each_vkx_variable_is_read(self):
        root = Path(__file__).resolve().parents[2]
        src = "".join((root / "crates/nativ64-vkx/src" / f).read_text() for f in ("settings.rs", "device.rs"))
        runner = (root / "crates/nativ64-loader/src/bin/nativ64-run.rs").read_text()
        # Read elsewhere: nativ64's own (input, sound, threads, windows) or a variable the
        # environment hands to the driver.
        # Direct camera and button prompts are installed by the shared input provider.
        # The title hooks' crate: nativ64-title since larp went (nativ64-larp before).
        crate = next(root / "crates" / c for c in ("nativ64-title", "nativ64-larp") if (root / "crates" / c).is_dir())
        hooks = (crate / "src/hooks/mod.rs").read_text()

        def read(var: str, text: str) -> bool:
            # Before the runner's rename the reader still has the old name.
            return f'"{var}"' in text or (var in OLD_NAMES and f'"{OLD_NAMES[var]}"' in text)

        for var in ("NATIV64_VKX_MNK", "NATIV64_VKX_PROMPTS"):
            self.assertTrue(read(var, hooks), var)
        elsewhere = {"NVPRESENT_ENABLE_SMOOTH_MOTION", "NATIV64_VKX_DSP_GAIN", "NATIV64_VKX_DSP_CONVOLVE", "NATIV64_VKX_PROMPTS", "NATIV64_VKX_MNK"}
        for s in TABLE.switches:
            if not s.var or s.var in elsewhere or not s.var.startswith("NATIV64_VKX_"):
                continue
            with self.subTest(var=s.var):
                self.assertTrue(read(s.var, src) or read(s.var, runner), f"{s.var} is shown but not read")


class Cards(EngineHome):
    def test_custom_shaders_require_a_selected_geforce_50(self):
        key = "NATIV64_VKX_SHADERS"
        for i, model in enumerate(("GeForce RTX 5070 Ti Laptop GPU", "GeForce RTX 5090 D", "GeForce RTX 4070",
                                   "GeForce RTX 3060", "RTX 5000 Ada Generation", "RTX PRO 5000 Blackwell", "")):
            with self.subTest(model=model):
                self.fake_machine(NVIDIA_ONLY, where=f"gate{i}", ids=PCI_IDS.replace("GeForce RTX 5090", model))
                c, _ = self.core()
                self.fake_runner(VKX_RUNNER)
                c.store.set_many({key: "/saved"}, extra=f"{key}=/extra NATIV64_VKX_CUSTOM_SCOPE=compute")
                env = c.compose().environ({key: "/inherited"})
                self.assertEqual(env[key], "/extra" if i < 2 else "off")
                self.assertEqual("NATIV64_VKX_CUSTOM_SCOPE" in env, i < 2)
                self.assertEqual(c.store.values()[key], "/saved")

    def test_safe_vulkan_paths_are_fixed_on_for_geforce_30_and_40(self):
        key = "NATIV64_VKX_PROVEN_PATHS"
        for i, (model, fixed) in enumerate((("GeForce RTX 4070", True), ("GeForce RTX 3060", True),
                                            ("GeForce RTX 4090 D", True), ("GeForce RTX 5090", False),
                                            ("RTX 4000 Ada Generation", False), ("", False))):
            with self.subTest(model=model):
                self.fake_machine(NVIDIA_ONLY, where=f"safe{i}", ids=PCI_IDS.replace("GeForce RTX 5090", model))
                c, _ = self.core()
                self.fake_runner(VKX_RUNNER)
                c.store.set_many({key: None}, extra="")  # the store outlives each subtest's machine
                self.assertEqual(c.compose().safe_vulkan_paths_fixed, fixed)
                # run.env says which card policy rule fixed it.
                self.assertEqual(any(h.startswith("card policy: rtx30-40-safe-vulkan-paths NATIV64_VKX_PROVEN_PATHS=on")
                                     for h in c.compose().header), fixed)
                self.assertEqual(c.compose().environ({})[key], "on" if fixed else "off")
                c.store.set_many({key: "off"}, extra=f"{key}=off")
                self.assertEqual(c.compose().environ({key: "off"})[key], "on" if fixed else "off")
                self.assertEqual(c.store.values()[key], "off")
                c.store.set_many({key: "on"}, extra="")
                self.assertEqual(c.compose().environ({})[key], "on")

    def test_driver_model_fills_in_a_missing_pci_name_by_address(self):
        from nativ64_launcher.cards import detect_cards
        self.fake_machine(NVIDIA_ONLY, where="no-ids", ids="")
        gpus = self.root / "gpus"
        gpu = gpus / NVIDIA_ONLY[0][1]
        gpu.mkdir(parents=True)
        (gpu / "information").write_text("Model:\t NVIDIA GeForce RTX 5080 Laptop GPU\n")
        cards = detect_cards(self.drm, self.ids, nvidia_gpus=gpus)
        self.assertEqual(cards.names()["nvidia"], "GeForce RTX 5080 Laptop GPU")


class Compose(EngineHome):
    """A run's variables."""

    def setUp(self):
        super().setUp()
        self.c = self.machine(CARDS_HERE)
        self.c.store.set_many({"NATIV64_VKX_FRAME_RATE": "60",
                               "NATIV64_VKX_PRESET": "ultra", "NATIV64_VKX_DLSS_FG": "2x",
                               "NATIV64_VKX_CHECKING": "on", "NATIV64_VKX_UPSCALER": "dlss",
                               "NATIV64_VKX_RESOLUTION": "3440x1440"})

    def vars_of(self, ids):
        out = set()
        for sid in ids:
            s = TABLE.by_id(sid)
            if s.var:
                out.add(s.var)
        return out

    def test_a_vkx_play_writes_the_in_game_menu_with_the_values_it_starts_with(self):
        from nativ64_launcher import compose as comp
        self.assertEqual(self.c.compose(RUN).set["NATIV64_INGAME_MENU"], f"{RUN}/{comp.INGAME_MENU}")
        run_dir = self.root / "run-menu"
        run_dir.mkdir()
        run = self.c.run_compose()(str(run_dir))
        path = Path(run.set["NATIV64_INGAME_MENU"])
        self.assertEqual(path, run_dir / comp.INGAME_MENU)
        rows = {f[1]: f[3] for f in (line.split("\t") for line in path.read_text(encoding="utf-8").splitlines())
                if f[0] == "row"}
        self.assertEqual((rows["NATIV64_VKX_PRESET"], rows["NATIV64_VKX_DLSS_FG"]), ("ultra", "2x"))
        self.assertEqual(rows["NATIV64_VKX_UPSCALER"], run.set["NATIV64_VKX_UPSCALER"])
        # The probe a start makes first writes nothing.
        self.c.run_compose()(RUN)

    def test_a_run_has_no_larp_variable(self):
        composed = self.c.compose(RUN)
        env = composed.environ({})
        self.assertEqual(env["NATIV64_D3D12"], "vkx")
        self.assertFalse({k for k in env if k.startswith(("LARP_", "VKD3D_"))})
        self.assertNotIn("LD_PRELOAD", env)
        # The shared settings and vkx's own.
        self.assertEqual((env["NATIV64_VKX_UPSCALER"], env["NATIV64_VKX_RESOLUTION"]), ("dlss", "3440x1440"))
        self.assertEqual((env["NATIV64_VKX_PRESET"], env["NATIV64_VKX_DLSS_FG"]), ("ultra", "2x"))
        self.assertEqual(composed.card, "nvidia")
        self.assertEqual(env["NATIV64_GPU"], self.paths.card_name("nvidia"), "vkx's device: the NVIDIA card")
        self.assertEqual(env["NATIV64_VKX_FRAME_RATE"], "60")

    def test_prompts_and_dualsense_choices(self):
        prompts, triggers, light = "NATIV64_VKX_PROMPTS", "NATIV64_DS_TRIGGERS", "NATIV64_DS_LIGHTBAR"
        env = self.c.compose(RUN).environ({triggers: "0", light: "off", "NATIV64_RUMBLE": "0"})
        self.assertEqual(env[prompts], "auto", "the default: PlayStation prompts with a PlayStation pad")
        self.assertEqual((env["NATIV64_RUMBLE"], env[triggers], env[light]), ("1", "1", "title"))
        for style in ("keys", "playstation", "xbox"):
            for trigger, colour in (("0", "title"), ("1", "title"), ("1", "FF0080"), ("0", "off")):
                selected = {prompts: style, triggers: trigger, light: colour}
                self.c.store.set_many(selected)
                env = self.c.compose(RUN).environ({})
                self.assertEqual({k: env[k] for k in selected}, selected)
                self.assertEqual(env["NATIV64_RUMBLE"], "1")
        self.c.store.set_many({"NATIV64_RUMBLE": "", triggers: "0", light: ""})
        env = self.c.compose(RUN).environ({"NATIV64_RUMBLE": "1", triggers: "1", light: "title"})
        self.assertNotIn("NATIV64_RUMBLE", env)
        self.assertNotIn(light, env)
        self.assertEqual(env[triggers], "0")

    def test_vkx_interface_scales_by_default_and_remembers_off(self):
        var = "NATIV64_VKX_INTERFACE_PLANE"
        for resolution in ("1920x1080", "2560x1440", "3440x1440", "3840x2160"):
            self.c.store.set("NATIV64_VKX_RESOLUTION", resolution)
            self.assertEqual(self.c.compose(RUN).environ({var: "off"})[var], "on")
        self.c.store.set(var, "off")
        self.assertEqual(self.c.store.own().values[var], "off")
        self.assertEqual(self.c.compose(RUN).environ({var: "on"})[var], "off")
        self.c.store.defaults()
        self.assertEqual(self.c.compose(RUN).environ({})[var], "on")

    def test_all_vkx_profiles_enable_interface_scaling(self):
        var = "NATIV64_VKX_INTERFACE_PLANE"
        for p in load_profiles().values():
            with self.subTest(profile=p.name):
                if p.changes_only:
                    self.assertNotIn(var, p.values)
                    continue
                self.c.store.set(var, "off")
                self.c.load_preset(p.name)
                env = self.c.compose(RUN).environ({})
                self.assertEqual(env[var], "on")
                self.assertNotEqual(env.get("NATIV64_XAPU_WORKER"), "0")  # on by default
                self.assertEqual(env["NATIV64_AUDIO_BUFFER_MS"], "40")

    def test_breadcrumbs(self):
        var = "NATIV64_VKX_BREADCRUMBS"
        self.assertEqual(self.c.compose(RUN).environ({})[var], "list")
        for value in ("off", "full"):
            self.c.store.set(var, value)
            self.assertEqual(self.c.compose(RUN).environ({})[var], value)

    def test_clipping_and_streaming_history_are_independent_and_opt_in(self):
        c = self.c
        audio, history = "NATIV64_AUDIO_DIAGNOSTICS", "NATIV64_VKX_FAULT_HISTORY"
        for profile in ("Diagnostics", "AMD diagnostics", "RTX 30/40 diagnostics",
                        "RTX 30/40 shader diagnostics"):
            c.load_preset(profile)
            env = c.compose(RUN).environ({})
            self.assertEqual((env[audio], env[history]), ("1", "on"))
        c.load_preset("AMD 1080p")
        before = c.compose(RUN).environ({})
        self.assertNotIn(audio, before)
        self.assertEqual(before[history], "off")
        c.store.set(audio, "1")
        self.assertEqual(c.compose(RUN).environ({}), {**before, audio: "1"})
        c.store.set_many({audio: "", history: "on"})
        self.assertEqual(c.compose(RUN).environ({}), {**before, history: "on"})

    def test_vkx_diagnostics_profile_records_each_operation(self):
        self.c.load_preset("Diagnostics")
        run = self.c.compose(RUN)
        env = run.environ({})
        self.assertTrue(run.hang_watch)
        self.assertEqual(env["NATIV64_VKX_BREADCRUMBS"], "full")
        self.assertEqual(env["NATIV64_VKX_CHECKING"], "on")
        self.assertEqual(env["NATIV64_VKX_HUD"], "frame")
        self.assertEqual(env["NATIV64_VKX_FAULT_HISTORY"], "on")
        self.assertEqual(env["NATIV64_VKX_FAULT_CHECKPOINTS"], "on")
        self.assertFalse(any(k.startswith("GFX_") for k in env))
        self.c.load_preset("1440p DLSS")
        play = self.c.compose(RUN)
        self.assertFalse(play.hang_watch)
        self.assertEqual(play.set.get("NATIV64_VKX_CHECKING", "off"), "off")
        self.assertEqual(play.set.get("NATIV64_VKX_BREADCRUMBS", "list"), "list")

    def test_the_screen_reaches_the_run(self):
        self.c.store.set("NATIV64_OUTPUT", "HDMI-A-1")
        self.assertEqual(self.c.compose(RUN).environ({})["NATIV64_OUTPUT"], "HDMI-A-1")

    def test_the_header_names_the_engine(self):
        header = self.c.run_compose()(RUN).header
        self.assertTrue(any(h.startswith("engine: vkx") for h in header), header)


class Profiles(EngineHome):
    def setUp(self):
        super().setUp()
        self.c = self.machine(CARDS_HERE)

    def test_vkx_selects_radv_even_without_a_profile(self):
        self.machine(AMD_ONLY)
        c = Core(self.paths)
        self.assertEqual(c.preparer.card(), "Radeon RX 9070")
        env = c.compose(RUN).environ({})
        self.assertEqual(env["NATIV64_VKX_SHADERS"], "off")
        self.assertNotIn("NATIV64_VKX_NO_COMPUTE_BATCH", env)
        c.store.set("NATIV64_VKX_SHADERS", "/custom")
        self.assertEqual(c.compose().set["NATIV64_VKX_SHADERS"], "off")

    def test_vkx_card_switch_preserves_nvidia_settings_and_extra_overrides(self):
        c = self.c
        c.load_preset("1440p DLSS 5")
        c.store.set("NATIV64_VKX_DLSS_FG", "2x")
        before = c.compose().set
        c.store.set("card", "amd")
        env = c.compose().environ({"NATIV64_VKX_UPSCALER": "dlss"})
        self.assertEqual(env["NATIV64_VKX_UPSCALER"], "off")
        for k in ("FG", "NR", "RR", "RR_PRETRANSP"):
            self.assertEqual(env["NATIV64_VKX_DLSS_" + k], "off")
        c.store.set_many({}, extra="NATIV64_VKX_SHADERS=/override")
        self.assertEqual(c.compose().set["NATIV64_VKX_SHADERS"], "off")
        c.store.set_many({"card": "nvidia"}, extra="")
        self.assertEqual(c.compose().set, before)

    def test_amd_vkx_profiles_on_a_mixed_machine(self):
        c = self.c
        for size, resolution in [("1080p", "1920x1080"), ("1440p", "2560x1440"), ("4K", "3840x2160")]:
            c.load_preset("1440p DLSS 5")
            c.load_preset("AMD " + size)
            env = c.compose(RUN).environ({})
            self.assertEqual(c.preparer.card(), env["NATIV64_GPU"])
            self.assertEqual(env["NATIV64_GPU"], "Radeon RX 9070")
            self.assertEqual(env["DRI_PRIME"], "pci-0000_05_00_0!")
            self.assertEqual(env["VK_DRIVER_FILES"], self.icd)
            self.assertIn("MESA_SHADER_CACHE_DIR", env)
            self.assertFalse(any(k.startswith(("__GL_", "NVPRESENT_")) for k in env))
            self.assertNotIn("LD_PRELOAD", env)
            self.assertEqual(env["NATIV64_VKX_SHADERS"], "off")
            self.assertNotIn("NATIV64_VKX_NO_COMPUTE_BATCH", env)
            self.assertEqual(env["NATIV64_VKX_RESOLUTION"], resolution)
            self.assertEqual(env["NATIV64_VKX_FRAME_RATE"], "60")
            self.assertEqual(env.get("NATIV64_VKX_UPSCALER", "off"), "off")
            for k in ("DLSS_RR", "DLSS_NR", "DLSS_FG", "INDIRECT_SENTINEL"):
                self.assertEqual(env["NATIV64_VKX_" + k], "off")
            c.load_preset("1440p DLSS")
            self.assertEqual(c.card(), self.paths.card_name("nvidia"))
            self.assertNotIn("DRI_PRIME", c.compose().set)
            self.assertEqual(c.compose().set["NATIV64_VKX_SHADERS"], "off")

    def test_amd_diagnostics_keep_radeon_and_translated_shaders(self):
        self.c.load_preset("AMD diagnostics")
        c = self.c.compose()
        self.assertEqual(c.card, "amd")
        self.assertEqual(c.set["NATIV64_VKX_SHADERS"], "off")
        self.assertEqual(c.set["NATIV64_VKX_BREADCRUMBS"], "full")
        self.assertTrue(c.hang_watch)

    def test_vkx_direct_camera_default_and_opt_in_cheats(self):
        env = self.c.compose(RUN).environ({})
        self.assertEqual(env["NATIV64_VKX_MNK"], "1")
        self.assertNotIn("NATIV64_CHEATS", env)
        self.c.store.set_many({"NATIV64_VKX_MNK": "0", "NATIV64_CHEATS": "1"})
        env = self.c.compose(RUN).environ({})
        self.assertEqual((env["NATIV64_VKX_MNK"], env["NATIV64_CHEATS"]), ("0", "1"))
        self.c.store.set_many({"NATIV64_VKX_MNK": None}, extra="NATIV64_VKX_MNK=0")
        self.assertEqual(self.c.compose(RUN).environ({})["NATIV64_VKX_MNK"], "0")

    def test_starting_weather_and_title_fixes(self):
        self.c.store.set_many({"NATIV64_WEATHER": None, "NATIV64_TITLE_FIXES": None})
        env = self.c.compose(RUN).environ({})
        self.assertNotIn("NATIV64_WEATHER", env)
        self.c.store.set_many({"NATIV64_WEATHER": "rain", "NATIV64_TITLE_FIXES": "1"})
        env = self.c.compose(RUN).environ({})
        self.assertEqual((env["NATIV64_WEATHER"], env["NATIV64_TITLE_FIXES"]), ("rain", "1"))
        weather = self.c.table.by_id("NATIV64_WEATHER")
        self.assertEqual([c.value for c in weather.choices], ["", "sunny", "clear", "cloudy", "overcast", "rain", "fog"])

    def test_vkx_recording_choices_and_defaults(self):
        defaults = {"NATIV64_VKX_HUD_TRANSPARENCY": "10", "NATIV64_VKX_REFLEX": "on", "NATIV64_VKX_FG_PACING": "off", "NATIV64_VKX_CUSTOM_SCOPE": "all",
                    "NATIV64_VKX_REEMIT": "auto",
                    "NATIV64_VKX_INDIRECT_GUARD": "auto",
                    "NATIV64_VKX_INDIRECT_SENTINEL": "off", "NATIV64_VKX_FAULT_HISTORY": "off",
                    "NATIV64_VKX_FAULT_CHECKPOINTS": "off"}
        for key in ("DESCRIPTOR_GUARD", "HEAP_WATCH", "NO_UPDATE_COMPACTION",
                    "LOOP_GUARD", "SAMPLER_FAULTS"):
            defaults["NATIV64_VKX_" + key] = "off"
        for k, value in defaults.items():
            self.assertEqual(self.c.compose(RUN).set[k], value)
            for choice in TABLE.by_id(k).choices:
                self.c.store.set(k, choice.value)
                self.assertEqual(self.c.compose(RUN).environ({})[k], choice.value)

    def test_rtx_diagnostics_and_return_to_automatic_play_settings(self):
        self.paths.cards["nvidia"] = "GeForce RTX 4070 Laptop GPU"
        self.c.store.set_many({"NVPRESENT_ENABLE_SMOOTH_MOTION": "1"}, extra="NATIV64_VKX_PIPELINE_CACHE=off")
        for deep in (False, True):
            self.c.load_preset("RTX 30/40 " + ("shader " if deep else "") + "diagnostics")
            c = self.c.compose(RUN)
            e = c.environ({"NATIV64_VKX_UPSCALER": "dlss"})
            self.assertTrue(c.hang_watch)
            self.assertEqual(e["NATIV64_VKX_REEMIT"], "reported")
            self.assertEqual(e["NATIV64_VKX_BREADCRUMBS"], "full")
            self.assertEqual(e["NATIV64_VKX_HUD"], "full")
            self.assertEqual(e["NATIV64_VKX_RESOLUTION"], "1920x1080")
            self.assertEqual(e["NATIV64_VKX_UPSCALER"], "off")
            for k in ("CHECKING", "FAULT_HISTORY", "FAULT_CHECKPOINTS", "INDIRECT_SENTINEL", "INDIRECT_GUARD",
                      "PERFORMANCE_HISTORY", "PROBES", "CAPTURE"):
                self.assertEqual(e["NATIV64_VKX_" + k], "on", k)
            for k in ("LOOP_GUARD", "DESCRIPTOR_GUARD", "SAMPLER_FAULTS", "SYNC_VALIDATION"):
                self.assertEqual(e.get("NATIV64_VKX_" + k, "off"), "on" if deep else "off", k)
            for k in ("HDR", "SHADERS", "DLSS_FG", "DLSS_RR", "MOTION_FG"):
                self.assertEqual(e["NATIV64_VKX_" + k], "off", k)
            for k in ("NVPRESENT_ENABLE_SMOOTH_MOTION", "NATIV64_VKX_PIPELINE_CACHE", "NATIV64_VKX_HEAP_WATCH"):
                self.assertNotIn(k, e)
        self.c.load_preset("1440p DLSS")
        run = self.c.compose(RUN)
        self.assertFalse(run.hang_watch)
        self.assertEqual(run.set["NATIV64_VKX_SHADERS"], "off")
        self.assertNotIn("NATIV64_VKX_NO_COMPUTE_BATCH", run.set)
        for k in ("REEMIT", "INDIRECT_GUARD", "HDR"):
            self.assertEqual(run.set["NATIV64_VKX_" + k], "auto", k)
        for k in ("CHECKING", "FAULT_HISTORY", "FAULT_CHECKPOINTS", "INDIRECT_SENTINEL", "LOOP_GUARD",
                  "PROBES", "SYNC_VALIDATION", "SAMPLER_FAULTS", "PERFORMANCE_HISTORY", "CAPTURE"):
            self.assertEqual(run.set.get("NATIV64_VKX_" + k, "off"), "off", k)

    def test_a_saved_profile_that_disabled_batching_still_loads_and_batching_stays_on(self):
        name = "Square shadows (disable batching)"
        self.c.presets.save(name, {"values": {"NATIV64_VKX_NO_COMPUTE_BATCH": "on"}, "changes_only": True})
        exported = self.root / "shadow.json"
        self.c.presets.export_to(name, exported)
        imported = self.c.presets.import_from(exported)
        for profile in (name, imported):
            self.c.store.set_many({"NATIV64_VKX_RESOLUTION": "3440x1440", "NATIV64_VKX_PRESET": "high"},
                                  extra="TEST_SETTING=7")
            self.c.load_preset(profile)
            self.assertEqual(self.c.store.extra(), "TEST_SETTING=7")
            self.assertEqual(self.c.store.values()["NATIV64_VKX_PRESET"], "high")
            self.assertNotIn("NATIV64_VKX_NO_COMPUTE_BATCH", self.c.compose(RUN).set)

    def test_a_preset_is_saved_in_presets_vkx_json(self):
        self.c.store.set_many({"NATIV64_VKX_PRESET": "high"})
        self.c.presets.save("Fast", self.c.store.snapshot())
        saved = json.loads((self.paths.config / "presets-vkx.json").read_text())["Fast"]["values"]
        self.assertEqual(saved["NATIV64_VKX_PRESET"], "high")
        self.assertFalse((self.paths.config / "presets.json").exists())
        self.c.store.set("NATIV64_VKX_PRESET", "low")
        self.c.load_preset("Fast")
        self.assertEqual(self.c.store.values()["NATIV64_VKX_PRESET"], "high")
        self.assertEqual(self.c.store.own().loaded_profile, "Fast")

    def test_rename_export_and_import(self):
        presets = self.c.presets
        presets.save("Mine", {"values": {"NATIV64_VKX_FRAME_RATE": "60"}, "extra": ""})
        presets.rename("Mine", "Ours")
        self.assertEqual(list(presets.user()), ["Ours"])
        with self.assertRaises(ValueError):
            presets.rename("1080p native", "x")
        out = self.root / "ours.json"
        presets.export_to("Ours", out)
        self.assertEqual(json.loads(out.read_text())["engine"], "vkx", "an older launcher puts it in vkx's list")
        self.assertEqual(presets.import_from(out), "Ours (2)")
        bad = self.root / "bad.json"
        bad.write_text("{}")
        with self.assertRaises(ValueError):
            presets.import_from(bad)


class Window(EngineHome):
    def window(self, nodes=CARDS_HERE, runner=VKX_RUNNER):
        from nativ64_launcher import gui
        self.gui = gui
        self.c = self.machine(nodes, runner)
        self.c.presets.save("MyVkx", {"values": {"NATIV64_VKX_PRESET": "high"}, "extra": ""})
        if getattr(self, "w", None) is None:
            self.addCleanup(self.close)
        else:
            close_window(self.w)
        self.w = gui.MainWindow(self.c)
        self.s = self.w.settings
        self.row = self.w.run_page.profiles
        return self.w

    def close(self):
        if getattr(self, "w", None) is not None:
            close_window(self.w)
        self.w = None

    def tearDown(self):
        # Before the fixture removes its files: the window, then the history page's reload
        # thread, which writes its cache into the temp home.
        self.close()
        for t in threading.enumerate():
            if t is not threading.current_thread() and t.name.endswith("(work)"):
                t.join(10)
        super().tearDown()

    def shown(self):
        return {sid for sid, ws in self.s.rows.items() if not ws[0].isHidden()}

    def expected(self):
        return {s.id for s in self.c.table.switches}

    def names(self):
        return [self.s.preset.itemData(i) for i in range(self.s.preset.count())]

    def test_extra_gpu_filter_locks_shaders_and_restores_the_saved_folder(self):
        self.window()
        key = "NATIV64_VKX_SHADERS"
        self.c.store.set_many({key: "/saved", "NATIV64_VKX_CUSTOM_SCOPE": "compute"})
        self.s.refresh()
        combo = self.s.combos[key]
        for selected in ("RTX\\ 4090", "NVIDIA", "-u"):
            text = "-u NATIV64_GPU" if selected == "-u" else "NATIV64_GPU=" + selected
            self.s.extra.setText(text + " -u NATIV64_VKX_SHADERS")
            self.s.extra.setModified(True)
            self.s.extra.editingFinished.emit()
            self.assertEqual([combo.itemData(i) for i in range(combo.count())], ["off"])
            self.assertFalse(combo.isEnabled())
            self.assertNotIn("NATIV64_VKX_CUSTOM_SCOPE", self.shown())
            self.assertEqual(self.c.compose().environ({key: "/base"})[key], "off")
        self.c.store.set_many({}, extra="")
        self.s.refresh()
        self.assertTrue(combo.isEnabled())
        self.assertEqual(combo.currentText(), "/saved")
        self.assertEqual(self.c.compose().set["NATIV64_VKX_CUSTOM_SCOPE"], "compute")

    def test_preset_and_generator_lists_follow_generation_and_installed_runtimes(self):
        self.window()
        self.assertNotIn("1440p DLSS + XeFG 2x", self.names())
        self.assertNotIn("1080p FSR 3.1 + FG 2x", self.names())
        self.c._answer = (0, "engines: vkx\nvkx xefg: available\nvkx xess: available\n"
                              "vkx d4r: files\nvkx radeon-fg: files\nvkx amd-fg: available\n", "")
        self.c.store.set_many({"NATIV64_VKX_DLSS_FG": "3x", "NATIV64_VKX_UPSCALER": "dlss"})
        for model, max_fg, alpha in [("RTX 3060", 1, True), ("RTX 4070 Laptop GPU", 2, True),
                                           ("RTX 5090", 6, False), ("RTX 4000 Ada Generation", 1, False), ("NVIDIA", 1, False)]:
            self.c.paths.cards["nvidia"] = model
            self.s.refresh()
            names = self.names()
            self.assertIn("1440p DLSS + XeFG 2x", names)
            self.assertIn("1080p FSR 3.1 + FG 2x", names)
            # No built-in uses DLSS frame generation; the ANR ones upscale with XeSS.
            self.assertFalse([n for n in names if "DLSS + FG" in n or "DLSS + ANR" in n], model)
            self.assertEqual("RTX 30/40 support is alpha" in self.row.note.text(), alpha)
            # Safe Vulkan Paths' row gives the card policy's reason where the policy fixes it.
            safe = self.s.rows["NATIV64_VKX_PROVEN_PATHS"][1].text()
            self.assertEqual(safe == card_policy.rule("rtx30-40-safe-vulkan-paths").why, alpha, safe)
            # Diagnostic profiles are useful for comparisons even on a 5090 or with a vendor-only filter.
            for name in ("RTX 30/40 diagnostics", "RTX 30/40 shader diagnostics"):
                self.assertIn(name, names, model)
                self.assertGreaterEqual(self.row.preset.findData(name), 0, model)
            self.assertEqual("1440p DLSS 5" in names, max_fg >= 3)
            chooser = self.s.combos["NATIV64_VKX_DLSS_FG"]
            self.assertEqual(chooser.count(), max_fg)
            self.assertEqual(chooser.currentData(), "3x" if max_fg >= 3 else "off")
            self.assertEqual(self.c.compose().set["NATIV64_VKX_DLSS_FG"], chooser.currentData())
            self.assertEqual(self.c.store.values()["NATIV64_VKX_DLSS_FG"], "3x")
        self.c.store.set("card", "amd")
        self.s.refresh()
        for name in ("AMD 4K XeSS", "AMD 1440p XeSS + XeFG 2x", "AMD 4K FSR 4 (experimental) + FG 2x"):
            self.assertIn(name, self.names())
        self.assertNotIn("AMD 1440p DLSS M + DLSS-G 2x", self.names())
        self.assertNotIn("RTX 30/40 diagnostics", self.names())
        self.assertNotIn("RTX 30/40 shader diagnostics", self.names())
        self.assertEqual(self.names(), [self.row.preset.itemData(i) for i in range(self.row.preset.count())])

    def test_vkx_vendor_rows_choices_and_profiles_follow_both_pickers(self):
        self.window()
        self.c.load_preset("1440p DLSS 5")
        self.c.store.set_many({"NATIV64_VKX_DLSS_PATH": "/model", "NATIV64_VKX_DLSS_NR_DLL": "/nr.dll"})
        self.c.presets.save("Red", {"values": {"card": "amd"}})
        self.s.refresh()
        up = self.s.combos["NATIV64_VKX_UPSCALER"]
        self.assertEqual([up.itemData(i) for i in range(up.count())], ["off", "dlss", "fsr4", "fsr"])
        self.assertNotIn("Red", self.names())
        self.assertFalse(any("AMD" in n for n in self.names()))
        self.assertIn("4K DLSS", self.names())
        self.assertIn("NATIV64_VKX_MNK", self.shown())
        self.s.combos["NATIV64_VKX_MNK"].setCurrentIndex(self.s.combos["NATIV64_VKX_MNK"].findData("1"))
        play = self.w.run_page.card
        play.activated.emit(play.findData("amd"))
        hidden = {s for s in self.expected() if "DLSS" in s or s.startswith("NVPRESENT_")}
        hidden.update({"NATIV64_VKX_FAULT_CHECKPOINTS", "NATIV64_VKX_FG_PACING", "NATIV64_VKX_REFLEX",
                       "NATIV64_VKX_CUSTOM_SCOPE", "NATIV64_VKX_HEAP_WATCH"})
        self.assertEqual(self.shown(), self.expected() - hidden)
        self.assertEqual(self.c.compose().set["NATIV64_VKX_ANTI_LAG"], "on")
        self.s.combos["NATIV64_VKX_ANTI_LAG"].setCurrentIndex(1)
        self.assertEqual(self.c.compose().set["NATIV64_VKX_ANTI_LAG"], "off")
        self.assertTrue(self.s.graphics_sections["DLSS options"].isHidden())
        self.assertIn("game's upscaler", self.s.rows["NATIV64_VKX_UPSCALER"][1].text())
        self.assertEqual([up.itemData(i) for i in range(up.count())], ["off", "fsr4", "fsr"])
        self.assertFalse(self.s.combos["NATIV64_VKX_MOTION_FG"].isEnabled())
        self.assertIn("Red", self.names())
        self.assertNotIn("Square shadows (disable batching)", self.names())
        self.assertFalse(any("DLSS" in n or "RTX" in n or n == "Diagnostics" for n in self.names()))
        self.assertEqual(self.names(), [self.row.preset.itemData(i) for i in range(self.row.preset.count())])
        env = self.c.compose().environ({})
        self.assertEqual(env["NATIV64_VKX_MNK"], "1")
        self.assertNotIn("NATIV64_VKX_DLSS_PATH", env)
        self.assertNotIn("NATIV64_VKX_DLSS_NR_DLL", env)
        settings = self.s.combos["card"]
        settings.setCurrentIndex(0)
        settings.activated.emit(0)
        self.assertEqual(self.shown(), self.expected() - {"NATIV64_VKX_ANTI_LAG", *RADEON_CHECKS})
        self.assertEqual(up.currentData(), "dlss")
        self.assertEqual(self.c.compose().set["NATIV64_VKX_DLSS_PATH"], "/model")
        self.assertNotIn("Red", self.names())
        self.assertFalse(self.s.graphics_sections["DLSS options"].isHidden())

    def test_radeon_checks_are_offered_and_passed_on_radeon_only(self):
        self.window()
        self.c.store.set_many({"card": "amd", "NATIV64_VKX_UPSCALER": "fsr4"})
        self.s.refresh()
        for key in RADEON_CHECKS:
            self.assertFalse(self.s.rows[key][0].isHidden(), key)
            self.assertEqual(self.s.combos[key].parent().title(), "Diagnostics")
        self.assertEqual(self.c.compose().set["NATIV64_VKX_AMDGPU_STEER"], "off")
        self.assertEqual(self.c.compose().set["NATIV64_VKX_CARRY_GUARD"], "on")
        self.c.store.set_many({"NATIV64_VKX_AMDGPU_STEER": "on", "NATIV64_VKX_CARRY_GUARD": "off"})
        self.assertEqual(self.c.compose().set["NATIV64_VKX_AMDGPU_STEER"], "on")
        self.assertEqual(self.c.compose().set["NATIV64_VKX_CARRY_GUARD"], "off")
        self.c.store.set("card", "nvidia")
        self.s.refresh()
        run = self.c.compose()
        for key in RADEON_CHECKS:
            self.assertTrue(self.s.rows[key][0].isHidden(), key)
            self.assertNotIn(key, run.set)
        self.assertEqual(self.c.store.values()["NATIV64_VKX_CARRY_GUARD"], "off", "the Radeon choice is kept")

    def test_radeon_anti_lag_keeps_pacing_under_frame_generation(self):
        self.window()
        key = "NATIV64_VKX_ANTI_LAG"
        self.c.store.set_many({"card": "amd", "NATIV64_VKX_UPSCALER": "fsr4"})
        self.s.refresh()
        anti = self.s.combos[key]
        interp = self.s.combos["NATIV64_VKX_MOTION_FG"]
        self.assertEqual([anti.itemData(i) for i in range(anti.count())], ["on", "off", "vkx", "driver"])
        driver = anti.findData("driver")
        for saved in ("on", "off", "vkx", "driver"):
            anti.setCurrentIndex(anti.findData(saved))
            self.assertEqual(self.c.compose().set[key], saved)
            interp.setCurrentIndex(interp.findData("on"))
            for refresh in (False, True):
                if refresh:
                    self.s.refresh()
                # The choice stays and can still be changed; only the driver's says it stops.
                self.assertTrue(anti.isEnabled())
                self.assertEqual(anti.currentData(), saved)
                self.assertEqual(self.c.store.values()[key], saved)
                self.assertIn("frame generation", anti.itemText(driver))
                self.assertEqual("stops while vkx generates" in self.s.rows[key][1].text(), saved == "driver")
            interp.setCurrentIndex(interp.findData("off"))
            self.assertTrue(anti.isEnabled())
            self.assertEqual(anti.itemText(driver), "Driver's Anti-Lag 2")
            self.assertEqual(anti.currentData(), saved)
            self.assertNotIn("stops while vkx generates", self.s.rows[key][1].text())
            self.assertEqual(self.s.rows[key][1].text(), self.c.table.by_id(key).description)

        self.c.store.set_many({key: "on"}, extra="NATIV64_VKX_MOTION_FG=1")
        self.s.refresh()
        self.assertTrue(anti.isEnabled())
        self.assertEqual(anti.currentData(), "on")
        self.assertIn("frame generation", anti.itemText(driver))
        self.c.store.set_many({}, extra="")
        self.s.refresh()
        self.assertTrue(anti.isEnabled())
        self.assertEqual(anti.currentData(), "on")
        self.assertEqual(anti.itemText(driver), "Driver's Anti-Lag 2")

    def test_smooth_motion_is_a_graphics_switch_not_a_frame_generator(self):
        smooth = "NVPRESENT_ENABLE_SMOOTH_MOTION"
        self.window(runner=VKX_RUNNER)
        self.s.refresh()
        combo = self.s.combos[smooth]
        self.assertEqual(combo.parent().title(), "Graphics")
        self.assertEqual([combo.itemText(i) for i in range(combo.count())], ["Off (default)", "On"])
        self.assertIn("30 fps", self.s.rows[smooth][1].text())

    def test_vulkan_frame_generation_does_not_stack_with_smooth_motion(self):
        smooth = "NVPRESENT_ENABLE_SMOOTH_MOTION"
        native = "NATIV64_VKX_DLSS_FG"
        self.window(runner=VKX_RUNNER)
        self.c.store.set_many({smooth: "1", native: "2x", "NATIV64_VKX_UPSCALER": "dlss"})
        self.s.refresh()
        settings = self.c.compose()
        self.assertNotIn(smooth, settings.environ({smooth: "1"}))
        self.assertFalse(self.s.combos[smooth].isEnabled())
        self.assertEqual(self.c.store.values()[smooth], "1")
        self.c.store.set(native, "off")
        self.s.refresh()
        self.assertTrue(self.s.combos[smooth].isEnabled())
        self.assertEqual(self.c.compose().environ({})[smooth], "1")
        for fg in ("on", "amd", "xefg", "radeon"):
            c = compose.Composed(set={"NATIV64_VKX_UPSCALER": "fsr", "NATIV64_VKX_MOTION_FG": fg})
            child = c.for_base({smooth: "1"})
            self.assertIn(smooth, child.unset)
            self.assertNotIn(smooth, child.environ({smooth: "1"}))
            self.assertEqual(child.lines(), child.for_base({smooth: "1"}).lines())

    def test_anr_requires_runner_support_and_excludes_other_generators(self):
        self.window(runner=VKX_RUNNER)
        key = "NATIV64_VKX_MOTION_FG"
        native = "NATIV64_VKX_DLSS_FG"
        self.assertNotIn("anr", self.c.interpolators("fsr", "amd"))
        self.c._answer = (0, "engines: vkx\nvkx anr: available\n", "")
        for model in ("GeForce RTX 2080 Ti", "GeForce GTX 1660", "NVIDIA"):
            self.paths.cards["nvidia"] = model
            self.c.store.set_many({"card": "nvidia", "NATIV64_VKX_UPSCALER": "fsr", key: "anr"})
            self.s.refresh()
            self.assertEqual(self.s.combos[key].findData("anr"), -1)
            self.assertEqual(self.c.compose().set[key], "off")
        for model in ("GeForce RTX 3060", "RTX 4070", "RTX 5090"):
            self.paths.cards["nvidia"] = model
            self.s.refresh()
            self.assertGreaterEqual(self.s.combos[key].findData("anr"), 0)
        for card, sr in (("amd", "fsr"), ("nvidia", "fsr"), ("nvidia", "dlss")):
            self.c.store.set_many({"card": card, "NATIV64_VKX_UPSCALER": sr, native: "3x"})
            self.s.refresh()
            fg = self.s.combos[key]
            for choice in ("anr", "anr3", "anr4", "anr5", "anr6"):
                self.assertGreaterEqual(fg.findData(choice), 0)
                fg.setCurrentIndex(fg.findData(choice))
                run = self.c.run_compose()("<run dir>")
                self.assertEqual(run.set[key], choice)
                self.assertEqual(run.set[native], "off")
                self.assertNotIn("VK_ADD_LAYER_PATH", run.set)
                self.assertTrue(run.generates_frames({}))
                self.assertFalse(self.s.combos[native].isEnabled())
                self.assertFalse(self.s.combos["NVPRESENT_ENABLE_SMOOTH_MOTION"].isEnabled())
        fg.setCurrentIndex(fg.findData("off"))
        self.assertEqual(self.c.compose().set[native], "3x")
        self.assertNotIn("anr", self.c.interpolators("off", "nvidia"))

    def test_anr_spacing_follows_the_switch_on_both_cards(self):
        runner = VKX_RUNNER.replace("exit 0", 'echo "vkx anr: available"\nexit 0')
        self.window(runner=runner)
        key = "NATIV64_VKX_FG_PACING"
        for card in ("amd", "nvidia"):
            self.c.store.set_many({"card": card, "NATIV64_VKX_UPSCALER": "fsr", "NATIV64_VKX_MOTION_FG": "anr", key: "off"})
            self.s.refresh()
            self.assertIn(key, self.shown())
            self.assertEqual(self.c.compose().set[key], "off")
            box = self.s.combos[key]
            box.setCurrentIndex(box.findData("on"))
            self.assertEqual(self.c.compose().set[key], "on")

    def test_intel_interpolation_excludes_dlss_generation(self):
        self.window(runner=VKX_RUNNER.replace("exit 0", 'echo "vkx xefg: available"\necho "vkx xess: available"\nexit 0'))
        self.c.store.set("NATIV64_VKX_DLSS_FG", "3x")
        self.s.refresh()
        up = self.s.combos["NATIV64_VKX_UPSCALER"]
        fg = self.s.combos["NATIV64_VKX_MOTION_FG"]
        for provider in ["fsr", "xess", "dlss"]:
            up.setCurrentIndex(up.findData(provider))
            self.assertGreaterEqual(fg.findData("xefg"), 0)
            fg.setCurrentIndex(fg.findData("xefg"))
            self.assertEqual(self.c.compose().set["NATIV64_VKX_MOTION_FG"], "xefg")
            self.assertEqual(self.c.compose().set["NATIV64_VKX_DLSS_FG"], "off")
        self.assertEqual(fg.findData("amd"), -1)
        self.assertEqual(fg.findData("on"), -1)
        fg.setCurrentIndex(fg.findData("off"))
        self.assertEqual(self.c.compose().set["NATIV64_VKX_DLSS_FG"], "3x")

    def test_radeon_layer_is_only_loaded_for_an_explicit_amd_play(self):
        self.window(runner=VKX_RUNNER.replace("exit 0", 'echo "vkx radeon-fg: files"\necho "vkx d4r: files"\nexit 0'))
        root = self.c.paths.runner_binary.parent / "lib"
        for name in ("d4r", "radeon-fg"):
            (root / name).mkdir(parents=True)
            (root / name / "SHA256SUMS").touch()
        self.c.store.set_many({"card": "amd", "NATIV64_VKX_UPSCALER": "d4r", "NATIV64_VKX_MOTION_FG": "radeon"})
        self.s.refresh()
        self.assertGreaterEqual(self.s.combos["NATIV64_VKX_MOTION_FG"].findData("radeon"), 0)
        prepare = self.c.compose().set
        self.assertNotIn("VK_ADD_LAYER_PATH", prepare)
        play = self.c.run_compose()("<run dir>").set
        self.assertEqual(play["NATIV64_VKX_D4R_DIR"], str(root / "d4r"))
        self.assertEqual(play["VK_ADD_LAYER_PATH"], str(root / "radeon-fg/nvxrt"))
        self.assertEqual(play["NVXRT_CACHE"], str(root / "radeon-fg/cache"))
        self.c.store.set("card", "nvidia")
        self.s.refresh()
        self.assertEqual(self.s.combos["NATIV64_VKX_MOTION_FG"].findData("radeon"), -1)
        self.assertNotIn("VK_ADD_LAYER_PATH", self.c.run_compose()("<run dir>").set)

    def test_external_upscalers_are_gated_by_runtime_and_card(self):
        self.window(runner=VKX_RUNNER.replace("exit 0", 'echo "vkx xess: available"\necho "vkx d4r: files"\nexit 0'))
        box = self.s.combos["NATIV64_VKX_UPSCALER"]
        self.assertGreaterEqual(box.findData("xess"), 0)
        self.assertEqual(box.findData("d4r"), -1)
        self.c.store.set("card", "amd")
        self.s.refresh()
        for name in ("xess", "d4r"):
            self.assertGreaterEqual(box.findData(name), 0)
            box.setCurrentIndex(box.findData(name))
            env = self.c.compose().set
            self.assertEqual(env["NATIV64_VKX_UPSCALER"], name)
            self.assertEqual(env["NATIV64_VKX_DLSS_FG"], "off")
        self.c._answer = (0, "engines: vkx", "")
        self.s.refresh()
        self.assertEqual(box.findData("d4r"), -1)
        self.assertEqual(self.c.compose().set["NATIV64_VKX_UPSCALER"], "off")

    def test_performance_recording_dialog(self):
        self.window()
        folder = self.c.paths.state / "performance"
        dialog = self.gui.PerformanceDialog(folder, self.w)
        self.assertIn("Shift+F7", self.w.history.performance_btn.toolTip())
        self.assertTrue(any("Shift+F7" in x.text() for x in dialog.findChildren(self.gui.Label)))
        self.assertFalse(dialog.export.isEnabled())
        folder.mkdir(parents=True, exist_ok=True)
        data = b"elapsed_us,frame,width,height,generated\n0,1,1280,720,0\n10000,2,1280,720,1\n20000,2,1280,720,0\n"
        (folder / "vkx-123-45.csv").write_bytes(data)
        dialog.refresh()
        self.assertTrue(dialog.export.isEnabled())
        self.assertIn("Rendered FPS: 50.00", dialog.result.text())
        target = self.c.paths.home / "result.csv"
        from unittest.mock import patch
        with patch.object(self.gui.QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(target), "")):
            dialog.save()
        self.assertEqual(target.read_bytes(), data)
        dialog.close()

    def test_tall_display_minimap_and_sdk_generation(self):
        self.window(runner=VKX_RUNNER.replace("exit 0", 'echo "vkx amd-fg: available"\nexit 0'))
        size = self.s.combos["NATIV64_VKX_RESOLUTION"]
        size.setCurrentIndex(size.findData("3840x2560"))
        self.assertEqual(self.c.compose().set["NATIV64_VKX_RESOLUTION"], "3840x2560")
        radar = self.s.combos["NATIV64_VKX_MINIMAP_ZOOM"]
        self.assertEqual(radar.currentData(), "5")
        radar.setCurrentIndex(radar.findData("10"))
        self.assertEqual(self.c.compose().set["NATIV64_VKX_MINIMAP_ZOOM"], "10")
        self.c.store.set("card", "amd")
        self.c.store.set("NATIV64_VKX_UPSCALER", "fsr")
        self.s.refresh()
        motion = self.s.combos["NATIV64_VKX_MOTION_FG"]
        self.assertGreaterEqual(motion.findData("amd"), 0)
        motion.setCurrentIndex(motion.findData("amd"))
        self.assertTrue(self.s.combos["NATIV64_VKX_ANTI_LAG"].isEnabled())
        self.assertEqual(self.c.compose().set["NATIV64_VKX_MOTION_FG"], "amd")
        self.assertGreaterEqual(size.findData("1920x1200"), 0, "16:10 sizes too")
        self.assertEqual(size.currentData(), "3840x2560")
        self.c._answer = (0, "engines: vkx", "")
        self.s.refresh()
        self.assertEqual(motion.findData("amd"), -1)
        self.assertEqual(self.c.compose().set["NATIV64_VKX_MOTION_FG"], "off")

    def test_effects_on_both_cards(self):
        self.window()
        keys = ["NATIV64_VKX_" + k for k in ("VIGNETTE", "DEPTH_OF_FIELD", "HEAT_HAZE")]
        box = self.s.graphics_sections["Effects"]
        self.assertFalse(box.isHidden())
        for k in keys:
            combo = self.s.combos[k]
            self.assertEqual(combo.currentData(), "on")
            combo.setCurrentIndex(combo.findData("off"))
        self.c.store.set("card", "amd")
        self.s.refresh()
        self.assertTrue(all(k in self.shown() and self.c.compose().set[k] == "off" for k in keys))
        self.assertTrue(all(self.s.combos[k].currentData() == "off" for k in keys))
        buttons = {b.accessibleName(): b for b in box.findChildren(QtWidgets.QPushButton)}
        buttons["Reset Vignette"].click()
        self.assertEqual([self.c.compose().set[k] for k in keys], ["on", "off", "off"])

    def test_prepare_under_vkx_fills_the_pipeline_store(self):
        from nativ64_launcher import prepare as prep
        from nativ64_launcher.prepare import PrepareError
        from unittest.mock import patch
        # vkx_pipeline_cache reads the actual process environment. Never write
        # this synthetic pipeline store to a shared or user cache.
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "vkx-cache")}))
        self.window()
        tabs, run, page = self.w.tabs, self.w.run_page, self.w.prepare_page
        self.assertTrue(tabs.isTabVisible(page), "vkx's prepare is the shared port's prebuild")
        self.assertFalse(run.shader_details.isHidden())
        self.assertFalse(page.rebuild.isHidden(), "vkx can clear its pipeline store too")
        self.assertEqual(page.about.text(), self.gui.PreparePage.ABOUT)
        self.assertEqual(run.summary.text(), self.gui.FIRST_RUN)
        cache = self.c.vkx_pipeline_cache()
        self.assertEqual(self.c.preparer.stamp, cache / "prepare-stamp.txt", "the stamp is beside the store")
        self.w.files_ok = True  # the fixture has no game folder
        self.w.tick()
        self.assertIn("Not prepared yet", run.shaders.text())
        self.assertIn("Nothing cached yet.", run.shaders.text())
        with self.assertRaisesRegex(PrepareError, "changed"):
            self.c.prepare(clear=object())
        # A prebuild that ended: its stamp, as the runner writes it.
        binary = self.w.prepare_binary
        st = binary.stat()
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "pipelines.bin.dat").write_bytes(b"\0" * (2**30 // 4))
        (cache / "prepare-stamp.txt").write_text(
            f"base=vkx\nbinary={binary}\nbinary_size={st.st_size}\nbinary_mtime={int(st.st_mtime)}\n"
            f"host=NVIDIA GeForce {self.c.card()}\nend=done\nfinished={int(st.st_mtime)}\nseconds=640\n"
            "pipelines_made=25400\npipelines_failed=0\npipelines_refused=71\n")
        self.assertEqual(self.c.preparer.readiness(binary), "never", "a stamp without its index is stale")
        index = cache / "pipelines.bin.idx"
        index.write_bytes(bytes(64 + 48))
        self.assertEqual(self.c.preparer.readiness(binary), "ready")
        with (cache / "prepare-stamp.txt").open("a") as f:
            f.write("store=binary\nindex_bytes=112\ndata_bytes=268435456\nstore_header=" + bytes(64).hex() + "\n")
        index.write_bytes(b"X" * 112)
        self.assertEqual(self.c.preparer.readiness(binary), "never", "same size, different store")
        index.write_bytes(bytes(64))
        self.assertEqual(self.c.preparer.readiness(binary), "never")
        index.write_bytes(bytes(64 + 48))
        self.assertEqual(self.c.preparer.readiness(binary), "ready")
        # A stamp that names its translator: the runner's own decides, not the build.
        stamp_text = (cache / "prepare-stamp.txt").read_text()
        (cache / "prepare-stamp.txt").write_text(stamp_text + "translator=xlat-86-cb6658f947461038\n")
        with patch.object(prep, "runner_translator", return_value="xlat-86-ee226a9f69cd7aae"):
            self.assertEqual(self.c.preparer.readiness(binary), "other-translator")
            self.w.settings_changed()
            self.w.tick()
            self.assertIn("another shader translator", run.shaders.text())
            self.assertIn(prep.HINT_TRANSLATOR, run.hint.text())
            self.assertIn("with another shader translator", page.last.text())
        with patch.object(prep, "runner_translator", return_value="xlat-86-cb6658f947461038"):
            os.utime(binary, (st.st_atime, st.st_mtime + 60))
            self.assertEqual(self.c.preparer.readiness(binary), "ready", "rebuilt, same translator")
            os.utime(binary, (st.st_atime, st.st_mtime))
        self.w.settings_changed()
        self.w.tick()
        self.assertIn("Prepared for this card. 0 failed. 0.3 GiB cached.", run.shaders.text())
        self.assertIn("25400 shaders built, 0 failed, 71 without a translation, 640 s", page.last.text())
        # The runner's lines.
        p = prep.Progress()
        for line in ("prepare: begin base=vkx threads=30", "prepare: step pipelines total=25471",
                     "prepare: pipelines 1200/25471 made=1190 failed=5 refused=5 compiled=1100 there=30"):
            p.feed(line)
        self.assertEqual(p.status(), "Shaders: 1200 of 25471 (1190 built, 5 failed)")
        p.feed("prepare: end done base=vkx seconds=640 pipelines_made=25400 pipelines_there=0 pipelines_failed=0 "
               "pipelines_refused=71 pipelines_guessed=20000 stages=25471")
        self.assertEqual(p.status(), "Prepare done in 640 s. Shaders: 25400 built, 0 failed, 71 without a translation.")

    def test_clearing_under_vkx_deletes_binaries_and_keeps_what_prepare_builds_from(self):
        import fcntl
        from nativ64_launcher.prepare import PrepareError
        from unittest.mock import patch
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "vkx-cache")}))
        self.window()
        cache = self.c.vkx_pipeline_cache()
        cache.mkdir(parents=True)
        gone = ["pipelines.bin.idx", "pipelines.bin.dat", "pipelines.bin.idx.ded5754b184ed9bb",
                "pipelines.bin.dat.ded5754b184ed9bb", "vk_pipeline_cache.bin", "samplers.bin", "prepare-stamp.txt"]
        kept = ["pipelines.capture", "gpl_used_stages.bin", "gpl_used_pruned.bin", "gpl_post_boot_psos.bin",
                "compute_used.bin", "nativ64.lock", "heavy.lock", "pipelines.bin.lock"]
        for name in gone + kept:
            (cache / name).write_bytes(b"x" * 4096)
        mesa = self.c.paths.driver_caches / "mesa-cache"
        (mesa / "a").mkdir(parents=True)
        (mesa / "a" / "b").write_bytes(b"y" * 4096)
        plan = self.c.cache_inventory()
        names = [n for n, _ in plan.entries]
        self.assertEqual(sorted(names), sorted([f"vkx-pipelines/{n}" for n in gone] + ["driver-caches/mesa-cache"]))
        self.assertTrue(all((cache / n).exists() for n in gone), "a preview deletes nothing")
        # A run holding the store's lock: nothing goes.
        with (cache / "pipelines.bin.lock").open("rb") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            with self.assertRaisesRegex(PrepareError, "using the shader cache"):
                self.c.cache_inventory()
        (cache / "samplers.bin").write_bytes(b"z" * 8192)
        with self.assertRaisesRegex(PrepareError, "changed"):
            self.c.prepare(clear=plan)
        self.assertTrue((cache / "pipelines.bin.dat").exists())
        self.c.prepare(clear=self.c.cache_inventory())
        wait_for(lambda: not self.c.preparer.running())  # the fixture's runner exits at once
        for child in self.c.preparer._children:
            child.wait()
        self.assertEqual([n for n in gone if (cache / n).exists()], [])
        self.assertEqual([n for n in kept if not (cache / n).exists()], [])
        self.assertFalse(mesa.exists())

    def test_amd_does_not_start_on_a_dlss_profile(self):
        self.window(nodes=AMD_ONLY)
        self.assertEqual(self.row.preset.currentData(), "AMD 1080p")
        self.row.load_btn.click()
        self.assertEqual(self.c.compose().card, "amd")
        self.assertNotIn("NATIV64_VKX_NO_COMPUTE_BATCH", self.c.compose().set)
        self.assertFalse(self.w.run_page.card.isHidden())

    def test_nothing_clipped_at_the_minimum_window_size(self):
        from PySide6 import QtWidgets
        for nodes in (CARDS_HERE, AMD_ONLY):
            with self.subTest(nodes=len(nodes)):
                self.window(nodes=nodes)
                self.assertLessEqual(self.w.minimumSizeHint().width(), 900)
                self.w.show()
                self.w.resize(self.w.minimumSizeHint())
                self.w.tabs.setCurrentIndex(0)
                QtWidgets.QApplication.processEvents()
                note = self.row.note
                if note.text():
                    self.assertGreaterEqual(note.height(), note.heightForWidth(note.width()))
                for b in self.w.run_page.findChildren(QtWidgets.QPushButton):
                    if b.isVisible():
                        self.assertGreaterEqual(b.width(), b.sizeHint().width(), b.text())


if __name__ == "__main__":
    unittest.main()
