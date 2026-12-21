"""The Graphics card setting: NVIDIA (the fallback) leaves every run as it was; AMD gives the
run and the prepare the Radeon's name, Mesa's shader cache, Mesa's radv driver alone and
DRI_PRIME on the card, in place of NVIDIA's variables.

The binaries here are scripts of the tests; no real nativ64-run starts and no card is used.
sysfs, pci.ids and the Vulkan ICD folder are folders of the test's. Every test points the
launcher's checkout at a temporary folder.
"""

import io
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import close_window, fake_name, wait_for  # noqa: E402
from test_runner import RunnerHome  # noqa: E402
from test_prepare import FAKE_PREPARE  # noqa: E402

from nativ64_launcher import cards, cli, compose  # noqa: E402
from nativ64_launcher import paths as paths_mod  # noqa: E402
from nativ64_launcher import prepare as prep  # noqa: E402
from nativ64_launcher.core import Core  # noqa: E402
from nativ64_launcher.prepare import Preparer  # noqa: E402
from nativ64_launcher.settings import Store, Table, load_table  # noqa: E402

RUN = "/RUN-DIR"
CARD = compose.CARD_ID
NV_CACHE = ("__GL_SHADER_DISK_CACHE_PATH", "__GL_SHADER_DISK_CACHE_SIZE", "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP")
MESA = ("MESA_SHADER_CACHE_DIR", "MESA_SHADER_CACHE_MAX_SIZE")
DEVICE = ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_LOADER_LAYERS_DISABLE", "DRI_PRIME")
NO_AMD_MATCH = ("No AMD card matched the selected name. Check Settings > Graphics card. "
                "If you have an NVIDIA card, select NVIDIA.")
LAYERS = "VK_LAYER_NV_*,VK_LAYER_NVIDIA_*"
# A larp stamp's host= line, as the larp prepare writes it from pci.ids.
HOST_NVIDIA = "NVIDIA Corporation GB202 [GeForce RTX 5090] waves=32 views=1000000"
HOST_AMD = "Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070/9070 XT/9070 GRE] waves=32 views=1000000"
# pci.ids as the test machine's three cards need it: the RX 9070 XT, the integrated Radeon 610M (also
# AMD's) and the RTX 5090.
PCI_IDS = """# a comment
1002  Advanced Micro Devices, Inc. [AMD/ATI]
\t13c0  Granite Ridge [Radeon 610M]
\t\t1043 8877  a subsystem line
\t7550  Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]
\t\t1849 5403  Navi 48 XTX [Steel Legend Radeon RX 9070 XT]
10de  NVIDIA Corporation
\t2b85  GB202 [GeForce RTX 5090]
"""
CARDS_HERE = (("renderD128", "0000:05:00.0", 0x1002, 0x7550), ("renderD129", "0000:01:00.0", 0x10de, 0x2b85),
              ("renderD130", "0000:7f:00.0", 0x1002, 0x13c0))


def table_without_card() -> Table:
    """The table as it was before the Graphics card setting."""
    t = load_table()
    return Table(t.groups, [s for s in t.switches if s.id != CARD])


class CardHome(RunnerHome):
    AUTO = False  # True: Setup works as it does for players (test_autosetup)

    def setUp(self):
        super().setUp()
        self.fake_machine()
        if not self.AUTO:
            # These tests compare the card variables under the default settings: Custom, not Auto's.
            self.enterContext(patch.object(Store, "_auto", staticmethod(lambda own: False)))

    def fake_machine(self, nodes=CARDS_HERE, icds=("radeon_icd.json", "nvidia_icd.json"), where: str = "sys",
                     ids=PCI_IDS, vram=None) -> None:
        """sysfs render nodes, pci.ids and the ICD folder of the test's."""
        root = self.root / where
        drm, devices, icd = root / "class" / "drm", root / "devices", root / "icd.d"
        for d in (drm, devices, icd):
            d.mkdir(parents=True, exist_ok=True)
        for node, address, vendor, device in nodes:
            dev = devices / address
            dev.mkdir(exist_ok=True)
            if vram and address in vram:
                (dev / "mem_info_vram_total").write_text(str(vram[address]))
            (dev / "vendor").write_text(f"{vendor:#06x}\n")
            (dev / "device").write_text(f"{device:#06x}\n")
            (drm / node).mkdir()
            (drm / node / "device").symlink_to(dev)
        for name in icds:
            (icd / name).write_text("{}\n")
        self.drm, self.ids = drm, root / "pci.ids"
        self.ids.write_text(ids)
        self.paths.icd_dir = icd
        self.reload_paths()

    def reload_paths(self):
        repo, icd = self.paths.repo, self.paths.icd_dir
        self.paths = paths_mod.load(self.env, drm=self.drm, pci_ids=self.ids)
        self.paths.repo, self.paths.icd_dir = repo, icd

    def config(self, text: str) -> None:
        self.paths.config.mkdir(parents=True, exist_ok=True)
        self.paths.config_file.write_text(text)
        self.reload_paths()

    def compose(self, card: str, extra: str = "", values: dict | None = None) -> compose.Composed:
        core = Core(self.paths)
        core.store.set_many({CARD: card, **(values or {})}, extra=extra)
        return core.compose(RUN)

    @property
    def icd(self) -> str:
        return str(self.paths.icd_dir / "radeon_icd.json")


class Setting(CardHome):
    def test_it_is_first_and_nvidia_is_the_default(self):
        t = load_table()
        self.assertEqual(t.switches[0].id, CARD)
        s = t.by_id(CARD)
        self.assertEqual((s.var, s.group, s.label, s.default, s.apply, s.experiment, s.free),
                         (None, "engine", "Graphics card", "nvidia", "card", False, False))
        self.assertEqual([(c.value, c.label) for c in s.choices], [("nvidia", "NVIDIA"), ("amd", "AMD")])
        self.assertIn("Each card needs its own Prepare", s.description)
        self.assertNotIn("RTX", s.description + str(s.choices), "the names are config.toml's")
        self.assertNotIn("9070", s.description + str(s.choices))

    def test_only_one_detected_vendor_sets_the_default(self):
        amd = ("card0", "0000:01:00.0", 0x1002, 0x7550)
        nvidia = ("card1", "0000:02:00.0", 0x10de, 0x2b85)
        intel = ("card2", "0000:03:00.0", 0x8086, 0x1234)
        connector = ("card0-DP-1", "0000:04:00.0", 0x10de, 0x2b85)
        for i, (nodes, vendor) in enumerate([
            ((amd, CARDS_HERE[2], connector), "amd"), ((nvidia,), "nvidia"),
            ((amd, nvidia), None), ((nvidia, CARDS_HERE[2]), "nvidia"), ((CARDS_HERE[2],), "amd"), ((amd, intel), "amd"), ((intel,), None), ((), None),
        ]):
            with self.subTest(nodes=nodes):
                self.fake_machine(nodes=nodes, where=f"drm{i}")
                self.assertEqual(self.paths.detected.sole_vendor(), vendor)
                core = Core(self.paths)
                expected = vendor or "nvidia"
                self.assertEqual(core.store.values()[CARD], expected)
                self.assertEqual(core.default_compose().card, expected)
                self.assertEqual(core.preparer.card(), self.paths.card_name(expected))
                self.assertFalse(self.paths.own_settings.exists())

    def test_firmware_identifies_integrated_gpu_even_without_pci_ids(self):
        nvidia, onboard = CARDS_HERE[1:]
        self.fake_machine((nvidia, onboard), where="firmware-label", ids="")
        (self.drm / onboard[0] / "device" / "label").write_text("Integrated Graphics Controller\n")
        self.reload_paths()
        self.assertEqual(self.paths.detected.sole_vendor(), "nvidia")

    def test_nvidia_and_vega_mobile_apu_prefers_nvidia(self):
        nvidia, onboard = CARDS_HERE[1:]
        self.fake_machine((nvidia, onboard), where="vega-mobile", ids=PCI_IDS.replace(
            "Granite Ridge [Radeon 610M]", "Cezanne [Radeon Vega Series / Radeon Vega Mobile Series]"))
        self.assertEqual(self.paths.detected.sole_vendor(), "nvidia")

    def test_explicit_choice_survives_detection_and_reset_restores_it(self):
        core = Core(self.paths)  # mixed vendors, default NVIDIA
        auto = core.store.snapshot()
        core.store.set(CARD, "nvidia")
        self.fake_machine(nodes=(CARDS_HERE[0],), where="amd-only")
        core = Core(self.paths)
        self.assertEqual(core.compose().card, "nvidia")
        core.store.apply_snapshot(auto)
        self.assertEqual(core.compose().card, "amd")
        core.store.apply_snapshot(core.presets.get("1080p native"))
        self.assertEqual(core.compose().card, "nvidia")
        core.store.defaults()
        self.assertEqual(core.compose().card, "amd")
        self.assertNotIn(CARD, core.store.own().values)

    def test_it_is_stored_in_the_launchers_settings(self):
        core = Core(self.paths)
        self.assertEqual(core.store.values()[CARD], "nvidia")
        core.store.set(CARD, "amd")
        self.assertIn('"card": "amd"', self.paths.own_settings.read_text())
        self.assertFalse(self.paths.victory_settings.exists())
        self.assertEqual(Core(self.paths).store.values()[CARD], "amd", "read back from the settings file")
        core.store.set(CARD, "nvidia")
        self.assertEqual(core.store.own().values[CARD], "nvidia")

    def test_the_cli_stores_it(self):
        core = Core(self.paths)
        err = io.StringIO()
        self.assertEqual(cli.main(["--card", "amd"], core=core, out=io.StringIO(), err=err), 0)
        self.assertEqual(err.getvalue(), "card: AMD (Radeon RX 9070)\n")
        self.assertEqual(Core(self.paths).store.values()[CARD], "amd")
        err = io.StringIO()
        self.assertEqual(cli.main(["--card", "nvidia"], core=core, out=io.StringIO(), err=err), 0)
        self.assertEqual(err.getvalue(), "card: NVIDIA (GeForce RTX 5090)\n")
        self.assertEqual(core.store.own().values[CARD], "nvidia")
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            cli.parser().parse_args(["--card", "intel"])

    def test_the_cli_with_a_card_and_print_env(self):
        core = Core(self.paths)
        out, err = io.StringIO(), io.StringIO()
        self.runner_binary()
        self.assertEqual(cli.main(["--card", "amd", "--print-env"], core=core, out=out, err=err), 0)
        self.assertEqual(err.getvalue().splitlines()[0], "card: AMD (Radeon RX 9070)")
        lines = out.getvalue().splitlines()
        self.assertIn("NATIV64_GPU=Radeon RX 9070", lines)
        self.assertIn("DRI_PRIME=pci-0000_05_00_0!", lines)
        self.assertIn(f"MESA_SHADER_CACHE_DIR={self.paths.state / 'larp-cache' / 'mesa-cache'}", lines)

    def test_config_toml_names_the_cards(self):
        self.assertEqual(self.paths.cards, {"nvidia": "GeForce RTX 5090", "amd": "Radeon RX 9070"})
        self.config('card_nvidia = "RTX 4090"\ncard_amd = "9070 XT"\n')
        self.assertEqual(self.paths.cards, {"nvidia": "RTX 4090", "amd": "9070 XT"})
        core = Core(self.paths)
        self.assertEqual(core.compose(RUN).set["NATIV64_GPU"], "RTX 4090")
        core.store.set(CARD, "amd")
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_GPU"], "9070 XT")
        self.assertEqual(c.set["DRI_PRIME"], "pci-0000_05_00_0!", "the pci.ids name holds it too")
        # "Radeon RX 9070 XT" is in the Vulkan name but not in pci.ids ("Radeon RX 9070/9070 XT/9070 GRE").
        self.config('card_amd = "Radeon RX 9070 XT"\n')
        c = Core(self.paths).compose(RUN)
        self.assertNotIn("DRI_PRIME", c.set)
        self.assertIn(NO_AMD_MATCH, c.notes)
        self.config('card_amd = "  "\n')
        self.assertEqual(self.paths.cards, {"nvidia": "GeForce RTX 5090", "amd": "Radeon RX 9070"}, "a blank name: the default")

    def test_a_value_the_launcher_does_not_know_is_nvidia_with_a_note(self):
        core = Core(self.paths)
        core.store.set(CARD, "intel")
        c = core.compose(RUN)
        self.assertEqual(c.card, "nvidia")
        self.assertEqual(c.set["NATIV64_GPU"], "GeForce RTX 5090")
        self.assertIn("Graphics card: 'intel' is not a card the launcher knows; NVIDIA's is used", c.notes)


class NvidiaUnchanged(CardHome):
    """With NVIDIA the environment is byte for byte what it was before the setting."""

    def test_default_card_keeps_the_environment_unchanged(self):
        core = Core(self.paths)
        old = table_without_card()
        for values, extra in (({}, ""), ({"NATIV64_VKX_DSP_GAIN": "1", "NATIV64_WINDOW": "windowed",
                                          "NVPRESENT_ENABLE_SMOOTH_MOTION": "1"}, "FOO=1 -u VICTORY_THIN"),
                              ({}, "NATIV64_RUN=/own -u __GL_SHADER_DISK_CACHE_PATH")):
            core.store.defaults()
            core.store.set_many({CARD: "nvidia", **values}, extra=extra)
            now = compose.compose(self.paths, core.table, core.store.values(),
                                  core.store.extra(), RUN)
            before = compose.compose(self.paths, old,
                                     {k: v for k, v in core.store.values().items() if k != CARD},
                                     core.store.extra(), RUN)
            self.assertEqual("\n".join(now.lines()).encode(), "\n".join(before.lines()).encode(), extra)
            self.assertEqual((now.source, now.notes), (before.source, before.notes))
            self.assertEqual(now.warnings, before.warnings)
            self.assertEqual(compose.differences(now, compose.defaults(self.paths, core.table, RUN)),
                             compose.differences(before, compose.defaults(self.paths, old, RUN)))

    def test_the_card_variables_are_the_ones_play_runs_used(self):
        c = Core(self.paths).compose(RUN)
        self.assertEqual(c.card, "nvidia")
        self.assertEqual((c.set["NATIV64_GPU"], c.source["NATIV64_GPU"]), ("GeForce RTX 5090", "fixed"))
        self.assertEqual([(k, c.set[k], c.source[k]) for k in NV_CACHE], [
            ("__GL_SHADER_DISK_CACHE_PATH", str(self.paths.state / "larp-cache" / "nvidia-glcache"), "engine"),
            ("__GL_SHADER_DISK_CACHE_SIZE", "17179869184", "fixed"),
            ("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1", "fixed")])
        for k in ("VICTORY_ADAPTER", *MESA, *DEVICE):
            self.assertNotIn(k, c.set)
        self.assertEqual([w for w in c.notes if "AMD" in w], [])
        self.assertEqual(Core(self.paths).differences(c), [])

    def test_smooth_motion_stays_with_nvidia(self):
        c = self.compose("nvidia", values={"NVPRESENT_ENABLE_SMOOTH_MOTION": "1"})
        self.assertEqual(c.set["NVPRESENT_ENABLE_SMOOTH_MOTION"], "1")


class Amd(CardHome):
    def test_amd_differs_from_nvidia_in_these_variables_only(self):
        nv, amd = self.compose("nvidia"), self.compose("amd")
        changed = {k: v for k, v in amd.set.items() if nv.set.get(k) != v}
        self.assertEqual(changed, {
            "NATIV64_VKX_ANTI_LAG": "on",  # Radeon's own; NVIDIA's runs unset it
            "NATIV64_VKX_AMDGPU_STEER": "off",  # Radeon's own too (card_policy radeon-checks)
            "NATIV64_VKX_CARRY_GUARD": "on",
            "NATIV64_GPU": "Radeon RX 9070",
            "MESA_SHADER_CACHE_DIR": str(self.paths.state / "larp-cache" / "mesa-cache"),
            "MESA_SHADER_CACHE_MAX_SIZE": "16G",
            "VK_DRIVER_FILES": self.icd,
            "VK_ICD_FILENAMES": self.icd,
            "VK_LOADER_LAYERS_DISABLE": LAYERS,
            "DRI_PRIME": "pci-0000_05_00_0!",
        })
        # NVIDIA's own (DLSS, Reflex, custom shaders) are unset with AMD; see test_engines for the vkx switches.
        self.assertEqual([k for k in nv.set if k not in amd.set and k not in amd.unset], list(NV_CACHE))
        self.assertEqual(amd.card, "amd")
        self.assertEqual([n for n in amd.notes if n.startswith("AMD card: ") and "unset" in n], [])

    def test_the_differences_name_the_card(self):
        core = Core(self.paths)
        core.store.set(CARD, "amd")
        drivers = self.paths.state / "larp-cache"  # the drivers' caches' folder keeps its name
        self.assertEqual(core.differences(), [
            "NATIV64_VKX_AMDGPU_STEER=off    [default]",
            "NATIV64_VKX_CARRY_GUARD=on    [default]",
            "NATIV64_VKX_ANTI_LAG=on    [default]",
            "NATIV64_GPU=Radeon RX 9070    [card]",
            f"MESA_SHADER_CACHE_DIR={drivers / 'mesa-cache'}    [engine]",
            "MESA_SHADER_CACHE_MAX_SIZE=16G    [card]",
            f"VK_DRIVER_FILES={self.icd}    [card]",
            f"VK_ICD_FILENAMES={self.icd}    [card]",
            f"VK_LOADER_LAYERS_DISABLE={LAYERS}    [card]",
            "DRI_PRIME=pci-0000_05_00_0!    [card]",
            "-u NATIV64_VKX_REFLEX (default NATIV64_VKX_REFLEX=on)    [card]",
            "-u NATIV64_VKX_DLSS_PRESET    [card]",
            "-u NATIV64_VKX_DLSS_PATH    [card]",
            "-u NATIV64_VKX_DLSS_NR_DLL    [card]",
            "-u NVPRESENT_ENABLE_SMOOTH_MOTION    [card]",
            "-u NATIV64_VKX_CUSTOM_SCOPE (default NATIV64_VKX_CUSTOM_SCOPE=all)    [card]",
            "-u NATIV64_VKX_HEAP_WATCH (default NATIV64_VKX_HEAP_WATCH=off)    [card]",
            f"__GL_SHADER_DISK_CACHE_PATH not set (default __GL_SHADER_DISK_CACHE_PATH={drivers / 'nvidia-glcache'})",
            "__GL_SHADER_DISK_CACHE_SIZE not set (default __GL_SHADER_DISK_CACHE_SIZE=17179869184)",
            "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP not set (default __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1)",
        ])

    def test_nvidias_variables_from_the_settings_are_unset(self):
        c = self.compose("amd", values={"NVPRESENT_ENABLE_SMOOTH_MOTION": "1"})
        self.assertNotIn("NVPRESENT_ENABLE_SMOOTH_MOTION", c.set)
        self.assertIn("NVPRESENT_ENABLE_SMOOTH_MOTION", c.unset)
        self.assertEqual(c.source["NVPRESENT_ENABLE_SMOOTH_MOTION"], "card")
        self.assertIn("-u NVPRESENT_ENABLE_SMOOTH_MOTION", c.lines())
        c = self.compose("amd", "NVPRESENT_ENABLE_SMOOTH_MOTION=1 __GL_SYNC_TO_VBLANK=0")
        self.assertEqual((c.set["NVPRESENT_ENABLE_SMOOTH_MOTION"], c.set["__GL_SYNC_TO_VBLANK"]), ("1", "0"),
                         "the extra line still wins")
        self.assertNotIn("NVPRESENT_ENABLE_SMOOTH_MOTION", c.unset)

    def test_the_extra_line_still_wins(self):
        c = self.compose("amd", "NATIV64_GPU=9070XT MESA_SHADER_CACHE_MAX_SIZE=4G DRI_PRIME=1 -u VK_DRIVER_FILES")
        self.assertEqual((c.set["NATIV64_GPU"], c.source["NATIV64_GPU"]), ("9070XT", "extra"))
        self.assertEqual((c.set["MESA_SHADER_CACHE_MAX_SIZE"], c.set["DRI_PRIME"]), ("4G", "1"))
        self.assertIn("VK_DRIVER_FILES", c.unset)
        self.assertIn("NATIV64_GPU=9070XT from the extra line picks the card; the driver's cache variables "
                      "still follow the Graphics card setting (amd)", c.notes)
        c = self.compose("amd", "MESA_SHADER_CACHE_DIR=/own/mesa")
        self.assertEqual((c.set["MESA_SHADER_CACHE_DIR"], c.source["MESA_SHADER_CACHE_DIR"]), ("/own/mesa", "extra"))
        c = self.compose("nvidia", "'NATIV64_GPU=Radeon RX 9070'")
        self.assertEqual(c.set["NATIV64_GPU"], "Radeon RX 9070")
        self.assertIn("__GL_SHADER_DISK_CACHE_PATH", c.set)
        self.assertNotIn("DRI_PRIME", c.set, "the setting's card picks the device variables")
        self.assertTrue([n for n in c.notes if n.startswith("NATIV64_GPU=Radeon RX 9070 from the extra line")])
        c = self.compose("amd", "'NATIV64_GPU=Radeon RX 9070'")
        self.assertFalse([n for n in c.notes if "NATIV64_GPU" in n], "the setting's own name: nothing to say")

    def test_a_default_engine_run_on_the_amd_card_has_no_card_warning(self):
        core = Core(self.paths)
        self.runner_binary()
        core.store.set(CARD, "amd")
        self.assertEqual([h for h in core.run_compose()(RUN).header if "AMD" in h], [])
        core.store.set(CARD, "nvidia")
        self.assertEqual([h for h in core.run_compose()(RUN).header if "AMD" in h], [])


class FindingTheCard(CardHome):
    def test_radeon_pci_revision_selects_exact_variant(self):
        from nativ64_launcher.cards import detect_cards
        ids = self.root / "amdgpu.ids"
        ids.write_text("1.0.0\n# model by revision\n7550, C3, AMD Radeon RX 9070\n"
                       "7550, C0, AMD Radeon RX 9070 XT\n7550, C2, AMD Radeon RX 9070 GRE\n")
        for revision, name in [("c0", "9070 XT"), ("c2", "9070 GRE"), ("c3", "9070"), ("ff", "9070")]:
            (self.drm / "renderD128/device/revision").write_text("0x" + revision)
            cards = detect_cards(self.drm, self.ids, amd_ids=ids)
            self.assertEqual(cards.names()["amd"], "Radeon RX " + name)
            self.assertEqual(cards.amd_addresses("Radeon RX " + name), [CARDS_HERE[0][1]])
            self.assertEqual(cards.names()["nvidia"], "GeForce RTX 5090")
        self.assertEqual(detect_cards(self.drm, self.ids, amd_ids=self.root / "missing").names()["amd"],
                         "Radeon RX 9070")

    def test_detected_name_and_address_agree_when_apu_is_first(self):
        onboard = ("renderD128", "0000:06:00.0", 0x1002, 0x13c0)
        discrete = ("renderD129", "0000:0a:00.0", 0x1002, 0x7550)
        duplicate = ("card1", *discrete[1:])
        self.fake_machine((onboard, discrete, duplicate), where="apu-first",
                          ids=PCI_IDS.replace("Radeon RX 9070/9070 XT/9070 GRE", "Radeon RX 7900 XT"),
                          vram={onboard[1]: 512 << 20, discrete[1]: 20 << 30})
        core = Core(self.paths)
        self.assertEqual(core.compose().card, "amd")
        self.assertEqual(core.card(), "Radeon RX 7900 XT")
        self.assertEqual(core.compose().set["DRI_PRIME"], "pci-0000_0a_00_0!")
        self.assertEqual(self.paths.detected.amd_addresses("Radeon 610M"), [onboard[1]])

    def test_missing_pci_ids_uses_vendor_and_prefers_larger_amd_vram(self):
        small, big = CARDS_HERE[0], CARDS_HERE[2]
        self.fake_machine((small, big), where="no-ids", ids="", vram={small[1]: 512 << 20, big[1]: 8 << 30})
        self.ids.unlink()
        self.reload_paths()
        self.assertEqual(self.paths.cards, {"amd": "AMD", "nvidia": "NVIDIA"})
        self.assertEqual(Core(self.paths).compose().set["DRI_PRIME"], "pci-0000_7f_00_0!")

    def test_name_precedence_and_no_bracket_fallback(self):
        self.fake_machine(where="new-names", ids=PCI_IDS.replace("GeForce RTX 5090", "GeForce RTX 4080")
                          .replace("Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]", "Navi 48"))
        self.assertEqual(self.paths.cards, {"nvidia": "GeForce RTX 4080", "amd": "AMD"})
        self.env.update(NATIV64_CARD_NVIDIA="  RTX 4080  ", NATIV64_CARD_AMD="Navi 48")
        self.reload_paths()
        self.assertEqual(self.paths.cards, {"nvidia": "RTX 4080", "amd": "Navi 48"})
        self.config('card_nvidia = "GeForce"\ncard_amd = " "\n')
        self.assertEqual(self.paths.cards, {"nvidia": "GeForce", "amd": "Navi 48"})
        self.assertEqual(Core(self.paths).card(), "GeForce")

    def test_two_nvidia_cards_auto_and_prepare_follow_the_named_one(self):
        screens = ("renderD128", "0000:01:00.0", 0x10de, 0x1f08)
        renders = ("renderD129", "0000:02:00.0", 0x10de, 0x2204)
        self.fake_machine((screens, renders), where="two-nvidia",
                          ids=PCI_IDS + "\t1f08  TU106 [GeForce RTX 2060 Rev. A]\n\t2204  GA102 [GeForce RTX 3090]\n")
        core = Core(self.paths)
        probed = []
        core.vram_probe = lambda address: probed.append(address) or 0
        # No name chosen: the first of two tied cards, as before.
        self.assertEqual(core.chosen_device("nvidia").address, screens[1])
        self.config('card_nvidia = "GeForce RTX 3090"\n')
        core = Core(self.paths)
        core.vram_probe = lambda address: probed.append(address) or 0
        self.assertEqual(core.compose().set["NATIV64_GPU"], "GeForce RTX 3090")
        facts = core.card_facts("nvidia")
        self.assertEqual((facts.model, facts.vram_mib), ("GeForce RTX 3090", 24576))
        self.assertEqual(probed[-1], renders[1])
        core.store.set_many({CARD: "nvidia"})
        self.assertEqual(core.card_pci_ids(), (0x10de, 0x2204))
        # A shorter name matches too; the exact model wins over a longer one that contains it.
        self.config('card_nvidia = "RTX 3090"\n')
        self.assertEqual(Core(self.paths).chosen_device("nvidia").address, renders[1])
        self.config('card_nvidia = "NVIDIA GeForce RTX 2060 Rev. A"\n')
        self.assertEqual(Core(self.paths).chosen_device("nvidia").address, screens[1])

    def test_the_integrated_radeon_is_not_the_card(self):
        self.assertEqual(self.paths.detected.amd_addresses("Radeon RX 9070"), ["0000:05:00.0"])
        self.assertEqual(self.paths.detected.amd_addresses("Radeon"),
                         ["0000:05:00.0"], "a broad name prefers discrete graphics")
        self.assertEqual(self.paths.detected.amd_addresses("GeForce RTX 5090"), [], "AMD's only")

    def test_not_exactly_one_card_no_dri_prime_and_a_note(self):
        self.fake_machine(nodes=CARDS_HERE[1:], where="sys-none")
        self.config('card_amd = "Radeon RX 9070"\n')
        c = self.compose("amd")
        self.assertNotIn("DRI_PRIME", c.set)
        self.assertIn(NO_AMD_MATCH, c.notes)
        self.assertEqual(c.set["VK_DRIVER_FILES"], str(self.paths.icd_dir / "radeon_icd.json"), "the rest is set")
        two = (*CARDS_HERE, ("renderD131", "0000:08:00.0", 0x1002, 0x7550))
        self.fake_machine(nodes=two, where="sys-two")
        c = self.compose("amd")
        self.assertNotIn("DRI_PRIME", c.set)
        self.assertTrue([n for n in c.notes if n.startswith("AMD card: 2 AMD cards named 'Radeon RX 9070' found")])

    def test_play_page_warns_when_resizable_bar_is_off(self):
        from test_bus import write_function
        root = self.root / "sys-bar" / "devices"
        nv = "pci0000:00/0000:00:01.1/0000:01:00.0"
        amd = "pci0000:00/0000:00:01.2/0000:05:00.0"
        write_function(root / "pci0000:00/0000:00:01.1", (16, 16))
        write_function(root / "pci0000:00/0000:00:01.2", (4, 4))
        nodes = (("renderD128", amd, 0x1002, 0x7550), ("renderD129", nv, 0x10de, 0x2b85))
        self.fake_machine(nodes=nodes, where="sys-bar")
        write_function(root / nv, (16, 16), bar=256 << 20, resize="ff00")
        write_function(root / amd, (4, 16), bar=16 << 30, vram=16 << 30)
        core = Core(self.paths)
        nvidia = core.card_status(self.compose("nvidia"))
        self.assertIn("Resizable BAR looks off", nvidia)
        self.assertNotIn("PCIe lanes", nvidia)
        radeon = core.card_status(self.compose("amd"))
        self.assertNotIn("Resizable BAR", radeon)
        self.assertIn("4 PCIe lanes of the 16", radeon)

    def test_config_toml_may_name_the_cards_address(self):
        self.config('card_amd_pci = "0000:0a:00.0"\n')
        self.assertEqual(self.compose("amd").set["DRI_PRIME"], "pci-0000_0a_00_0!")
        self.config('card_amd_pci = "pci-0000_0b_00_0!"\n')
        self.assertEqual(self.compose("amd").set["DRI_PRIME"], "pci-0000_0b_00_0!")

    def test_no_radv_manifest_no_driver_variables_and_a_note(self):
        self.fake_machine(icds=("nvidia_icd.json", "lvp_icd.json"), where="sys-noicd")
        c = self.compose("amd")
        for k in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
            self.assertNotIn(k, c.set)
        self.assertIn(f"AMD card: no Mesa radv manifest (radeon_icd*.json) in {self.paths.icd_dir}; "
                      "VK_DRIVER_FILES and VK_ICD_FILENAMES not set", c.notes)
        self.assertEqual(c.set["VK_LOADER_LAYERS_DISABLE"], LAYERS)

    def test_the_64_bit_manifest_comes_first(self):
        self.fake_machine(icds=("radeon_icd.i686.json", "radeon_icd.x86_64.json"), where="sys-multi")
        self.assertEqual(cards.radeon_icd(self.paths.icd_dir), self.paths.icd_dir / "radeon_icd.x86_64.json")
        self.fake_machine(icds=("radeon_icd.i686.json",), where="sys-32")
        self.assertEqual(cards.radeon_icd(self.paths.icd_dir), self.paths.icd_dir / "radeon_icd.i686.json")
        self.assertIsNone(cards.radeon_icd(self.root / "nowhere"))

    def test_pci_names_as_the_larp_prepare_makes_them(self):
        self.assertEqual(self.paths.detected.devices[0].pci_name,
                         "Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]")
        self.assertEqual(cards.dri_prime("0000:05:00.0"), "pci-0000_05_00_0!")


class DriverCache(CardHome):
    def test_each_card_gets_its_drivers_cache(self):
        state = self.paths.state
        self.assertEqual(compose.driver_cache(state), [
            ("__GL_SHADER_DISK_CACHE_PATH", str(state / "larp-cache" / "nvidia-glcache")),
            ("__GL_SHADER_DISK_CACHE_SIZE", str(16 * 1024 ** 3)),
            ("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1")])
        self.assertEqual(compose.driver_cache(state, "amd"), [
            ("MESA_SHADER_CACHE_DIR", str(state / "larp-cache" / "mesa-cache")),
            ("MESA_SHADER_CACHE_MAX_SIZE", "16G")])

    def test_the_mesa_folder_is_made_as_nvidias_is(self):
        c = self.compose("amd")
        folder = self.paths.state / "larp-cache" / "mesa-cache"
        self.assertFalse(folder.exists())
        compose.make_driver_cache(c.environ({}))
        self.assertTrue(folder.is_dir())
        self.assertFalse((self.paths.state / "larp-cache" / "nvidia-glcache").exists())


class Prepare(CardHome):
    def started_env(self, core: Core) -> dict:
        core.runner_answer()  # asked before Popen is a mock (subprocess.run uses it too)
        with patch("nativ64_launcher.prepare.subprocess.Popen") as popen:
            popen.return_value.pid = 1 << 30  # no such process
            core.prepare()
        return popen.call_args[1]["env"]

    def test_the_prepare_gets_the_runs_card(self):
        core = self.runner_core()
        self.runner_binary()
        core.store.set_many({CARD: "amd", "NVPRESENT_ENABLE_SMOOTH_MOTION": "1"})
        env = self.started_env(core)
        run = core.run_compose()(RUN).environ(os.environ)
        for k in ("NATIV64_GPU", "NATIV64_D3D12", *MESA, *DEVICE):
            self.assertEqual(env.get(k), run.get(k), k)
        self.assertEqual((env["NATIV64_GPU"], env["DRI_PRIME"]), ("Radeon RX 9070", "pci-0000_05_00_0!"))
        self.assertNotIn("NVPRESENT_ENABLE_SMOOTH_MOTION", env)
        self.assertEqual([k for k in NV_CACHE if k in env and k not in os.environ], [])
        self.assertTrue((self.paths.state / "larp-cache" / "mesa-cache").is_dir())
        self.assertEqual((core.preparer.current().card, core.preparer.current().base), ("Radeon RX 9070", "vkx"))
        os.unlink(core.preparer.current_file)

    def test_a_card_left_out_of_the_extra_line_is_run_native_shs_default(self):
        core = self.runner_core()
        self.runner_binary()
        core.store.set_many({CARD: "amd"}, extra="-u NATIV64_GPU")
        self.assertEqual(self.started_env(core)["NATIV64_GPU"], "RTX 5090", "as run-native.sh gives the run")
        self.assertEqual(core.card(), "RTX 5090")

    def stamp(self, binary, host: str | None) -> None:
        """A finished vkx prepare's stamp beside the test's pipeline store, with a store it names."""
        st = binary.stat()
        folder = Path(os.environ["XDG_CACHE_HOME"]) / "nativ64/vkx-pipelines"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "vk_pipeline_cache.bin").write_bytes(b"\0" * 64)
        (folder / "prepare-stamp.txt").write_text(
            f"base=vkx\nbinary={binary}\nbinary_size={st.st_size}\nbinary_mtime={int(st.st_mtime)}\nend=done\n"
            + (f"host={host}\n" if host is not None else "") + f"finished={int(time.time())}\n")

    def test_a_stamp_of_the_other_card_shows_the_hint(self):
        core = self.runner_core()
        b = self.runner_binary()
        self.stamp(b, HOST_NVIDIA)
        self.assertFalse(core.preparer.unprepared())
        self.assertFalse(core.preparer.other_card())
        core.store.set(CARD, "amd")
        self.assertTrue(core.preparer.unprepared())
        self.assertTrue(core.preparer.other_card())
        self.stamp(b, HOST_AMD)
        self.assertFalse(core.preparer.unprepared())
        core.store.set(CARD, "nvidia")
        self.assertTrue(core.preparer.unprepared())
        core.store.set_many({}, extra="'NATIV64_GPU=Radeon RX 9070'")
        self.assertFalse(core.preparer.unprepared(), "the extra line's card is the run's")
        self.stamp(b, "card unknown waves=32 views=1000000")
        self.assertTrue(core.preparer.unprepared(), "a prepare that found no card is not this card's")

    def test_the_stamp_check(self):
        self.assertTrue(prep.other_card({"host": HOST_NVIDIA}, "Radeon RX 9070"))
        self.assertFalse(prep.other_card({"host": HOST_AMD}, "Radeon RX 9070"))
        self.assertFalse(prep.other_card({"host": HOST_AMD}, "Radeon RX 9070 XT"))
        self.assertTrue(prep.other_card({"host": HOST_AMD}, "Radeon RX 7900 XT"))
        self.assertTrue(prep.other_card({"host": "AMD Radeon RX 9070 (RADV)"}, "Radeon RX 9070 XT"))
        self.assertFalse(prep.other_card({"binary": "/x"}, "Radeon RX 9070"))
        self.assertFalse(prep.other_card({"host": HOST_NVIDIA}, None))


class Window(CardHome):
    def setUp(self):
        super().setUp()
        from PySide6 import QtCore, QtWidgets

        from nativ64_launcher import gui
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.tip = QtCore.Qt.ItemDataRole.ToolTipRole
        self.c, _ = self.core()
        self.w = gui.MainWindow(self.c)

    def tearDown(self):
        close_window(self.w)
        super().tearDown()

    def test_picking_amd(self):
        combo = self.w.settings.combos[CARD]
        self.assertEqual([combo.itemText(i) for i in range(combo.count())],
                         ["Automatic: GeForce RTX 5090", "NVIDIA: GeForce RTX 5090", "AMD: Radeon RX 9070"])
        self.assertNotIn("AMD", self.w.run_page.hint.text())
        combo.setCurrentIndex(1)
        combo.activated.emit(1)
        self.assertEqual(self.c.store.own().values[CARD], "nvidia")
        combo.setCurrentIndex(2)
        combo.activated.emit(2)
        self.assertEqual(self.c.store.values()[CARD], "amd")
        diff = self.w.settings.diff.toPlainText()
        self.assertIn("NATIV64_GPU=Radeon RX 9070    [card]", diff)
        self.assertIn("DRI_PRIME=pci-0000_05_00_0!    [card]", diff)
        self.w.tick()

    def test_the_description_shows_the_names(self):
        from PySide6 import QtWidgets
        texts = [w.text() for w in self.w.settings.findChildren(QtWidgets.QLabel)]
        self.assertTrue([t for t in texts if "NVIDIA is the card whose name holds “GeForce RTX 5090”" in t
                         and "AMD is the card whose name holds “Radeon RX 9070”" in t])

    def test_a_prepare_of_the_other_card_is_named(self):
        b = self.runner_binary()
        Prepare.stamp(self, b, HOST_NVIDIA)
        self.w.settings.refresh()
        self.w.tick()
        self.assertNotIn(prep.HINT_CARD, self.w.run_page.hint.text())
        self.w.settings.combos[CARD].setCurrentIndex(2)
        self.w.settings.combos[CARD].activated.emit(2)
        self.w.tick()
        self.assertEqual(self.w.run_page.hint.text().splitlines()[-1],
                         "The shader cache was prepared for another card. Check Settings > Graphics card, "
                         "then press Prepare for the selected card.")
        self.assertIn("(for another card than the chosen one)", self.w.prepare_page.last.text())


if __name__ == "__main__":
    unittest.main()
