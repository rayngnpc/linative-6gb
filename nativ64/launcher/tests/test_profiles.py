"""Built-in profiles (profiles.toml): listed with the user's presets and marked, loaded as a
preset is, never deleted or written over, and every id and value the table's.

The profiles' values are checked against switches.toml here, so a change of the table that
leaves a profile behind fails a test. Nothing here starts the title or uses a card.
"""

import io
import json
import os
import re
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome  # noqa: E402

from nativ64_launcher import cli, compose  # noqa: E402
from nativ64_launcher.core import Core  # noqa: E402
from nativ64_launcher.settings import PROFILES, Presets, check_profiles, load_profiles, load_table  # noqa: E402

RUN = "/RUN-DIR"
CARD = compose.CARD_ID
# The first is where the list starts.
VKX_DLSS_PROFILES = ["1440p DLSS", "4K DLSS", "4K DLSS Quality", "1440p DLAA", "1440p DLSS 5"]


def names() -> list[str]:
    return list(load_profiles())


def card_of(name: str) -> str:
    """The card a built-in profile is for: AMD's say so in their name."""
    return "amd" if " AMD " in f" {name} " else "nvidia"


class TheFile(unittest.TestCase):
    def test_the_list(self):
        listed = names()
        self.assertEqual(listed[0], "1440p DLSS")
        self.assertNotIn("RTX 30/40 Compatibility (experimental)", listed)
        self.assertIn("RTX 30/40 diagnostics", listed)
        self.assertIn("RTX 30/40 shader diagnostics", listed)
        # Safe Vulkan Paths are fixed on for these cards and include what this profile turned on.
        self.assertNotIn("RTX 30/40 state diagnostics", listed)

    def test_no_profile_names_an_old_variable(self):
        text = PROFILES.read_text()
        body = text.split("\n[[profile]]\n", 1)[1]
        self.assertEqual(re.findall(r"\bLARP_[A-Z0-9_]+", body), [])
        for p in load_profiles().values():
            self.assertFalse([k for k in p.values if k.startswith("LARP_")], p.name)
            self.assertNotIn("LARP_", p.extra, p.name)

    def test_rtx_diagnostics_record_push_state_without_changing_it(self):
        presets = Presets(Path("/dev/null"))
        first = presets.profile("RTX 30/40 diagnostics", {})["values"]
        self.assertEqual((first["NATIV64_VKX_PUSH_HISTORY"], first["NATIV64_VKX_NV_DIAGNOSTICS"]), ("on", "on"))
        self.assertEqual((first.get("NATIV64_VKX_COMPUTE_REEMIT", "off"), first.get("NATIV64_VKX_NULL_TABLE_GUARD", "off")),
                         ("off", "off"))

    def test_vkx_profiles_cover_native_upscale_and_generation_without_stacking(self):
        presets = Presets(Path("/dev/null"))
        coverage = {"amd": set(), "nvidia": set()}
        for name, profile in presets.profiles().items():
            if profile.changes_only or "diagnostics" in name.lower():
                continue
            snap = presets.profile(name, {})
            v = snap["values"]
            self.assertFalse(snap["extra"], name)
            self.assertEqual(v["NATIV64_VKX_FRAME_RATE"], "60", name)
            self.assertNotEqual(v.get("NATIV64_XAPU_WORKER", ""), "0", name)  # Opus worker: on by default
            self.assertNotIn("NATIV64_VKX_INTERFACE_PLANE", v, name)
            sr = v.get("NATIV64_VKX_UPSCALER", "off")
            dlss = v.get("NATIV64_VKX_DLSS_FG", "off")
            motion = v.get("NATIV64_VKX_MOTION_FG", "off")
            self.assertTrue(dlss == "off" or (motion == "off" and sr == "dlss" and v["card"] == "nvidia"), name)
            self.assertFalse(sr == "off" and motion != "off", name)
            self.assertEqual("NATIV64_VKX_UPSCALER_SCALE" in v, sr != "off", name)
            kind = "fg" if motion != "off" or dlss != "off" else "native" if sr == "off" else "upscale"
            coverage[v["card"]].add((v["NATIV64_VKX_RESOLUTION"], kind))
            for k in ("CHECKING", "FAULT_HISTORY", "FAULT_CHECKPOINTS", "INDIRECT_SENTINEL", "LOOP_GUARD",
                      "REEMIT", "DESCRIPTOR_GUARD", "SAMPLER_FAULTS", "PERFORMANCE_HISTORY", "BREADCRUMBS"):
                self.assertNotIn("NATIV64_VKX_" + k, v, name)
        for card, options in coverage.items():
            for resolution in ("1920x1080", "2560x1440", "3840x2160"):
                self.assertIn((resolution, "native"), options, card)
                self.assertIn((resolution, "upscale"), options, card)
                if resolution != "1920x1080":
                    self.assertIn((resolution, "fg"), options, card)

    def test_every_id_and_value_is_the_tables(self):
        self.assertEqual(check_profiles(load_table(), load_profiles()), [])

    def test_only_overrides_besides_card_and_fullscreen_size(self):
        table = load_table()
        for p in load_profiles().values():
            for sid, value in p.values.items():
                if sid == "NATIV64_WINDOW_SIZE" and p.values.get("NATIV64_WINDOW") == "fullscreen":
                    self.assertEqual(value, "", p.name)
                elif sid not in (CARD, "NATIV64_TITLE_FIXES"):
                    self.assertNotEqual(value, table.by_id(sid).default, f"{p.name}: {sid}")

    def test_what_has_been_played(self):
        # vkx's DLSS 5 settings are what the 2026-12-10 neural rendering runs used.
        self.assertEqual([n for n, p in load_profiles().items() if p.played], ["1440p DLSS 5"])

    def test_vkx_play_profiles_cap_at_60_with_dlss_and_ray_reconstruction(self):
        profiles = load_profiles()
        for name in VKX_DLSS_PROFILES + ["Diagnostics"]:
            values, at = {}, profiles[name]
            while at is not None:  # its own values over its bases'
                values = {**at.values, **values}
                at = profiles.get(at.base_profile) if at.base_profile else None
            self.assertEqual(values["NATIV64_VKX_FRAME_RATE"], "60", name)
            self.assertEqual(values["NATIV64_VKX_UPSCALER"], "dlss", name)
            self.assertEqual(values["NATIV64_VKX_DLSS_RR"], "on", name)
            self.assertEqual(values["card"], "nvidia", name)

    def test_each_value_or_group_has_a_comment_line_above_it(self):
        """Its evidence. A value line follows a comment line or another value line of the group."""
        lines = PROFILES.read_text().splitlines()
        in_values = False
        for i, line in enumerate(lines):
            if line.startswith("["):
                in_values = line == "[profile.values]"
                continue
            if not in_values or "=" not in line or line.startswith("#"):
                continue
            key = line.split("=")[0].strip()
            if key == CARD:
                continue
            above = lines[i - 1]
            self.assertTrue(above.startswith("# ") or ("=" in above and above.split("=")[0].strip() != CARD
                                                       and not above.startswith("[")), f"line {i + 1}: {line}")

    def test_no_value_rests_on_a_guess(self):
        body = PROFILES.read_text().split("\n[[profile]]\n", 1)[1]
        self.assertNotIn("guess", body)

    def test_an_engine_line_is_refused(self):
        path = Path(self.id().replace(".", "_"))
        try:
            path.write_text('[[profile]]\nname = "a"\nengine = "larp"\n')
            with self.assertRaisesRegex(ValueError, "vkx is the only engine"):
                load_profiles(path)
        finally:
            path.unlink(missing_ok=True)


class Checks(TempHome):
    def write(self, text: str):
        path = self.root / "profiles.toml"
        path.write_text(text)
        return path

    def test_unknown_ids_values_bases_and_extra_lines_are_named(self):
        path = self.write('''
[[profile]]
name = "a"
base = { profile = "nowhere" }
extra = ["FOO=1", "not a word"]
[profile.values]
NO_SUCH_SWITCH = "1"
NATIV64_VKX_DSP_GAIN = "0.65"
NATIV64_WINDOW_SIZE = "2560x1440"

[[profile]]
name = "b"
base = { profile = "c" }
[[profile]]
name = "c"
base = { profile = "b" }
''')
        errors = check_profiles(load_table(), load_profiles(path))
        self.assertIn("a: no switch NO_SUCH_SWITCH", errors)
        self.assertIn("a: NATIV64_VKX_DSP_GAIN='0.65' is not one of the switch's values", errors)
        self.assertIn("a: no built-in profile 'nowhere' to start from", errors)
        self.assertIn("a: extra line: 'not' is not VAR=value", errors)
        self.assertIn("b: its bases go round", errors)
        self.assertFalse([e for e in errors if "NATIV64_WINDOW_SIZE" in e], "a typed value of a free switch")

    def test_a_file_that_cannot_be_read_says_why(self):
        with self.assertRaisesRegex(ValueError, "two profiles named 'a'"):
            load_profiles(self.write('[[profile]]\nname = "a"\n[[profile]]\nname = "a"\n'))
        with self.assertRaisesRegex(ValueError, "without a name"):
            load_profiles(self.write('[[profile]]\nabout = "x"\n'))
        with self.assertRaisesRegex(ValueError, "base is"):
            load_profiles(self.write('[[profile]]\nname = "a"\nbase = { profile = "b", preset = "c" }\n'))

    def test_a_base_profile_and_a_base_preset(self):
        path = self.write('''
[[profile]]
name = "base"
extra = ["A=1"]
[profile.values]
NATIV64_VKX_DSP_GAIN = "1"
NATIV64_WINDOW = "windowed"

[[profile]]
name = "on top"
base = { profile = "base" }
extra = ["B=2"]
[profile.values]
NATIV64_VKX_DSP_GAIN = "3"

[[profile]]
name = "on mine"
base = { preset = "Mine" }
extra = ["C=3"]
[profile.values]
card = "amd"
''')
        presets = Presets(self.paths.presets, path)
        self.assertEqual(presets.get("on top"),
                         {"values": {"NATIV64_VKX_DSP_GAIN": "3", "NATIV64_WINDOW": "windowed"}, "extra": "A=1 B=2"})
        self.assertEqual(presets.get("on mine"), {"values": {"card": "amd"}, "extra": "C=3"}, "no preset Mine")
        presets.save("Mine", {"values": {"NATIV64_VKX_DSP_GAIN": "1", "card": "nvidia"}, "extra": "D=4"})
        self.assertEqual(presets.get("on mine"), {"values": {"NATIV64_VKX_DSP_GAIN": "1", "card": "amd"}, "extra": "D=4 C=3"})


class InTheList(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()

    def test_listed_with_the_users_presets_and_marked(self):
        core = Core(self.paths)
        builtin = names()
        core.presets.save("mine", core.store.snapshot())
        self.assertEqual(core.presets.names(), [*builtin, "mine"])
        self.assertEqual([n for n in core.presets.names() if core.presets.is_builtin(n)], builtin)
        self.assertFalse(core.presets.is_builtin("mine"))
        self.assertEqual(set(core.presets.all()), {"mine", *builtin})
        self.assertEqual(list(json.loads(self.paths.presets.read_text())), ["mine"], "no built-in in the user's file")

    def test_loading_one_is_loading_a_preset(self):
        core = Core(self.paths)
        core.store.apply_snapshot(core.presets.get("AMD 1080p FSR 3.1"))
        v = core.store.values()
        self.assertEqual(v[CARD], "amd")
        diffs = sorted(core.differences())  # (sorted: the settings file keeps its lines' order)
        self.assertIn("NATIV64_VKX_UPSCALER=fsr    [launcher]", diffs)
        # A preset saved now is the same snapshot: it compares with the built-in as equal.
        core.presets.save("copy", core.store.snapshot())
        core.store.defaults()
        core.store.apply_snapshot(core.presets.get("copy"))
        self.assertEqual(sorted(core.differences()), diffs)

    def test_each_profile_composes_and_selects_its_card(self):
        core = Core(self.paths)
        for name in names():
            core.store.defaults()
            core.store.apply_snapshot(core.presets.get(name))
            c = core.compose(RUN)
            self.assertEqual(c.errors, [], name)
            self.assertEqual(c.card, card_of(name), name)
            self.assertEqual("MESA_SHADER_CACHE_DIR" in c.set, c.card == "amd", name)
            self.assertEqual(c.set["NATIV64_D3D12"], "vkx", name)
            if c.card == "amd":
                self.assertFalse([k for k in c.set if k.startswith(("NVPRESENT_", "__GL_"))], name)

    def test_a_users_preset_of_the_same_name_wins(self):
        core = Core(self.paths)
        name = "AMD 1080p FSR 3.1"
        mine = {"values": {"NATIV64_VKX_DSP_GAIN": "1"}, "extra": "X=1"}
        core.presets.save(name, mine)
        self.assertFalse(core.presets.is_builtin(name))
        self.assertEqual(core.presets.get(name), mine)
        self.assertEqual(core.presets.all()[name], mine)
        self.assertEqual(core.presets.names().count(name), 1)
        core.presets.delete(name)
        self.assertTrue(core.presets.is_builtin(name), "the built-in comes back")
        self.assertEqual(core.presets.get(name)["values"][CARD], "amd")

    def test_a_built_in_cannot_be_deleted(self):
        core = Core(self.paths)
        with self.assertRaisesRegex(ValueError, "built-in profile"):
            core.presets.delete("AMD 1080p")
        self.assertIn("AMD 1080p", core.presets.names())
        self.assertFalse(self.paths.presets.exists())
        with self.assertRaises(KeyError):
            core.presets.get("no such preset")
        core.presets.delete("no such preset")  # nothing to do


class Cli(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()

    def test_cli_load_records_profile_even_when_values_match(self):
        core, _ = self.core()
        self.assertEqual(cli.main(["--load-preset", "1440p native"], core=core, err=io.StringIO()), 0)
        self.assertEqual(core.store.own().loaded_profile, "1440p native")
        core.presets.save("Same settings", core.store.snapshot())
        core.load_preset("Same settings")
        self.assertEqual(core.store.own().loaded_profile, "Same settings")
        core.store.set_many({}, extra="FOO=1")
        self.assertIsNone(core.store.own().loaded_profile)

    def test_the_listing_marks_the_built_ins(self):
        core = Core(self.paths)
        name = "AMD 1080p FSR 3.1"
        core.presets.save("Mine", {"values": {}, "extra": ""})
        core.presets.save(name, {"values": {}, "extra": ""})
        out = io.StringIO()
        self.assertEqual(cli.main(["--presets"], core=core, out=out, err=io.StringIO()), 0)
        labels = {n: "built-in, " + ("played" if p.played else "never run") for n, p in load_profiles().items()}
        labels.update({name: "yours, in place of the built-in", "Mine": "yours"})
        width = max(map(len, labels))
        self.assertEqual(out.getvalue().splitlines(),
                         [f"{n:<{width}}  {labels[n]}" for n in [*names(), "Mine"]])

    def test_print_env_matches_play_for_each_profile(self):
        self.fake_runner()
        core = Core(self.paths)
        for name in names():
            with self.subTest(name=name):
                core.store.apply_snapshot(core.presets.get(name))
                out = io.StringIO()
                self.assertEqual(cli.main(["--print-env"], core=core, out=out, err=io.StringIO()), 0)
                printed = [line for line in out.getvalue().splitlines() if not line.startswith("#")]
                play = core.run_compose()(compose.RUN_DIR).for_base(os.environ)
                self.assertEqual(printed, play.lines())

    def test_load_preset_then_the_card(self):
        core = Core(self.paths)
        err = io.StringIO()
        self.assertEqual(cli.main(["--load-preset", "1080p DLSS", "--card", "amd"], core=core,
                                  out=io.StringIO(), err=err), 0)
        self.assertEqual(err.getvalue().splitlines(), ["preset loaded: 1080p DLSS", "card: AMD (AMD)"])
        v = Core(self.paths).store.values()
        self.assertEqual((v["NATIV64_VKX_UPSCALER"], v[CARD]), ("dlss", "amd"))
        err = io.StringIO()
        self.assertEqual(cli.main(["--load-preset", "nothing"], core=core, out=io.StringIO(), err=err), 1)
        self.assertIn("no preset named 'nothing'", err.getvalue())


if __name__ == "__main__":
    unittest.main()


class OldNames(unittest.TestCase):
    """The built-ins were "vkx <name>" while the launcher had two engines; what names one so loads under its
    name now, and nothing is written back until a save."""

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.presets = Presets(self.root / "presets-vkx.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_no_built_in_has_the_old_prefix(self):
        self.assertFalse([n for n in names() if n.lower().startswith("vkx ")])

    def test_saved_settings_name_the_profile_by_its_name_now(self):
        from nativ64_launcher.settings import read_own
        path = self.root / "settings.json"
        path.write_text(json.dumps({"values": {}, "profile": "vkx 1440p DLSS", "picked": "vkx diagnostics"}))
        own = read_own(path)
        self.assertEqual((own.loaded_profile, own.picked_profile), ("1440p DLSS", "Diagnostics"))
        self.assertIn("vkx 1440p DLSS", path.read_text())
        # The two-engine file kept vkx's under loaded_profiles.
        path.write_text(json.dumps({"values": {}, "loaded_profiles": {"vkx": "vkx AMD 4K FSR 4 (experimental)"}}))
        self.assertEqual(read_own(path).loaded_profile, "AMD 4K FSR 4 (experimental)")
        # Not a built-in's old name: kept.
        path.write_text(json.dumps({"values": {}, "profile": "vkx my own"}))
        self.assertEqual(read_own(path).loaded_profile, "vkx my own")

    def test_a_preset_in_place_of_a_built_in_keeps_its_place(self):
        snap = {"values": {"NATIV64_VKX_RESOLUTION": "3840x2160"}, "extra": ""}
        self.presets.path.write_text(json.dumps({"vkx 4K DLSS": snap, "vkx mine": snap}))
        user = self.presets.user()
        self.assertEqual(set(user), {"4K DLSS", "vkx mine"})
        self.assertFalse(self.presets.is_builtin("4K DLSS"))
        self.assertEqual(self.presets.get("4K DLSS")["values"]["NATIV64_VKX_RESOLUTION"], "3840x2160")
        self.assertNotIn("vkx 4K DLSS", self.presets.names())
        self.assertIn('"vkx 4K DLSS"', self.presets.path.read_text())

    def test_both_names_saved_keeps_both(self):
        snap = {"values": {}, "extra": ""}
        self.presets.path.write_text(json.dumps({"vkx 4K DLSS": snap, "4K DLSS": snap}))
        self.assertEqual(set(self.presets.user()), {"vkx 4K DLSS", "4K DLSS"})

    def test_an_old_name_loads_the_built_in(self):
        self.assertEqual(self.presets.resolve("vkx AMD 1440p"), "AMD 1440p")
        self.assertEqual(self.presets.get("vkx AMD 1440p"), self.presets.get("AMD 1440p"))
        with self.assertRaises(KeyError):
            self.presets.get("vkx nothing")

    def test_an_exported_old_name_imports_under_the_name_now(self):
        f = self.root / "old.json"
        f.write_text(json.dumps({"format": "nativ64-launcher profile", "engine": "vkx", "name": "vkx 1080p native",
                                 "values": {}, "extra": ""}))
        self.assertEqual(self.presets.import_from(f), "1080p native (2)")


class OldNameOnTheCommandLine(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()

    def test_load_preset_takes_an_old_name(self):
        core = Core(self.paths)
        core.load_preset("vkx 1440p native")
        self.assertEqual(core.store.own().loaded_profile, "1440p native")


class FrameGenerationProfiles(unittest.TestCase):
    def test_no_dlss_frame_generation_and_anr_upscales_with_xess(self):
        presets = Presets(Path("/dev/null"))
        anr = []
        for name in presets.profiles():
            v = presets.profile(name, {})["values"]
            self.assertEqual(v.get("NATIV64_VKX_DLSS_FG", "off"), "off", name)
            if v.get("NATIV64_VKX_MOTION_FG", "off").startswith("anr"):
                anr.append(name)
                self.assertEqual(v["NATIV64_VKX_UPSCALER"], "xess", name)
                self.assertIn(v["NATIV64_VKX_RESOLUTION"], ("2560x1440", "3840x2160"), name)
                self.assertEqual(v["NATIV64_VKX_UPSCALER_SCALE"], "0.6666667", name)
        self.assertEqual(sorted(anr), ["1440p XeSS + ANR 2x", "1440p XeSS + ANR 4x", "4K XeSS + ANR 2x",
                                       "4K XeSS + ANR 4x", "AMD 1440p XeSS + ANR 2x", "AMD 1440p XeSS + ANR 4x",
                                       "AMD 4K XeSS + ANR 2x", "AMD 4K XeSS + ANR 4x"])
