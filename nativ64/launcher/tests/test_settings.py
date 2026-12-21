"""The switch table, victory-settings.txt, the launcher's own file and presets."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from helpers import TempHome

from nativ64_launcher.core import Core
from nativ64_launcher.settings import TABLE, load_table


class Table(unittest.TestCase):
    def test_every_entry_is_complete(self):
        t = load_table()
        self.assertGreaterEqual(len(t.switches), 49)
        for s in t.switches:
            self.assertTrue(s.label and s.description and s.choices, s.id)
            self.assertIsNotNone(s.choice_for(s.default), s.id)
            self.assertNotIn("\n", s.description)
            values = [c.value for c in s.choices]
            self.assertEqual(len(values), len(set(values)), s.id)

    def test_switch_pages_are_known_and_developer_switches_are_explicit(self):
        table = load_table()
        self.assertTrue(all(s.page in dict(table.pages) for s in table.switches))
        developer = {s.id for s in table.switches if s.page == "developer"}
        self.assertEqual(developer, set("""NATIV64_CONSOLE_MODE NATIV64_VKX_DSP_CONVOLVE
            NATIV64_APU_MAP_ONE_ARG NATIV64_XAPU_WORKER NATIV64_THREAD_PRIORITY NATIV64_STORAGE_LOW_PRIORITY
            NATIV64_VKX_CHECKING NATIV64_VKX_FAULT_HISTORY
            NATIV64_VKX_FAULT_CHECKPOINTS NATIV64_VKX_BREADCRUMBS NATIV64_VKX_PERFORMANCE_HISTORY NATIV64_VKX_CAPTURE
            NATIV64_VKX_PUSH_HISTORY NATIV64_VKX_NV_DIAGNOSTICS NATIV64_VKX_COMPUTE_REEMIT
            NATIV64_VKX_NULL_TABLE_GUARD NATIV64_VKX_REEMIT NATIV64_VKX_INDIRECT_GUARD
            NATIV64_VKX_DESCRIPTOR_GUARD NATIV64_VKX_HEAP_WATCH NATIV64_VKX_NO_UPDATE_COMPACTION
            NATIV64_VKX_LOOP_GUARD NATIV64_VKX_SAMPLER_FAULTS NATIV64_VKX_INDIRECT_SENTINEL
        NATIV64_VKX_DLSS_COMPUTE NATIV64_VKX_TEXTURE_LOD_BIAS
        NATIV64_STORAGE_CACHE_MB NATIV64_STORAGE_INFLATE_STORE
        NATIV64_STORAGE_INFLATE_STORE_MAX_GB NATIV64_STORAGE_INFLATE_STORE_OPEN_FILES""".split()))
        self.assertEqual(table.by_id("NATIV64_VKX_PROVEN_PATHS").page, "graphics")

    def test_slow_options_and_defaults_from_2026_12_15(self):
        table = load_table()
        self.assertEqual(table.by_id("NATIV64_VKX_SPLIT_GEOMETRY").default, "auto")
        self.assertEqual(table.by_id("NATIV64_VKX_RT_POOL_UNALIAS").default, "auto")
        for v in ("NATIV64_VKX_REEMIT", "NATIV64_VKX_INDIRECT_GUARD"):
            self.assertNotIn("follows Safe Vulkan Paths", table.by_id(v).description)

    def test_one_entry_adds_a_switch(self):
        data = TABLE.read_text() + '''
[[switch]]
var = "NATIV64_NEW_THING"
group = "window"
label = "New thing"
description = "A test entry."
default = ""
choices = [{ value = "", label = "Off" }, { value = "1", label = "On" }]
'''
        tomllib.loads(data)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.toml"
            p.write_text(data)
            t = load_table(p)
        s = t.by_id("NATIV64_NEW_THING")
        self.assertEqual(s.var, "NATIV64_NEW_THING")

    def test_experiments_are_marked(self):
        t = load_table()
        for g in ("speed",):
            for s in t.switches:
                if s.group == g:
                    self.assertTrue(s.experiment, s.id)

    def test_the_gamepad_can_be_left_unread(self):
        s = load_table().by_var("NATIV64_PAD")
        self.assertEqual((s.label, s.group, s.default, s.apply, s.experiment),
                         ("Gamepad", "console", "", "env", False))
        self.assertEqual([c.value for c in s.choices], ["", "sdl", "js", "off"])

    def test_keyboard_and_mouse_switches_are_off_by_default(self):
        # nativ64 gameinput.rs `Look::from`, gameinput/bindings.rs `asked`
        t = load_table()
        for var, values in (("NATIV64_CONTROLS", ["", "pc"]), ("NATIV64_CONTROLS_INI", [""]),
                            ("NATIV64_MOUSE_DEADZONE", ["", "0.24"]), ("NATIV64_MOUSE_INVERT_Y", ["", "1"]),
                            ("NATIV64_WHEEL_INVERT", ["", "1"])):
            s = t.by_var(var)
            self.assertEqual((s.group, s.default, s.apply), ("console", "", "env"), var)
            self.assertEqual([c.value for c in s.choices], values, var)
        self.assertTrue(t.by_var("NATIV64_CONTROLS_INI").free)

    def test_controller_feedback_defaults(self):
        table = load_table()
        for var, value, label in (("NATIV64_RUMBLE", "1", "On"),
                                  ("NATIV64_DS_TRIGGERS", "1", "Game controlled"),
                                  ("NATIV64_DS_LIGHTBAR", "title", "Game controlled")):
            switch = table.by_var(var)
            self.assertEqual(switch.default, value, var)
            self.assertEqual(switch.choice_for(value).label, label, var)
        self.assertTrue(table.by_var("NATIV64_DS_LIGHTBAR").free)

    def test_console_is_a_choice_not_an_experiment(self):
        t = load_table()
        s = t.by_var("NATIV64_CONSOLE_MODE")
        self.assertEqual((s.label, s.group, s.default, s.apply, s.experiment),
                         ("Console", "console", "", "env", False))
        self.assertIn(("console", "Console"), t.groups)
        self.assertEqual([(c.value, c.label) for c in s.choices], [
            ("", "Series X (as before)"),
            ("series-x", "Series X (told in the registry)"),
            ("series-s", "Series S (smaller picture; crashed in run 28)"),
        ])
        self.assertIn("Series S crashes", s.description)

    def test_window_choices_are_values_the_backend_knows(self):
        # wsi/wayland.rs `parse_mode`: not set, fullscreen, windowed, windowed:WxH
        import re
        s = load_table().by_var("NATIV64_WINDOW")
        self.assertIn("floating window", s.description)
        self.assertEqual((s.default, s.apply, s.experiment), ("", "env", False))
        values = [c.value for c in s.choices]
        self.assertEqual(values[:3], ["", "fullscreen", "windowed"])
        sizes = [v.removeprefix("windowed:") for v in values[3:]]
        self.assertEqual(sizes, ["1280x720", "1600x900", "1920x1080", "2560x1440"])
        for size in sizes:
            w, h = map(int, re.fullmatch(r"(\d+)x(\d+)", size).groups())
            self.assertEqual(w * 9, h * 16, size)
        self.assertEqual(s.choice_for("").label, "Maximized")
        self.assertFalse(s.free)

    def test_the_screen_is_typed_in_and_unset_by_default(self):
        # wsi/wayland.rs `pick_output`: a connector name, or not set
        t = load_table()
        s = t.by_var("NATIV64_OUTPUT")
        self.assertEqual((s.label, s.group, s.default, s.apply, s.experiment, s.free),
                         ("Screen", "window", "", "env", False, True))
        ids = [x.id for x in t.switches]
        self.assertEqual(ids.index("NATIV64_OUTPUT"), ids.index("NATIV64_WINDOW") + 1)
        self.assertEqual([c.value for c in s.choices], [""])
        self.assertIn("HDMI-A-1", s.description)
        self.assertIn("kscreen-doctor -o", s.description)
        self.assertTrue(s.is_default(""))
        self.assertIsNone(s.choice_for("HDMI-A-3"))
        self.assertFalse(s.is_default("HDMI-A-3"))
        self.assertEqual([x.id for x in t.switches if x.free and x.group == "window"],
                         ["NATIV64_OUTPUT", "NATIV64_WINDOW_SIZE"])

    def test_the_window_size_is_typed_in_and_unset_by_default(self):
        # wsi/wayland.rs `mode_with_size`: WxH, or not set
        s = load_table().by_var("NATIV64_WINDOW_SIZE")
        self.assertEqual((s.label, s.group, s.default, s.apply, s.experiment, s.free),
                         ("Window size", "window", "", "env", False, True))
        self.assertEqual([c.value for c in s.choices], [""])
        self.assertIn("1920x1080", s.description)
        self.assertTrue(s.is_default(""))
        self.assertIsNone(s.choice_for("3000x1300"))

    def test_an_engines_line_is_refused(self):
        data = TABLE.read_text().replace('id = "card"\n', 'id = "card"\nengines = ["larp"]\n', 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "switches.toml"
            path.write_text(data)
            with self.assertRaisesRegex(ValueError, "vkx is the only engine"):
                load_table(path)

    def test_no_switch_names_an_old_variable(self):
        table = load_table()
        self.assertEqual([s.id for s in table.switches if (s.var or s.id).startswith("LARP_")], [])
        self.assertNotIn("LARP_", TABLE.read_text())


class VictoryFile(TempHome):
    def write(self, text: str):
        self.paths.victory_settings.parent.mkdir(parents=True, exist_ok=True)
        self.paths.victory_settings.write_bytes(text.encode())

    def read(self) -> str:
        return self.paths.victory_settings.read_bytes().decode()

    def test_import_archives_original_once_and_merges_settings(self):
        text = "# menu\r\nVICTORY_MENU_DLSS=quality\r\nVICTORY_DSP_GAIN=1\r\nVICTORY_DSP_GAIN=3\r\nVICTORY_REFRESH_CHECK=\r\n"
        self.write(text)
        self.paths.own_settings.parent.mkdir(parents=True)
        self.paths.own_settings.write_text(json.dumps({"values": {"NATIV64_WINDOW": "windowed"},
                                                      "extra": "A=1", "ui": {"dev": True}}))
        core = Core(self.paths)
        own = core.store.own()
        # Only Victory's names with a reader today are taken; VICTORY_REFRESH_CHECK's went with larp.
        self.assertEqual(own.values, {"NATIV64_WINDOW": "windowed", "NATIV64_VKX_DSP_GAIN": "3"})
        # A file from before Setup gets its choice (no graphics settings chosen here: Auto).
        self.assertEqual((own.extra, own.ui), ("A=1", {"dev": True, "auto_setup": True}))
        archive = self.paths.victory_settings.with_suffix(".txt.imported")
        self.assertFalse(self.paths.victory_settings.exists())
        self.assertEqual(archive.read_bytes(), text.encode())
        core.store.set("NATIV64_VKX_DSP_GAIN", "1")
        self.write("VICTORY_DSP_GAIN=3\n")
        self.assertEqual(Core(self.paths).compose().set["NATIV64_VKX_DSP_GAIN"], "1")
        self.assertEqual(archive.read_bytes(), text.encode())

    def test_failed_import_leaves_both_originals(self):
        self.write("VICTORY_DSP_GAIN=3\n")
        self.paths.config.mkdir(parents=True)
        self.paths.own_settings.write_text("invalid json")
        with self.assertRaises(ValueError):
            Core(self.paths)
        self.assertEqual(self.read(), "VICTORY_DSP_GAIN=3\n")
        self.assertEqual(self.paths.own_settings.read_text(), "invalid json")

    def test_old_user_preset_and_extra_names_compose_canonical_keys(self):
        core = Core(self.paths)
        core.store.apply_snapshot({"values": {"VICTORY_DSP_GAIN": "3"}, "extra": "VICTORY_DSP_CONVOLVE=0"})
        c = core.compose()
        self.assertEqual((c.set["NATIV64_VKX_DSP_GAIN"], c.set["NATIV64_VKX_DSP_CONVOLVE"]), ("3", "0"))
        self.assertFalse(any("VICTORY_" in k for k in c.set))

    def test_non_victory_choices_go_to_the_own_file(self):
        core = Core(self.paths)
        core.store.set("NATIV64_WINDOW", "fullscreen")
        core.store.set("NATIV64_XAPU_WORKER", "0")
        self.assertFalse(self.paths.victory_settings.exists())
        self.assertEqual(core.store.own().values, {"NATIV64_WINDOW": "fullscreen", "NATIV64_XAPU_WORKER": "0"})
        core.store.set("NATIV64_WINDOW", "")
        self.assertEqual(core.store.own().values, {"NATIV64_XAPU_WORKER": "0"})

    def test_saved_legacy_engine_and_switches_are_ignored(self):
        self.fake_runner()
        self.paths.config.mkdir(parents=True)
        old = {"engine": "legacy", "RETIRED_SETTING": "1", "NATIV64_VICTORY_BCPACK": "1"}
        self.paths.own_settings.write_text(json.dumps({"values": {**old, "NATIV64_OUTPUT": "DP-1"}}))
        core = Core(self.paths)
        c = core.compose()
        self.assertEqual(c.errors, [])
        self.assertEqual((c.set["NATIV64_D3D12"], c.set["NATIV64_RUN"], c.set["NATIV64_OUTPUT"]),
                         ("vkx", str(self.paths.runner_binary), "DP-1"))
        self.assertTrue(old.keys().isdisjoint(c.set))
        self.assertTrue(old.keys().isdisjoint(core.store.values()))

    def test_old_settings_and_presets_load_without_warnings(self):
        self.fake_runner()
        removed = "VICTORY_ULTRAWIDE"
        self.paths.config.mkdir(parents=True)
        self.paths.own_settings.write_text(json.dumps({"values": {removed: "3440x1440"}}))
        self.paths.presets.write_text(json.dumps({"old": {"values": {
            removed: "5120x1440", "NATIV64_WINDOW": "windowed"}}}))
        core = Core(self.paths)
        core.store.apply_snapshot(core.presets.get("old"))
        self.assertNotIn(removed, core.store.values())
        c = core.compose()
        self.assertNotIn(removed, c.set)
        self.assertEqual(c.set["NATIV64_WINDOW"], "windowed")
        self.assertEqual((c.errors, c.notes), ([], []))

        # Keep obsolete settings on disk without applying them.
        self.write(f"{removed}=3440x1440\n")
        c = core.compose()
        self.assertNotIn(removed, c.set)
        self.assertNotIn(removed, c.unset)
        self.assertEqual(self.read(), f"{removed}=3440x1440\n")
        self.assertNotIn(removed, core.store.values())
        self.assertEqual((c.errors, c.notes), ([], []))

    def test_presets(self):
        core = Core(self.paths)
        core.store.set("NATIV64_VKX_DSP_GAIN", "1")
        core.store.set("NATIV64_WINDOW", "windowed")
        core.store.set_many({}, extra="X=1")
        core.presets.save("bright", core.store.snapshot())
        core.store.defaults()
        self.assertEqual(core.differences(), [])
        core.store.apply_snapshot(core.presets.get("bright"))
        v = core.store.values()
        self.assertEqual((v["NATIV64_VKX_DSP_GAIN"], v["NATIV64_WINDOW"], core.store.extra()), ("1", "windowed", "X=1"))
        builtins = list(core.presets.profiles())
        self.assertEqual(list(core.presets.user()), ["bright"])
        self.assertEqual(set(core.presets.names()), {"bright", *builtins}, "listed with the built-in profiles")
        core.presets.delete("bright")
        self.assertEqual(sorted(core.presets.names()), sorted(builtins))
        with self.assertRaises(ValueError):
            core.presets.save("  ", {})


class Conversion(TempHome):
    """Settings and profiles saved under the old variable names, or by the launcher with two engines, load
    under today's names (renamed_vars.toml) with no error, and the file changes only with the next save."""

    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.fake_runner()
        self.paths.config.mkdir(parents=True)

    def test_a_settings_file_of_the_larp_engine_loads_as_vkx(self):
        saved = {
            "engine": "larp",
            "loaded_profiles": {"larp": "NVIDIA 1080p", "vkx": "1440p native"},
            "loaded_profile": "NVIDIA 1080p",
            "picked_profiles": {"larp": "NVIDIA 1440p"},
            "values": {"LARP_UPSCALER": "dlss",  # renamed
                       "LARP_RESOLUTION": "1920x1080", "NATIV64_VKX_RESOLUTION": "2560x1440",  # the new one wins
                       "LARP_HUD_SCALE": "75%", "LARP_SHADERS": "/x",  # dropped with larp
                       "NATIV64_SPEEDOMETER": "mph",  # its reader went with larp
                       "VKD3D_PREFIX": "prefix-diag2", "NATIV64_WINDOW": "windowed"},
            "extra": "LARP_MNK=0 FOO='a b' -u LARP_DLSS_PATH LARP_CAPTURE=/f LARP_NOT_IN_THE_TABLE=1",
        }
        raw = json.dumps(saved)
        self.paths.own_settings.write_text(raw)
        core = Core(self.paths)
        own = core.store.own()
        self.assertEqual(own.values, {"NATIV64_VKX_UPSCALER": "dlss", "NATIV64_VKX_RESOLUTION": "2560x1440",
                                      "VKD3D_PREFIX": "prefix-diag2", "NATIV64_WINDOW": "windowed"})
        self.assertEqual(own.extra, "NATIV64_VKX_MNK=0 'FOO=a b' -u NATIV64_VKX_DLSS_PATH LARP_NOT_IN_THE_TABLE=1",
                         "renamed and dropped as the values are; a name the table does not know stays as typed")
        self.assertEqual((own.loaded_profile, own.picked_profile), ("1440p native", None),
                         "only vkx's list still names a profile")
        c = core.compose()
        self.assertEqual((c.errors, c.set["NATIV64_D3D12"]), ([], "vkx"))
        self.assertEqual((c.set["NATIV64_VKX_UPSCALER"], c.set["NATIV64_VKX_RESOLUTION"], c.set["NATIV64_VKX_MNK"]),
                         ("dlss", "2560x1440", "0"))
        self.assertNotIn("VKD3D_PREFIX", c.set, "a larp switch's saved value has no switch to reach a run")
        self.assertIn("NATIV64_VKX_DLSS_PATH", c.unset)
        self.assertFalse([k for k in c.set if k.startswith("LARP_") and k != "LARP_NOT_IN_THE_TABLE"])
        self.assertEqual(self.paths.own_settings.read_text(), raw, "nothing is written until the next save")
        core.store.set("NATIV64_WINDOW", "fullscreen")
        written = json.loads(self.paths.own_settings.read_text())
        self.assertEqual(written["values"], {"NATIV64_VKX_UPSCALER": "dlss", "NATIV64_VKX_RESOLUTION": "2560x1440",
                                             "VKD3D_PREFIX": "prefix-diag2", "NATIV64_WINDOW": "fullscreen"})
        self.assertNotIn("engine", written)
        self.assertEqual(written["extra"], own.extra)

    def test_a_settings_file_from_before_the_engines_names_no_profile(self):
        self.paths.own_settings.write_text(json.dumps({"values": {}, "loaded_profile": "NVIDIA 1080p"}))
        self.assertIsNone(Core(self.paths).store.own().loaded_profile, "that profile was larp's")

    def test_the_profile_names_survive_a_save(self):
        core = Core(self.paths)
        core.load_preset("1440p native")
        core.store.set_picked_profile("4K native")
        own = Core(self.paths).store.own()
        self.assertEqual((own.loaded_profile, own.picked_profile), ("1440p native", "4K native"))

    def test_a_user_preset_under_old_names(self):
        self.paths.presets.write_text(json.dumps({"mine": {
            "values": {"LARP_UPSCALER": "fsr", "NATIV64_VKX_UPSCALER": "fsr4", "LARP_FRAME_RATE": "60",
                       "LARP_SHARPENING": "0.5"},
            "extra": "LARP_UPSCALER_SCALE=0.5 BAR=1"}}))
        before = self.paths.presets.read_text()
        core = Core(self.paths)
        self.assertEqual(core.presets.get("mine"), {
            "values": {"NATIV64_VKX_UPSCALER": "fsr4", "NATIV64_VKX_FRAME_RATE": "60"},
            "extra": "NATIV64_VKX_UPSCALER_SCALE=0.5 BAR=1"})
        core.load_preset("mine")
        c = core.compose()
        self.assertEqual((c.set["NATIV64_VKX_UPSCALER"], c.set["NATIV64_VKX_FRAME_RATE"],
                          c.set["NATIV64_VKX_UPSCALER_SCALE"]), ("fsr4", "60", "0.5"))
        self.assertEqual(self.paths.presets.read_text(), before, "the file waits for a save")
        core.presets.save("other", core.store.snapshot())
        self.assertNotIn("LARP_", self.paths.presets.read_text())

    def test_larps_old_list_is_left_alone(self):
        larp = self.paths.config / "presets.json"
        larp.write_text(json.dumps({"larp only": {"values": {"LARP_UPSCALER": "dlss"}, "extra": ""}}))
        core = Core(self.paths)
        self.assertNotIn("larp only", core.presets.names())
        core.presets.save("mine", core.store.snapshot())
        self.assertIn("larp only", larp.read_text(), "not read and not written")

    def test_an_exported_larp_profile_imports(self):
        file = self.root / "old.json"
        file.write_text(json.dumps({"format": "nativ64-launcher profile", "engine": "larp", "name": "From larp",
                                    "values": {"LARP_UPSCALER": "dlss", "LARP_NATIVE_RENDER": "1", "card": "amd"},
                                    "extra": "LARP_FRAME_RATE=60"}))
        core = Core(self.paths)
        name = core.presets.import_from(file)
        self.assertEqual(name, "From larp")
        self.assertEqual(core.presets.get(name), {"values": {"NATIV64_VKX_UPSCALER": "dlss", "card": "amd"},
                                                  "extra": "NATIV64_VKX_FRAME_RATE=60"})
        out = self.root / "out.json"
        core.presets.export_to(name, out)
        self.assertEqual(json.loads(out.read_text())["engine"], "vkx")

    def test_the_menus_file_under_old_names(self):
        import os
        from nativ64_launcher.settings import read_own, write_own, OwnSettings
        path = self.paths.own_settings
        write_own(path, OwnSettings(values={}))
        ingame = path.parent / "ingame.conf"
        ingame.write_text("LARP_UPSCALER=fsr\nLARP_HUD_SCALE=75%\n")
        st = path.stat()
        os.utime(ingame, (st.st_atime + 5, st.st_mtime + 5))
        self.assertEqual(read_own(path).values, {"NATIV64_VKX_UPSCALER": "fsr"})

    def test_the_rename_rules(self):
        from nativ64_launcher.settings import RENAMED, new_name, renamed_extra, renamed_values
        self.assertEqual(new_name("LARP_UPSCALER"), "NATIV64_VKX_UPSCALER")
        self.assertIsNone(new_name("LARP_SHADERS"))
        self.assertEqual(new_name("LARP_DATA_DIR"), "LARP_DATA_DIR", "the standalone larp app's own variable")
        self.assertEqual(new_name("FOO"), "FOO")
        self.assertTrue(all(k.startswith(("LARP_", "NATIV64_")) for k in RENAMED))
        self.assertEqual(renamed_values({"LARP_MNK": "0", "NATIV64_VKX_MNK": "1"}), {"NATIV64_VKX_MNK": "1"})
        self.assertEqual(renamed_extra("LARP_MNK=0 NATIV64_VKX_MNK=1"), "NATIV64_VKX_MNK=1", "the new name wins")
        for text in ("", "FOO=1  BAR=2", "LARP_UPSCALER='open", "LARP_NOT_IN_THE_TABLE=1"):
            self.assertEqual(renamed_extra(text), text, "unchanged as typed")


if __name__ == "__main__":
    unittest.main()


class InGameMenu(unittest.TestCase):
    """vkx's F10 menu writes ingame.conf beside settings.json; the newer of the two wins at the next start."""

    def test_the_launcher_keeps_ingame_conf_in_step_and_takes_newer_menu_choices(self):
        import os
        from nativ64_launcher.settings import INGAME_KEYS, OwnSettings, read_own, write_own
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            write_own(path, OwnSettings(values={"NATIV64_VKX_DLSS_PRESET": "K", "NATIV64_VKX_MNK": "1"}))
            conf = (Path(d) / "ingame.conf").read_text(encoding="utf-8").splitlines()
            self.assertIn("NATIV64_VKX_DLSS_PRESET=K", conf)
            self.assertFalse(any(line.startswith("NATIV64_VKX_MNK") for line in conf))
            self.assertIn("NATIV64_VKX_DLSS_FG", INGAME_KEYS)
            # The menu changed the preset after the launcher saved: it wins.
            (Path(d) / "ingame.conf").write_text("# menu\nNATIV64_VKX_DLSS_PRESET=M\nBOGUS=1\n", encoding="utf-8")
            st = path.stat()
            os.utime(Path(d) / "ingame.conf", (st.st_atime + 5, st.st_mtime + 5))
            own = read_own(path)
            self.assertEqual(own.values["NATIV64_VKX_DLSS_PRESET"], "M")
            self.assertNotIn("BOGUS", own.values)
            # Older than settings.json: ignored.
            os.utime(Path(d) / "ingame.conf", (st.st_atime - 5, st.st_mtime - 5))
            self.assertEqual(read_own(path).values["NATIV64_VKX_DLSS_PRESET"], "K")


class InGameMenuPages(unittest.TestCase):
    """switches.toml's in-game pages: one source for vkx's F10 menu and for what the launcher takes back."""

    def test_pages_and_rows(self):
        table = load_table()
        self.assertEqual([p.id for p in table.ingame_pages],
                         ["upscaling", "framegen", "display", "game", "performance"])
        game = next(p for p in table.ingame_pages if p.id == "game")
        sections = [s for s in table.switches if s.section == "vkx game settings"]
        self.assertEqual(game.switches[0].var, "NATIV64_VKX_PRESET")
        self.assertEqual(game.switches[1:], sections)
        for page in table.ingame_pages:
            for sw in page.switches:
                self.assertTrue(sw.apply == "env" and sw.var, sw.id)
        labels = " ".join(p.label for p in table.ingame_pages)
        self.assertNotIn("King", labels)

    def test_a_bad_page_is_refused(self):
        from nativ64_launcher.settings import _ingame_pages
        table = load_table()
        for entry in ({"id": "x", "label": "X", "rows": ["NO_SUCH_VAR"]},
                      {"id": "x", "label": "X", "rows": ["NATIV64_VKX_HDR", "NATIV64_VKX_HDR"]}):
            with self.assertRaises(ValueError):
                _ingame_pages(table, [entry])

    def test_the_description_lists_every_row_with_its_start_value_and_choices(self):
        from nativ64_launcher.settings import ingame_menu
        table = load_table()
        text = ingame_menu(table, {"NATIV64_VKX_MOTION_FG": "anr", "NATIV64_VKX_UPSCALER_SCALE": "0.7"})
        lines = [line.split("\t") for line in text.splitlines() if not line.startswith("#")]
        self.assertTrue(all(len(f) == (4 if f[0] == "row" else 3) for f in lines), lines)
        rows = {f[1]: f[3] for f in lines if f[0] == "row"}
        self.assertEqual(rows["NATIV64_VKX_MOTION_FG"], "anr")
        self.assertEqual(rows["NATIV64_VKX_UPSCALER_SCALE"], "0.7")
        self.assertEqual(rows["NATIV64_VKX_HDR"], table.by_var("NATIV64_VKX_HDR").default)
        self.assertEqual(len(rows), sum(len(p.switches) for p in table.ingame_pages))
        choices = sum(len(sw.choices) for p in table.ingame_pages for sw in p.switches)
        self.assertEqual(sum(1 for f in lines if f[0] == "choice"), choices)

    def test_the_performance_overlay_offers_the_top_bar_in_f9s_order(self):
        from nativ64_launcher.settings import ingame_menu
        table = load_table()
        sw = table.by_var("NATIV64_VKX_HUD")
        self.assertEqual([(c.value, c.label) for c in sw.choices],
                         [("off", "Off"), ("bar", "Top bar"), ("fps", "FPS"), ("frame", "Frame timing"),
                          ("full", "Full")])
        self.assertEqual(sw.default, "off")
        # The in-game menu (F10) gets the same choices, and a run can start at the bar.
        text = ingame_menu(table, {"NATIV64_VKX_HUD": "bar"})
        self.assertIn("row\tNATIV64_VKX_HUD\tPerformance overlay\tbar\n", text)
        self.assertIn("choice\tbar\tTop bar\n", text)

    def test_every_page_round_trips_through_ingame_conf(self):
        import os
        from nativ64_launcher.settings import OwnSettings, read_own, write_own
        table = load_table()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            write_own(path, OwnSettings(values={}))
            picked = {}
            for page in table.ingame_pages:
                for sw in page.switches:
                    other = next((c.value for c in sw.choices if not c.means(sw.default)), sw.default)
                    picked[sw.var] = other
            text = "# menu\n" + "".join(f"{k}={v}\n" for k, v in picked.items())
            text += "NATIV64_VKX_HDR=sideways\nLARP_SHARPENING=0.5\n"  # not a choice; not the menu's
            (Path(d) / "ingame.conf").write_text(text, encoding="utf-8")
            st = path.stat()
            os.utime(Path(d) / "ingame.conf", (st.st_atime + 5, st.st_mtime + 5))
            values = read_own(path).values
            for var, value in picked.items():
                if var != "NATIV64_VKX_HDR":
                    self.assertEqual(values.get(var), value, var)
            self.assertNotEqual(values.get("NATIV64_VKX_HDR"), "sideways")
            self.assertNotIn("LARP_SHARPENING", values)


class InGameMenuFolder(TempHome):
    def test_vkx_runs_name_the_config_folder_for_the_menu(self):
        from nativ64_launcher import compose
        vkx = compose.compose(self.paths, load_table(), {}, "").set
        self.assertEqual(vkx["NATIV64_INGAME_CONFIG"], str(self.paths.config))
