"""The composed environment."""

import unittest

from helpers import TempHome

from nativ64_launcher import compose
from nativ64_launcher.core import Core
from nativ64_launcher.settings import load_table

RUN = "/RUN-DIR"


class Defaults(TempHome):
    """With every setting at its default the run is vkx's."""

    def test_the_defaults(self):
        core = Core(self.paths)
        self.assertFalse(self.paths.victory_settings.exists())
        got = core.compose(RUN)
        self.assertEqual(got.errors, [])
        self.assertEqual(got.set["NATIV64_D3D12"], "vkx")
        self.assertEqual(got.set["NATIV64_RUN"], str(self.paths.runner_binary))
        self.assertEqual(got.set["NATIV64_VKX_UPSCALER"], "off", "a native run asks for Off")
        self.assertEqual(got.set["NATIV64_VKX_MNK"], "1")
        self.assertEqual(got.unset[:2], ["NATIV64_INPUT_SCRIPT", "NATIV64_INPUT_SOCKET"])
        self.assertIn("NATIV64_VKX_OWNED_DURABLES", got.unset)
        for gone in ("LD_PRELOAD", "VKD3D_CONFIG", "NATIV64_REFRESH_CHECK", "NATIV64_XG_CONSOLE_DEFAULTS"):
            self.assertNotIn(gone, got.environ({}))
        self.assertFalse(got.hang_watch)
        self.assertFalse([k for k in got.set if k.startswith(("LARP_", "VICTORY_"))])
        self.assertEqual(core.differences(got), [])


class DriverCache(TempHome):
    def test_a_run_gets_the_titles_own_driver_cache(self):
        got = Core(self.paths).compose(RUN)
        folder = self.paths.state / "larp-cache" / "nvidia-glcache"
        self.assertEqual(got.set["__GL_SHADER_DISK_CACHE_PATH"], str(folder))
        self.assertEqual(got.set["__GL_SHADER_DISK_CACHE_SIZE"], str(16 * 1024 ** 3))
        self.assertEqual(got.set["__GL_SHADER_DISK_CACHE_SKIP_CLEANUP"], "1")
        self.assertEqual(got.source["__GL_SHADER_DISK_CACHE_PATH"], "engine")
        self.assertFalse(folder.exists())
        compose.make_driver_cache(got.environ({}))
        self.assertTrue(folder.is_dir())
        compose.make_driver_cache({})  # no variable: nothing to make


class UpscalerOptions(TempHome):
    def assert_options(self, choices, typed):
        core = Core(self.paths)
        for key, offered in choices.items():
            with self.subTest(key=key):
                switch = core.table.by_id(key)
                self.assertEqual((switch.group, switch.default), ("engine", ""))
                self.assertEqual([c.value for c in switch.choices], ["", *offered])
                self.assertEqual(switch.free, key in typed)
                for value in [*offered, *([typed[key]] if key in typed else [])]:
                    core.store.set(key, value)
                    self.assertEqual(core.compose(RUN).set[key], value)
                core.store.set(key, "")
                self.assertEqual(core.compose(RUN).environ({key: "inherited"})[key], "inherited")

    def test_dlss_options(self):
        self.assert_options({
            "NATIV64_VKX_DLSS_PRESET": ["0", *"ABCDEFGHIJKLMNO"],
            "NATIV64_VKX_DLSS_PATH": [],
        }, {"NATIV64_VKX_DLSS_PATH": "/opt/my models:/opt/ngx"})


class Composition(TempHome):
    def setUp(self):
        super().setUp()
        self.fake_runner()

    def test_the_window_icon_goes_to_the_run_once_the_launcher_wrote_it(self):
        core = Core(self.paths)
        self.assertNotIn("NATIV64_WINDOW_ICON_PNG", core.compose(RUN).environ({}))
        self.paths.window_icon.parent.mkdir(parents=True, exist_ok=True)
        self.paths.window_icon.write_bytes(b"\x89PNG")
        self.assertEqual(core.compose(RUN).environ({})["NATIV64_WINDOW_ICON_PNG"], str(self.paths.window_icon))

    def test_the_upscalers(self):
        switch = Core(self.paths).table.by_id("NATIV64_VKX_UPSCALER")
        self.assertEqual([(c.value, c.label) for c in switch.choices], [
            ("off", "Off"), ("dlss", "DLSS (experimental, NVIDIA only)"),
            ("fsr4", "FSR 4 (experimental)"), ("xess", "Intel XeSS (experimental)"),
            ("d4r", "DLSS preset M via d4r (experimental)"), ("fsr", "FSR 3.1"),
        ])

    def test_resolution_leaves_the_default_alone_and_honors_overrides(self):
        core = Core(self.paths)
        key = "NATIV64_VKX_RESOLUTION"
        switch = core.table.by_id(key)
        self.assertEqual(switch.choices[0].label, "No launcher override")
        wide = ["2560x1080", "3440x1440", "5120x1440"]
        tall = ["1920x1280", "2160x1440", "2496x1664", "2880x1920", "3000x2000", "3240x2160", "3840x2560"]
        sixteen_ten = ["1280x800", "1440x900", "1680x1050", "1920x1200", "2240x1400", "2560x1600", "2880x1800",
                       "3072x1920", "3200x2000", "3840x2400"]
        self.assertEqual([c.value for c in switch.choices],
                         ["", "1920x1080", "2560x1440", "3840x2160", *tall, *sixteen_ten, *wide])
        self.assertNotIn(key, core.compose(RUN).environ({}))
        default = core.compose(RUN).set
        for size in ["2560x1440", *wide]:
            core.store.set(key, size)
            self.assertEqual(core.compose(RUN).set, {**default, key: size})
        core.store.set_many({key: ""}, extra="")
        self.assertEqual(core.compose(RUN).environ({key: "1920x1080"})[key], "1920x1080")
        core.store.set_many({}, extra="NATIV64_VKX_RESOLUTION=3840x2160")
        self.assertEqual(core.compose(RUN).environ({key: "1920x1080"})[key], "3840x2160")

    def test_frame_rate_cap_in_play_profiles(self):
        core = Core(self.paths)
        key = "NATIV64_VKX_FRAME_RATE"
        switch = core.table.by_id(key)
        self.assertEqual((switch.group, switch.default, switch.free), ("engine", "", False))
        self.assertEqual([c.value for c in switch.choices], ["", "30", "40", "60", "120", "240"])
        for profile in core.presets.profiles():
            with self.subTest(profile=profile):
                core.store.apply_snapshot(core.presets.get(profile))
                self.assertEqual(core.compose(RUN).environ({})[key], "60")
                core.store.set(key, "120")
                self.assertEqual(core.compose(RUN).environ({key: "40"})[key], "120")
                core.store.set(key, "")
                c = core.compose(RUN)
                self.assertNotIn(key, c.environ({}))
                self.assertEqual(c.environ({key: "40"})[key], "40")

    def test_saved_frame_rate_extra_still_wins(self):
        core = Core(self.paths)
        key = "NATIV64_VKX_FRAME_RATE"
        core.store.apply_snapshot({"values": {}, "extra": "NATIV64_VKX_FRAME_RATE=60"})
        core.store.set(key, "120")
        c = core.compose(RUN)
        self.assertEqual(c.errors + c.warnings, [])
        self.assertEqual([line for line in c.lines() if key in line], ["NATIV64_VKX_FRAME_RATE=60"])
        self.assertEqual(c.environ({key: "40"})[key], "60")

    def test_window_title_unless_the_extra_line_sets_it(self):
        core = Core(self.paths)
        self.assertEqual(core.compose(RUN).set["NATIV64_WINDOW_TITLE"], "nativ64 launcher 1.8.6")
        core.store.set_many({}, extra='NATIV64_WINDOW_TITLE="My window"')
        self.assertEqual(core.compose(RUN).set["NATIV64_WINDOW_TITLE"], "My window")

    def test_settings_file_lines_apply_and_menu_lines_do_not(self):
        self.paths.victory_settings.parent.mkdir(parents=True)
        self.paths.victory_settings.write_text(
            "# comment\r\nVICTORY_MENU_DLSS=quality\r\nVICTORY_DSP_GAIN=1\r\nVICTORY_REFRESH_CHECK=\r\n"
            " VICTORY_SOMETHING = 7 \r\nNOT_VICTORY=1\r\n")
        c = Core(self.paths).compose(RUN)
        self.assertEqual(c.set["NATIV64_VKX_DSP_GAIN"], "1")
        self.assertNotIn("NATIV64_REFRESH_CHECK", c.environ({}), "nothing reads it any more")
        self.assertNotIn("VICTORY_SOMETHING", c.set)
        self.assertNotIn("VICTORY_MENU_DLSS", c.set)
        self.assertNotIn("NOT_VICTORY", c.set)

    def test_extra_engine_assignments_cannot_select_an_invalid_runner(self):
        core = Core(self.paths)
        for value in ("", "victory", "LARP", "larp", "vkx"):
            with self.subTest(value=value):
                core.store.set_many({}, extra=f"NATIV64_D3D12={value} OTHER=kept")
                c = core.compose(RUN)
                self.assertEqual(c.set["NATIV64_D3D12"], "vkx")
                self.assertEqual(c.set["OTHER"], "kept")
                self.assertEqual(len(c.warnings), int(value != "vkx"))
                if c.warnings:
                    self.assertIn(f"NATIV64_D3D12={value}", c.warnings[0])

    def test_own_switches_and_bundles(self):
        core = Core(self.paths)
        core.store.set("NATIV64_WINDOW", "windowed")
        core.store.set("hang-watch", "on")
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_WINDOW"], "windowed")
        self.assertTrue(c.hang_watch)
        text = "\n".join(core.differences(c))
        for part in ("NATIV64_WINDOW=windowed", "hang watcher on"):
            self.assertIn(part, text)
        self.assertFalse(self.paths.victory_settings.exists(), "no VICTORY_* switch was changed")

    def test_title_affinity_is_opt_in(self):
        core = Core(self.paths)
        key = "NATIV64_THREAD_AFFINITY"
        switch = core.table.by_id(key)
        self.assertEqual((switch.group, switch.default), ("console", ""))
        self.assertNotIn(key, core.compose(RUN).environ({}))
        core.store.set(key, "1")
        self.assertEqual(core.compose(RUN).environ({})[key], "1")
        for profile in core.presets.profiles():
            core.store.apply_snapshot(core.presets.get(profile))
            self.assertNotIn(key, core.compose(RUN).environ({}), profile)

    def test_processor_count_is_unset_by_default_and_takes_typed_numbers(self):
        core = Core(self.paths)
        key = "NATIV64_CPU_LIMIT"
        switch = core.table.by_id(key)
        self.assertTrue(switch.free)
        self.assertNotIn(key, core.compose(RUN).environ({}))
        for value in ("16", "28"):
            core.store.set(key, value)
            self.assertEqual(core.compose(RUN).environ({})[key], value)
        core.store.set(key, "auto")
        self.assertNotIn(key, core.compose(RUN).environ({}))

    def test_frame_generation_is_the_drivers_variable_and_off_by_default(self):
        core = Core(self.paths)
        self.assertNotIn("NVPRESENT_ENABLE_SMOOTH_MOTION", core.compose(RUN).set)
        core.store.set("NVPRESENT_ENABLE_SMOOTH_MOTION", "1")
        c = core.compose(RUN)
        self.assertEqual(c.set["NVPRESENT_ENABLE_SMOOTH_MOTION"], "1")
        self.assertIn("NVPRESENT_ENABLE_SMOOTH_MOTION=1", "\n".join(core.differences(c)))
        self.assertFalse(self.paths.victory_settings.exists(), "not a VICTORY_* switch")

    def test_the_screen_is_passed_through_and_absent_when_unset(self):
        core = Core(self.paths)
        c = core.compose(RUN)
        self.assertNotIn("NATIV64_OUTPUT", c.set)
        self.assertNotIn("NATIV64_OUTPUT", c.unset)
        self.assertNotIn("NATIV64_OUTPUT", c.environ({}))
        core.store.set("NATIV64_OUTPUT", "HDMI-A-3")
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_OUTPUT"], "HDMI-A-3")
        self.assertEqual(c.source["NATIV64_OUTPUT"], "launcher")
        self.assertIn("NATIV64_OUTPUT=HDMI-A-3", "\n".join(core.differences(c)))
        self.assertFalse(self.paths.victory_settings.exists(), "not a VICTORY_* switch")
        core.store.set("NATIV64_OUTPUT", "")
        c = core.compose(RUN)
        self.assertNotIn("NATIV64_OUTPUT", c.set)
        self.assertNotIn("NATIV64_OUTPUT", c.unset)
        self.assertNotIn("NATIV64_OUTPUT", core.store.own().values)

    def test_extra_line(self):
        core = Core(self.paths)
        core.store.set_many({}, extra="FOO=1 'BAR=a b' -u VICTORY_THIN NATIV64_INPUT_SCRIPT=/x bad")
        c = core.compose(RUN)
        self.assertEqual(c.set["FOO"], "1")
        self.assertEqual(c.set["BAR"], "a b")
        self.assertIn("VICTORY_THIN", c.unset)
        self.assertIn("NATIV64_INPUT_SCRIPT", c.unset)
        self.assertNotIn("NATIV64_INPUT_SCRIPT", c.set)
        self.assertTrue(c.notes)
        self.assertEqual(len(c.errors), 1)

    def test_environ_applies_unsets_then_sets(self):
        c = Core(self.paths).compose(RUN)
        env = c.environ({"NATIV64_INPUT_SCRIPT": "x", "KEEP": "1", "VICTORY_THIN": "0"})
        self.assertNotIn("NATIV64_INPUT_SCRIPT", env)
        self.assertEqual(env["KEEP"], "1")
        self.assertEqual(env["VICTORY_THIN"], "0")


if __name__ == "__main__":
    unittest.main()
