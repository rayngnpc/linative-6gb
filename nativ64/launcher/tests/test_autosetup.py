"""Setup: Auto picks graphics settings from the card; Custom runs the player's own. Nothing here starts the title."""

from __future__ import annotations

import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_card import CardHome  # noqa: E402

from nativ64_launcher import autosetup  # noqa: E402
from nativ64_launcher.autosetup import CardFacts, FitRun, apply_step, choose, fit_step, memory_note  # noqa: E402
from nativ64_launcher.core import Core  # noqa: E402

RUN = "/run"
P1440 = (2560, 1440)


def nv(model: str, gib: int) -> CardFacts:
    return CardFacts("nvidia", model, gib * 1024)


class Choices(unittest.TestCase):
    def pick(self, facts, output=P1440):
        return choose(facts, output).values

    def test_the_biggest_card_gets_a_high_preset_and_ray_reconstruction(self):
        v = self.pick(nv("GeForce RTX 5090", 32))
        self.assertEqual((v["NATIV64_VKX_PRESET"], v["NATIV64_VKX_UPSCALER"], v["NATIV64_VKX_UPSCALER_SCALE"],
                          v["NATIV64_VKX_DLSS_RR"]), ("very_high", "dlss", "0.6666667", "on"))
        self.assertEqual(v["NATIV64_VKX_TEXTURE_QUALITY"], "")

    def test_12_gb_holds_medium_whatever_the_card_could_draw(self):
        # The 12 GB card that lost its driver on PS5 Pro (issue 31): Medium, no frame generation.
        v = self.pick(nv("GeForce RTX 5070", 12))
        self.assertEqual(v["NATIV64_VKX_PRESET"], "medium")
        self.assertEqual((v["NATIV64_VKX_DLSS_FG"], v["NATIV64_VKX_MOTION_FG"]), ("off", "off"))

    def test_8_gb_caps_textures(self):
        v = self.pick(nv("GeForce RTX 4060", 8))
        self.assertEqual((v["NATIV64_VKX_PRESET"], v["NATIV64_VKX_TEXTURE_QUALITY"], v["NATIV64_VKX_DLSS_RR"]),
                         ("series_s", "medium", "off"), "8 GB cards get Series S")
        v = self.pick(nv("GeForce RTX 3070", 8))
        self.assertEqual(v["NATIV64_VKX_PRESET"], "series_s", "issue 18's card")
        v = self.pick(nv("GeForce RTX 3050", 6))
        self.assertEqual((v["NATIV64_VKX_PRESET"], v["NATIV64_VKX_TEXTURE_QUALITY"]), ("series_s", "low"),
                         "Series S is Auto's floor: lighter is lower textures")

    def test_12_gb_rtx_30_cards_get_medium(self):
        # Card policy preset-medium-rtx30-12gb: bench RTX 3060 12 GB, Medium 21.2 fps at 1920x1080 output.
        v = self.pick(nv("GeForce RTX 3060", 12))
        self.assertEqual((v["NATIV64_VKX_PRESET"], v["NATIV64_VKX_UPSCALER_SCALE"]), ("medium", "0.5"))
        self.assertEqual(self.pick(nv("GeForce RTX 3060", 8))["NATIV64_VKX_PRESET"], "series_s", "the 8 GB 3060")
        self.assertEqual(self.pick(nv("GeForce RTX 3080 Ti", 12))["NATIV64_VKX_PRESET"], "medium")
        self.assertEqual(self.pick(nv("GeForce RTX 3090", 24))["NATIV64_VKX_PRESET"], "high", "a floor, never lower")

    def test_a_slower_card_with_much_memory_is_held_by_its_class(self):
        v = self.pick(CardFacts("amd", "Radeon RX 6700 XT", 12 * 1024))
        self.assertEqual(v["NATIV64_VKX_PRESET"], "series_s")

    def test_the_output_size_sets_the_upscaler_mode(self):
        card = nv("GeForce RTX 5080", 16)
        self.assertEqual([self.pick(card, size)["NATIV64_VKX_UPSCALER_SCALE"]
                          for size in ((1920, 1080), P1440, (3840, 2160))], ["0.6666667", "0.6666667", "0.58"])
        self.assertEqual(self.pick(card, None), self.pick(card, P1440))

    def test_radeon(self):
        v = self.pick(CardFacts("amd", "Radeon RX 9070 XT", 16 * 1024))
        self.assertEqual((v["NATIV64_VKX_PRESET"], v["NATIV64_VKX_UPSCALER"], v["NATIV64_VKX_DLSS_RR"]),
                         ("high", "fsr4", "off"))
        v = self.pick(CardFacts("amd", "Radeon RX 6700 XT", 12 * 1024))
        self.assertEqual((v["NATIV64_VKX_PRESET"], v["NATIV64_VKX_UPSCALER"]), ("series_s", "fsr"))
        self.assertEqual([autosetup.card_class(CardFacts("amd", m, 0)) for m in
                          ("Radeon RX 7900 XTX", "Radeon RX 7800 XT", "Radeon RX 9060 XT", "Radeon RX 6800")],
                         [80, 70, 60, 60])

    def test_unknown_memory_counts_as_8_gb(self):
        self.assertEqual(self.pick(CardFacts("nvidia", "", 0))["NATIV64_VKX_PRESET"], "series_s")

    def test_only_the_tables_switches(self):
        managed = set(autosetup.MANAGED) - {"NATIV64_VKX_ADAPTIVE_RES"}
        c = choose(nv("GeForce RTX 5090", 32), P1440, managed)
        self.assertEqual(set(c.values), managed)
        self.assertNotIn("adaptive", c.summary)

    def test_the_summary_says_what_and_for_which_card(self):
        self.assertEqual(choose(nv("GeForce RTX 5070", 12), P1440).summary,
                         "Auto: Medium preset, DLSS Quality, ray reconstruction, adaptive resolution, 60 fps cap, "
                         "for your GeForce RTX 5070 with 12 GB.")

    def test_memory_note(self):
        heavy = {"NATIV64_VKX_PRESET": "ps5_pro", "NATIV64_VKX_DLSS_RR": "on", "NATIV64_VKX_DLSS_FG": "2x"}
        note = memory_note(heavy, nv("GeForce RTX 5070", 12), P1440)
        self.assertIn("PS5 Pro with frame generation and ray reconstruction may need more than the 12 GB", note)
        self.assertEqual(memory_note(heavy, nv("GeForce RTX 5090", 32), P1440), "")
        self.assertEqual(memory_note({"NATIV64_VKX_PRESET": "medium"}, nv("GeForce RTX 5070", 12), P1440), "")
        self.assertEqual(memory_note(heavy, CardFacts("nvidia", "x", 0), P1440), "", "memory unknown: no guess")
        self.assertIn("4K", memory_note({"NATIV64_VKX_PRESET": "very_high"}, nv("GeForce RTX 5070", 12), (3840, 2160)))
        self.assertEqual(memory_note({"NATIV64_VKX_PRESET": "very_high"}, nv("GeForce RTX 5070", 12), P1440), "")

    def test_vram_table(self):
        self.assertEqual([autosetup.table_vram_mib(m) for m in ("GeForce RTX 5070 Ti", "GeForce RTX 5070", "Quadro")],
                         [16384, 12288, 0])


DAY = 86400.0
LINE = "I +0001.000000 f-      nativ64-run/1        memory.fit             "


def memory_summary(episodes=0, verdict="keep", n=0) -> str:
    return (f"{LINE}{f'n={n} ' if n else ''}what=summary when=minute seconds=1800 short_episodes={episodes} short_s=0 "
            f"min_headroom_mib=900 budget_mib=10417 verdict={verdict}")


class MemoryFit(unittest.TestCase):
    def log(self, *lines: str) -> Path:
        d = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        (d / "title.log").write_text("".join(line + "\n" for line in lines))
        return d / "title.log"

    def test_what_a_run_says(self):
        self.assertIsNone(autosetup.run_memory(self.log("nothing here")))
        self.assertEqual(autosetup.run_memory(self.log(memory_summary(), memory_summary(n=2))), "keep")
        self.assertEqual(autosetup.run_memory(self.log(memory_summary(verdict="raise"))), "raise")
        self.assertEqual(autosetup.run_memory(self.log(memory_summary(), memory_summary(1, "lower", n=2))), "lower")
        # Crashed after running short, before the next summary.
        self.assertEqual(autosetup.run_memory(self.log(
            memory_summary(), f"{LINE}what=short reason=floor usage_mib=10700 budget_mib=10417 raw_budget_mib=10801 "
                              "pool_mib=4100 paged_mib=0")), "lower")

    def test_the_step_follows_the_runs(self):
        now = 100 * DAY
        k = "GeForce RTX 3060/12288"
        runs = [FitRun(now - 5 * DAY, k, 0, "lower"), FitRun(now - 4 * DAY, k, 1, "keep")]
        self.assertEqual(fit_step(runs, k, now), (1, "keep"))
        # Room to spare, but step 0 ran short this fortnight: stay.
        runs.append(FitRun(now - 3 * DAY, k, 1, "raise"))
        self.assertEqual(fit_step(runs, k, now), (1, "raise"))
        # Two weeks on, the short run has aged out: one step back.
        self.assertEqual(fit_step(runs[1:], k, now), (0, "raise"))
        self.assertEqual(fit_step(runs, "GeForce RTX 5090/32768", now), (0, None), "another card")
        self.assertEqual(fit_step([FitRun(now - 20 * DAY, k, 0, "lower")], k, now), (0, None), "too old")
        # A run without memory lines (older vkx, a quick quit) keeps its step.
        self.assertEqual(fit_step([FitRun(now - DAY, k, 2, None)], k, now), (2, None))
        self.assertEqual(fit_step([FitRun(now - DAY, k, autosetup.FIT_MAX_STEP, "lower")], k, now)[0],
                         autosetup.FIT_MAX_STEP)

    def test_the_ladder(self):
        self.assertEqual(apply_step({"NATIV64_VKX_PRESET": "very_high", "NATIV64_VKX_TEXTURE_QUALITY": ""}, 1),
                         ({"NATIV64_VKX_PRESET": "high", "NATIV64_VKX_TEXTURE_QUALITY": ""}, 1))
        self.assertEqual(apply_step({"NATIV64_VKX_PRESET": "high", "NATIV64_VKX_TEXTURE_QUALITY": "medium"}, 1),
                         ({"NATIV64_VKX_PRESET": "medium", "NATIV64_VKX_TEXTURE_QUALITY": "low"}, 1))
        # Series S is the floor: then low textures, then nothing more to take.
        self.assertEqual(apply_step({"NATIV64_VKX_PRESET": "medium", "NATIV64_VKX_TEXTURE_QUALITY": ""}, 3),
                         ({"NATIV64_VKX_PRESET": "series_s", "NATIV64_VKX_TEXTURE_QUALITY": "low"}, 2))
        self.assertEqual(apply_step({"NATIV64_VKX_PRESET": "series_s", "NATIV64_VKX_TEXTURE_QUALITY": "low"}, 2)[1],
                         0)

    def test_the_summary_says_why(self):
        c = choose(nv("GeForce RTX 5070", 12), P1440, step=1)
        self.assertEqual((c.values["NATIV64_VKX_PRESET"], c.values["NATIV64_VKX_TEXTURE_QUALITY"]), ("series_s", ""))
        self.assertTrue(c.summary.startswith("Auto: Series S preset"))
        self.assertTrue(c.summary.endswith("One step lighter: a recent session ran short of video memory."))
        self.assertEqual(c.step, 1)


class Setup(CardHome):
    """The fake machine has a GeForce RTX 5090 (01:00.0) and a Radeon RX 9070; NVIDIA is the default card."""

    AUTO = True

    def setUp(self):
        super().setUp()
        # Never the computer's own card: the table's size for the model.
        self.enterContext(patch.object(autosetup, "nvidia_vram_mib", lambda address: 0))

    def test_a_new_player_gets_auto(self):
        core = Core(self.paths)
        self.assertTrue(core.store.auto_setup())
        self.assertTrue(core.auto_active())
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_PRESET"], c.set["NATIV64_VKX_UPSCALER"], c.set["NATIV64_VKX_FRAME_RATE"]),
                         ("very_high", "dlss", "60"))
        self.assertIn("for your GeForce RTX 5090 with 32 GB.", core.setup_note())
        self.assertFalse(self.paths.own_settings.exists(), "Auto writes nothing until the player changes something")

    def test_a_player_with_their_own_settings_keeps_them(self):
        self.paths.own_settings.parent.mkdir(parents=True, exist_ok=True)
        self.paths.own_settings.write_text(json.dumps({"values": {"NATIV64_VKX_PRESET": "ultra"}}))
        core = Core(self.paths)
        self.assertFalse(core.store.auto_setup())
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_PRESET"], "ultra")
        self.paths.own_settings.write_text(json.dumps({"values": {}, "profile": "1440p native"}))
        self.assertFalse(Core(self.paths).store.auto_setup(), "a loaded profile is a choice too")

    def test_changing_a_managed_setting_starts_custom_from_autos_choices(self):
        core = Core(self.paths)
        core.store.set("NATIV64_VKX_PRESET", "low")
        self.assertFalse(core.store.auto_setup())
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_PRESET"], c.set["NATIV64_VKX_UPSCALER"], c.set["NATIV64_VKX_DLSS_RR"]),
                         ("low", "dlss", "on"))

    def test_screen_sets_the_size_that_fits_the_screen(self):
        # Left unset the game keeps its preset's own output (3840x2160 from Medium up) on any screen.
        core = Core(self.paths)
        self.assertNotIn("NATIV64_VKX_RESOLUTION", core.compose(RUN).set, "screen size unknown: nothing set")
        core.display_size = (2176, 1224)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_RESOLUTION"], "1920x1080")
        core.display_size = (2560, 1440)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_RESOLUTION"], "2560x1440")
        self.assertIn("Screen (2560x1440)", [core.auto_choice().values["NATIV64_VKX_RESOLUTION"] and
                                             f"Screen ({core.auto_choice().values['NATIV64_VKX_RESOLUTION']})"])
        core.display_size = (3840, 2160)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_RESOLUTION"], "3840x2160", "Very High's own size")
        core.store.set("NATIV64_VKX_RESOLUTION", "3840x2160")
        self.assertTrue(core.store.auto_setup())
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_RESOLUTION"], "3840x2160", "a chosen size wins")
        core.store.set("NATIV64_VKX_RESOLUTION", "")
        core.display_size = (2560, 1440)
        core.store.set_auto_setup(False)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_RESOLUTION"], "2560x1440", "Custom starts from Auto's")

    def test_other_settings_stay_auto(self):
        core = Core(self.paths)
        core.store.set("NATIV64_WINDOW", "windowed")
        self.assertTrue(core.store.auto_setup())

    def test_custom_starts_from_auto_and_auto_comes_back(self):
        core = Core(self.paths)
        core.store.set_auto_setup(False)
        self.assertEqual(core.store.values()["NATIV64_VKX_PRESET"], "very_high")
        core.store.set("NATIV64_VKX_PRESET", "ps5_pro")
        core.store.set_auto_setup(True)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_PRESET"], "very_high")
        self.assertEqual(core.store.values()["NATIV64_VKX_PRESET"], "ps5_pro", "the player's own stay stored")
        core.store.set_auto_setup(False)
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_PRESET"], "ps5_pro", "the player's own come back")

    def test_trying_auto_keeps_an_existing_custom_setup(self):
        self.paths.own_settings.parent.mkdir(parents=True, exist_ok=True)
        self.paths.own_settings.write_text(json.dumps({"values": {"NATIV64_VKX_PRESET": "ultra",
                                                                  "NATIV64_VKX_FRAME_RATE": "120"}}))
        core = Core(self.paths)
        core.store.set_auto_setup(True)
        core.store.set_auto_setup(False)
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_PRESET"], c.set["NATIV64_VKX_FRAME_RATE"]), ("ultra", "120"))

    def test_a_preset_saved_under_auto_holds_what_runs(self):
        core = Core(self.paths)
        snap = core.store.snapshot()
        self.assertEqual((snap["values"]["NATIV64_VKX_PRESET"], snap["values"]["NATIV64_VKX_UPSCALER"]),
                         ("very_high", "dlss"))

    def test_a_profile_is_custom_and_defaults_are_auto(self):
        core = Core(self.paths)
        core.load_preset("1440p native")
        self.assertFalse(core.store.auto_setup())
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_UPSCALER"], "off")
        core.store.defaults()
        self.assertTrue(core.store.auto_setup())

    def test_a_change_in_the_game_menu_starts_custom(self):
        core = Core(self.paths)
        core.store.set("NATIV64_WINDOW", "windowed")  # the launcher's files exist
        ingame = self.paths.own_settings.parent / "ingame.conf"
        later = time.time() + 5
        ingame.write_text("NATIV64_VKX_PRESET=ultra\n")
        os.utime(ingame, (later, later))
        core = Core(self.paths)
        self.assertFalse(core.store.auto_setup())
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_PRESET"], c.set["NATIV64_VKX_UPSCALER"]), ("ultra", "dlss"))

    def test_the_game_menu_saving_autos_value_changes_nothing(self):
        core = Core(self.paths)
        core.store.set("NATIV64_WINDOW", "windowed")
        ingame = self.paths.own_settings.parent / "ingame.conf"
        later = time.time() + 5
        ingame.write_text("NATIV64_VKX_PRESET=very_high\nNATIV64_VKX_HUD=fps\n")
        os.utime(ingame, (later, later))
        self.assertTrue(Core(self.paths).store.auto_setup())

    def test_no_card_found_runs_the_saved_settings(self):
        self.fake_machine(nodes=(), where="empty")
        core = Core(self.paths)
        self.assertTrue(core.store.auto_setup())
        self.assertFalse(core.auto_active())
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_PRESET"], "medium")

    def test_custom_warns_when_the_card_is_short_of_memory(self):
        core = Core(self.paths)
        self.enterContext(patch.object(autosetup, "table_vram_mib", lambda model: 12288))
        core.store.set_many({"NATIV64_VKX_PRESET": "ps5_pro", "NATIV64_VKX_DLSS_FG": "2x"})
        self.assertIn("may need more than the 12 GB", core.setup_note())


    def fake_run(self, name: str, *lines: str, age: float = 0) -> Path:
        d = self.paths.runs / f"nativ64-run-{name}"
        d.mkdir(parents=True)
        log = d / "title.log"
        # As vkx logs them: from the second line of a kind on, a count before the text.
        log.write_text("".join(f"I +0001.000000 f-      nativ64-run/1        gfx.adaptive_res       "
                               f"{f'n={i + 1} ' if i else ''}{line}\n" for i, line in enumerate(lines)))
        when = time.time() - age
        os.utime(log, (when, when))
        return d

    def summary(self, suggest: float, ceiling: float = 0.667, samples: int = 600) -> str:
        return (f"what=summary when=end scale_now={ceiling:.3f} suggest={suggest:.3f} start=1.000 floor=0.500 "
                f"ceiling={ceiling:.3f} samples={samples} changes=3 applies=next_run")

    def test_adaptive_resolution_starts_where_the_last_run_suggests(self):
        core = Core(self.paths)
        self.assertNotIn("NATIV64_VKX_ADAPTIVE_RES_START", core.compose(RUN).set, "no run yet")
        self.fake_run("old", self.summary(0.5), age=100)
        self.fake_run("new", self.summary(0.6, samples=100), self.summary(0.575))
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_ADAPTIVE_RES"], c.set["NATIV64_VKX_ADAPTIVE_RES_START"]), ("on", "0.575"))
        self.assertIn("The last run suggests rendering at 57% of the screen.", core.setup_note())

    def test_a_short_run_says_nothing_and_an_older_one_counts(self):
        self.fake_run("old", self.summary(0.55), age=100)
        self.fake_run("new", self.summary(0.5, samples=30))
        self.assertEqual(Core(self.paths).compose(RUN).set["NATIV64_VKX_ADAPTIVE_RES_START"], "0.550")

    def test_another_upscaler_mode_or_room_to_spare_keeps_the_modes_size(self):
        self.fake_run("a", self.summary(0.45, ceiling=0.5))
        self.assertNotIn("NATIV64_VKX_ADAPTIVE_RES_START", Core(self.paths).compose(RUN).set)
        self.fake_run("b", self.summary(0.65))  # what vkx suggests with room to spare at Quality
        self.assertNotIn("NATIV64_VKX_ADAPTIVE_RES_START", Core(self.paths).compose(RUN).set)

    def test_off_or_the_extra_line_wins(self):
        self.fake_run("a", self.summary(0.55))
        core = Core(self.paths)
        core.store.set_many({}, extra="NATIV64_VKX_ADAPTIVE_RES_START=90")
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_ADAPTIVE_RES_START"], "90")
        core.store.set_many({"NATIV64_VKX_ADAPTIVE_RES": "off"}, extra="")
        self.assertNotIn("NATIV64_VKX_ADAPTIVE_RES_START", core.compose(RUN).set)

    def fit_run(self, name: str, step: int, *lines: str, age: float = 0, card="GeForce RTX 5090/32768") -> None:
        d = self.paths.runs / f"nativ64-run-{name}"
        d.mkdir(parents=True)
        (d / "run.env").write_text(f"# nativ64-launcher run\n# auto setup: card={card} step={step}\n-u X\n")
        (d / "title.log").write_text("".join(line + "\n" for line in lines))
        when = time.time() - age
        os.utime(d / "title.log", (when, when))

    def test_auto_runs_lighter_after_a_session_ran_short(self):
        core = Core(self.paths)
        c = core.compose(RUN)
        self.assertIn("auto setup: card=GeForce RTX 5090/32768 step=0", c.header)
        self.fit_run("a", 0, memory_summary(1, "lower"))
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_VKX_PRESET"], "high")
        self.assertIn("auto setup: card=GeForce RTX 5090/32768 step=1", c.header)
        self.assertIn("One step lighter", core.setup_note())
        # Room to spare at the lighter step: back up, but not into the step that ran short this fortnight.
        self.fit_run("b", 1, memory_summary(verdict="raise"))
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_PRESET"], "high")

    def test_clearing_autos_stats_starts_it_over_and_keeps_the_logs(self):
        core = Core(self.paths)
        self.assertFalse(core.auto_history(), "no run yet")
        self.fit_run("a", 0, memory_summary(1, "lower"),
                     "I +0001.000000 f-      nativ64-run/1        gfx.adaptive_res       " + self.summary(0.55))
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_PRESET"], c.set["NATIV64_VKX_ADAPTIVE_RES_START"]), ("high", "0.550"))
        self.assertTrue(core.auto_history())
        core.store.clear_auto_history(time.time())
        c = core.compose(RUN)
        self.assertEqual(c.set["NATIV64_VKX_PRESET"], "very_high")
        self.assertNotIn("NATIV64_VKX_ADAPTIVE_RES_START", c.set)
        self.assertIn("auto setup: card=GeForce RTX 5090/32768 step=0", c.header)
        self.assertFalse(core.auto_history())
        self.assertTrue((self.paths.runs / "nativ64-run-a" / "title.log").exists(), "the run's logs stay")
        self.assertFalse(Core(self.paths).auto_history(), "the clear is saved")
        # A run after the clear counts again.
        self.fit_run("b", 0, memory_summary(1, "lower"), age=-5)
        self.assertEqual(Core(self.paths).compose(RUN).set["NATIV64_VKX_PRESET"], "high")

    def test_the_play_page_says_when_slow_diagnostics_are_on(self):
        core = Core(self.paths)
        self.assertEqual(core.diagnostics_note(), "")
        core.store.set_many({"NATIV64_VKX_CHECKING": "on", "NATIV64_VKX_BREADCRUMBS": "full"})
        note = core.diagnostics_note()
        self.assertIn("GPU memory checking, GPU breadcrumbs (Full)", note)
        self.assertIn("Settings: Auto", note)
        core.store.set_many({"NATIV64_VKX_CHECKING": "off", "NATIV64_VKX_BREADCRUMBS": "list"})
        self.assertEqual(core.diagnostics_note(), "", "List breadcrumbs cost nothing to speak of")
        core.store.set_many({}, extra="NATIV64_VKX_NV_DIAGNOSTICS=on")
        self.assertIn("NVIDIA crash details", core.diagnostics_note(), "the extra line counts too")

    def test_runs_of_another_card_or_custom_do_not_count(self):
        self.fit_run("a", 0, memory_summary(1, "lower"), card="GeForce RTX 3060/12288")
        d = self.paths.runs / "nativ64-run-custom"
        d.mkdir(parents=True)
        (d / "run.env").write_text("# nativ64-launcher run\n")
        (d / "title.log").write_text(memory_summary(1, "lower") + "\n")
        self.assertEqual(Core(self.paths).compose(RUN).set["NATIV64_VKX_PRESET"], "very_high")

    def test_custom_hears_that_the_last_session_ran_short(self):
        core = Core(self.paths)
        core.store.set_auto_setup(False)
        self.fit_run("a", 0, memory_summary(1, "lower"))
        self.assertIn("Your last session ran short of video memory.", core.setup_note())
        self.assertNotIn("auto setup:", "\n".join(core.compose(RUN).header))

    def test_the_play_page_shows_the_setup(self):
        from test_gui import APP  # noqa: F401  (the QApplication)
        from helpers import close_window
        from nativ64_launcher import gui
        core = Core(self.paths)
        w = gui.MainWindow(core)
        self.addCleanup(close_window, w)
        row = w.run_page.profiles
        self.assertEqual(row.setup.currentText(), "Auto (recommended)")
        self.assertTrue(row.setup_note.text().startswith("Auto: Very high preset, DLSS Quality, ray reconstruction, "
                                                          "adaptive resolution"))
        self.assertEqual(row.current.toolTip(), "Current: Auto")
        self.assertFalse(row.clear_stats.isEnabled(), "nothing to clear yet")
        self.fit_run("a", 0, memory_summary(1, "lower"))
        w.settings.refresh()
        self.assertTrue(row.clear_stats.isEnabled())
        row.clear_stats.click()
        self.assertFalse(row.clear_stats.isEnabled())
        self.assertEqual(core.compose(RUN).set["NATIV64_VKX_PRESET"], "very_high")
        # The settings page shows what Auto runs.
        self.assertEqual(w.settings.combos["NATIV64_VKX_PRESET"].currentData(), "very_high")
        row.setup.setCurrentIndex(1)
        row.setup.activated.emit(1)
        self.assertFalse(core.store.auto_setup())
        self.assertEqual((row.setup_note.text(), row.current.toolTip()), ("", "Current: Custom"))
        self.assertEqual(core.store.values()["NATIV64_VKX_PRESET"], "very_high")
        # A managed setting changed on the settings page: Custom too.
        core.store.set_auto_setup(True)
        w.settings.refresh()
        combo = w.settings.combos["NATIV64_VKX_PRESET"]
        combo.setCurrentIndex(combo.findData("low"))
        self.assertFalse(core.store.auto_setup())
        self.assertEqual(row.setup.currentText(), "Custom")
        if out := os.environ.get("AUTOSETUP_SHOT"):  # a look at the Play page, offscreen
            core.store.set_auto_setup(True)
            w.settings.refresh()
            w.resize(1100, 760)
            w.tabs.setCurrentWidget(w.run_page)
            w.grab().save(out)


if __name__ == "__main__":
    unittest.main()


class Targets(unittest.TestCase):
    """Auto plans around the frame rate and frame generation picked on the Play page."""

    def test_the_cap_counts_rendered_frames_and_the_scale_follows_them(self):
        facts = autosetup.CardFacts("nvidia", "NVIDIA GeForce RTX 5070", 12288)
        base = autosetup.choose(facts, (2560, 1440)).values
        self.assertEqual(base["NATIV64_VKX_FRAME_RATE"], "60")
        fast = autosetup.choose(facts, (2560, 1440), fps=120).values
        self.assertEqual(fast["NATIV64_VKX_FRAME_RATE"], "120")
        self.assertLess(float(fast["NATIV64_VKX_UPSCALER_SCALE"]), float(base["NATIV64_VKX_UPSCALER_SCALE"]))
        slow = autosetup.choose(facts, (2560, 1440), fps=30).values
        self.assertGreaterEqual(float(slow["NATIV64_VKX_UPSCALER_SCALE"]), float(base["NATIV64_VKX_UPSCALER_SCALE"]))
        fg = autosetup.FrameGen(2, "NATIV64_VKX_DLSS_FG", "2x", "DLSS frame generation 2x")
        gen = autosetup.choose(facts, (2560, 1440), fps=120, fg=fg)
        self.assertEqual(gen.values["NATIV64_VKX_FRAME_RATE"], "60")
        self.assertEqual(gen.values["NATIV64_VKX_DLSS_FG"], "2x")
        self.assertEqual(gen.values["NATIV64_VKX_UPSCALER_SCALE"], base["NATIV64_VKX_UPSCALER_SCALE"])
        self.assertIn("DLSS frame generation 2x to 120 fps", gen.summary)
        self.assertIn("60 fps cap", autosetup.choose(facts, (2560, 1440)).summary)



class TargetsOnTheCard(Setup):
    def test_frame_generation_amounts_follow_the_card(self):
        core = Core(self.paths)
        amounts = lambda model: [g.amount for g in core.auto_frame_gen(autosetup.CardFacts("nvidia", model, 12288))]
        self.assertEqual(amounts("NVIDIA GeForce RTX 5070"), [2, 3, 4, 5, 6])
        self.assertEqual(amounts("NVIDIA GeForce RTX 4070"), [2])
        self.assertEqual(amounts("NVIDIA GeForce RTX 3060"), [])

    def test_the_run_follows_the_targets_and_stays_auto(self):
        core = Core(self.paths)
        self.assertEqual(core.store.auto_targets(), (60, 1))
        core.store.set_auto_targets(fps=120, fg=2)
        self.assertEqual(core.store.auto_targets(), (120, 2))
        self.assertTrue(core.store.auto_setup())
        c = core.compose(RUN)
        self.assertEqual((c.set["NATIV64_VKX_DLSS_FG"], c.set["NATIV64_VKX_FRAME_RATE"]), ("2x", "60"))
        self.assertIn("DLSS frame generation 2x to 120 fps", core.setup_note())
        core.store.set_auto_targets(fg=1)
        c = core.compose(RUN)
        self.assertEqual((c.set.get("NATIV64_VKX_DLSS_FG", "off"), c.set["NATIV64_VKX_FRAME_RATE"]), ("off", "120"))


class XessAndAnr(Setup):
    """The user's tests: XeSS is the best upscaler and ANR the best frame generation on every card. Auto uses them
    wherever the runner has them."""

    RUNNER = "engines: vkx\nvkx xess: available\nvkx anr: available\n"

    def test_auto_uses_xess_and_anr_when_the_runner_has_them(self):
        core = Core(self.paths)
        with patch.object(Core, "runner_answer", lambda _self: (0, XessAndAnr.RUNNER, "")):
            choice = core.auto_choice()
            self.assertEqual(choice.values["NATIV64_VKX_UPSCALER"], "xess")
            self.assertEqual(choice.values["NATIV64_VKX_DLSS_RR"], "off", "ray reconstruction is DLSS's")
            self.assertIn("XeSS Quality", choice.summary)
            gens = core.auto_frame_gen()
            self.assertEqual([(g.amount, g.value) for g in gens],
                             [(2, "anr"), (3, "anr3"), (4, "anr4"), (5, "anr5"), (6, "anr6")])
            core.store.set_auto_targets(fps=120, fg=2)
            c = core.compose(RUN)
            self.assertEqual((c.set["NATIV64_VKX_UPSCALER"], c.set["NATIV64_VKX_MOTION_FG"],
                              c.set["NATIV64_VKX_FRAME_RATE"]), ("xess", "anr", "60"))
            self.assertIn("ANR frame generation 2x to 120 fps", core.setup_note())
            facts30 = autosetup.CardFacts("nvidia", "NVIDIA GeForce RTX 3060", 12288)
            self.assertEqual(len(core.auto_frame_gen(facts30)), 5, "ANR runs on RTX 30 cards too")

    def test_without_them_auto_keeps_the_cards_own(self):
        core = Core(self.paths)
        with patch.object(Core, "runner_answer", lambda _self: (0, "engines: vkx\n", "")):
            self.assertEqual(core.auto_choice().values["NATIV64_VKX_UPSCALER"], "dlss")
            self.assertEqual([g.value for g in core.auto_frame_gen()], ["2x", "3x", "4x", "5x", "6x"])


class FitOutput(unittest.TestCase):
    """Auto's "Screen" sets the listed size that fits the screen: unset, the game keeps its preset's 3840x2160."""
    SIZES = ("1920x1080", "2560x1440", "3840x2160", "2560x1080", "3440x1440", "1920x1200", "2560x1600")

    def test_sizes(self):
        for screen, want in (((1920, 1080), "1920x1080"), ((2560, 1440), "2560x1440"), ((3840, 2160), "3840x2160"),
                             ((2176, 1224), "1920x1080"), ((3440, 1440), "3440x1440"), ((2560, 1600), "2560x1600"),
                             ((1366, 768), "1920x1080"), ((5120, 2880), "3840x2160"), ((2880, 1800), "2560x1600")):
            with self.subTest(screen=screen):
                self.assertEqual(autosetup.fit_output(screen, self.SIZES), want)

    def test_slower_cards_draw_at_1080p_at_most(self):
        # Bench RTX 3060 12 GB on a 4K screen: Medium 12.5 fps at 3840x2160, 21.2 fps at 1920x1080.
        nv = lambda model, gb: CardFacts("nvidia", model, gb * 1024)  # noqa: E731
        self.assertEqual(autosetup.output_height_for(nv("GeForce RTX 3060", 12), "medium"), 1080)
        self.assertEqual(autosetup.output_height_for(CardFacts("amd", "Radeon RX 6700 XT", 12288), "series_s"), 1080)
        self.assertEqual(autosetup.output_height_for(nv("GeForce RTX 3080 Ti", 12), "medium"), 2160)
        self.assertEqual(autosetup.output_height_for(nv("GeForce RTX 5090", 32), "very_high"), 2160)

    def test_never_above_the_presets_own_output(self):
        # Low and Series S draw at 1080p unset: Series S on a 4K screen went from 22 to 13 fps at 3840x2160 (bench).
        self.assertEqual(autosetup.preset_output_height("series_s"), 1080)
        self.assertEqual(autosetup.preset_output_height("low"), 1080)
        self.assertEqual(autosetup.preset_output_height("medium"), 2160)
        for screen, want in (((3840, 2160), "1920x1080"), ((2560, 1440), "1920x1080"), ((3440, 1440), "2560x1080"),
                             ((1920, 1080), "1920x1080"), ((2560, 1600), "1920x1080")):
            with self.subTest(screen=screen):
                self.assertEqual(autosetup.fit_output(screen, self.SIZES, 1080), want)
