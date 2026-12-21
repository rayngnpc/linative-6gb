"""The card policy (card_policy.txt): one file decides every per-card default, limit and note."""
import re
import unittest
from pathlib import Path

from nativ64_launcher import card_policy as cp

PACKAGE = Path(cp.__file__).parent


class Parse(unittest.TestCase):
    def test_sections_keys_and_continuation_lines(self):
        rules, examples = cp.parse("# c\n[a]\nvendor = nvidia\nswitches =\n    X\n    Y_*\nwhy = a = b\n\n[examples]\nRTX 5090 = 50\n")
        self.assertEqual(rules, [{"id": "a", "vendor": "nvidia", "switches": "X\nY_*", "why": "a = b"}])
        self.assertEqual(examples, {"RTX 5090": "50"})

    def test_bad_lines_are_refused(self):
        for text in ("vendor = nvidia\n", "[a]\nno delimiter\n", "    orphan\n"):
            with self.assertRaises(ValueError, msg=text):
                cp.parse(text)

    def test_every_rule_is_complete_and_player_text_follows_the_wording_rules(self):
        ids = [r.id for r in cp.rules()]
        self.assertEqual(len(ids), len(set(ids)))
        for r in cp.rules():
            self.assertIn(r.kind, cp.KINDS, r.id)
            self.assertTrue(r.why, r.id)
            self.assertTrue(r.settings or r.switches or r.kind in ("note", "engine"), r.id)
            self.assertNotRegex(r.why, r"(?i)fault|GFX_|donor|King Crimson", r.id)
            if r.elsewhere:
                self.assertIn(r.elsewhere, ("off", "unset"), r.id)


class Matchers(unittest.TestCase):
    def test_geforce_series_matches_the_files_examples(self):
        self.assertGreaterEqual(len(cp.examples()), 8)
        for name, series in cp.examples().items():
            self.assertEqual(cp.geforce_series(name), series, name)

    def test_radeon_series_and_vendor(self):
        self.assertEqual(cp.radeon_series("AMD Radeon RX 9070 XT"), 9)
        self.assertEqual(cp.radeon_series("AMD Radeon RX 6700 XT"), 6)
        self.assertIsNone(cp.radeon_series("Radeon 780M"))
        self.assertEqual([cp.vendor_of(n) for n in ("NVIDIA GeForce RTX 3060", "AMD Radeon RX 9070 XT", "Intel Arc A770", "x")],
                         ["nvidia", "amd", "intel", None])


class Queries(unittest.TestCase):
    def ids(self, vendor, model, kind=None):
        return [r.id for r in cp.rules_for(vendor, model, kind)]

    def test_rules_for_each_card(self):
        self.assertEqual(self.ids("nvidia", "NVIDIA GeForce RTX 3060", "fixed"), ["rtx30-40-safe-vulkan-paths"])
        self.assertEqual(self.ids("nvidia", "RTX 5090", "fixed"), [])
        self.assertIn("custom-shaders-rtx50", self.ids("nvidia", "RTX 5090"))
        self.assertNotIn("custom-shaders-rtx50", self.ids("nvidia", "RTX 4090"))
        self.assertIn("upscaler-rx9000", self.ids("amd", "AMD Radeon RX 9070 XT"))
        self.assertIn("vkx-rtx30-40", self.ids(None, "GeForce RTX 4070"))

    def test_fixed_defaults_and_notes(self):
        self.assertEqual(cp.fixed("nvidia", "RTX 4090"), {"NATIV64_VKX_PROVEN_PATHS": "on"})
        self.assertEqual(cp.fixed("amd", "AMD Radeon RX 9070 XT"), {})
        self.assertEqual(cp.auto_default("nvidia", "RTX 3060", "NATIV64_VKX_HDR"), "off")
        self.assertIsNone(cp.auto_default("nvidia", "RTX 5090", "NATIV64_VKX_HDR"))
        self.assertEqual(cp.auto_default("amd", "AMD Radeon RX 9070 XT", "NATIV64_VKX_UPSCALER"), "fsr4")
        self.assertEqual(cp.auto_default("amd", "AMD Radeon RX 6700 XT", "NATIV64_VKX_UPSCALER"), "fsr")
        self.assertEqual(cp.auto_default("nvidia", "RTX 3060", "NATIV64_VKX_UPSCALER"), "dlss")
        rr = "NATIV64_VKX_DLSS_RR"
        dlss = {"NATIV64_VKX_UPSCALER": "dlss"}
        self.assertEqual(cp.auto_default("nvidia", "RTX 5070", rr, 12227, dlss), "on")
        self.assertIsNone(cp.auto_default("nvidia", "RTX 5060", rr, 8151, dlss))
        self.assertIsNone(cp.auto_default("nvidia", "RTX 5070", rr, 12227, {"NATIV64_VKX_UPSCALER": "xess"}))
        self.assertIsNone(cp.auto_default("nvidia", "RTX 4090", rr, 24564, dlss))
        self.assertTrue(cp.notes("nvidia", "RTX 4070")[0].startswith("RTX 30/40 support is alpha"))
        self.assertTrue(cp.notes("amd", "")[0].startswith("AMD: use Mesa RADV"))
        self.assertEqual(cp.notes("nvidia", "RTX 5090"), [])

    def test_offers_values_and_switches(self):
        self.assertEqual(cp.dlss_fg_modes("RTX 3060"), ("off",))
        self.assertEqual(cp.dlss_fg_modes("RTX 4070"), ("off", "2x"))
        self.assertEqual(cp.dlss_fg_modes("RTX 5070"), ("off", "2x", "3x", "4x", "5x", "6x"))
        self.assertEqual(cp.dlss_fg_modes("RTX 4000 Ada Generation"), ("off",))
        anr = [cp.offers(v, m, "NATIV64_VKX_MOTION_FG", "anr4")
               for v, m in (("amd", ""), ("nvidia", "RTX 3060"), ("nvidia", "RTX 5090"), ("nvidia", "RTX 2080"))]
        self.assertEqual(anr, [True, True, True, False])
        self.assertTrue(cp.offers("nvidia", "RTX 5090", "NATIV64_VKX_SHADERS", "/x"))
        self.assertFalse(cp.offers("nvidia", "RTX 4090", "NATIV64_VKX_SHADERS", "/x"))
        self.assertTrue(cp.offers("nvidia", "RTX 4090", "NATIV64_VKX_SHADERS", "off"))
        self.assertTrue(cp.offers("nvidia", "RTX 4090", "NATIV64_VKX_SHADERS"))  # the row itself
        self.assertFalse(cp.offers("amd", "", "NATIV64_VKX_UPSCALER", "dlss"))
        self.assertTrue(cp.offers("amd", "", "NATIV64_VKX_UPSCALER", "fsr4"))
        self.assertFalse(cp.offers("nvidia", "RTX 5090", "NATIV64_VKX_ANTI_LAG"))
        self.assertFalse(cp.offers("amd", "", "__GL_SHADER_DISK_CACHE_PATH"))
        self.assertEqual(cp.withheld("amd", "", "off"), cp.rule("nvidia-only-off").switches)
        self.assertIn("NATIV64_VKX_ANTI_LAG", cp.withheld("nvidia", "RTX 5090", "unset"))

    def test_why_names_the_rule_for_a_switch(self):
        self.assertTrue(cp.why("nvidia", "RTX 3060", "NATIV64_VKX_PROVEN_PATHS").startswith("Always on for GeForce RTX 30"))
        self.assertEqual(cp.why("nvidia", "RTX 5090", "NATIV64_VKX_PROVEN_PATHS"), "")


class OnePlace(unittest.TestCase):
    """No card model logic outside card_policy.py: decisions by series or Radeon generation go through it."""

    PATTERNS = (r"def geforce_series", r"def dlss_fg_modes", r"def radeon_series", r"RX 9\\d",
                r"RTX \(30\|40", r"in \(30, 40", r"\) == 50\b", r"RTX 30 and 40 series\.\"")

    def test_no_model_rules_outside_the_policy(self):
        for path in sorted(PACKAGE.glob("*.py")):
            if path.name == "card_policy.py":
                continue
            text = path.read_text(encoding="utf-8")
            for pattern in self.PATTERNS:
                self.assertIsNone(re.search(pattern, text), f"{path.name}: {pattern}")

    def test_the_runner_carries_the_same_file(self):
        rust = PACKAGE.parents[1] / "crates" / "nativ64-vkx" / "src" / "card_policy.rs"
        self.assertIn('include_str!("../../../launcher/nativ64_launcher/card_policy.txt")', rust.read_text())


if __name__ == "__main__":
    unittest.main()
