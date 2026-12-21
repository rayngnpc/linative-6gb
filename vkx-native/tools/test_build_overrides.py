#!/usr/bin/env python3
"""Tests of build_overrides.py that run no compiler: manifest parsing, description resolution, batched entries, the
output guard and the SPIR-V Position patch, over a synthetic pack made in a temporary folder.

  python3 -I tools/test_build_overrides.py"""

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("build_overrides", HERE / "build_overrides.py")
bo = importlib.util.module_from_spec(spec)
sys.modules["build_overrides"] = bo
spec.loader.exec_module(bo)

H = ["%016x" % (0x1000 + i) for i in range(12)]


class PackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pack = Path(self.tmp.name) / "pack"
        self.pack.mkdir()
        (self.pack / "shared.hlsli").write_text("// shared\n")

    def tearDown(self):
        self.tmp.cleanup()

    def family(self, name, manifest, files=()):
        d = self.pack / name
        d.mkdir()
        for f in files:
            (d / f).write_text("[numthreads(1,1,1)] void main() {}\n")
        (d / "manifest.toml").write_text(manifest)
        return d

    def parse(self, stock=None):
        return bo.parse_pack(self.pack, stock)

    def test_descriptions_come_from_file_inline_bundle_fallback_or_none(self):
        d = self.family("fam", f"""
descs_file = "stock_descs.json"
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
desc = "own.desc"
[[overrides]]
hash = "{H[1]}"
source = "a.hlsl"
desc_text = "key 1"
[[overrides]]
hash = "{H[2]}"
source = "a.hlsl"
[[overrides]]
hash = "{H[3]}"
source = "a.hlsl"
desc_key = "{H[9]}"
[[overrides]]
hash = "{H[4]}"
source = "a.hlsl"
shader_id = 77
""", ["a.hlsl"])
        (d / "own.desc").write_text("key own")
        (d / "stock_descs.json").write_text(json.dumps({"descs": {H[2]: "key b2", H[9]: "key b9", "77": "key id"}}))
        entries, errors = self.parse()
        self.assertEqual(errors, [])
        got = {e.hash: (e.desc_from, e.desc_text) for e in entries}
        self.assertEqual(got[H[0]], ("file", "key own"))
        self.assertEqual(got[H[1]], ("inline", "key 1"))
        self.assertEqual(got[H[2]], ("bundle", "key b2"))
        self.assertEqual(got[H[3]], ("bundle", "key b9"))
        self.assertEqual(got[H[4]], ("bundle", "key id"))

    def test_sidecar_fallback_and_none(self):
        d = self.family("fam", f"""
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
[[overrides]]
hash = "{H[1]}"
source = "sub/b.hlsl"
""", ["a.hlsl"])
        (d / "a.desc").write_text("key side")
        (d / "sub").mkdir()
        (d / "sub" / "b.hlsl").write_text("//\n")
        entries, errors = self.parse()
        got = {e.hash: (e.desc_from, e.desc_text) for e in entries}
        self.assertEqual(got[H[0]], ("fallback", "key side"))
        self.assertEqual(got[H[1]], ("none", None))

    def test_a_missing_desc_file_takes_the_stock_description_with_the_abi_line(self):
        self.family("fam", f"""
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
desc = "stock.desc"
[[overrides]]
hash = "{H[1]}"
source = "a.hlsl"
desc = "stock.desc"
""", ["a.hlsl"])
        stock = Path(self.tmp.name) / "stock"
        stock.mkdir()
        (stock / f"{H[0]}.desc").write_text("key 00020000 params 2\nsampler 0 1 2 3 4\n")
        entries, _ = self.parse(stock)
        got = {e.hash: e for e in entries}
        self.assertEqual(got[H[0]].desc_from, "stock")
        self.assertEqual(got[H[0]].desc_text, "key 00020000 params 2\nabi native-v1\nsampler 0 1 2 3 4\n")
        self.assertEqual((got[H[1]].desc_from, got[H[1]].problems), ("missing", ["missing desc stock.desc"]))
        entries, _ = self.parse(None)
        self.assertTrue(all(e.desc_from == "missing" for e in entries))

    def test_stage_profile_entry_defines_and_include_order(self):
        d = self.family("fam", f"""
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
stage = "ps"
entry = "psmain"
defines = ["A", "B=2"]
include_dirs = ["inc"]
[[overrides]]
hash = "{H[1]}"
source = "a.comp"
""", ["a.hlsl", "a.comp"])
        (d / "inc").mkdir()
        entries, errors = self.parse()
        self.assertEqual(errors, [])
        a, b = entries
        self.assertEqual((a.stage, a.base.profile, a.base.entry, a.base.defines), ("ps", "ps_6_6", "psmain", ("A", "B=2")))
        self.assertEqual(a.base.include_dirs, (d.resolve(), (d / "inc").resolve(), self.pack))
        self.assertEqual((b.stage, b.base.profile), ("cs", "cs_6_6"), "stage from the suffix")

    def test_batched_entries(self):
        self.family("fam", f"""
[batched_families.uber]
source = "uber.hlsl"
defines = ["U=1"]
desc_text = "key uber"
queue_counts_compact = true
queue_rows_off = 0x140
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
stage = "cs"
batched_family = "uber"
batched_variant = 3
[[overrides]]
hash = "{H[1]}"
source = "a.hlsl"
stage = "ms"
batched = true
defines = ["X"]
[[overrides]]
hash = "{H[2]}"
source = "a.hlsl"
stage = "cs"
batched_family = "uber"
queue_counts_compact = false
batched_flags = 3
""", ["a.hlsl", "uber.hlsl"])
        entries, errors = self.parse()
        self.assertEqual(errors, [])
        fam, mesh, plain = entries
        self.assertEqual(fam.batched.source.name, "uber.hlsl")
        self.assertEqual(fam.batched.defines, ("U=1", "BATCHED_COMPUTE_DISPATCH=1"))
        self.assertEqual(fam.batched_desc_text, "key uber")
        flags = 1 | ((0x140 >> 5) << 16)
        self.assertEqual(fam.batched_meta, f"{bo.fnv1a64('uber'):016x} 3 {flags}\n")
        self.assertEqual(mesh.batched.defines, ("X", "BATCHED_MESH_DRAW=1"))
        self.assertIsNone(mesh.batched_meta)
        self.assertEqual(plain.batched_meta, f"{bo.fnv1a64('uber'):016x} 0 2\n", "compact off clears bit 0")

    def test_a_missing_family_desc_is_the_stock_description_of_the_entry_naming_it(self):
        self.family("fam", f"""
[batched_families.u]
source = "a.hlsl"
desc = "7.stock.desc"
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
desc = "7.stock.desc"
stage = "cs"
batched_family = "u"
""", ["a.hlsl"])
        stock = Path(self.tmp.name) / "stock"
        stock.mkdir()
        (stock / f"{H[0]}.desc").write_text("key 5\n")
        (e,), errors = self.parse(stock)
        self.assertEqual((errors, e.problems), ([], []))
        self.assertEqual(e.batched_desc_text, "key 5\nabi native-v1\n")
        (e,), errors = self.parse(None)
        self.assertEqual(e.problems, ["missing desc 7.stock.desc", "missing batched family desc 7.stock.desc"])

    def test_malformed_families_are_reported_and_skipped(self):
        self.family("bad_defines", f"""
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
defines = ["1BAD"]
""", ["a.hlsl"])
        self.family("bad_hash", """
[[overrides]]
hash = "xyz"
source = "a.hlsl"
""", ["a.hlsl"])
        self.family("bad_batch", f"""
[[overrides]]
hash = "{H[1]}"
source = "a.hlsl"
stage = "vs"
batched = true
""", ["a.hlsl"])
        self.family("queue_without_family", f"""
[[overrides]]
hash = "{H[2]}"
source = "a.hlsl"
queue_rows_off = 64
""", ["a.hlsl"])
        self.family("good", f"""
[[overrides]]
hash = "{H[3]}"
source = "a.hlsl"
""", ["a.hlsl"])
        self.family("dup", f"""
[[overrides]]
hash = "{H[3]}"
source = "a.hlsl"
""", ["a.hlsl"])
        entries, errors = self.parse()
        self.assertEqual([e.hash for e in entries], [H[3]])
        self.assertEqual(len(errors), 5, errors)
        self.assertTrue(any("duplicate hash" in e for e in errors))

    def test_missing_source_is_a_problem_not_a_manifest_error(self):
        self.family("fam", f"""
[[overrides]]
hash = "{H[0]}"
source = "gone.hlsl"
""")
        entries, errors = self.parse()
        self.assertEqual(errors, [])
        self.assertEqual(entries[0].problems, ["missing source gone.hlsl"])

    def test_parse_only_runs_no_tool(self):
        self.family("fam", f"""
[[overrides]]
hash = "{H[0]}"
source = "a.hlsl"
""", ["a.hlsl"])
        self.assertEqual(bo.main([str(self.pack), "--parse-only", "--dxc", "/nonexistent/dxc"]), 0)

    def test_output_inside_a_git_tree_is_refused(self):
        repo = Path(self.tmp.name) / "repo"
        (repo / ".git").mkdir(parents=True)
        self.assertEqual(bo.inside_git_tree(repo / "out" / "x"), repo.resolve())
        self.assertIsNone(bo.inside_git_tree(Path(self.tmp.name) / "elsewhere"))
        with self.assertRaises(SystemExit):
            bo.main([str(self.pack), "--out", str(repo / "out"), "--dxc", "/nonexistent/dxc"])


class SpirvTest(unittest.TestCase):
    @staticmethod
    def module(*instructions):
        words = [0x07230203, 0x00010600, 0, 100, 0]
        for ins in instructions:
            words.extend(ins)
        words.extend([(5 << 16) | 54, 1, 2, 0, 3])  # OpFunction
        return struct.pack(f"<{len(words)}I", *words)

    def test_position_gets_invariant_once(self):
        spv = self.module([(4 << 16) | 71, 7, 11, 0])  # OpDecorate %7 BuiltIn Position
        out = bo.ensure_position_invariant(spv)
        words = struct.unpack(f"<{len(out) // 4}I", out)
        self.assertEqual(words[5:9], ((4 << 16) | 71, 7, 11, 0))
        self.assertEqual(words[9:12], (0x00030047, 7, 18))
        self.assertEqual(bo.ensure_position_invariant(out), out)

    def test_member_position_and_other_builtins(self):
        spv = self.module([(5 << 16) | 72, 9, 0, 11, 0], [(4 << 16) | 71, 8, 11, 15])
        words = struct.unpack(f"<{len(bo.ensure_position_invariant(spv)) // 4}I", bo.ensure_position_invariant(spv))
        self.assertIn(0x00040048, words)
        self.assertEqual(sum(1 for w in words if w == 0x00030047), 0, "BuiltIn 15 is not Position")

    def test_not_spirv_is_left_alone(self):
        self.assertEqual(bo.ensure_position_invariant(b"\0" * 24), b"\0" * 24)


class GroupingTest(unittest.TestCase):
    def test_error_kind_drops_paths_positions_and_names(self):
        a = bo.error_kind("compile", "/x/y/a.hlsl:12:5: error: use of undeclared identifier 'foo'")
        b = bo.error_kind("compile", "/z/b.hlsl:99:1: error: use of undeclared identifier 'bar'")
        self.assertEqual(a, b)
        self.assertEqual(a, "compile: error: use of undeclared identifier '_'")


if __name__ == "__main__":
    unittest.main()
