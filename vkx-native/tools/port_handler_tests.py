#!/usr/bin/env python3
"""Ports the shared port's handler tests for the hook groups vkx places (tests/handlers/).

  port_handler_tests.py THEIR_APP_DIR OUT_DIR

Copies their test sources unchanged except for these edits, each listed in the header the script writes into every
file it changes:
  - Their rule reader (mods/core/code_patch.h, a TOML reader over their patch files) is replaced by a lookup in vkx's
    rules.inc (tests/handlers/vkx_rules.h): a check that a rule "reads" becomes a check that vkx carries it.
  - Every block that binds rules against title.exe (their tests take the exe as an optional argument and
    report FAIL without it) is replaced by a SKIP line naming it: those bindings are vkx_check's (nativ64-loader),
    against our exe, through vkx's own binder.
  - The graphics suites' functions that read their rule files and bind them against the exe (test_patch*) get a body
    that prints a SKIP line.
  - Lookups of rules outside vkx's groups (stream, memory, graphics), which their suite used to check that the whole
    rule pack reads, are left out of the `toml_ok` expressions.
Their tooling never runs; this only reads their source text."""

import re
import sys
from pathlib import Path

FILES = [
    "test_game_events.cpp",
    "test_game_events_internal.h",
    "test_game_events_sink_and_arena.cpp",
    "test_game_events_descriptors.cpp",
    "test_game_events_checking.cpp",
    "test_game_events_slot2_demand.cpp",
    "test_streamed_texture_hooks.cpp",
    "test_abi_canary.cpp",
    "test_abi_canary_trampoline.S",
    # graphics, part 1
    "test_rt_pool_hooks.cpp",
    "test_texture_readback_hooks.cpp",
    "test_texture_commit_hooks.cpp",
    "test_range_e_publish_gpu_flag.cpp",
    "test_vehicle_glass_vb_publish.cpp",
    "test_boot_pipeline_drain.cpp",
    "test_sr_spatial_filter_fullres.cpp",
    # graphics, part 2
    "test_rt_local_shadows_resolve.cpp",
    "test_ultrawide_layout.cpp",
    "test_video_events.cpp",
]

# (file, a line inside the comment that opens the block, the SKIP name, why). The block is the `{ ... }` that follows.
DROPS = [
    ("test_game_events.cpp", "// ---- 1. Build-pack TOMLs read cleanly and bind uniquely",
     "event_patches_read_and_bind_uniquely_on_game_image", "binds against the title's exe (vkx_check does)"),
    ("test_game_events_sink_and_arena.cpp", "// ---- 8. S02: placed_chunks caller policy",
     "placed_chunks_caller_policy_on_game_text", "runs on a copy of the title's .text"),
    ("test_game_events_slot2_demand.cpp", "// Binding: the 5 vtable replacement patches bind with zero targets",
     "slot2_demand_patches_bind_with_their_targets_on_game_image", "binds against the title's exe (vkx_check does)"),
    ("test_streamed_texture_hooks.cpp", "// ---------------------------------------------------------------- 1. Real-exe",
     "all_10_stream_tex_patches_bind_uniquely_on_game_exe", "binds against the title's exe (vkx_check does)"),
]

HEADER = """// Ported from the shared port's host/app/tests/{name} by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
"""


def block_end(text: str, open_at: int) -> int:
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise SystemExit("unbalanced block")


def drop(text: str, marker: str, name: str, why: str) -> str:
    at = text.index(marker)
    line_start = text.rindex("\n", 0, at) + 1
    indent = text[line_start:at]
    # The comment may run over several lines; the block opens at the first line that is `{indent}{`.
    m = re.compile(r"^" + re.escape(indent) + r"\{\s*$", re.M).search(text, at)
    end = block_end(text, m.start() + len(indent))
    return text[:line_start] + f'{indent}vkx_test::skipped("{name}", "{why}");' + text[end:]


# Their per-block rule readers: a lambda that opens patch_dir/<rule>.toml and parses it.
READER = re.compile(
    r"(auto read_patch_ok = \[&\]\(const char\* (\w+)\) -> bool )\{.*?\n(\s*)\};", re.S)
# Their checking suite's bind-and-check lambdas: with no exe they only parse; here they only look the rule up.
BINDER = re.compile(r"(auto (check_patch_bind|check_cbv_patch_bind) = \[&\]\(const char\* name,[^)]*\) -> bool )\{.*?\n"
                    r"(\s*)\};", re.S)


# A top-level function of theirs that reads rule files and binds them against the exe (graphics suites).
PARSE_AND_BIND = re.compile(r"^void (test_patch\w*)\([^)]*\) \{", re.M)
BIND_FUNCTIONS: list[str] = []


def port(name: str, text: str) -> str:
    changed = False
    for f, marker, skip, why in DROPS:
        if f == name:
            text = drop(text, marker, skip, why)
            changed = True
    n0 = text
    text = READER.sub(lambda m: f"{m.group(1)}{{\n{m.group(3)}    return vkx_test::rule_known({m.group(2)});\n"
                      f"{m.group(3)}}};", text)
    text = BINDER.sub(lambda m: f"{m.group(1)}{{\n{m.group(3)}    return vkx_test::rule_known(name);\n"
                      f"{m.group(3)}}};", text)
    # Their whole-pack reads: keep the lookups of vkx's groups only.
    text = re.sub(r'read_patch_ok\("(?!stream\.|memory\.|graphics\.)[^"]*"\)\s*&&\s*', "", text)
    text = re.sub(r'\s*&&\s*read_patch_ok\("(?!stream\.|memory\.|graphics\.)[^"]*"\)', "", text)
    # Their exe argument: the bind blocks that used it are gone or only look rules up.
    text = re.sub(r"\n\s*std::vector<uint8_t> exe_bytes;\n\s*const bool have_exe = [^\n]*\n", "\n", text)
    changed |= text != n0
    if name == "test_game_events_internal.h":
        text = text.replace('#include "mods/core/code_patch.h"', '#include "vkx_rules.h"')
        changed = True
    if '#include "mods/core/code_patch.h"' in text and name != "test_game_events_internal.h":
        text = text.replace('#include "mods/core/code_patch.h"', '#include "vkx_rules.h"')
        changed = True
    # The graphics suites keep their rule-file reading and exe binding in one function each: its body becomes a SKIP.
    for m in reversed(list(PARSE_AND_BIND.finditer(text))):
        open_at = text.index("{", m.end() - 1)
        end = block_end(text, open_at)
        if "mods::" not in text[open_at:end]:
            continue
        fn = m.group(1)
        text = (text[:open_at] + "{\n" + f'    vkx_test::skipped("{name[:-4]}: {fn}", '
                f'"reads their rule files and binds against the title\'s exe (vkx_check does)");\n'
                + "}" + text[end:])
        BIND_FUNCTIONS.append(f"{name}: {fn}")
        changed = True
    if changed and not name.endswith(".S"):
        text = HEADER.format(name=name) + text
    return text


def main() -> int:
    src, out = Path(sys.argv[1]) / "tests", Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (src / name).read_text()
        ported = port(name, text)
        if "mods::" in ported:
            left = sorted(set(re.findall(r"mods::\w+", ported)))
            raise SystemExit(f"{name}: their rule reader is still used: {left}")
        (out / name).write_text(ported)
        print(f"{name}: {'ported' if ported != text else 'copied'}")
    # Their test helpers (host/test_support), unchanged.
    (out / "test_support").mkdir(exist_ok=True)
    for h in ("check.h", "insn_count.h"):
        text = (src.parent.parent / "test_support" / h).read_text()
        # Their tree's relative path to host/os; vkx compiles with host/ on the include path.
        text = text.replace('#include "../os/insn_counter.h"', '#include "os/insn_counter.h"')
        (out / "test_support" / h).write_text(text)
        print(f"test_support/{h}: copied")
    for f in BIND_FUNCTIONS:
        print(f"skipped (rule files and exe binding): {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
