#!/usr/bin/env python3
"""Copies the shared port's graphics part 2 handlers into host/app/hooks.

  port_handler_sources.py THEIR_APP_SRC_DIR OUT_DIR

Their code, unchanged, except player_hooks:
  - player_hooks_run_selftest (their --test-view-storage self-test) is left out: it drives their PE loader and mod
    session over synthetic images (vkx has neither); its declaration goes with it.
  - view.h and view_internal.h are no longer included; patch_site.h gives PatchSite (view.h brought it).
And video_events / dlss_seam each gain a per-import form of their DLL hook install (appended, see VIDEO_WRAP and
FFX_WRAP): nativ64 binds the title's imports one at a time.
Their tooling never runs; this only reads their source text."""

import sys
from pathlib import Path

FILES = [
    "player_hooks.cpp", "player_hooks.h", "player_hooks_stubs.S", "fence_wait_stubs.S",
    "rt_local_shadows_resolve.cpp", "rt_local_shadows_resolve_stub.S",  # its .h: host/app (phase 4, translator)
    "video_events.cpp", "video_events.h", "video_events_stubs.S",
    "bvh_announce.cpp", "bvh_announce.h", "bvh_capture.cpp", "bvh_capture.h",
    "dlss_seam.cpp", "dlss_seam.h",
    "ultrawide_layout.cpp", "ultrawide_layout.h", "ultrawide_layout_stubs.S",
    "preset_overrides.cpp", "preset_overrides.h", "preset_overrides_stub.S",
]


def edit_player_hooks_cpp(text: str) -> str:
    # view.h/view_internal.h brought PatchSite and runlog's loud_stop; vkx's own headers give them.
    for inc, by in (('#include "view.h"\n', '#include "patch_site.h"\n'), ('#include "view_internal.h"\n', "")):
        assert inc in text, inc
        text = text.replace(inc, by)
    start = text.index("int player_hooks_run_selftest(const std::filesystem::path& scratch_dir) noexcept {")
    end = text.rindex("} // namespace host::app")
    return text[:start] + text[end:]


def edit_player_hooks_h(text: str) -> str:
    decl = ("// Offline CPU selftest for player_hooks DLSS/PostFX seam edge cases (invoked from --test-view-storage).\n"
            "int player_hooks_run_selftest(const std::filesystem::path& scratch_dir = {}) noexcept;\n")
    assert decl in text
    return text.replace(decl, "")


# Their install_video_events / install_dlss_ffx_hooks take the DLL's exports from their PE loader and bind wrappers
# in their import registry, all at once. Under nativ64 the title's imports are bound by nativ64's loader, one at a
# time: these appended functions do the same per import (take the export, return the wrapper to bind instead).
VIDEO_WRAP = """
// vkx (tools/port_handler_sources.py): install_video_events one import at a time, for a host that binds the title's
// imports itself. Takes Bink2Scarlett.dll's export `name`; returns the wrapper to bind in its place, or nullptr (bind
// the export as is).
void* video_events_wrap_import(const char* name, void* real) noexcept {
    const std::string_view n = name ? name : "";
    if (!real)
        return nullptr;
    if (n == "BinkRegisterFrameBuffers")
        return g_real_register = reinterpret_cast<FnRegister>(real), reinterpret_cast<void*>(&wrap_register);
    if (n == "BinkDoFrame")
        return g_real_do_frame = reinterpret_cast<FnDoFrame>(real), reinterpret_cast<void*>(&wrap_do_frame);
    if (n == "BinkDoFrameAsyncMulti")
        return g_real_async_multi = reinterpret_cast<FnAsyncMulti>(real), reinterpret_cast<void*>(&wrap_async_multi);
    if (n == "BinkDoFrameAsyncWait")
        return g_real_async_wait = reinterpret_cast<FnAsyncWait>(real), reinterpret_cast<void*>(&wrap_async_wait);
    if (n == "BinkNextFrame")
        return g_real_next_frame = reinterpret_cast<FnNextFrame>(real), reinterpret_cast<void*>(&wrap_next_frame);
    if (n == "BinkGoto")
        return g_real_goto = reinterpret_cast<FnGoto>(real), reinterpret_cast<void*>(&wrap_goto);
    if (n == "BinkClose")
        return g_real_close = reinterpret_cast<FnClose>(real), reinterpret_cast<void*>(&wrap_close);
    return nullptr;
}
// The exports install_video_events requires (it wraps nothing without them).
bool video_events_wrapped_complete() noexcept {
    return g_real_register && g_real_do_frame && g_real_async_wait && g_real_goto && g_real_close;
}
"""

FFX_WRAP = """
// vkx (tools/port_handler_sources.py): install_dlss_ffx_hooks one import at a time, for a host that binds the title's
// imports itself. Takes amd_fidelityfx_loader_xbox.dll's export `name`; returns the wrapper to bind in its place, or
// nullptr.
void* dlss_ffx_wrap_import(const char* name, void* real) noexcept {
    const std::string_view n = name ? name : "";
    if (!real)
        return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (n == "ffxCreateContext")
        return g_hooks.real_create = reinterpret_cast<DlssSeamHooks::FnFfxCreate>(real),
               reinterpret_cast<void*>(&dlss_ffx_create_context);
    if (n == "ffxQuery")
        return g_hooks.real_query = reinterpret_cast<DlssSeamHooks::FnFfxQuery>(real),
               reinterpret_cast<void*>(&dlss_ffx_query);
    if (n == "ffxDispatch")
        return g_hooks.real_dispatch = reinterpret_cast<DlssSeamHooks::FnFfxDispatch>(real),
               reinterpret_cast<void*>(&dlss_ffx_dispatch);
    if (n == "ffxDestroyContext")
        return g_hooks.real_destroy = reinterpret_cast<DlssSeamHooks::FnFfxDestroy>(real),
               reinterpret_cast<void*>(&dlss_ffx_destroy_context);
    return nullptr;
}
// The four exports install_dlss_ffx_hooks requires.
bool dlss_ffx_wrapped_complete() noexcept {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_hooks.real_create && g_hooks.real_query && g_hooks.real_dispatch && g_hooks.real_destroy;
}
"""


def append_before_namespace_end(addition: str):
    def edit(text: str) -> str:
        end = text.rindex("} // namespace host::app")
        return text[:end] + addition.lstrip("\n") + "\n" + text[end:]
    return edit


def append_decls(decls: str):
    def edit(text: str) -> str:
        end = text.rindex("} // namespace host::app")
        return text[:end] + decls + "\n" + text[end:]
    return edit


EDITS = {
    "player_hooks.cpp": edit_player_hooks_cpp,
    "player_hooks.h": edit_player_hooks_h,
    "video_events.cpp": append_before_namespace_end(VIDEO_WRAP),
    "video_events.h": append_decls("// vkx: install_video_events per import (video_events.cpp).\n"
                                   "void* video_events_wrap_import(const char* name, void* real) noexcept;\n"
                                   "bool video_events_wrapped_complete() noexcept;\n"),
    "dlss_seam.cpp": append_before_namespace_end(FFX_WRAP),
    "dlss_seam.h": append_decls("// vkx: install_dlss_ffx_hooks per import (dlss_seam.cpp).\n"
                                "void* dlss_ffx_wrap_import(const char* name, void* real) noexcept;\n"
                                "bool dlss_ffx_wrapped_complete() noexcept;\n"),
}


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    for name in FILES:
        text = (src / name).read_text()
        if name in EDITS:
            text = EDITS[name](text)
            print(f"{name}: ported")
        else:
            print(f"{name}: copied")
        (out / name).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
