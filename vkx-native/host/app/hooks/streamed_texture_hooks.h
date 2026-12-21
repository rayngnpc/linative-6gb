#pragma once
// Host observation adapters for RAGE's streamed texture lifecycle (host/gfx/textures/texture_registry.h).
// Fed by the 10 named code patches `stream.tex_*` (native/mods/patches/stream.tex_*.toml), bound via
// view.cpp's kPatchFunctions / kHostPatchRules. Observe-only: changes no rendering or memory behaviour.

#include "patch_site.h"

#include <cstdint>
#include <string>

namespace host::app {

// Patch entry points registered in view.cpp's kPatchFunctions.
void* streamed_tex_create_entry();
void* streamed_tex_commit_cap_entry();
void* streamed_tex_update_residency_entry();
void* streamed_tex_read_into_entry();
void* streamed_tex_request_entry();
void* streamed_tex_publish_entry();
void* streamed_tex_evict_entry();
void* streamed_tex_retire_entry();
void* streamed_tex_detach_entry();
void* streamed_tex_load_pool_entry();

// On-applied binders registered in view.cpp's kPatchFunctions.
bool streamed_tex_on_create_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_commit_cap_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_update_residency_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_read_into_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_request_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_publish_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_evict_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_retire_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_detach_applied(const PatchSite& p, std::string& err);
bool streamed_tex_on_load_pool_applied(const PatchSite& p, std::string& err);

// Shutdown audit: cross-checks TextureRegistry's live entries against RAGE's live `g_texStreamMipSlots`
// array (bound by stream.tex_request / stream.tex_evict / stream.tex_retire) to detect any texture that
// RAGE destroyed without an observed destroy hook (non-blocking: returns false if the registry mutex is
// held at stop, so crash/stop reporting never deadlocks).
bool streamed_texture_hooks_audit_shutdown();

// Direct binder for synthetic guest unit tests (test_streamed_texture_hooks.cpp).
struct StreamedTextureHooksTestBindings {
    uint64_t create_resume = 0;
    uint64_t commit_cap_resume = 0;
    uint64_t update_residency_resume = 0;
    uint64_t read_into_resume = 0;
    uint64_t request_resume = 0;
    uint64_t publish_resume = 0;
    uint64_t evict_resume = 0;
    uint64_t retire_resume = 0;
    uint64_t detach_resume = 0;
    uint64_t load_pool_resume = 0;
    const uint64_t* slots_ptr = nullptr;
    const uint8_t* records_base = nullptr;
};
void streamed_texture_hooks_bind_for_test(const StreamedTextureHooksTestBindings& b) noexcept;

} // namespace host::app
