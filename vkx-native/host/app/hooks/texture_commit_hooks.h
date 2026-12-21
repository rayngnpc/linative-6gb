#pragma once
// Host observation adapters (Phase 1) for non-streamed RAGE texture commit & release hooks
// (host/gfx/textures/texture_commit_tracker.h):
//   H1: graphics.texture_place_commit   (grcTexture_PlaceFromResource, 0x14032514e)
//   H2: graphics.texture_create_commit  (grcTexture_Create, 0x14034c001)
//   H4: graphics.texture_release_commit (grcTexture_ReleaseBacking, 0x144fb0479)
//
// Observe-only in Phase 1: preserves all registers/flags and changes no rendering or upload behavior.

#include "patch_site.h"

#include <cstdint>
#include <string>

namespace host::app {

void* texture_place_commit_entry();
void* texture_create_commit_entry();
void* texture_release_commit_entry();

bool texture_place_commit_on_applied(const PatchSite& p, std::string& err);
bool texture_create_commit_on_applied(const PatchSite& p, std::string& err);
bool texture_release_commit_on_applied(const PatchSite& p, std::string& err);

// Direct binder for synthetic guest unit tests (tests/test_texture_commit_hooks.cpp).
struct TextureCommitHooksTestBindings {
    uint64_t place_resume = 0;
    uint64_t place_view_fn = 0;
    uint64_t create_resume = 0;
    uint64_t create_fail = 0;
    uint64_t create_no_srv = 0;
    uint64_t release_resume = 0;
};
void texture_commit_hooks_bind_for_test(const TextureCommitHooksTestBindings& b) noexcept;

} // namespace host::app
