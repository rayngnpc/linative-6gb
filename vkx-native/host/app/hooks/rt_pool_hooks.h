#pragma once

// Named code patch hooks feeding host::gfx::rt_registry() (native/host/gfx/rt_registry.h).
//
// Eight hooks cover RAGE's RT-pool lifecycle, placed-alias shadow triples, and active render-pass IDs, and a ninth
// (vkx's own, rules/graphics.rt-pool-grow.toml) grows the pool where the commit would stop:
//   - graphics.rt-pool-register-texture   (grcRtPool_RegisterTexture epilogue)
//   - graphics.rt-pool-register-buffer    (grcRtPool_RegisterBuffer epilogue)
//   - graphics.rt-pool-commit-group       (grcRtPool_CommitGroup call site)
//   - graphics.rt-pool-create-resource    (grcRtPool_CreatePlacedResource call site)
//   - graphics.rt-pool-set-alias-list     (grcResource_SetRtPoolAliases entry)
//   - graphics.rt-pool-decommit           (gfxRtPools_DecommitAll entry)
//   - graphics.render-pass-id             (gfxContext_SetRenderPassId entry)
//   - graphics.rt-pool-placed-alias-scope (sub_1414a6140 non-pooled branch around sub_1414a61f0)
//   - graphics.rt-pool-grow              (grcRtPool_CommitGroup capacity check 0x142473e74, before its int3)

#include "patch_site.h"

#include <cstdint>
#include <string>

namespace host::app {

void* rt_pool_register_texture_entry() noexcept;
void* rt_pool_register_buffer_entry() noexcept;
void* rt_pool_commit_group_entry() noexcept;
void* rt_pool_create_resource_entry() noexcept;
void* rt_pool_set_alias_list_entry() noexcept;
void* rt_pool_decommit_entry() noexcept;
void* rt_pool_render_pass_id_entry() noexcept;
void* rt_pool_placed_alias_scope_entry() noexcept;
void* rt_pool_grow_entry() noexcept;

bool rt_pool_on_register_texture_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_register_buffer_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_commit_group_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_create_resource_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_set_alias_list_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_decommit_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_render_pass_id_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_placed_alias_scope_applied(const PatchSite& p, std::string& err);
bool rt_pool_on_grow_applied(const PatchSite& p, std::string& err);

// Optional lightweight callback invoked right when gfxContext_SetRenderPassId enters pass 0x3f
// (0x1415b4b71, immediately before gfxSr_PrepareOpaque 0x1415b4b76 and CIndirectDiffuseLighting_PrepareFrame
// 0x1415b4b7b upload the opaque SR and GI denoiser constants).
using RtPoolPass3fObserverFn = void (*)() noexcept;
void rt_pool_set_pass3f_observer(RtPoolPass3fObserverFn fn) noexcept;

// Tests: configure stub targets/resumes without loading the executable.
struct RtPoolHooksTestBindings {
    uint64_t commit_group_fn = 0;
    uint64_t commit_group_resume = 0;
    uint64_t pool_bases_global = 0;
    uint64_t pool_sizes_global = 0;
    uint64_t create_resource_fn = 0;
    uint64_t create_resource_resume = 0;
    uint64_t set_alias_list_resume = 0;
    uint64_t decommit_count_ptr = 0;
    uint64_t decommit_resume = 0;
    uint64_t render_pass_flush_fn = 0;
    uint64_t render_pass_resume = 0;
    uint64_t placed_alias_fn = 0;
    uint64_t placed_alias_resume = 0;
    uint64_t grow_held = 0; // address of the game's reserved-page count
    uint64_t grow_trap = 0; // the check's int3
    uint64_t grow_fits = 0; // the instruction after it
};
void rt_pool_hooks_bind_for_test(const RtPoolHooksTestBindings& b) noexcept;
// graphics.rt-pool-grow's decision for a group of `asked_bytes`: where the stub goes back to (fits or trap), 0 unbound.
uint64_t rt_pool_grow_resume_for_test(uint64_t asked_bytes) noexcept;
uint32_t rt_pool_read_owner_pass_id_for_test(const void* guest_ctx, uint32_t list_type) noexcept;

} // namespace host::app
