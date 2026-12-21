#include "rt_pool_hooks.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "gfx/rt_registry.h"
#include "guest_grc_layout.h"
#include "dlss_seam.h"
#include "guest_hook.h"
#include "runlog.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {
void rt_pool_register_texture_stub();
void rt_pool_register_buffer_stub();
void rt_pool_commit_group_stub();
void rt_pool_create_resource_stub();
void rt_pool_set_alias_list_stub();
void rt_pool_decommit_stub();
void rt_pool_render_pass_id_stub();
void rt_pool_placed_alias_scope_stub();
void rt_pool_grow_stub();

uint64_t rt_pool_commit_group_fn = 0;
uint64_t rt_pool_commit_group_resume = 0;
uint64_t rt_pool_create_resource_fn = 0;
uint64_t rt_pool_create_resource_resume = 0;
uint64_t rt_pool_set_alias_list_resume = 0;
uint64_t rt_pool_decommit_count_ptr = 0;
uint64_t rt_pool_decommit_resume = 0;
uint64_t rt_pool_render_pass_flush_fn = 0;
uint64_t rt_pool_render_pass_resume = 0;
uint64_t rt_pool_placed_alias_fn = 0;
uint64_t rt_pool_placed_alias_resume = 0;
}

namespace host::app {

uint64_t rt_pool_grow_decide(uint64_t asked_bytes) noexcept;

namespace {

using guest_grc::read_unaligned;
using guest_grc::safe_read_field;

std::atomic<uint64_t> g_pool_bases_global{0};
std::atomic<uint64_t> g_pool_sizes_global{0};
// graphics.rt-pool-grow's bound addresses: the game's reserved-page count, the check's int3 and the instruction after.
std::atomic<uint64_t> g_grow_held{0};
std::atomic<uint64_t> g_grow_trap{0};
std::atomic<uint64_t> g_grow_fits{0};
std::atomic<uint32_t> g_grow_lines{0};

// Walks grcTexture/grcBuffer extra_data (+0x30) tagged chain (low 3 bits = tag, upper bits = next pointer).
// Extracts tag 0 (optional C-string name), tag 2 (RT-pool lifetime/pool/node info), and tag 5 (metadata key hash).
void parse_extra_data(uint64_t extra_ptr, host::gfx::RtGuestObjectInfo& out) noexcept {
    uint64_t ptr = extra_ptr;
    for (int hop = 0; ptr != 0 && hop < 16; ++hop) {
        if ((ptr & 7u) != 0)
            break; // corrupt pointer
        uint64_t link = 0;
        if (!safe_read_field(ptr, link))
            break;
        const uint32_t tag = static_cast<uint32_t>(link & 7u);
        if (tag == 0 && out.name.empty()) {
            char name_buf[128]{};
            // Read up to 128 bytes safely; fall back to smaller chunks near page ends if needed.
            size_t got = 0;
            if (safe_read_bytes(ptr + 8, name_buf, sizeof(name_buf))) {
                got = sizeof(name_buf);
            } else {
                while (got < sizeof(name_buf) && safe_read_bytes(ptr + 8 + got, name_buf + got, 1)) {
                    if (name_buf[got] == '\0')
                        break;
                    ++got;
                }
            }
            size_t len = 0;
            while (len < got && name_buf[len] != '\0')
                ++len;
            if (len > 0 && len < sizeof(name_buf))
                out.name.assign(name_buf, len);
        } else if (tag == 2) {
            uint8_t node[0x14]{};
            if (safe_read_bytes(ptr, node, sizeof(node))) {
                const uint32_t first = read_unaligned<uint32_t>(node, 0x08);
                const uint32_t last = read_unaligned<uint32_t>(node, 0x0c);
                const uint8_t pool_idx = read_unaligned<uint8_t>(node, 0x11);
                const uint16_t node_idx = read_unaligned<uint16_t>(node, 0x12);
                if (pool_idx != 0xffu) {
                    out.pool_kind = host::gfx::RtPoolKind::RtPool;
                    out.pool_index = pool_idx;
                    out.node_index = node_idx;
                    out.first_phase = first;
                    out.last_phase = last;
                    out.has_lifetime = true;
                }
            }
        } else if (tag == 5 && out.metadata_key == 0) {
            uint64_t key = 0;
            if (safe_read_field(ptr + 0x08, key))
                out.metadata_key = key;
        }
        ptr = link & ~7ull;
    }
}

host::gfx::RtGuestObjectInfo read_guest_object(uint64_t guest_obj, bool expect_rt_pool) noexcept {
    host::gfx::RtGuestObjectInfo info{};
    if (!guest_obj)
        return info;
    info.guest_obj = guest_obj;
    info.pool_kind = expect_rt_pool ? host::gfx::RtPoolKind::RtPool : host::gfx::RtPoolKind::PlacedAlias;

    // Read the common 0x40-byte grcBuffer/grcTexture prefix in one safe syscall; extend to 0x50 for textures.
    uint8_t raw[guest_grc::kTextureHeaderSize]{};
    if (!safe_read_bytes(guest_obj, raw, guest_grc::kBufferHeaderSize))
        return info;
    info.bind_flags = read_unaligned<uint16_t>(raw, guest_grc::kBindFlagsOff);
    info.resource_flags = read_unaligned<uint16_t>(raw, guest_grc::kResourceFlagsOff);
    info.guest_va = read_unaligned<uint64_t>(raw, guest_grc::kMemoryOff);
    info.d3d_resource = reinterpret_cast<void*>(read_unaligned<uint64_t>(raw, guest_grc::kD3dResourceOff));

    if ((info.resource_flags & guest_grc::kResourceKindMask) == guest_grc::kResourceKindTexture) {
        info.res_kind = host::gfx::RtResourceKind::Texture;
        if (safe_read_bytes(guest_obj + guest_grc::kTexDescOff, raw + guest_grc::kTexDescOff,
                            guest_grc::kTextureHeaderSize - guest_grc::kTexDescOff)) {
            info.width = read_unaligned<uint16_t>(raw, guest_grc::kTexDescOff + 0x00);
            info.height = read_unaligned<uint16_t>(raw, guest_grc::kTexDescOff + 0x02);
            info.depth_or_array = read_unaligned<uint16_t>(raw, guest_grc::kTexDescOff + 0x04);
            info.dimension = read_unaligned<uint8_t>(raw, guest_grc::kTexDescOff + 0x06);
            info.dxgi_format = read_unaligned<uint8_t>(raw, guest_grc::kTexDescOff + 0x07);
            const uint8_t sample_mode = read_unaligned<uint8_t>(raw, guest_grc::kTexDescOff + 0x09);
            info.samples = sample_mode < 5 ? (1u << sample_mode) : 1u;
            info.mips = read_unaligned<uint8_t>(raw, guest_grc::kTexDescOff + 0x0a);
            info.usage_flags = read_unaligned<uint16_t>(raw, guest_grc::kTexUsageFlagsOff);
        }
    } else {
        info.res_kind = host::gfx::RtResourceKind::Buffer;
        info.element_count = read_unaligned<uint32_t>(raw, guest_grc::kElementCountOff);
        info.element_stride =
            read_unaligned<uint16_t>(raw, guest_grc::kElementStrideOff) & guest_grc::kElementStrideMask;
    }

    parse_extra_data(read_unaligned<uint64_t>(raw, guest_grc::kExtraDataOff), info);
    return info;
}

// Reads the active gfxRenderPassId from the guest context registered via ID3D12CommandAllocator::SetAllocatorCallbackX
// (0x1401884fe for gfxContext, 0x142474b5e for gfxComputeContext). On compute lists (type 2), prefer the paired direct
// gfxContext (+0x12188) whose +0x08 IS reset to 0xffffffff on every job start (sub_144e8a640), preventing stale
// previous-job pass IDs on gfxComputeContext before the new job calls gfxContext_SetRenderPassId.
uint32_t rt_pool_read_owner_pass_id(const void* guest_ctx, uint32_t list_type) noexcept {
    if (!guest_ctx || (reinterpret_cast<uintptr_t>(guest_ctx) & 7u) != 0)
        return UINT32_MAX;
    const auto* raw = static_cast<const uint8_t*>(guest_ctx);
    if (list_type == 2u) { // D3D12_COMMAND_LIST_TYPE_COMPUTE -> gfxComputeContext*
        const uint64_t paired = read_unaligned<uint64_t>(raw, guest_grc::kGfxComputeCtxPairedGfxOff);
        if (paired && (paired & 7u) == 0)
            return read_unaligned<uint32_t>(reinterpret_cast<const uint8_t*>(paired),
                                            guest_grc::kGfxCtxRenderPassIdOff);
        return read_unaligned<uint32_t>(raw, guest_grc::kGfxCtxRenderPassIdOff);
    }
    if (list_type == 0u) // D3D12_COMMAND_LIST_TYPE_DIRECT -> gfxContext*
        return read_unaligned<uint32_t>(raw, guest_grc::kGfxCtxRenderPassIdOff);
    return UINT32_MAX;
}

std::atomic<host::app::RtPoolPass3fObserverFn> g_pass3f_observer{nullptr};

} // namespace

extern "C" {

__attribute__((ms_abi)) void rt_pool_on_register_texture(uint64_t grc_tex) noexcept {
    if (!grc_tex)
        return;
    host::gfx::RtGuestObjectInfo info = read_guest_object(grc_tex, /*expect_rt_pool=*/true);
    info.res_kind = host::gfx::RtResourceKind::Texture;
    host::gfx::rt_registry().on_register_object(info);
}

__attribute__((ms_abi)) void rt_pool_on_register_buffer(uint64_t grc_buf) noexcept {
    if (!grc_buf)
        return;
    host::gfx::RtGuestObjectInfo info = read_guest_object(grc_buf, /*expect_rt_pool=*/true);
    info.res_kind = host::gfx::RtResourceKind::Buffer;
    host::gfx::rt_registry().on_register_object(info);
}

__attribute__((ms_abi)) void rt_pool_on_commit_begin(uint32_t pool_index, uint64_t /*records*/,
                                                     uint64_t record_count) noexcept {
    host::gfx::rt_registry().on_commit_begin(pool_index, record_count);
}

__attribute__((ms_abi)) void rt_pool_on_commit_end(uint32_t pool_index, uint64_t records_addr, uint64_t record_count,
                                                   uint64_t console_peak_bytes) noexcept {
    uint64_t pool_base = 0;
    uint64_t pool_size = 0;
    const uint64_t bases_slot = g_pool_bases_global.load(std::memory_order_acquire);
    const uint64_t sizes_slot = g_pool_sizes_global.load(std::memory_order_acquire);
    uint64_t bases_arr = 0;
    if (safe_read_field(bases_slot, bases_arr) && bases_arr)
        safe_read_field(bases_arr + uint64_t(pool_index) * sizeof(uint64_t), pool_base);
    uint64_t sizes_arr = 0;
    if (safe_read_field(sizes_slot, sizes_arr) && sizes_arr)
        safe_read_field(sizes_arr + uint64_t(pool_index) * sizeof(uint64_t), pool_size);

    constexpr uint64_t kMaxCommitRecords = 65536;
    std::vector<host::gfx::RtCommitRecord> recs;
    bool truncated = false;
    if (record_count > 0) {
        if (!records_addr || record_count > kMaxCommitRecords) {
            truncated = true;
        } else {
            recs.reserve(static_cast<size_t>(record_count));
            for (uint64_t i = 0; i < record_count; ++i) {
                uint8_t entry[0x18]{};
                if (!safe_read_bytes(records_addr + i * 0x18, entry, sizeof(entry))) {
                    truncated = true;
                    break;
                }
                const uint64_t node_plus_10 = read_unaligned<uint64_t>(entry, 0x00);
                const uint32_t aligned_size = read_unaligned<uint32_t>(entry, 0x08);
                const uint64_t guest_va = read_unaligned<uint64_t>(entry, 0x10);
                uint64_t guest_obj = 0;
                if (node_plus_10 && !safe_read_field(node_plus_10, guest_obj))
                    truncated = true;
                recs.push_back({guest_obj, aligned_size, guest_va});
            }
        }
    }
    if (truncated) {
        DIAG(gpu_rt_registry_mismatch,
             "kind=commit_records_truncated pool=%u expected=%llu read=%zu records_addr=0x%llx", pool_index,
             static_cast<unsigned long long>(record_count), recs.size(), static_cast<unsigned long long>(records_addr));
    }

    host::gfx::rt_registry().on_commit_end(pool_index, pool_base, pool_size, console_peak_bytes, recs.data(),
                                           recs.size());
}

__attribute__((ms_abi)) void rt_pool_on_create_begin(uint64_t guest_obj, uint64_t expected_va) noexcept {
    host::gfx::rt_registry().on_create_begin(guest_obj, expected_va);
}

__attribute__((ms_abi)) void rt_pool_on_create_end(uint64_t guest_obj) noexcept {
    void* d3d_res = nullptr;
    uint64_t raw_res = 0;
    if (guest_obj && safe_read_field(guest_obj + guest_grc::kD3dResourceOff, raw_res))
        d3d_res = reinterpret_cast<void*>(raw_res);
    host::gfx::rt_registry().on_create_end(guest_obj, d3d_res);
}

__attribute__((ms_abi)) void rt_pool_on_set_alias_list(uint64_t guest_obj, uint32_t count,
                                                       uint64_t aliases_addr) noexcept {
    if (!guest_obj)
        return;
    host::gfx::RtGuestObjectInfo fallback = read_guest_object(guest_obj, /*expect_rt_pool=*/false);
    const auto* aliases = (aliases_addr && count) ? reinterpret_cast<const uint64_t*>(aliases_addr) : nullptr;
    host::gfx::rt_registry().on_set_alias_list(guest_obj, aliases, count, &fallback);
}

__attribute__((ms_abi)) void rt_pool_on_decommit_all() noexcept {
    host::gfx::rt_registry().on_decommit_all();
}

// graphics.rt-pool-grow: rcx = the group's peak bytes (the commit's rax). Returns where the stub resumes: the
// instruction after the int3 when the group fits (after growing the count if it had to), else the int3 itself, so a
// request beyond the reserve still stops at the game's site (game_rt_pool_assert).
__attribute__((ms_abi)) uint64_t rt_pool_grow_resume(uint64_t asked_bytes) noexcept {
    return host::app::rt_pool_grow_decide(asked_bytes);
}

__attribute__((ms_abi)) void rt_pool_on_set_render_pass_id(uint64_t gfx_ctx_addr, uint32_t pass_id) noexcept {
    host::gfx::rt_registry().on_set_render_pass_id(pass_id);
    if (__builtin_expect(pass_id == 0x3fu, 0)) {
        if (auto* fn = g_pass3f_observer.load(std::memory_order_acquire))
            fn();
    }
    if (!gfx_ctx_addr)
        return;
    const auto* ctx = reinterpret_cast<const uint8_t*>(gfx_ctx_addr);
    if (void* cmd_list = reinterpret_cast<void*>(read_unaligned<uint64_t>(ctx, guest_grc::kGfxCtxCmdListOff)))
        host::gfx::set_command_list_render_pass_id(cmd_list, pass_id);
    if (const uint64_t paired = read_unaligned<uint64_t>(ctx, guest_grc::kGfxCtxPairedComputeOff)) {
        const auto* cmp = reinterpret_cast<const uint8_t*>(paired);
        if (void* cmp_list =
                reinterpret_cast<void*>(read_unaligned<uint64_t>(cmp, guest_grc::kGfxComputeCtxCmdListOff)))
            host::gfx::set_command_list_render_pass_id(cmp_list, pass_id);
    }
}

__attribute__((ms_abi)) void rt_pool_on_placed_alias_scope_begin(uint64_t init_addr) noexcept {
    uint64_t va = 0;
    uint64_t backing_size = 0;
    uint32_t use_existing = 0;
    if (init_addr && safe_read_field(init_addr + 0x10u, va) && safe_read_field(init_addr + 0x18u, backing_size) &&
        safe_read_field(init_addr + 0x20u, use_existing) && use_existing == 0 && va != 0 && backing_size != 0) {
        host::gfx::rt_registry().on_placed_alias_create_begin(va, backing_size);
    } else {
        host::gfx::rt_registry().on_placed_alias_create_begin(0, 0);
    }
}

__attribute__((ms_abi)) void rt_pool_on_placed_alias_scope_end() noexcept {
    host::gfx::rt_registry().on_placed_alias_create_end();
}

} // extern "C"

uint64_t rt_pool_grow_decide(uint64_t asked_bytes) noexcept {
    const uint64_t held = g_grow_held.load(std::memory_order_acquire);
    const uint64_t trap = g_grow_trap.load(std::memory_order_acquire);
    const uint64_t fits = g_grow_fits.load(std::memory_order_acquire);
    if (!held || !trap || !fits)
        return trap;
    const RtPoolGrowth g = dlss_rt_pool_grow(reinterpret_cast<uint64_t*>(held), asked_bytes);
    if (g.fits && !g.grew)
        return fits;
    constexpr double kMiB = 1.0 / 16.0; // 64 KiB frames to MiB
    if (g.grew) {
        DIAG(gpu_rt_pool_grow, "asked_mib=%.1f held_mib_before=%.1f held_mib_after=%.1f reserve_mib=%.1f",
             double(g.asked_frames) * kMiB, double(g.held_before) * kMiB, double(g.held_after) * kMiB,
             double(g.reserve) * kMiB);
        // The count only rises, by whole 64 MiB chunks, so a run grows a handful of times; still keep title.log short.
        if (g_grow_lines.fetch_add(1, std::memory_order_relaxed) < 16)
            runlog_line(true, "vkx: RT pool grown from %.0f to %.0f MiB for a %.1f MiB render-target group",
                        double(g.held_before) * kMiB, double(g.held_after) * kMiB, double(g.asked_frames) * kMiB);
        return fits;
    }
    DIAG_ALWAYS(gpu_rt_pool_grow, "asked_mib=%.1f held_mib=%.1f reserve_mib=%.1f refused=%s",
                double(g.asked_frames) * kMiB, double(g.held_before) * kMiB, double(g.reserve) * kMiB,
                g.reserve ? "beyond_reserve" : "game_array");
    return trap;
}

void* rt_pool_register_texture_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_register_texture_stub);
}
void* rt_pool_register_buffer_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_register_buffer_stub);
}
void* rt_pool_commit_group_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_commit_group_stub);
}
void* rt_pool_create_resource_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_create_resource_stub);
}
void* rt_pool_set_alias_list_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_set_alias_list_stub);
}
void* rt_pool_decommit_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_decommit_stub);
}
void* rt_pool_render_pass_id_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_render_pass_id_stub);
}
void* rt_pool_placed_alias_scope_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_placed_alias_scope_stub);
}
void* rt_pool_grow_entry() noexcept {
    return reinterpret_cast<void*>(&rt_pool_grow_stub);
}

bool rt_pool_on_register_texture_applied(const PatchSite&, std::string&) {
    guest_hook_configure();
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_register_buffer_applied(const PatchSite&, std::string&) {
    guest_hook_configure();
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_commit_group_applied(const PatchSite& p, std::string& err) {
    uint64_t fn = 0, bases = 0, sizes = 0;
    if (!p.target("commit_group", fn, err) || !p.target("gfx_rt_pool_bases", bases, err) ||
        !p.target("gfx_rt_pool_sizes", sizes, err))
        return false;
    guest_hook_configure();
    rt_pool_commit_group_fn = fn;
    rt_pool_commit_group_resume = p.resume;
    g_pool_bases_global.store(bases, std::memory_order_release);
    g_pool_sizes_global.store(sizes, std::memory_order_release);
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_create_resource_applied(const PatchSite& p, std::string& err) {
    uint64_t fn = 0;
    if (!p.target("create_pooled_resource", fn, err))
        return false;
    guest_hook_configure();
    rt_pool_create_resource_fn = fn;
    rt_pool_create_resource_resume = p.resume;
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_set_alias_list_applied(const PatchSite& p, std::string&) {
    guest_hook_configure();
    rt_pool_set_alias_list_resume = p.resume;
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_decommit_applied(const PatchSite& p, std::string& err) {
    uint64_t count_ptr = 0;
    if (!p.target("gfx_rt_pool_count", count_ptr, err))
        return false;
    guest_hook_configure();
    rt_pool_decommit_count_ptr = count_ptr;
    rt_pool_decommit_resume = p.resume;
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_render_pass_id_applied(const PatchSite& p, std::string& err) {
    uint64_t flush_fn = 0;
    if (!p.target("flush_ctx", flush_fn, err))
        return false;
    guest_hook_configure();
    rt_pool_render_pass_flush_fn = flush_fn;
    rt_pool_render_pass_resume = p.resume;
    host::gfx::set_guest_context_pass_id_reader(&rt_pool_read_owner_pass_id);
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_placed_alias_scope_applied(const PatchSite& p, std::string& err) {
    uint64_t fn = 0;
    if (!p.target("create_placed_alias_tex", fn, err))
        return false;
    guest_hook_configure();
    rt_pool_placed_alias_fn = fn;
    rt_pool_placed_alias_resume = p.resume;
    host::gfx::rt_registry().note_hook_bound();
    return true;
}

bool rt_pool_on_grow_applied(const PatchSite& p, std::string& err) {
    uint64_t held = 0, trap = 0, fits = 0;
    if (!p.target("held", held, err) || !p.target("trap", trap, err) || !p.target("fits", fits, err))
        return false;
    guest_hook_configure();
    g_grow_held.store(held, std::memory_order_release);
    g_grow_trap.store(trap, std::memory_order_release);
    g_grow_fits.store(fits, std::memory_order_release);
    return true;
}

void rt_pool_set_pass3f_observer(RtPoolPass3fObserverFn fn) noexcept {
    g_pass3f_observer.store(fn, std::memory_order_release);
}

void rt_pool_hooks_bind_for_test(const RtPoolHooksTestBindings& b) noexcept {
    guest_hook_configure();
    rt_pool_commit_group_fn = b.commit_group_fn;
    rt_pool_commit_group_resume = b.commit_group_resume;
    g_pool_bases_global.store(b.pool_bases_global, std::memory_order_release);
    g_pool_sizes_global.store(b.pool_sizes_global, std::memory_order_release);
    rt_pool_create_resource_fn = b.create_resource_fn;
    rt_pool_create_resource_resume = b.create_resource_resume;
    rt_pool_set_alias_list_resume = b.set_alias_list_resume;
    rt_pool_decommit_count_ptr = b.decommit_count_ptr;
    rt_pool_decommit_resume = b.decommit_resume;
    rt_pool_render_pass_flush_fn = b.render_pass_flush_fn;
    rt_pool_render_pass_resume = b.render_pass_resume;
    rt_pool_placed_alias_fn = b.placed_alias_fn;
    rt_pool_placed_alias_resume = b.placed_alias_resume;
    g_grow_held.store(b.grow_held, std::memory_order_release);
    g_grow_trap.store(b.grow_trap, std::memory_order_release);
    g_grow_fits.store(b.grow_fits, std::memory_order_release);
    host::gfx::set_guest_context_pass_id_reader(&rt_pool_read_owner_pass_id);
}

uint64_t rt_pool_grow_resume_for_test(uint64_t asked_bytes) noexcept {
    return rt_pool_grow_decide(asked_bytes);
}

uint32_t rt_pool_read_owner_pass_id_for_test(const void* guest_ctx, uint32_t list_type) noexcept {
    return rt_pool_read_owner_pass_id(guest_ctx, list_type);
}

} // namespace host::app
