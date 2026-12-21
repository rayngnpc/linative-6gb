#include "streamed_texture_hooks.h"

#include "diag/diag.h"
#include "game_events.h"
#include "gfx/textures/texture_registry.h"
#include "guest_grc_layout.h"
#include "loader/import_registry.h"
#include "platform/storage/dstorage.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstring>

using host::gfx::textures::ActiveViewContext;
using host::gfx::textures::CreateSource;
using host::gfx::textures::GameStreamLayout;
using host::gfx::textures::TextureRegistry;

namespace {

constexpr uint64_t kHandlePtrMask = 0x1ffffffffffffff8ull;

struct ActiveRequestTls {
    uint64_t texture_ptr = 0;
    uint64_t handle_ptr = 0;
    uint32_t texture_generation = 0;
    uint32_t layout_index = 0;
    uint32_t loop_iter = 0;
    uint16_t slot_index = 0;
    uint8_t cur_rank = 0;
    uint8_t target_rank = 0;
    GameStreamLayout layout{};
    bool active = false;
    bool in_call = false;
};

struct ActiveUpdateResidencyTls {
    const uint8_t* batch = nullptr;
    uint32_t downgrade_cursor = 0;
    bool active = false;
};

thread_local ActiveRequestTls g_tls_req{};
thread_local ActiveUpdateResidencyTls g_tls_update{};
thread_local uint32_t g_tls_load_pool_depth = 0;

struct ScopedReqTls {
    ActiveRequestTls prev;
    ScopedReqTls() noexcept : prev(g_tls_req) {
        g_tls_req = {};
        g_tls_req.in_call = true;
    }
    ~ScopedReqTls() noexcept { g_tls_req = prev; }
    ScopedReqTls(const ScopedReqTls&) = delete;
    ScopedReqTls& operator=(const ScopedReqTls&) = delete;
};

struct ScopedUpdateResidencyTls {
    ActiveUpdateResidencyTls prev_update;
    ActiveViewContext prev_view;
    explicit ScopedUpdateResidencyTls(const uint8_t* batch) noexcept
        : prev_update(g_tls_update), prev_view(TextureRegistry::active_view_context()) {
        g_tls_update = {};
        g_tls_update.batch = batch;
        if (batch) {
            uint32_t start_idx = 0;
            std::memcpy(&start_idx, batch + 0x68, sizeof(start_idx));
            g_tls_update.downgrade_cursor = start_idx;
        }
        g_tls_update.active = true;
        ActiveViewContext ctx{};
        ctx.kind = ActiveViewContext::Kind::StreamCreate;
        TextureRegistry::set_active_view_context(ctx);
    }
    ~ScopedUpdateResidencyTls() noexcept {
        TextureRegistry::set_active_view_context(prev_view);
        g_tls_update = prev_update;
    }
    ScopedUpdateResidencyTls(const ScopedUpdateResidencyTls&) = delete;
    ScopedUpdateResidencyTls& operator=(const ScopedUpdateResidencyTls&) = delete;
};

struct ScopedLoadPoolDepth {
    ScopedLoadPoolDepth() noexcept { ++g_tls_load_pool_depth; }
    ~ScopedLoadPoolDepth() noexcept { --g_tls_load_pool_depth; }
    ScopedLoadPoolDepth(const ScopedLoadPoolDepth&) = delete;
    ScopedLoadPoolDepth& operator=(const ScopedLoadPoolDepth&) = delete;
};

struct ScopedTexRequestTag {
    host::storage::StreamedTextureRequestTag prev;
    explicit ScopedTexRequestTag(const host::storage::StreamedTextureRequestTag& tag) noexcept
        : prev(host::storage::current_thread_texture_request_tag()) {
        host::storage::set_thread_texture_request_tag(tag);
    }
    ~ScopedTexRequestTag() noexcept { host::storage::set_thread_texture_request_tag(prev); }
    ScopedTexRequestTag(const ScopedTexRequestTag&) = delete;
    ScopedTexRequestTag& operator=(const ScopedTexRequestTag&) = delete;
};

// Game globals bound via [[target]] from stream.tex_request / stream.tex_evict / stream.tex_retire.
// g_slots_global_ptr points at RAGE's `g_texStreamMipSlots` pointer global (0x149c3e108).
// g_records_base points at RAGE's `tex_stream_records` array (0x149c3e1d0).
std::atomic<const uint64_t*> g_slots_global_ptr{nullptr};
std::atomic<const uint8_t*> g_records_base{nullptr};

inline uint64_t to_gpu_va(uint64_t va) noexcept {
    if (!va)
        return 0;
    return host::app::game_events_translate_cpu_to_gpu_arena_va(va);
}

inline uint64_t read_tex_backing_gpu_va(uint64_t tex_ptr) noexcept {
    return to_gpu_va(host::app::guest_grc::safe_read_backing_va(tex_ptr));
}

inline uint64_t read_tex_backing_bytes(uint64_t tex_ptr) noexcept {
    return host::app::guest_grc::safe_read_backing_bytes(tex_ptr);
}

inline uint64_t read_tex_desc_handle(uint64_t tex_ptr) noexcept {
    return host::app::guest_grc::safe_read_view_desc_handle(tex_ptr);
}

inline const uint8_t* read_slots_table(const uint64_t* slots_global) noexcept {
    if (!slots_global)
        return nullptr;
    uint64_t base = 0;
    std::memcpy(&base, slots_global, sizeof(base));
    return reinterpret_cast<const uint8_t*>(base);
}

inline GameStreamLayout parse_layout_from_global(uint32_t layout_idx) noexcept {
    const uint8_t* rec_base = g_records_base.load(std::memory_order_acquire);
    if (!rec_base)
        return GameStreamLayout{layout_idx};
    return GameStreamLayout::parse_raw(layout_idx, rec_base + size_t(layout_idx) * 0x38u);
}

// Match a block-path downgrade ReadInto issued directly by grcTextureStreamer_UpdateResidency
// (0x140122e7b..0x140122f1b). Loop 2 walks batch+0x60 ring entries from batch+0x68 to batch+0x6c (wrapping at
// ring_hdr+0x10), writing the newly allocated backing_va into ring[idx].word1 at 0x140122eea before calling
// fiDeviceDirectStorage_ReadInto with no intervening branches. Advancing downgrade_cursor linearly matches each
// downgrade entry 1-to-1.
bool match_update_residency_downgrade(uint64_t backing_va, uint64_t dest_offset, uint64_t read_bytes,
                                      host::storage::StreamedTextureRequestTag& out_tag) noexcept {
    const uint8_t* batch = g_tls_update.batch;
    if (!batch)
        return false;
    uint64_t ring_hdr_addr = 0;
    uint32_t end_idx = 0;
    std::memcpy(&ring_hdr_addr, batch + 0x60, sizeof(ring_hdr_addr));
    std::memcpy(&end_idx, batch + 0x6c, sizeof(end_idx));
    if (!ring_hdr_addr)
        return false;
    const auto* ring_hdr = reinterpret_cast<const uint8_t*>(ring_hdr_addr);
    uint64_t ring_entries_addr = 0;
    uint32_t ring_cap = 0;
    std::memcpy(&ring_entries_addr, ring_hdr + 0x00, sizeof(ring_entries_addr));
    std::memcpy(&ring_cap, ring_hdr + 0x10, sizeof(ring_cap));
    if (!ring_entries_addr || ring_cap == 0)
        return false;
    const auto* ring_entries = reinterpret_cast<const uint64_t*>(ring_entries_addr);

    uint32_t idx = g_tls_update.downgrade_cursor;
    if (idx >= ring_cap)
        return false;
    uint32_t steps = 0;
    while (idx != end_idx && steps < ring_cap) {
        const uint64_t packed = ring_entries[size_t(idx) * 2u + 0u];
        const uint64_t word1 = ring_entries[size_t(idx) * 2u + 1u];
        const uint32_t next_idx = (idx + 1u == ring_cap) ? 0u : (idx + 1u);

        const uint64_t handle_ptr = packed & kHandlePtrMask;
        const uint8_t cur_rank = static_cast<uint8_t>(packed & 7u);
        const uint8_t target_rank = static_cast<uint8_t>(packed >> 61);

        if (handle_ptr && cur_rank >= target_rank && target_rank >= 1u) {
            const auto* hp = reinterpret_cast<const uint8_t*>(handle_ptr);
            uint32_t hw = 0;
            uint16_t slot_idx = 0;
            std::memcpy(&hw, hp, sizeof(hw));
            std::memcpy(&slot_idx, hp + 6, sizeof(slot_idx));
            const uint32_t layout_idx = hw & 0xfffu;
            const GameStreamLayout layout = parse_layout_from_global(layout_idx);
            if (target_rank <= layout.floor_rank() && word1 == backing_va) {
                g_tls_update.downgrade_cursor = next_idx;

                const uint8_t* slots_table = read_slots_table(g_slots_global_ptr.load(std::memory_order_acquire));
                uint64_t tex_ptr = 0;
                if (slots_table)
                    std::memcpy(&tex_ptr, slots_table + size_t(slot_idx) * 16u, sizeof(tex_ptr));

                const uint64_t gpu_va = to_gpu_va(backing_va);
                if (tex_ptr) {
                    TextureRegistry::instance().on_request(tex_ptr, handle_ptr, slot_idx, layout, cur_rank, target_rank,
                                                           gpu_va, read_bytes, /*is_temp_replacement_tex=*/false,
                                                           /*is_downgrade_read=*/true);
                }

                const uint8_t tgt_grp = layout.group_for_rank(target_rank);
                const uint8_t tail_grp = layout.group_for_rank(1);
                out_tag = {};
                out_tag.texture_ptr = tex_ptr;
                out_tag.handle_ptr = handle_ptr;
                out_tag.texture_generation = tex_ptr ? TextureRegistry::instance().generation_of(tex_ptr) : 0u;
                out_tag.backing_gpu_va = gpu_va;
                out_tag.backing_raw_va = backing_va;
                out_tag.dest_offset = static_cast<uint32_t>(dest_offset);
                out_tag.read_bytes = static_cast<uint32_t>(read_bytes);
                out_tag.layout_index = static_cast<uint16_t>(layout_idx);
                out_tag.slot_index = slot_idx;
                out_tag.slice_index = 0;
                if (tgt_grp < 4 && tail_grp < 4) {
                    out_tag.group_first = std::min(tgt_grp, tail_grp);
                    out_tag.group_last = std::max(tgt_grp, tail_grp);
                } else {
                    out_tag.group_first = tgt_grp;
                    out_tag.group_last = tgt_grp;
                }
                out_tag.target_rank = target_rank;
                out_tag.is_block_path = 1;
                return true;
            }
        }

        idx = next_idx;
        ++steps;
    }

    DIAG_STOP(host_stop, host::kUnimplementedExitCode,
              "component=streamed_texture_hooks callee=fiDeviceDirectStorage_ReadInto "
              "why=downgrade_ring_entry_not_found batch=%p cursor=%u end=%u cap=%u backing_va=0x%" PRIx64
              " dest_off=0x%" PRIx64 " bytes=%" PRIu64,
              static_cast<const void*>(batch), g_tls_update.downgrade_cursor, end_idx, ring_cap, backing_va,
              dest_offset, read_bytes);
}

} // namespace

extern "C" {

// Resume pointers consumed by streamed_texture_stubs.S.
uint64_t host_tex_create_resume = 0;
uint64_t host_tex_commit_cap_resume = 0;
uint64_t host_tex_update_residency_resume = 0;
uint64_t host_tex_read_into_resume = 0;
uint64_t host_tex_request_resume = 0;
uint64_t host_tex_publish_resume = 0;
uint64_t host_tex_evict_resume = 0;
uint64_t host_tex_retire_resume = 0;
uint64_t host_tex_detach_resume = 0;
uint64_t host_tex_load_pool_resume = 0;

// Assembly stubs / replay trampolines in streamed_texture_stubs.S.
void host_tex_create_stub();
void host_tex_commit_cap_stub();

__attribute__((ms_abi)) void host_orig_tex_update_residency(void* batch);
__attribute__((ms_abi)) void host_orig_tex_read_into(void* pool_file, uint64_t file_offset, uint64_t backing_va,
                                                     uint64_t dest_offset, uint64_t read_bytes);
__attribute__((ms_abi)) void host_orig_tex_request(uint32_t* handle, uint64_t* request);
__attribute__((ms_abi)) void host_orig_tex_publish(void* view, int32_t min_mip, uint32_t srv_mode);
__attribute__((ms_abi)) void host_orig_tex_evict(uint32_t* handle, uint64_t* request, int32_t* out_pool_delta);
__attribute__((ms_abi)) void host_orig_tex_retire(uint32_t* handle, uint64_t* record);
__attribute__((ms_abi)) void* host_orig_tex_detach(uint32_t* handle, void* slot);
__attribute__((ms_abi)) uint32_t host_orig_tex_load_pool(const char* path);

// --- Mid-function hook callbacks ---

__attribute__((ms_abi)) void host_tex_on_create(uint64_t tex_ptr, const uint8_t* handle, uint32_t slot_index,
                                                const uint8_t* raw_record) noexcept {
    if (!tex_ptr || !handle)
        return;
    uint32_t handle_word = 0;
    std::memcpy(&handle_word, handle, sizeof(handle_word));
    const uint32_t layout_idx = handle_word & 0xfffu;
    const GameStreamLayout layout = GameStreamLayout::parse_raw(layout_idx, raw_record);
    const uint64_t desc_handle = read_tex_desc_handle(tex_ptr);
    const uint64_t init_va = read_tex_backing_gpu_va(tex_ptr);
    const uint64_t init_bytes = read_tex_backing_bytes(tex_ptr);
    TextureRegistry::instance().on_create(tex_ptr, reinterpret_cast<uint64_t>(handle),
                                          static_cast<uint16_t>(slot_index), layout, desc_handle, init_va, init_bytes,
                                          CreateSource::AddMipSlotRefs);
}

__attribute__((ms_abi)) void host_tex_on_commit_cap(uint64_t tex_ptr, uint32_t slot_index,
                                                    uint32_t new_cap_rank) noexcept {
    if (!tex_ptr)
        return;
    TextureRegistry::instance().on_commit_cap(tex_ptr, static_cast<uint16_t>(slot_index),
                                              static_cast<uint8_t>(new_cap_rank));
}

// --- Prologue wrappers (returns = "caller") ---

__attribute__((ms_abi)) void host_tex_update_residency_wrap(void* batch) noexcept {
    ScopedUpdateResidencyTls guard(static_cast<const uint8_t*>(batch));
    host_orig_tex_update_residency(batch);
}

__attribute__((ms_abi)) void host_tex_read_into_wrap(void* pool_file, uint64_t file_offset, uint64_t backing_va,
                                                     uint64_t dest_offset, uint64_t read_bytes) noexcept {
    if (__builtin_expect(!g_tls_req.in_call && !g_tls_update.active && g_tls_load_pool_depth == 0, 1)) {
        host_orig_tex_read_into(pool_file, file_offset, backing_va, dest_offset, read_bytes);
        return;
    }

    host::storage::StreamedTextureRequestTag tag{};
    bool have_tag = false;

    if (g_tls_req.in_call) {
        if (g_tls_req.active) {
            const GameStreamLayout& layout = g_tls_req.layout;
            const uint8_t target_rank = g_tls_req.target_rank;
            const uint8_t floor_rank = layout.floor_rank();

            tag.texture_ptr = g_tls_req.texture_ptr;
            tag.handle_ptr = g_tls_req.handle_ptr;
            tag.texture_generation = g_tls_req.texture_generation;
            tag.backing_gpu_va = to_gpu_va(backing_va);
            tag.backing_raw_va = backing_va;
            tag.dest_offset = static_cast<uint32_t>(dest_offset);
            tag.read_bytes = static_cast<uint32_t>(read_bytes);
            tag.layout_index = static_cast<uint16_t>(g_tls_req.layout_index);
            tag.slot_index = g_tls_req.slot_index;

            if (target_rank <= floor_rank) {
                // 1. EnqueueMipReads block path (0x1443c4b81..0x1443c4bd8).
                const uint8_t tgt_grp = layout.group_for_rank(target_rank);
                const uint8_t tail_grp = layout.group_for_rank(1);
                tag.slice_index = 0;
                if (tgt_grp < 4 && tail_grp < 4) {
                    tag.group_first = std::min(tgt_grp, tail_grp);
                    tag.group_last = std::max(tgt_grp, tail_grp);
                } else {
                    tag.group_first = tgt_grp;
                    tag.group_last = tgt_grp;
                }
                tag.target_rank = target_rank;
                tag.is_block_path = 1;
                have_tag = true;
            } else {
                // Above-floor paths: EnqueueMipReads resets ebp=0 at 0x1443c48c5 when upgrading across the floor
                // boundary (0 < cur_rank <= floor_rank -> target_rank > floor_rank) into a fresh page backing.
                const uint8_t eff_cur_rank = (g_tls_req.cur_rank > floor_rank) ? g_tls_req.cur_rank : 0u;
                if (layout.slice_count == 1) {
                    // 2. EnqueueMipReads single-slice above-floor fast path (0x1443c4a47..0x1443c4a7f).
                    const uint8_t target_grp = layout.group_for_rank(target_rank);
                    const uint8_t start_grp = layout.group_for_rank(static_cast<uint8_t>(eff_cur_rank + 1u));
                    tag.slice_index = 0;
                    if (target_grp < 4 && start_grp < 4) {
                        tag.group_first = std::min(target_grp, start_grp);
                        tag.group_last = std::max(target_grp, start_grp);
                    } else {
                        tag.group_first = start_grp;
                        tag.group_last = start_grp;
                    }
                    tag.target_rank = target_rank;
                    tag.is_block_path = 0;
                    have_tag = true;
                } else if (layout.slice_count > 1) {
                    // 3. EnqueueMipReads multi-slice loop path (0x1443c4a87..0x1443c4b72).
                    // Outer loop: rank = eff_cur_rank + 1 .. target_rank; inner loop: slice = 0 .. slice_count - 1.
                    const uint32_t iter = g_tls_req.loop_iter++;
                    const uint32_t sc = layout.slice_count;
                    const uint8_t rank = static_cast<uint8_t>(eff_cur_rank + 1u + (iter / sc));
                    const uint16_t slice = static_cast<uint16_t>(iter % sc);
                    const uint8_t grp = layout.group_for_rank(rank);
                    const uint64_t expected_dest_offset =
                        grp < 4 ? uint64_t(uint32_t(uint32_t(slice) * uint32_t(layout.pages_per_slice) +
                                                    uint32_t(layout.group_start_pages[grp]))
                                           << 12)
                                : ~0ull;
                    if (rank > target_rank || grp >= 4 || dest_offset != expected_dest_offset) {
                        DIAG_STOP(host_stop, host::kUnimplementedExitCode,
                                  "component=streamed_texture_hooks callee=fiDeviceDirectStorage_ReadInto "
                                  "why=multi_slice_dest_offset_mismatch tex=0x%" PRIx64 " layout=%u iter=%u "
                                  "rank=%u target=%u slice=%u/%u grp=%u dest_off=0x%" PRIx64 " expected=0x%" PRIx64,
                                  g_tls_req.texture_ptr, g_tls_req.layout_index, iter, unsigned(rank),
                                  unsigned(target_rank), unsigned(slice), sc, unsigned(grp), dest_offset,
                                  expected_dest_offset);
                    }
                    tag.slice_index = slice;
                    tag.group_first = grp;
                    tag.group_last = grp;
                    tag.target_rank = rank;
                    tag.is_block_path = 0;
                    have_tag = true;
                }
            }
        }
    } else if (g_tls_update.active) {
        // 4. UpdateResidency block-path downgrade read (0x140122e7b..0x140122f1b).
        have_tag = match_update_residency_downgrade(backing_va, dest_offset, read_bytes, tag);
    } else if (g_tls_load_pool_depth > 0) {
        // 5. LoadPool ETPF catalog metadata read (0x143bdd4dc / 574 / 5c3 -> ReadAt -> ioDStorageFile_ReadRange).
        tag.is_catalog_read = 1;
        have_tag = true;
    }

    if (have_tag) {
        ScopedTexRequestTag scoped_tag(tag);
        host_orig_tex_read_into(pool_file, file_offset, backing_va, dest_offset, read_bytes);
    } else {
        host_orig_tex_read_into(pool_file, file_offset, backing_va, dest_offset, read_bytes);
    }
}

__attribute__((ms_abi)) void host_tex_request_wrap(uint32_t* handle, uint64_t* request) noexcept {
    ScopedReqTls req_guard;
    if (handle && request) {
        const auto* hp = reinterpret_cast<const uint8_t*>(handle);
        uint32_t hw = 0;
        uint16_t slot_idx = 0;
        std::memcpy(&hw, hp, sizeof(hw));
        std::memcpy(&slot_idx, hp + 6, sizeof(slot_idx));
        const uint32_t layout_idx = hw & 0xfffu;
        const uint64_t packed = request[0];
        const uint64_t backing_word = request[1];
        const uint8_t cur_rank = static_cast<uint8_t>(packed & 7u);
        const uint8_t target_rank = static_cast<uint8_t>(packed >> 61);
        const GameStreamLayout layout = parse_layout_from_global(layout_idx);

        const uint8_t* slots_table = read_slots_table(g_slots_global_ptr.load(std::memory_order_acquire));
        uint64_t slot_tex = 0;
        if (slots_table)
            std::memcpy(&slot_tex, slots_table + size_t(slot_idx) * 16u, sizeof(slot_tex));

        const uint64_t handle_u64 = reinterpret_cast<uint64_t>(handle);
        uint64_t active_tex = slot_tex;
        if (cur_rank == 0) {
            if (slot_tex == 0 && backing_word != 0) {
                active_tex = backing_word;
                const uint64_t init_va = read_tex_backing_gpu_va(active_tex);
                const uint64_t init_bytes = read_tex_backing_bytes(active_tex);
                const uint64_t desc_handle = read_tex_desc_handle(active_tex);
                TextureRegistry::instance().on_create(active_tex, handle_u64, slot_idx, layout, desc_handle, init_va,
                                                      init_bytes, CreateSource::EnqueueMipReads);
                if (target_rank != 0) {
                    TextureRegistry::instance().on_request(active_tex, handle_u64, slot_idx, layout, 0, target_rank,
                                                           init_va, init_bytes, false, false);
                }
            } else if (slot_tex != 0 && target_rank != 0) {
                const uint64_t new_va = backing_word ? read_tex_backing_gpu_va(backing_word) : 0;
                const uint64_t new_bytes = backing_word ? read_tex_backing_bytes(backing_word) : 0;
                TextureRegistry::instance().on_request(slot_tex, handle_u64, slot_idx, layout, 0, target_rank, new_va,
                                                       new_bytes, /*is_temp_replacement_tex=*/backing_word != 0, false);
            }
        } else if (slot_tex != 0) {
            const uint64_t new_va = backing_word ? to_gpu_va(backing_word) : 0;
            TextureRegistry::instance().on_request(slot_tex, handle_u64, slot_idx, layout, cur_rank, target_rank,
                                                   new_va, 0, false, false);
        }

        g_tls_req.texture_ptr = active_tex;
        g_tls_req.handle_ptr = handle_u64;
        g_tls_req.texture_generation = active_tex ? TextureRegistry::instance().generation_of(active_tex) : 0u;
        g_tls_req.layout_index = layout_idx;
        g_tls_req.loop_iter = 0;
        g_tls_req.slot_index = slot_idx;
        g_tls_req.cur_rank = cur_rank;
        g_tls_req.target_rank = target_rank;
        g_tls_req.layout = layout;
        g_tls_req.active = (active_tex != 0);
    }

    host_orig_tex_request(handle, request);
}

__attribute__((ms_abi)) void host_tex_publish_wrap(void* view, int32_t min_mip, uint32_t srv_mode) noexcept {
    ActiveViewContext prev_ctx{};
    bool entered = false;
    if (view) {
        const uint64_t view_addr = reinterpret_cast<uint64_t>(view);
        uint64_t tex_ptr = 0;
        uint64_t desc_handle = 0;
        host::app::guest_grc::safe_read_field(view_addr + host::app::guest_grc::kViewTextureOff, tex_ptr);
        host::app::guest_grc::safe_read_field(view_addr + host::app::guest_grc::kViewDescHandleOff, desc_handle);
        const uint64_t backing_va = read_tex_backing_gpu_va(tex_ptr);
        prev_ctx = TextureRegistry::instance().on_publish_enter(tex_ptr, view_addr, desc_handle,
                                                                static_cast<uint32_t>(min_mip), backing_va);
        entered = true;
    }
    host_orig_tex_publish(view, min_mip, srv_mode);
    if (entered)
        TextureRegistry::instance().on_publish_exit(prev_ctx);
}

__attribute__((ms_abi)) void host_tex_evict_wrap(uint32_t* handle, uint64_t* request,
                                                 int32_t* out_pool_delta) noexcept {
    uint16_t slot_idx = 0;
    uint8_t cur_rank = 0;
    uint8_t target_rank = 0;
    uint64_t old_tex = 0;
    uint32_t pre_gen = 0;
    const uint8_t* slots_table = read_slots_table(g_slots_global_ptr.load(std::memory_order_acquire));
    if (handle && request) {
        std::memcpy(&slot_idx, reinterpret_cast<const uint8_t*>(handle) + 6, sizeof(slot_idx));
        const uint64_t packed = request[0];
        cur_rank = static_cast<uint8_t>(packed & 7u);
        target_rank = static_cast<uint8_t>(packed >> 61);
        if (slots_table)
            std::memcpy(&old_tex, slots_table + size_t(slot_idx) * 16u, sizeof(old_tex));
        if (old_tex != 0)
            pre_gen = TextureRegistry::instance().on_evict_enter(old_tex);
    }

    host_orig_tex_evict(handle, request, out_pool_delta);

    if (handle && old_tex != 0) {
        slots_table = read_slots_table(g_slots_global_ptr.load(std::memory_order_acquire));
        uint64_t new_tex = 0;
        uint8_t post_completed = 0;
        uint8_t post_cap = 0;
        if (slots_table) {
            const uint8_t* slot = slots_table + size_t(slot_idx) * 16u;
            std::memcpy(&new_tex, slot, sizeof(new_tex));
            post_completed = slot[0x0c];
            post_cap = slot[0x0e];
        }
        const uint64_t post_va = new_tex ? read_tex_backing_gpu_va(new_tex) : 0;
        TextureRegistry::instance().on_evict_complete(old_tex, new_tex, reinterpret_cast<uint64_t>(handle), slot_idx,
                                                      cur_rank, target_rank, post_completed, post_cap, post_va,
                                                      pre_gen);
    }
}

__attribute__((ms_abi)) void host_tex_retire_wrap(uint32_t* handle, uint64_t* record) noexcept {
    uint16_t slot_idx = 0;
    uint8_t cur_rank = 0;
    uint8_t target_rank = 0;
    uint64_t tex_ptr = 0;
    uint64_t retired_va = 0;
    if (handle && record) {
        const uint64_t packed = record[0];
        cur_rank = static_cast<uint8_t>(packed & 7u);
        if (cur_rank != 0) {
            target_rank = static_cast<uint8_t>(packed >> 61);
            std::memcpy(&slot_idx, reinterpret_cast<const uint8_t*>(handle) + 6, sizeof(slot_idx));
            const uint8_t* slots_table = read_slots_table(g_slots_global_ptr.load(std::memory_order_acquire));
            if (slots_table)
                std::memcpy(&tex_ptr, slots_table + size_t(slot_idx) * 16u, sizeof(tex_ptr));
            retired_va = to_gpu_va(record[1]);
            // Arm zero-lock TLS retire context so an in-call RebindSlotSrv (which runs ONLY when RAGE's
            // atomic `lock dec slot->lock_flag` hits 0) updates completed/cap without racing Commit's `lock inc`.
            TextureRegistry::instance().on_retire_enter(tex_ptr, target_rank);
        }
    }
    host_orig_tex_retire(handle, record);
    if (handle && record && cur_rank != 0) {
        const uint8_t* slots_table = read_slots_table(g_slots_global_ptr.load(std::memory_order_acquire));
        uint8_t post_completed = target_rank;
        uint8_t post_cap = target_rank;
        if (slots_table) {
            const uint8_t* slot = slots_table + size_t(slot_idx) * 16u;
            post_completed = slot[0x0c];
            post_cap = slot[0x0e];
        }
        TextureRegistry::instance().on_retire_complete(tex_ptr, reinterpret_cast<uint64_t>(handle), slot_idx, cur_rank,
                                                       target_rank, post_completed, post_cap, retired_va);
    } else {
        TextureRegistry::instance().on_retire_enter(0, 0);
    }
}

__attribute__((ms_abi)) void* host_tex_detach_wrap(uint32_t* handle, void* slot) noexcept {
    if (handle && slot) {
        uint64_t tex_ptr = 0;
        uint16_t slot_idx = 0;
        std::memcpy(&tex_ptr, slot, sizeof(tex_ptr));
        std::memcpy(&slot_idx, reinterpret_cast<const uint8_t*>(handle) + 6, sizeof(slot_idx));
        TextureRegistry::instance().on_detach(tex_ptr, reinterpret_cast<uint64_t>(handle), slot_idx);
    }
    return host_orig_tex_detach(handle, slot);
}

__attribute__((ms_abi)) uint32_t host_tex_load_pool_wrap(const char* path) noexcept {
    ScopedLoadPoolDepth depth_guard;
    return host_orig_tex_load_pool(path);
}

} // extern "C"

namespace host::app {

void* streamed_tex_create_entry() {
    return reinterpret_cast<void*>(&host_tex_create_stub);
}
void* streamed_tex_commit_cap_entry() {
    return reinterpret_cast<void*>(&host_tex_commit_cap_stub);
}
void* streamed_tex_update_residency_entry() {
    return reinterpret_cast<void*>(&host_tex_update_residency_wrap);
}
void* streamed_tex_read_into_entry() {
    return reinterpret_cast<void*>(&host_tex_read_into_wrap);
}
void* streamed_tex_request_entry() {
    return reinterpret_cast<void*>(&host_tex_request_wrap);
}
void* streamed_tex_publish_entry() {
    return reinterpret_cast<void*>(&host_tex_publish_wrap);
}
void* streamed_tex_evict_entry() {
    return reinterpret_cast<void*>(&host_tex_evict_wrap);
}
void* streamed_tex_retire_entry() {
    return reinterpret_cast<void*>(&host_tex_retire_wrap);
}
void* streamed_tex_detach_entry() {
    return reinterpret_cast<void*>(&host_tex_detach_wrap);
}
void* streamed_tex_load_pool_entry() {
    return reinterpret_cast<void*>(&host_tex_load_pool_wrap);
}

bool streamed_tex_on_create_applied(const PatchSite& p, std::string&) {
    host_tex_create_resume = p.resume;
    return true;
}
bool streamed_tex_on_commit_cap_applied(const PatchSite& p, std::string&) {
    host_tex_commit_cap_resume = p.resume;
    return true;
}
bool streamed_tex_on_update_residency_applied(const PatchSite& p, std::string&) {
    host_tex_update_residency_resume = p.resume;
    return true;
}
bool streamed_tex_on_read_into_applied(const PatchSite& p, std::string&) {
    host_tex_read_into_resume = p.resume;
    return true;
}
bool streamed_tex_on_request_applied(const PatchSite& p, std::string& err) {
    uint64_t slots = 0;
    uint64_t records = 0;
    if (!p.target("slots", slots, err) || !p.target("records", records, err))
        return false;
    g_slots_global_ptr.store(reinterpret_cast<const uint64_t*>(slots), std::memory_order_release);
    g_records_base.store(reinterpret_cast<const uint8_t*>(records), std::memory_order_release);
    host_tex_request_resume = p.resume;
    return true;
}
bool streamed_tex_on_publish_applied(const PatchSite& p, std::string&) {
    host_tex_publish_resume = p.resume;
    return true;
}
bool streamed_tex_on_evict_applied(const PatchSite& p, std::string& err) {
    uint64_t slots = 0;
    if (!p.target("slots", slots, err))
        return false;
    if (!g_slots_global_ptr.load(std::memory_order_acquire))
        g_slots_global_ptr.store(reinterpret_cast<const uint64_t*>(slots), std::memory_order_release);
    host_tex_evict_resume = p.resume;
    return true;
}
bool streamed_tex_on_retire_applied(const PatchSite& p, std::string& err) {
    uint64_t slots = 0;
    if (!p.target("slots", slots, err))
        return false;
    if (!g_slots_global_ptr.load(std::memory_order_acquire))
        g_slots_global_ptr.store(reinterpret_cast<const uint64_t*>(slots), std::memory_order_release);
    host_tex_retire_resume = p.resume;
    return true;
}
bool streamed_tex_on_detach_applied(const PatchSite& p, std::string&) {
    host_tex_detach_resume = p.resume;
    return true;
}
bool streamed_tex_on_load_pool_applied(const PatchSite& p, std::string&) {
    host_tex_load_pool_resume = p.resume;
    return true;
}

bool streamed_texture_hooks_audit_shutdown() {
    const uint64_t* slots_global = g_slots_global_ptr.load(std::memory_order_acquire);
    if (!slots_global)
        return true;
    uint64_t slots_base = 0;
    if (!safe_read_bytes(reinterpret_cast<uint64_t>(slots_global), &slots_base, sizeof(slots_base)) ||
        slots_base == 0) {
        // Engine shutdown (`grcTextureStreamer_Shutdown` 0x143bde340) zeroes `g_texStreamMipSlots` at 0x143bde3ef.
        // Record explicitly so the stop summary never misleads with a silent 0.
        return TextureRegistry::instance().try_note_shutdown_audit_table_cleared();
    }
    auto reader = [](uint64_t slot_addr, uint64_t& out_tex) -> bool {
        return safe_read_bytes(slot_addr, &out_tex, sizeof(out_tex));
    };
    return TextureRegistry::instance().try_audit_against_slot_table(reinterpret_cast<const void*>(slots_base), 0,
                                                                    reader);
}

void streamed_texture_hooks_bind_for_test(const StreamedTextureHooksTestBindings& b) noexcept {
    host_tex_create_resume = b.create_resume;
    host_tex_commit_cap_resume = b.commit_cap_resume;
    host_tex_update_residency_resume = b.update_residency_resume;
    host_tex_read_into_resume = b.read_into_resume;
    host_tex_request_resume = b.request_resume;
    host_tex_publish_resume = b.publish_resume;
    host_tex_evict_resume = b.evict_resume;
    host_tex_retire_resume = b.retire_resume;
    host_tex_detach_resume = b.detach_resume;
    host_tex_load_pool_resume = b.load_pool_resume;
    g_slots_global_ptr.store(b.slots_ptr, std::memory_order_release);
    g_records_base.store(b.records_base, std::memory_order_release);
}

} // namespace host::app
