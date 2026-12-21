#include "gfx/textures/texture_registry.h"

#include "diag/diag.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace host::gfx::textures {

namespace {

thread_local ActiveViewContext g_tls_view_ctx{};

struct ActiveRetireContext {
    uint64_t texture_ptr = 0;
    uint8_t target_rank = 0;
    bool active = false;
};
thread_local ActiveRetireContext g_tls_retire_ctx{};

uint64_t effective_backing_bytes(const GameStreamLayout& layout, uint64_t supplied_bytes) noexcept {
    if (supplied_bytes != 0)
        return supplied_bytes;
    if (layout.total_bytes > layout.backing_offset)
        return uint64_t(layout.total_bytes - layout.backing_offset);
    return layout.total_bytes ? uint64_t(layout.total_bytes) : 4096ull;
}

} // namespace

GameStreamLayout GameStreamLayout::parse_raw(uint32_t layout_index, const void* raw_record) noexcept {
    GameStreamLayout out{};
    out.layout_index = layout_index;
    if (!raw_record)
        return out;
    const auto* p = static_cast<const uint8_t*>(raw_record);
    std::memcpy(&out.key_lo, p + 0x00, 4);
    std::memcpy(&out.mip_flags, p + 0x04, 4);
    std::memcpy(&out.desc, p + 0x08, sizeof(GameTextureDesc));
    std::memcpy(&out.total_tiles, p + 0x16, 2);
    std::memcpy(out.group_start_pages, p + 0x18, sizeof(out.group_start_pages));
    std::memcpy(out.group_page_counts, p + 0x20, sizeof(out.group_page_counts));
    std::memcpy(&out.slice_count, p + 0x28, 2);
    std::memcpy(&out.pages_per_slice, p + 0x2a, 2);
    std::memcpy(&out.total_bytes, p + 0x2c, 4);
    std::memcpy(&out.backing_offset, p + 0x30, 2);
    return out;
}

const char* mismatch_kind_name(MismatchKind kind) noexcept {
    switch (kind) {
    case MismatchKind::UnregisteredPublish:
        return "unregistered_publish";
    case MismatchKind::StorageUntaggedTtpf:
        return "storage_untagged_ttpf";
    case MismatchKind::StorageUntaggedStreamedPage:
        return "storage_untagged_streamed_page";
    case MismatchKind::StorageUnknownTag:
        return "storage_unknown_tag";
    case MismatchKind::RankMismatch:
        return "rank";
    case MismatchKind::VaMismatch:
        return "va";
    case MismatchKind::LifetimeMismatch:
        return "lifetime";
    case MismatchKind::DoubleDestroy:
        return "double_destroy";
    case MismatchKind::UnknownDestroy:
        return "unknown_destroy";
    case MismatchKind::SlotOverwrittenLive:
        return "slot_overwritten";
    case MismatchKind::LeakedAtShutdown:
        return "leaked_at_shutdown";
    case MismatchKind::Count:
        break;
    }
    return "unknown";
}

TextureRegistry& TextureRegistry::instance() noexcept {
    static TextureRegistry reg;
    return reg;
}

void TextureRegistry::reset() {
    os::CheckedLockGuard lk(mu_);
    live_.clear();
    slot_to_tex_.clear();
    in_flight_evicts_.clear();
    destroyed_gens_.clear();
    destroyed_order_.clear();
    backing_index_.clear();
    backing_index_count_.store(0, std::memory_order_release);
    stats_ = {};
    stats_.checking_mode = checking_.load(std::memory_order_relaxed);
    seq_ = 0;
    any_event_.store(false, std::memory_order_relaxed);
    g_tls_view_ctx = {};
    g_tls_retire_ctx = {};
}

void TextureRegistry::set_checking(bool enabled) noexcept {
    checking_.store(enabled, std::memory_order_relaxed);
    os::CheckedLockGuard lk(mu_);
    stats_.checking_mode = enabled;
}

void TextureRegistry::set_active_view_context(const ActiveViewContext& ctx) noexcept {
    g_tls_view_ctx = ctx;
}

void TextureRegistry::clear_active_view_context() noexcept {
    g_tls_view_ctx = {};
}

const ActiveViewContext& TextureRegistry::active_view_context() noexcept {
    return g_tls_view_ctx;
}

TextureRegistry::DiagReport TextureRegistry::record_mismatch_locked(MismatchKind kind, uint64_t addr, uint64_t caller,
                                                                    uint64_t detail_a, uint64_t detail_b) noexcept {
    // Emit first 4 occurrences per kind loudly via DIAG without spamming events.log on bursts.
    return stats_.mismatch_table.record(kind, addr, caller, detail_a, detail_b, /*emit_limit=*/4);
}

void TextureRegistry::emit_diag(const DiagReport& r) noexcept {
    if (!r.emit)
        return;
    DIAG(gpu_tex_registry_mismatch,
         "kind=%s addr=%#" PRIx64 " caller=%#" PRIx64 " detail_a=%#" PRIx64 " detail_b=%#" PRIx64,
         mismatch_kind_name(r.kind), r.address, r.caller, r.detail_a, r.detail_b);
}

void TextureRegistry::index_backing_locked(Entry& owner, uint64_t va, uint64_t bytes, DiagReport& out_alias_diag) {
    if (!va || !owner.texture_ptr)
        return;
    const uint64_t span_bytes = bytes ? bytes : 4096ull;
    const uint64_t end_va = (va <= UINT64_MAX - span_bytes) ? (va + span_bytes) : UINT64_MAX;
    auto it = backing_index_.find(va);
    if (it != backing_index_.end()) {
        if (it->second.texture_ptr == owner.texture_ptr) {
            // Idempotent set membership: keep exact span length (never widen past an allocated block or inflate a
            // refcount).
            it->second.end_va = end_va;
            owner.add_indexed_va(va);
            return;
        }
        // Another texture claims this base VA: flag if that prior owner is still live!
        const uint64_t prev_tex = it->second.texture_ptr;
        if (auto pit = live_.find(prev_tex); pit != live_.end()) {
            out_alias_diag =
                record_mismatch_locked(MismatchKind::VaMismatch, va, owner.texture_ptr, prev_tex, span_bytes);
            pit->second.remove_indexed_va(va);
        }
        it->second = BackingSpan{end_va, owner.texture_ptr};
        owner.add_indexed_va(va);
        return;
    }
    backing_index_.emplace(va, BackingSpan{end_va, owner.texture_ptr});
    owner.add_indexed_va(va);
    backing_index_count_.store(backing_index_.size(), std::memory_order_release);
}

void TextureRegistry::unindex_backing_locked(Entry& owner, uint64_t va) {
    if (!va)
        return;
    auto erase_exact = [&](uint64_t exact_va) HOST_REQUIRES(mu_) {
        auto it = backing_index_.find(exact_va);
        if (it != backing_index_.end() && it->second.texture_ptr == owner.texture_ptr) {
            backing_index_.erase(it);
            backing_index_count_.store(backing_index_.size(), std::memory_order_release);
        }
        owner.remove_indexed_va(exact_va);
    };

    if (owner.has_indexed_va(va)) {
        erase_exact(va);
        return;
    }

    // ApplyMipResidency masks old_va & ~0xffff on above-floor -> block downgrade swaps.
    const uint64_t aligned = va & ~0xffffull;
    uint64_t matched = 0;
    for (uint8_t i = 0; i < owner.indexed_va_count; ++i) {
        const uint64_t cand = owner.indexed_vas[i];
        if ((cand & ~0xffffull) == aligned && cand != owner.backing_gpu_va) {
            matched = cand;
            break;
        }
    }
    if (!matched) {
        for (uint64_t cand : owner.indexed_vas_overflow) {
            if ((cand & ~0xffffull) == aligned && cand != owner.backing_gpu_va) {
                matched = cand;
                break;
            }
        }
    }
    if (matched)
        erase_exact(matched);
}

void TextureRegistry::unindex_all_backings_locked(Entry& owner) {
    for (uint8_t i = 0; i < owner.indexed_va_count; ++i) {
        auto it = backing_index_.find(owner.indexed_vas[i]);
        if (it != backing_index_.end() && it->second.texture_ptr == owner.texture_ptr)
            backing_index_.erase(it);
    }
    owner.indexed_va_count = 0;
    for (uint64_t va : owner.indexed_vas_overflow) {
        auto it = backing_index_.find(va);
        if (it != backing_index_.end() && it->second.texture_ptr == owner.texture_ptr)
            backing_index_.erase(it);
    }
    owner.indexed_vas_overflow.clear();
    backing_index_count_.store(backing_index_.size(), std::memory_order_release);
}

bool TextureRegistry::find_backing_overlap(uint64_t gpu_va, uint64_t bytes, BackingMatch& out) const noexcept {
    out = {};
    if (!gpu_va || backing_index_count_.load(std::memory_order_acquire) == 0)
        return false;
    const uint64_t span = bytes ? bytes : 1ull;
    const uint64_t end_va = (UINT64_MAX - gpu_va < span) ? UINT64_MAX : (gpu_va + span);
    os::CheckedLockGuard lk(mu_);
    if (backing_index_.empty())
        return false;
    auto it = backing_index_.upper_bound(gpu_va);
    if (it != backing_index_.begin()) {
        auto prev = std::prev(it);
        if (prev->second.end_va > gpu_va && live_.find(prev->second.texture_ptr) != live_.end()) {
            out.texture_ptr = prev->second.texture_ptr;
            out.base_gpu_va = prev->first;
            out.bytes = prev->second.end_va - prev->first;
            return true;
        }
    }
    if (it != backing_index_.end() && it->first < end_va && live_.find(it->second.texture_ptr) != live_.end()) {
        out.texture_ptr = it->second.texture_ptr;
        out.base_gpu_va = it->first;
        out.bytes = it->second.end_va - it->first;
        return true;
    }
    return false;
}

bool TextureRegistry::was_recently_detached(uint64_t texture_ptr) const noexcept {
    if (!texture_ptr)
        return false;
    os::CheckedLockGuard lk(mu_);
    return destroyed_gens_.find(texture_ptr) != destroyed_gens_.end();
}

uint32_t TextureRegistry::generation_of(uint64_t texture_ptr) const noexcept {
    if (!texture_ptr)
        return 0;
    os::CheckedLockGuard lk(mu_);
    auto it = live_.find(texture_ptr);
    return (it != live_.end()) ? it->second.generation : 0u;
}

uint64_t TextureRegistry::find_backing_owner_locked(uint64_t va) const noexcept {
    if (!va || backing_index_.empty())
        return 0;
    auto it = backing_index_.upper_bound(va);
    if (it == backing_index_.begin())
        return 0;
    --it;
    if (va >= it->first && va < it->second.end_va) {
        const uint64_t owner = it->second.texture_ptr;
        if (live_.find(owner) != live_.end())
            return owner;
    }
    return 0;
}

void TextureRegistry::record_destroyed_gen_locked(uint64_t texture_ptr, uint32_t gen) {
    auto [it, inserted] = destroyed_gens_.emplace(texture_ptr, gen);
    if (!inserted) {
        it->second = gen;
        return;
    }
    destroyed_order_.push_back(texture_ptr);
    while (destroyed_gens_.size() > kMaxDestroyedGens && !destroyed_order_.empty()) {
        const uint64_t oldest = destroyed_order_.front();
        destroyed_order_.pop_front();
        destroyed_gens_.erase(oldest);
    }
}

void TextureRegistry::on_create(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                const GameStreamLayout& layout, uint64_t persistent_desc_handle,
                                uint64_t initial_backing_gpu_va, uint64_t initial_backing_bytes, CreateSource source) {
    if (!texture_ptr)
        return;
    DiagReport diag_slot{};
    DiagReport diag_dup{};
    DiagReport diag_alias{};
    uint32_t created_gen = 1u;
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        if (source == CreateSource::AddMipSlotRefs)
            ++stats_.created_add_slot_refs;
        else
            ++stats_.created_enqueue_reads;

        if (slot_index != 0) {
            auto sit = slot_to_tex_.find(slot_index);
            if (sit != slot_to_tex_.end() && sit->second != texture_ptr) {
                const uint64_t old_tex = sit->second;
                if (live_.find(old_tex) != live_.end() && in_flight_evicts_.find(old_tex) == in_flight_evicts_.end()) {
                    diag_slot = record_mismatch_locked(MismatchKind::SlotOverwrittenLive, old_tex, texture_ptr,
                                                       slot_index, layout.layout_index);
                }
            }
        }

        auto lit = live_.find(texture_ptr);
        if (lit != live_.end()) {
            // Suppress LifetimeMismatch when a concurrent EvictMips already released `texture_ptr` (0x1443c4f5f)
            // and AddMipSlotRefs reused the address before `on_evict_complete` ran (Window-1 ABA).
            if (in_flight_evicts_.find(texture_ptr) == in_flight_evicts_.end()) {
                diag_dup = record_mismatch_locked(MismatchKind::LifetimeMismatch, texture_ptr, handle_ptr, slot_index,
                                                  static_cast<uint64_t>(source));
            }
            Entry& e = lit->second;
            unindex_all_backings_locked(e);
            if (e.slot_index != 0 && e.slot_index != slot_index) {
                auto old_sit = slot_to_tex_.find(e.slot_index);
                if (old_sit != slot_to_tex_.end() && old_sit->second == texture_ptr)
                    slot_to_tex_.erase(old_sit);
            }
            ++e.generation;
            created_gen = e.generation;
            e.handle_ptr = handle_ptr;
            e.slot_index = slot_index;
            e.layout_index = layout.layout_index;
            e.layout = layout;
            e.persistent_desc_handle = persistent_desc_handle;
            e.backing_gpu_va = initial_backing_gpu_va;
            e.backing_bytes = initial_backing_gpu_va ? effective_backing_bytes(layout, initial_backing_bytes) : 0;
            e.requested_rank = 0;
            e.completed_rank = 0;
            e.cap_rank = 0;
            e.published_min_mip = 0xff;
            e.arrived_group_mask = 0;
            e.pending_count = 0;
            e.retiring_count = 0;
            e.push_history({RankEventKind::Create, 0, 0, 0, 0xff, 0xff, initial_backing_gpu_va, ++seq_});
            if (initial_backing_gpu_va)
                index_backing_locked(e, initial_backing_gpu_va, e.backing_bytes, diag_alias);
            if (slot_index != 0)
                slot_to_tex_[slot_index] = texture_ptr;
        } else {
            Entry e{};
            e.texture_ptr = texture_ptr;
            e.handle_ptr = handle_ptr;
            e.persistent_desc_handle = persistent_desc_handle;
            e.backing_gpu_va = initial_backing_gpu_va;
            e.backing_bytes = initial_backing_gpu_va ? effective_backing_bytes(layout, initial_backing_bytes) : 0;
            e.layout_index = layout.layout_index;
            e.slot_index = slot_index;
            e.layout = layout;
            e.alive = true;
            if (auto dit = destroyed_gens_.find(texture_ptr); dit != destroyed_gens_.end()) {
                e.generation = dit->second + 1u;
                destroyed_gens_.erase(dit);
            } else {
                e.generation = 1u;
            }
            created_gen = e.generation;
            e.push_history({RankEventKind::Create, 0, 0, 0, 0xff, 0xff, initial_backing_gpu_va, ++seq_});
            auto [ins_it, _] = live_.emplace(texture_ptr, std::move(e));
            if (initial_backing_gpu_va)
                index_backing_locked(ins_it->second, initial_backing_gpu_va, ins_it->second.backing_bytes, diag_alias);
            if (slot_index != 0)
                slot_to_tex_[slot_index] = texture_ptr;
            stats_.live_now = live_.size();
            stats_.peak_live = std::max(stats_.peak_live, stats_.live_now);
        }
    }
    emit_diag(diag_slot);
    emit_diag(diag_dup);
    emit_diag(diag_alias);
    if (TextureRegistryBackend* b = backend_.load(std::memory_order_acquire))
        b->on_texture_create(texture_ptr, created_gen, layout, initial_backing_gpu_va);
}

void TextureRegistry::on_request(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                 const GameStreamLayout& layout, uint8_t cur_rank, uint8_t target_rank,
                                 uint64_t new_backing_gpu_va, uint64_t new_backing_bytes, bool is_temp_replacement_tex,
                                 bool is_downgrade_read) {
    if (!texture_ptr)
        return;
    DiagReport diag{};
    DiagReport diag_alias{};
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        ++stats_.requests_total;
        if (is_downgrade_read)
            ++stats_.requests_downgrade_read;
        else if (target_rank > layout.floor_rank())
            ++stats_.requests_page_path;
        else
            ++stats_.requests_block_path;

        auto it = live_.find(texture_ptr);
        if (it == live_.end()) {
            diag = record_mismatch_locked(MismatchKind::LifetimeMismatch, texture_ptr, handle_ptr, slot_index,
                                          (uint64_t(cur_rank) << 8) | target_rank);
        } else {
            Entry& e = it->second;
            e.requested_rank = target_rank;
            // Use the exact GPU allocation size for target_rank (for block-path <= floor_rank, CreateTextureOnBlock
            // allocates RoundBlockBytes(group_bytes) while storing layout.total_bytes on grcTexture for SRV sizing).
            const uint64_t rank_alloc_bytes = e.layout.backing_alloc_bytes_for_rank(target_rank);
            const uint64_t bytes =
                rank_alloc_bytes ? rank_alloc_bytes : effective_backing_bytes(e.layout, new_backing_bytes);
            if (is_temp_replacement_tex && new_backing_gpu_va != 0) {
                // EnqueueMipReads calls grcTexture_ReplaceBacking(slot->texture, temp_tex) immediately.
                if (e.backing_gpu_va && e.backing_gpu_va != new_backing_gpu_va)
                    unindex_backing_locked(e, e.backing_gpu_va);
                e.backing_gpu_va = new_backing_gpu_va;
                e.backing_bytes = bytes;
                index_backing_locked(e, new_backing_gpu_va, bytes, diag_alias);
            } else if (new_backing_gpu_va != 0 && new_backing_gpu_va != e.backing_gpu_va) {
                if (e.pending_count < e.pending_backings.size()) {
                    e.pending_backings[e.pending_count++] = {new_backing_gpu_va, bytes};
                } else {
                    e.pending_backings[e.pending_backings.size() - 1] = {new_backing_gpu_va, bytes};
                }
                index_backing_locked(e, new_backing_gpu_va, bytes, diag_alias);
            }
            if (is_downgrade_read) {
                // UpdateResidency 0x140122f2f writes slot->completed_mip_rank = target_rank right after ReadInto.
                e.completed_rank = target_rank;
            }
            const uint8_t grp = e.layout.group_for_rank(target_rank);
            e.push_history({RankEventKind::Request, cur_rank, target_rank, e.cap_rank, grp, grp,
                            new_backing_gpu_va ? new_backing_gpu_va : e.backing_gpu_va, ++seq_});
        }
    }
    emit_diag(diag);
    emit_diag(diag_alias);
    if (TextureRegistryBackend* b = backend_.load(std::memory_order_acquire))
        b->on_texture_request(texture_ptr, layout, cur_rank, target_rank, new_backing_gpu_va, is_downgrade_read);
}

void TextureRegistry::on_commit_cap(uint64_t texture_ptr, uint16_t slot_index, uint8_t new_cap_rank) {
    if (!texture_ptr)
        return;
    DiagReport diag{};
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        ++stats_.commit_cap_updates;
        auto it = live_.find(texture_ptr);
        if (it == live_.end()) {
            diag = record_mismatch_locked(MismatchKind::LifetimeMismatch, texture_ptr, 0, slot_index, new_cap_rank);
        } else {
            Entry& e = it->second;
            const uint8_t old_cap = e.cap_rank;
            e.cap_rank = new_cap_rank;
            e.push_history(
                {RankEventKind::CommitCap, old_cap, new_cap_rank, new_cap_rank, 0xff, 0xff, e.backing_gpu_va, ++seq_});
        }
    }
    emit_diag(diag);
}

void TextureRegistry::on_mip_residency(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                       uint32_t layout_index, uint64_t old_gpu_va, uint64_t res_gpu_va,
                                       uint64_t res_bytes, uint8_t from_rank, uint8_t to_rank, uint8_t completed_rank,
                                       uint8_t cap_rank) {
    if (!texture_ptr)
        return;
    DiagReport diag_life{};
    DiagReport diag_va{};
    DiagReport diag_rank{};
    DiagReport diag_alias{};
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        ++stats_.mip_residency_crosschecks;

        auto it = live_.find(texture_ptr);
        if (it == live_.end()) {
            diag_life = record_mismatch_locked(MismatchKind::LifetimeMismatch, texture_ptr, handle_ptr, slot_index,
                                               layout_index);
        } else {
            Entry& e = it->second;
            if (e.layout_index != layout_index ||
                (e.slot_index != 0 && slot_index != 0 && e.slot_index != slot_index)) {
                diag_life = record_mismatch_locked(MismatchKind::LifetimeMismatch, texture_ptr, handle_ptr,
                                                   (uint64_t(e.slot_index) << 32) | e.layout_index,
                                                   (uint64_t(slot_index) << 32) | layout_index);
            }

            if (old_gpu_va != 0) {
                // Backing-swap path in ApplyMipResidency (0x1443c4cb4 / 0x1443c4cfa).
                bool matched_pending = (res_gpu_va == e.backing_gpu_va);
                for (uint8_t i = 0; i < e.pending_count; ++i) {
                    if (e.pending_backings[i].gpu_va == res_gpu_va) {
                        matched_pending = true;
                        for (uint8_t j = i + 1; j < e.pending_count; ++j)
                            e.pending_backings[j - 1] = e.pending_backings[j];
                        --e.pending_count;
                        break;
                    }
                }
                if (!matched_pending && res_gpu_va != 0) {
                    diag_va = record_mismatch_locked(MismatchKind::VaMismatch, texture_ptr, res_gpu_va,
                                                     e.backing_gpu_va, old_gpu_va);
                }
                if (e.backing_gpu_va != 0 && old_gpu_va != e.backing_gpu_va &&
                    old_gpu_va != (e.backing_gpu_va & ~0xffffull)) {
                    if (!diag_va.emit) {
                        diag_va = record_mismatch_locked(MismatchKind::VaMismatch, texture_ptr, old_gpu_va,
                                                         e.backing_gpu_va, res_gpu_va);
                    }
                }
                // Keep retiring backing indexed until RetirePreviousBacking frees it.
                if (e.backing_gpu_va != 0 && e.backing_gpu_va != res_gpu_va &&
                    e.retiring_count < e.retiring_backings.size()) {
                    e.retiring_backings[e.retiring_count++] = {e.backing_gpu_va, e.backing_bytes};
                }
                e.backing_gpu_va = res_gpu_va;
                const uint64_t rank_alloc_bytes = e.layout.backing_alloc_bytes_for_rank(to_rank);
                e.backing_bytes = rank_alloc_bytes ? rank_alloc_bytes : effective_backing_bytes(e.layout, res_bytes);
                if (res_gpu_va)
                    index_backing_locked(e, res_gpu_va, e.backing_bytes, diag_alias);
            } else {
                // Status-only path: ApplyMipResidency set completed_mip_rank = to_rank.
                if (e.backing_gpu_va != 0 && res_gpu_va != 0 && res_gpu_va != e.backing_gpu_va) {
                    diag_va =
                        record_mismatch_locked(MismatchKind::VaMismatch, texture_ptr, res_gpu_va, e.backing_gpu_va, 0);
                }
                if (completed_rank != to_rank) {
                    diag_rank = record_mismatch_locked(MismatchKind::RankMismatch, texture_ptr, handle_ptr, to_rank,
                                                       completed_rank);
                }
                if (res_gpu_va) {
                    e.backing_gpu_va = res_gpu_va;
                    const uint64_t rank_alloc_bytes = e.layout.backing_alloc_bytes_for_rank(to_rank);
                    e.backing_bytes =
                        rank_alloc_bytes ? rank_alloc_bytes : effective_backing_bytes(e.layout, res_bytes);
                    index_backing_locked(e, res_gpu_va, e.backing_bytes, diag_alias);
                }
            }

            e.completed_rank = completed_rank;
            e.cap_rank = cap_rank;
            e.push_history(
                {RankEventKind::ApplyResidency, from_rank, completed_rank, cap_rank, 0xff, 0xff, res_gpu_va, ++seq_});
        }
    }
    emit_diag(diag_life);
    emit_diag(diag_va);
    emit_diag(diag_rank);
    emit_diag(diag_alias);
    if (TextureRegistryBackend* b = backend_.load(std::memory_order_acquire))
        b->on_texture_residency(texture_ptr, old_gpu_va, res_gpu_va, completed_rank, cap_rank);
}

ActiveViewContext TextureRegistry::on_publish_enter(uint64_t texture_ptr, uint64_t view_ptr, uint64_t desc_handle,
                                                    uint32_t min_mip, uint64_t current_backing_gpu_va) {
    const ActiveViewContext prev = g_tls_view_ctx;
    ActiveViewContext ctx{};
    ctx.kind = ActiveViewContext::Kind::Publish;
    ctx.texture_ptr = texture_ptr;
    ctx.view_ptr = view_ptr;
    ctx.desc_handle = desc_handle;
    ctx.min_mip = min_mip;

    const bool from_retire = g_tls_retire_ctx.active && g_tls_retire_ctx.texture_ptr == texture_ptr;
    const uint8_t retire_target_rank = g_tls_retire_ctx.target_rank;

    DiagReport diag_unreg{};
    DiagReport diag_rank{};
    DiagReport diag_va{};
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        ++stats_.publish_views;

        auto it = live_.find(texture_ptr);
        if (it == live_.end()) {
            diag_unreg = record_mismatch_locked(MismatchKind::UnregisteredPublish, texture_ptr, desc_handle, min_mip,
                                                current_backing_gpu_va);
        } else {
            Entry& e = it->second;
            if (from_retire) {
                // RetirePreviousBacking only invokes RebindSlotSrv on this thread after its atomic
                // `lock dec slot->lock_flag` hit 0 and it wrote completed_mip_rank = cap = target_rank.
                e.completed_rank = retire_target_rank;
                e.cap_rank = retire_target_rank;
            }
            const uint32_t eff_min_mip =
                (min_mip == 0xfu) ? (e.layout.desc.mip_count > 0 ? uint32_t(e.layout.desc.mip_count - 1u) : 0u)
                                  : min_mip;
            ctx.min_mip = eff_min_mip;

            const uint8_t eff_rank = std::min(e.completed_rank, e.cap_rank);
            const uint32_t expected_min_mip = e.layout.min_mip_for_rank(eff_rank);
            if (eff_min_mip != expected_min_mip) {
                diag_rank = record_mismatch_locked(MismatchKind::RankMismatch, texture_ptr, desc_handle,
                                                   expected_min_mip, eff_min_mip);
            }
            if (current_backing_gpu_va != 0 && e.backing_gpu_va != 0 && current_backing_gpu_va != e.backing_gpu_va) {
                diag_va = record_mismatch_locked(MismatchKind::VaMismatch, texture_ptr, desc_handle, e.backing_gpu_va,
                                                 current_backing_gpu_va);
            }
            if (desc_handle)
                e.persistent_desc_handle = desc_handle;
            e.published_min_mip = static_cast<uint8_t>(std::min<uint32_t>(eff_min_mip, 0xffu));
            e.push_history({RankEventKind::Publish, e.completed_rank, static_cast<uint8_t>(eff_min_mip), e.cap_rank,
                            0xff, 0xff, current_backing_gpu_va, ++seq_});
        }
    }
    set_active_view_context(ctx);
    emit_diag(diag_unreg);
    emit_diag(diag_rank);
    emit_diag(diag_va);
    return prev;
}

void TextureRegistry::on_publish_exit(const ActiveViewContext& prev) noexcept {
    set_active_view_context(prev);
}

uint32_t TextureRegistry::on_evict_enter(uint64_t old_texture_ptr) noexcept {
    if (!old_texture_ptr)
        return 0;
    os::CheckedLockGuard lk(mu_);
    ++in_flight_evicts_[old_texture_ptr];
    auto it = live_.find(old_texture_ptr);
    return (it != live_.end()) ? it->second.generation : 0u;
}

void TextureRegistry::on_evict_complete(uint64_t old_texture_ptr, uint64_t new_texture_ptr, uint64_t handle_ptr,
                                        uint16_t slot_index, uint8_t cur_rank, uint8_t target_rank,
                                        uint8_t post_completed_rank, uint8_t post_cap_rank,
                                        uint64_t post_backing_gpu_va, uint32_t expected_generation) {
    if (!old_texture_ptr)
        return;
    DiagReport diag{};
    bool notify_backend = true;
    uint64_t backend_new_tex = new_texture_ptr;
    uint32_t backend_expected_gen = expected_generation;
    {
        os::CheckedLockGuard lk(mu_);
        if (auto eit = in_flight_evicts_.find(old_texture_ptr); eit != in_flight_evicts_.end()) {
            if (--eit->second == 0)
                in_flight_evicts_.erase(eit);
        }
        any_event_.store(true, std::memory_order_relaxed);
        ++stats_.evicts_total;

        // EvictMips either keeps old_texture_ptr in the slot or releases it and zeroes slot->texture (0x1443c4f64).
        // If another thread concurrently placed a different texture in the same slot after EvictMips zeroed it,
        // old_texture_ptr was still destroyed.
        const bool old_was_released = (new_texture_ptr == 0 || new_texture_ptr != old_texture_ptr);
        if (old_was_released) {
            backend_new_tex = 0;
            auto it = live_.find(old_texture_ptr);
            if (it != live_.end()) {
                const bool gen_mismatch =
                    (expected_generation != kAnyGeneration && it->second.generation != expected_generation);
                const bool slot_mismatch =
                    (slot_index != 0 && it->second.slot_index != 0 && it->second.slot_index != slot_index);
                if (gen_mismatch || slot_mismatch) {
                    // ABA pointer-reuse guard: a concurrent AddMipSlotRefs reused old_texture_ptr's address between
                    // grcTexture_Release (0x1443c4f5f) and on_evict_complete. Do not destroy the new entry or notify
                    // the backend to detach it.
                    notify_backend = false;
                } else {
                    backend_expected_gen = it->second.generation;
                    destroy_entry_locked(old_texture_ptr, handle_ptr, slot_index, DestroySource::EvictMips, diag);
                }
            } else {
                if (expected_generation == 0)
                    notify_backend = false;
                destroy_entry_locked(old_texture_ptr, handle_ptr, slot_index, DestroySource::EvictMips, diag);
            }
        } else {
            auto it = live_.find(old_texture_ptr);
            if (it == live_.end()) {
                if (expected_generation == 0)
                    notify_backend = false;
                diag = record_mismatch_locked(MismatchKind::LifetimeMismatch, old_texture_ptr, handle_ptr, slot_index,
                                              (uint64_t(cur_rank) << 8) | target_rank);
            } else if (expected_generation != kAnyGeneration && it->second.generation != expected_generation) {
                // Same pointer and same slot were concurrently released and recreated; leave the new entry untouched.
                notify_backend = false;
            } else {
                Entry& e = it->second;
                backend_expected_gen = e.generation;
                if (target_rank == 0) {
                    if (e.backing_gpu_va) {
                        unindex_backing_locked(e, e.backing_gpu_va);
                        e.backing_gpu_va = 0;
                        e.backing_bytes = 0;
                    }
                    e.arrived_group_mask = 0;
                } else {
                    const uint8_t keep_group = e.layout.group_for_rank(target_rank);
                    if (keep_group < 4) {
                        // Evict finer groups (group index < keep_group).
                        const uint8_t keep_mask = static_cast<uint8_t>(0xffu << keep_group);
                        e.arrived_group_mask &= keep_mask;
                    }
                    if (post_backing_gpu_va == 0 && e.backing_gpu_va != 0) {
                        unindex_backing_locked(e, e.backing_gpu_va);
                        e.backing_gpu_va = 0;
                        e.backing_bytes = 0;
                    }
                }
                e.completed_rank = post_completed_rank;
                e.cap_rank = post_cap_rank;
                e.push_history(
                    {RankEventKind::Evict, cur_rank, target_rank, post_cap_rank, 0xff, 0xff, e.backing_gpu_va, ++seq_});
            }
        }
    }
    emit_diag(diag);
    if (notify_backend) {
        if (TextureRegistryBackend* b = backend_.load(std::memory_order_acquire)) {
            b->on_texture_evict(old_texture_ptr, backend_new_tex, cur_rank, target_rank, post_completed_rank,
                                post_cap_rank, post_backing_gpu_va, backend_expected_gen);
        }
    }
}

void TextureRegistry::on_retire_enter(uint64_t texture_ptr, uint8_t target_rank) noexcept {
    g_tls_retire_ctx.texture_ptr = texture_ptr;
    g_tls_retire_ctx.target_rank = target_rank;
    g_tls_retire_ctx.active = (texture_ptr != 0);
}

void TextureRegistry::on_retire_complete(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                         uint8_t cur_rank, uint8_t target_rank, uint8_t post_completed_rank,
                                         uint8_t post_cap_rank, uint64_t retired_backing_gpu_va) {
    g_tls_retire_ctx = {};
    if (cur_rank == 0)
        return; // RetirePreviousBacking immediately returns when (packed & 7) == 0.
    DiagReport diag{};
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        ++stats_.retires_total;

        if (!texture_ptr)
            return;
        auto it = live_.find(texture_ptr);
        if (it == live_.end()) {
            diag = record_mismatch_locked(MismatchKind::LifetimeMismatch, texture_ptr, handle_ptr, slot_index,
                                          (uint64_t(cur_rank) << 8) | target_rank);
        } else {
            Entry& e = it->second;
            const uint8_t floor = e.layout.floor_rank();
            if (cur_rank > floor && target_rank > floor)
                return; // No-op branch in RetirePreviousBacking (0x140121ccd..0x140121cd6).

            e.completed_rank = post_completed_rank;
            e.cap_rank = post_cap_rank;

            if (retired_backing_gpu_va != 0) {
                for (uint8_t i = 0; i < e.retiring_count; ++i) {
                    const uint64_t rva = e.retiring_backings[i].gpu_va;
                    if (rva == retired_backing_gpu_va || (rva & ~0xffffull) == retired_backing_gpu_va) {
                        if (rva != e.backing_gpu_va)
                            unindex_backing_locked(e, rva);
                        for (uint8_t j = i + 1; j < e.retiring_count; ++j)
                            e.retiring_backings[j - 1] = e.retiring_backings[j];
                        --e.retiring_count;
                        break;
                    }
                }
                if (retired_backing_gpu_va != e.backing_gpu_va)
                    unindex_backing_locked(e, retired_backing_gpu_va);
            }
            e.push_history({RankEventKind::Retire, cur_rank, post_completed_rank, post_cap_rank, 0xff, 0xff,
                            retired_backing_gpu_va, ++seq_});
        }
    }
    emit_diag(diag);
}

void TextureRegistry::destroy_entry_locked(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                           DestroySource source, DiagReport& out_diag) {
    if (source == DestroySource::DetachSlotTexture)
        ++stats_.destroyed_detach;
    else
        ++stats_.destroyed_evict;

    auto it = live_.find(texture_ptr);
    if (it == live_.end()) {
        if (destroyed_gens_.find(texture_ptr) != destroyed_gens_.end()) {
            out_diag = record_mismatch_locked(MismatchKind::DoubleDestroy, texture_ptr, handle_ptr, slot_index,
                                              static_cast<uint64_t>(source));
        } else {
            out_diag = record_mismatch_locked(MismatchKind::UnknownDestroy, texture_ptr, handle_ptr, slot_index,
                                              static_cast<uint64_t>(source));
        }
        return;
    }

    Entry& e = it->second;
    unindex_all_backings_locked(e);

    if (e.slot_index != 0) {
        auto sit = slot_to_tex_.find(e.slot_index);
        if (sit != slot_to_tex_.end() && sit->second == texture_ptr)
            slot_to_tex_.erase(sit);
    }
    record_destroyed_gen_locked(texture_ptr, e.generation);
    live_.erase(it);
    stats_.live_now = live_.size();
}

void TextureRegistry::on_detach(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index) {
    if (!texture_ptr)
        return;
    DiagReport diag{};
    {
        os::CheckedLockGuard lk(mu_);
        any_event_.store(true, std::memory_order_relaxed);
        destroy_entry_locked(texture_ptr, handle_ptr, slot_index, DestroySource::DetachSlotTexture, diag);
    }
    emit_diag(diag);
    if (TextureRegistryBackend* b = backend_.load(std::memory_order_acquire))
        b->on_texture_detach(texture_ptr);
}

void TextureRegistry::on_storage_completed(const host::storage::StorageRequestCompletedInfo& info) {
    const bool tagged = info.tag.valid();
    if (!tagged && !checking_.load(std::memory_order_relaxed))
        return;

    const bool is_ttpf = info.is_ttpf;
    if (!tagged && !is_ttpf && !any_event_.load(std::memory_order_relaxed))
        return;

    DiagReport diag{};
    {
        os::CheckedLockGuard lk(mu_);
        if (is_ttpf)
            ++stats_.storage_completed_ttpf;

        if (info.tag.is_catalog_read && !info.is_physical_pages) {
            ++stats_.storage_ttpf_catalog;
        } else if (tagged && !info.tag.is_catalog_read) {
            ++stats_.storage_tagged_reqs;
            stats_.storage_tagged_bytes += info.dest_size;
            ++stats_.storage_completed_tagged;

            auto it = live_.find(info.tag.texture_ptr);
            if (it == live_.end()) {
                diag = record_mismatch_locked(MismatchKind::StorageUnknownTag, info.tag.texture_ptr,
                                              info.tag.handle_ptr, info.tag.layout_index, info.tag.group_first);
            } else {
                Entry& e = it->second;
                if (info.hresult >= 0 && info.tag.group_first < 4 && info.tag.group_last < 4) {
                    const uint8_t lo = std::min(info.tag.group_first, info.tag.group_last);
                    const uint8_t hi = std::max(info.tag.group_first, info.tag.group_last);
                    for (uint8_t g = lo; g <= hi; ++g)
                        e.arrived_group_mask |= static_cast<uint8_t>(1u << g);
                }
                e.push_history({RankEventKind::StorageArrived, e.completed_rank, info.tag.target_rank, e.cap_rank,
                                info.tag.group_first, info.tag.group_last, info.tag.backing_gpu_va, ++seq_});
            }
        } else if (is_ttpf) {
            const uint64_t dst_id =
                (info.is_physical_pages && info.frame_ids && info.frame_count > 0) ? info.frame_ids[0] : info.dest_va;
            diag = record_mismatch_locked(MismatchKind::StorageUntaggedTtpf, dst_id, info.file_offset, info.dest_size,
                                          info.is_physical_pages ? 1ull : 0ull);
        } else if (!info.is_physical_pages && info.dest_va != 0) {
            ++stats_.storage_checked_untagged_va;
            const uint64_t owner = find_backing_owner_locked(info.dest_va);
            if (owner != 0) {
                diag = record_mismatch_locked(MismatchKind::StorageUntaggedStreamedPage, info.dest_va, info.file_offset,
                                              info.dest_size, owner);
            }
        }
    }
    emit_diag(diag);
}

void TextureRegistry::audit_against_slot_table_locked(const void* slots_base, uint32_t slot_table_entries,
                                                      const SlotReadFn& safe_reader, DiagReport& first_diag) {
    const uint64_t base_addr = reinterpret_cast<uint64_t>(slots_base);
    for (const auto& [tex_ptr, e] : live_) {
        if (e.slot_index == 0)
            continue;
        if (slot_table_entries != 0 && e.slot_index >= slot_table_entries)
            continue;
        const uint64_t slot_addr = base_addr + uint64_t(e.slot_index) * 16u;
        uint64_t actual_tex = 0;
        if (safe_reader) {
            if (!safe_reader(slot_addr, actual_tex)) {
                stats_.shutdown_audit_table_cleared = true;
                break;
            }
        } else {
            std::memcpy(&actual_tex, reinterpret_cast<const void*>(slot_addr), sizeof(actual_tex));
        }
        ++stats_.checked_shutdown_slots;
        if (actual_tex != tex_ptr) {
            DiagReport r = record_mismatch_locked(MismatchKind::LeakedAtShutdown, tex_ptr, e.slot_index, actual_tex,
                                                  e.layout_index);
            if (!first_diag.emit && r.emit)
                first_diag = r;
        }
    }
}

void TextureRegistry::audit_against_slot_table(const void* slots_base, uint32_t slot_table_entries,
                                               const SlotReadFn& safe_reader) {
    if (!slots_base)
        return;
    DiagReport first_diag{};
    {
        os::CheckedLockGuard lk(mu_);
        audit_against_slot_table_locked(slots_base, slot_table_entries, safe_reader, first_diag);
    }
    emit_diag(first_diag);
}

bool TextureRegistry::try_audit_against_slot_table(const void* slots_base, uint32_t slot_table_entries,
                                                   const SlotReadFn& safe_reader) {
    if (!slots_base)
        return true;
    DiagReport first_diag{};
    {
        if (!mu_.try_lock())
            return false;
        os::CheckedUniqueLock lk(mu_, std::adopt_lock);
        audit_against_slot_table_locked(slots_base, slot_table_entries, safe_reader, first_diag);
    }
    emit_diag(first_diag);
    return true;
}

void TextureRegistry::note_shutdown_audit_table_cleared() {
    os::CheckedLockGuard lk(mu_);
    stats_.shutdown_audit_table_cleared = true;
}

bool TextureRegistry::try_note_shutdown_audit_table_cleared() {
    if (!mu_.try_lock())
        return false;
    os::CheckedUniqueLock lk(mu_, std::adopt_lock);
    stats_.shutdown_audit_table_cleared = true;
    return true;
}

bool TextureRegistry::lookup(uint64_t texture_ptr, StreamedTextureSnapshot& out) const {
    os::CheckedLockGuard lk(mu_);
    auto it = live_.find(texture_ptr);
    if (it == live_.end())
        return false;
    const Entry& e = it->second;
    out.texture_ptr = e.texture_ptr;
    out.handle_ptr = e.handle_ptr;
    out.persistent_desc_handle = e.persistent_desc_handle;
    out.backing_gpu_va = e.backing_gpu_va;
    out.backing_bytes = e.backing_bytes;
    out.layout_index = e.layout_index;
    out.slot_index = e.slot_index;
    out.requested_rank = e.requested_rank;
    out.completed_rank = e.completed_rank;
    out.cap_rank = e.cap_rank;
    out.published_min_mip = e.published_min_mip;
    out.arrived_group_mask = e.arrived_group_mask;
    out.alive = e.alive;
    out.generation = e.generation;
    out.layout = e.layout;
    out.history_count = e.history_count;
    // Copy history oldest -> newest.
    const uint32_t start = (e.history_count == e.history.size()) ? e.history_head : 0u;
    for (uint32_t i = 0; i < e.history_count; ++i) {
        out.history[i] = e.history[(start + i) % e.history.size()];
    }
    return true;
}

size_t TextureRegistry::backing_index_size() const {
    os::CheckedLockGuard lk(mu_);
    return backing_index_.size();
}

size_t TextureRegistry::destroyed_gens_size() const {
    os::CheckedLockGuard lk(mu_);
    return destroyed_gens_.size();
}

TextureRegistryStats TextureRegistry::stats() const {
    os::CheckedLockGuard lk(mu_);
    return stats_;
}

bool TextureRegistry::try_stats(TextureRegistryStats& out) const {
    if (!mu_.try_lock())
        return false;
    os::CheckedUniqueLock lk(mu_, std::adopt_lock);
    out = stats_;
    return true;
}

std::string TextureRegistry::format_stop_summary_from_stats(const TextureRegistryStats& s) {
    const uint64_t total_created = s.created_add_slot_refs + s.created_enqueue_reads;
    const uint64_t total_destroyed = s.destroyed_detach + s.destroyed_evict;
    const uint64_t total_mm = s.total_mismatches();
    if (!total_created && !s.requests_total && !s.publish_views && !s.storage_completed_ttpf && !total_mm)
        return {};

    char buf[1024];
    std::snprintf(
        buf, sizeof buf,
        "texture registry (checking=%u): created=%" PRIu64 " (slot_refs=%" PRIu64 " enqueue=%" PRIu64
        ") destroyed=%" PRIu64 " (detach=%" PRIu64 " evict=%" PRIu64 ") live=%" PRIu64 " (peak=%" PRIu64
        ") reqs=%" PRIu64 " (page=%" PRIu64 " block=%" PRIu64 " dg_read=%" PRIu64 ") checks[storage_ttpf=%" PRIu64
        " storage_tagged=%" PRIu64 " (%.1f MiB) storage_ttpf_catalog=%" PRIu64 " storage_untagged_va=%" PRIu64
        " publish_views=%" PRIu64 " mip_xcheck=%" PRIu64 " cap=%" PRIu64 " evict=%" PRIu64 " retire=%" PRIu64
        " shutdown_slots=%" PRIu64 "%s] mismatches=%" PRIu64,
        s.checking_mode ? 1u : 0u, total_created, s.created_add_slot_refs, s.created_enqueue_reads, total_destroyed,
        s.destroyed_detach, s.destroyed_evict, s.live_now, s.peak_live, s.requests_total, s.requests_page_path,
        s.requests_block_path, s.requests_downgrade_read, s.storage_completed_ttpf, s.storage_completed_tagged,
        s.storage_tagged_bytes / 1048576.0, s.storage_ttpf_catalog, s.storage_checked_untagged_va, s.publish_views,
        s.mip_residency_crosschecks, s.commit_cap_updates, s.evicts_total, s.retires_total, s.checked_shutdown_slots,
        s.shutdown_audit_table_cleared ? " table_cleared=1" : "", total_mm);

    std::string out(buf);
    if (total_mm > 0)
        out += s.mismatch_table.format_offender_lines(&mismatch_kind_name);
    return out;
}

std::string TextureRegistry::format_stop_summary() const {
    return format_stop_summary_from_stats(stats());
}

bool TextureRegistry::try_format_stop_summary(std::string& out) const {
    TextureRegistryStats s{};
    if (!try_stats(s))
        return false;
    out = format_stop_summary_from_stats(s);
    return true;
}

} // namespace host::gfx::textures
