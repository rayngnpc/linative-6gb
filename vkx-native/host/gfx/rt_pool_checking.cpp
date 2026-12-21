#include "gfx/rt_pool_checking.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "diag/diag.h"
#include "gfx/fssm_used_resources.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/root_args.h"
#include "gfx/rt_registry.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_resources.h"

namespace host::gfx {

namespace {

// Checking-only descriptor/root slot decoded from FSSM XBSC_UsedResourceInfo.
enum class PoolSlotKind : uint8_t {
    ImageSrv = 0,
    ImageUav = 1,
    BufferUav = 2,
    RootBufferUav = 3,
    BufferRead = 4, // 4-dword V# buffer SRV/CBV for Range E suffix checking (not counted as pool image scan)
};

struct PoolUsedSlot {
    uint16_t param = 0;
    uint16_t count = 1;
    uint32_t byte_offset = 0;
    PoolSlotKind kind = PoolSlotKind::ImageSrv;
};

struct PipelineSlotCache {
    std::mutex mu;
    std::unordered_map<const void*, std::vector<PoolUsedSlot>> by_entry;
};

PipelineSlotCache& pipeline_slot_cache() noexcept {
    static PipelineSlotCache cache;
    return cache;
}

bool decode_fssm_used_slots(const void* data, size_t size, uint32_t payload_index, const RootLayout* own_layout,
                            std::vector<PoolUsedSlot>& out) {
    std::vector<FssmUsedResource> raw;
    if (!decode_fssm_used_resources(data, size, payload_index, raw))
        return false;

    auto append_unique = [&](PoolUsedSlot slot) {
        for (const PoolUsedSlot& existing : out) {
            if (existing.param == slot.param && existing.byte_offset == slot.byte_offset &&
                existing.count == slot.count && existing.kind == slot.kind)
                return;
        }
        out.push_back(slot);
    };

    for (const FssmUsedResource& r : raw) {
        const uint8_t rtype = r.resource_type;
        const uint8_t root_t = r.root_type;
        const uint8_t orig_slot = r.orig_slot;
        if ((root_t == 1u || root_t == 2u) && rtype == 3u) {
            append_unique({uint16_t(orig_slot), 1u, 0u, PoolSlotKind::RootBufferUav});
            continue;
        }
        if (root_t != 3u || (rtype != 0u && rtype != 2u && rtype != 3u))
            continue;
        const uint8_t reg_cnt = r.reg_count;
        const bool dyn = r.dynamically_indexed;
        const bool is_uav = (rtype == 3u);
        const bool is_cbv = (rtype == 2u);
        if (r.table_offset_dwords > (UINT32_MAX / 4u))
            continue;
        const uint32_t byte_off = r.table_offset_dwords * 4u;
        if (!dyn && (is_cbv || (reg_cnt == 4u && !is_uav))) {
            append_unique({uint16_t(orig_slot), 1u, byte_off, PoolSlotKind::BufferRead});
            continue;
        }
        if (is_cbv)
            continue;
        if (dyn) {
            if (own_layout && orig_slot < own_layout->parameters.size() &&
                own_layout->parameters[orig_slot].parameter_type == 0u) {
                const uint32_t want_rt = is_uav ? 1u : 0u;
                const uint32_t slot_idx = byte_off / 32u;
                uint32_t next_off = 0;
                for (const RootDescriptorRangeLayout& range : own_layout->parameters[orig_slot].ranges) {
                    const uint32_t first = (range.offset_in_descriptors_from_table_start == 0xFFFFFFFFu)
                                               ? next_off
                                               : range.offset_in_descriptors_from_table_start;
                    if (range.num_descriptors == 0xFFFFFFFFu || range.num_descriptors == 0u) {
                        next_off = first;
                        continue;
                    }
                    next_off = first + range.num_descriptors;
                    if (range.range_type == want_rt && slot_idx >= first && slot_idx < first + range.num_descriptors) {
                        const uint32_t cnt = std::min<uint32_t>(range.num_descriptors, 4096u);
                        // For dynamic UAV ranges, mark as ImageUav; DescriptorScan inspects both T# images and V#
                        // buffers on UAV slots.
                        append_unique({uint16_t(orig_slot), uint16_t(cnt), first * 32u,
                                       is_uav ? PoolSlotKind::ImageUav : PoolSlotKind::ImageSrv});
                        break;
                    }
                }
            }
            continue;
        }
        const PoolSlotKind kind =
            is_uav ? (reg_cnt == 4u ? PoolSlotKind::BufferUav : PoolSlotKind::ImageUav) : PoolSlotKind::ImageSrv;
        append_unique({uint16_t(orig_slot), 1u, byte_off, kind});
    }
    return true;
}

} // namespace

void rt_pool_checking_register_pipeline_stages(const void* entry_key, std::span<const RtPoolCheckingStage> stages) {
    if (!entry_key || stages.empty())
        return;
    std::vector<PoolUsedSlot> merged;
    for (const RtPoolCheckingStage& st : stages) {
        if (!st.data || st.size == 0 ||
            !decode_fssm_used_slots(st.data, st.size, st.payload_index, st.own_layout, merged))
            return;
    }
    auto& cache = pipeline_slot_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.by_entry[entry_key] = std::move(merged);
}

void rt_pool_checking_clear_pipelines() noexcept {
    auto& cache = pipeline_slot_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.by_entry.clear();
}

void rt_pool_checking_record_desc_scan(const void* com_pso, bool compute, const RootBinder& binder,
                                       const RootLayout* fallback_layout, uint16_t pass_id, const char* op,
                                       Recording& rec, size_t seg_idx, uint32_t& order_seq,
                                       memory::GpuMemory* gpu_memory) {
    auto& seg = rec.segments[seg_idx];
    const HeapBinding& heap = binder.resource_heap();
    const bool have_heap = (heap.game_va != 0 && heap.bytes != 0);
    const uint64_t heap_end =
        have_heap ? ((heap.bytes <= UINT64_MAX - heap.game_va) ? (heap.game_va + heap.bytes) : UINT64_MAX) : 0u;
    const uint32_t start_off = static_cast<uint32_t>(seg.pool_desc_slots.size());

    const char* pso_identity = "";
    const void* entry_key = com_pso ? pipeline_checking_entry_key(com_pso, compute, pso_identity) : nullptr;
    bool have_used_slots = false;
    std::vector<PoolUsedSlot> used_slots;
    if (entry_key) {
        auto& cache = pipeline_slot_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        auto it = cache.by_entry.find(entry_key);
        if (it != cache.by_entry.end()) {
            used_slots = it->second;
            have_used_slots = true;
        }
    }

    uint16_t root_uav_params[RootValues::kMaxParameters];
    uint32_t root_uav_count = 0;
    auto add_root_uav_param = [&](uint16_t param) {
        if (param >= RootValues::kMaxParameters)
            return;
        for (uint32_t i = 0; i < root_uav_count; ++i) {
            if (root_uav_params[i] == param)
                return;
        }
        root_uav_params[root_uav_count++] = param;
    };

    if (have_used_slots) {
        // Authoritative FSSM XBSC_UsedResourceInfo: scan ONLY the descriptor-table slots and root UAVs the shader's
        // own code actually loads/writes (excluding unused slots in RAGE's shared global pass table 0).
        for (const PoolUsedSlot& u : used_slots) {
            if (u.param >= RootValues::kMaxParameters || u.count == 0)
                continue;
            if (u.kind == PoolSlotKind::RootBufferUav) {
                add_root_uav_param(u.param);
                continue;
            }
            if (!have_heap)
                continue;
            const uint64_t table = binder.view_value(compute, u.param) & RootValues::kValueMask;
            if (!table || table < heap.game_va || table >= heap_end)
                continue;
            if (uint64_t(u.byte_offset) > heap_end - table)
                continue;
            const uint64_t at = table + uint64_t(u.byte_offset);
            const uint64_t elem_bytes = (u.kind == PoolSlotKind::BufferRead) ? 16u : 32u;
            const uint64_t stride_bytes = (u.count > 1u) ? 32u : elem_bytes;
            const uint64_t bytes = (u.count > 1u) ? (uint64_t(u.count - 1u) * stride_bytes + elem_bytes) : elem_bytes;
            if (bytes > heap_end - at)
                continue;
            const uint8_t kind = static_cast<uint8_t>(u.kind);
            const uint8_t dyn_flag = (u.count > 1u) ? 1u : 0u;
            for (uint32_t s = 0; s < u.count; ++s) {
                const auto* slot_base = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u);
                seg.pool_desc_slots.push_back({slot_base, u.byte_offset + s * 32u, u.param, kind, dyn_flag});
            }
        }
    } else if (fallback_layout) {
        // Fallback for synthetic/non-FSSM test pipelines: scan declared SRV/UAV ranges and root UAVs from layout.
        for (uint32_t p = 0; p < fallback_layout->parameters.size() && p < RootValues::kMaxParameters; ++p) {
            const RootParameterLayout& param = fallback_layout->parameters[p];
            if (param.parameter_type == 4u) { // ROOT_UAV
                add_root_uav_param(uint16_t(p));
                continue;
            }
            if (!have_heap || param.parameter_type != 0u) // descriptor table only
                continue;
            const uint64_t table = binder.view_value(compute, p) & RootValues::kValueMask;
            if (!table || table < heap.game_va || table >= heap_end)
                continue;
            uint32_t next_off = 0;
            for (const RootDescriptorRangeLayout& range : param.ranges) {
                const uint32_t first = (range.offset_in_descriptors_from_table_start == 0xFFFFFFFFu)
                                           ? next_off
                                           : range.offset_in_descriptors_from_table_start;
                if (range.num_descriptors == 0xFFFFFFFFu || range.num_descriptors == 0u) {
                    next_off = first;
                    continue;
                }
                next_off = first + range.num_descriptors;
                if (range.range_type != 0u && range.range_type != 1u && range.range_type != 2u) // 0=SRV, 1=UAV, 2=CBV
                    continue;
                const uint32_t count = std::min<uint32_t>(range.num_descriptors, 4096u);
                const uint64_t rel_off = uint64_t(first) * 32u;
                if (rel_off >= heap_end - table)
                    continue;
                const uint64_t at = table + rel_off;
                const uint64_t bytes = uint64_t(count) * 32u;
                if (at < heap.game_va || at >= heap_end || bytes > heap_end - at)
                    continue;
                const uint8_t kind =
                    (range.range_type == 1u) ? uint8_t(1u) : (range.range_type == 2u ? uint8_t(4u) : uint8_t(0u));
                const uint8_t dyn_flag = (count > 1u) ? 1u : 0u;
                for (uint32_t s = 0; s < count; ++s) {
                    const auto* slot_base = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u);
                    seg.pool_desc_slots.push_back({slot_base, (first + s) * 32u, uint16_t(p), kind, dyn_flag});
                }
            }
        }
    }
    const uint32_t added = static_cast<uint32_t>(seg.pool_desc_slots.size()) - start_off;
    if (added > 0) {
        Recording::Segment::PoolAccessEvent ev{};
        ev.kind = Recording::Segment::PoolAccessEvent::Kind::DescriptorScan;
        ev.is_compute = compute;
        ev.order = order_seq++;
        ev.pass_id = pass_id;
        ev.desc_offset = start_off;
        ev.desc_count = added;
        ev.op = op;
        if (pso_identity && pso_identity[0])
            ev.pso_identity = pso_identity;
        seg.pool_access_events.push_back(std::move(ev));
    }
    // Emit root-UAV buffer writes AFTER DescriptorScan so SRV reads in the same draw/dispatch observe prior state.
    for (uint32_t i = 0; i < root_uav_count; ++i) {
        const uint64_t va = binder.view_value(compute, root_uav_params[i]) & RootValues::kValueMask;
        if (!va)
            continue;
        if (gpu_memory) {
            gpu_memory->check_frame_arena_suffix_gpu_write(va, 4u, "root_uav", /*allow_whole_cde_uav=*/true,
                                                           pso_identity, compute ? "cs" : "gfx");
        }
        if (!rt_registry().is_pool_va(va))
            continue;
        std::shared_ptr<RtPoolBacking> backing;
        uint64_t off = 0, sz = 0;
        if (!rt_registry().lookup_pooled_buffer_by_va(va, backing, off, sz) || !backing || !sz)
            continue;
        Recording::Segment::PoolAccessEvent ev{};
        ev.kind = Recording::Segment::PoolAccessEvent::Kind::BufferWrite;
        ev.order = order_seq++;
        ev.buf_backing = std::move(backing);
        ev.buf_offset = off;
        ev.buf_bytes = sz;
        ev.buf_guest_va = va;
        ev.pass_id = pass_id;
        ev.op = op;
        if (pso_identity && pso_identity[0])
            ev.pso_identity = pso_identity;
        seg.pool_access_events.push_back(std::move(ev));
    }
}

const char* rt_mismatch_kind_name(RtMismatchKind kind) noexcept {
    switch (kind) {
    case RtMismatchKind::UntrackedRtPoolImage:
        return "untracked_rt_pool_image";
    case RtMismatchKind::UntrackedPlacedAliasImage:
        return "untracked_placed_alias_image";
    case RtMismatchKind::AliasAsymmetric:
        return "alias_asymmetric";
    case RtMismatchKind::AliasLiveOverlap:
        return "alias_live_overlap";
    case RtMismatchKind::LifetimeViolation:
        return "lifetime_violation";
    case RtMismatchKind::UnattributedRawVa:
        return "unattributed_raw_va";
    case RtMismatchKind::RenderDimFloorCeilSplit:
        return "render_dim_floor_ceil_split";
    case RtMismatchKind::Count:
        break;
    }
    return "unknown";
}

std::string rt_format_target_label(const RtTargetRecord& rec) {
    char buf[256];
    if (rec.res_kind == RtResourceKind::Buffer) {
        std::snprintf(buf, sizeof buf, "obj=0x%" PRIx64 " va=0x%" PRIx64 " buf=%ux%u [%u..%u]%s%s", rec.guest_obj,
                      rec.guest_va, rec.element_count, rec.element_stride, rec.first_phase, rec.last_phase,
                      rec.name.empty() ? "" : " name=", rec.name.c_str());
    } else {
        std::snprintf(
            buf, sizeof buf, "obj=0x%" PRIx64 " img=#%" PRIu64 " va=0x%" PRIx64 " %ux%ux%u dxgi=%u [%u..%u]%s%s",
            rec.guest_obj, rec.image_id, rec.guest_va, rec.width, rec.height, rec.depth_or_array, rec.dxgi_format,
            rec.first_phase, rec.last_phase, rec.name.empty() ? "" : " name=", rec.name.c_str());
    }
    return buf;
}

void RtRegistry::emit_mismatch_event(const PendingMismatch& ev) {
    if (!ev.emit)
        return;
    char quoted[768];
    DIAG(gpu_rt_registry_mismatch, "kind=%s detail=%s", rt_mismatch_kind_name(ev.kind),
         diag::quote(quoted, sizeof quoted, ev.detail.c_str()));
}

void RtRegistry::cross_check_pool_locked(uint32_t pool_index, std::vector<PendingMismatch>& out_events) {
    if (!checking_.enabled.load(std::memory_order_relaxed))
        return;
    for (const auto& [obj, rec] : targets_) {
        if (rec.pool_kind == RtPoolKind::RtPool && (rec.pool_index != pool_index || !rec.committed))
            continue;
        if (!rec.alias_list_set || rec.declared_aliases.empty())
            continue;
        for (uint64_t peer_obj : rec.declared_aliases) {
            auto pit = targets_.find(peer_obj);
            if (pit == targets_.end())
                continue;
            const RtTargetRecord& peer = pit->second;
            checking_.mismatches.note_check(RtMismatchKind::AliasAsymmetric);
            if (!std::binary_search(peer.declared_aliases.begin(), peer.declared_aliases.end(), obj)) {
                char buf[384];
                std::snprintf(buf, sizeof buf, "a=(%s) declares b=(%s) without reverse edge",
                              rt_format_target_label(rec).c_str(), rt_format_target_label(peer).c_str());
                out_events.push_back(checking_.mismatches.record_text(RtMismatchKind::AliasAsymmetric, buf));
            }
            if (rec.guest_obj < peer.guest_obj && rec.has_lifetime && peer.has_lifetime && rec.committed &&
                peer.committed) {
                checking_.mismatches.note_check(RtMismatchKind::AliasLiveOverlap);
                if (rt_intervals_overlap(rec.first_phase, rec.last_phase, peer.first_phase, peer.last_phase)) {
                    char buf[384];
                    std::snprintf(buf, sizeof buf, "a=(%s) overlaps declared alias b=(%s)",
                                  rt_format_target_label(rec).c_str(), rt_format_target_label(peer).c_str());
                    out_events.push_back(checking_.mismatches.record_text(RtMismatchKind::AliasLiveOverlap, buf));
                }
            }
        }
    }

    // Check committed 2D texture dimension families for odd half-res bases or floor/ceil mip splits
    // (1/2, 1/4, 1/8). RAGE mixes `w >> k` and `(w + (1<<k)-1) >> k` across pooled targets, and half-res
    // passes (#24459/#24460) Gather4 full-res stencil using `(hx + 0.5) / half_w` which drifts by 1 px
    // for x >= W/2 whenever W is odd.
    std::unordered_map<uint64_t, uint32_t> dim_counts;
    for (const auto& [_, rec] : targets_) {
        if (rec.pool_kind != RtPoolKind::RtPool || rec.pool_index != pool_index || !rec.committed ||
            rec.res_kind != RtResourceKind::Texture || rec.dimension != 1 || rec.width < 64u || rec.height < 64u)
            continue;
        const uint64_t key = (uint64_t(rec.width) << 32) | uint64_t(rec.height);
        ++dim_counts[key];
    }
    auto count_of = [&](uint32_t w, uint32_t h) -> uint32_t {
        auto it = dim_counts.find((uint64_t(w) << 32) | uint64_t(h));
        return it == dim_counts.end() ? 0u : it->second;
    };
    for (const auto& [key, cnt] : dim_counts) {
        if (cnt < 4u)
            continue;
        const uint32_t w = static_cast<uint32_t>(key >> 32);
        const uint32_t h = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        for (uint32_t k = 1u; k <= 3u; ++k) {
            const uint32_t fw = w >> k;
            const uint32_t cw = (w + (1u << k) - 1u) >> k;
            const uint32_t fh = h >> k;
            const uint32_t ch = (h + (1u << k) - 1u) >> k;
            if (fw == cw && fh == ch)
                continue;
            checking_.mismatches.note_check(RtMismatchKind::RenderDimFloorCeilSplit);
            const uint32_t n_floor = count_of(fw, fh);
            const uint32_t n_ceil = count_of(cw, ch);
            if (n_floor > 0u && n_ceil > 0u) {
                char buf[256];
                std::snprintf(buf, sizeof buf,
                              "pool=%u base=%ux%u (n=%u) div=%u split: floor=%ux%u (n=%u) vs ceil=%ux%u (n=%u)",
                              pool_index, w, h, cnt, 1u << k, fw, fh, n_floor, cw, ch, n_ceil);
                out_events.push_back(checking_.mismatches.record_text(RtMismatchKind::RenderDimFloorCeilSplit, buf));
            } else if (k == 1u && w >= 512u && h >= 256u && (n_floor > 0u || n_ceil > 0u)) {
                char buf[256];
                std::snprintf(buf, sizeof buf,
                              "pool=%u odd base=%ux%u (n=%u) with half-res child (floor=%ux%u n=%u ceil=%ux%u n=%u)",
                              pool_index, w, h, cnt, fw, fh, n_floor, cw, ch, n_ceil);
                out_events.push_back(checking_.mismatches.record_text(RtMismatchKind::RenderDimFloorCeilSplit, buf));
            }
        }
    }
}

bool RtRegistry::on_untracked_rt_pool_image(uint64_t image_id, uint64_t va, uint64_t guest_bytes,
                                            const D3D12ResourceDesc& desc, uint64_t caller) {
    PendingMismatch ev{};
    {
        os::CheckedLockGuard lock(mu_);
        ++rt_pool_images_created_;
        // Scaleform's gfxRenderTargetMappingContext_CreateDepthMapping (0x1457c10c0 -> 0x1457c1257, read) creates
        // on-demand unequal-size 1-mip/1-slice/1-sample DSV mappings over a committed RT-pool DSV's console VA
        // (e.g. 512x1024 DXGI 19 over the 1024x1024 UI depth target). Exact-size targets reuse the committed DSV at
        // 0x1457c112f and never create an untracked duplicate. On PC these unequal-size sub-resolution DSVs get
        // dedicated Vulkan memory rather than aliasing incompatible console tile pitches.
        if (va != 0u && (desc.flags & 2u /*D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL*/) != 0u &&
            desc.dimension == 3u /*TEXTURE2D*/ && desc.mip_levels == 1u && desc.depth_or_array_size == 1u &&
            desc.sample_desc.count <= 1u) {
            const uint64_t req_px = uint64_t(desc.width) * uint64_t(desc.height);
            for (const auto& [obj, rec] : targets_) {
                if (rec.committed && rec.res_kind == RtResourceKind::Texture && rec.guest_va == va &&
                    rec.dxgi_format == desc.format && (rec.d3d_flags & 2u) != 0u && rec.mips == 1u &&
                    rec.depth_or_array == 1u && rec.samples <= 1u &&
                    (desc.width != rec.width || desc.height != rec.height) &&
                    req_px <= uint64_t(rec.width) * uint64_t(rec.height) &&
                    (rec.console_bytes == 0u || guest_bytes <= rec.console_bytes)) {
                    if (checking_.enabled.load(std::memory_order_relaxed))
                        checking_.mismatches.note_check(RtMismatchKind::UntrackedRtPoolImage);
                    return true;
                }
            }
        }
        if (!checking_.enabled.load(std::memory_order_relaxed))
            return false;
        checking_.mismatches.note_check(RtMismatchKind::UntrackedRtPoolImage);
        if (hooks_bound_.load(std::memory_order_acquire) > 0 && hooks_failed_.load(std::memory_order_acquire) == 0) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "img=#%" PRIu64 " va=0x%" PRIx64 " bytes=%" PRIu64 " %llux%ux%u dxgi=%u caller=0x%" PRIx64
                          " (outside CommitGroup)",
                          image_id, va, guest_bytes, static_cast<unsigned long long>(desc.width), desc.height,
                          desc.depth_or_array_size, desc.format, caller);
            ev = checking_.mismatches.record_text(RtMismatchKind::UntrackedRtPoolImage, buf);
        }
    }
    emit_mismatch_event(ev);
    return false;
}

void RtRegistry::on_untracked_placed_alias_image(uint64_t image_id, uint64_t va, uint64_t guest_bytes,
                                                 const D3D12ResourceDesc& desc, uint64_t caller) {
    PendingMismatch ev{};
    {
        os::CheckedLockGuard lock(mu_);
        ++placed_alias_images_created_;
        if (!checking_.enabled.load(std::memory_order_relaxed))
            return;
        checking_.mismatches.note_check(RtMismatchKind::UntrackedPlacedAliasImage);
        if (hooks_bound_.load(std::memory_order_acquire) > 0 && hooks_failed_.load(std::memory_order_acquire) == 0) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "img=#%" PRIu64 " va=0x%" PRIx64 " bytes=%" PRIu64 " %llux%ux%u dxgi=%u caller=0x%" PRIx64,
                          image_id, va, guest_bytes, static_cast<unsigned long long>(desc.width), desc.height,
                          desc.depth_or_array_size, desc.format, caller);
            ev = checking_.mismatches.record_text(RtMismatchKind::UntrackedPlacedAliasImage, buf);
        }
    }
    emit_mismatch_event(ev);
}

bool RtRegistry::describe_target_for_hazard(const Image* img, RtHazardTargetInfo& out) const {
    out = {};
    if (!img)
        return false;
    os::CheckedLockGuard lock(mu_);
    auto iit = image_to_obj_.find(img);
    if (iit == image_to_obj_.end()) {
        out.image_id = img->image_id;
        out.guest_va = img->guest_va;
        char buf[128];
        std::snprintf(buf, sizeof buf, "img=#%" PRIu64 " va=0x%" PRIx64 " %ux%ux%u dxgi=%u (unregistered)",
                      img->image_id, img->guest_va, img->width, img->height, img->layers, img->dxgi_format);
        out.label = buf;
        return false;
    }
    auto tit = targets_.find(iit->second);
    if (tit == targets_.end())
        return false;
    const RtTargetRecord& rec = tit->second;
    out.tracked = true;
    out.is_buffer = (rec.res_kind == RtResourceKind::Buffer);
    out.has_lifetime = rec.has_lifetime;
    out.pool_kind = rec.pool_kind;
    out.guest_obj = rec.guest_obj;
    out.image_id = rec.image_id ? rec.image_id : img->image_id;
    out.guest_va = rec.guest_va ? rec.guest_va : img->guest_va;
    out.first_phase = rec.first_phase;
    out.last_phase = rec.last_phase;
    out.name = rec.name;
    out.label = rt_format_target_label(rec);
    return true;
}

bool RtRegistry::describe_buffer_for_hazard(uint64_t va, RtHazardTargetInfo& out) const {
    out = {};
    if (!va)
        return false;
    os::CheckedLockGuard lock(mu_);
    for (const auto& [_, rec] : targets_) {
        if (rec.pool_kind != RtPoolKind::RtPool || !rec.committed || rec.res_kind != RtResourceKind::Buffer ||
            !rec.guest_va)
            continue;
        const uint64_t bytes = rec.console_bytes ? rec.console_bytes : rec.guest_bytes;
        if (va >= rec.guest_va && bytes > 0 && va - rec.guest_va < bytes) {
            out.tracked = true;
            out.is_buffer = true;
            out.has_lifetime = rec.has_lifetime;
            out.pool_kind = rec.pool_kind;
            out.guest_obj = rec.guest_obj;
            out.guest_va = rec.guest_va;
            out.first_phase = rec.first_phase;
            out.last_phase = rec.last_phase;
            out.name = rec.name;
            out.label = rt_format_target_label(rec);
            return true;
        }
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, "buf va=0x%" PRIx64 " (unregistered)", va);
    out.is_buffer = true;
    out.guest_va = va;
    out.label = buf;
    return false;
}

bool RtRegistry::are_declared_aliases(uint64_t obj_a, uint64_t obj_b) const {
    if (!obj_a || !obj_b)
        return false;
    if (obj_a == obj_b)
        return true;
    os::CheckedLockGuard lock(mu_);
    auto ia = targets_.find(obj_a);
    if (ia != targets_.end() &&
        std::binary_search(ia->second.declared_aliases.begin(), ia->second.declared_aliases.end(), obj_b))
        return true;
    auto ib = targets_.find(obj_b);
    if (ib != targets_.end() &&
        std::binary_search(ib->second.declared_aliases.begin(), ib->second.declared_aliases.end(), obj_a))
        return true;
    return false;
}

void RtRegistry::on_target_access_no_pass(RtAccessSlot* slot, bool has_owner_ctx, uint32_t list_type, const char* op,
                                          uint64_t caller) noexcept {
    checking_.accesses_without_pass_id.fetch_add(1, std::memory_order_relaxed);
    if (!has_owner_ctx) {
        checking_.accesses_no_pass_no_owner_ctx.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    checking_.accesses_no_pass_ctx_unset.fetch_add(1, std::memory_order_relaxed);
    char site[96];
    std::snprintf(site, sizeof site, "%s(t=%u)@0x%" PRIx64, op ? op : "?", list_type, caller);
    std::lock_guard<std::mutex> dl(checking_.detail_mu);
    auto it = checking_.no_pass_ctx_unset_sites.find(site);
    if (it != checking_.no_pass_ctx_unset_sites.end()) {
        ++it->second;
    } else if (checking_.no_pass_ctx_unset_sites.size() < 32) {
        checking_.no_pass_ctx_unset_sites.emplace(site, 1u);
    }
    if (checking_.first_no_pass_ctx_unset.empty()) {
        const uint64_t obj = slot ? slot->guest_obj.load(std::memory_order_acquire) : 0;
        char first[192];
        std::snprintf(first, sizeof first, "%s obj=0x%" PRIx64, site, obj);
        checking_.first_no_pass_ctx_unset = first;
    }
}

void RtRegistry::on_raw_va_reference_slow(uint64_t va, const char* op, uint64_t caller) noexcept {
    checking_.raw_va_pool_refs.fetch_add(1, std::memory_order_relaxed);
    bool found = false;
    bool is_buffer = false;
    uint64_t hit_obj = 0;
    PendingMismatch ev{};
    {
        os::CheckedLockGuard lock(mu_);
        for (const auto& [obj, rec] : targets_) {
            if (rec.pool_kind != RtPoolKind::RtPool || !rec.committed || !rec.guest_va)
                continue;
            const uint64_t bytes = rec.console_bytes ? rec.console_bytes : rec.guest_bytes;
            if (bytes > 0 && va >= rec.guest_va && va - rec.guest_va < bytes) {
                found = true;
                is_buffer = (rec.res_kind == RtResourceKind::Buffer);
                hit_obj = obj;
                break;
            }
        }
        checking_.mismatches.note_check(RtMismatchKind::UnattributedRawVa);
        if (!found) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "op=%s va=0x%" PRIx64 " caller=0x%" PRIx64, op ? op : "?", va, caller);
            ev = checking_.mismatches.record_text(RtMismatchKind::UnattributedRawVa, buf);
        }
    }
    if (found) {
        if (is_buffer) {
            checking_.raw_va_attributed_buffers.fetch_add(1, std::memory_order_relaxed);
        } else {
            checking_.raw_va_attributed_textures.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> dl(checking_.detail_mu);
            if (checking_.first_raw_va_texture.empty()) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "op=%s va=0x%" PRIx64 " obj=0x%" PRIx64 " caller=0x%" PRIx64,
                              op ? op : "?", va, hit_obj, caller);
                checking_.first_raw_va_texture = buf;
            }
        }
        return;
    }
    emit_mismatch_event(ev);
}

void RtRegistry::on_target_access_lifetime_mismatch(RtAccessSlot* slot, uint32_t pass_id, const char* op,
                                                    uint64_t caller) noexcept {
    if (!slot)
        return;
    PendingMismatch ev{};
    {
        os::CheckedLockGuard lock(mu_);
        const uint64_t guest_obj = slot->guest_obj.load(std::memory_order_acquire);
        if (guest_obj) {
            auto tit = targets_.find(guest_obj);
            if (tit != targets_.end()) {
                const RtTargetRecord& rec = tit->second;
                if (rec.has_lifetime && rec.committed && (pass_id < rec.first_phase || pass_id > rec.last_phase)) {
                    char buf[384];
                    std::snprintf(buf, sizeof buf,
                                  "op=%s pass=0x%x (%u) declared=[0x%x..0x%x] (%u..%u) caller=0x%" PRIx64 " %s",
                                  op ? op : "?", pass_id, pass_id, rec.first_phase, rec.last_phase, rec.first_phase,
                                  rec.last_phase, caller, rt_format_target_label(rec).c_str());
                    ev = checking_.mismatches.record_text(RtMismatchKind::LifetimeViolation, buf);
                }
            }
        }
    }
    emit_mismatch_event(ev);
}

void RtRegistry::note_pool_out_of_lifetime_read(const Image* img, uint16_t pass_id, const char* op,
                                                const std::string* pso_identity, uint16_t slot_param,
                                                uint32_t slot_byte_off) {
    checking_.pool_alias_out_of_lifetime_reads.fetch_add(1, std::memory_order_relaxed);
    RtHazardTargetInfo info{};
    describe_target_for_hazard(img, info);
    char key[384];
    std::snprintf(key, sizeof key, "pass=0x%x(%u) op=%s %s", unsigned(pass_id), unsigned(pass_id), op ? op : "?",
                  info.label.c_str());
    bool emit_diag = false;
    {
        std::lock_guard<std::mutex> dl(checking_.detail_mu);
        uint64_t& cnt = checking_.out_of_lifetime_read_sites[key];
        ++cnt;
        if (cnt == 1 && checking_.out_of_lifetime_read_sites.size() <= 64u)
            emit_diag = true;
        if (checking_.first_out_of_lifetime_read.empty()) {
            char detail[640];
            if ((pso_identity && !pso_identity->empty()) || slot_param != 0xFFFFu) {
                std::snprintf(detail, sizeof detail, "pass=0x%x(%u) op=%s pso=%s param=%u slot_off=+0x%x %s",
                              unsigned(pass_id), unsigned(pass_id), op ? op : "?",
                              (pso_identity && !pso_identity->empty()) ? pso_identity->c_str() : "?",
                              unsigned(slot_param), slot_byte_off, info.label.c_str());
            } else {
                std::snprintf(detail, sizeof detail, "pass=0x%x(%u) op=%s %s", unsigned(pass_id), unsigned(pass_id),
                              op ? op : "?", info.label.c_str());
            }
            checking_.first_out_of_lifetime_read = detail;
        }
    }
    if (emit_diag) {
        char q_target[256], q_pso[256], q_op[128];
        DIAG(gpu_rt_registry_info, "kind=out_of_lifetime_read pass=0x%x op=%s pso=%s param=%u slot_off=0x%x target=%s",
             unsigned(pass_id), diag::quote(q_op, sizeof q_op, op ? op : "?"),
             diag::quote(q_pso, sizeof q_pso, (pso_identity && !pso_identity->empty()) ? pso_identity->c_str() : ""),
             unsigned(slot_param), slot_byte_off, diag::quote(q_target, sizeof q_target, info.label.c_str()));
    }
}

bool RtRegistry::record_pool_alias_hazard(bool declared_alias, int in_lifetime, const std::string& distinct_key) {
    checking_.pool_alias_hazards.fetch_add(1, std::memory_order_relaxed);
    if (declared_alias)
        checking_.pool_alias_hazards_declared.fetch_add(1, std::memory_order_relaxed);
    else
        checking_.pool_alias_hazards_undeclared.fetch_add(1, std::memory_order_relaxed);
    if (in_lifetime == 1)
        checking_.pool_alias_hazards_in_lifetime.fetch_add(1, std::memory_order_relaxed);
    else if (in_lifetime == 0)
        checking_.pool_alias_hazards_out_of_lifetime.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> dl(checking_.detail_mu);
    auto it = checking_.hazard_sites.find(distinct_key);
    if (it != checking_.hazard_sites.end()) {
        ++it->second;
        return false;
    }
    if (checking_.hazard_sites.size() < RtPoolCheckingCounters::kMaxDistinctHazardSites) {
        checking_.hazard_sites.emplace(distinct_key, 1u);
        return true;
    }
    ++checking_.hazard_sites_overflow;
    return false;
}

namespace {

inline void append_slot2_vsharp_from_words(const uint32_t* words, const memory::Slot2Checking& sc,
                                           std::vector<memory::Slot2Interval>& out) noexcept {
    if (words[2] == 0u || (words[0] == 0u && (words[1] & 0xFFFFu) == 0u))
        return;
    uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
    if (bda & (1ull << 47u))
        bda |= 0xFFFF000000000000ull;
    const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
    const uint64_t desc_bytes = stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
    if (desc_bytes == 0)
        return;
    uint64_t s2_lo = 0, s2_hi = 0;
    const uint64_t probe_bytes = (words[2] >= 0xFFFFFF00u) ? 16ull : desc_bytes;
    if (sc.guest_span_for_device(bda, probe_bytes, s2_lo, s2_hi))
        memory::Slot2Checking::append_interval(out, s2_lo, s2_hi);
}

} // namespace

void VkDeviceContext::collect_slot2_descriptor_accesses(
    const Recording::Segment& seg, std::vector<memory::Slot2Interval>& out,
    std::vector<memory::Slot2PendingDescSlot>* out_pending_slots) const {
    const auto& sc = gpu_memory_.slot2_checking();
    if (!sc.enabled() || seg.pool_desc_slots.empty())
        return;
    for (const auto& slot : seg.pool_desc_slots) {
        if (!slot.slot_base)
            continue;
        if (out_pending_slots)
            out_pending_slots->push_back({slot.slot_base, slot.kind});
        uint32_t words[8]{};
        if (slot.kind == 4u) {
            memory::descriptor_snapshot_words(slot.slot_base, words, 4u);
            append_slot2_vsharp_from_words(words, sc, out);
            continue;
        }
        memory::descriptor_snapshot_words(slot.slot_base, words, 8u);
        const bool is_img_desc = (((words[5] >> 20u) & 0xFu) == 4u);
        if (!is_img_desc || slot.kind == 2u) {
            append_slot2_vsharp_from_words(words, sc, out);
            continue;
        }
        const bool is_uav = (slot.kind == 1u);
        const uint32_t raw_idx = words[is_uav ? 7 : 0] & (DescriptorHeapStore::kMaxImageIndex - 1);
        if (!raw_idx)
            continue;
        uint64_t img_gva = 0, img_bytes = 0;
        heaps_.with_owner(raw_idx, [&](void* raw) {
            auto* iv = static_cast<ImageView*>(raw);
            if (!iv || !iv->image || iv->image->streamed_managed)
                return;
            img_gva = iv->image->guest_va;
            img_bytes = iv->image->guest_bytes;
        });
        uint64_t s2_lo = 0, s2_hi = 0;
        if (img_gva && img_bytes && sc.clip_to_range(img_gva, img_bytes, s2_lo, s2_hi))
            memory::Slot2Checking::append_interval(out, s2_lo, s2_hi);
    }
}

bool VkDeviceContext::resolve_slot2_desc_image_cb(void* ctx, uint32_t raw_idx, uint64_t& out_gva,
                                                  uint64_t& out_bytes) noexcept {
    auto* self = static_cast<VkDeviceContext*>(ctx);
    if (!self)
        return false;
    const uint32_t idx = raw_idx & (DescriptorHeapStore::kMaxImageIndex - 1);
    if (!idx)
        return false;
    bool found = false;
    self->heaps_.with_owner(idx, [&](void* raw) {
        auto* iv = static_cast<ImageView*>(raw);
        if (!iv || !iv->image || iv->image->streamed_managed)
            return;
        if (iv->image->guest_va && iv->image->guest_bytes) {
            out_gva = iv->image->guest_va;
            out_bytes = iv->image->guest_bytes;
            found = true;
        }
    });
    return found;
}

void VkDeviceContext::collect_frame_arena_descriptor_accesses(
    const Recording::Segment& seg, uint32_t& out_ring_mask,
    std::vector<memory::FrameFixedSpan>& out_fixed_spans) const {
    if (!checking_mode() || seg.pool_desc_slots.empty())
        return;
    auto pso_for_slot = [&](size_t slot_idx) -> const char* {
        for (const auto& ev : seg.pool_access_events) {
            if (ev.desc_count && slot_idx >= ev.desc_offset && slot_idx < ev.desc_offset + ev.desc_count)
                return ev.pso_identity.empty() ? nullptr : ev.pso_identity.c_str();
        }
        return nullptr;
    };
    for (size_t si = 0; si < seg.pool_desc_slots.size(); ++si) {
        const auto& slot = seg.pool_desc_slots[si];
        if (!slot.slot_base)
            continue;
        uint32_t words[8]{};
        if (slot.kind == 4u) {
            memory::descriptor_snapshot_words(slot.slot_base, words, 4u);
            if (words[2] != 0u && (words[0] != 0u || (words[1] & 0xFFFFu) != 0u)) {
                uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
                if (bda & (1ull << 47u))
                    bda |= 0xFFFF000000000000ull;
                const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
                const uint64_t desc_bytes = stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
                uint64_t gva = 0;
                if (desc_bytes > 0 && gpu_memory_.frame_arena_guest_for_device(bda, gva)) {
                    const uint32_t rbit = gpu_memory_.frame_arena_ring_slot_bit(gva, desc_bytes);
                    out_ring_mask |= rbit;
                    if (rbit) {
                        gpu_memory_.note_frame_arena_ring_reader_info(rbit, gva, desc_bytes, pso_for_slot(si),
                                                                      slot.byte_offset);
                    } else if (gpu_memory_.is_frame_arena_suffix_va(gva)) {
                        gpu_memory_.clip_frame_arena_suffix_fixed_spans(gva, desc_bytes, out_fixed_spans);
                    }
                }
            }
            continue;
        }
        memory::descriptor_snapshot_words(slot.slot_base, words, 8u);
        const bool is_img_desc = (((words[5] >> 20u) & 0xFu) == 4u);
        if (is_img_desc)
            continue;
        if (words[2] != 0u && (words[0] != 0u || (words[1] & 0xFFFFu) != 0u)) {
            uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
            if (bda & (1ull << 47u))
                bda |= 0xFFFF000000000000ull;
            const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
            const uint64_t desc_bytes = stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
            uint64_t gva = 0;
            if (desc_bytes > 0 && gpu_memory_.frame_arena_guest_for_device(bda, gva)) {
                const uint32_t rbit = gpu_memory_.frame_arena_ring_slot_bit(gva, desc_bytes);
                out_ring_mask |= rbit;
                if (rbit) {
                    gpu_memory_.note_frame_arena_ring_reader_info(rbit, gva, desc_bytes, pso_for_slot(si),
                                                                  slot.byte_offset);
                } else if (slot.kind == 0u && gpu_memory_.is_frame_arena_suffix_va(gva)) {
                    gpu_memory_.clip_frame_arena_suffix_fixed_spans(gva, desc_bytes, out_fixed_spans);
                }
            }
        }
    }
}

bool VkDeviceContext::check_present_pool_read(const Image* img, const char* what) {
    if (!img || !img->rt_pool_shared_memory || !checking_mode())
        return false;
    PoolCheckingState st{};
    {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        auto it = alias_.pool_checking_state.find(img);
        if (it == alias_.pool_checking_state.end() || !it->second.overwritten_by_peer)
            return false;
        st = it->second;
    }
    RtHazardTargetInfo rinfo{};
    rt_registry().describe_target_for_hazard(img, rinfo);
    const bool declared = rt_registry().are_declared_aliases(rinfo.guest_obj, st.writer_guest_obj);
    char key[1024];
    std::snprintf(key, sizeof key, "decl=%u present=%s reader=(%s) writer_pass=0x%x writer_op=%s writer=(%s)",
                  declared ? 1u : 0u, what, rinfo.label.c_str(), unsigned(st.writer_pass_id), st.writer_op,
                  st.writer_label.c_str());
    const bool first = rt_registry().record_pool_alias_hazard(declared, -1, key);
    char q_reader[256], q_writer[256], q_what[96], q_wop[128];
    diag::quote(q_what, sizeof q_what, what);
    diag::quote(q_reader, sizeof q_reader, rinfo.label.c_str());
    diag::quote(q_writer, sizeof q_writer, st.writer_label.c_str());
    diag::quote(q_wop, sizeof q_wop, st.writer_op ? st.writer_op : "?");
    if (!config_.continue_past_alias) {
        char msg[1024];
        std::snprintf(msg, sizeof msg,
                      "RT-pool image presented after an overlapping peer overwrote it: %s reader=(%s); overwritten by "
                      "writer=(%s) at pass=0x%x q=%u op=%s",
                      what, rinfo.label.c_str(), st.writer_label.c_str(), unsigned(st.writer_pass_id), st.writer_vk_q,
                      st.writer_op ? st.writer_op : "?");
        DIAG(gpu_rt_pool_alias_hazard,
             "declared_alias=%u in_lifetime=-1 pass=0xffff queue=0 op=%s pso=\"\" param=65535 slot_off=0x0 reader=%s "
             "writer_pass=0x%x writer_queue=%u writer_op=%s writer=%s",
             declared ? 1u : 0u, q_what, q_reader, unsigned(st.writer_pass_id), st.writer_vk_q, q_wop, q_writer);
        stop_loudly(msg, 0);
    } else if (first) {
        DIAG(gpu_rt_registry_info,
             "kind=alias_hazard_continue declared_alias=%u in_lifetime=-1 pass=0xffff queue=0 op=%s pso=\"\" "
             "param=65535 slot_off=0x0 reader=%s writer_pass=0x%x writer_queue=%u writer_op=%s writer=%s",
             declared ? 1u : 0u, q_what, q_reader, unsigned(st.writer_pass_id), st.writer_vk_q, q_wop, q_writer);
    }
    return true;
}

void VkDeviceContext::replay_pool_access_events(const Recording::Segment& seg, uint32_t vk_q, uint32_t* out_ring_mask,
                                                std::vector<memory::FrameFixedSpan>* out_fixed_spans, size_t ev_begin,
                                                size_t ev_end, uint32_t* seg_suffix_vsharp_checked_io,
                                                std::vector<memory::Slot2Interval>* out_slot2_accesses) {
    const size_t total = seg.pool_access_events.size();
    if (ev_begin >= total)
        return;
    const size_t stop = std::min(ev_end, total);
    if (ev_begin >= stop)
        return;

    auto check_read_lifetime = [](const Image* im, uint16_t pass_id, const char* op,
                                  const std::string* pso_identity = nullptr, uint16_t slot_param = 0xFFFFu,
                                  uint32_t slot_byte_off = 0) {
        if (!im || !im->rt_pool_planned || im->rt_pool_is_placed_alias)
            return;
        if (pass_id == UINT16_MAX) {
            rt_registry().note_pool_alias_read_no_pass();
            return;
        }
        if (!im->rt_access_slot)
            return;
        const uint64_t packed = im->rt_access_slot->lifetime_packed.load(std::memory_order_acquire);
        if (packed == kRtInactiveLifetime)
            return;
        const uint32_t first = static_cast<uint32_t>(packed >> 32);
        const uint32_t last = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
        if (__builtin_expect(pass_id < first || pass_id > last, 0))
            rt_registry().note_pool_out_of_lifetime_read(im, pass_id, op, pso_identity, slot_param, slot_byte_off);
    };

    auto report_hazard = [&](const Image* reader, uint16_t reader_pass, const char* reader_op,
                             const PoolCheckingState& st, const std::string* pso_identity = nullptr,
                             uint16_t slot_param = 0xFFFFu, uint32_t slot_byte_off = 0) {
        RtHazardTargetInfo rinfo{};
        rt_registry().describe_target_for_hazard(reader, rinfo);
        const bool declared = rt_registry().are_declared_aliases(rinfo.guest_obj, st.writer_guest_obj);
        const int in_lifetime = (!rinfo.has_lifetime || reader_pass == UINT16_MAX)
                                    ? -1
                                    : ((reader_pass >= rinfo.first_phase && reader_pass <= rinfo.last_phase) ? 1 : 0);
        char slot_info[320] = "";
        if ((pso_identity && !pso_identity->empty()) || slot_param != 0xFFFFu) {
            std::snprintf(slot_info, sizeof slot_info, " pso=%s param=%u slot_off=+0x%x",
                          (pso_identity && !pso_identity->empty()) ? pso_identity->c_str() : "?", unsigned(slot_param),
                          slot_byte_off);
        }
        char distinct_key[1024];
        std::snprintf(distinct_key, sizeof distinct_key,
                      "decl=%u in_lt=%d pass=0x%x op=%s%s reader=(%s) writer_pass=0x%x writer_op=%s writer=(%s)",
                      declared ? 1u : 0u, in_lifetime, unsigned(reader_pass), reader_op ? reader_op : "?", slot_info,
                      rinfo.label.c_str(), unsigned(st.writer_pass_id), st.writer_op ? st.writer_op : "?",
                      st.writer_label.c_str());
        const bool first = rt_registry().record_pool_alias_hazard(declared, in_lifetime, distinct_key);
        char q_reader[256], q_writer[256], q_pso[256], q_op[128], q_wop[128];
        if (!config_.continue_past_alias) {
            char msg[1280];
            std::snprintf(
                msg, sizeof msg,
                "RT-pool read after overlapping peer overwrite (declared_alias=%u in_lifetime=%d): reader=(%s) at "
                "pass=0x%x q=%u op=%s%s; overwritten by writer=(%s) at pass=0x%x q=%u op=%s",
                declared ? 1u : 0u, in_lifetime, rinfo.label.c_str(), unsigned(reader_pass), vk_q,
                reader_op ? reader_op : "?", slot_info, st.writer_label.c_str(), unsigned(st.writer_pass_id),
                st.writer_vk_q, st.writer_op ? st.writer_op : "?");
            DIAG(
                gpu_rt_pool_alias_hazard,
                "declared_alias=%u in_lifetime=%d pass=0x%x queue=%u op=%s pso=%s param=%u slot_off=0x%x reader=%s "
                "writer_pass=0x%x writer_queue=%u writer_op=%s writer=%s",
                declared ? 1u : 0u, in_lifetime, unsigned(reader_pass), vk_q,
                diag::quote(q_op, sizeof q_op, reader_op ? reader_op : "?"),
                diag::quote(q_pso, sizeof q_pso, (pso_identity && !pso_identity->empty()) ? pso_identity->c_str() : ""),
                unsigned(slot_param), slot_byte_off, diag::quote(q_reader, sizeof q_reader, rinfo.label.c_str()),
                unsigned(st.writer_pass_id), st.writer_vk_q,
                diag::quote(q_wop, sizeof q_wop, st.writer_op ? st.writer_op : "?"),
                diag::quote(q_writer, sizeof q_writer, st.writer_label.c_str()));
            stop_loudly(msg, 0);
        } else if (first) {
            DIAG(
                gpu_rt_registry_info,
                "kind=alias_hazard_continue declared_alias=%u in_lifetime=%d pass=0x%x queue=%u op=%s pso=%s param=%u "
                "slot_off=0x%x reader=%s writer_pass=0x%x writer_queue=%u writer_op=%s writer=%s",
                declared ? 1u : 0u, in_lifetime, unsigned(reader_pass), vk_q,
                diag::quote(q_op, sizeof q_op, reader_op ? reader_op : "?"),
                diag::quote(q_pso, sizeof q_pso, (pso_identity && !pso_identity->empty()) ? pso_identity->c_str() : ""),
                unsigned(slot_param), slot_byte_off, diag::quote(q_reader, sizeof q_reader, rinfo.label.c_str()),
                unsigned(st.writer_pass_id), st.writer_vk_q,
                diag::quote(q_wop, sizeof q_wop, st.writer_op ? st.writer_op : "?"),
                diag::quote(q_writer, sizeof q_writer, st.writer_label.c_str()));
        }
    };

    auto apply_writer_to_peers = [&](const Image* self_img, const std::vector<Image*>& peers,
                                     const RtHazardTargetInfo& winfo, uint16_t pass_id, const char* op) {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        if (self_img) {
            PoolCheckingState& self = alias_.pool_checking_state[self_img];
            self.has_own_write = true;
            self.overwritten_by_peer = false;
            spoil_nonpool_aliases_locked(*self_img);
        }
        for (Image* peer : peers) {
            if (!peer || peer == self_img)
                continue;
            // A peer that has never been written (or was explicitly discarded) has no valid contents to
            // corrupt; e.g. optional pass targets (such as compressed shadow-tile payloads on zero-item
            // fade-in frames) stay statically bound in giant pass descriptor tables and are dynamically
            // branched around by the shader.
            auto it = alias_.pool_checking_state.find(peer);
            if (it == alias_.pool_checking_state.end() || !it->second.has_own_write)
                continue;
            PoolCheckingState& pst = it->second;
            pst.overwritten_by_peer = true;
            pst.writer_guest_obj = winfo.guest_obj;
            pst.writer_image_id = winfo.image_id;
            pst.writer_guest_va = winfo.guest_va;
            pst.writer_first_phase = winfo.first_phase;
            pst.writer_last_phase = winfo.last_phase;
            pst.writer_has_lifetime = winfo.has_lifetime;
            pst.writer_is_buffer = winfo.is_buffer;
            pst.writer_pass_id = pass_id;
            pst.writer_vk_q = vk_q;
            pst.writer_op = op ? op : "?";
            pst.writer_label = winfo.label;
        }
    };

    struct ScannedSrv {
        Image* image = nullptr;
        uint16_t param = 0xFFFFu;
        uint32_t byte_offset = 0;
    };
    struct ScannedBufUav {
        std::shared_ptr<RtPoolBacking> backing;
        uint64_t backing_offset = 0;
        uint64_t backing_size = 0;
        uint64_t guest_va = 0;
    };
    std::vector<Image*> peers;
    std::vector<ScannedSrv> srv_imgs;
    std::vector<Image*> uav_imgs;
    std::vector<ScannedBufUav> uav_bufs;
    uint32_t local_vsharp_checked = 0;
    uint32_t& seg_suffix_vsharp_checked =
        seg_suffix_vsharp_checked_io ? *seg_suffix_vsharp_checked_io : local_vsharp_checked;
    uint32_t seg_prefix_desc_checked = 0;

    for (size_t ev_idx = ev_begin; ev_idx < stop; ++ev_idx) {
        const Recording::Segment::PoolAccessEvent& ev = seg.pool_access_events[ev_idx];
        using Kind = Recording::Segment::PoolAccessEvent::Kind;
        switch (ev.kind) {
        case Kind::Discard: {
            if (!ev.image || !ev.image->rt_pool_shared_memory)
                break;
            rt_registry().note_pool_alias_discard();
            std::lock_guard<std::mutex> lock(alias_.mutex);
            auto it = alias_.pool_checking_state.find(ev.image);
            if (it != alias_.pool_checking_state.end()) {
                it->second.has_own_write = false;
                it->second.overwritten_by_peer = false;
            }
            break;
        }
        case Kind::Read: {
            if (!ev.image)
                break;
            check_read_lifetime(ev.image, ev.pass_id, ev.op, ev.pso_identity.empty() ? nullptr : &ev.pso_identity);
            if (!ev.image->rt_pool_shared_memory)
                break;
            rt_registry().note_pool_alias_read();
            PoolCheckingState snap{};
            bool hazard = false;
            {
                std::lock_guard<std::mutex> lock(alias_.mutex);
                auto it = alias_.pool_checking_state.find(ev.image);
                if (it != alias_.pool_checking_state.end() && it->second.overwritten_by_peer) {
                    snap = it->second;
                    hazard = true;
                }
            }
            if (hazard)
                report_hazard(ev.image, ev.pass_id, ev.op, snap, ev.pso_identity.empty() ? nullptr : &ev.pso_identity);
            break;
        }
        case Kind::WriteInit: {
            if (!ev.image)
                break;
            if (!ev.image->rt_pool_shared_memory) {
                if (ev.image->rt_pool_planned && !ev.image->rt_pool_is_placed_alias) {
                    std::lock_guard<std::mutex> lock(alias_.mutex);
                    PoolCheckingState& self = alias_.pool_checking_state[ev.image];
                    self.has_own_write = true;
                    self.overwritten_by_peer = false;
                    spoil_nonpool_aliases_locked(*ev.image);
                }
                break;
            }
            rt_registry().note_pool_alias_write();
            peers.clear();
            if (ev.image->rt_pool_backing) {
                ev.image->rt_pool_backing->for_each_overlapping_member(ev.image, [&](Image* m) { peers.push_back(m); });
            }
            RtHazardTargetInfo winfo{};
            if (!peers.empty())
                rt_registry().describe_target_for_hazard(ev.image, winfo);
            apply_writer_to_peers(ev.image, peers, winfo, ev.pass_id, ev.op);
            break;
        }
        case Kind::BufferWrite: {
            if (!ev.buf_backing || !ev.buf_bytes)
                break;
            rt_registry().note_pool_alias_write();
            peers.clear();
            ev.buf_backing->for_each_overlapping_range_member(ev.buf_offset, ev.buf_bytes, true, nullptr,
                                                              [&](Image* m) { peers.push_back(m); });
            if (!peers.empty()) {
                RtHazardTargetInfo winfo{};
                rt_registry().describe_buffer_for_hazard(ev.buf_guest_va, winfo);
                apply_writer_to_peers(nullptr, peers, winfo, ev.pass_id, ev.op);
            }
            break;
        }
        case Kind::DescriptorScan: {
            srv_imgs.clear();
            uav_imgs.clear();
            uav_bufs.clear();
            bool saw_pool_slot = false;
            const size_t start = ev.desc_offset;
            const size_t end = std::min<size_t>(start + ev.desc_count, seg.pool_desc_slots.size());
            for (size_t i = start; i < end; ++i) {
                const auto& slot = seg.pool_desc_slots[i];
                if (!slot.slot_base)
                    continue;
                const uint64_t slot_va = reinterpret_cast<uintptr_t>(slot.slot_base);
                if (!slot.is_dynamic && seg_prefix_desc_checked < 16u &&
                    gpu_memory_.is_frame_arena_prefix_va(slot_va)) {
                    gpu_memory_.verify_frame_arena_prefix_span(slot_va, slot.kind == 4u ? 16u : 32u, "desc_scan");
                    ++seg_prefix_desc_checked;
                }
                if (slot.kind == 4u) {
                    uint32_t words[4]{};
                    memory::descriptor_snapshot_words(slot.slot_base, words, 4u);
                    if (words[2] != 0u && (words[0] != 0u || (words[1] & 0xFFFFu) != 0u)) {
                        uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
                        if (bda & (1ull << 47u))
                            bda |= 0xFFFF000000000000ull;
                        const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
                        const uint64_t desc_bytes =
                            stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
                        uint64_t gva = 0;
                        if (desc_bytes > 0 && gpu_memory_.frame_arena_guest_for_device(bda, gva)) {
                            // Ring-reader slot tracking covers all FrameArena rings (Pools 1..5, Sub390 Pool 6
                            // VB/IB) and non-ring fixed-region suffix readers independently of parity sampling:
                            // never drop a reader bit.
                            const uint32_t rbit = gpu_memory_.frame_arena_ring_slot_bit(gva, desc_bytes);
                            if (rbit) {
                                gpu_memory_.note_frame_arena_ring_reader_info(
                                    rbit, gva, desc_bytes, ev.pso_identity.empty() ? nullptr : ev.pso_identity.c_str(),
                                    slot.byte_offset);
                                if (out_ring_mask)
                                    *out_ring_mask |= rbit;
                            }
                            if (gpu_memory_.is_frame_arena_suffix_va(gva)) {
                                if (!rbit && out_fixed_spans)
                                    gpu_memory_.clip_frame_arena_suffix_fixed_spans(gva, desc_bytes, *out_fixed_spans);
                                if (seg_suffix_vsharp_checked < 16u) {
                                    gpu_memory_.verify_frame_arena_suffix_span(gva, desc_bytes, "desc_vsharp",
                                                                               ev.pso_identity.c_str(),
                                                                               ev.is_compute ? "cs" : "gfx");
                                    ++seg_suffix_vsharp_checked;
                                }
                            }
                        } else if (out_slot2_accesses && desc_bytes > 0) {
                            uint64_t s2_lo = 0, s2_hi = 0;
                            const uint64_t probe_bytes = (words[2] >= 0xFFFFFF00u) ? 16ull : desc_bytes;
                            if (gpu_memory_.slot2_checking().guest_span_for_device(bda, probe_bytes, s2_lo, s2_hi))
                                memory::Slot2Checking::append_interval(*out_slot2_accesses, s2_lo, s2_hi);
                        }
                    }
                    continue;
                }
                saw_pool_slot = true;
                // Take a synchronized 32-byte snapshot (Range C WB shadow when active, else live descriptor heap) so
                // concurrent descriptor writes never produce torn BDAs or image indices.
                uint32_t words[8]{};
                memory::descriptor_snapshot_words(slot.slot_base, words, 8u);
                // Image descriptors set PERF_MOD = 4 in word[5][23:20]; buffer/null/unwritten slots have word[5] == 0.
                // Texture SRVs store host_image_index in word[0]; texture UAVs store storage index in word[7].
                // Buffer UAVs (4-dword V#) store a canonical 48-bit BDA in word[0] + word[1][15:0] and byte count in
                // word[2] (0 for null).
                const uint32_t w5 = words[5];
                const bool is_img_desc = (((w5 >> 20u) & 0xFu) == 4u);
                if (slot.kind == 2u || (slot.kind == 1u && !is_img_desc)) {
                    if (words[2] != 0u && (words[0] != 0u || (words[1] & 0xFFFFu) != 0u)) {
                        uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
                        if (bda & (1ull << 47u))
                            bda |= 0xFFFF000000000000ull;
                        const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
                        const uint64_t desc_bytes =
                            stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
                        if (desc_bytes > 0) {
                            if (out_ring_mask) {
                                uint64_t ring_gva = 0;
                                if (gpu_memory_.frame_arena_guest_for_device(bda, ring_gva)) {
                                    const uint32_t rbit = gpu_memory_.frame_arena_ring_slot_bit(ring_gva, desc_bytes);
                                    if (rbit) {
                                        gpu_memory_.note_frame_arena_ring_reader_info(
                                            rbit, ring_gva, desc_bytes,
                                            ev.pso_identity.empty() ? nullptr : ev.pso_identity.c_str(),
                                            slot.byte_offset);
                                        *out_ring_mask |= rbit;
                                    }
                                }
                            }
                            gpu_memory_.check_frame_arena_suffix_gpu_write_device(
                                bda, desc_bytes, "desc_uav", /*allow_whole_cde_uav=*/true, ev.pso_identity.c_str(),
                                ev.is_compute ? "cs" : "gfx");
                        }
                        std::shared_ptr<RtPoolBacking> b_backing;
                        uint64_t b_off = 0, b_sz = 0, b_gva = 0;
                        if (rt_registry().lookup_pooled_buffer_by_bda(bda, desc_bytes, ev.pass_id, b_backing, b_off,
                                                                      b_sz, b_gva) &&
                            b_backing && b_sz) {
                            const bool dup = std::any_of(uav_bufs.begin(), uav_bufs.end(), [&](const ScannedBufUav& b) {
                                return b.backing == b_backing && b.backing_offset == b_off && b.backing_size == b_sz;
                            });
                            if (!dup)
                                uav_bufs.push_back({std::move(b_backing), b_off, b_sz, b_gva});
                        } else if (out_slot2_accesses && desc_bytes > 0) {
                            uint64_t s2_lo = 0, s2_hi = 0;
                            const uint64_t probe_bytes = (words[2] >= 0xFFFFFF00u) ? 16ull : desc_bytes;
                            if (gpu_memory_.slot2_checking().guest_span_for_device(bda, probe_bytes, s2_lo, s2_hi))
                                memory::Slot2Checking::append_interval(*out_slot2_accesses, s2_lo, s2_hi);
                        }
                    }
                    continue;
                }
                if (!is_img_desc) {
                    if (words[2] != 0u && (words[0] != 0u || (words[1] & 0xFFFFu) != 0u)) {
                        uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
                        if (bda & (1ull << 47u))
                            bda |= 0xFFFF000000000000ull;
                        const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
                        const uint64_t desc_bytes =
                            stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
                        uint64_t gva = 0;
                        if (desc_bytes > 0 && gpu_memory_.frame_arena_guest_for_device(bda, gva)) {
                            const uint32_t rbit = gpu_memory_.frame_arena_ring_slot_bit(gva, desc_bytes);
                            if (rbit) {
                                gpu_memory_.note_frame_arena_ring_reader_info(
                                    rbit, gva, desc_bytes, ev.pso_identity.empty() ? nullptr : ev.pso_identity.c_str(),
                                    slot.byte_offset);
                                if (out_ring_mask)
                                    *out_ring_mask |= rbit;
                            }
                            if (gpu_memory_.is_frame_arena_suffix_va(gva)) {
                                if (!rbit && out_fixed_spans)
                                    gpu_memory_.clip_frame_arena_suffix_fixed_spans(gva, desc_bytes, *out_fixed_spans);
                                if (seg_suffix_vsharp_checked < 16u) {
                                    gpu_memory_.verify_frame_arena_suffix_span(gva, desc_bytes, "desc_vsharp",
                                                                               ev.pso_identity.c_str(),
                                                                               ev.is_compute ? "cs" : "gfx");
                                    ++seg_suffix_vsharp_checked;
                                }
                            }
                        } else if (out_slot2_accesses) {
                            append_slot2_vsharp_from_words(words, gpu_memory_.slot2_checking(), *out_slot2_accesses);
                        }
                    }
                    continue;
                }
                const bool is_uav = (slot.kind == 1u);
                const uint32_t raw_idx = words[is_uav ? 7 : 0] & (DescriptorHeapStore::kMaxImageIndex - 1);
                if (!raw_idx)
                    continue;
                Image* im = nullptr;
                uint64_t slot2_img_gva = 0, slot2_img_bytes = 0;
                heaps_.with_owner(raw_idx, [&](void* raw) {
                    auto* iv = static_cast<ImageView*>(raw);
                    if (!iv || !iv->image)
                        return;
                    if (out_slot2_accesses && !iv->image->streamed_managed && iv->image->guest_va &&
                        iv->image->guest_bytes) {
                        slot2_img_gva = iv->image->guest_va;
                        slot2_img_bytes = iv->image->guest_bytes;
                    }
                    const bool want = iv->image->rt_pool_shared_memory ||
                                      (iv->image->rt_pool_planned && !iv->image->rt_pool_is_placed_alias);
                    if (want && iv->image->try_retain())
                        im = iv->image;
                });
                if (out_slot2_accesses && slot2_img_gva && slot2_img_bytes) {
                    uint64_t s2_lo = 0, s2_hi = 0;
                    if (gpu_memory_.slot2_checking().clip_to_range(slot2_img_gva, slot2_img_bytes, s2_lo, s2_hi))
                        memory::Slot2Checking::append_interval(*out_slot2_accesses, s2_lo, s2_hi);
                }
                if (!im)
                    continue;
                if (is_uav) {
                    if (std::find(uav_imgs.begin(), uav_imgs.end(), im) == uav_imgs.end())
                        uav_imgs.push_back(im);
                    else
                        im->release();
                } else {
                    const bool dup = std::any_of(srv_imgs.begin(), srv_imgs.end(),
                                                 [&](const ScannedSrv& s) { return s.image == im; });
                    if (!dup)
                        srv_imgs.push_back({im, slot.param, slot.byte_offset});
                    else
                        im->release();
                }
            }
            if (saw_pool_slot)
                rt_registry().note_pool_alias_desc_scan(srv_imgs.size(), uav_imgs.size());
            if (!uav_bufs.empty())
                rt_registry().note_pool_alias_buf_uav_writes(uav_bufs.size());
            for (const ScannedSrv& s : srv_imgs) {
                check_read_lifetime(s.image, ev.pass_id, ev.op, &ev.pso_identity, s.param, s.byte_offset);
                if (!s.image->rt_pool_shared_memory)
                    continue;
                rt_registry().note_pool_alias_read();
                PoolCheckingState snap{};
                bool hazard = false;
                {
                    std::lock_guard<std::mutex> lock(alias_.mutex);
                    auto it = alias_.pool_checking_state.find(s.image);
                    if (it != alias_.pool_checking_state.end() && it->second.overwritten_by_peer) {
                        snap = it->second;
                        hazard = true;
                    }
                }
                if (hazard) {
                    report_hazard(s.image, ev.pass_id, ev.op, snap, &ev.pso_identity, s.param, s.byte_offset);
                    if (!config_.continue_past_alias) {
                        for (const ScannedSrv& r : srv_imgs)
                            r.image->release();
                        for (Image* r : uav_imgs)
                            r->release();
                        return;
                    }
                }
            }
            for (Image* im : uav_imgs) {
                if (!im->rt_pool_shared_memory) {
                    std::lock_guard<std::mutex> lock(alias_.mutex);
                    PoolCheckingState& self = alias_.pool_checking_state[im];
                    self.has_own_write = true;
                    self.overwritten_by_peer = false;
                    spoil_nonpool_aliases_locked(*im);
                    continue;
                }
                rt_registry().note_pool_alias_write();
                peers.clear();
                if (im->rt_pool_backing)
                    im->rt_pool_backing->for_each_overlapping_member(im, [&](Image* m) { peers.push_back(m); });
                RtHazardTargetInfo winfo{};
                if (!peers.empty())
                    rt_registry().describe_target_for_hazard(im, winfo);
                apply_writer_to_peers(im, peers, winfo, ev.pass_id, ev.op);
            }
            for (const ScannedBufUav& b : uav_bufs) {
                rt_registry().note_pool_alias_write();
                peers.clear();
                b.backing->for_each_overlapping_range_member(b.backing_offset, b.backing_size, true, nullptr,
                                                             [&](Image* m) { peers.push_back(m); });
                if (!peers.empty()) {
                    RtHazardTargetInfo winfo{};
                    rt_registry().describe_buffer_for_hazard(b.guest_va, winfo);
                    apply_writer_to_peers(nullptr, peers, winfo, ev.pass_id, ev.op);
                }
            }
            for (const ScannedSrv& r : srv_imgs)
                r.image->release();
            for (Image* r : uav_imgs)
                r->release();
            break;
        }
        }
    }
}

} // namespace host::gfx
