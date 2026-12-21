#include <execinfo.h>
#include <atomic>
#include "gfx/native_binding_abi.h"
#include "gfx/vk_translate_internal.h"

namespace host::gfx::xlat_detail {
__attribute__((noinline)) void split_ref_anchor() { asm volatile(""); }

[[noreturn]] void stop_close(const char* fmt, uint64_t a, uint64_t b, uint64_t c) {
    char buf[512];
    std::snprintf(buf, sizeof buf, fmt, static_cast<unsigned long long>(a), static_cast<unsigned long long>(b),
                  static_cast<unsigned long long>(c));
    stop_loudly(buf, 0);
}

void Translator::note_seg_pipeline_use(bool is_compute, bool may_read_rt, bool may_read_images) noexcept {
    if (is_compute) {
        active_compute_rt_ = may_read_rt;
        active_compute_images_ = may_read_images;
    } else {
        active_gfx_rt_ = may_read_rt;
        active_gfx_images_ = may_read_images;
    }
    active_has_shader_ = true;
    if (may_read_images)
        seg_uses_images_ = true;
    seg_uses_buffers_ = true;
    if (may_read_rt)
        seg_uses_rt_ = true;
}

void Translator::finalize_seg_use_meta() noexcept {
    auto& seg = rec_->segments[seg_idx_];
    seg.may_read_tlas_or_as = seg_uses_rt_;
    seg.may_read_images = seg_uses_images_ || !seg.direct_images.empty() || seg.has_unknown_image_write;
    seg.may_access_buffers =
        seg_uses_buffers_ || seg_uses_images_ || seg_uses_rt_ || !seg.rt_ops.empty() || !seg.card_writes.empty() ||
        (seg_cb_content_ &
         (Recording::kSegCbWork | Recording::kSegCbMarker | Recording::kSegCbQuery | Recording::kSegCbOther)) != 0;
    seg.use_meta_resolved = true;
}

void Translator::note_pool_access_cold(Image* img, Recording::Segment::PoolAccessEvent::Kind kind, const char* op) {
    if (!img || img->rt_pool_is_placed_alias)
        return;
    const bool track = (kind == Recording::Segment::PoolAccessEvent::Kind::Read ||
                        kind == Recording::Segment::PoolAccessEvent::Kind::WriteInit)
                           ? (img->rt_pool_shared_memory || img->rt_pool_planned)
                           : img->rt_pool_shared_memory;
    if (!track)
        return;
    Recording::Segment::PoolAccessEvent ev{};
    ev.kind = kind;
    ev.order = alias_order_seq_++;
    ev.pass_id = cur_pass_id_;
    ev.image = img;
    ev.op = op;
    if (kind == Recording::Segment::PoolAccessEvent::Kind::Read && st_.pso) {
        const char* pso_id = "";
        (void)pipeline_checking_entry_key(st_.pso, false, pso_id);
        if (pso_id && pso_id[0])
            ev.pso_identity = pso_id;
    }
    rec_->segments[seg_idx_].pool_access_events.push_back(std::move(ev));
}

void Translator::note_pool_buffer_write_if_checking_cold(uint64_t va, const char* op) {
    std::shared_ptr<RtPoolBacking> backing;
    uint64_t off = 0, sz = 0;
    if (!rt_registry().lookup_pooled_buffer_by_va(va, backing, off, sz) || !backing || !sz)
        return;
    Recording::Segment::PoolAccessEvent ev{};
    ev.kind = Recording::Segment::PoolAccessEvent::Kind::BufferWrite;
    ev.order = alias_order_seq_++;
    ev.pass_id = cur_pass_id_;
    ev.buf_backing = backing;
    ev.buf_offset = off;
    ev.buf_bytes = sz;
    ev.buf_guest_va = va;
    ev.op = op;
    rec_->segments[seg_idx_].pool_access_events.push_back(std::move(ev));
}

void Translator::forget_bound_state() {
    bound_graphics_ = VK_NULL_HANDLE;
    pso_dyn_valid_ = false;
    fo_dyn_valid_ = false;
    fo_blend_en_count_ = fo_blend_eq_count_ = fo_write_mask_count_ = 0;
    active_fo_uses_const_blend_ = true;
    deferred_dyn_dirty_ = 0;
    blend_const_valid_ = false;
    stencil_ref_valid_ = false;
    depth_bounds_valid_ = false;
    topology_valid_ = false;
    vp_valid_ = false;
    sc_valid_ = false;
    ib_valid_ = false;
    bound_vb_valid_mask_ = 0;
    bound_compute_ = VK_NULL_HANDLE;
    valid_vbs_ = 0;
    st_.dirty = ~0u;
    st_.targets_changed = true;
    bind_flags_ |= kBindNoInitial;
    known_push_bytes_ = 0;
    if (binder_)
        binder_->invalidate_pushed();
    last_pushed_zero_span_addr_ = 0;
    last_pushed_heap_words_valid_ = false;
    last_pushed_quad_sample_mask_ = 0;
    last_pushed_quad_sample_mask_valid_ = false;
    applied_shading_rate_ = ~0u;
    forget_push_shadow(); // callers forget state after classic-descriptor work, which invalidates push data
}

void Translator::inv_reset_segment_cold() {
    inv_written_ranges_.clear();
    inv_seg_meta_ = RuntimeInvariants::SegmentMeta{};
    inv_seg_meta_.used_scoped_entry = !conservative_barriers_;
    inv_seg_meta_.compute_family = compute_family_;
    inv_depth_to_compute_ok_ = false;
    inv_depth_to_gfx_ok_ = false;
    inv_depth_to_dsv_ok_ = false;
    inv_storage_to_indirect_ok_ = false;
    inv_storage_to_compute_ok_ = false;
    inv_storage_to_gfx_ok_ = false;
}

void Translator::inv_on_barrier_cold(VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds,
                                     VkAccessFlags2 da) {
    if ((ss & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) && (sa & VK_ACCESS_2_MEMORY_WRITE_BIT) &&
        (ds & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) && (da & VK_ACCESS_2_MEMORY_READ_BIT)) {
        inv_seg_meta_.had_full_barrier = true;
    }
    if (RuntimeInvariants::barrier_covers_depth_to_stage(ss, sa, ds, da, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                         VK_ACCESS_2_SHADER_READ_BIT |
                                                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT))
        inv_depth_to_compute_ok_ = true;
    if (RuntimeInvariants::barrier_covers_depth_to_stage(
            ss, sa, ds, da,
            VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT))
        inv_depth_to_gfx_ok_ = true;
    if (RuntimeInvariants::barrier_covers_depth_to_stage(
            ss, sa, ds, da,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT))
        inv_depth_to_dsv_ok_ = true;
    if (RuntimeInvariants::barrier_covers_storage_to_stage(ss, sa, ds, da, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                                           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT))
        inv_storage_to_indirect_ok_ = true;
    if (RuntimeInvariants::barrier_covers_storage_to_stage(ss, sa, ds, da, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                           VK_ACCESS_2_SHADER_READ_BIT |
                                                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT))
        inv_storage_to_compute_ok_ = true;
    if (RuntimeInvariants::barrier_covers_storage_to_stage(
            ss, sa, ds, da,
            VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT))
        inv_storage_to_gfx_ok_ = true;

    if (!inv_written_ranges_.empty() && RuntimeInvariants::dst_covers_indirect(ds, da)) {
        uint8_t covered = 0;
        const bool ss_all = (ss & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0;
        if ((ss_all || (ss & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)) &&
            (sa & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)))
            covered |= kProdCompute;
        if ((ss_all || (ss & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)) &&
            (sa & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)))
            covered |= kProdGfxShader;
        if ((ss_all || (ss & (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
                              VK_PIPELINE_STAGE_2_CLEAR_BIT))) &&
            (sa & (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)))
            covered |= kProdTransfer;
        if (covered) {
            for (auto& r : inv_written_ranges_)
                r.prod_mask &= uint8_t(~covered);
            inv_written_ranges_.erase(std::remove_if(inv_written_ranges_.begin(), inv_written_ranges_.end(),
                                                     [](const InvWrittenRange& r) { return r.prod_mask == 0; }),
                                      inv_written_ranges_.end());
        }
    }
}

void Translator::inv_record_write_cold(uint64_t dev_va, uint64_t bytes, uint8_t prod_mask) {
    if (!dev_va || !bytes || bytes > UINT64_MAX - dev_va)
        return;
    const uint64_t hi = dev_va + bytes;
    bool merged_intra = false;
    for (auto& r : inv_written_ranges_) {
        if (r.lo == dev_va && r.hi == hi) {
            r.prod_mask |= prod_mask;
            merged_intra = true;
            break;
        }
    }
    if (!merged_intra && inv_written_ranges_.size() < 512)
        inv_written_ranges_.push_back({dev_va, hi, prod_mask});

    auto& seg_w = inv_seg_meta_.written_dev_ranges;
    uint64_t mlo = dev_va;
    uint64_t mhi = hi;
    size_t dst = 0;
    for (size_t i = 0; i < seg_w.size(); ++i) {
        if (seg_w[i].lo <= mhi && mlo <= seg_w[i].hi) {
            mlo = std::min(mlo, seg_w[i].lo);
            mhi = std::max(mhi, seg_w[i].hi);
        } else {
            seg_w[dst++] = seg_w[i];
        }
    }
    seg_w.resize(dst);
    if (seg_w.size() < 256)
        seg_w.push_back({mlo, mhi});
}

void Translator::for_each_compute_buffer_uav_impl(void (*fn)(uint64_t, uint64_t, bool, void*), void* user) {
    if (!binder_)
        return;
    if (const RootLayout* rl = binder_->layout(true)) {
        for (uint32_t i = 0; i < rl->parameters.size() && i < RootValues::kMaxParameters; ++i) {
            if (rl->parameters[i].parameter_type != 4u) // D3D12_ROOT_PARAMETER_TYPE_UAV
                continue;
            const uint64_t gva = binder_->view_value(true, i) & RootValues::kValueMask;
            if (!gva)
                continue;
            const memory::Classification cls = ctx_.gpu_memory().classification_of(gva);
            if (cls.row == memory::Row::NotGpu || cls.row == memory::Row::FrameSource)
                continue;
            const memory::GpuSpan sp = ctx_.gpu_memory().resolve(gva, 4);
            // Root UAVs carry only a base address in D3D12 (no byte size): sp.bytes is the remainder of the
            // enclosing backing allocation or slab.
            if (sp.buffer && sp.device_address && sp.bytes)
                fn(uint64_t(sp.device_address), uint64_t(sp.bytes), true, user);
        }
    }
    const TableUavSlots* slots = &compute_info_.uav_slots;
    if (!slots->known) {
        refresh_twin_layout_slots(binder_->layout(true));
        slots = &twin_layout_slots_;
    }
    if (slots->overflow)
        return;
    const HeapBinding& heap = binder_->resource_heap();
    if (!heap.game_va || !heap.bytes)
        return;
    for (uint32_t r = 0; r < slots->runs; ++r) {
        const TableUavSlots::Run& run = slots->run[r];
        const uint64_t table = binder_->view_value(true, run.parameter) & RootValues::kValueMask;
        if (!table || table < heap.game_va)
            continue;
        const uint64_t at = table + uint64_t(run.first) * 32u;
        const uint64_t bytes = uint64_t(run.count) * 32u;
        if (at < heap.game_va || at + bytes > heap.game_va + heap.bytes)
            continue;
        for (uint32_t s = 0; s < run.count; ++s) {
            uint32_t w[8] = {};
            std::memcpy(w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(at + uint64_t(s) * 32u), 32), 32);
            if (!native_abi::diagnostic_buffer_slot(w))
                continue;
            const uint64_t raw_dva = uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32);
            const uint64_t dva = static_cast<uint64_t>(static_cast<int64_t>(raw_dva << 16) >> 16);
            const uint32_t stride = (w[1] >> 16) & 0x3FFFu;
            const uint64_t span_bytes = stride ? uint64_t(w[2]) * stride : uint64_t(w[2]);
            if (!dva || !span_bytes)
                continue;
            fn(dva, span_bytes, false, user);
        }
    }
}

void Translator::inv_record_compute_uav_writes_cold(uint64_t exclude_lo, uint64_t exclude_hi) {
    auto overlaps_excluded = [&](uint64_t lo, uint64_t bytes) noexcept {
        if (exclude_lo >= exclude_hi || !lo || !bytes || bytes > UINT64_MAX - lo)
            return false;
        return lo < exclude_hi && exclude_lo < lo + bytes;
    };
    for_each_compute_buffer_uav([&](uint64_t dva, uint64_t bytes, bool root) {
        if (root) {
            // Only the base word range: the rest of the backing may hold unrelated sub-allocations (e.g. an
            // indirect argument buffer placed later in the same buffer).
            const uint64_t rbytes = std::min<uint64_t>(bytes, 16u);
            if (!overlaps_excluded(dva, rbytes))
                inv_record_write_cold(dva, rbytes, kProdCompute);
            return;
        }
        // Skip coarse whole-buffer views larger than kMaxTrackedUavWriteBytes (multi-frame / sub-allocated
        // shared rings accessed concurrently at disjoint offsets across frames or queues) and skip any UAV
        // view covering an ExecuteIndirect(Dispatch)'s own argument buffer (stale/shared table slot whose
        // shader writes disjoint subranges, never its own already-fetched indirect argument table).
        if (!RuntimeInvariants::instance().should_track_uav_write(bytes) || overlaps_excluded(dva, bytes))
            return;
        inv_record_write_cold(dva, bytes, kProdCompute);
    });
}

void Translator::inv_note_consumer_cold(bool is_compute, bool is_gfx, bool has_dsv, bool is_indirect) {
    if (is_compute && !inv_seg_meta_.read_compute) {
        inv_seg_meta_.read_compute = true;
        inv_seg_meta_.first_compute_had_depth_src = inv_depth_to_compute_ok_;
        inv_seg_meta_.first_compute_had_storage_src = inv_storage_to_compute_ok_;
    }
    if (is_gfx && !inv_seg_meta_.read_gfx) {
        inv_seg_meta_.read_gfx = true;
        inv_seg_meta_.first_gfx_had_depth_src = inv_depth_to_gfx_ok_;
        inv_seg_meta_.first_gfx_had_storage_src = inv_storage_to_gfx_ok_;
    }
    if (has_dsv && !inv_seg_meta_.read_depth_att) {
        inv_seg_meta_.read_depth_att = true;
        inv_seg_meta_.first_dsv_had_depth_src = inv_depth_to_dsv_ok_;
    }
    if (is_indirect && !inv_seg_meta_.read_indirect) {
        inv_seg_meta_.read_indirect = true;
        inv_seg_meta_.first_indirect_had_storage_src = inv_storage_to_indirect_ok_;
    }
}

void Translator::inv_finish_segment_cold() {
    RuntimeInvariants::instance().record_segment_meta(rec_->diag_rec_id, seg_idx_, std::move(inv_seg_meta_));
    inv_seg_meta_ = RuntimeInvariants::SegmentMeta{};
    inv_written_ranges_.clear();
}

ImageView* Translator::view_of(const HostDescriptor& d, DescriptorKind want, const char* what) {
    if (d.descriptor_kind() != want) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s: the descriptor is not a %s view (kind word 0x%llx)", what,
                      want == DescriptorKind::Rtv ? "render-target" : "depth-stencil",
                      static_cast<unsigned long long>(d.kind));
        stop_loudly(buf, 0);
    }
    ImageView* v = ctx_.views().lookup(d.payload);
    if (!v)
        stop_close("descriptor names view 0x%llx, which no longer exists (its image was destroyed)", d.payload);
    return v;
}

void Translator::note_segment_buffer_use_cold(uint64_t dev_va, uint64_t bytes) {
    if (!dev_va)
        return;
    auto& uses = rec_->segments[seg_idx_].buffer_uses;
    if (uses.size() < 32) {
        for (const auto& u : uses)
            if (u.dev_va == dev_va)
                return;
    } else {
        if (seg_seen_dev_vas_.empty()) {
            seg_seen_dev_vas_.reserve(64);
            for (const auto& u : uses)
                seg_seen_dev_vas_.insert(u.dev_va);
        }
        if (!seg_seen_dev_vas_.insert(dev_va).second)
            return;
    }
    uses.push_back({dev_va, bytes, "buf"});
}

void Translator::note_frame_suffix_read_cold(uint64_t va, uint64_t bytes, const char* op, bool for_read,
                                             const char* pso, const char* stage) {
    if (!va || !bytes || !ctx_.gpu_memory().is_frame_arena_va(va))
        return;
    auto& seg = rec_->segments[seg_idx_];
    // Ring-slot tracking covers all FrameArena rings (Pools 1..5, Sub390 Pool 6 VB/IB) and is independent of the
    // 64-entry parity cap so Execute always pins every ring reader/accessor before vkQueueSubmit2.
    const uint32_t rbit = ctx_.gpu_memory().frame_arena_ring_slot_bit(va, bytes);
    seg.frame_suffix_ring_mask |= rbit;
    if (!for_read)
        return;
    if (!ctx_.gpu_memory().is_frame_arena_suffix_va(va))
        return;
    if (!rbit)
        ctx_.gpu_memory().clip_frame_arena_suffix_fixed_spans(va, bytes, seg.frame_suffix_fixed_spans);
    auto& reads = seg.frame_suffix_reads;
    if (reads.size() >= 64u)
        return;
    for (const auto& r : reads)
        if (r.va == va && r.bytes >= bytes)
            return;
    Recording::Segment::FrameSuffixRead entry{};
    entry.va = va;
    entry.bytes = bytes;
    entry.op = op ? op : "?";
    if (pso && pso[0])
        entry.pso = pso;
    entry.stage = (stage && stage[0]) ? stage : "-";
    reads.push_back(std::move(entry));
}

void Translator::note_mem_watch_bind_cold(uint64_t va, uint64_t bytes, const char* op, bool is_write,
                                          const char* pso) noexcept {
    if (!rec_ || !va || !bytes || !ctx_.gpu_memory().mem_watch_overlaps_guest(va, bytes))
        return;
    auto& binds = rec_->segments[seg_idx_].mem_watch_binds;
    if (binds.size() >= 64u)
        return;
    for (const auto& b : binds)
        if (b.va == va && b.bytes >= bytes && b.is_write == is_write &&
            ((!b.op && !op) || (b.op && op && std::strcmp(b.op, op) == 0)))
            return;
    Recording::Segment::MemWatchBind entry{};
    entry.va = va;
    entry.bytes = bytes;
    entry.op = op ? op : "bind";
    if (pso && pso[0])
        entry.pso = pso;
    entry.is_write = is_write;
    binds.push_back(std::move(entry));
}

void Translator::note_mem_watch_bind_device_cold(uint64_t dev_va, uint64_t bytes, const char* op, bool is_write,
                                                 const char* pso) noexcept {
    if (!rec_ || !dev_va || !bytes)
        return;
    uint64_t gva = 0;
    if (!ctx_.gpu_memory().mem_watch_overlaps_device(dev_va, bytes, gva))
        return;
    note_mem_watch_bind_cold(gva, bytes, op, is_write, pso);
}

void Translator::note_slot2_access_cold(uint64_t va, uint64_t bytes) {
    uint64_t lo = 0, hi = 0;
    if (!ctx_.gpu_memory().slot2_checking().clip_to_range(va, bytes, lo, hi))
        return;
    memory::Slot2Checking::append_interval(rec_->segments[seg_idx_].slot2_accesses, lo, hi);
}

void Translator::note_cached_span_diag_cold(uint64_t va, uint64_t dev_va, uint64_t bytes) {
    if (__builtin_expect(ctx_.gpu_memory().has_mem_watch(), 0))
        note_mem_watch_bind_cold(va, bytes, "buf_span", false);
    if (__builtin_expect(detailed_fault_, 0))
        note_segment_buffer_use_cold(dev_va, bytes);
    if (__builtin_expect(ctx_.checking_mode(), 0)) {
        note_frame_suffix_read_cold(va, bytes, "buf_span");
        note_slot2_access_cold(va, bytes);
    }
}

memory::GpuSpan Translator::resolve(uint64_t address, uint64_t bytes, bool for_read) {
    memory::GpuSpan s = ctx_.gpu_memory().resolve(address, bytes);
    if (!s.buffer || s.bytes < bytes)
        stop_close("game GPU address 0x%llx (+%llu bytes) has no GPU buffer covering it", address, bytes);
    if (__builtin_expect(ctx_.gpu_memory().has_mem_watch(), 0))
        note_mem_watch_bind_cold(address, bytes, for_read ? "buf_span" : "buf_write", !for_read);
    if (__builtin_expect(detailed_fault_, 0))
        note_segment_buffer_use_cold(s.device_address, bytes);
    if (__builtin_expect(ctx_.checking_mode(), 0)) {
        note_frame_suffix_read_cold(address, bytes, "buf_span", for_read);
        note_slot2_access_cold(address, bytes);
    }
    return s;
}

memory::GpuSpan Translator::cached_span_miss(SpanCache& c, uint64_t va, uint64_t bytes) {
    const memory::GpuSpan s = resolve(va, bytes);
    if (s.row == memory::Row::Shared || s.row == memory::Row::CpuHeap) {
        c.span = s;
        c.va = va;
        c.non_aliased = (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.buffer)) != kGlobalBacking);
    } else {
        c.span = {};
        c.va = 0;
        c.non_aliased = false;
    }
    return s;
}

memory::GpuSpan Translator::inv_resolve_indirect_cold(SpanCache& cache, uint64_t va, uint64_t bytes, bool is_count,
                                                      const char* kind) {
    if (va == 0 || bytes == 0 || bytes > UINT64_MAX - va) {
        RuntimeInvariants::instance().check_indirect_arg_span(va, bytes, is_count, kind, memory::Row::NotGpu,
                                                              memory::Row::NotGpu, "invalid", false, 0);
        return cached_span(cache, va, bytes);
    }
    const memory::Classification cls0 = ctx_.gpu_memory().classification_of(va);
    const memory::Classification cls1 = ctx_.gpu_memory().classification_of(va + bytes - 1);
    const bool rows_ok = cls0.row != memory::Row::NotGpu && cls0.row != memory::Row::FrameSource &&
                         cls1.row != memory::Row::NotGpu && cls1.row != memory::Row::FrameSource;
    if (!rows_ok) {
        RuntimeInvariants::instance().check_indirect_arg_span(va, bytes, is_count, kind, cls0.row, cls1.row, cls0.pool,
                                                              false, 0);
        return cached_span(cache, va, bytes);
    }
    const memory::GpuSpan s = ctx_.gpu_memory().resolve(va, bytes);
    RuntimeInvariants::instance().check_indirect_arg_span(va, bytes, is_count, kind, cls0.row, cls1.row, cls0.pool,
                                                          s.buffer != VK_NULL_HANDLE, s.bytes);
    if (!s.buffer || s.bytes < bytes)
        stop_close("game GPU address 0x%llx (+%llu bytes) has no GPU buffer covering it", va, bytes);
    if (__builtin_expect(ctx_.gpu_memory().has_mem_watch(), 0))
        note_mem_watch_bind_cold(va, bytes, is_count ? "indirect_count" : "indirect_arg", false);
    if (__builtin_expect(detailed_fault_, 0))
        note_segment_buffer_use_cold(s.device_address, bytes);
    if (__builtin_expect(ctx_.checking_mode(), 0)) {
        note_frame_suffix_read_cold(va, bytes, is_count ? "indirect_count" : "indirect_arg");
        note_slot2_access_cold(va, bytes);
    }
    if (s.device_address && bytes <= UINT64_MAX - s.device_address) {
        const uint64_t lo = s.device_address;
        const uint64_t hi = lo + bytes;
        // Direct translator invariant: any pending guest barrier, deferred producer owed to kDomIndirect, or
        // deferred segment-entry dependency for kDomIndirect MUST already have been flushed before indirect fetch.
        const uint8_t missing_owed =
            uint8_t(owed_prods_[kDomIdxIndirect] | ((seg_entry_owed_ & kDomIndirect) ? 0x80u : 0u) |
                    (pb_.pending ? 0x40u : 0u));
        if (__builtin_expect(missing_owed != 0, 0)) {
            RuntimeInvariants::instance().note_indirect_missing_barrier(va, lo, bytes, is_count, kind, "owed-barrier",
                                                                        missing_owed);
        }
        for (const InvWrittenRange& r : inv_written_ranges_) {
            if (r.prod_mask && r.lo < hi && lo < r.hi) {
                RuntimeInvariants::instance().note_indirect_missing_barrier(va, lo, bytes, is_count, kind,
                                                                            "intra-segment", r.prod_mask);
                break;
            }
        }
        auto& ind_r = inv_seg_meta_.indirect_read_dev_ranges;
        bool dup_ind = false;
        for (const auto& e : ind_r) {
            if (e.lo == lo && e.hi == hi) {
                dup_ind = true;
                break;
            }
        }
        if (!dup_ind && ind_r.size() < 128)
            ind_r.push_back({lo, hi});
    }
    return s;
}

NvPerfRangeMeta& Translator::ensure_nvperf_seg_meta_cold() {
    auto& seg = rec_->segments[seg_idx_];
    if (!seg.nvperf_meta) {
        seg.nvperf_meta = std::make_shared<NvPerfRangeMeta>();
        seg.nvperf_meta->rec_id = rec_->diag_rec_id;
        seg.nvperf_meta->seg_idx = seg_idx_;
    }
    return *seg.nvperf_meta;
}

void Translator::nvperf_note_op_cold(bool is_compute, uint32_t count, uint32_t folded) {
    if (!count)
        return;
    auto& m = ensure_nvperf_seg_meta_cold();
    if (is_compute) {
        m.dispatches += count;
        m.folded_dispatches += folded;
    } else
        m.draws += count;
    if (!st_.pso)
        return;
    const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
    if (is_compute || pi.is_compute) {
        if (pi.stage_hash[0])
            m.note_shader(pi.stage_hash[0], NvPerfRangeMeta::kStageCs, count);
    } else {
        if (pi.stage_hash[1])
            m.note_shader(pi.stage_hash[1], NvPerfRangeMeta::kStagePs, count);
        if (pi.stage_hash[0])
            m.note_shader(pi.stage_hash[0], pi.is_mesh ? NvPerfRangeMeta::kStageMs : NvPerfRangeMeta::kStageVs, count);
        if (pi.stage_hash[2])
            m.note_shader(pi.stage_hash[2], NvPerfRangeMeta::kStageGs, count);
    }
}

void Translator::nvperf_note_rt_op_cold() {
    ++ensure_nvperf_seg_meta_cold().rt_ops;
}

void Translator::nvperf_note_label_cold(const char* label) {
    if (label && *label)
        ensure_nvperf_seg_meta_cold().note_label(label);
}

void Translator::emit_checkpoint_cold(uint32_t op_idx, uint8_t cmd_op, uint8_t phase) {
    flush_indirect_draw_run_if_active();
    const uint64_t m = ((uint64_t(rec_->diag_rec_id) & 0xFFFFFFFull) << 36) | ((uint64_t(op_idx) & 0xFFFFFFull) << 12) |
                       ((uint64_t(cmd_op) & 0xFFull) << 4) | (uint64_t(phase) & 0xFull);
    ctx_.cmd_set_checkpoint_nv()(cmd_, reinterpret_cast<void*>(uintptr_t(m)));
}

void Translator::crumb_slow(CmdOp op) {
    const uint32_t op_idx = diag_op_idx_ - 1; // the main loop numbers the operation before emitting it
    if (crumbs_) {
        write_recorded_breadcrumb(op_idx + 1, /*serialize=*/!rendering_);
        ++crumb_markers_;
        crumb_written_ = op_idx + 1; // this marker covers the run before it
    }
    new_trace_nonrun(op_idx, uint8_t(op)); // copies, clears, resolves: no pipeline
    trace_stale_ = true;                   // a run after it starts an entry of its own
}

void Translator::trace_submit_work(CmdOp op) {
    if (!trace_ops_)
        return;
    new_trace_nonrun(diag_op_idx_ - 1, uint8_t(op));
    trace_stale_ = true;
}

void Translator::record_list_pipeline() {
    list_last_pso_ = st_.pso;
    const void* ent = st_.pso ? pipeline_entry_of(st_.pso) : nullptr;
    if (!ent)
        return;
    auto& lp = rec_->list_pipelines;
    if (std::find(lp.begin(), lp.end(), ent) != lp.end())
        return;
    if (lp.size() >= Recording::kMaxListPipelines) {
        ++rec_->list_pipelines_overflow;
        return;
    }
    lp.push_back(ent);
}

void Translator::crumb_zero_work(CmdOp op) {
    if (trace_ops_)
        new_trace_nonrun(diag_op_idx_ - 1, uint8_t(op));
    trace_stale_ = true;
    // S5: Advance `run_last_` AFTER closing the prior run so flush_crumb() marks a trailing zero-work op complete
    // without extending the previous trace range.
    run_last_ = diag_op_idx_;
}

void Translator::refresh_trace_pso() noexcept {
    trace_pso_ = st_.pso;
    trace_pso_entry_ = st_.pso ? pipeline_entry_of(st_.pso) : nullptr;
    trace_pso_rl_[0] = st_.pso ? pipeline_root_layout(st_.pso, false) : nullptr;
    trace_pso_rl_[1] = st_.pso ? pipeline_root_layout(st_.pso, true) : nullptr;
    for (int k = 0; k < 2; ++k) {
        const RootLayout* own = st_.pso ? pipeline_own_root_layout(st_.pso, k != 0) : nullptr;
        trace_prog_rl_[k] = own ? own : trace_pso_rl_[k];
    }
    trace_pso_native_rq_ = (supports_native_rt_ && st_.pso && pipeline_rt_use(st_.pso) == PipelineRtUse::UsesRt)
                               ? Recording::kOpVarNativeRq
                               : 0;
}

const Translator::LayoutExtentsEntry* Translator::populate_layout_extents(const RootLayout* rl,
                                                                          const LayoutExtentsEntry* pinned) noexcept {
    uint32_t slot_idx;
    if (layout_extents_count_ < kLayoutExtentsCap) {
        slot_idx = layout_extents_count_++;
    } else {
        slot_idx = layout_extents_next_++ % kLayoutExtentsCap;
        if (&layout_extents_[slot_idx] == pinned)
            slot_idx = layout_extents_next_++ % kLayoutExtentsCap;
    }
    LayoutExtentsEntry& e = layout_extents_[slot_idx];
    e.layout = rl;
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(rl->parameters.size(), RootValues::kMaxParameters));
    e.nparams = n;
    for (uint32_t k = 0; k < n; ++k)
        e.slots[k] = rl->parameters[k].parameter_type == 0 ? table_slots(rl->parameters[k]) : UINT32_MAX;
    return &e;
}

const Translator::LayoutExtentsEntry* Translator::find_layout_extents(const RootLayout* rl,
                                                                      const LayoutExtentsEntry* pinned) noexcept {
    if (!rl)
        return nullptr;
    for (uint32_t i = 0; i < layout_extents_count_; ++i)
        if (layout_extents_[i].layout == rl)
            return &layout_extents_[i];
    return populate_layout_extents(rl, pinned);
}

void Translator::new_trace_nonrun(uint32_t op_idx, uint8_t cmd_op) {
    close_run();
    trace_run_ = false;
    Recording::OpTrace t{};
    t.first = op_idx;
    t.last = op_idx;
    t.op = cmd_op;
    rec_->op_trace.push_back(t);
    trace_last_ = &rec_->op_trace.back(); // valid until the next push, which sets it again
}

void Translator::write_owed_crumb_zero() {
    crumb_zero_in_cb_ = crumb_zero_owed_;
    if (crumb_zero_owed_) {
        ctx_.write_breadcrumb(cmd_, rec_->breadcrumb_slot, 0);
        ++crumb_markers_;
    }
}

void Translator::flush_crumb_slow() {
    flush_indirect_draw_run_if_active();
    write_recorded_breadcrumb(run_last_, /*serialize=*/!rendering_);
    ++crumb_markers_;
    crumb_written_ = run_last_;
}

void Translator::end_rendering_slow() {
    flush_indirect_draw_run_if_active();
    end_in_rendering_vk_queries("render_pass_end");
    record_cmd(vkCmdEndRendering);
    emit_checkpoint(diag_op_idx_, 0, 2);
    rendering_ = false;
    if (__builtin_expect(capturing_ && cap_draw_count_ > 0, 0)) {
        FrameCaptureExecMeta em = make_capture_exec_meta(cap_first_pi_, cap_pass_pipe_mode_);
        em.override_active = cap_pass_override_active_;
        em.direct_override_fallbacks = cap_pass_override_fallbacks_;
        ctx_.frame_capture().record_render_pass(*rec_, cmd_, capture_frame_, cap_draw_count_, cap_first_pi_,
                                                cap_extra_ps_, cap_extra_ps_count_, active_rtvs_, active_rtv_count_,
                                                active_dsv_, active_ext_, &em);
        cap_draw_count_ = 0;
        cap_extra_ps_count_ = 0;
        cap_pass_pipe_mode_ = CapturePipeMode::Generic;
        cap_pass_override_active_ = false;
        cap_pass_override_fallbacks_ = 0;
    }
    for (uint32_t i = 0; i < active_rtv_count_; ++i)
        if (active_rtvs_[i])
            record_stored(active_rtvs_[i]->image, false);
    if (active_dsv_)
        record_stored(active_dsv_->image, false);
    active_rtv_count_ = 0;
    active_dsv_ = nullptr;
    active_dsv_flags_ = 0;
    flush_crumb(); // a pass boundary ends a run of draws; run outside the render pass so full-mode barriers are valid
    if (__builtin_expect(split_open_, 0) && split_seg_ == seg_idx_) {
        split_finish(); // perf-frametime: the split stretch's render pass ended: record its prologue
    }
}

void Translator::refresh_compute_info_slow() {
    compute_info_ = pipeline_compute_info(st_.pso);
    compute_all_addrs_from_desc_ = compute_info_.all_addresses_from_descriptors;
    compute_pso_ = st_.pso;
    if (st_.pso) {
        compute_prog_hash_ = pipeline_program_hash(st_.pso);
        compute_own_layout_ = pipeline_own_root_layout(st_.pso, true);
        compute_used_slots_ = pipeline_used_table_slots(st_.pso);
        compute_is_lowering_ = is_native_depth_copy_hash(compute_prog_hash_) ||
                               compute_prog_hash_ == kPostfxDepthUpscaleHash ||
                               compute_prog_hash_ == kComputeGraphZeroOpHash;
        compute_batch_override_reject_ =
            compute_info_.dlss_rr_bypass || (ctx_.config().diag.shader_is_overridden(compute_prog_hash_) &&
                                             !ctx_.config().diag.shader_has_batched_override(compute_prog_hash_));
        compute_batch_static_ok_ = compute_info_.pipeline != VK_NULL_HANDLE &&
                                   compute_info_.launch == LaunchLayout::RootRegisters &&
                                   !compute_info_.reads_thread_counts && compute_info_.wave_groups != 0 &&
                                   !compute_is_lowering_ && !(pgo_enabled_this_close_ && pipeline_pgo_active(st_.pso));
        compute_batch_skip_scan_ = compute_batch_static_ok_ && batched_compute_pipeline_skip_scan(st_.pso);
        note_seg_pipeline_use(true, compute_info_.uses_rt, compute_info_.uses_images);
    } else {
        compute_prog_hash_ = 0;
        compute_own_layout_ = nullptr;
        compute_used_slots_ = nullptr;
        compute_is_lowering_ = false;
        compute_batch_static_ok_ = false;
        compute_batch_override_reject_ = false;
        compute_batch_skip_scan_ = false;
    }
}

VkCommandBuffer Translator::acquire_segment_cb(bool compute_fam) {
    const uint32_t fam_idx = (compute_fam && ctx_.dedicated_compute()) ? 1u : 0u;
    return ctx_.acquire_command_buffer(*rec_, compute_fam, &pool_lease_[fam_idx]);
}

void Translator::release_pool_leases() noexcept {
    ctx_.release_command_pool_lease(pool_lease_[0]);
    ctx_.release_command_pool_lease(pool_lease_[1]);
}

void Translator::finish_segment_cb_content() {
    Recording::Segment& seg = rec_->segments[seg_idx_];
    uint8_t content = seg_cb_content_;
    // Checking mode and captures record checks and copies of their own into the buffer: keep it.
    if (__builtin_expect(cb_open_ && (capturing_ || RuntimeInvariants::enabled()), 0))
        content |= Recording::kSegCbOther;
    seg.cb_content = content;
    // F-1 S3: Never skip a barrier-only segment that owns native RT ops or submit-time DLSS evaluations (e.g.
    // CopyRaytracingAccelerationStructure / DlssEvaluate rely on the segment's leading barrier to order prior
    // work).
    seg.cb_skip = !cb_open_ || content == 0 ||
                  (!conservative_barriers_ && content == Recording::kSegCbBarrier && seg.rt_ops.empty() &&
                   seg.dlss_evals.empty() && seg.dlss_nr_evals.empty() && seg.emitted_pool_handoffs.empty());
    if (crumb_zero_in_cb_) {
        crumb_zero_owed_ = seg.cb_skip; // the next segment buffer starts the slot instead
        // Left out, the first buffer cannot reset the slot on a replay: the submission does it from the CPU.
        seg.crumb_reset_slot = seg.cb_skip && seg_idx_ == 0 ? rec_->breadcrumb_slot : UINT32_MAX;
    }
    if (cb_open_ && list_crumbs_ && !seg.cb_skip) { // GFX_BREADCRUMBS=list: finished through this buffer's last op
        write_recorded_breadcrumb(diag_op_idx_);
        ++crumb_markers_;
    }
    seg_cb_content_ = 0;
}

void Translator::end_shader_run() {
    profile_span_end(shader_run_query_, Recording::kProfileShaderRun, shader_run_dispatches_);
    shader_run_query_ = UINT32_MAX;
    shader_run_dispatches_ = 0;
}

void Translator::profile_shader_work(CmdOp op) {
    if (op == CmdOp::WriteDword || op == kCmdOpWriteQword || op == CmdOp::WriteTimestamp || op == CmdOp::BeginQuery ||
        op == CmdOp::EndQuery)
        return;
    shader_run_selected_ = false;
    if (op == CmdOp::Dispatch || op == CmdOp::ExecuteIndirect) {
        const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
        shader_run_selected_ = pi.is_compute && ctx_.frame_profile_matches_shader(pi.stage_hash[0]);
    }
    if (!shader_run_selected_ && shader_run_query_ != UINT32_MAX)
        end_shader_run();
}

void Translator::note_shader_run_dispatch(uint32_t count) {
    if (shader_run_query_ == UINT32_MAX)
        shader_run_query_ = profile_list_begin();
    shader_run_dispatches_ += count;
}

void Translator::note_capture_draw(SurveyOpKind survey_kind, uint32_t d0, uint32_t d1, uint32_t d2) {
    const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
    ctx_.frame_capture().record_survey_draw(*rec_, capture_frame_, survey_kind, pi, binder_, d0, d1, d2,
                                            diag_op_idx_ - 1);
    watch_this_draw_ = ctx_.frame_capture().watches_draws_into(active_rtvs_, active_rtv_count_);
    ctx_.frame_capture().record_draw_inputs(*rec_, capture_frame_, pi, binder_, watch_this_draw_);
    if (cap_draw_count_++ == 0) {
        cap_first_pi_ = pi;
        cap_extra_ps_count_ = 0;
        cap_pass_pipe_mode_ = last_pipe_mode_;
        cap_pass_override_active_ = false;
        cap_pass_override_fallbacks_ = 0;
    } else if (pi.stage_hash[1] && pi.stage_hash[1] != cap_first_pi_.stage_hash[1]) {
        bool seen = false;
        for (uint32_t i = 0; i < cap_extra_ps_count_; ++i)
            if (cap_extra_ps_[i] == pi.stage_hash[1])
                seen = true;
        if (!seen && cap_extra_ps_count_ < 4u)
            cap_extra_ps_[cap_extra_ps_count_++] = pi.stage_hash[1];
    }
    const bool draw_has_ov = pi_has_shader_override(pi);
    if (draw_has_ov && last_pipe_mode_ == CapturePipeMode::GenericFallback)
        ++cap_pass_override_fallbacks_;
    else if (draw_has_ov)
        cap_pass_override_active_ = true;
    if (last_pipe_mode_ == CapturePipeMode::GenericFallback)
        cap_pass_pipe_mode_ = CapturePipeMode::GenericFallback;
    else if (cap_pass_pipe_mode_ == CapturePipeMode::Generic && last_pipe_mode_ != CapturePipeMode::Generic)
        cap_pass_pipe_mode_ = last_pipe_mode_;
}

uint32_t Translator::profile_span_begin_slow(bool compute) {
    const uint32_t q = profile_alloc_pair().second;
    profile_stamp_slow(q, compute);
    return q;
}

uint32_t Translator::profile_list_begin() {
    if (__builtin_expect(!profile_lists_, 1))
        return UINT32_MAX;
    const uint32_t q = profile_alloc_pair().second;
    profile_stamp_slow(q, false);
    return q;
}

void Translator::profile_stamp_slow(uint32_t q, bool compute) {
    if (compute && ctx_.frame_profile_drain_compute())
        emit_full_dep();
    record_cmd(vkCmdWriteTimestamp2, kProfileStamp, rec_->profile_ts_pools[q / Recording::kProfileTsPerPool],
               q % Recording::kProfileTsPerPool);
}

void Translator::profile_dispatch_end(uint32_t q, const uint32_t groups[3]) {
    profile_stamp(q + 1, true);
    const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
    rec_->profile_ops.push_back({1,
                                 0,
                                 0,
                                 0,
                                 groups[0],
                                 groups[1],
                                 groups[2],
                                 compute_info_.console_group[0],
                                 compute_info_.console_group[1],
                                 compute_info_.console_group[2],
                                 0,
                                 0,
                                 pi.pso_hash,
                                 {pi.stage_hash[0], pi.stage_hash[1], pi.stage_hash[2]},
                                 q,
                                 q + 1,
                                 UINT32_MAX,
                                 cur_pass_id_});
}

void Translator::profile_span_end_slow(uint32_t q, uint8_t kind, uint64_t amount, bool with_pso) {
    profile_stamp_slow(q + 1, kind == Recording::kProfileDispatchIndirect);
    Recording::ProfileOp op{};
    op.kind = kind;
    op.dim0 = uint32_t(amount);
    op.dim1 = uint32_t(amount >> 32);
    if (with_pso) {
        const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
        op.pso_hash = pi.pso_hash;
        for (int i = 0; i < 3; ++i)
            op.stage_hash[i] = pi.stage_hash[i];
    }
    op.ts_begin = q;
    op.ts_end = q + 1;
    op.pass_id = cur_pass_id_;
    rec_->profile_ops.push_back(op);
}

} // namespace host::gfx::xlat_detail
