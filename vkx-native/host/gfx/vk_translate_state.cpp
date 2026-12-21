#include "gfx/vk_translate_internal.h"
#include "gfx/ab_toggle.h"
#include <atomic>
#include <cstdio>

namespace host::gfx {

namespace xlat_detail {

void Translator::apply_root_sig(bool compute, void* ptr) {
    cur_sig_[compute] = ptr;
    trace_stale_ = true;
    trace_views_cache_[compute].valid = false;
    trace_tables_cache_[compute].valid = false;
    if (!compute)
        gfx_uav_dirty_ = true;
    ensure_binder();
    binder_->set_signature(compute, root_layout_of(ptr), root_key_of(ptr));
}

// Stage 3E-3A: Once-per-(device, pso, depth_image) claim for depth-twin diagnostic logging in `twin_views_of_dispatch`,
// checked BEFORE scanning SRV descriptor slots, acquiring heap owner locks, and formatting the `reads` string.
struct TwinDiagKey {
    const VkDeviceContext* ctx = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    const void* pso = nullptr;
    const Image* depth = nullptr;
    uint64_t image_id = 0;
    bool operator==(const TwinDiagKey& o) const noexcept {
        return ctx == o.ctx && device == o.device && pso == o.pso && depth == o.depth && image_id == o.image_id;
    }
};
bool claim_twin_diag_once(const VkDeviceContext* ctx, const void* pso, const Image* depth) noexcept {
    static std::mutex mu;
    static std::vector<TwinDiagKey> seen;
    const TwinDiagKey key{ctx, ctx->device(), pso, depth, depth ? depth->image_id : 0};
    std::lock_guard<std::mutex> lk(mu);
    for (const TwinDiagKey& e : seen)
        if (e == key)
            return false;
    seen.push_back(key);
    return true;
}

void Translator::alias_draw(uint32_t todo) {
    alias_seen_ |= todo;
    auto emit_aspect = [&](Image* img, ImageView* v, Recording::AliasEvent::Kind kind, const char* what,
                           uint8_t aspects) {
        const uint16_t bm = uint16_t(v->key.base_mip), mc = uint16_t(v->key.mip_count);
        const uint16_t bl = uint16_t(v->key.base_layer), lc = uint16_t(v->key.layer_count);
        if (st_.scissor_count > 0) {
            const uint32_t n = std::min<uint32_t>(st_.scissor_count, State::kMaxViewports);
            for (uint32_t s = 0; s < n; ++s) {
                const int32_t x0 = std::clamp(st_.scissors[s].left, 0, int32_t(active_ext_.width));
                const int32_t y0 = std::clamp(st_.scissors[s].top, 0, int32_t(active_ext_.height));
                const int32_t x1 = std::clamp(st_.scissors[s].right, 0, int32_t(active_ext_.width));
                const int32_t y1 = std::clamp(st_.scissors[s].bottom, 0, int32_t(active_ext_.height));
                if (x0 < x1 && y0 < y1)
                    alias_event(img, kind, what,
                                {bm, mc, bl, lc, uint32_t(x0), uint32_t(y0), uint32_t(x1), uint32_t(y1), aspects});
            }
        } else {
            alias_event(img, kind, what, {bm, mc, bl, lc, 0, 0, active_ext_.width, active_ext_.height, aspects});
        }
    };
    for (uint32_t i = 0; i < 8; ++i) {
        if (todo & (1u << i))
            emit_aspect(alias_rt_[i], alias_view_[i], Recording::AliasEvent::Read, "a blended draw into",
                        uint8_t(VK_IMAGE_ASPECT_COLOR_BIT));
        if (todo & (1u << (i + 9)))
            alias_event(alias_rt_[i], Recording::AliasEvent::Write, "a draw into");
    }
    if (todo & (1u << 8))
        emit_aspect(alias_rt_[8], alias_view_[8], Recording::AliasEvent::Read, "a depth-tested draw into",
                    uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT));
    if (todo & (1u << 18))
        emit_aspect(alias_rt_[8], alias_view_[8], Recording::AliasEvent::Read, "a stencil-tested draw into",
                    uint8_t(VK_IMAGE_ASPECT_STENCIL_BIT));
    if (todo & ((1u << 17) | (1u << 19)))
        alias_event(alias_rt_[8], Recording::AliasEvent::Write, "a draw into");
}

void Translator::refresh_gfx_uav_layout(const void* pso, const RootLayout* prog_layout,
                                        const RootLayout* bound_layout) noexcept {
    gfx_uav_pso_ = pso;
    gfx_uav_prog_layout_ = prog_layout;
    gfx_uav_bound_layout_ = bound_layout;
    gfx_uav_scanned_seg_gen_ = 0;
    bool own_unbounded = false;
    bool own_directly_indexed = false;
    const TableUavSlots own_slots =
        pso ? pipeline_graphics_uav_slots(pso, own_unbounded, own_directly_indexed) : TableUavSlots{};
    if (own_slots.known) {
        // Authoritative PRIV/RTS0 layout decoded from this pipeline's own stages: never merge Q38-shared
        // ID3D12RootSignature table ranges whose extents can overshoot small Range C tables into adjacent CBVs.
        gfx_uav_slots_ = own_slots;
        gfx_uav_unknown_ = own_unbounded || own_directly_indexed || own_slots.overflow;
    } else {
        const RootLayout* scan = prog_layout ? prog_layout : bound_layout;
        const bool direct_indexed = (prog_layout && (prog_layout->flags & kRootHeapDirectlyIndexed)) ||
                                    (bound_layout && (bound_layout->flags & kRootHeapDirectlyIndexed));
        gfx_uav_unknown_ = !scan || direct_indexed;
        bool scan_unbounded = false;
        gfx_uav_slots_ = scan ? bounded_table_uav_slots(*scan, scan_unbounded) : TableUavSlots{};
        if (gfx_uav_slots_.overflow || scan_unbounded)
            gfx_uav_unknown_ = true;
        if (prog_layout && bound_layout && prog_layout != bound_layout) {
            bool bound_unbounded = false;
            const TableUavSlots bs = bounded_table_uav_slots(*bound_layout, bound_unbounded);
            if (bound_unbounded || bs.overflow)
                gfx_uav_unknown_ = true;
            for (uint32_t i = 0; i < bs.runs; ++i) {
                bool dup = false;
                for (uint32_t j = 0; j < gfx_uav_slots_.runs; ++j) {
                    if (gfx_uav_slots_.run[j].parameter == bs.run[i].parameter &&
                        gfx_uav_slots_.run[j].first == bs.run[i].first &&
                        gfx_uav_slots_.run[j].count == bs.run[i].count) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (gfx_uav_slots_.runs < TableUavSlots::kMaxRuns)
                        gfx_uav_slots_.run[gfx_uav_slots_.runs++] = bs.run[i];
                    else
                        gfx_uav_unknown_ = true;
                }
            }
        }
    }
    uint64_t mask = 0;
    for (uint32_t i = 0; i < gfx_uav_slots_.runs; ++i)
        if (gfx_uav_slots_.run[i].parameter < RootValues::kMaxParameters)
            mask |= 1ull << gfx_uav_slots_.run[i].parameter;
    gfx_uav_param_mask_ = mask;
}

void Translator::record_pool_desc_scan_slow(bool compute, const char* op) {
    if (!binder_ || (compute && binder_->table_form()))
        return;
    if (st_.pso != trace_pso_)
        refresh_trace_pso();
    const RootLayout* fallback = st_.pso ? pipeline_own_root_layout(st_.pso, compute) : nullptr;
    if (!fallback)
        fallback = trace_pso_rl_[compute ? 1 : 0];
    if (!fallback)
        fallback = binder_->layout(compute);
    // Record bound root CBV/SRV Range D/E parity reads in each consuming segment (handles segment-split inheritance
    // and never attributes unused root-view binds).
    const char* pso_id = "";
    if (st_.pso)
        (void)pipeline_checking_entry_key(st_.pso, compute, pso_id);
    const char* stage_str = compute ? "cs" : "gfx";
    const RootLayout* view_layout = binder_->layout(compute) ? binder_->layout(compute) : fallback;
    if (view_layout) {
        const size_t n = std::min<size_t>(view_layout->parameters.size(), RootValues::kMaxParameters);
        for (size_t p = 0; p < n; ++p) {
            const uint32_t pt = view_layout->parameters[p].parameter_type;
            if (pt != 2u /*ROOT_CBV*/ && pt != 3u /*ROOT_SRV*/ && pt != 4u /*ROOT_UAV*/)
                continue;
            const uint64_t va = binder_->view_value(compute, uint32_t(p)) & RootValues::kValueMask;
            if (va) {
                const bool is_read = (pt != 4u);
                note_frame_suffix_read_cold(va, pt == 2u ? 16u : 4u,
                                            pt == 2u ? "root_cbv" : (pt == 3u ? "root_srv" : "root_uav"), is_read,
                                            pso_id, stage_str);
                note_slot2_access_cold(va, pt == 2u ? 16u : 4u);
            }
        }
    }
    rt_pool_checking_record_desc_scan(st_.pso, compute, *binder_, fallback, cur_pass_id_, op, *rec_, seg_idx_,
                                      alias_order_seq_, &ctx_.gpu_memory());
}

void Translator::record_mem_watch_bindings_cold(bool compute, const char* /*op*/) {
    if (!rec_ || !binder_ || !ctx_.gpu_memory().has_mem_watch())
        return;
    if (compute && binder_->table_form())
        return;
    const char* pso_id = "";
    if (st_.pso)
        (void)pipeline_checking_entry_key(st_.pso, compute, pso_id);
    const RootLayout* layout = binder_->layout(compute);
    if (!layout && st_.pso)
        layout = pipeline_own_root_layout(st_.pso, compute);
    if (!layout)
        return;
    const HeapBinding& heap = binder_->resource_heap();
    const bool have_heap = (heap.game_va != 0 && heap.bytes != 0 && heap.game_va <= UINT64_MAX - heap.bytes);
    const uint64_t heap_end = have_heap ? (heap.game_va + heap.bytes) : 0ull;
    const size_t nparams = std::min<size_t>(layout->parameters.size(), RootValues::kMaxParameters);
    for (size_t p = 0; p < nparams; ++p) {
        const RootParameterLayout& param = layout->parameters[p];
        if (param.parameter_type == 2u || param.parameter_type == 3u || param.parameter_type == 4u) {
            const uint64_t va = binder_->view_value(compute, uint32_t(p)) & RootValues::kValueMask;
            if (va) {
                const bool is_uav = (param.parameter_type == 4u);
                note_mem_watch_bind_cold(va, param.parameter_type == 2u ? 16u : 4u,
                                         param.parameter_type == 2u ? "root_cbv" : (is_uav ? "root_uav" : "root_srv"),
                                         is_uav, pso_id);
            }
            continue;
        }
        if (param.parameter_type != 0u || !have_heap)
            continue;
        const uint64_t table = binder_->view_value(compute, uint32_t(p)) & RootValues::kValueMask;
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
            if (range.range_type == 3u) // SAMPLER
                continue;
            const uint32_t count = std::min<uint32_t>(range.num_descriptors, 64u);
            const uint64_t rel_off = uint64_t(first) * 32u;
            if (rel_off >= heap_end - table)
                continue;
            const uint64_t at = table + rel_off;
            const uint64_t bytes = uint64_t(count) * 32u;
            if (at < heap.game_va || bytes > heap_end - at)
                continue;
            const bool is_uav = (range.range_type == 1u);
            const char* dop = (range.range_type == 2u) ? "desc_cbv" : (is_uav ? "desc_uav" : "desc_srv");
            for (uint32_t s = 0; s < count; ++s) {
                uint32_t w[4]{};
                memory::descriptor_snapshot_words(reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u), w, 4u);
                if ((w[3] >> 30u) != 0u || w[2] == 0u || (w[0] == 0u && (w[1] & 0xFFFFu) == 0u))
                    continue;
                uint64_t bda = uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32u);
                if (bda & (1ull << 47u))
                    bda |= 0xFFFF000000000000ull;
                const uint32_t stride = (w[1] >> 16u) & 0x3FFFu;
                const uint64_t desc_bytes = stride ? (uint64_t(w[2]) * uint64_t(stride)) : uint64_t(w[2]);
                if (desc_bytes > 0)
                    note_mem_watch_bind_device_cold(bda, desc_bytes, dop, is_uav, pso_id);
            }
        }
    }
}

void Translator::record_graphics_uav_writes_slow() {
    gfx_uav_dirty_ = false;
    if (__builtin_expect(!binder_, 0)) {
        rec_->segments[seg_idx_].has_unknown_image_write = true;
        return;
    }
    if (__builtin_expect(st_.pso != trace_pso_, 0))
        refresh_trace_pso();
    const RootLayout* prog_layout = trace_pso_rl_[0];
    const RootLayout* bound_layout = binder_->layout(false);
    if (__builtin_expect(
            st_.pso != gfx_uav_pso_ || prog_layout != gfx_uav_prog_layout_ || bound_layout != gfx_uav_bound_layout_, 0))
        refresh_gfx_uav_layout(st_.pso, prog_layout, bound_layout);
    if (__builtin_expect(gfx_uav_unknown_, 0)) {
        rec_->segments[seg_idx_].has_unknown_image_write = true;
    }
    if (__builtin_expect(gfx_uav_slots_.runs == 0, 1)) {
        gfx_uav_scanned_seg_gen_ = uav_seg_gen_;
        return;
    }
    const HeapBinding& heap = binder_->resource_heap();
    const bool same_seg_and_heap = (gfx_uav_scanned_seg_gen_ == uav_seg_gen_) &&
                                   (gfx_uav_scanned_heap_va_ == heap.game_va) &&
                                   (gfx_uav_scanned_heap_bytes_ == heap.bytes);
    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    bool touched_depth_twin = false;
    for (uint32_t r = 0; r < gfx_uav_slots_.runs; ++r) {
        const TableUavSlots::Run& run = gfx_uav_slots_.run[r];
        const uint64_t table = binder_->view_value(false, run.parameter) & RootValues::kValueMask;
        if (same_seg_and_heap && table == gfx_uav_scanned_tables_[r])
            continue;
        if (!table) {
            gfx_uav_scanned_tables_[r] = 0;
            continue;
        }
        const uint64_t at = table + uint64_t(run.first) * 32u;
        const uint64_t bytes = uint64_t(run.count) * 32u;
        if (__builtin_expect(!heap.game_va || at < heap.game_va || bytes > heap.bytes ||
                                 at + bytes > heap.game_va + heap.bytes,
                             0)) {
            rec_->segments[seg_idx_].has_unknown_image_write = true;
            gfx_uav_scanned_seg_gen_ = 0;
            return;
        }
        for (uint32_t s = 0; s < run.count; ++s) {
            const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
            uint32_t index = 0;
            const bool first_in_seg = read_and_record_uav_word7(word7, index);
            if (__builtin_expect(index != 0 && heaps.storage_twin(index), 0)) {
                prepare_graphics_depth_uav_twin(index, cur_ind_ != nullptr);
                touched_depth_twin = true;
                continue;
            }
            if (index != 0 && (first_in_seg || !seen_shared_pool_imgs_.empty())) {
                Image* uav_img = nullptr;
                heaps.with_owner(index, [&](void* raw) {
                    auto* iv = static_cast<ImageView*>(raw);
                    if (iv && iv->image && iv->image->try_retain())
                        uav_img = iv->image;
                });
                if (uav_img) {
                    // S4: Keep Close-time UAV image in `first_use` for lifetime & initialization, while letting
                    // live `uav_reads` slot matching decide which image this volatile descriptor blocks. Check alias
                    // handoff even when slot telemetry was already emitted for this segment (e.g. A -> B -> A).
                    if (first_in_seg)
                        use_image(uav_img, /*volatile_uav_ref=*/true, /*is_write=*/true);
                    if (!aliases_bound_render_target(uav_img))
                        trigger_intralist_pool_handoff(uav_img, kDomGfxShader);
                    uav_img->release();
                }
            }
        }
        gfx_uav_scanned_tables_[r] = table;
    }
    gfx_uav_scanned_seg_gen_ = touched_depth_twin ? 0u : uav_seg_gen_;
    gfx_uav_scanned_heap_va_ = heap.game_va;
    gfx_uav_scanned_heap_bytes_ = heap.bytes;
}

uint32_t Translator::read_uav_word7_cached(const uint32_t* word7) {
    ensure_uav_cache();
    size_t cap = uav_cache_cap_;
    size_t h = (reinterpret_cast<uintptr_t>(word7) >> 5) * 0x9E3779B97F4A7C15ull >> 40;
    for (size_t i = 0; i < cap; ++i) {
        UavWord7CacheEntry& slot = uav_cache_data_[(h + i) & (cap - 1)];
        if (slot.word7 == word7)
            return slot.index;
        if (!slot.word7) {
            if ((uav_cache_used_ + 1) * 4 >= cap * 3) {
                rehash_uav_cache();
                cap = uav_cache_cap_;
                for (size_t j = 0; j < cap; ++j) {
                    UavWord7CacheEntry& rslot = uav_cache_data_[(h + j) & (cap - 1)];
                    if (!rslot.word7) {
                        const uint32_t index = read_uav_word7(word7) & (DescriptorHeapStore::kMaxImageIndex - 1);
                        rslot = {word7, index, 0};
                        ++uav_cache_used_;
                        return index;
                    }
                }
            }
            const uint32_t index = read_uav_word7(word7) & (DescriptorHeapStore::kMaxImageIndex - 1);
            slot = {word7, index, 0};
            ++uav_cache_used_;
            return index;
        }
    }
    return read_uav_word7(word7) & (DescriptorHeapStore::kMaxImageIndex - 1);
}

bool Translator::read_and_record_uav_word7(const uint32_t* word7, uint32_t& out_index) {
    ensure_uav_cache();
    size_t cap = uav_cache_cap_;
    const size_t h = (reinterpret_cast<uintptr_t>(word7) >> 5) * 0x9E3779B97F4A7C15ull >> 40;
    for (size_t i = 0; i < cap; ++i) {
        UavWord7CacheEntry& slot = uav_cache_data_[(h + i) & (cap - 1)];
        if (slot.word7 == word7) {
            out_index = slot.index;
            if (slot.seg_gen != uav_seg_gen_) {
                slot.seg_gen = uav_seg_gen_;
                emit_uav_read_in_segment(word7, out_index);
                return true;
            }
            return false;
        }
        if (!slot.word7) {
            if ((uav_cache_used_ + 1) * 4 >= cap * 3) {
                rehash_uav_cache();
                cap = uav_cache_cap_;
                for (size_t j = 0; j < cap; ++j) {
                    UavWord7CacheEntry& rslot = uav_cache_data_[(h + j) & (cap - 1)];
                    if (!rslot.word7) {
                        const uint32_t index = read_uav_word7(word7) & (DescriptorHeapStore::kMaxImageIndex - 1);
                        rslot = {word7, index, uav_seg_gen_};
                        ++uav_cache_used_;
                        out_index = index;
                        emit_uav_read_in_segment(word7, index);
                        return true;
                    }
                }
            }
            const uint32_t index = read_uav_word7(word7) & (DescriptorHeapStore::kMaxImageIndex - 1);
            slot = {word7, index, uav_seg_gen_};
            ++uav_cache_used_;
            out_index = index;
            emit_uav_read_in_segment(word7, index);
            return true;
        }
    }
    const uint32_t index = read_uav_word7(word7) & (DescriptorHeapStore::kMaxImageIndex - 1);
    out_index = index;
    emit_uav_read_in_segment(word7, index);
    return true;
}

void Translator::snapshot_trace_tables(bool compute, const RootLayout* prog_rl, Recording::OpTrace& t) {
    const uint32_t off = static_cast<uint32_t>(rec_->op_root_tables.size());
    uint64_t tm = binder_->tables_mask(compute);
    if (tm) {
        const RootLayout* const bound_rl = binder_->layout(compute);
        const LayoutExtentsEntry* const prog_ext = find_layout_extents(prog_rl);
        const LayoutExtentsEntry* const bound_ext =
            bound_rl == prog_rl ? prog_ext : find_layout_extents(bound_rl, prog_ext);
        const HeapBinding& res_heap = binder_->resource_heap();
        const uint64_t heap_end = cached_res_heap_end_;
        uint8_t tbl_ord = 0;
        while (tm) {
            const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(tm));
            tm &= tm - 1;
            const uint64_t gva = binder_->view_value(compute, idx);
            if (gva) {
                const uint32_t own = (prog_ext && idx < prog_ext->nparams) ? prog_ext->slots[idx] : UINT32_MAX;
                const uint32_t bound = (bound_ext && idx < bound_ext->nparams) ? bound_ext->slots[idx] : UINT32_MAX;
                uint32_t decl = own != UINT32_MAX ? own : bound;
                if (heap_end && gva >= res_heap.game_va && gva < heap_end) {
                    const uint32_t rem_slots =
                        static_cast<uint32_t>(std::min<uint64_t>((heap_end - gva) / 32u, 65535u));
                    if (decl != UINT32_MAX && rem_slots > 0)
                        decl = std::min(decl, rem_slots);
                }
                BoundRootInput bi{};
                bi.slot = static_cast<uint8_t>(idx);
                bi.table_ordinal = tbl_ord;
                bi.declared_slots = decl == UINT32_MAX ? 0u : static_cast<uint16_t>(std::min<uint32_t>(decl, 65535u));
                bi.bound_slots = (own != UINT32_MAX && bound != UINT32_MAX && bound != own)
                                     ? static_cast<uint16_t>(std::min<uint32_t>(bound, 65535u))
                                     : 0u;
                bi.guest_va = gva;
                bi.dev_va = binder_->table_dev_va(compute, idx);
                rec_->op_root_tables.push_back(bi);
            }
            ++tbl_ord;
        }
    }
    const uint8_t cnt = static_cast<uint8_t>(std::min<size_t>(255, rec_->op_root_tables.size() - off));
    t.root_table_offset = off;
    t.root_table_count = cnt;
    trace_tables_cache_[compute] = {off, cnt, true};
    trace_tables_prog_rl_[compute] = prog_rl;
}

void Translator::new_trace_run(uint32_t op_idx, uint8_t cmd_op) {
    close_run();
    trace_run_ = true;
    trace_stale_ = false;
    if (__builtin_expect(st_.pso != trace_pso_, 0))
        refresh_trace_pso();
    Recording::OpTrace t{};
    t.pipeline = trace_pso_entry_;
    t.first = op_idx;
    t.last = op_idx;
    t.op = cmd_op;
    if (__builtin_expect(binder_ != nullptr, 1)) {
        const bool compute = last_op_compute_;
        uint8_t vf = compute ? Recording::kOpVarCompute : 0;
        if (__builtin_expect(last_pipe_mode_ == CapturePipeMode::Pgo, 0))
            vf |= Recording::kOpVarPgoSpec;
        vf |= trace_pso_native_rq_;
        t.variant_flags = vf;
        t.root_key = binder_->bound_key(compute);
        t.res_heap_end = cached_res_heap_end_;
        TraceSlice& vc = trace_views_cache_[compute];
        if (__builtin_expect(vc.valid && (!compute || trace_views_table_form_ == binder_->table_form()), 1)) {
            t.root_view_offset = vc.offset;
            t.root_view_count = vc.count;
        } else {
            const uint32_t off = static_cast<uint32_t>(rec_->op_root_views.size());
            uint64_t vm = binder_->views_mask(compute);
            while (vm) {
                const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(vm));
                vm &= vm - 1;
                const uint64_t gva = binder_->view_value(compute, idx);
                if (gva) {
                    BoundRootInput bi{};
                    bi.slot = static_cast<uint8_t>(idx);
                    bi.guest_va = gva;
                    bi.dev_va = binder_->resolved_view_dev_va(compute, idx);
                    rec_->op_root_views.push_back(bi);
                }
            }
            const uint8_t cnt = static_cast<uint8_t>(std::min<size_t>(255, rec_->op_root_views.size() - off));
            t.root_view_offset = off;
            t.root_view_count = cnt;
            vc = {off, cnt, true};
            if (compute)
                trace_views_table_form_ = binder_->table_form();
        }
        const RootLayout* const prog_rl = trace_prog_rl_[compute];
        TraceSlice& tc = trace_tables_cache_[compute];
        if (__builtin_expect(tc.valid && trace_tables_prog_rl_[compute] == prog_rl, 1)) {
            t.root_table_offset = tc.offset;
            t.root_table_count = tc.count;
        } else {
            snapshot_trace_tables(compute, prog_rl, t);
        }
    }
    rec_->op_trace.push_back(t);
    trace_last_ = &rec_->op_trace.back();
}

// ============================================================================
// Direct call-time state setters & image barrier / card-write hooks
// ============================================================================

void Translator::cmd_om_set_render_targets(uint32_t count, const HostDescriptor* rtvs, bool has_dsv,
                                           const HostDescriptor& dsv) {
    flush_cs_run_if_active();
    any_commands_ = true;
    const uint32_t n = std::min(count, 8u);
    const bool same = n == st_.rtv_count && has_dsv == st_.has_dsv &&
                      (n == 0 || std::memcmp(st_.rtvs, rtvs, n * sizeof(HostDescriptor)) == 0) &&
                      (!st_.has_dsv || std::memcmp(&st_.dsv, &dsv, sizeof(HostDescriptor)) == 0);
    if (!same) {
        flush_ms_run_if_active();
        const uint32_t old_dsv_flags = st_.has_dsv ? (st_.dsv.flags & kDsvFlagMask) : 0u;
        const uint32_t new_dsv_flags = has_dsv ? (dsv.flags & kDsvFlagMask) : 0u;
        st_.rtv_count = n;
        if (n)
            std::memcpy(st_.rtvs, rtvs, n * sizeof(HostDescriptor));
        st_.has_dsv = has_dsv;
        if (st_.has_dsv)
            st_.dsv = dsv;
        st_.targets_changed = true;
        if (old_dsv_flags != new_dsv_flags)
            st_.dirty |= kDirtyPsoDyn;
    }
}

void Translator::cmd_set_pipeline_state_known(void* pso, bool is_gfx, uint32_t static_mask) {
    any_commands_ = true;
    if (is_gfx) {
        flush_cs_run_if_active();
        if (!pending_ms_run_.empty() && pso != pending_ms_pso_)
            flush_ms_run_if_active();
    } else {
        flush_ms_run_if_active();
        if (!pending_cs_run_.empty() && pso != pending_cs_pso_) {
            const bool same_family = pending_cs_indirect_ && pending_cs_family_id_ != 0 &&
                                     pipeline_batched_family_id(pso) == pending_cs_family_id_;
            if (same_family)
                pending_cs_binder_mutated_ = true;
            else
                flush_pending_cs_run();
        }
    }
    if (pso == st_.pso && !st_.sample_mask_overridden)
        return;
    if (pso != st_.pso) {
        trace_stale_ = true;
        gfx_uav_dirty_ = true;
        st_.pso = pso;
    }
    // GDK 2026.10 spec (OMSetSampleMaskX): binding a graphics PSO resets the active 2x2 quad sample mask
    // back to that PSO's static sample_mask replicated across all 4 pixels; compute PSO bind does NOT reset.
    if (is_gfx) {
        const bool was_overridden = st_.sample_mask_overridden;
        st_.sample_mask = replicate_sample_mask_quad(static_mask);
        st_.sample_mask_overridden = false;
        if (ctx_.vrs() && (was_overridden || applied_shading_rate_ == ~0u))
            st_.dirty |= kDirtyShadingRate;
    }
}

void Translator::cmd_set_pipeline_state(void* pso) {
    uint32_t static_mask = 0xFFFFFFFFu;
    const bool is_gfx = pipeline_graphics_sample_mask(pso, static_mask);
    cmd_set_pipeline_state_known(pso, is_gfx, static_mask);
}

void Translator::cmd_set_root_signature(bool compute, void* rs) {
    any_commands_ = true;
    if ((!pending_cs_run_.empty() || !deferred_family_runs_.empty()) && (!compute || rs != st_.cmp_root))
        flush_cs_run_if_active();
    if (!compute && rs != st_.gfx_root)
        flush_ms_run_if_active();
    if (compute) {
        st_.cmp_root = rs;
        if (rs != cur_sig_[1])
            apply_root_sig(true, rs);
    } else {
        st_.gfx_root = rs;
        if (rs != cur_sig_[0])
            apply_root_sig(false, rs);
    }
}

void Translator::cmd_set_descriptor_heaps(uint32_t count, void* const* heaps) {
    any_commands_ = true;
    const uint32_t n = std::min(count, 2u);
    void* h0 = n >= 1u ? heaps[0] : nullptr;
    void* h1 = n >= 2u ? heaps[1] : nullptr;
    if (n != st_.heap_count || st_.heaps[0] != h0 || st_.heaps[1] != h1) {
        flush_cs_run_if_active();
        flush_ms_run_if_active();
        st_.heap_count = n;
        st_.heaps[0] = h0;
        st_.heaps[1] = h1;
        trace_stale_ = true;
        trace_tables_cache_[0].valid = false;
        trace_tables_cache_[1].valid = false;
        gfx_uav_dirty_ = true;
        if (binder_) {
            set_heaps();
        } else {
            bind_flags_ |= kBindHeapsChanged;
            for (uint32_t i = 0; i < n; ++i) {
                if (!st_.heaps[i])
                    continue;
                bool sampler = false;
                const HeapBinding b = heap_binding_of(ctx_, st_.heaps[i], &sampler);
                if (!sampler && b.game_va && b.bytes)
                    ctx_.descriptor_heaps().register_guest_heap_range(b.game_va, b.bytes);
            }
        }
    }
}

void Translator::cmd_set_root_table(bool compute, uint32_t index, uint64_t handle) {
    any_commands_ = true;
    if (!compute)
        flush_cs_run_if_active();
    if (__builtin_expect(cur_sig_[compute] != nullptr, 1)) {
        if (index >= RootValues::kMaxParameters || binder_->raw_table_handle(compute, index) != handle) {
            trace_stale_ = true;
            trace_tables_cache_[compute].valid = false;
            if (!compute && (index >= RootValues::kMaxParameters || (gfx_uav_param_mask_ & (1ull << index)) != 0))
                gfx_uav_dirty_ = true;
        }
        binder_->set_table(compute, index, handle);
    } else {
        bind_flags_ |= kBindRootBeforeSig;
    }
    if (compute && !pending_cs_run_.empty()) {
        pending_cs_binder_mutated_ = true;
        if (pending_cs_uav_slots_ && pending_cs_uav_slots_->runs > 0) {
            const uint64_t cpu_table = binder_ ? binder_->view_value(true, index) : handle;
            for (uint32_t r = 0; r < pending_cs_uav_slots_->runs; ++r) {
                if (pending_cs_uav_slots_->run[r].parameter == index && pending_cs_uav_tables_[r] != cpu_table) {
                    pending_cs_uav_tables_[r] = cpu_table;
                    pending_cs_tables_dirty_ = true;
                }
            }
        }
    }
}

void Translator::cmd_set_root_view(bool compute, uint32_t kind, uint32_t index, uint64_t va) {
    any_commands_ = true;
    if (!compute && kind == 2u) // a graphics root UAV: draws may write through it (split geometry's async window)
        split_gfx_root_uav_ = true;
    if (!compute)
        flush_cs_run_if_active();
    if (__builtin_expect(cur_sig_[compute] != nullptr, 1)) {
        if (index >= RootValues::kMaxParameters || binder_->raw_table_handle(compute, index) != va) {
            trace_stale_ = true;
            trace_views_cache_[compute].valid = false;
        }
        binder_->set_view_kind(compute, index, uint8_t(2u + (kind & 3u)), va);
    } else {
        bind_flags_ |= kBindRootBeforeSig;
    }
    if (compute && !pending_cs_run_.empty())
        pending_cs_binder_mutated_ = true;
}

void Translator::cmd_set_root_constants(bool compute, uint32_t index, uint32_t dest_offset, uint32_t count,
                                        const uint32_t* values) {
    any_commands_ = true;
    if (!compute)
        flush_cs_run_if_active();
    if (__builtin_expect(cur_sig_[compute] != nullptr, 1))
        binder_->set_constants(compute, index, dest_offset, count, values);
    else
        bind_flags_ |= kBindRootBeforeSig;
    if (compute && !pending_cs_run_.empty())
        pending_cs_binder_mutated_ = true;
}

void Translator::cmd_ia_set_topology(uint32_t topo) {
    flush_cs_run_if_active();
    any_commands_ = true;
    if (st_.topology != topo) {
        st_.topology = topo;
        st_.dirty |= kDirtyTopology;
    }
}

void Translator::cmd_rs_set_viewports(uint32_t count, const D3D12Viewport* vps) {
    flush_cs_run_if_active();
    any_commands_ = true;
    const uint32_t copy_n = std::min(count, State::kMaxViewports);
    const bool same = (st_.viewport_count == count) &&
                      (copy_n == 0 || std::memcmp(st_.viewports, vps, size_t(copy_n) * sizeof(D3D12Viewport)) == 0);
    if (!same) {
        st_.viewport_count = count;
        if (copy_n)
            std::memcpy(st_.viewports, vps, size_t(copy_n) * sizeof(D3D12Viewport));
        st_.dirty |= kDirtyViewport;
        if (rendering_ && active_rtv_count_ == 0 && !active_dsv_)
            st_.targets_changed = true;
    }
}

void Translator::cmd_rs_set_scissors(uint32_t count, const D3D12Rect* rects) {
    flush_cs_run_if_active();
    any_commands_ = true;
    const uint32_t copy_n = std::min(count, State::kMaxViewports);
    const bool same = (st_.scissor_count == count) &&
                      (copy_n == 0 || std::memcmp(st_.scissors, rects, size_t(copy_n) * sizeof(D3D12Rect)) == 0);
    if (!same) {
        st_.scissor_count = count;
        if (copy_n)
            std::memcpy(st_.scissors, rects, size_t(copy_n) * sizeof(D3D12Rect));
        st_.dirty |= kDirtyScissor;
        if (rendering_ && alias_targets_)
            alias_seen_ &= ~(0x1FFu | (1u << 18));
        if (rendering_ && active_rtv_count_ == 0 && !active_dsv_)
            st_.targets_changed = true;
    }
}

void Translator::cmd_om_set_blend_factor(const float factor[4]) {
    flush_cs_run_if_active();
    any_commands_ = true;
    if (std::memcmp(st_.blend_factor, factor, 16) != 0) {
        std::memcpy(st_.blend_factor, factor, 16);
        st_.dirty |= kDirtyBlend;
    }
}

void Translator::cmd_om_set_stencil_ref(uint32_t ref) {
    flush_cs_run_if_active();
    any_commands_ = true;
    if (st_.stencil_ref != ref) {
        st_.stencil_ref = ref;
        st_.dirty |= kDirtyStencil;
    }
}

void Translator::cmd_ia_set_index_buffer(bool bound, const D3D12IndexBufferView& view) {
    flush_cs_run_if_active();
    any_commands_ = true;
    if (st_.ib_bound != bound || (bound && std::memcmp(&st_.ib, &view, sizeof st_.ib) != 0)) {
        st_.ib = view;
        st_.ib_bound = bound;
        st_.dirty |= kDirtyIndexBuffer;
    }
}

void Translator::cmd_ia_set_vertex_buffers(uint32_t start, uint32_t count, const D3D12VertexBufferView* views) {
    flush_cs_run_if_active();
    any_commands_ = true;
    if (size_t(start) + count > 32)
        stop_close("IASetVertexBuffers of slots %llu+%llu (32 exist)", start, count);
    if (count) {
        uint32_t changed_mask = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = start + i;
            const uint32_t bit = 1u << slot;
            if ((st_.vbs_set_mask & bit) == 0u) {
                st_.vbs[slot] = views[i];
                st_.vbs_set_mask |= bit;
                if (views[i].buffer_location != 0 || views[i].size_in_bytes != 0 || views[i].stride_in_bytes != 0)
                    changed_mask |= bit;
            } else if (std::memcmp(&st_.vbs[slot], &views[i], sizeof views[i]) != 0) {
                st_.vbs[slot] = views[i];
                changed_mask |= bit;
            }
        }
        if (changed_mask) {
            valid_vbs_ &= ~changed_mask;
            st_.dirty |= kDirtyVertexBuffers;
        }
    }
}

void Translator::cmd_set_depth_bounds(float lo, float hi) {
    flush_cs_run_if_active();
    any_commands_ = true;
    if (st_.depth_bounds[0] != lo || st_.depth_bounds[1] != hi) {
        st_.depth_bounds[0] = lo;
        st_.depth_bounds[1] = hi;
        st_.dirty |= kDirtyDepthBounds;
    }
}

void Translator::cmd_set_pipeline_bool_75(uint32_t flag) {
    flush_cs_run_if_active();
    any_commands_ = true;
    st_.pipeline_bool_75 = flag & 1u;
}

void Translator::cmd_clear_batch_scope_101(uint32_t enable) {
    flush_cs_run_if_active();
    any_commands_ = true;
    st_.clear_batch_depth = enable != 0             ? st_.clear_batch_depth + 1
                            : st_.clear_batch_depth ? st_.clear_batch_depth - 1
                                                    : 0;
}

void Translator::cmd_set_shading_rate(uint32_t rate, uint32_t comb0, uint32_t comb1) {
    flush_cs_run_if_active();
    any_commands_ = true;
    const uint32_t v[3] = {rate, comb0, comb1};
    if (ctx_.vrs()) {
        constexpr uint32_t kValidRates = 1u << 0 | 1u << 1 | 1u << 4 | 1u << 5 | 1u << 6 | 1u << 9 | 1u << 10;
        if (rate > 15 || !(kValidRates >> rate & 1u) || comb0 > 4 || comb1 > 4)
            stop_close("RSSetShadingRate(%llu, {%llu, %llu}): not a D3D12_SHADING_RATE and two "
                       "D3D12_SHADING_RATE_COMBINERs",
                       rate, comb0, comb1);
        if (std::memcmp(st_.shading_rate, v, sizeof st_.shading_rate))
            st_.dirty |= kDirtyShadingRate;
    }
    std::memcpy(st_.shading_rate, v, sizeof st_.shading_rate);
}

void Translator::cmd_set_shading_rate_image(void* res) {
    flush_cs_run_if_active();
    any_commands_ = true;
    st_.shading_rate_image = res;
    if (st_.shading_rate_image && ctx_.vrs())
        stop_close("RSSetShadingRateImage with an image under GFX_VRS=1 (no shading-rate attachment yet)");
}

void Translator::cmd_set_sample_mask(uint64_t mask) {
    flush_cs_run_if_active();
    flush_ms_run_if_active();
    any_commands_ = true;
    st_.sample_mask = mask;
    st_.sample_mask_overridden = true;
    if (ctx_.vrs())
        st_.dirty |= kDirtyShadingRate;
}

void Translator::cmd_set_render_pass_id(uint16_t pass_id) {
    any_commands_ = true;
    if (pass_id == cur_pass_id_)
        return;
    flush_cs_run_if_active();
    cur_pass_id_ = pass_id;
    if (__builtin_expect(mb_enabled(), 0)) // gate 73
        mb_pass_changed();
}

// ---- M-b Phase 2a (perf-frametime gate 73): cross-list segment offload, recording side ----
// A planned pass's dispatches go into their own compute-family segment (mb_offload), forked onto the M-b queue at
// submission; the first segment of a planned join pass carries mb_join. Each segment starts with its own entry
// dependency (begin_segment_work), so the queue-0 segment after an offload and the offload segment itself are both
// self-contained; the fork / join semaphores cover queue 0 <-> M-b queue. Any work op inside an offload pass other
// than a dispatch ends the offload with an immediate join (fail closed).
void Translator::mb_end_offload(bool join_now) {
    split_segment(true); // the next segment: graphics family again
    mb_off_ = false;
    if (join_now)
        rec_->segments.back().mb_join = true;
}
void Translator::mb_pass_changed() {
    if (!rec_ || rec_->compute_family)
        return;
    const MbPlan& plan = mb_plan();
    if (mb_off_ && !plan.is_offload(cur_pass_id_))
        mb_end_offload(false);
    if (!mb_off_ && plan.is_join(cur_pass_id_) && mb_on(rec_->closed_frame) && !rec_->segments.back().mb_join) {
        if (cb_open_ || seg_has_work_)
            split_segment(true);
        rec_->segments.back().mb_join = true;
    }
}
void Translator::mb_pre_op(CmdOp op) {
    if (!rec_ || rec_->compute_family)
        return; // the game's own compute lists already run on the compute queues
    const MbPlan& plan = mb_plan();
    if (mb_off_) {
        if (op != CmdOp::Dispatch || !plan.is_offload(cur_pass_id_)) {
            mb_end_offload(true); // fail closed: queue 0 waits for the offload before this op
            static std::atomic<uint32_t> n{0};
            if (n.fetch_add(1, std::memory_order_relaxed) < 16)
                std::fprintf(stderr, "[gfx] M-b: fail closed in pass %u at op %u (frame %llu): immediate join\n",
                             unsigned(cur_pass_id_), unsigned(op), static_cast<unsigned long long>(rec_->closed_frame));
        }
        return;
    }
    if (op == CmdOp::Dispatch && plan.is_offload(cur_pass_id_) && mb_on(rec_->closed_frame) && ctx_.dedicated_compute() &&
        ctx_.mb_queue() != VK_NULL_HANDLE) {
        split_segment(false); // a new segment, recorded into a compute-family command buffer
        compute_family_ = true;
        rec_->segments.back().compute_family = true;
        rec_->segments.back().mb_offload = true;
        mb_off_ = true;
    } else if (plan.is_join(cur_pass_id_) && mb_on(rec_->closed_frame) && !rec_->segments.back().mb_join) {
        if (cb_open_ || seg_has_work_)
            split_segment(true);
        rec_->segments.back().mb_join = true;
    }
}

void Translator::cmd_image_barrier(const CmdImageBarrier& b) {
    const bool is_enhanced = (b.aux & 1u) != 0u;
    const bool is_discard = (b.aux & 2u) != 0u;
    const bool is_noop_enh_tex =
        is_enhanced && !is_discard && pending_twin_count_ == 0 && b.image && !b.image->has_aliased_backing() &&
        b.layout_before != 0xFFFFFFFFu && ((b.sync_before & ~kEnhSyncKnown) == 0u) &&
        ((b.sync_after & ~kEnhSyncKnown) == 0u) && ((b.access_before & ~kEnhAccessKnown) == 0u) &&
        ((b.access_after & ~kEnhAccessKnown) == 0u) &&
        is_enh_barrier_noop(b.sync_before, b.sync_after, b.access_before, b.access_after, false);
    if (!is_noop_enh_tex)
        flush_cs_run_if_active();
    any_commands_ = true;
    if (__builtin_expect(!rec_started_, 0))
        ensure_recording_started();
    constexpr uint32_t kLegacyWriteStates = 0x4u | 0x8u | 0x10u | 0x100u | 0x400u | 0x1000u;
    const bool barrier_from_write = is_enhanced ? (b.access_before != 0u && b.access_before != kEnhAccessNoAccess &&
                                                   (b.access_before & ~kEnhAccessReadOnly) != 0u)
                                                : ((b.access_before & kLegacyWriteStates) != 0u);
    use_image(b.image, /*volatile_uav_ref=*/false, /*is_write=*/barrier_from_write);
    note_image_barrier_for_pending_twins(&b);
    if (b.aux & 2u) {
        RuntimeInvariants::AliasRegionSpec spec{};
        if (RuntimeInvariants::decode_enhanced_subresource_range(
                b.image->mips, b.image->layers, uint8_t(b.image->aspects), b.first_mip, b.mip_count, b.first_layer,
                b.layer_count, b.first_plane, b.plane_count, spec)) {
            const Image::AliasRegion region{spec.base_mip, spec.mip_count, spec.base_layer, spec.layer_count, spec.x0,
                                            spec.y0,       spec.x1,        spec.y1,         spec.aspects};
            alias_event(b.image, Recording::AliasEvent::Discard, "a discard barrier on", region);
        }
    }
    note_image_barrier_record(&b);
}

void Translator::cmd_note_card_writes(uint64_t va, uint64_t bytes) {
    if (!va || !bytes)
        return;
    any_commands_ = true;
    if (rec_started_)
        rec_->segments[seg_idx_].card_writes.push_back({va, bytes});
    else
        pending_card_writes_.emplace_back(va, bytes);
    if (ctx_.gpu_memory().classification_of(va).row == memory::Row::VideoOnly)
        pending_video_card_writes_.emplace_back(va, bytes);
}

} // namespace xlat_detail

using namespace xlat_detail;

// ============================================================================
// DirectRecorder state & barrier wrappers
// ============================================================================

void DirectRecorder::cmd_om_set_render_targets(uint32_t count, const HostDescriptor* rtvs, bool has_dsv,
                                               const HostDescriptor& dsv) {
    impl_->cmd_om_set_render_targets(count, rtvs, has_dsv, dsv);
}
void DirectRecorder::cmd_set_pipeline_state(void* pso) {
    impl_->cmd_set_pipeline_state(pso);
}
void DirectRecorder::cmd_set_pipeline_state_known(void* pso, bool is_gfx, uint32_t static_sample_mask) {
    impl_->cmd_set_pipeline_state_known(pso, is_gfx, static_sample_mask);
}
void DirectRecorder::cmd_set_root_signature(bool compute, void* rs) {
    impl_->cmd_set_root_signature(compute, rs);
}
void DirectRecorder::cmd_set_descriptor_heaps(uint32_t count, void* const* heaps) {
    impl_->cmd_set_descriptor_heaps(count, heaps);
}
void DirectRecorder::cmd_set_root_table(bool compute, uint32_t index, uint64_t handle) {
    impl_->cmd_set_root_table(compute, index, handle);
}
void DirectRecorder::cmd_set_root_view(bool compute, uint32_t kind, uint32_t index, uint64_t va) {
    impl_->cmd_set_root_view(compute, kind, index, va);
}
void DirectRecorder::cmd_set_root_constants(bool compute, uint32_t index, uint32_t dest_offset, uint32_t count,
                                            const uint32_t* values) {
    impl_->cmd_set_root_constants(compute, index, dest_offset, count, values);
}
void DirectRecorder::cmd_ia_set_topology(uint32_t topo) {
    impl_->cmd_ia_set_topology(topo);
}
void DirectRecorder::cmd_rs_set_viewports(uint32_t count, const D3D12Viewport* vps) {
    impl_->cmd_rs_set_viewports(count, vps);
}
void DirectRecorder::cmd_rs_set_scissors(uint32_t count, const D3D12Rect* rects) {
    impl_->cmd_rs_set_scissors(count, rects);
}
void DirectRecorder::cmd_om_set_blend_factor(const float factor[4]) {
    impl_->cmd_om_set_blend_factor(factor);
}
void DirectRecorder::cmd_om_set_stencil_ref(uint32_t ref) {
    impl_->cmd_om_set_stencil_ref(ref);
}
void DirectRecorder::cmd_ia_set_index_buffer(bool bound, const D3D12IndexBufferView& view) {
    impl_->cmd_ia_set_index_buffer(bound, view);
}
void DirectRecorder::cmd_ia_set_vertex_buffers(uint32_t start, uint32_t count, const D3D12VertexBufferView* views) {
    impl_->cmd_ia_set_vertex_buffers(start, count, views);
}
void DirectRecorder::cmd_set_depth_bounds(float lo, float hi) {
    impl_->cmd_set_depth_bounds(lo, hi);
}
void DirectRecorder::cmd_set_pipeline_bool_75(uint32_t flag) {
    impl_->cmd_set_pipeline_bool_75(flag);
}
void DirectRecorder::cmd_clear_batch_scope_101(uint32_t enable) {
    impl_->cmd_clear_batch_scope_101(enable);
}
void DirectRecorder::cmd_set_shading_rate(uint32_t rate, uint32_t comb0, uint32_t comb1) {
    impl_->cmd_set_shading_rate(rate, comb0, comb1);
}
void DirectRecorder::cmd_set_shading_rate_image(void* res) {
    impl_->cmd_set_shading_rate_image(res);
}
void DirectRecorder::cmd_set_sample_mask(uint64_t mask) {
    impl_->cmd_set_sample_mask(mask);
}
void DirectRecorder::cmd_set_render_pass_id(uint16_t pass_id) {
    impl_->cmd_set_render_pass_id(pass_id);
}
void DirectRecorder::cmd_barrier(const CmdBarrier& b) {
    if (__builtin_expect(Translator::split_zerocut_mode(), 0))
        impl_->split_note_barrier();
    impl_->cmd_barrier(b);
}
void DirectRecorder::cmd_image_barrier(const CmdImageBarrier& b) {
    if (__builtin_expect(Translator::split_zerocut_mode(), 0))
        impl_->split_note_barrier();
    impl_->cmd_image_barrier(b);
}
void DirectRecorder::cmd_note_card_writes(uint64_t va, uint64_t bytes) {
    impl_->cmd_note_card_writes(va, bytes);
}

} // namespace host::gfx
