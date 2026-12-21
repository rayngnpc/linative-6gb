#include "gfx/native_binding_abi.h"
#include "gfx/push_span.h"
#include "gfx/vk_translate_internal.h"
#include "gfx/descriptor_guard.h"

#include <xlat/heap_trace.h>

namespace host::gfx::xlat_detail {

uint32_t Translator::acquire_profile_args_row(const memory::GpuSpan& first_args) {
    const uint32_t row = ctx_.take_profile_args_row(*rec_);
    if (row == UINT32_MAX)
        return UINT32_MAX;
    const VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2, nullptr, first_args.offset, VkDeviceSize(row) * 12u,
                               12u};
    const VkCopyBufferInfo2 ci{
        VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2, nullptr, first_args.buffer, rec_->profile_args, 1u, &region};
    record_cmd(vkCmdCopyBuffer2, &ci);
    host_write_follows();
    // Order any subsequent compute shader write to the same backing buffer after this read (WAR).
    record_cmd(dependency, VK_PIPELINE_STAGE_2_COPY_BIT, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
    return row;
}

void Translator::collect_compute_views(std::vector<std::pair<uint32_t, ImageView*>>& uavs,
                                       std::vector<std::pair<uint32_t, ImageView*>>& srvs) {
    uavs.clear();
    srvs.clear();
    if (!binder_)
        return;
    const TableUavSlots* slots = &compute_info_.uav_slots;
    if (!slots->known) {
        refresh_twin_layout_slots(binder_->layout(true));
        slots = &twin_layout_slots_;
    }
    const HeapBinding& heap = binder_->resource_heap();
    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    // The view at a heap index, with its image held by this recording. The game's table is read as it stands:
    // an index in it may belong to an image the completion thread is freeing this instant, so the owner is
    // taken under the heap's lock and kept only if a reference can still be had (run 233 died of a reference
    // counted into freed memory here).
    auto held_view = [&](uint32_t index) -> ImageView* {
        ImageView* v = nullptr;
        heaps.with_owner(index, [&](void* o) {
            auto* cand = static_cast<ImageView*>(o);
            if (cand && cand->image && cand->image->try_retain())
                v = cand;
        });
        if (v) {
            use_image(v->image);
            v->image->release(); // the recording's reference stays
        }
        return v;
    };
    auto add_unique = [&](std::vector<std::pair<uint32_t, ImageView*>>& dst, uint32_t slot, ImageView* v,
                          bool is_write) {
        if (!v || !v->image)
            return;
        for (const auto& [_, ex] : dst)
            if (ex == v)
                return;
        use_image(v->image, /*volatile_uav_ref=*/false, is_write);
        dst.emplace_back(slot, v);
    };
    for (uint32_t r = 0; r < slots->runs; ++r) {
        const TableUavSlots::Run& run = slots->run[r];
        const uint64_t table = binder_->view_value(true, run.parameter) & RootValues::kValueMask;
        if (!table || table < heap.game_va)
            continue;
        const uint64_t at = table + uint64_t(run.first) * 32u;
        const uint64_t bytes = uint64_t(run.count) * 32u;
        if (at >= heap.game_va && at + bytes <= heap.game_va + heap.bytes) {
            for (uint32_t s = 0; s < run.count; ++s) {
                uint32_t w[8] = {};
                std::memcpy(w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(at + uint64_t(s) * 32u), 32),
                            32);
                if (!native_abi::slot_is_image(w))
                    continue;
                const uint32_t index = w[7] & (DescriptorHeapStore::kMaxImageIndex - 1);
                ImageView* v = held_view(index);
                if (!v)
                    continue;
                if (heaps.storage_twin(index))
                    v = ctx_.twin_view(v);
                add_unique(uavs, run.first + s, v, true);
            }
        }
        const uint64_t srv_bytes = uint64_t(run.first) * 32u;
        if (table + srv_bytes <= heap.game_va + heap.bytes) {
            for (uint32_t k = 0; k < run.first && srvs.size() < 24u; ++k) {
                uint32_t w[8] = {};
                std::memcpy(
                    w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(table + uint64_t(k) * 32u), 32), 32);
                if (!native_abi::slot_is_image(w))
                    continue;
                const uint32_t index = w[0] & (DescriptorHeapStore::kMaxImageIndex - 1);
                add_unique(srvs, k, held_view(index), false);
            }
        }
    }
}

// The submission resets exactly [0, profile_ts_used) of a recording's pools ahead of each of its executions
// (VkDeviceContext::record_profile_resets_locked), so a replayed list starts from reset queries and nothing here ends a
// pass.
std::pair<VkQueryPool, uint32_t> Translator::profile_alloc_pair() {
    static_assert(Recording::kProfileTsPerPool % 2 == 0);
    const uint32_t q = rec_->profile_ts_used;
    rec_->profile_ts_used += 2;
    rec_->requires_readback = true;
    const uint32_t pool_idx = q / Recording::kProfileTsPerPool;
    if (pool_idx == rec_->profile_ts_pools.size()) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = Recording::kProfileTsPerPool;
        VkQueryPool qp = VK_NULL_HANDLE;
        if (vkCreateQueryPool(ctx_.device(), &qci, nullptr, &qp) != VK_SUCCESS)
            stop_close("frame profile timestamp query pool creation failed");
        rec_->profile_ts_pools.push_back(qp);
    }
    return {rec_->profile_ts_pools[pool_idx], q};
}

void Translator::init_binder() {
    if (!owned_binder_)
        owned_binder_ = std::make_unique<RootBinder>();
    owned_binder_->reset();
    owned_binder_->set_native_view_resolver(this);
    if (__builtin_expect(ctx_.config().diag.null_table_zero_span && ctx_.native_buffer_caps().supports_zero_span(), 0))
        owned_binder_->set_null_table_fallback(ctx_.safe_page().zero_span_address());
    binder_ = owned_binder_.get();
    if (bind_flags_ & kBindHeapsChanged) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
}

uint64_t Translator::native_root_view_words(uint8_t param_type, uint64_t game_address) {
    NativeBufferView* view = nullptr;
    const uint64_t words =
        ctx_.native_root_view_words(param_type, game_address, cached_span(rv_span_, game_address, 4), &view);
    if (view)
        retain_buffer_view_adopted(view); // the index stays valid until this recording's work has completed
    return words;
}

void Translator::set_heaps() {
    HeapBinding res{}, smp{};
    for (uint32_t i = 0; i < st_.heap_count; ++i) {
        if (!st_.heaps[i])
            continue;
        bool sampler = false;
        const HeapBinding b = heap_binding_of(ctx_, st_.heaps[i], &sampler);
        (sampler ? smp : res) = b;
    }
    binder_->set_heaps(res, smp);
    native_heap_words_idx_ = UINT32_MAX; // made on demand by the next native-v1 bind
    native_sampler_heap_words_idx_ = UINT32_MAX;
    const HeapBinding& active_res = binder_->resource_heap();
    cached_res_heap_end_ =
        (active_res.game_va && active_res.bytes && active_res.game_va <= UINT64_MAX - active_res.bytes)
            ? (active_res.game_va + active_res.bytes)
            : 0;
    trace_tables_cache_[0].valid = false;
    trace_tables_cache_[1].valid = false;
    gfx_uav_dirty_ = true;
    if (__builtin_expect(res.game_va && res.bytes, 1))
        ctx_.descriptor_heaps().register_guest_heap_range(res.game_va, res.bytes);
}

void Translator::push_data(uint32_t offset, const void* data, uint32_t bytes) {
    flush_indirect_draw_run_if_active();
    VkPushDataInfoEXT pd{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    pd.offset = offset;
    pd.data = {data, bytes};
    record_cmd(ctx_.cmd_push_data(), &pd);
    shadow_push(offset, data, bytes);
}

void Translator::shadow_push(uint32_t offset, const void* data, uint32_t bytes) noexcept {
    if (__builtin_expect(!ctx_.config().diag.push_history, 1) || offset >= sizeof push_shadow_)
        return;
    const uint32_t n = std::min<uint32_t>(bytes, uint32_t(sizeof push_shadow_) - offset);
    std::memcpy(push_shadow_ + offset, data, n);
    for (uint32_t i = offset; i < offset + n; ++i)
        push_defined_[i / 8] |= uint8_t(1u << (i % 8));
}

// diag.push_history: what the card holds in push data for the compute dispatch about to be recorded.
void Translator::note_push_history() {
    if (__builtin_expect(!ctx_.config().diag.push_history, 1) || !rec_)
        return;
    if (rec_->push_history.size() >= Recording::kMaxPushHistory) {
        ++rec_->push_history_dropped;
        return;
    }
    Recording::PushSnapshot& s = rec_->push_history.emplace_back();
    s.op = diag_op_idx_;
    const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
    s.pso_hash = pi.pso_hash;
    s.stage_hash = pi.stage_hash[0];
    std::memcpy(s.bytes, push_shadow_, sizeof s.bytes);
    std::memcpy(s.defined, push_defined_, sizeof s.defined);
}

// RootBinder packs a changed argument and its table addresses into one contiguous span. Consecutive graph
// operations commonly change only a few dwords. Vulkan preserves every push-data byte outside the written range.
void Translator::push_compute_span(RootBinder::PushSpan span, bool full) {
    const auto* data = static_cast<const uint8_t*>(span.data);
    if (full)
        known_push_bytes_ = 0;
    // Trimming keeps 8-byte table slots whole only for spans that start on a word (0, 64 and 80 do).
    if (span.offset > known_push_bytes_ || span.offset >= sizeof known_push_ || span.offset % 8u != 0) {
        push_data(span.offset, data, span.bytes);
        return;
    }
    const uint32_t cache_bytes = std::min<uint32_t>(span.bytes, sizeof known_push_ - span.offset);
    const uint32_t comparable = std::min(cache_bytes, known_push_bytes_ - span.offset);
    auto* prior = known_push_ + span.offset;
    const auto [begin, end] = changed_push_range(data, prior, span.bytes, comparable);
    if (begin < end) {
        push_data(span.offset + begin, data + begin, end - begin);
        const uint32_t save_end = std::min(end, cache_bytes);
        if (begin < save_end)
            std::memcpy(prior + begin, data + begin, save_end - begin);
    }
    known_push_bytes_ = std::max(known_push_bytes_, span.offset + cache_bytes);
}

void Translator::close_segment_command_buffers() {
    if (!cb_open_)
        return;
    close_pass_label(); // DIAGNOSTIC (perf-frametime)
    if (__builtin_expect(split_open_, 0))
        split_finish(); // perf-frametime: never leave a prologue open past its segment
    ctx_.close_segment_marks(cmd_);
    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS)
        stop_close("vkEndCommandBuffer failed at segment end");
    cmd_ = VK_NULL_HANDLE;
    cb_open_ = false;
}

void Translator::bind_descriptor_heaps() {
    flush_indirect_draw_run_if_active();
    record_cmd([&](VkCommandBuffer cb) { ctx_.descriptor_heaps().bind(cb); });
    heaps_bound_ = true;
}

VkPipeline Translator::bind_packet_trace(uint32_t capture_op, uint64_t* out_trace_addr) {
    auto* trace = FrameCapture::packet_trace(*rec_, capture_op);
    if (!trace)
        return VK_NULL_HANDLE;
    const VkPipeline pipeline = pipeline_heap_trace(st_.pso);
    if (pipeline) {
        if (out_trace_addr)
            *out_trace_addr = trace->address;
        trace->dispatched = true;
    }
    return pipeline;
}

void Translator::push_packet_trace(uint64_t trace_addr) {
    static_assert(xlat::kHeapTracePushOffset == kPushDataBytes + 2 * sizeof(uint64_t));
    const uint64_t trace_push[] = {0, 0, trace_addr};
    push_data(kPushDataBytes, trace_push, sizeof trace_push);
}

void Translator::launch_dispatch(const CmdDraw* c, const DispatchShape& shape, bool allow_spec_in) {
    launch_dispatch_impl<false>(c, shape, allow_spec_in, VK_NULL_HANDLE, 0);
}

void Translator::launch_packet_dispatch(const CmdDraw* c, const DispatchShape& shape, bool allow_spec_in,
                                        uint32_t capture_op) {
    uint64_t trace_addr = 0;
    const VkPipeline trace_pipeline = bind_packet_trace(capture_op, &trace_addr);
    if (trace_pipeline)
        launch_dispatch_impl<true>(c, shape, false, trace_pipeline, trace_addr);
    else
        launch_dispatch(c, shape, allow_spec_in);
}

template <bool Tracing>
void Translator::launch_dispatch_impl(const CmdDraw* c, const DispatchShape& shape, bool allow_spec_in,
                                      VkPipeline trace_pipeline, uint64_t trace_addr) {
    const VkPipeline pipe = compute_info_.pipeline;
    prepare_compute_binder();
    if (const uint64_t keys = uint64_t(compute_info_.root_key) << 32 | binder_->bound_key(true);
        __builtin_expect(keys != compute_key_checked_, 0)) {
        require_root_key(compute_info_.root_key, binder_->bound_key(true), c->slot);
        compute_key_checked_ = keys;
    }
    require_thread_counts_read(shape.by_threads, compute_info_.reads_thread_counts, c->slot);
    uint32_t groups[3];
    shape.groups(compute_info_.console_group, groups);
    groups[0] *= compute_info_.wave_groups; // one workgroup per console wave (translator Description::wave_groups)
    const bool has_groups = (groups[0] && groups[1] && groups[2]);
    const bool allow_pgo = allow_spec_in && has_groups;
    if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
        reemit_compute_state();
    if (!heaps_bound_)
        bind_descriptor_heaps();
    if constexpr (Tracing) {
        last_op_compute_ = true;
        last_pipe_mode_ = CapturePipeMode::Trace;
        bind_guest_pipeline(true, trace_pipeline);
    } else {
        if (!has_groups)
            last_pipe_mode_ = CapturePipeMode::Generic;
        const VkPipeline eff_pipe = has_groups ? select_effective_pipeline(true, pipe, allow_pgo) : pipe;
        bind_guest_pipeline(true, eff_pipe);
        if (__builtin_expect(census::enabled(), 0) && has_groups)
            census_dispatch(); // perf-frametime gate 67
    }
    bind_arguments(true);
    if constexpr (Tracing)
        push_packet_trace(trace_addr);
    if (has_groups) {
        record_pool_desc_scan(true, "Dispatch");
        if (__builtin_expect(shader_run_selected_, 0))
            note_shader_run_dispatch(1);
        if (__builtin_expect(profiling_, 0)) {
            const uint32_t q = profile_span_begin(true);
            note_push_history();
            record_cmd(vkCmdDispatch, groups[0], groups[1], groups[2]);
            profile_dispatch_end(q, groups);
        } else {
            note_push_history();
            record_cmd(vkCmdDispatch, groups[0], groups[1], groups[2]);
        }
    }
    ++stats_.dispatches;
    unbarriered_prods_ |= kProdCompute;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(true, false, false, false);
        inv_seg_meta_.wrote_storage = true;
        inv_record_compute_uav_writes_cold();
    }
    if (__builtin_expect(sentinel_on_, 0))
        sentinel_note_writes(diag_op_idx_ - 1);
    note_work(true);
}

bool Translator::exclude_batch_shader() {
    const auto hash = ctx_.config().diag.no_batch_shader;
    if (!st_.pso || pipeline_program_hash(st_.pso) != hash)
        return false;
    // The direct fast path expects the holdback to be flushed before declining a PSO switch.
    flush_cs_run_if_active();
    if (!ctx_.batch_exclusion_seen.exchange(true, std::memory_order_relaxed))
        DIAG_ALWAYS(gpu_device, "type=compute_batch_excluded program=%016llx", static_cast<unsigned long long>(hash));
    return true;
}

bool Translator::try_hold_compute_dispatch(const CmdDraw* c, const DispatchShape& shape) {
    if (__builtin_expect(census::enabled(), 0)) // gate 67: every dispatch alone (its own census variant)
        return false;
    if (__builtin_expect(ctx_.config().diag.no_batch_shader != 0, 0) && exclude_batch_shader())
        return false;
    auto reject = [&](VkDeviceContext::ComputeInstancingReject why) noexcept {
        note_cs_reject(why);
        return false;
    };
    const bool continuing = !pending_cs_run_.empty();

    if (!continuing) {
        if (__builtin_expect(!ctx_.instance_compute_runs_enabled(), 0))
            return false;
        if (__builtin_expect(cs_inst_env_blocked_ || active_queries_ != 0 || statistics_queries_ != 0 ||
                                 pending_twin_count_ != 0 || deferred_cs_pending_ || !cur_sig_[1] || !binder_ ||
                                 (bind_flags_ & kBindRootBeforeSig),
                             0))
            return reject(VkDeviceContext::ComputeInstancingReject::Env);
        if (!shape.ok || shape.by_threads)
            return reject(VkDeviceContext::ComputeInstancingReject::Shape);

        refresh_compute_info();
        if (!compute_batch_static_ok_ || compute_batch_skip_scan_)
            return reject(VkDeviceContext::ComputeInstancingReject::Program);
        if (__builtin_expect(compute_batch_override_reject_, 0))
            return reject(VkDeviceContext::ComputeInstancingReject::Env);
    } else {
        if (pending_cs_indirect_ || st_.pso != pending_cs_pso_ ||
            pending_cs_run_.size() >= batched_cs::kMaxInstancesPerRun) {
            flush_pending_cs_run(false);
            return false;
        }
        if (!shape.ok || shape.by_threads) {
            flush_pending_cs_run(false);
            return false;
        }
    }

    uint32_t g[3] = {};
    shape.groups(compute_info_.console_group, g);
    if (!g[0] || !g[1] || !g[2]) {
        if (continuing)
            flush_pending_cs_run(false);
        else
            reject(VkDeviceContext::ComputeInstancingReject::Shape);
        return false;
    }
    const uint64_t hx = uint64_t(g[0]) * compute_info_.wave_groups;
    if (hx > batched_cs::kMaxWorkgroupDim || g[1] > batched_cs::kMaxWorkgroupDim ||
        g[2] > batched_cs::kMaxWorkgroupDim) {
        if (continuing)
            flush_pending_cs_run(false);
        else
            reject(VkDeviceContext::ComputeInstancingReject::Shape);
        return false;
    }
    const uint64_t wg = hx * g[1] * g[2];
    const uint64_t next_total_wg = (continuing ? uint64_t(pending_cs_total_wg_) : 0ull) + wg;
    if (next_total_wg > batched_cs::kMaxWorkgroupsPerRun) {
        if (continuing)
            flush_pending_cs_run(false);
        else
            reject(VkDeviceContext::ComputeInstancingReject::Shape);
        return false;
    }

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    const bool any_storage_twin = heaps.has_storage_twin();
    auto tables_safe_and_twin_free = [&](const TableUavSlots* slots,
                                         const uint64_t tables[TableUavSlots::kMaxRuns]) -> bool {
        const HeapBinding& res_heap = binder_->resource_heap();
        const uint64_t heap_end = res_heap.game_va + res_heap.bytes;
        for (uint32_t r = 0; r < slots->runs; ++r) {
            const uint64_t table = tables[r];
            if (!table)
                continue;
            const TableUavSlots::Run& run = slots->run[r];
            const uint64_t off_bytes = uint64_t(run.first) * 32u;
            const uint64_t run_bytes = uint64_t(run.count) * 32u;
            if (__builtin_expect(table > UINT64_MAX - off_bytes, 0))
                return false;
            const uint64_t at = table + off_bytes;
            if (__builtin_expect(at < res_heap.game_va || at > heap_end || run_bytes > heap_end - at, 0))
                return false;
            if (any_storage_twin) {
                for (uint32_t s = 0; s < run.count; ++s) {
                    const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
                    if (__builtin_expect(heaps.storage_twin(read_uav_word7_cached(word7)), 0))
                        return false;
                }
            }
        }
        return true;
    };

    if (!continuing) {
        if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
            set_heaps();
            bind_flags_ &= ~kBindHeapsChanged;
        }
        if (__builtin_expect(st_.pso != trace_pso_, 0))
            refresh_trace_pso();
        const RootLayout* bound_layout = binder_->layout(true);
        const RootLayout* prog_layout = trace_pso_rl_[1];
        if (__builtin_expect(prog_layout != cmp_uav_prog_layout_ || bound_layout != cmp_uav_bound_layout_, 0)) {
            cmp_uav_prog_layout_ = prog_layout;
            cmp_uav_bound_layout_ = bound_layout;
            cmp_uav_layout_unbounded_ =
                (bound_layout &&
                 ((bound_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*bound_layout))) ||
                (prog_layout &&
                 ((prog_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*prog_layout)));
        }
        bool uav_unknown_write = compute_info_.uav_has_unbounded || cmp_uav_layout_unbounded_;
        const TableUavSlots* uav_slots = &compute_info_.uav_slots;
        if (!uav_slots->known) {
            refresh_twin_layout_slots(bound_layout);
            uav_slots = &twin_layout_slots_;
            uav_unknown_write |= twin_layout_unbounded_;
        }
        if (__builtin_expect(uav_slots->overflow, 0))
            return reject(VkDeviceContext::ComputeInstancingReject::Twin);
        if (__builtin_expect(uav_unknown_write, 0)) {
            const bool direct_uav_possible =
                compute_info_.uav_slots.known
                    ? compute_info_.direct_uav_image_possible
                    : ((bound_layout && (bound_layout->flags & kRootHeapDirectlyIndexed) != 0) ||
                       (prog_layout && (prog_layout->flags & kRootHeapDirectlyIndexed) != 0));
            const bool unbounded_range = (bound_layout && layout_has_unbounded_uav(*bound_layout)) ||
                                         (prog_layout && layout_has_unbounded_uav(*prog_layout));
            if (direct_uav_possible || unbounded_range)
                return reject(VkDeviceContext::ComputeInstancingReject::Twin);
        }
        uint64_t init_tables[TableUavSlots::kMaxRuns]{};
        if (uav_slots->runs > 0) {
            for (uint32_t r = 0; r < uav_slots->runs; ++r)
                init_tables[r] = binder_->view_value(true, uav_slots->run[r].parameter);
            if (!tables_safe_and_twin_free(uav_slots, init_tables))
                return reject(VkDeviceContext::ComputeInstancingReject::Twin);
        }
        if (__builtin_expect(binder_->table_form(), 0))
            binder_->set_launch_form(false);
        if (const uint64_t keys = uint64_t(compute_info_.root_key) << 32 | binder_->bound_key(true);
            __builtin_expect(keys != compute_key_checked_, 0)) {
            require_root_key(compute_info_.root_key, binder_->bound_key(true), c->slot);
            compute_key_checked_ = keys;
        }
        require_thread_counts_read(false, compute_info_.reads_thread_counts, c->slot);

        pending_cs_pso_ = st_.pso;
        pending_cs_last_pso_ = st_.pso;
        pending_cs_generic_pipe_ = compute_info_.pipeline;
        pending_cs_family_id_ = 0;
        pending_cs_batched_flags_ = 0;
        pending_cs_console_group_x_ = compute_info_.console_group[0];
        pending_cs_native_abi_ = compute_info_.native_abi;
        pending_cs_indirect_ = false;
        sync_native_views(true);
        pending_cs_first_shape_ = shape;
        pending_cs_binder_mutated_ = false;
        pending_cs_total_wg_ = 0;
        pending_cs_wave_groups_ = compute_info_.wave_groups;
        pending_cs_uav_unknown_ = uav_unknown_write;
        pending_cs_uav_slots_ = uav_slots;
        std::memcpy(pending_cs_uav_tables_, init_tables, sizeof(init_tables));
        pending_cs_tables_dirty_ = (uav_slots->runs > 0);
        // Settle any owed segment-entry/producer dependency BEFORE recording the held dispatch's UAV accesses;
        // otherwise settle_owed_dependency() inside flush_pending_cs_run() would clear unbarriered_cs_write_ranges_!
        if (__builtin_expect((seg_entry_owed_ & kDomCompute) || owed_prods_[kDomIdxCompute], 0))
            settle_owed_dependency(ConsumerInfo{.domains = kDomCompute});
    } else if (pending_cs_uav_slots_ && pending_cs_uav_slots_->runs > 0 && pending_cs_tables_dirty_) {
        if (!tables_safe_and_twin_free(pending_cs_uav_slots_, pending_cs_uav_tables_)) {
            flush_pending_cs_run(true);
            return false;
        }
    }

    HeldCsDispatch held{};
    held.cmd = *c;
    held.groups[0] = g[0];
    held.groups[1] = g[1];
    held.groups[2] = g[2];
    held.diag_op_idx = diag_op_idx_++;
    held.generic_pipe = pending_cs_generic_pipe_;
    auto resolve_view = [&](uint64_t a) { return cached_span(rv_span_, a, 4).device_address; };
    binder_->snapshot_compute_registers(resolve_view, held.inst.res_base, held.inst.smp_base, held.inst.args,
                                        held.table_blocks);
    held.inst.num_wg[0] = g[0];
    held.inst.num_wg[1] = g[1];
    held.inst.num_wg[2] = g[2];
    held.inst.num_wg[3] = pending_cs_wave_groups_;

    if (pending_cs_uav_slots_ && pending_cs_uav_slots_->runs > 0 && pending_cs_tables_dirty_) {
        for (uint32_t r = 0; r < pending_cs_uav_slots_->runs; ++r) {
            const TableUavSlots::Run& run = pending_cs_uav_slots_->run[r];
            const uint64_t table = pending_cs_uav_tables_[r];
            if (!table)
                continue;
            const uint64_t at = table + uint64_t(run.first) * 32u;
            for (uint32_t s = 0; s < run.count; ++s) {
                const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
                record_uav_word7_in_segment(word7, read_uav_word7_cached(word7));
            }
        }
        pending_cs_tables_dirty_ = false;
    }
    if (__builtin_expect(uav_barrier_elision_, 1))
        record_compute_dispatch_accesses();
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_record_compute_uav_writes_cold();
    if (__builtin_expect(sentinel_on_, 0))
        sentinel_note_writes(held.diag_op_idx);

    pending_cs_run_.push_back(held);
    pending_cs_total_wg_ = uint32_t(next_total_wg);
    return true;
}

bool Translator::try_hold_indirect_dispatch(const CmdExecuteIndirect* c, uint32_t stride,
                                            const PreResolvedIndirectSpans* pre) {
    if (__builtin_expect(census::enabled(), 0)) // gate 67: every dispatch alone (its own census variant)
        return false;
    constexpr uint32_t kMaxIndirectInstancesPerRun = 256u; // matches indirect_batch_prep.comp local_size_x
    if (__builtin_expect(ctx_.config().diag.no_batch_shader != 0, 0) && exclude_batch_shader())
        return false;
    static_assert(kMaxIndirectInstancesPerRun <= batched_cs::kMaxInstancesPerRun);
    if (c->count_address != 0 || c->max_count != 1u || stride < 12u || sentinel_on_)
        return false;

    const bool continuing = !pending_cs_run_.empty();
    bool switched_family_pso = false;
    if (!continuing) {
        if (__builtin_expect(!ctx_.instance_compute_runs_enabled(), 0))
            return false;
        if (__builtin_expect(ctx_.checking_mode() || capturing_ || profile_shader_runs_ ||
                                 (profiling_ && ctx_.frame_profile_indirect_args()) || active_queries_ != 0 ||
                                 statistics_queries_ != 0 || pending_twin_count_ != 0 || deferred_cs_pending_ ||
                                 ctx_.config().fault.detailed() || ctx_.cmd_set_checkpoint_nv() != nullptr ||
                                 !cur_sig_[1] || !binder_ || (bind_flags_ & kBindRootBeforeSig),
                             0))
            return false;

        refresh_compute_info();
        const bool defer_nonfamily_cand = !deferred_family_runs_.empty() && compute_info_.batched_family_id == 0 &&
                                          deferred_nonfamily_dispatches_.size() < 512u;
        if (!st_.pso || !compute_info_.pipeline || compute_info_.dlss_rr_bypass ||
            compute_info_.launch != LaunchLayout::RootRegisters || compute_info_.reads_thread_counts ||
            compute_info_.wave_groups == 0u || (!defer_nonfamily_cand && batched_compute_pipeline_skip_scan(st_.pso)) ||
            (!defer_nonfamily_cand && pgo_enabled_this_close_ && pipeline_pgo_active(st_.pso)))
            return false;
        const uint64_t prog_hash = pipeline_program_hash(st_.pso);
        if (!defer_nonfamily_cand && __builtin_expect(ctx_.config().diag.shader_is_overridden(prog_hash) &&
                                                          !ctx_.config().diag.shader_has_batched_override(prog_hash),
                                                      0))
            return false;
        if (__builtin_expect(is_native_depth_copy_hash(prog_hash) || prog_hash == kPostfxDepthUpscaleHash, 0))
            return false;
    } else {
        bool same_run = pending_cs_indirect_ && pending_cs_run_.size() < kMaxIndirectInstancesPerRun;
        if (same_run && st_.pso != pending_cs_last_pso_) {
            refresh_compute_info();
            const uint64_t prog_hash = st_.pso ? pipeline_program_hash(st_.pso) : 0;
            same_run = pending_cs_family_id_ != 0 && st_.pso != nullptr && compute_info_.pipeline != VK_NULL_HANDLE &&
                       compute_info_.batched_family_id == pending_cs_family_id_ &&
                       (compute_info_.batched_flags & DiagConfig::kBatchedFlagQueueCountsCompact) ==
                           (pending_cs_batched_flags_ & DiagConfig::kBatchedFlagQueueCountsCompact) &&
                       compute_info_.console_group[0] == pending_cs_console_group_x_ &&
                       compute_info_.launch == LaunchLayout::RootRegisters && !compute_info_.reads_thread_counts &&
                       compute_info_.wave_groups == pending_cs_wave_groups_ &&
                       compute_info_.native_abi == pending_cs_native_abi_ &&
                       !(pgo_enabled_this_close_ && pipeline_pgo_active(st_.pso)) &&
                       ctx_.config().diag.shader_has_batched_override(prog_hash);
            switched_family_pso = same_run;
        }
        if (!same_run) {
            flush_pending_cs_run(false);
            return false;
        }
    }

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    const bool any_storage_twin = heaps.has_storage_twin();
    auto tables_safe_and_twin_free = [&](const TableUavSlots* slots,
                                         const uint64_t tables[TableUavSlots::kMaxRuns]) -> bool {
        const HeapBinding& res_heap = binder_->resource_heap();
        const uint64_t heap_end = res_heap.game_va + res_heap.bytes;
        for (uint32_t r = 0; r < slots->runs; ++r) {
            const uint64_t table = tables[r];
            if (!table)
                continue;
            const TableUavSlots::Run& run = slots->run[r];
            const uint64_t off_bytes = uint64_t(run.first) * 32u;
            const uint64_t run_bytes = uint64_t(run.count) * 32u;
            if (__builtin_expect(table > UINT64_MAX - off_bytes, 0))
                return false;
            const uint64_t at = table + off_bytes;
            if (__builtin_expect(at < res_heap.game_va || at > heap_end || run_bytes > heap_end - at, 0))
                return false;
            if (any_storage_twin) {
                for (uint32_t s = 0; s < run.count; ++s) {
                    const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
                    if (__builtin_expect(heaps.storage_twin(read_uav_word7_cached(word7)), 0))
                        return false;
                }
            }
        }
        return true;
    };

    if (!continuing) {
        if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
            set_heaps();
            bind_flags_ &= ~kBindHeapsChanged;
        }
        if (__builtin_expect(st_.pso != trace_pso_, 0))
            refresh_trace_pso();
        const RootLayout* bound_layout = binder_->layout(true);
        const RootLayout* prog_layout = trace_pso_rl_[1];
        if (__builtin_expect(prog_layout != cmp_uav_prog_layout_ || bound_layout != cmp_uav_bound_layout_, 0)) {
            cmp_uav_prog_layout_ = prog_layout;
            cmp_uav_bound_layout_ = bound_layout;
            cmp_uav_layout_unbounded_ =
                (bound_layout &&
                 ((bound_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*bound_layout))) ||
                (prog_layout &&
                 ((prog_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*prog_layout)));
        }
        bool uav_unknown_write = compute_info_.uav_has_unbounded || cmp_uav_layout_unbounded_;
        const TableUavSlots* uav_slots = &compute_info_.uav_slots;
        if (!uav_slots->known) {
            refresh_twin_layout_slots(bound_layout);
            uav_slots = &twin_layout_slots_;
            uav_unknown_write |= twin_layout_unbounded_;
        }
        if (__builtin_expect(uav_slots->overflow, 0))
            return false;
        if (__builtin_expect(uav_unknown_write, 0)) {
            const bool direct_uav_possible =
                compute_info_.uav_slots.known
                    ? compute_info_.direct_uav_image_possible
                    : ((bound_layout && (bound_layout->flags & kRootHeapDirectlyIndexed) != 0) ||
                       (prog_layout && (prog_layout->flags & kRootHeapDirectlyIndexed) != 0));
            const bool unbounded_range = (bound_layout && layout_has_unbounded_uav(*bound_layout)) ||
                                         (prog_layout && layout_has_unbounded_uav(*prog_layout));
            if (direct_uav_possible || unbounded_range)
                return false;
        }
        uint64_t init_tables[TableUavSlots::kMaxRuns]{};
        if (uav_slots->runs > 0) {
            for (uint32_t r = 0; r < uav_slots->runs; ++r)
                init_tables[r] = binder_->view_value(true, uav_slots->run[r].parameter);
            if (!tables_safe_and_twin_free(uav_slots, init_tables))
                return false;
        }
        if (__builtin_expect(binder_->table_form(), 0))
            binder_->set_launch_form(false);
        if (const uint64_t keys = uint64_t(compute_info_.root_key) << 32 | binder_->bound_key(true);
            __builtin_expect(keys != compute_key_checked_, 0)) {
            require_root_key(compute_info_.root_key, binder_->bound_key(true), 61);
            compute_key_checked_ = keys;
        }
        require_thread_counts_read(false, compute_info_.reads_thread_counts, 61);

        const memory::GpuSpan args =
            resolve_indirect_checked(ind_span_, c->arg_address, 12u, false, "ExecuteIndirect(Dispatch)",
                                     pre ? pre->match_arg(c->arg_address, 12u) : nullptr);
        if (!args.device_address)
            return false;

        end_rendering();
        sync_native_views(true);
        uint8_t ind_arg_prods = last_ind_only_owed_prods_;
        bool ind_arg_seg_entry = last_ind_only_seg_entry_;
        last_ind_only_owed_prods_ = 0;
        last_ind_only_seg_entry_ = false;
        if (__builtin_expect((seg_entry_owed_ & (kDomCompute | kDomIndirect)) != 0 || owed_prods_[kDomIdxCompute] ||
                                 owed_prods_[kDomIdxIndirect],
                             0)) {
            ind_arg_prods |= uint8_t(owed_prods_[kDomIdxIndirect] & ~owed_prods_[kDomIdxCompute]);
            if ((seg_entry_owed_ & kDomIndirect) != 0 && (seg_entry_owed_ & kDomCompute) == 0)
                ind_arg_seg_entry = true;
            settle_owed_dependency(ConsumerInfo{.domains = kDomCompute | kDomIndirect});
        }

        HeldCsDispatch held{};
        held.diag_op_idx = diag_op_idx_++;
        held.pso = st_.pso;
        held.generic_pipe = (compute_info_.batched_family_id == 0 && !deferred_family_runs_.empty())
                                ? select_effective_pipeline(true, compute_info_.pipeline, true)
                                : compute_info_.pipeline;
        held.native_abi = compute_info_.native_abi;
        held.ind_buf = args.buffer;
        held.ind_off = args.offset;
        held.ind_bda = args.device_address;
        auto resolve_view = [&](uint64_t a) { return cached_span(rv_span_, a, 4).device_address; };
        binder_->snapshot_compute_registers(resolve_view, held.inst.res_base, held.inst.smp_base, held.inst.args,
                                            held.table_blocks);
        held.inst.num_wg[3] = compute_info_.wave_groups;
        held.inst.reserved[0] = compute_info_.batched_variant_id;
        held.inst.reserved[2] = compute_info_.batched_flags;

        if (uav_slots && uav_slots->runs > 0) {
            for (uint32_t r = 0; r < uav_slots->runs; ++r) {
                const TableUavSlots::Run& run = uav_slots->run[r];
                const uint64_t table = init_tables[r];
                if (!table)
                    continue;
                const uint64_t at = table + uint64_t(run.first) * 32u;
                for (uint32_t s = 0; s < run.count; ++s) {
                    const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
                    record_uav_word7_in_segment(word7, read_uav_word7_cached(word7));
                }
            }
        }
        note_indirect_read(c->arg_address, args, 12u);
        if (__builtin_expect(uav_barrier_elision_, 1))
            record_compute_dispatch_accesses(c->arg_address, 12u);
        if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
            const uint64_t ex_lo = args.device_address;
            const uint64_t ex_hi = (ex_lo && 12u <= UINT64_MAX - ex_lo) ? (ex_lo + 12u) : 0;
            inv_record_compute_uav_writes_cold(ex_lo, ex_hi);
        }

        if (compute_info_.batched_family_id != 0) {
            DeferredFamilyRun* bucket = nullptr;
            for (DeferredFamilyRun& cand : deferred_family_runs_) {
                if (cand.family_id == compute_info_.batched_family_id) {
                    bucket = &cand;
                    break;
                }
            }
            if (bucket &&
                (bucket->dispatches.size() >= kMaxIndirectInstancesPerRun ||
                 (bucket->batched_flags & DiagConfig::kBatchedFlagQueueCountsCompact) !=
                     (compute_info_.batched_flags & DiagConfig::kBatchedFlagQueueCountsCompact) ||
                 bucket->console_group_x != compute_info_.console_group[0] ||
                 bucket->wave_groups != compute_info_.wave_groups || bucket->native_abi != compute_info_.native_abi)) {
                flush_deferred_family_runs();
                bucket = nullptr;
            }
            if (!bucket) {
                bucket = &deferred_family_runs_.emplace_back();
                bucket->family_id = compute_info_.batched_family_id;
            }
            if (bucket->dispatches.empty()) {
                bucket->batched_flags = compute_info_.batched_flags & DiagConfig::kBatchedFlagQueueCountsCompact;
                bucket->console_group_x = compute_info_.console_group[0];
                bucket->wave_groups = compute_info_.wave_groups;
                bucket->native_abi = compute_info_.native_abi;
                bucket->uav_unknown = uav_unknown_write;
                bucket->ind_arg_prods = ind_arg_prods;
                bucket->ind_arg_seg_entry = ind_arg_seg_entry;
                bucket->first_pso = st_.pso;
                bucket->first_generic_pipe = compute_info_.pipeline;
            } else {
                bucket->uav_unknown |= uav_unknown_write;
                bucket->ind_arg_prods |= ind_arg_prods;
                bucket->ind_arg_seg_entry |= ind_arg_seg_entry;
            }
            bucket->dispatches.push_back(held);
            return true;
        }
        if (!deferred_family_runs_.empty() && deferred_nonfamily_dispatches_.size() < 512u) {
            deferred_nonfamily_uav_unknown_ |= uav_unknown_write;
            deferred_nonfamily_dispatches_.push_back(held);
            return true;
        }

        pending_cs_pso_ = st_.pso;
        pending_cs_last_pso_ = st_.pso;
        pending_cs_generic_pipe_ = compute_info_.pipeline;
        pending_cs_family_id_ = 0;
        pending_cs_batched_flags_ = 0;
        pending_cs_console_group_x_ = compute_info_.console_group[0];
        pending_cs_native_abi_ = compute_info_.native_abi;
        pending_cs_indirect_ = true;
        pending_cs_first_shape_ = {};
        pending_cs_binder_mutated_ = false;
        pending_cs_total_wg_ = 0;
        pending_cs_wave_groups_ = compute_info_.wave_groups;
        pending_cs_uav_unknown_ = uav_unknown_write;
        pending_cs_uav_slots_ = uav_slots;
        std::memcpy(pending_cs_uav_tables_, init_tables, sizeof(init_tables));
        pending_cs_tables_dirty_ = false;
        pending_cs_ind_arg_prods_ = ind_arg_prods;
        pending_cs_ind_arg_seg_entry_ = ind_arg_seg_entry;
        pending_cs_run_.push_back(held);
        return true;
    }

    if (switched_family_pso) {
        if (__builtin_expect(st_.pso != trace_pso_, 0))
            refresh_trace_pso();
        const RootLayout* bound_layout = binder_->layout(true);
        const RootLayout* prog_layout = trace_pso_rl_[1];
        if (__builtin_expect(prog_layout != cmp_uav_prog_layout_ || bound_layout != cmp_uav_bound_layout_, 0)) {
            cmp_uav_prog_layout_ = prog_layout;
            cmp_uav_bound_layout_ = bound_layout;
            cmp_uav_layout_unbounded_ =
                (bound_layout &&
                 ((bound_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*bound_layout))) ||
                (prog_layout &&
                 ((prog_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*prog_layout)));
        }
        bool uav_unknown_write = compute_info_.uav_has_unbounded || cmp_uav_layout_unbounded_;
        const TableUavSlots* uav_slots = &compute_info_.uav_slots;
        if (!uav_slots->known) {
            refresh_twin_layout_slots(bound_layout);
            uav_slots = &twin_layout_slots_;
            uav_unknown_write |= twin_layout_unbounded_;
        }
        if (__builtin_expect(uav_slots->overflow, 0)) {
            flush_pending_cs_run(false);
            return false;
        }
        if (__builtin_expect(uav_unknown_write, 0)) {
            const bool direct_uav_possible =
                compute_info_.uav_slots.known
                    ? compute_info_.direct_uav_image_possible
                    : ((bound_layout && (bound_layout->flags & kRootHeapDirectlyIndexed) != 0) ||
                       (prog_layout && (prog_layout->flags & kRootHeapDirectlyIndexed) != 0));
            const bool unbounded_range = (bound_layout && layout_has_unbounded_uav(*bound_layout)) ||
                                         (prog_layout && layout_has_unbounded_uav(*prog_layout));
            if (direct_uav_possible || unbounded_range) {
                flush_pending_cs_run(false);
                return false;
            }
        }
        if (const uint64_t keys = uint64_t(compute_info_.root_key) << 32 | binder_->bound_key(true);
            __builtin_expect(keys != compute_key_checked_, 0)) {
            require_root_key(compute_info_.root_key, binder_->bound_key(true), 61);
            compute_key_checked_ = keys;
        }
        require_thread_counts_read(false, compute_info_.reads_thread_counts, 61);
        pending_cs_uav_unknown_ |= uav_unknown_write;
        pending_cs_uav_slots_ = uav_slots;
        pending_cs_last_pso_ = st_.pso;
        if (uav_slots->runs > 0) {
            for (uint32_t r = 0; r < uav_slots->runs; ++r)
                pending_cs_uav_tables_[r] = binder_->view_value(true, uav_slots->run[r].parameter);
            pending_cs_tables_dirty_ = true;
        }
    }
    if (pending_cs_uav_slots_ && pending_cs_uav_slots_->runs > 0 && pending_cs_tables_dirty_) {
        if (!tables_safe_and_twin_free(pending_cs_uav_slots_, pending_cs_uav_tables_)) {
            flush_pending_cs_run(true);
            return false;
        }
    }
    const memory::GpuSpan args =
        resolve_indirect_checked(ind_span_, c->arg_address, 12u, false, "ExecuteIndirect(Dispatch)",
                                 pre ? pre->match_arg(c->arg_address, 12u) : nullptr);
    if (!args.device_address) {
        flush_pending_cs_run(false);
        return false;
    }

    HeldCsDispatch held{};
    held.diag_op_idx = diag_op_idx_++;
    held.generic_pipe = switched_family_pso ? compute_info_.pipeline : pending_cs_run_.back().generic_pipe;
    held.ind_buf = args.buffer;
    held.ind_off = args.offset;
    held.ind_bda = args.device_address;
    auto resolve_view = [&](uint64_t a) { return cached_span(rv_span_, a, 4).device_address; };
    binder_->snapshot_compute_registers(resolve_view, held.inst.res_base, held.inst.smp_base, held.inst.args,
                                        held.table_blocks);
    held.inst.num_wg[3] = pending_cs_wave_groups_;
    held.inst.reserved[0] =
        switched_family_pso ? compute_info_.batched_variant_id : pending_cs_run_.back().inst.reserved[0];
    held.inst.reserved[2] = switched_family_pso ? compute_info_.batched_flags : pending_cs_run_.back().inst.reserved[2];

    if (pending_cs_uav_slots_ && pending_cs_uav_slots_->runs > 0 && pending_cs_tables_dirty_) {
        for (uint32_t r = 0; r < pending_cs_uav_slots_->runs; ++r) {
            const TableUavSlots::Run& run = pending_cs_uav_slots_->run[r];
            const uint64_t table = pending_cs_uav_tables_[r];
            if (!table)
                continue;
            const uint64_t at = table + uint64_t(run.first) * 32u;
            for (uint32_t s = 0; s < run.count; ++s) {
                const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
                record_uav_word7_in_segment(word7, read_uav_word7_cached(word7));
            }
        }
        pending_cs_tables_dirty_ = false;
    }
    note_indirect_read(c->arg_address, args, 12u);
    if (__builtin_expect(uav_barrier_elision_, 1))
        record_compute_dispatch_accesses(c->arg_address, 12u);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        const uint64_t ex_lo = args.device_address;
        const uint64_t ex_hi = (ex_lo && 12u <= UINT64_MAX - ex_lo) ? (ex_lo + 12u) : 0;
        inv_record_compute_uav_writes_cold(ex_lo, ex_hi);
    }
    pending_cs_run_.push_back(held);
    return true;
}

// These records are from one barrier-free sweep. Prepare a dense copy in one pass per run, not a
// barrier per dispatch. Folded runs have their own guard. The sentinel never enters holdback.
// A held dispatch replays the guest's own arguments, so a program split into wave_groups > 1 workgroups per console
// wave needs the same gx scaling the unbatched ExecuteIndirect path does; without it only the first
// 1/wave_groups of the grid runs. The guard switch adds its 16-bit axis caps on top.
bool Translator::prepare_held_indirect(HeldCsDispatch* held, size_t count) {
    if (!count)
        return false;
    if (!ctx_.config().diag.indirect_guard) {
        uint32_t widest = 1u;
        for (size_t i = 0; i < count; ++i)
            widest = std::max(widest, held[i].inst.num_wg[3]);
        if (widest <= 1u)
            return false;
        if (!ctx_.held_indirect_scaled_seen.exchange(true, std::memory_order_relaxed))
            DIAG_ALWAYS(gpu_device, "type=held_indirect_scaled wave_groups=%u count=%zu", widest, count);
    }
    struct Source {
        uint64_t address;
        uint32_t scale, pad;
    };
    static_assert(sizeof(Source) == 16);
    Source sources[256];
    while (count) {
        const uint32_t n = uint32_t(std::min<size_t>(count, std::size(sources)));
        for (uint32_t i = 0; i < n; ++i)
            sources[i] = {held[i].ind_bda, std::max(1u, held[i].inst.num_wg[3]), 0};
        memory::GpuSpan table{};
        table.device_address = place_root_table(reinterpret_cast<const uint8_t*>(sources), n * sizeof(Source));
        CmdExecuteIndirect cmd{};
        cmd.max_count = n;
        const auto copy = prep_indirect_args(IndirectSentinel::Kind::Dispatch, &cmd, 0, table, nullptr, 1);
        for (uint32_t i = 0; i < n; ++i) {
            held[i].ind_buf = copy.buffer;
            held[i].ind_off = copy.offset + i * copy.stride;
        }
        held += n;
        count -= n;
    }
    // The utility pipeline overwrote push bytes 0..79, not the native heap index at 176.
    known_push_bytes_ = 0;
    bind_flags_ |= kBindNoInitial;
    return true;
}

void Translator::flush_pending_cs_run(bool stopped_on_twin) {
    static_assert(batched_cs::kMaxInstancesPerRun * sizeof(batched_cs::InstanceRecord) == RootTableArena::kChunkBytes);
    static_assert(batched_cs::kMaxWorkgroupsPerRun * sizeof(batched_cs::WgMapEntry) == RootTableArena::kChunkBytes);
    if (pending_cs_run_.empty())
        return;
    const uint32_t run_k = uint32_t(pending_cs_run_.size());
    const bool is_indirect = pending_cs_indirect_;
    const uint32_t total_wg = pending_cs_total_wg_;
    // Indirect batching incurs indirect_batch_prep.comp + a COMPUTE->DRAW_INDIRECT barrier + 64 KiB scratch, which
    // only beats back-to-back barrier-free vkCmdDispatchIndirect launches once the run amortizes that fixed cost.
    // Multi-PSO uber-kernel families avoid heavy I-cache thrashing and compact dead workgroups, so folding pays off
    // starting at 2 dispatches.
    constexpr uint32_t kMinIndirectRunLength = 6u;
    const uint32_t min_run = is_indirect ? (pending_cs_family_id_ != 0 ? 2u : kMinIndirectRunLength)
                                         : (total_wg == run_k ? 2u : batched_cs::kMinRunLength);
    const uint32_t first_op = pending_cs_run_[0].diag_op_idx;
    const uint32_t saved_diag_op_idx = diag_op_idx_;

    // Fast path for unmutated singleton: run standard dispatch so PGO / direct launch apply unchanged.
    if (run_k == 1u && !pending_cs_binder_mutated_) {
        note_cs_reject(stopped_on_twin ? VkDeviceContext::ComputeInstancingReject::Twin
                                       : VkDeviceContext::ComputeInstancingReject::Singleton);
        HeldCsDispatch single = pending_cs_run_[0];
        const DispatchShape single_shape = pending_cs_first_shape_;
        pending_cs_run_.clear();
        pending_cs_total_wg_ = 0;
        pending_cs_indirect_ = false;
        pending_cs_family_id_ = 0;
        pending_cs_batched_flags_ = 0;
        pending_cs_console_group_x_ = 1;
        pending_cs_last_pso_ = nullptr;
        pending_cs_ind_arg_prods_ = 0;
        pending_cs_ind_arg_seg_entry_ = false;
        flush_pending_clears();
        clear_all_discarded_attachments();
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(true, 1);
        if (is_indirect) {
            prepare_compute_binder();
            if (__builtin_expect((seg_entry_owed_ & (kDomCompute | kDomIndirect)) != 0 || owed_prods_[kDomIdxCompute] ||
                                     owed_prods_[kDomIdxIndirect],
                                 0))
                settle_owed_dependency(ConsumerInfo{.domains = kDomCompute | kDomIndirect});
            if (!heaps_bound_)
                bind_descriptor_heaps();
            (void)prepare_held_indirect(&single, 1);
            const VkPipeline eff_pipe = select_effective_pipeline(true, pending_cs_generic_pipe_, true);
            record_pool_desc_scan(true, "ExecuteIndirect(Dispatch)");
            if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
                reemit_compute_state();
            if (!heaps_bound_)
                bind_descriptor_heaps();
            bind_guest_pipeline(true, eff_pipe);
            bind_arguments(true);
            const uint32_t span_q = profile_span_begin(true);
            note_push_history();
            record_cmd(vkCmdDispatchIndirect, single.ind_buf, single.ind_off);
            ++stats_.dispatches;
            profile_span_end(span_q, Recording::kProfileDispatchIndirect, 1u, true);
            unbarriered_prods_ |= kProdCompute;
            if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
                inv_note_consumer_cold(true, false, false, true);
                inv_seg_meta_.wrote_storage = true;
            }
            note_work(true);
            crumb_run(CmdOp::ExecuteIndirect);
        } else {
            uint32_t block[4] = {};
            single_shape.thread_block(block);
            if (std::memcmp(block, dispatch_block_, sizeof block) != 0) {
                std::memcpy(dispatch_block_, block, sizeof block);
                bind_flags_ |= kBindDispatchDirty;
            }
            prepare_compute_binder();
            if (__builtin_expect((seg_entry_owed_ & kDomCompute) || owed_prods_[kDomIdxCompute], 0))
                settle_owed_dependency(ConsumerInfo{.domains = kDomCompute});
            launch_dispatch(&single.cmd, single_shape);
            crumb_run(CmdOp::Dispatch);
        }
        seg_cb_content_ |= Recording::kSegCbWork;
        seg_has_work_ = true;
        note_segment_pass();
        work_since_barrier_ = true;
        return;
    }

    VkPipeline batched_pipe = VK_NULL_HANDLE;
    if (run_k < min_run) {
        note_cs_reject(stopped_on_twin ? VkDeviceContext::ComputeInstancingReject::Twin
                       : run_k == 1u   ? VkDeviceContext::ComputeInstancingReject::Singleton
                                       : VkDeviceContext::ComputeInstancingReject::Short);
    } else if (ctx_.root_tables().free_chunks() < 4u) {
        note_cs_reject(VkDeviceContext::ComputeInstancingReject::Arena);
    } else {
        batched_pipe = ensure_batched_compute_pipeline(pending_cs_pso_);
        if (pending_cs_pso_ == compute_pso_)
            compute_batch_skip_scan_ = compute_batch_static_ok_ && batched_compute_pipeline_skip_scan(pending_cs_pso_);
        if (batched_pipe == VK_NULL_HANDLE)
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Pipe);
    }

    flush_pending_clears();
    clear_all_discarded_attachments();
    const uint8_t flush_doms = is_indirect ? uint8_t(kDomCompute | kDomIndirect) : uint8_t(kDomCompute);
    if (__builtin_expect((seg_entry_owed_ & flush_doms) != 0 || owed_prods_[kDomIdxCompute] ||
                             (is_indirect && owed_prods_[kDomIdxIndirect]),
                         0)) {
        if (is_indirect && batched_pipe != VK_NULL_HANDLE) {
            if (owed_prods_[kDomIdxIndirect] != 0)
                owed_prods_[kDomIdxCompute] |= owed_prods_[kDomIdxIndirect];
            if ((seg_entry_owed_ & kDomIndirect) != 0)
                seg_entry_owed_ |= kDomCompute;
            if (pending_cs_ind_arg_prods_ != 0) {
                owed_prods_[kDomIdxCompute] |= pending_cs_ind_arg_prods_;
                pending_cs_ind_arg_prods_ = 0;
            }
            if (pending_cs_ind_arg_seg_entry_) {
                seg_entry_owed_ |= kDomCompute;
                pending_cs_ind_arg_seg_entry_ = false;
            }
        }
        settle_owed_dependency(ConsumerInfo{.domains = flush_doms});
    }
    const uint32_t zero_dispatch[4] = {};
    if (std::memcmp(dispatch_block_, zero_dispatch, sizeof dispatch_block_) != 0) {
        std::memset(dispatch_block_, 0, sizeof dispatch_block_);
        bind_flags_ |= kBindDispatchDirty;
    }
    if (__builtin_expect(pending_cs_uav_unknown_, 0))
        rec_->segments[seg_idx_].has_unknown_image_write = true;

    if (!heaps_bound_)
        bind_descriptor_heaps();
    if (bind_flags_ & kBindNoInitial)
        last_pushed_heap_words_valid_ = false;
    // Acquire the resource-heap SSBO index on CPU first; byte 176 is pushed after bind_guest_pipeline().
    uint32_t sampler_heap_words_idx = 0u;
    if (pending_cs_native_abi_) {
        acquire_native_heap_words();
        if (batched_pipe != VK_NULL_HANDLE && native_heap_words_idx_ == 0u) {
            // Without a live Set 3 heap-words SSBO the folded shader would read descriptor index 0 (null) for
            // every table slot; decline folding so the per-dispatch replay reads Set 2 table UBOs instead.
            batched_pipe = VK_NULL_HANDLE;
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Env);
        } else if (batched_pipe != VK_NULL_HANDLE) {
            sampler_heap_words_idx = acquire_native_sampler_heap_words();
            if (pending_cs_family_id_ != 0 && binder_->sampler_heap().game_va != 0 && sampler_heap_words_idx == 0u) {
                batched_pipe = VK_NULL_HANDLE;
                note_cs_reject(VkDeviceContext::ComputeInstancingReject::Env);
            }
        }
    }

    if (batched_pipe != VK_NULL_HANDLE) {
        batch_cs_instances_.clear();
        batch_cs_instances_.reserve(run_k);
        const uint32_t table_dwords = pending_cs_native_abi_ ? binder_->compute_resource_table_dwords() : 0u;
        const uint32_t heap_base = uint32_t(binder_->resource_heap().effective_gpu_va());
        uint64_t wg_map_bda = 0;
        VkBuffer ind_scratch_buf = VK_NULL_HANDLE;
        uint64_t ind_scratch_off = 0;

        if (is_indirect) {
            batch_cs_ind_arg_bdas_.clear();
            batch_cs_ind_arg_bdas_.reserve(run_k);
            for (uint32_t idx = 0; idx < run_k; ++idx) {
                const HeldCsDispatch& h = pending_cs_run_[idx];
                auto& inst = batch_cs_instances_.emplace_back(h.inst);
                inst.reserved[1] = sampler_heap_words_idx;
                for (uint32_t dwords = table_dwords; dwords; dwords &= dwords - 1u) {
                    uint32_t& arg = inst.args[__builtin_ctz(dwords)];
                    if (arg)
                        arg -= heap_base;
                }
                batch_cs_ind_arg_bdas_.push_back(h.ind_bda);
            }
        } else {
            batch_cs_wg_map_.clear();
            batch_cs_wg_map_.reserve(total_wg);
            for (uint32_t idx = 0; idx < run_k; ++idx) {
                const HeldCsDispatch& h = pending_cs_run_[idx];
                auto& inst = batch_cs_instances_.emplace_back(h.inst);
                inst.reserved[1] = sampler_heap_words_idx;
                // Register snapshots retain console table handles for fallback replay. The folded shader's HeapWords
                // view starts at the bound heap, so its resource table arguments are byte offsets into that view.
                for (uint32_t dwords = table_dwords; dwords; dwords &= dwords - 1u) {
                    uint32_t& arg = inst.args[__builtin_ctz(dwords)];
                    if (arg)
                        arg -= heap_base;
                }
                const uint32_t hx = h.groups[0] * pending_cs_wave_groups_;
                for (uint32_t z = 0; z < h.groups[2]; ++z)
                    for (uint32_t y = 0; y < h.groups[1]; ++y)
                        for (uint32_t x = 0; x < hx; ++x)
                            batch_cs_wg_map_.push_back({uint16_t(idx), uint16_t(x), uint16_t(y), uint16_t(z)});
            }
        }

        const uint64_t inst_table_bda =
            place_root_table(reinterpret_cast<const uint8_t*>(batch_cs_instances_.data()),
                             uint32_t(batch_cs_instances_.size() * sizeof(batched_cs::InstanceRecord)));

        if (is_indirect) {
            const uint64_t arg_bds_bda =
                place_root_table(reinterpret_cast<const uint8_t*>(batch_cs_ind_arg_bdas_.data()),
                                 uint32_t(batch_cs_ind_arg_bdas_.size() * sizeof(uint64_t)));
            const uint32_t job_max_wg =
                (run_k >= 16u) ? (batched_cs::kMaxWorkgroupsPerRun * 2u) : batched_cs::kMaxWorkgroupsPerRun;
            const uint64_t wg_map_bytes = uint64_t(job_max_wg) * sizeof(batched_cs::WgMapEntry);
            uint64_t ind_scratch_bda = 0;
            ind_scratch_buf =
                ctx_.recording_indirect_scratch(*rec_, 256u + wg_map_bytes, ind_scratch_off, ind_scratch_bda);
            wg_map_bda = ind_scratch_bda + 256u;

            // Prior GPU writes to guest indirect argument buffers are usually already visible to COMPUTE_SHADER /
            // SHADER_READ_BIT via flush_barrier() or settle_owed_dependency(). Only when entry 0's prepare_work_op()
            // settled a DRAW_INDIRECT-only obligation (without COMPUTE_SHADER) do we emit a narrow src -> COMPUTE
            // SHADER_STORAGE_READ barrier here so indirect_batch_prep.comp sees the argument buffer cleanly.
            if (__builtin_expect(pending_cs_ind_arg_prods_ != 0 || pending_cs_ind_arg_seg_entry_, 0)) {
                VkPipelineStageFlags2 ss = 0;
                VkAccessFlags2 sa = 0;
                if (pending_cs_ind_arg_seg_entry_) {
                    seg_entry_src(compute_family_, ctx_.supports_native_rt(), ctx_.supports_native_rt_maintenance1(),
                                  ss, sa);
                }
                if (pending_cs_ind_arg_prods_ != 0) {
                    VkPipelineStageFlags2 ps = 0;
                    VkAccessFlags2 pa = 0;
                    producers_to_src(pending_cs_ind_arg_prods_, compute_family_, ps, pa);
                    ss |= ps;
                    sa |= pa;
                }
                sanitize_for_queue(ss, sa, compute_family_);
                VkMemoryBarrier2 prep_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                prep_mb.srcStageMask = ss;
                prep_mb.srcAccessMask = sa;
                prep_mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                prep_mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo prep_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                prep_dep.memoryBarrierCount = 1u;
                prep_dep.pMemoryBarriers = &prep_mb;
                record_cmd(vkCmdPipelineBarrier2, &prep_dep);
                pending_cs_ind_arg_prods_ = 0;
                pending_cs_ind_arg_seg_entry_ = false;
            }

            struct BatchPrepJob {
                uint64_t arg_bds_va;
                uint64_t inst_va;
                uint64_t wg_map_va;
                uint64_t out_ind_va;
                uint64_t res_heap_va;
                uint32_t count;
                uint32_t wave_groups;
                uint32_t max_wg;
                uint32_t compact_mode;
                uint32_t res_heap_bytes;
                uint32_t wave_size;
            };
            static_assert(sizeof(BatchPrepJob) == 64u);
            struct BatchPrepPush {
                uint64_t jobs_va;
                uint32_t num_jobs;
                uint32_t pad;
            };
            static_assert(sizeof(BatchPrepPush) == 16u);
            const HeapBinding& res_heap = binder_->resource_heap();
            const uint32_t wave_size =
                (pending_cs_console_group_x_ >= pending_cs_wave_groups_ && pending_cs_wave_groups_ > 0u &&
                 (pending_cs_console_group_x_ % pending_cs_wave_groups_) == 0u)
                    ? (pending_cs_console_group_x_ / pending_cs_wave_groups_)
                    : 0u;
            const bool want_qcompact = (pending_cs_batched_flags_ & DiagConfig::kBatchedFlagQueueCountsCompact) != 0 &&
                                       pending_cs_native_abi_ && res_heap.final_va != 0 && res_heap.bytes >= 32u &&
                                       wave_size > 0u;
            const uint32_t heap_bytes_u32 =
                res_heap.bytes > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(res_heap.bytes);
            const BatchPrepJob prep_job{arg_bds_bda,
                                        inst_table_bda,
                                        wg_map_bda,
                                        ind_scratch_bda,
                                        want_qcompact ? res_heap.final_va : 0ull,
                                        run_k,
                                        pending_cs_wave_groups_,
                                        job_max_wg,
                                        want_qcompact ? 1u : 0u,
                                        want_qcompact ? heap_bytes_u32 : 0u,
                                        wave_size};
            const uint64_t jobs_bda =
                place_root_table(reinterpret_cast<const uint8_t*>(&prep_job), uint32_t(sizeof(prep_job)));
            const BatchPrepPush prep_push{jobs_bda, 1u, 0u};
            if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
                reemit_compute_state();
            if (!heaps_bound_)
                bind_descriptor_heaps();
            record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_COMPUTE, ctx_.indirect_batch_prep_pipeline());
            VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            pdi.offset = 0u;
            pdi.data = {&prep_push, sizeof(prep_push)};
            record_cmd(ctx_.cmd_push_data(), &pdi);
            shadow_push(0u, &prep_push, uint32_t(sizeof prep_push));
            record_cmd(vkCmdDispatch, 1u, 1u, 1u);

            VkMemoryBarrier2 post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            post_mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            post_dep.memoryBarrierCount = 1u;
            post_dep.pMemoryBarriers = &post_mb;
            record_cmd(vkCmdPipelineBarrier2, &post_dep);

            bound_compute_ = VK_NULL_HANDLE;
            bind_flags_ |= kBindNoInitial;
            known_push_bytes_ = 0;
            last_pushed_zero_span_addr_ = 0;
            last_pushed_heap_words_valid_ = false;
            last_pushed_quad_sample_mask_ = 0;
            last_pushed_quad_sample_mask_valid_ = false;
        } else {
            wg_map_bda = place_root_table(reinterpret_cast<const uint8_t*>(batch_cs_wg_map_.data()),
                                          uint32_t(batch_cs_wg_map_.size() * sizeof(batched_cs::WgMapEntry)));
        }

        if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
            reemit_compute_state();
        if (!heaps_bound_)
            bind_descriptor_heaps();
        bind_guest_pipeline(true, batched_pipe);

        const uint64_t res_base = batch_cs_instances_[0].res_base;
        const uint64_t smp_base = batch_cs_instances_[0].smp_base;
        const uint64_t batch_tables[2] = {inst_table_bda, wg_map_bda};
        const bool full = (bind_flags_ & kBindNoInitial) != 0;
        const bool zero_span_supported = ctx_.native_buffer_caps().supports_zero_span();
        bool merged_native_push = false;
        if (full) {
            alignas(8) uint8_t push_buf[kPushDataBytes]{};
            const uint64_t range_word = ctx_.safe_page().word_address();
            const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
            std::memcpy(push_buf + 0, &res_base, 8);
            std::memcpy(push_buf + 8, &smp_base, 8);
            std::memcpy(push_buf + batched_cs::kPushInstTableOffset, &inst_table_bda, 8);
            std::memcpy(push_buf + batched_cs::kPushWgMapOffset, &wg_map_bda, 8);
            if (pending_cs_native_abi_)
                std::memcpy(push_buf + kTableBlocksPushOffset, batch_tables, sizeof batch_tables);
            std::memcpy(push_buf + 120, &range_word, 8);
            if (zero_span_supported) {
                std::memcpy(push_buf + kZeroSpanPushOffset, &zero_span_addr, 8);
                std::memcpy(push_buf + kQuadSampleMaskPushOffset, &st_.sample_mask, 8);
            }
            const uint32_t max_pd = ctx_.native_buffer_caps().max_push_data_size;
            const uint32_t push_len =
                zero_span_supported ? kPushDataBytes : (max_pd ? std::min<uint32_t>(128u, max_pd) : 128u);
            if (pending_cs_native_abi_ && push_len == kPushDataBytes && merge_native_push()) {
                push_native_full(push_buf, push_len);
                merged_native_push = true;
            } else {
                push_data(0, push_buf, push_len);
            }
            const uint32_t save_len = std::min<uint32_t>(push_len, sizeof known_push_);
            std::memcpy(known_push_, push_buf, save_len);
            known_push_bytes_ = save_len;
            if (zero_span_supported) {
                last_pushed_zero_span_addr_ = zero_span_addr;
                last_pushed_quad_sample_mask_ = st_.sample_mask;
                last_pushed_quad_sample_mask_valid_ = true;
            }
            bind_flags_ &= ~kBindNoInitial;
        } else {
            const uint64_t hdr[4] = {res_base, smp_base, inst_table_bda, wg_map_bda};
            push_data(0, hdr, sizeof hdr);
            std::memcpy(known_push_, hdr, sizeof hdr);
            known_push_bytes_ = std::max<uint32_t>(known_push_bytes_, uint32_t(sizeof hdr));
            if (pending_cs_native_abi_)
                push_compute_span({batch_tables, kTableBlocksPushOffset, uint32_t(sizeof batch_tables)}, false);
            if (zero_span_supported) {
                const uint64_t zero_span_addr = ctx_.safe_page().zero_span_address();
                if (zero_span_addr && zero_span_addr != last_pushed_zero_span_addr_) {
                    push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof zero_span_addr);
                    last_pushed_zero_span_addr_ = zero_span_addr;
                }
            }
        }
        if (full && !merged_native_push)
            last_pushed_heap_words_valid_ = false;
        if (pending_cs_native_abi_ && !merged_native_push)
            push_native_heap_words();
        binder_->invalidate_pushed();

        const uint32_t prof_q = profile_span_begin(true);
        if (is_indirect) {
            note_push_history();
            record_cmd(vkCmdDispatchIndirect, ind_scratch_buf, ind_scratch_off);
            profile_span_end(prof_q, Recording::kProfileDispatchIndirect, 1u, true);
        } else {
            note_push_history();
            record_cmd(vkCmdDispatch, total_wg, 1, 1);
            if (__builtin_expect(prof_q != UINT32_MAX, 0)) {
                const uint32_t inst_groups[3] = {total_wg, 1u, 1u};
                profile_dispatch_end(prof_q, inst_groups);
            }
        }
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(true, run_k, run_k - 1u);
        ++stats_.dispatches;
        ++cs_runs_instanced_;
        cs_dispatches_folded_ += uint64_t(run_k - 1u);
    } else {
        // Replay each held dispatch with its snapshotted arguments, descriptor tables, and exact PSO pipeline.
        if (is_indirect)
            prepare_held_indirect(pending_cs_run_.data(), pending_cs_run_.size());
        VkPipeline cur_replay_pipe = VK_NULL_HANDLE;
        const bool zero_span_supported = ctx_.native_buffer_caps().supports_zero_span();
        for (uint32_t idx = 0; idx < run_k; ++idx) {
            const HeldCsDispatch& h = pending_cs_run_[idx];
            const VkPipeline target_pipe = h.generic_pipe ? h.generic_pipe : pending_cs_generic_pipe_;
            if (__builtin_expect(ctx_.config().diag.compute_reemit, 0)) { // each replayed dispatch starts from fresh binds and a full push
                reemit_compute_state();
                cur_replay_pipe = VK_NULL_HANDLE;
            }
            if (!heaps_bound_)
                bind_descriptor_heaps();
            if (target_pipe != cur_replay_pipe) {
                bind_guest_pipeline(true, target_pipe);
                cur_replay_pipe = target_pipe;
            }
            const bool full = (bind_flags_ & kBindNoInitial) != 0;
            bool merged_native_push = false;
            if (full) {
                alignas(8) uint8_t push_buf[kPushDataBytes]{};
                const uint64_t range_word = ctx_.safe_page().word_address();
                const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
                std::memcpy(push_buf + 0, &h.inst.res_base, 8);
                std::memcpy(push_buf + 8, &h.inst.smp_base, 8);
                std::memcpy(push_buf + 16, h.inst.args, 48);
                std::memcpy(push_buf + kTableBlocksPushOffset, h.table_blocks, sizeof h.table_blocks);
                std::memcpy(push_buf + 120, &range_word, 8);
                if (zero_span_supported) {
                    std::memcpy(push_buf + kZeroSpanPushOffset, &zero_span_addr, 8);
                    std::memcpy(push_buf + kQuadSampleMaskPushOffset, &st_.sample_mask, 8);
                }
                const uint32_t max_pd = ctx_.native_buffer_caps().max_push_data_size;
                const uint32_t push_len =
                    zero_span_supported ? kPushDataBytes : (max_pd ? std::min<uint32_t>(128u, max_pd) : 128u);
                if (pending_cs_native_abi_ && push_len == kPushDataBytes && merge_native_push()) {
                    push_native_full(push_buf, push_len);
                    merged_native_push = true;
                } else {
                    push_data(0, push_buf, push_len);
                }
                const uint32_t save_len = std::min<uint32_t>(push_len, sizeof known_push_);
                std::memcpy(known_push_, push_buf, save_len);
                known_push_bytes_ = save_len;
                if (zero_span_supported) {
                    last_pushed_zero_span_addr_ = zero_span_addr;
                    last_pushed_quad_sample_mask_ = st_.sample_mask;
                    last_pushed_quad_sample_mask_valid_ = true;
                }
                bind_flags_ &= ~kBindNoInitial;
            } else {
                alignas(8) uint8_t pb[64];
                std::memcpy(pb + 0, &h.inst.res_base, 8);
                std::memcpy(pb + 8, &h.inst.smp_base, 8);
                std::memcpy(pb + 16, h.inst.args, 48);
                push_compute_span({pb, 0, 64}, false);
                push_compute_span({h.table_blocks, kTableBlocksPushOffset, uint32_t(sizeof h.table_blocks)}, false);
                if (zero_span_supported) {
                    const uint64_t zero_span_addr = ctx_.safe_page().zero_span_address();
                    if (zero_span_addr && zero_span_addr != last_pushed_zero_span_addr_) {
                        push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof zero_span_addr);
                        last_pushed_zero_span_addr_ = zero_span_addr;
                    }
                }
            }
            if (full && !merged_native_push)
                last_pushed_heap_words_valid_ = false;
            if (pending_cs_native_abi_ && !merged_native_push)
                push_native_heap_words();
            if (is_indirect) {
                if (__builtin_expect(profiling_, 0)) {
                    const uint32_t q = profile_span_begin(true);
                    note_push_history();
                    record_cmd(vkCmdDispatchIndirect, h.ind_buf, h.ind_off);
                    profile_span_end(q, Recording::kProfileDispatchIndirect, 1u, true);
                } else {
                    note_push_history();
                    record_cmd(vkCmdDispatchIndirect, h.ind_buf, h.ind_off);
                }
            } else {
                const uint32_t gx = h.groups[0] * pending_cs_wave_groups_;
                if (__builtin_expect(profiling_, 0)) {
                    const uint32_t q = profile_span_begin(true);
                    note_push_history();
                    record_cmd(vkCmdDispatch, gx, h.groups[1], h.groups[2]);
                    const uint32_t grps[3] = {gx, h.groups[1], h.groups[2]};
                    profile_dispatch_end(q, grps);
                } else {
                    note_push_history();
                    record_cmd(vkCmdDispatch, gx, h.groups[1], h.groups[2]);
                }
            }
            ++stats_.dispatches;
        }
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(true, run_k, 0u);
        binder_->invalidate_pushed();
    }

    unbarriered_prods_ |= kProdCompute;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(true, false, false, is_indirect);
        inv_seg_meta_.wrote_storage = true;
    }
    note_work(true);
    diag_op_idx_ = first_op + 1u;
    crumb_run(is_indirect ? CmdOp::ExecuteIndirect : CmdOp::Dispatch);
    diag_op_idx_ = saved_diag_op_idx;
    run_last_ = diag_op_idx_;
    seg_has_work_ = true;
    note_segment_pass();
    seg_cb_content_ |= Recording::kSegCbWork;
    work_since_barrier_ = true;
    pending_cs_run_.clear();
    pending_cs_total_wg_ = 0;
    pending_cs_indirect_ = false;
    pending_cs_family_id_ = 0;
    pending_cs_batched_flags_ = 0;
    pending_cs_console_group_x_ = 1;
    pending_cs_last_pso_ = nullptr;
    pending_cs_ind_arg_prods_ = 0;
    pending_cs_ind_arg_seg_entry_ = false;
}

void Translator::flush_deferred_family_runs() {
    if (deferred_family_runs_.empty() && deferred_nonfamily_dispatches_.empty())
        return;
    if (!pending_cs_run_.empty())
        flush_pending_cs_run(false);

    std::vector<DeferredFamilyRun> runs;
    runs.swap(deferred_family_runs_);
    std::vector<HeldCsDispatch> tail_dispatches;
    tail_dispatches.swap(deferred_nonfamily_dispatches_);
    const bool tail_uav_unknown = deferred_nonfamily_uav_unknown_;
    deferred_nonfamily_uav_unknown_ = false;

    const uint32_t saved_diag_op_idx = diag_op_idx_;
    void* const saved_pso = st_.pso;

    flush_pending_clears();
    clear_all_discarded_attachments();
    const uint8_t flush_doms = uint8_t(kDomCompute | kDomIndirect);
    uint8_t merged_ind_prods = 0;
    bool merged_ind_seg_entry = false;
    bool any_uav_unknown = tail_uav_unknown;
    bool any_native_abi = false;
    bool any_foldable_candidate = false;
    uint32_t first_op = UINT32_MAX;

    const HeapBinding& res_heap = binder_->resource_heap();
    const bool res_heap_ok = res_heap.final_va != 0 && res_heap.bytes >= 32u;
    auto compute_wave_size = [](const DeferredFamilyRun& r) noexcept -> uint32_t {
        return (r.console_group_x >= r.wave_groups && r.wave_groups > 0u && (r.console_group_x % r.wave_groups) == 0u)
                   ? (r.console_group_x / r.wave_groups)
                   : 0u;
    };
    auto wants_queue_counts_compact = [&](const DeferredFamilyRun& r, uint32_t wave_size) noexcept -> bool {
        return (r.batched_flags & DiagConfig::kBatchedFlagQueueCountsCompact) != 0 && r.native_abi && res_heap_ok &&
               wave_size > 0u;
    };

    for (const DeferredFamilyRun& r : runs) {
        if (r.dispatches.empty())
            continue;
        any_uav_unknown |= r.uav_unknown;
        any_native_abi |= r.native_abi;
        merged_ind_prods |= r.ind_arg_prods;
        merged_ind_seg_entry |= r.ind_arg_seg_entry;
        const uint32_t wave_size = compute_wave_size(r);
        if (r.dispatches.size() >= 2u || wants_queue_counts_compact(r, wave_size))
            any_foldable_candidate = true;
        if (first_op == UINT32_MAX)
            first_op = r.dispatches[0].diag_op_idx;
    }
    for (const HeldCsDispatch& h : tail_dispatches) {
        any_native_abi |= h.native_abi;
        if (first_op == UINT32_MAX)
            first_op = h.diag_op_idx;
    }
    if (first_op == UINT32_MAX)
        return;

    if (__builtin_expect(
            (seg_entry_owed_ & flush_doms) != 0 || owed_prods_[kDomIdxCompute] || owed_prods_[kDomIdxIndirect], 0)) {
        if (any_foldable_candidate) {
            if (owed_prods_[kDomIdxIndirect] != 0)
                owed_prods_[kDomIdxCompute] |= owed_prods_[kDomIdxIndirect];
            if ((seg_entry_owed_ & kDomIndirect) != 0)
                seg_entry_owed_ |= kDomCompute;
            if (merged_ind_prods != 0) {
                owed_prods_[kDomIdxCompute] |= merged_ind_prods;
                merged_ind_prods = 0;
            }
            if (merged_ind_seg_entry) {
                seg_entry_owed_ |= kDomCompute;
                merged_ind_seg_entry = false;
            }
        }
        settle_owed_dependency(ConsumerInfo{.domains = flush_doms});
    }

    const uint32_t zero_dispatch[4] = {};
    if (std::memcmp(dispatch_block_, zero_dispatch, sizeof dispatch_block_) != 0) {
        std::memset(dispatch_block_, 0, sizeof dispatch_block_);
        bind_flags_ |= kBindDispatchDirty;
    }
    if (__builtin_expect(any_uav_unknown, 0))
        rec_->segments[seg_idx_].has_unknown_image_write = true;

    if (!heaps_bound_)
        bind_descriptor_heaps();
    if (bind_flags_ & kBindNoInitial)
        last_pushed_heap_words_valid_ = false;

    uint32_t sampler_heap_words_idx = 0u;
    bool native_heaps_ok = true;
    if (any_native_abi) {
        acquire_native_heap_words();
        if (native_heap_words_idx_ == 0u) {
            native_heaps_ok = false;
        } else {
            sampler_heap_words_idx = acquire_native_sampler_heap_words();
            if (binder_->sampler_heap().game_va != 0 && sampler_heap_words_idx == 0u)
                native_heaps_ok = false;
        }
    }

    struct FoldedLaunch {
        DeferredFamilyRun* run = nullptr;
        VkPipeline batched_pipe = VK_NULL_HANDLE;
        uint64_t inst_table_bda = 0;
        uint64_t wg_map_bda = 0;
        VkBuffer ind_scratch_buf = VK_NULL_HANDLE;
        uint64_t ind_scratch_off = 0;
        uint64_t res_base = 0;
        uint64_t smp_base = 0;
        uint32_t wave_size = 0;
        bool want_qcompact = false;
    };
    std::vector<FoldedLaunch> folded;
    folded.reserve(runs.size());
    std::vector<DeferredFamilyRun*> fallback_runs;

    for (DeferredFamilyRun& r : runs) {
        if (r.dispatches.empty())
            continue;
        const uint32_t run_k = uint32_t(r.dispatches.size());
        const uint32_t wave_size = compute_wave_size(r);
        const bool want_qcompact = wants_queue_counts_compact(r, wave_size);
        VkPipeline bpipe = VK_NULL_HANDLE;
        if (run_k < 2u && !want_qcompact) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Singleton);
        } else if (ctx_.root_tables().free_chunks() < 4u) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Arena);
        } else if (r.native_abi && !native_heaps_ok) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Env);
        } else {
            bpipe = ensure_batched_compute_pipeline(r.first_pso);
            if (bpipe == VK_NULL_HANDLE)
                note_cs_reject(VkDeviceContext::ComputeInstancingReject::Pipe);
        }
        if (bpipe != VK_NULL_HANDLE) {
            FoldedLaunch fl{};
            fl.run = &r;
            fl.batched_pipe = bpipe;
            fl.wave_size = wave_size;
            fl.want_qcompact = want_qcompact;
            folded.push_back(fl);
        } else {
            fallback_runs.push_back(&r);
        }
    }

    for (DeferredFamilyRun* r : fallback_runs)
        prepare_held_indirect(r->dispatches.data(), r->dispatches.size());
    prepare_held_indirect(tail_dispatches.data(), tail_dispatches.size());

    // Phase 1: run ALL indirect_batch_prep.comp dispatches back-to-back BEFORE any heavy resolve shaders launch,
    // followed by ONE single post_mb barrier (zero heavy-shader pipeline drains!).
    if (!folded.empty()) {
        if (__builtin_expect(merged_ind_prods != 0 || merged_ind_seg_entry, 0)) {
            VkPipelineStageFlags2 ss = 0;
            VkAccessFlags2 sa = 0;
            if (merged_ind_seg_entry) {
                seg_entry_src(compute_family_, ctx_.supports_native_rt(), ctx_.supports_native_rt_maintenance1(), ss,
                              sa);
            }
            if (merged_ind_prods != 0) {
                VkPipelineStageFlags2 ps = 0;
                VkAccessFlags2 pa = 0;
                producers_to_src(merged_ind_prods, compute_family_, ps, pa);
                ss |= ps;
                sa |= pa;
            }
            sanitize_for_queue(ss, sa, compute_family_);
            VkMemoryBarrier2 prep_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            prep_mb.srcStageMask = ss;
            prep_mb.srcAccessMask = sa;
            prep_mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            prep_mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo prep_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            prep_dep.memoryBarrierCount = 1u;
            prep_dep.pMemoryBarriers = &prep_mb;
            record_cmd(vkCmdPipelineBarrier2, &prep_dep);
        }

        const uint32_t table_dwords = binder_->compute_resource_table_dwords();
        const uint32_t heap_base = uint32_t(res_heap.effective_gpu_va());
        const uint32_t heap_bytes_u32 =
            res_heap.bytes > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(res_heap.bytes);

        struct BatchPrepJob {
            uint64_t arg_bds_va;
            uint64_t inst_va;
            uint64_t wg_map_va;
            uint64_t out_ind_va;
            uint64_t res_heap_va;
            uint32_t count;
            uint32_t wave_groups;
            uint32_t max_wg;
            uint32_t compact_mode;
            uint32_t res_heap_bytes;
            uint32_t wave_size;
        };
        static_assert(sizeof(BatchPrepJob) == 64u);
        struct BatchPrepPush {
            uint64_t jobs_va;
            uint32_t num_jobs;
            uint32_t pad;
        };
        static_assert(sizeof(BatchPrepPush) == 16u);

        std::vector<BatchPrepJob> prep_jobs;
        prep_jobs.reserve(folded.size());
        for (FoldedLaunch& fl : folded) {
            const DeferredFamilyRun& r = *fl.run;
            const uint32_t run_k = uint32_t(r.dispatches.size());
            batch_cs_instances_.clear();
            batch_cs_instances_.reserve(run_k);
            batch_cs_ind_arg_bdas_.clear();
            batch_cs_ind_arg_bdas_.reserve(run_k);
            const uint32_t td = r.native_abi ? table_dwords : 0u;
            for (uint32_t idx = 0; idx < run_k; ++idx) {
                const HeldCsDispatch& h = r.dispatches[idx];
                auto& inst = batch_cs_instances_.emplace_back(h.inst);
                inst.reserved[1] = sampler_heap_words_idx;
                for (uint32_t dwords = td; dwords; dwords &= dwords - 1u) {
                    uint32_t& arg = inst.args[__builtin_ctz(dwords)];
                    if (arg)
                        arg -= heap_base;
                }
                batch_cs_ind_arg_bdas_.push_back(h.ind_bda);
            }
            fl.res_base = batch_cs_instances_[0].res_base;
            fl.smp_base = batch_cs_instances_[0].smp_base;
            fl.inst_table_bda =
                place_root_table(reinterpret_cast<const uint8_t*>(batch_cs_instances_.data()),
                                 uint32_t(batch_cs_instances_.size() * sizeof(batched_cs::InstanceRecord)));
            const uint64_t arg_bds_bda =
                place_root_table(reinterpret_cast<const uint8_t*>(batch_cs_ind_arg_bdas_.data()),
                                 uint32_t(batch_cs_ind_arg_bdas_.size() * sizeof(uint64_t)));
            // Larger consolidated indirect families (e.g. merged rt_resolve/scattering sweeps at 4K) can exceed 8192
            // compacted workgroups; grant 16384 WgMapEntry slots (128 KiB) when run_k >= 16 while keeping 8192 (64 KiB)
            // for small families.
            const uint32_t job_max_wg =
                (run_k >= 16u) ? (batched_cs::kMaxWorkgroupsPerRun * 2u) : batched_cs::kMaxWorkgroupsPerRun;
            const uint64_t wg_map_bytes = uint64_t(job_max_wg) * sizeof(batched_cs::WgMapEntry);
            uint64_t ind_scratch_bda = 0;
            fl.ind_scratch_buf =
                ctx_.recording_indirect_scratch(*rec_, 256u + wg_map_bytes, fl.ind_scratch_off, ind_scratch_bda);
            fl.wg_map_bda = ind_scratch_bda + 256u;

            prep_jobs.push_back(BatchPrepJob{arg_bds_bda, fl.inst_table_bda, fl.wg_map_bda, ind_scratch_bda,
                                             fl.want_qcompact ? res_heap.final_va : 0ull, run_k, r.wave_groups,
                                             job_max_wg, fl.want_qcompact ? 1u : 0u,
                                             fl.want_qcompact ? heap_bytes_u32 : 0u, fl.wave_size});
        }

        // Launch ALL prep jobs in parallel via one vkCmdDispatch(chunk_n, 1, 1) on the 256-thread pipeline
        // (chunked at 1024 jobs to stay strictly within RootTableArena::kChunkBytes = 64 KiB).
        constexpr size_t kMaxJobsPerChunk = RootTableArena::kChunkBytes / sizeof(BatchPrepJob);
        if (!prep_jobs.empty()) {
            if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
                reemit_compute_state();
            if (!heaps_bound_)
                bind_descriptor_heaps();
            record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_COMPUTE, ctx_.indirect_batch_prep_pipeline());
            for (size_t off = 0; off < prep_jobs.size(); off += kMaxJobsPerChunk) {
                const uint32_t chunk_n = uint32_t(std::min(kMaxJobsPerChunk, prep_jobs.size() - off));
                const uint64_t jobs_bda = place_root_table(reinterpret_cast<const uint8_t*>(prep_jobs.data() + off),
                                                           chunk_n * uint32_t(sizeof(BatchPrepJob)));
                const BatchPrepPush prep_push{jobs_bda, chunk_n, 0u};
                VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi.offset = 0u;
                pdi.data = {&prep_push, sizeof(prep_push)};
                record_cmd(ctx_.cmd_push_data(), &pdi);
                shadow_push(0u, &prep_push, uint32_t(sizeof prep_push));
                record_cmd(vkCmdDispatch, chunk_n, 1u, 1u);
            }
        }

        VkMemoryBarrier2 post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        post_mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        post_mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_mb.dstAccessMask =
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.memoryBarrierCount = 1u;
        post_dep.pMemoryBarriers = &post_mb;
        record_cmd(vkCmdPipelineBarrier2, &post_dep);

        bound_compute_ = VK_NULL_HANDLE;
        bind_flags_ |= kBindNoInitial;
        known_push_bytes_ = 0;
        last_pushed_zero_span_addr_ = 0;
        last_pushed_heap_words_valid_ = false;
        last_pushed_quad_sample_mask_ = 0;
        last_pushed_quad_sample_mask_valid_ = false;
    }

    // Phase 2: launch all folded uber-kernels + fallback runs + deferred non-family tail dispatches back-to-back with
    // ZERO barriers between them so every SM stays saturated with 100% cross-family GPU overlap.
    const bool zero_span_supported = ctx_.native_buffer_caps().supports_zero_span();
    const uint32_t max_pd = ctx_.native_buffer_caps().max_push_data_size;
    const uint32_t full_push_len =
        zero_span_supported ? kPushDataBytes : (max_pd ? std::min<uint32_t>(128u, max_pd) : 128u);

    for (const FoldedLaunch& fl : folded) {
        const DeferredFamilyRun& r = *fl.run;
        const uint32_t run_k = uint32_t(r.dispatches.size());
        if (__builtin_expect(ctx_.config().diag.compute_reemit, 0))
            reemit_compute_state(); // each folded launch: fresh binds and a full push
        if (!heaps_bound_)
            bind_descriptor_heaps();
        st_.pso = r.first_pso;
        bind_guest_pipeline(true, fl.batched_pipe);
        const uint64_t batch_tables[2] = {fl.inst_table_bda, fl.wg_map_bda};
        const bool full = (bind_flags_ & kBindNoInitial) != 0;
        bool merged_native_push = false;
        if (full) {
            alignas(8) uint8_t push_buf[kPushDataBytes]{};
            const uint64_t range_word = ctx_.safe_page().word_address();
            const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
            std::memcpy(push_buf + 0, &fl.res_base, 8);
            std::memcpy(push_buf + 8, &fl.smp_base, 8);
            std::memcpy(push_buf + batched_cs::kPushInstTableOffset, &fl.inst_table_bda, 8);
            std::memcpy(push_buf + batched_cs::kPushWgMapOffset, &fl.wg_map_bda, 8);
            if (r.native_abi)
                std::memcpy(push_buf + kTableBlocksPushOffset, batch_tables, sizeof batch_tables);
            std::memcpy(push_buf + 120, &range_word, 8);
            if (zero_span_supported) {
                std::memcpy(push_buf + kZeroSpanPushOffset, &zero_span_addr, 8);
                std::memcpy(push_buf + kQuadSampleMaskPushOffset, &st_.sample_mask, 8);
            }
            if (r.native_abi && full_push_len == kPushDataBytes && merge_native_push()) {
                push_native_full(push_buf, full_push_len);
                merged_native_push = true;
            } else {
                push_data(0, push_buf, full_push_len);
            }
            const uint32_t save_len = std::min<uint32_t>(full_push_len, sizeof known_push_);
            std::memcpy(known_push_, push_buf, save_len);
            known_push_bytes_ = save_len;
            if (zero_span_supported) {
                last_pushed_zero_span_addr_ = zero_span_addr;
                last_pushed_quad_sample_mask_ = st_.sample_mask;
                last_pushed_quad_sample_mask_valid_ = true;
            }
            bind_flags_ &= ~kBindNoInitial;
        } else {
            const uint64_t hdr[4] = {fl.res_base, fl.smp_base, fl.inst_table_bda, fl.wg_map_bda};
            push_data(0, hdr, sizeof hdr);
            std::memcpy(known_push_, hdr, sizeof hdr);
            known_push_bytes_ = std::max<uint32_t>(known_push_bytes_, uint32_t(sizeof hdr));
            if (r.native_abi)
                push_compute_span({batch_tables, kTableBlocksPushOffset, uint32_t(sizeof batch_tables)}, false);
            if (zero_span_supported) {
                const uint64_t zero_span_addr = ctx_.safe_page().zero_span_address();
                if (zero_span_addr && zero_span_addr != last_pushed_zero_span_addr_) {
                    push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof zero_span_addr);
                    last_pushed_zero_span_addr_ = zero_span_addr;
                }
            }
        }
        if (full && !merged_native_push)
            last_pushed_heap_words_valid_ = false;
        if (r.native_abi && !merged_native_push)
            push_native_heap_words();
        const uint32_t prof_q = profile_span_begin(true);
        note_push_history();
        record_cmd(vkCmdDispatchIndirect, fl.ind_scratch_buf, fl.ind_scratch_off);
        profile_span_end(prof_q, Recording::kProfileDispatchIndirect, 1u, true);
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(true, run_k, run_k - 1u);
        ++stats_.dispatches;
        ++cs_runs_instanced_;
        cs_dispatches_folded_ += uint64_t(run_k - 1u);
    }

    VkPipeline cur_replay_pipe = VK_NULL_HANDLE;
    auto replay_indirect = [&](const HeldCsDispatch& h) {
        st_.pso = h.pso ? h.pso : saved_pso;
        if (__builtin_expect(ctx_.config().diag.compute_reemit, 0)) {
            reemit_compute_state();
            cur_replay_pipe = VK_NULL_HANDLE;
        }
        if (!heaps_bound_)
            bind_descriptor_heaps();
        if (h.generic_pipe != cur_replay_pipe) {
            bind_guest_pipeline(true, h.generic_pipe);
            cur_replay_pipe = h.generic_pipe;
        }
        const bool full = (bind_flags_ & kBindNoInitial) != 0;
        bool merged_native_push = false;
        if (full) {
            alignas(8) uint8_t push_buf[kPushDataBytes]{};
            const uint64_t range_word = ctx_.safe_page().word_address();
            const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
            std::memcpy(push_buf + 0, &h.inst.res_base, 8);
            std::memcpy(push_buf + 8, &h.inst.smp_base, 8);
            std::memcpy(push_buf + 16, h.inst.args, 48);
            std::memcpy(push_buf + kTableBlocksPushOffset, h.table_blocks, sizeof h.table_blocks);
            std::memcpy(push_buf + 120, &range_word, 8);
            if (zero_span_supported) {
                std::memcpy(push_buf + kZeroSpanPushOffset, &zero_span_addr, 8);
                std::memcpy(push_buf + kQuadSampleMaskPushOffset, &st_.sample_mask, 8);
            }
            if (h.native_abi && full_push_len == kPushDataBytes && merge_native_push()) {
                push_native_full(push_buf, full_push_len);
                merged_native_push = true;
            } else {
                push_data(0, push_buf, full_push_len);
            }
            const uint32_t save_len = std::min<uint32_t>(full_push_len, sizeof known_push_);
            std::memcpy(known_push_, push_buf, save_len);
            known_push_bytes_ = save_len;
            if (zero_span_supported) {
                last_pushed_zero_span_addr_ = zero_span_addr;
                last_pushed_quad_sample_mask_ = st_.sample_mask;
                last_pushed_quad_sample_mask_valid_ = true;
            }
            bind_flags_ &= ~kBindNoInitial;
        } else {
            alignas(8) uint8_t pb[64];
            std::memcpy(pb + 0, &h.inst.res_base, 8);
            std::memcpy(pb + 8, &h.inst.smp_base, 8);
            std::memcpy(pb + 16, h.inst.args, 48);
            push_compute_span({pb, 0, 64}, false);
            push_compute_span({h.table_blocks, kTableBlocksPushOffset, uint32_t(sizeof h.table_blocks)}, false);
            if (zero_span_supported) {
                const uint64_t zero_span_addr = ctx_.safe_page().zero_span_address();
                if (zero_span_addr && zero_span_addr != last_pushed_zero_span_addr_) {
                    push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof zero_span_addr);
                    last_pushed_zero_span_addr_ = zero_span_addr;
                }
            }
        }
        if (full && !merged_native_push)
            last_pushed_heap_words_valid_ = false;
        if (h.native_abi && !merged_native_push)
            push_native_heap_words();
        if (__builtin_expect(profiling_, 0)) {
            const uint32_t q = profile_span_begin(true);
            note_push_history();
            record_cmd(vkCmdDispatchIndirect, h.ind_buf, h.ind_off);
            profile_span_end(q, Recording::kProfileDispatchIndirect, 1u, true);
        } else {
            note_push_history();
            record_cmd(vkCmdDispatchIndirect, h.ind_buf, h.ind_off);
        }
        ++stats_.dispatches;
    };

    for (DeferredFamilyRun* r : fallback_runs) {
        for (const HeldCsDispatch& h : r->dispatches)
            replay_indirect(h);
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(true, uint32_t(r->dispatches.size()), 0u);
    }
    for (const HeldCsDispatch& h : tail_dispatches)
        replay_indirect(h);
    if (!tail_dispatches.empty() && __builtin_expect(nvperf_ranges_, 0))
        nvperf_note_op_cold(true, uint32_t(tail_dispatches.size()), 0u);

    binder_->invalidate_pushed();
    st_.pso = saved_pso;
    unbarriered_prods_ |= kProdCompute;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(true, false, false, true);
        inv_seg_meta_.wrote_storage = true;
    }
    note_work(true);
    diag_op_idx_ = first_op + 1u;
    crumb_run(CmdOp::ExecuteIndirect);
    diag_op_idx_ = saved_diag_op_idx;
    run_last_ = diag_op_idx_;
    seg_has_work_ = true;
    note_segment_pass();
    seg_cb_content_ |= Recording::kSegCbWork;
    work_since_barrier_ = true;
}

void Translator::record_indirect_dispatch_bookkeeping(uint64_t arg_va, const memory::GpuSpan& args, uint64_t span,
                                                      uint32_t max_count, bool record_uav_table_reads) {
    if (record_uav_table_reads) {
        if (__builtin_expect(st_.pso != trace_pso_, 0))
            refresh_trace_pso();
        const RootLayout* bound_layout = binder_->layout(true);
        const RootLayout* prog_layout = trace_pso_rl_[1];
        if (__builtin_expect(prog_layout != cmp_uav_prog_layout_ || bound_layout != cmp_uav_bound_layout_, 0)) {
            cmp_uav_prog_layout_ = prog_layout;
            cmp_uav_bound_layout_ = bound_layout;
            cmp_uav_layout_unbounded_ =
                (bound_layout &&
                 ((bound_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*bound_layout))) ||
                (prog_layout &&
                 ((prog_layout->flags & kRootHeapDirectlyIndexed) != 0 || layout_has_unbounded_uav(*prog_layout)));
        }
        bool uav_unknown = compute_info_.uav_has_unbounded || cmp_uav_layout_unbounded_;
        const TableUavSlots* uav_slots = &compute_info_.uav_slots;
        if (!uav_slots->known) {
            refresh_twin_layout_slots(bound_layout);
            uav_slots = &twin_layout_slots_;
            uav_unknown |= twin_layout_unbounded_;
        }
        if (__builtin_expect(uav_unknown, 0))
            rec_->segments[seg_idx_].has_unknown_image_write = true;
        for (uint32_t r = 0; r < uav_slots->runs; ++r) {
            const TableUavSlots::Run& run = uav_slots->run[r];
            const uint64_t table = binder_->view_value(true, run.parameter);
            if (!table)
                continue;
            const uint64_t at = table + uint64_t(run.first) * 32u;
            for (uint32_t s = 0; s < run.count; ++s) {
                const auto* word7 = reinterpret_cast<const uint32_t*>(at + uint64_t(s) * 32u + 28u);
                record_uav_word7_in_segment(word7, read_uav_word7_cached(word7));
            }
        }
    }
    note_indirect_read(arg_va, args, span);
    unbarriered_prods_ |= kProdCompute;
    if (__builtin_expect(uav_barrier_elision_, 1))
        record_compute_dispatch_accesses(arg_va, span);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_note_consumer_cold(true, false, false, true);
        inv_seg_meta_.wrote_storage = true;
        const uint64_t ex_lo = args.device_address;
        const uint64_t ex_hi = (ex_lo && span <= UINT64_MAX - ex_lo) ? (ex_lo + span) : 0;
        inv_record_compute_uav_writes_cold(ex_lo, ex_hi);
    }
    if (__builtin_expect(sentinel_on_, 0))
        sentinel_note_writes(diag_op_idx_ - 1);
    note_work(true);
}

void Translator::sentinel_note_writes(uint32_t op_idx) {
    const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
    for_each_compute_buffer_uav([&](uint64_t dva, uint64_t bytes, bool root) {
        if (bytes > UINT64_MAX - dva)
            return;
        sentinel_writers_.push_back({dva, dva + bytes, rec_->diag_rec_id, op_idx, pi.pso_hash, pi.stage_hash[0], root});
    });
}

uint64_t Translator::place_root_table(const uint8_t* table, uint32_t bytes) {
    RootTableArena& arena = ctx_.root_tables();
    const uint32_t need = std::max(64u, (bytes + 63) & ~63u); // a cache line each; an empty table still gets one
    // Uniform-buffer usage aligns the arena's base; 64 KiB chunks preserve that alignment.
    const uint32_t alignment = std::max(64u, uint32_t(ctx_.min_uniform_buffer_offset_alignment()));
    table_used_ = (table_used_ + alignment - 1u) & ~(alignment - 1u);
    if (table_used_ + need > RootTableArena::kChunkBytes) {
        table_chunks_.push_back(arena.take());
        table_used_ = 0;
    }
    const uint32_t chunk = table_chunks_.back();
    std::memcpy(arena.cpu(chunk) + table_used_, table, bytes);
    const uint64_t a = arena.gpu(chunk) + table_used_;
    table_used_ += need;
    ++stats_.root_tables;
    return a;
}

void Translator::sync_native_views(bool compute) {
    // A native-v1 pipeline (native_binding_abi.h) takes root views as heap indices: switching between it and a v1
    // pipeline re-resolves the bound views. Reads the bound pipeline's info, so a draw refreshes info_ first
    // (refresh_graphics_draw_info).
    const bool native = compute ? compute_info_.native_abi : info_.native_abi;
    if (__builtin_expect(native != (binder_ && binder_->native_views(compute)), 0)) {
        ensure_binder();
        binder_->set_native_views(compute, native);
    }
}

// RTX 30/40 probe (diag.compute_reemit): treat the command buffer as fresh before a compute dispatch. Rebind both
// descriptor heaps now, before the push, then push every byte and rebind the pipeline, so nothing the dispatch reads
// comes from an earlier push or bind. The guest's logical state (st_, binder_) is unchanged.
void Translator::reemit_compute_state() {
    bind_descriptor_heaps();
    bind_flags_ |= kBindNoInitial;
    bound_compute_ = VK_NULL_HANDLE;
    known_push_bytes_ = 0;
    last_pushed_zero_span_addr_ = 0;
    last_pushed_heap_words_valid_ = false;
    last_pushed_quad_sample_mask_ = 0;
    last_pushed_quad_sample_mask_valid_ = false;
}

void Translator::bind_arguments(bool compute) {
    if (__builtin_expect(compute, 0)) {
        ensure_binder();
        const bool want_table = (compute_info_.launch == LaunchLayout::RootTableAddress);
        if (__builtin_expect(binder_->table_form() != want_table, 0))
            binder_->set_launch_form(want_table);
    }
    sync_native_views(compute);
    // bind_changed(full) also discards the push comparison cache. Do this before
    // unchanged() so the current draw/dispatch gets the full refresh.
    // Note: compute callers invoke reemit_compute_state() BEFORE bind_guest_pipeline(true, ...)
    // so descriptor heaps and pipeline are bound before vkCmdPushDataEXT runs here.
    if (__builtin_expect(!compute && ctx_.config().diag.refresh_draw_arguments(), 0))
        bind_flags_ |= kBindNoInitial;
    if (__builtin_expect(compute && ctx_.config().diag.compute_reemit, 0)) {
        bind_flags_ |= kBindNoInitial;
        known_push_bytes_ = 0;
        last_pushed_zero_span_addr_ = 0;
        last_pushed_heap_words_valid_ = false;
        last_pushed_quad_sample_mask_ = 0;
        last_pushed_quad_sample_mask_valid_ = false;
    }
    if (__builtin_expect(!heaps_bound_, 0))
        bind_descriptor_heaps();
    if (__builtin_expect(bind_flags_ == 0 && binder_ && binder_->unchanged(compute), 1))
        return;
    bind_changed(compute);
}

void Translator::prepare_graphics_push_block_cpu() {
    prepare_graphics_binder();
    sync_native_views(false);
    if (__builtin_expect((bind_flags_ & kBindRootBeforeSig) != 0, 0)) {
        binder_->set_signature(false, nullptr, 0);
        binder_->set_view(false, 0, 0);
    }
    const bool zero_span_supported = ctx_.native_buffer_caps().supports_zero_span();
    const uint64_t range_word = ctx_.safe_page().word_address();
    const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
    if (__builtin_expect(ctx_.config().diag.null_table_zero_span, 0))
        binder_->set_null_table_fallback(zero_span_addr);
    (void)binder_->prepare_push(
        false, [&](uint64_t a) { return cached_span(rv_span_, a, 4).device_address; },
        [&](const uint8_t* table, uint32_t n) { return place_root_table(table, n); }, dispatch_block_, false,
        range_word, /*force_full=*/true, zero_span_addr, st_.sample_mask);
    if (__builtin_expect(ctx_.config().diag.null_table_zero_span, 0))
        (void)binder_->take_null_table_hits();
    binder_->invalidate_pushed();
}

uint32_t Translator::acquire_native_heap_words() {
    if (native_heap_words_idx_ == UINT32_MAX) {
        // The recording keeps the heap's words SSBO while it names the index (a heap released or moved before
        // this work completes must not recycle it).
        native_heap_words_idx_ = 0;
        if (NativeHeapWords* h = ctx_.acquire_native_heap_words(binder_->resource_heap())) {
            native_heap_words_idx_ = h->index;
            retain(h);
            h->release();
        }
    }
    return native_heap_words_idx_;
}

void Translator::push_native_heap_words() {
    // Set 3 binding 4 of a native-v1 pipeline reads the bound heap's words through the SSBO index at byte 176.
    (void)acquire_native_heap_words();
    if (ctx_.config().diag.heap_watch) {
        const auto& heap = binder_->resource_heap();
        const uint32_t expected = uint32_t(heap.bytes / sizeof(uint32_t));
        push_data(DescriptorGuard::kExpectedWordsOffset, &expected, sizeof(expected));
    }
    if (!last_pushed_heap_words_valid_ || last_pushed_heap_words_idx_ != native_heap_words_idx_) {
        push_data(native_abi::kHeapWordsIdxPushOffset, &native_heap_words_idx_, sizeof(native_heap_words_idx_));
        last_pushed_heap_words_idx_ = native_heap_words_idx_;
        last_pushed_heap_words_valid_ = true;
    }
}

void Translator::push_native_full(const void* block, uint32_t block_bytes) {
    // One contiguous offset-0 vkCmdPushDataEXT over bytes 0..179 (183 with heap_watch) in place of a full 0..151 push
    // and a separate 4-byte push of the heap-words index at 176. Under Safe Vulkan Paths only for now
    // (merge_native_push): a player's RTX 3080 ran with it. Bytes 152..175 go out as zero, so whatever lives there
    // (the natpix words at 152, the packet-trace pointer at 168) is pushed after bind_arguments().
    static_assert(native_abi::kNativeAbiPushBytes == DescriptorGuard::kExpectedWordsOffset);
    (void)acquire_native_heap_words();
    alignas(8) uint8_t buf[DescriptorGuard::kExpectedWordsOffset + sizeof(uint32_t)]{};
    std::memcpy(buf, block, std::min<uint32_t>(block_bytes, native_abi::kHeapWordsIdxPushOffset));
    std::memcpy(buf + native_abi::kHeapWordsIdxPushOffset, &native_heap_words_idx_, sizeof(uint32_t));
    uint32_t len = native_abi::kNativeAbiPushBytes;
    if (ctx_.config().diag.heap_watch) {
        const auto& heap = binder_->resource_heap();
        const uint32_t expected = uint32_t(heap.bytes / sizeof(uint32_t));
        std::memcpy(buf + DescriptorGuard::kExpectedWordsOffset, &expected, sizeof(expected));
        len += sizeof(expected);
    }
    push_data(0, buf, len);
    last_pushed_heap_words_idx_ = native_heap_words_idx_;
    last_pushed_heap_words_valid_ = true;
}

uint32_t Translator::acquire_native_sampler_heap_words() {
    if (native_sampler_heap_words_idx_ == UINT32_MAX) {
        native_sampler_heap_words_idx_ = 0;
        if (NativeHeapWords* h = ctx_.acquire_native_heap_words(binder_->sampler_heap())) {
            native_sampler_heap_words_idx_ = h->index;
            retain(h);
            h->release();
        }
    }
    return native_sampler_heap_words_idx_;
}

void Translator::bind_changed(bool compute) {
    ensure_binder();
    if (__builtin_expect((bind_flags_ & kBindRootBeforeSig) != 0, 0)) {
        // A root argument was recorded before any root signature: trigger the binder's loud stop.
        binder_->set_signature(compute, nullptr, 0);
        binder_->set_view(compute, 0, 0);
    }
    if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    const bool full = (bind_flags_ & kBindNoInitial) != 0;
    const bool dispatch_dirty = (bind_flags_ & kBindDispatchDirty) != 0;
    const bool zero_span_supported = ctx_.native_buffer_caps().supports_zero_span();
    const uint64_t range_word = full ? ctx_.safe_page().word_address() : 0;
    const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
    if (__builtin_expect(ctx_.config().diag.null_table_zero_span, 0))
        binder_->set_null_table_fallback(zero_span_addr);
    RootBinder::PushSpan span = binder_->prepare_push(
        compute,
        [&](uint64_t a) {
            // A root view names game memory the memory component may know only through this view (default-heap
            // memory with no resource over it): announce it, as slot 70 does, then resolve (cached for non-video).
            return cached_span(rv_span_, a, 4).device_address;
        },
        [&](const uint8_t* table, uint32_t n) { return place_root_table(table, n); }, dispatch_block_, dispatch_dirty,
        range_word, full, zero_span_addr, st_.sample_mask);
    if (__builtin_expect(ctx_.config().diag.null_table_zero_span, 0))
        if (const uint32_t hits = binder_->take_null_table_hits()) {
            const PipelineProfileInfo pi = pipeline_profile_info(st_.pso);
            DIAG(gpu_null_table_push, "blocks=0x%02x compute=%d pso=0x%016llx stage=0x%016llx zero_span=0x%llx", hits,
                 int(compute), static_cast<unsigned long long>(pi.pso_hash),
                 static_cast<unsigned long long>(pi.stage_hash[0]), static_cast<unsigned long long>(zero_span_addr));
        }
    if (!zero_span_supported && span.bytes) {
        // Unsupported push layout (< 152 B): clamp to the legacy 128-byte push block.
        const uint32_t max_pd = ctx_.native_buffer_caps().max_push_data_size;
        const uint32_t limit = max_pd ? std::min<uint32_t>(kZeroSpanPushOffset, max_pd) : kZeroSpanPushOffset;
        if (span.offset >= limit)
            span.bytes = 0;
        else if (span.offset + span.bytes > limit)
            span.bytes = limit - span.offset;
    }
    const bool merged_native_push = full && span.offset == 0 && span.bytes == kPushDataBytes &&
                                    binder_->native_views(compute) && merge_native_push();
    if (merged_native_push) {
        push_native_full(span.data, span.bytes);
        std::memcpy(known_push_, span.data, sizeof known_push_);
        known_push_bytes_ = sizeof known_push_;
    } else if (span.bytes) {
        push_compute_span(span, full);
    }
    if (zero_span_addr) {
        const bool covered = span.bytes && span.offset <= kZeroSpanPushOffset &&
                             span.offset + span.bytes >= kZeroSpanPushOffset + sizeof(zero_span_addr);
        if (!covered && (full || zero_span_addr != last_pushed_zero_span_addr_))
            push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof(zero_span_addr));
        last_pushed_zero_span_addr_ = zero_span_addr;
    }
    if (__builtin_expect(zero_span_supported &&
                             (full || !last_pushed_quad_sample_mask_valid_ || st_.sample_mask != last_pushed_quad_sample_mask_),
                         0)) {
        const bool covered = span.bytes && span.offset <= kQuadSampleMaskPushOffset &&
                             span.offset + span.bytes >= kQuadSampleMaskPushOffset + sizeof(st_.sample_mask);
        if (!covered)
            push_data(kQuadSampleMaskPushOffset, &st_.sample_mask, sizeof(st_.sample_mask));
        last_pushed_quad_sample_mask_ = st_.sample_mask;
        last_pushed_quad_sample_mask_valid_ = true;
    }
    if (full && !merged_native_push)
        last_pushed_heap_words_valid_ = false;
    if (!merged_native_push && __builtin_expect(binder_->native_views(compute), 0))
        push_native_heap_words();
    bind_flags_ &= ~(kBindNoInitial | kBindDispatchDirty);
}

void Translator::retain_buffer_view_adopted(NativeBufferView* v) {
    const size_t cap = seen_cap_;
    size_t h = (reinterpret_cast<uintptr_t>(v) >> 4) * 0x9E3779B97F4A7C15ull >> 40;
    for (size_t i = 0; i < cap; ++i) {
        const size_t pos = (h + i) & (cap - 1);
        HostObject*& slot = seen_data_[pos];
        if (slot == v) {
            v->release();
            return;
        }
        if (!slot) {
            slot = v;
            seen_direct_gen_data_[pos] = 0;
            rec_->retained_buffer_views.push_back(v);
            if (++seen_count_ * 2 > cap)
                rehash();
            return;
        }
    }
    v->release();
}

bool Translator::const_dwords_equal(uint32_t mask, const uint32_t a[kMaxRootArgumentDwords],
                                    const uint32_t b[kMaxRootArgumentDwords]) noexcept {
    while (mask) {
        const uint32_t d = uint32_t(__builtin_ctz(mask));
        mask &= mask - 1u;
        if (a[d] != b[d])
            return false;
    }
    return true;
}

VkPipeline Translator::select_pgo_pipeline(bool compute, VkPipeline generic_pipe) {
    if (__builtin_expect(!pgo_specialize_enabled() || pgo_force_generic_this_close_ || !st_.pso || !binder_ ||
                             has_rt_or_dlss_ops_,
                         1))
        return generic_pipe;
    const bool check_consts = ctx_.pgo_user_data_const_enabled();
    uint32_t live_cmask = 0;
    uint32_t live_cvals[kMaxRootArgumentDwords]{};
    uint64_t cgen = 0;
    if (__builtin_expect(check_consts, 0)) {
        cgen = binder_->const_gen(compute);
        live_cmask = binder_->bound_constant_dwords(compute, live_cvals);
    }
    const bool active_consts = check_consts && live_cmask != 0u;
    if (pgo_last_ && pgo_last_->pso == st_.pso && pgo_last_->compute == compute &&
        pgo_last_->check_consts == active_consts &&
        (!active_consts ||
         (pgo_last_cgen_ == cgen ||
          (pgo_last_->witnessed_const_mask != 0u &&
           (live_cmask & pgo_last_->witnessed_const_mask) == pgo_last_->witnessed_const_mask &&
           const_dwords_equal(pgo_last_->witnessed_const_mask, pgo_last_->const_vals, live_cvals))))) {
        ++pgo_repeats_[uint32_t(pgo_last_->repeat)];
        pgo_repeated_pso_ = pgo_last_->pso;
        return pgo_last_->specialized ? pgo_last_->specialized : generic_pipe;
    }
    PgoMemo key;
    key.pso = st_.pso;
    key.compute = compute;
    key.check_consts = active_consts;
    uint64_t ch = 0;
    if (active_consts) {
        key.const_mask = live_cmask;
        std::memcpy(key.const_vals, live_cvals, sizeof live_cvals);
        uint32_t m = live_cmask;
        ch = live_cmask;
        while (m) {
            const uint32_t d = uint32_t(__builtin_ctz(m));
            m &= m - 1u;
            ch = (ch ^ (uint64_t(live_cvals[d]) + (uint64_t(d) << 32))) * 0x9E3779B97F4A7C15ull;
        }
    }
    const uint64_t h = (reinterpret_cast<uintptr_t>(key.pso) ^ ch ^ uint64_t(compute)) * 0x9E3779B97F4A7C15ull;
    const uint32_t set = uint32_t(h >> 60);
    for (PgoMemo& m : pgo_memo_[set]) {
        if (m.repeat != PgoRepeat::None && m.pso == key.pso && m.compute == compute &&
            m.check_consts == active_consts &&
            (!active_consts ||
             (m.witnessed_const_mask != 0u
                  ? ((live_cmask & m.witnessed_const_mask) == m.witnessed_const_mask &&
                     const_dwords_equal(m.witnessed_const_mask, m.const_vals, live_cvals))
                  : (m.const_mask == live_cmask && const_dwords_equal(live_cmask, m.const_vals, live_cvals))))) {
            ++pgo_repeats_[uint32_t(m.repeat)];
            pgo_repeated_pso_ = m.pso;
            pgo_last_ = &m;
            pgo_last_cgen_ = cgen;
            return m.specialized ? m.specialized : generic_pipe;
        }
    }
    pgo_last_ = nullptr;
    const SpecializedPipelineResult r = lookup_specialized_pipeline(st_.pso, compute, *binder_);
    const bool specialized = r.specialized && r.pipeline;
    if (r.repeat != PgoRepeat::None) {
        key.repeat = r.repeat;
        key.specialized = specialized ? r.pipeline : VK_NULL_HANDLE;
        key.witnessed_const_mask = specialized ? r.witnessed_const_mask : 0u;
        PgoMemo& slot = pgo_memo_[set][pgo_memo_next_[set]++ % kPgoMemoWays];
        slot = key;
        pgo_memo_dirty_sets_ |= uint16_t(1u << set);
        pgo_last_ = &slot;
        pgo_last_cgen_ = cgen;
    }
    if (!specialized)
        return generic_pipe;
    if (r.lifetime_pin) {
        retain(r.lifetime_pin);
        r.lifetime_pin->release();
    }
    return r.pipeline;
}

VkPipeline Translator::select_effective_pipeline(bool compute, VkPipeline generic_pipe, bool allow_pgo) {
    last_op_compute_ = compute;
    last_pipe_mode_ = CapturePipeMode::Generic;
    const bool need_qsm = !compute && needs_quad_sample_mask();
    if (__builtin_expect(need_qsm, 0)) {
        if (ctx_.native_buffer_caps().max_push_data_size < kPushDataBytes)
            stop_loudly("OMSetSampleMaskX requires maxPushDataSize >= 152 bytes", 0);
        const VkPipeline qsm = ensure_quad_sample_mask_graphics_pipeline(st_.pso);
        if (qsm != VK_NULL_HANDLE)
            return qsm;
        stop_loudly(("quad_sample_mask pipeline variant required for " + describe_pipeline(st_.pso) +
                     " but ensure_quad_sample_mask_graphics_pipeline() failed")
                        .c_str(),
                    0);
    }

    if (!pgo_enabled_this_close_ || !allow_pgo || (compute && compute_info_.dlss_rr_bypass))
        return generic_pipe;
    const VkPipeline pipe = select_pgo_pipeline(compute, generic_pipe);
    if (pipe != generic_pipe)
        last_pipe_mode_ = CapturePipeMode::Pgo;
    return pipe;
}

void Translator::needs_program(const CmdDraw* c, const char* what) {
    char buf[384];
    if (st_.pso && pipeline_draw_info(st_.pso).mesh) { // a vertex draw (topology type 0) of a mesh pipeline
        std::snprintf(buf, sizeof buf,
                      "%s (list slot %u) under mesh pipeline %s: a mesh pipeline draws only through ExecuteIndirect "
                      "with argument type 10",
                      what, c->slot, describe_pipeline(st_.pso).c_str());
    } else if (st_.pso) {
        std::snprintf(buf, sizeof buf,
                      "%s (list slot %u) needs a translated GPU program for pipeline %s; programs "
                      "wait for the shader binding contract",
                      what, c->slot, describe_pipeline(st_.pso).c_str());
    } else {
        std::snprintf(buf, sizeof buf, "%s (list slot %u) with no pipeline bound", what, c->slot);
    }
    stop_loudly(buf, 0);
}

// The queue family is a property of a Vulkan command buffer. Work with a graphics-only
// command starts a new segment and stays on the universal family for the remainder of this list.
bool Translator::needs_graphics(CmdOp op, const DecodedIndirect* ind) const {
    if (op == kCmdOpWriteQword)
        return false;
    switch (op) {
    case CmdOp::Dispatch:
    case CmdOp::CopyBufferRegion:
    case CmdOp::CopyBack:
    case CmdOp::CopyMemory:
    case CmdOp::WriteDword:
    case CmdOp::WriteTimestamp:
    case CmdOp::WaitMemory:
    case CmdOp::RtOp:
        return false;
    case CmdOp::ExecuteIndirect:
        return !ind || !ind->is_compute();
    default:
        return true; // including image copies with graphics-only depth or transfer granularity
    }
}

bool Translator::try_hold_mesh_draw(const CmdDraw* draw_cmd, bool is_indirect, uint32_t gx, uint32_t gy, uint32_t gz,
                                    VkBuffer ind_buf, uint64_t ind_off, uint32_t ind_stride) {
    if (!info_.batched_ms_eligible || !info_.pipeline || capturing_ || profiling_ || sentinel_on_ ||
        ctx_.cmd_set_checkpoint_nv() || active_queries_ != 0 || crumbs_ || st_.sample_mask_overridden)
        return false;
    if (!mesh_indirect_fn_)
        mesh_indirect_fn_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
            vkGetDeviceProcAddr(ctx_.device(), "vkCmdDrawMeshTasksIndirectEXT"));
    if (!mesh_indirect_fn_)
        return false;
    if (!is_indirect && !mesh_direct_fn_) {
        mesh_direct_fn_ =
            reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(vkGetDeviceProcAddr(ctx_.device(), "vkCmdDrawMeshTasksEXT"));
        if (!mesh_direct_fn_)
            return false;
    }

    if (!heaps_bound_)
        bind_descriptor_heaps();
    ensure_binder();
    if (bind_flags_ & kBindRootBeforeSig)
        stop_close("a root argument was set before any root signature");
    if (bind_flags_ & kBindHeapsChanged) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    sync_native_views(false);
    if (!binder_->graphics_uses_registers())
        return false;

    if (const uint64_t keys = uint64_t(info_.root_key) << 32 | binder_->bound_key(false); keys != key_checked_) {
        require_root_key(info_.root_key, binder_->bound_key(false), is_indirect ? 61 : 129);
        key_checked_ = keys;
    }

    constexpr uint32_t kInputAssembly = kDirtyTopology | kDirtyVertexBuffers | kDirtyIndexBuffer;
    if (!pending_ms_run_.empty()) {
        bool same_run = st_.pso == pending_ms_pso_ && pending_ms_indirect_ == is_indirect && !st_.targets_changed &&
                        (st_.dirty & ~kInputAssembly) == 0 && pending_ms_run_.size() < batched_ms::kMaxDrawsPerRun &&
                        pending_ms_run_.size() < ctx_.max_draw_indirect_count();
        if (same_run && is_indirect) {
            if (ind_buf != pending_ms_ind_buf_) {
                same_run = false;
                ++ms_indirect_noncontig_;
            } else if (!pending_ms_stride_locked_) {
                if (ind_off > pending_ms_ind_base_off_) {
                    const uint64_t delta = ind_off - pending_ms_ind_base_off_;
                    if (delta >= 12u && (delta & 3u) == 0u && delta <= UINT32_MAX) {
                        pending_ms_ind_stride_ = uint32_t(delta);
                        pending_ms_stride_locked_ = true;
                    } else {
                        same_run = false;
                        ++ms_indirect_noncontig_;
                    }
                } else {
                    same_run = false;
                    ++ms_indirect_noncontig_;
                }
            } else if (ind_off !=
                       pending_ms_ind_base_off_ + uint64_t(pending_ms_run_.size()) * uint64_t(pending_ms_ind_stride_)) {
                same_run = false;
                ++ms_indirect_noncontig_;
            }
        }
        if (!same_run)
            flush_pending_multi_mesh();
    }

    if (pending_ms_run_.empty()) {
        flush_indirect_draw_run_if_active();
        record_graphics_uav_writes();
        prepare_graphics_draw_pipeline();
        record_pool_desc_scan(false, is_indirect ? "ExecuteIndirect(Mesh)" : "DispatchMesh");
        if (!rendering_ || st_.targets_changed)
            begin_rendering(draw_cmd);
        if (const uint32_t todo = (alias_targets_ & info_.alias_rw_mask) & ~alias_seen_; __builtin_expect(todo != 0, 0))
            alias_draw(todo);
        const uint32_t input_assembly = st_.dirty & kInputAssembly;
        st_.dirty &= ~kInputAssembly;
        if (st_.dirty || (info_.vertex_bindings & ~valid_vbs_))
            apply_draw_state(draw_cmd, topology_, false);
        st_.dirty |= input_assembly;
        flush_deferred_queries_in_rendering();
        pending_ms_pso_ = st_.pso;
        pending_ms_generic_pipe_ = info_.pipeline;
        pending_ms_indirect_ = is_indirect;
        pending_ms_ind_buf_ = ind_buf;
        pending_ms_ind_base_off_ = ind_off;
        pending_ms_ind_stride_ = ind_stride;
        pending_ms_stride_locked_ = false;
    } else {
        record_graphics_uav_writes();
        record_pool_desc_scan(false, is_indirect ? "ExecuteIndirect(Mesh)" : "DispatchMesh");
    }

    HeldMsDraw held{};
    binder_->snapshot_graphics_registers([&](uint64_t a) { return cached_span(rv_span_, a, 4).device_address; },
                                         held.rec.res_base, held.rec.smp_base, held.rec.args, held.table_blocks,
                                         held.rec.table_heap_off);
    held.groups[0] = gx;
    held.groups[1] = gy;
    held.groups[2] = gz;
    held.ind_buf = ind_buf;
    held.ind_off = ind_off;
    held.ind_stride = ind_stride;
    pending_ms_run_.push_back(held);
    return true;
}

void Translator::flush_pending_multi_mesh() {
    if (pending_ms_run_.empty() || flushing_ms_run_)
        return;
    struct FlushGuard {
        bool& flag;
        ~FlushGuard() { flag = false; }
    } guard{flushing_ms_run_};
    flushing_ms_run_ = true;

    const uint32_t run_k = uint32_t(pending_ms_run_.size());
    const bool is_indirect = pending_ms_indirect_;
    void* const run_pso = pending_ms_pso_;
    const VkPipeline generic_pipe = pending_ms_generic_pipe_;

    VkPipeline batched_pipe = VK_NULL_HANDLE;
    if (run_k >= 2u) {
        const uint32_t need_chunks = is_indirect ? 1u : 2u;
        if (ctx_.root_tables().free_chunks() >= need_chunks)
            batched_pipe = ensure_batched_mesh_pipeline(run_pso);
    }

    if (!heaps_bound_)
        bind_descriptor_heaps();
    // Mesh holdback bypasses bind_arguments(false). Refresh before the folded draw, or before
    // each physical draw if we replay the run individually.
    const bool refresh = ctx_.config().diag.refresh_draw_arguments() || ctx_.config().diag.late_draw_reset;
    if (refresh)
        bind_flags_ |= kBindNoInitial;
    if (bind_flags_ & kBindNoInitial)
        last_pushed_heap_words_valid_ = false;

    uint32_t sampler_heap_words_idx = 0u;
    acquire_native_heap_words();
    if (batched_pipe != VK_NULL_HANDLE) {
        if (binder_->resource_heap().game_va != 0 && native_heap_words_idx_ == 0u) {
            batched_pipe = VK_NULL_HANDLE;
        } else {
            sampler_heap_words_idx = acquire_native_sampler_heap_words();
            if (binder_->sampler_heap().game_va != 0 && sampler_heap_words_idx == 0u)
                batched_pipe = VK_NULL_HANDLE;
        }
    }

    const bool zero_span_supported = ctx_.native_buffer_caps().supports_zero_span();
    if (batched_pipe != VK_NULL_HANDLE) {
        batch_ms_records_.clear();
        batch_ms_records_.reserve(run_k);
        for (uint32_t i = 0; i < run_k; ++i) {
            auto& rec = batch_ms_records_.emplace_back(pending_ms_run_[i].rec);
            rec.sampler_heap_idx = sampler_heap_words_idx;
        }
        const uint64_t records_bda =
            place_root_table(reinterpret_cast<const uint8_t*>(batch_ms_records_.data()),
                             uint32_t(batch_ms_records_.size() * sizeof(batched_ms::DrawRecord)));

        VkBuffer ind_buf = pending_ms_ind_buf_;
        uint64_t ind_off = pending_ms_ind_base_off_;
        uint32_t ind_stride = pending_ms_stride_locked_ ? pending_ms_ind_stride_ : 12u;
        if (!is_indirect) {
            batch_ms_cmds_.clear();
            batch_ms_cmds_.reserve(run_k);
            for (uint32_t i = 0; i < run_k; ++i) {
                const HeldMsDraw& h = pending_ms_run_[i];
                batch_ms_cmds_.push_back({h.groups[0], h.groups[1], h.groups[2]});
            }
            const uint64_t cmds_bda =
                place_root_table(reinterpret_cast<const uint8_t*>(batch_ms_cmds_.data()),
                                 uint32_t(batch_ms_cmds_.size() * sizeof(VkDrawMeshTasksIndirectCommandEXT)));
            ind_buf = ctx_.root_tables().buffer();
            ind_off = cmds_bda - ctx_.root_tables().gpu(0);
            ind_stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
        }

        bind_guest_pipeline(false, batched_pipe);

        const bool full = (bind_flags_ & kBindNoInitial) != 0;
        bool merged_native_push = false;
        if (full) {
            alignas(8) uint8_t push_buf[kPushDataBytes]{};
            const uint64_t range_word = ctx_.safe_page().word_address();
            const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
            std::memcpy(push_buf + 0, &batch_ms_records_[0].res_base, 8);
            std::memcpy(push_buf + 8, &batch_ms_records_[0].smp_base, 8);
            std::memcpy(push_buf + kTableBlocksPushOffset, &records_bda, 8);
            std::memcpy(push_buf + 120, &range_word, 8);
            if (zero_span_supported) {
                std::memcpy(push_buf + kZeroSpanPushOffset, &zero_span_addr, 8);
                std::memcpy(push_buf + kQuadSampleMaskPushOffset, &st_.sample_mask, 8);
            }
            const uint32_t max_pd = ctx_.native_buffer_caps().max_push_data_size;
            const uint32_t push_len =
                zero_span_supported ? kPushDataBytes : (max_pd ? std::min<uint32_t>(128u, max_pd) : 128u);
            if (push_len == kPushDataBytes && merge_native_push()) {
                push_native_full(push_buf, push_len);
                merged_native_push = true;
            } else {
                push_data(0, push_buf, push_len);
            }
            const uint32_t save_len = std::min<uint32_t>(push_len, sizeof known_push_);
            std::memcpy(known_push_, push_buf, save_len);
            known_push_bytes_ = save_len;
            if (zero_span_supported) {
                last_pushed_zero_span_addr_ = zero_span_addr;
                last_pushed_quad_sample_mask_ = st_.sample_mask;
                last_pushed_quad_sample_mask_valid_ = true;
            }
            bind_flags_ &= ~kBindNoInitial;
        } else {
            push_compute_span({&records_bda, kTableBlocksPushOffset, uint32_t(sizeof(records_bda))}, false);
            if (zero_span_supported) {
                const uint64_t zero_span_addr = ctx_.safe_page().zero_span_address();
                if (zero_span_addr && zero_span_addr != last_pushed_zero_span_addr_) {
                    push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof zero_span_addr);
                    last_pushed_zero_span_addr_ = zero_span_addr;
                }
            }
        }
        if (full && !merged_native_push)
            last_pushed_heap_words_valid_ = false;
        if (!merged_native_push)
            push_native_heap_words();
        binder_->invalidate_pushed();

        record_cmd(mesh_indirect_fn_, ind_buf, ind_off, run_k, ind_stride);
        ++ms_runs_folded_;
        ms_draws_folded_ += run_k;
    } else {
        if (run_k == 1u)
            ++ms_singletons_;
        bind_guest_pipeline(false, generic_pipe);
        for (uint32_t i = 0; i < run_k; ++i) {
            const HeldMsDraw& h = pending_ms_run_[i];
            const bool full = refresh || (bind_flags_ & kBindNoInitial) != 0;
            bool merged_native_push = false;
            alignas(8) uint8_t push_buf[kPushDataBytes]{};
            std::memcpy(push_buf + 0, &h.rec.res_base, 8);
            std::memcpy(push_buf + 8, &h.rec.smp_base, 8);
            std::memcpy(push_buf + 16, h.rec.args, sizeof h.rec.args);
            std::memcpy(push_buf + kTableBlocksPushOffset, h.table_blocks, sizeof h.table_blocks);
            if (full) {
                const uint64_t range_word = ctx_.safe_page().word_address();
                const uint64_t zero_span_addr = zero_span_supported ? ctx_.safe_page().zero_span_address() : 0;
                std::memcpy(push_buf + 120, &range_word, 8);
                if (zero_span_supported) {
                    std::memcpy(push_buf + kZeroSpanPushOffset, &zero_span_addr, 8);
                    std::memcpy(push_buf + kQuadSampleMaskPushOffset, &st_.sample_mask, 8);
                }
                const uint32_t max_pd = ctx_.native_buffer_caps().max_push_data_size;
                const uint32_t push_len =
                    zero_span_supported ? kPushDataBytes : (max_pd ? std::min<uint32_t>(128u, max_pd) : 128u);
                if (push_len == kPushDataBytes && merge_native_push()) {
                    push_native_full(push_buf, push_len);
                    merged_native_push = true;
                } else {
                    push_data(0, push_buf, push_len);
                }
                const uint32_t save_len = std::min<uint32_t>(push_len, sizeof known_push_);
                std::memcpy(known_push_, push_buf, save_len);
                known_push_bytes_ = save_len;
                if (zero_span_supported) {
                    last_pushed_zero_span_addr_ = zero_span_addr;
                    last_pushed_quad_sample_mask_ = st_.sample_mask;
                    last_pushed_quad_sample_mask_valid_ = true;
                }
                bind_flags_ &= ~kBindNoInitial;
            } else {
                push_compute_span({push_buf, 0, kParameterBlockBytes}, false);
                push_compute_span(
                    {push_buf + kTableBlocksPushOffset, kTableBlocksPushOffset, uint32_t(sizeof h.table_blocks)},
                    false);
                if (zero_span_supported) {
                    const uint64_t zero_span_addr = ctx_.safe_page().zero_span_address();
                    if (zero_span_addr && zero_span_addr != last_pushed_zero_span_addr_) {
                        push_data(kZeroSpanPushOffset, &zero_span_addr, sizeof zero_span_addr);
                        last_pushed_zero_span_addr_ = zero_span_addr;
                    }
                    if (!last_pushed_quad_sample_mask_valid_ || st_.sample_mask != last_pushed_quad_sample_mask_) {
                        push_data(kQuadSampleMaskPushOffset, &st_.sample_mask, sizeof st_.sample_mask);
                        last_pushed_quad_sample_mask_ = st_.sample_mask;
                        last_pushed_quad_sample_mask_valid_ = true;
                    }
                }
            }
            if (full && !merged_native_push)
                last_pushed_heap_words_valid_ = false;
            if (!merged_native_push)
                push_native_heap_words();
            if (is_indirect)
                record_cmd(mesh_indirect_fn_, h.ind_buf, h.ind_off, 1u, h.ind_stride);
            else
                record_cmd(mesh_direct_fn_, h.groups[0], h.groups[1], h.groups[2]);
        }
        binder_->invalidate_pushed();
    }

    pending_ms_run_.clear();
    pending_ms_pso_ = nullptr;
    pending_ms_generic_pipe_ = VK_NULL_HANDLE;
    pending_ms_indirect_ = false;
    pending_ms_ind_buf_ = VK_NULL_HANDLE;
    pending_ms_ind_base_off_ = 0;
    pending_ms_ind_stride_ = 0;
    pending_ms_stride_locked_ = false;
}

} // namespace host::gfx::xlat_detail
