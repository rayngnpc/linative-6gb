#include "diag/diag.h"
#include "gfx/vk_census.h"
#include "gfx/vk_translate_internal.h"

namespace host::gfx {

namespace xlat_detail {

std::atomic<uint64_t> g_indirect_span_reuses{0};
std::atomic<uint64_t> g_indirect_span_resolves{0};
bool g_indirect_span_reuse_enabled = true;
std::atomic<uint64_t> g_prov_cs_all_addrs_dispatches{0};
std::atomic<uint64_t> g_prov_cs_global_store_admitted{0};
std::atomic<uint64_t> g_prov_cs_global_store_rejected{0};
std::atomic<uint64_t> g_prov_cs_global_store_uav_deferred{0};

static thread_local uint64_t tl_last_sample_mask = ~0ull;
static thread_local bool tl_last_sample_mask_overridden = false;

void Translator::rehash() {
    const size_t old_cap = seen_cap_;
    const size_t new_cap = old_cap * 2;
    std::vector<HostObject*> next(new_cap, nullptr);
    std::vector<uint64_t> next_gen(new_cap, 0);
    for (size_t idx = 0; idx < old_cap; ++idx) {
        HostObject* o = seen_data_[idx];
        if (!o)
            continue;
        const uint64_t gen = seen_direct_gen_data_[idx];
        size_t h = (reinterpret_cast<uintptr_t>(o) >> 4) * 0x9E3779B97F4A7C15ull >> 40;
        for (size_t i = 0;; ++i) {
            const size_t pos = (h + i) & (new_cap - 1);
            if (!next[pos]) {
                next[pos] = o;
                next_gen[pos] = gen;
                break;
            }
        }
    }
    seen_heap_.swap(next);
    seen_direct_gen_heap_.swap(next_gen);
    seen_data_ = seen_heap_.data();
    seen_direct_gen_data_ = seen_direct_gen_heap_.data();
    seen_cap_ = new_cap;
}

void Translator::use_image(Image* img, bool volatile_uav_ref, bool is_write) {
    auto note_written = [&]() noexcept {
        if (!is_write)
            return;
        auto& wi = rec_->written_images;
        if (wi.empty() || (wi.back() != img && std::find(wi.begin(), wi.end(), img) == wi.end()))
            wi.push_back(img);
    };
    // Single hash lookup for both recording-wide retain/first_use and O(1) per-segment direct_images dedup.
    const size_t cap = seen_cap_;
    const size_t h = (reinterpret_cast<uintptr_t>(img) >> 4) * 0x9E3779B97F4A7C15ull >> 40;
    for (size_t i = 0; i < cap; ++i) {
        const size_t pos = (h + i) & (cap - 1);
        HostObject*& slot = seen_data_[pos];
        if (slot == img) {
            if (!volatile_uav_ref && seen_direct_gen_data_[pos] != uav_seg_gen_) {
                seen_direct_gen_data_[pos] = uav_seg_gen_;
                rec_->segments[seg_idx_].direct_images.push_back(img);
                seg_uses_images_ = true;
            }
            note_written();
            return;
        }
        if (!slot) {
            slot = img;
            seen_direct_gen_data_[pos] = volatile_uav_ref ? 0ull : uav_seg_gen_;
            img->retain();
            rec_->retained.push_back(img);
            rec_->first_use.push_back(img);
            note_written();
            if (__builtin_expect(placed_census_enabled(), 0))
                ctx_.placed_census().on_recording_ref_delta(img->image_id, +1);
            if (!volatile_uav_ref) {
                rec_->segments[seg_idx_].direct_images.push_back(img);
                seg_uses_images_ = true;
            }
            if (++seen_count_ * 2 > cap)
                rehash();
            return;
        }
    }
}

bool Translator::can_hoist_query_reset(VkQueryPool pool, uint32_t index) const noexcept {
    if (seg_touched_queries_overflow_)
        return false;
    for (const QuerySpan& s : seg_touched_queries_) {
        if (s.pool == pool && index >= s.first && index < s.first + s.count)
            return false;
    }
    return true;
}

void Translator::mark_query_range_touched(VkQueryPool pool, uint32_t first, uint32_t count) {
    if (!count || seg_touched_queries_overflow_)
        return;
    if (!seg_touched_queries_.empty()) {
        auto& last = seg_touched_queries_.back();
        if (last.pool == pool && last.first + last.count == first) {
            last.count += count;
            return;
        }
    }
    if (seg_touched_queries_.size() >= kMaxTrackedQuerySpans) {
        seg_touched_queries_overflow_ = true;
        return;
    }
    seg_touched_queries_.push_back({pool, first, count});
}

void Translator::queue_seg_query_reset(VkQueryPool pool, uint32_t index) {
    auto& resets = rec_->segments[seg_idx_].query_resets;
    if (!resets.empty()) {
        auto& last = resets.back();
        if (last.pool == pool && last.first + last.count == index) {
            ++last.count;
            return;
        }
    }
    resets.push_back({pool, index, 1u});
}

void Translator::flush_deferred_queries_in_rendering() {
    if (__builtin_expect(open_queries_[0].empty(), 1))
        return;
    for (auto& q : open_queries_[0]) {
        if (q.vk_active && q.deferred_begin) {
            record_cmd(vkCmdBeginQuery, q.pool, q.index, q.flags);
            q.deferred_begin = false;
            q.began_in_rendering = true;
        }
    }
}

void Translator::end_in_rendering_vk_queries(const char* reason) {
    for (uint32_t s = 0; s < 2; ++s) {
        const char* qtype = (s == 1u) ? "pipeline_stats" : "occlusion";
        for (auto& q : open_queries_[s]) {
            if (q.vk_active && q.began_in_rendering) {
                if (reason)
                    DIAG(gpu_query_truncated, "reason=%s type=%s index=%u", reason, qtype, q.index);
                record_cmd(vkCmdEndQuery, q.pool, q.index);
                q.vk_active = false;
                q.began_in_rendering = false;
            }
        }
    }
}

void Translator::end_active_vk_queries(const char* reason, bool allow_open_cb) {
    for (uint32_t s = 0; s < 2; ++s) {
        const char* qtype = (s == 1u) ? "pipeline_stats" : "occlusion";
        for (auto& q : open_queries_[s]) {
            if (q.vk_active) {
                if (reason)
                    DIAG(gpu_query_truncated, "reason=%s type=%s index=%u", reason, qtype, q.index);
                if (q.deferred_begin) {
                    if (!allow_open_cb) {
                        q.deferred_begin = false;
                        q.vk_active = false;
                        continue;
                    }
                    if (!cb_open_)
                        ensure_cb_open();
                    record_cmd(vkCmdBeginQuery, q.pool, q.index, q.flags);
                    q.deferred_begin = false;
                }
                if (cb_open_)
                    record_cmd(vkCmdEndQuery, q.pool, q.index);
                q.vk_active = false;
                q.began_in_rendering = false;
            }
        }
    }
}

void Translator::reset_for_begin() {
    rec_ = nullptr;
    acquire_rec_fn_ = nullptr;
    acquire_rec_ctx_ = nullptr;
    cmd_ = VK_NULL_HANDLE;
    stats_ = {};
    active_ = false;
    rec_started_ = false;
    cb_open_ = false;
    any_commands_ = false;
    compute_list_ = false;
    compute_family_ = false;
    force_compute_family_ = false;
    finishing_elidable_tail_ = false;
    has_rt_or_dlss_ops_ = false;
    seg_uses_rt_ = false;
    seg_uses_images_ = false;
    seg_uses_buffers_ = false;
    active_compute_rt_ = false;
    active_gfx_rt_ = false;
    active_compute_images_ = false;
    active_gfx_images_ = false;
    active_has_shader_ = false;
    initial_pass_id_ = UINT32_MAX;
    copy_back_count_ = 0;
    dlss_written_imgs_.clear();
    pending_card_writes_.clear();
    pending_video_card_writes_.clear();
    st_.reset();

    if (seen_count_ > 0) {
        std::memset(inline_seen_, 0, sizeof(inline_seen_));
        seen_heap_.clear();
        seen_direct_gen_heap_.clear();
        seen_data_ = inline_seen_;
        seen_direct_gen_data_ = inline_seen_direct_gen_;
        seen_cap_ = 32;
        seen_count_ = 0;
    }

    uav_cache_heap_.clear();
    uav_cache_data_ = uav_cache_inline_;
    uav_cache_cap_ = kUavCacheInlineCap;
    uav_cache_used_ = 0;
    uav_seg_gen_ = 1;
    uav_cache_inited_ = false;

    host_writes_ = false;
    seg_idx_ = 0;
    alias_order_seq_ = 0;
    seg_has_work_ = false;
    split_before_next_work_ = false;
    seg_cb_content_ = 0;

    pending_twin_count_ = 0;
    twin_layout_ = nullptr;
    twin_layout_slots_ = {};
    twin_layout_unbounded_ = false;

    gfx_uav_pso_ = reinterpret_cast<const void*>(1);
    gfx_uav_prog_layout_ = reinterpret_cast<const RootLayout*>(1);
    gfx_uav_bound_layout_ = reinterpret_cast<const RootLayout*>(1);
    gfx_uav_slots_ = {};
    gfx_uav_param_mask_ = 0;
    gfx_uav_scanned_seg_gen_ = 0;
    gfx_uav_scanned_heap_va_ = 0;
    gfx_uav_scanned_heap_bytes_ = 0;
    gfx_uav_unknown_ = false;
    gfx_uav_dirty_ = true;

    cmp_uav_prog_layout_ = reinterpret_cast<const RootLayout*>(1);
    cmp_uav_bound_layout_ = reinterpret_cast<const RootLayout*>(1);
    cmp_uav_layout_unbounded_ = false;
    cmp_layout_compat_pso_ = reinterpret_cast<const void*>(1);
    cmp_layout_compat_own_ = reinterpret_cast<const RootLayout*>(1);
    cmp_layout_compat_bound_ = reinterpret_cast<const RootLayout*>(1);
    cmp_layout_compat_ok_ = false;

    census_ = {};
    pb_.reset();
    unbarriered_prods_ = 0;
    deferred_indirect_ranges_.count = 0;
    deferred_indirect_prods_ = 0;
    std::memset(owed_prods_, 0, sizeof(owed_prods_));
    seg_entry_owed_ = 0;
    seg_entry_emitted_ = false;
    conservative_barriers_ = false;
    sentinel_on_ = false;
    sentinel_writers_.clear();
    uav_barrier_elision_ = false;
    tight_indirect_barriers_ = false;
    work_since_barrier_ = false;
    clear_indirect_reads();
    dispatches_since_dependency_ = 0;
    last_work_ = 0;
    reset_pb_uav_meta();
    clear_deferred_cs();
    clear_unbarriered_cs();
    lowered_descriptor_witnesses_.clear();
    cur_dispatch_acc_.reset();
    cur_dispatch_acc_valid_ = false;
    tel_narrow_ = tel_full_ = tel_coalesced_ = tel_uav_narrow_ = tel_state_narrow_ = tel_prod_narrow_ =
        tel_seg_entry_narrow_ = tel_seg_entry_skipped_ = tel_clears_fused_ = tel_indirect_narrow_ =
            tel_alias_handoff_undef_ = tel_dont_care_loads_ = 0;

    pending_handoff_images_.clear();
    seen_shared_pool_imgs_.clear();
    discarded_att_count_ = 0;

    inv_written_ranges_.clear();
    inv_seg_meta_ = {};
    inv_depth_to_compute_ok_ = inv_depth_to_gfx_ok_ = inv_depth_to_dsv_ok_ = inv_storage_to_indirect_ok_ =
        inv_storage_to_compute_ok_ = inv_storage_to_gfx_ok_ = false;

    vb_span_ = {};
    ib_span_ = {};
    rv_span_ = {};
    ind_span_ = {};
    cnt_span_ = {};
    for (auto& bs : barrier_span_)
        bs = {};
    barrier_span_next_ = 0;
    detailed_fault_ = false;
    checking_mode_ = false;
    mem_watch_active_ = false;
    cached_span_diag_ = false;
    nvperf_ranges_ = false;
    seg_seen_dev_vas_.clear();

    active_queries_ = 0;
    open_queries_[0].clear();
    open_queries_[1].clear();
    seg_touched_queries_.clear();
    seg_touched_queries_overflow_ = false;
    statistics_queries_ = 0;
    pending_ind_draw_ = {};
    pending_ms_run_.clear();
    pending_ms_pso_ = nullptr;
    pending_ms_generic_pipe_ = VK_NULL_HANDLE;
    pending_ms_indirect_ = false;
    pending_ms_ind_buf_ = VK_NULL_HANDLE;
    pending_ms_ind_base_off_ = 0;
    pending_ms_ind_stride_ = 0;
    pending_ms_stride_locked_ = false;
    flushing_ms_run_ = false;
    ms_runs_folded_ = 0;
    ms_draws_folded_ = 0;
    ms_singletons_ = 0;
    ms_indirect_noncontig_ = 0;

    pending_cs_run_.clear();
    deferred_family_runs_.clear();
    deferred_nonfamily_dispatches_.clear();
    deferred_nonfamily_uav_unknown_ = false;
    pending_cs_pso_ = nullptr;
    pending_cs_last_pso_ = nullptr;
    pending_cs_generic_pipe_ = VK_NULL_HANDLE;
    pending_cs_family_id_ = 0;
    pending_cs_batched_flags_ = 0;
    pending_cs_console_group_x_ = 1;
    pending_cs_native_abi_ = false;
    pending_cs_indirect_ = false;
    last_ind_only_owed_prods_ = 0;
    last_ind_only_seg_entry_ = false;
    pending_cs_ind_arg_prods_ = 0;
    pending_cs_ind_arg_seg_entry_ = false;
    pending_cs_first_shape_ = {};
    pending_cs_binder_mutated_ = false;
    pending_cs_total_wg_ = 0;
    pending_cs_wave_groups_ = 1;
    pending_cs_uav_unknown_ = false;
    pending_cs_tables_dirty_ = false;
    pending_cs_uav_slots_ = nullptr;
    cs_runs_instanced_ = 0;
    cs_dispatches_folded_ = 0;
    std::memset(cs_rejects_, 0, sizeof(cs_rejects_));
    cs_inst_env_blocked_ = false;

    indirect_span_reuses_ = 0;
    indirect_span_resolves_ = 0;
    prov_cs_all_addrs_dispatches_ = 0;
    prov_cs_global_store_admitted_ = 0;
    prov_cs_global_store_rejected_ = 0;
    prov_cs_global_store_uav_deferred_ = 0;
    last_twin_diag_pso_ = nullptr;
    last_twin_diag_img_ = nullptr;

    diag_op_idx_ = 0;
    trace_run_ = false;
    trace_stale_ = true;
    trace_last_ = nullptr;
    trace_pso_ = reinterpret_cast<const void*>(1);
    trace_pso_entry_ = nullptr;
    trace_pso_rl_[0] = trace_pso_rl_[1] = nullptr;
    trace_prog_rl_[0] = trace_prog_rl_[1] = nullptr;
    trace_pso_native_rq_ = 0;
    layout_extents_count_ = 0;
    layout_extents_next_ = 0;
    cached_res_heap_end_ = 0;
    trace_views_cache_[0] = trace_views_cache_[1] = {};
    trace_tables_cache_[0] = trace_tables_cache_[1] = {};
    trace_tables_prog_rl_[0] = trace_tables_prog_rl_[1] = nullptr;
    trace_views_table_form_ = false;
    crumbs_ = false;
    trace_ops_ = false;
    list_crumbs_ = false;
    list_pipeline_summary_ = false;
    list_last_pso_ = nullptr;
    crumb_zero_owed_ = false;
    crumb_zero_in_cb_ = false;
    run_last_ = 0;
    crumb_written_ = 0;
    crumb_markers_ = 0;

    rendering_ = false;
    alias_targets_ = 0;
    alias_seen_ = 0;
    stored_count_ = 0;
    stored_overflow_ = false;
    stored_had_color_ = false;
    stored_had_depth_ = false;
    stored_had_transfer_clear_ = false;
    active_rtv_count_ = 0;
    active_dsv_ = nullptr;
    active_dsv_flags_ = 0;
    active_ext_ = {};
    active_layers_ = 0;
    pending_clear_count_ = 0;
    ts_reset_end_ = 0;
    written_marker_count_ = 0;
    written_marker_overflow_ = false;
    marker_written_ = false;
    copy_ran_since_barrier_ = false;
    forget_copies();
    same_cl_write_ranges_.reset();

    if (pgo_memo_dirty_sets_ != 0) {
        uint16_t m = pgo_memo_dirty_sets_;
        while (m) {
            const uint32_t s = uint32_t(__builtin_ctz(m));
            m &= uint16_t(m - 1u);
            for (PgoMemo& e : pgo_memo_[s])
                e.repeat = PgoRepeat::None;
            pgo_memo_next_[s] = 0;
        }
        pgo_memo_dirty_sets_ = 0;
    }
    std::memset(pgo_repeats_, 0, sizeof(pgo_repeats_));
    pgo_repeated_pso_ = nullptr;
    pgo_last_ = nullptr;
    pgo_last_cgen_ = 0;

    pgo_force_generic_this_close_ = false;
    verified_ind_page_ = UINT64_MAX;
    if (ctx_.gpu_memory().frame_arena_device_range(cached_fa_dev_lo_, cached_fa_dev_hi_)) {
        if (!ctx_.gpu_memory().frame_arena_guest_range(cached_fa_guest_lo_, cached_fa_guest_hi_))
            cached_fa_guest_lo_ = cached_fa_guest_hi_ = 0;
        uint64_t s_dev_lo = 0, s_dev_hi = 0;
        if (!ctx_.gpu_memory().frame_arena_suffix_ranges(cached_fa_suffix_lo_, cached_fa_suffix_hi_, s_dev_lo,
                                                         s_dev_hi))
            cached_fa_suffix_lo_ = cached_fa_suffix_hi_ = 0;
    } else {
        cached_fa_dev_lo_ = cached_fa_dev_hi_ = 0;
        cached_fa_guest_lo_ = cached_fa_guest_hi_ = 0;
        cached_fa_suffix_lo_ = cached_fa_suffix_hi_ = 0;
    }

    info_pso_ = reinterpret_cast<const void*>(1);
    info_ = {};
    compute_pso_ = reinterpret_cast<const void*>(1);
    compute_info_ = {};
    compute_prog_hash_ = 0;
    compute_own_layout_ = nullptr;
    compute_used_slots_ = nullptr;
    compute_all_addrs_from_desc_ = false;
    compute_is_lowering_ = false;
    compute_batch_static_ok_ = false;
    compute_batch_override_reject_ = false;
    compute_batch_skip_scan_ = false;
    compute_key_checked_ = ~0ull;
    topology_checked_ = ~0u;
    topology_ = {};
    key_checked_ = ~0ull;
    bound_graphics_ = VK_NULL_HANDLE;
    witness_cleanup_installed_ = false;
    last_op_compute_ = false;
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
    valid_vbs_ = 0;
    standin_offset_ = ~0ull;
    heaps_bound_ = false;
    bind_flags_ = kBindNoInitial;
    known_push_bytes_ = 0;
    bound_compute_ = VK_NULL_HANDLE;
    std::memset(dispatch_block_, 0, sizeof(dispatch_block_));
    cur_sig_[0] = cur_sig_[1] = nullptr;
    table_chunks_.clear();
    table_used_ = RootTableArena::kChunkBytes;
    split_open_ = false; // perf-frametime: split geometry state is per recording
    split_seg_ = UINT32_MAX;
    split_stretches_ = 0;
    split_last_disp_key_ = 0;
    split_cut_pending_ = false;
    split_cull_seg_ = UINT32_MAX;
    split_cull_dirty_ = false;
    split_uav_pso_ = nullptr;
    split_gfx_root_uav_ = false;
    zc_retire();
    zc_ = {};
    // positions are this list's own (the recorder lives as long as its command list, which the game reuses): seeding
    // the dispatch-history signature with it keeps another list with the same dispatches from arming a prologue
    zc_sig_ = (uint64_t(reinterpret_cast<uintptr_t>(this)) * 0x9e3779b97f4a7c15ull) | 1u;
    zc_last_disp_sig_ = zc_run_key_ = zc_pending_sig_ = 0;
    zc_pending_ = zc_img_written_ = false;
    zc_first_op_ = true;
    zc_fd_key_ = 0;
    zc_fd_fire_ = false;
    zc_keys_.clear();
    zc_sf_pso_ = nullptr;
    split_pre_ = VK_NULL_HANDLE;
    split_groups_.clear();
    binder_ = nullptr;
    last_pushed_zero_span_addr_ = 0;
    last_pushed_heap_words_valid_ = false;
    native_heap_words_idx_ = UINT32_MAX;
    native_sampler_heap_words_idx_ = UINT32_MAX;
    last_pushed_quad_sample_mask_ = 0;
    last_pushed_quad_sample_mask_valid_ = false;
    applied_shading_rate_ = ~0u;
    cur_ind_ = nullptr;
    cur_pre_ind_ = nullptr;

    profiling_ = false;
    profile_lists_ = false;
    profile_list_only_ = false;
    profile_barriers_ = false;
    profile_shader_runs_ = false;
    shader_run_selected_ = false;
    shader_run_query_ = UINT32_MAX;
    shader_run_dispatches_ = 0;
    profile_list_q_ = UINT32_MAX;
    cur_pass_id_ = 0xFFFF;
    mb_off_ = false; // gate 73
    profile_frame_ = UINT64_MAX;
    capturing_ = false;
    capture_frame_ = UINT64_MAX;
    cap_draw_count_ = 0;
    cap_extra_ps_count_ = 0;
    watch_this_draw_ = false;
    last_pipe_mode_ = CapturePipeMode::Generic;
    cap_pass_pipe_mode_ = CapturePipeMode::Generic;
    cap_pass_override_active_ = false;
    cap_pass_override_fallbacks_ = 0;
    streamed_local_writes_.clear();
}

void Translator::begin_recording(Recording* rec, bool compute_list, uint32_t initial_pass_id,
                                 DirectRecorder::AcquireRecordingFn acquire_fn, void* acquire_ctx,
                                 bool force_compute_family) {
    if (active_)
        abort_recording();
    reset_for_begin();
    rec_ = rec;
    if (rec) { // gate 79: this recording's P3 tracking starts here
        rec->p3_dsv_clears.clear();
        rec->p3_rt_images.clear();
        rec->p3_ds_written.clear();
    }
    compute_list_ = compute_list;
    force_compute_family_ = force_compute_family;
    compute_family_ = force_compute_family ? true : (compute_list && ctx_.dedicated_compute());
    pgo_force_generic_this_close_ = pgo_force_generic_active();
    pgo_enabled_this_close_ =
        ctx_.pgo_user_data_const_enabled() && pgo_specialize_enabled() && !pgo_force_generic_this_close_;
    initial_pass_id_ = initial_pass_id;
    cur_pass_id_ = (initial_pass_id <= 0xFFFEu) ? uint16_t(initial_pass_id) : uint16_t(0xFFFFu);
    acquire_rec_fn_ = acquire_fn;
    acquire_rec_ctx_ = acquire_ctx;
    active_ = true;
}

void Translator::abort_recording() {
    if (!active_)
        return;
    pending_cs_run_.clear();
    deferred_family_runs_.clear();
    deferred_nonfamily_dispatches_.clear();
    deferred_nonfamily_uav_unknown_ = false;
    pending_cs_indirect_ = false;
    pending_ind_draw_ = {};
    pending_ms_run_.clear();
    pending_ms_pso_ = nullptr;
    pending_ms_generic_pipe_ = VK_NULL_HANDLE;
    pending_ms_indirect_ = false;
    pending_ms_ind_buf_ = VK_NULL_HANDLE;
    pending_ms_ind_base_off_ = 0;
    pending_ms_ind_stride_ = 0;
    pending_ms_stride_locked_ = false;
    flushing_ms_run_ = false;
    last_ind_only_owed_prods_ = 0;
    last_ind_only_seg_entry_ = false;
    pending_cs_ind_arg_prods_ = 0;
    pending_cs_ind_arg_seg_entry_ = false;
    lowered_descriptor_witnesses_.clear();
    if (cb_open_ && cmd_ != VK_NULL_HANDLE) {
        if (rendering_) {
            end_in_rendering_vk_queries(nullptr);
            record_cmd(vkCmdEndRendering);
            rendering_ = false;
        }
        end_active_vk_queries(nullptr, /*allow_open_cb=*/false);
        // An aborted recording is never submitted. Balance the debug labels before recycling its buffers.
        close_segment_command_buffers();
    }
    if (!table_chunks_.empty()) {
        for (uint32_t c : table_chunks_)
            ctx_.root_tables().give_back(c);
        table_chunks_.clear();
    }
    release_pool_leases();
    if (rec_ && rec_->has_witnesses)
        ctx_.descriptor_heaps().clear_recording_witnesses(rec_);
    if (rec_started_ && rec_) {
        ctx_.release_recording_pools(*rec_);
        ctx_.reset_recording(rec_);
    }
    witness_cleanup_installed_ = false;
    copy_back_count_ = 0;
    any_commands_ = false;
    active_ = false;
    rec_started_ = false;
    rec_ = nullptr;
}

void Translator::ensure_recording_started() {
    if (__builtin_expect(rec_started_, 1))
        return;
    if (!rec_ && acquire_rec_fn_)
        rec_ = acquire_rec_fn_(acquire_rec_ctx_);
    if (!rec_)
        stop_close("DirectRecorder: could not acquire a Recording");
    static std::atomic<uint32_t> g_next_rec_id{1};
    thread_local uint32_t tl_rec_id_cur = 0;
    thread_local uint32_t tl_rec_id_end = 0;
    detailed_fault_ = ctx_.detailed_fault_tracing();
    checking_mode_ = ctx_.checking_mode();
    mem_watch_active_ = ctx_.gpu_memory().has_mem_watch();
    cached_span_diag_ = checking_mode_ || mem_watch_active_ || detailed_fault_;
    nvperf_ranges_ = ctx_.nvperf().ranges();
    if (__builtin_expect(tl_rec_id_cur == tl_rec_id_end, 0)) {
        constexpr uint32_t kRecIdBatch = 64u;
        tl_rec_id_cur = g_next_rec_id.fetch_add(kRecIdBatch, std::memory_order_relaxed);
        tl_rec_id_end = tl_rec_id_cur + kRecIdBatch;
    }
    uint32_t rid = tl_rec_id_cur++;
    if (__builtin_expect(rid == 0u, 0)) {
        if (tl_rec_id_cur == tl_rec_id_end) {
            constexpr uint32_t kRecIdBatch = 64u;
            tl_rec_id_cur = g_next_rec_id.fetch_add(kRecIdBatch, std::memory_order_relaxed);
            tl_rec_id_end = tl_rec_id_cur + kRecIdBatch;
        }
        rid = tl_rec_id_cur++;
    }
    rec_->diag_rec_id = rid;
    rec_->tracks_written_images = true;
    compute_family_ = force_compute_family_ ? true : (compute_list_ && ctx_.dedicated_compute());
    rec_->compute_family = compute_family_;
    if (initial_pass_id_ != UINT32_MAX)
        rec_->initial_render_pass_id = initial_pass_id_;
    const VkDeviceContext::BreadcrumbMode crumb_mode = ctx_.breadcrumb_mode();
    rec_->breadcrumb_slot =
        crumb_mode == VkDeviceContext::BreadcrumbMode::Off ? UINT32_MAX : ctx_.take_breadcrumb_slot(rec_->diag_rec_id);
    trace_ops_ = crumb_mode == VkDeviceContext::BreadcrumbMode::Full;
    crumbs_ = trace_ops_ && rec_->breadcrumb_slot != UINT32_MAX;
    list_crumbs_ = crumb_mode == VkDeviceContext::BreadcrumbMode::List && rec_->breadcrumb_slot != UINT32_MAX;
    list_pipeline_summary_ = crumb_mode == VkDeviceContext::BreadcrumbMode::List;
    supports_native_rt_ = ctx_.supports_native_rt();
    pgo_force_generic_this_close_ = pgo_force_generic_active();
    pgo_enabled_this_close_ =
        ctx_.pgo_user_data_const_enabled() && pgo_specialize_enabled() && !pgo_force_generic_this_close_;
    rec_->closed_frame = ctx_.frame_number();
    ++rec_->close_generation;
    rec_->closed_exec_count = 0;

    const bool full_armed = ctx_.frame_profile_armed(profile_frame_);
    profile_lists_ = full_armed || ctx_.frame_profile_list_close_armed(profile_frame_);
    profiling_ = full_armed && (!ctx_.frame_profile_lists_only() || ctx_.frame_profile_detail(profile_frame_));
    profile_barriers_ = full_armed && ctx_.frame_profile_barriers();
    profile_shader_runs_ = full_armed && ctx_.frame_profile_shader_runs();
    profile_list_only_ = profile_lists_ && !profiling_ && !profile_barriers_ && !profile_shader_runs_;
    if (__builtin_expect(profile_lists_, 0))
        rec_->profile_frame = profile_frame_;
    if (cur_pass_id_ == 0xFFFFu && rec_->initial_render_pass_id <= 0xFFFEu)
        cur_pass_id_ = uint16_t(rec_->initial_render_pass_id);
    rec_->pool_buffer_hold = rt_registry().retain_active_pool_buffers();

    capturing_ = ctx_.frame_capture().armed(capture_frame_);
    conservative_barriers_ = ctx_.conservative_barriers();
    sentinel_on_ = ctx_.indirect_sentinel().enabled();
    uav_barrier_elision_ = !capturing_ && !conservative_barriers_ && !force_no_uav_barrier_elision_active();
    tight_indirect_barriers_ = !capturing_ && !conservative_barriers_;
    cs_inst_env_blocked_ = ctx_.checking_mode() || capturing_ || profile_shader_runs_ ||
                           ctx_.config().fault.detailed() || ctx_.cmd_set_checkpoint_nv() != nullptr;

    rec_->segments.clear();
    rec_->segments.push_back(
        Recording::Segment{VK_NULL_HANDLE, {}, {}, {}, {}, {}, 0, false, 0, {}, rec_->diag_rec_id});
    seg_idx_ = 0;
    alias_order_seq_ = 0;
    compute_family_ = force_compute_family_ ? true : (compute_list_ && ctx_.dedicated_compute());
    rec_->segments.back().compute_family = compute_family_;
    rec_->segments.back().has_unknown_pass = false;
    if (!pending_card_writes_.empty()) {
        for (const auto& [va, bytes] : pending_card_writes_)
            rec_->segments[0].card_writes.push_back({va, bytes});
        pending_card_writes_.clear();
    }
    seg_cb_content_ = 0;
    crumb_zero_owed_ = rec_->breadcrumb_slot != UINT32_MAX;
    crumb_zero_in_cb_ = false;
    cb_open_ = false;
    cmd_ = VK_NULL_HANDLE;
    rec_started_ = true;
    begin_segment_work();
}

void Translator::ensure_cb_open() {
    if (__builtin_expect(cb_open_, 1))
        return;
    ensure_recording_started();
    cmd_ = acquire_segment_cb(compute_family_);
    if (!cmd_)
        stop_close("acquire_command_buffer failed");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    // A closed list can be executed again without a Reset (the frame-start path resubmits a bootstrap list,
    // 0x142482660), possibly while its previous execution is still pending.
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS)
        stop_close("vkBeginCommandBuffer failed");
    rec_->segments[seg_idx_].cmd = cmd_;
    cb_open_ = true;
    forget_push_shadow(); // push data is undefined in a new command buffer
    ctx_.open_segment_marks(cmd_, rec_->diag_rec_id, seg_idx_, !nvperf_ranges_, cur_pass_id_, rec_->closed_frame);
    pass_label_open_ = false; // DIAGNOSTIC (perf-frametime)
    label_pass_ = 0xFFFF;
    if (__builtin_expect(nvperf_ranges_, 0)) {
        auto& meta = ensure_nvperf_seg_meta_cold();
        meta.range_name = ctx_.nvperf().range_names.next(rec_->closed_frame, cur_pass_id_);
        ctx_.nvperf().push_range(cmd_, meta.range_name.c_str());
    }
    write_owed_crumb_zero();
    if (seg_idx_ == 0 && rec_->timestamps_reset_hint && !rec_->timestamp_pools.empty()) {
        // Steady state: reset the queries the last translation wrote up front, outside rendering, so WriteTimestamp
        // never splits a rendering instance; exactly those, not whole pools (Recording::timestamps_reset_hint).
        const uint32_t n = std::min<uint32_t>(rec_->timestamps_reset_hint,
                                              uint32_t(rec_->timestamp_pools.size()) * Recording::kTimestampsPerPool);
        for (uint32_t base = 0; base < n; base += Recording::kTimestampsPerPool)
            record_cmd(vkCmdResetQueryPool, rec_->timestamp_pools[base / Recording::kTimestampsPerPool], 0,
                       std::min(Recording::kTimestampsPerPool, n - base));
        ts_reset_end_ = n;
        stats_.timestamp_queries_reset += n;
        seg_cb_content_ |= Recording::kSegCbTimestamp;
    }
    profile_list_q_ = profile_list_begin();
}

void Translator::split_segment(bool graphics) {
    flush_cs_run_if_active();
    ensure_recording_started();
    end_rendering();
    if (cb_open_ || active_queries_ != 0)
        end_active_vk_queries("split_segment");
    flush_pending_twins(TwinFlush::kSegment);
    flush_pending_clears();
    finishing_elidable_tail_ = !cb_open_ && !conservative_barriers_ && pending_handoff_images_.empty() &&
                               rec_->segments[seg_idx_].rt_ops.empty() && rec_->segments[seg_idx_].dlss_evals.empty() &&
                               rec_->segments[seg_idx_].dlss_nr_evals.empty() && !capturing_ &&
                               !RuntimeInvariants::enabled();
    flush_barrier();
    finishing_elidable_tail_ = false;
    if (!seg_entry_emitted_)
        ++tel_seg_entry_skipped_;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_finish_segment_cold();
    rec_->segments[seg_idx_].host_writes = host_writes_;
    finalize_segment_uav_reads(rec_->segments[seg_idx_].uav_reads);
    finalize_seg_use_meta();
    if (cb_open_) {
        if (__builtin_expect(shader_run_query_ != UINT32_MAX, 0))
            end_shader_run();
        profile_span_end(profile_list_q_, Recording::kProfileList, seg_idx_);
        profile_list_q_ = UINT32_MAX;
    }
    finish_segment_cb_content();
    close_segment_command_buffers();
    flush_lowered_descriptor_witnesses();
    if (pgo_memo_dirty_sets_ != 0) {
        uint16_t m = pgo_memo_dirty_sets_;
        while (m) {
            const uint32_t s = uint32_t(__builtin_ctz(m));
            m &= uint16_t(m - 1u);
            for (auto& e : pgo_memo_[s])
                e.repeat = PgoRepeat::None;
            pgo_memo_next_[s] = 0;
        }
        pgo_memo_dirty_sets_ = 0;
    }
    pgo_last_ = nullptr;
    if (graphics)
        compute_family_ = false;
    rec_->segments.push_back(
        Recording::Segment{VK_NULL_HANDLE, {}, {}, {}, {}, {}, 0, false, 0, {}, rec_->diag_rec_id});
    ++seg_idx_;
    alias_order_seq_ = 0;
    ++uav_seg_gen_;
    gfx_uav_dirty_ = true;
    rec_->segments.back().compute_family = compute_family_;
    rec_->segments.back().has_unknown_pass = false;
    for (const auto& [va, bytes] : pending_video_card_writes_)
        rec_->segments.back().card_writes.push_back({va, bytes});
    seg_uses_rt_ = active_compute_rt_ || active_gfx_rt_;
    seg_uses_images_ = active_compute_images_ || active_gfx_images_;
    seg_uses_buffers_ = active_has_shader_;
    seg_seen_dev_vas_.clear();
    seg_touched_queries_.clear();
    seg_touched_queries_overflow_ = false;
    begin_segment_work();
    ++stats_.segment_splits;
    // Reset per-CB Vulkan binding state; D3D12 logical state (st_, binder_) carries across segments.
    forget_bound_state();
    heaps_bound_ = false;
    stored_count_ = 0;
    stored_overflow_ = false;
    stored_had_transfer_clear_ = false;
    marker_written_ = false;
    written_marker_count_ = 0;
    written_marker_overflow_ = false;
    copy_ran_since_barrier_ = false;
    forget_copies();
    host_writes_ = false;
    seg_has_work_ = false;
    split_before_next_work_ = false;
    pending_handoff_images_.clear();
    discarded_att_count_ = 0;
}

Recording* Translator::finish_recording(TranslateStats& out_stats) {
    if (!active_) {
        out_stats = {};
        return nullptr;
    }
    flush_cs_run_if_active();
    if (__builtin_expect(rec_ && rec_->census != nullptr && rec_->census->frame != rec_->closed_frame, 0))
        rec_->census.reset(); // gate 67b: a recycled recording's earlier census (already written)
    if (__builtin_expect(rec_ && rec_->census != nullptr, 0)) { // perf-frametime gate 67: census progress
        uint32_t d = 0, dr = 0, tr = 0, un = 0, passes_lo = UINT32_MAX, passes_hi = 0;
        for (const census::Granule& g : rec_->census->granules) {
            d += g.dispatches;
            dr += g.draws;
            tr += g.traced;
            un += g.untraced;
            passes_lo = std::min(passes_lo, g.pass);
            passes_hi = std::max(passes_hi, g.pass);
        }
        const double t = census::wall_ms();
        std::fprintf(stderr, "[gfx] census: record_end rec %u frame %llu passes %u-%u granules %zu dispatches %u (traced %u, "
                             "untraced %u: census variant not built yet, no synchronous compile) draws %u translate %.1f ms t %.1f ms\n",
                     rec_->diag_rec_id, static_cast<unsigned long long>(rec_->closed_frame), passes_lo, passes_hi,
                     rec_->census->granules.size(), d, tr, un, dr, t - rec_->census->begin_ms, t);
        std::fflush(stderr);
    }
    tl_last_sample_mask = st_.sample_mask;
    tl_last_sample_mask_overridden = st_.sample_mask_overridden;
    if (!any_commands_ && !rec_) {
        out_stats = stats_;
        active_ = false;
        return nullptr;
    }
    ensure_recording_started();
    if (indirect_span_reuses_)
        g_indirect_span_reuses.fetch_add(indirect_span_reuses_, std::memory_order_relaxed);
    if (indirect_span_resolves_)
        g_indirect_span_resolves.fetch_add(indirect_span_resolves_, std::memory_order_relaxed);
    if (prov_cs_all_addrs_dispatches_)
        g_prov_cs_all_addrs_dispatches.fetch_add(prov_cs_all_addrs_dispatches_, std::memory_order_relaxed);
    if (prov_cs_global_store_admitted_)
        g_prov_cs_global_store_admitted.fetch_add(prov_cs_global_store_admitted_, std::memory_order_relaxed);
    if (prov_cs_global_store_rejected_)
        g_prov_cs_global_store_rejected.fetch_add(prov_cs_global_store_rejected_, std::memory_order_relaxed);
    if (prov_cs_global_store_uav_deferred_)
        g_prov_cs_global_store_uav_deferred.fetch_add(prov_cs_global_store_uav_deferred_, std::memory_order_relaxed);
    if (cs_runs_instanced_)
        ctx_.record_compute_instancing(cs_runs_instanced_, cs_dispatches_folded_);
    ctx_.record_compute_instancing_rejects(cs_rejects_);
    end_rendering();
    flush_ms_run_if_active();
    if (ms_runs_folded_ || ms_draws_folded_ || ms_singletons_ || ms_indirect_noncontig_)
        ctx_.record_multi_draw_mesh(ms_runs_folded_, ms_draws_folded_, ms_singletons_, ms_indirect_noncontig_);
    flush_pending_twins(TwinFlush::kClose);
    flush_pending_clears();
    finishing_elidable_tail_ = !cb_open_ && !conservative_barriers_ && pending_handoff_images_.empty() &&
                               rec_->segments[seg_idx_].rt_ops.empty() && rec_->segments[seg_idx_].dlss_evals.empty() &&
                               rec_->segments[seg_idx_].dlss_nr_evals.empty() && !capturing_ &&
                               !RuntimeInvariants::enabled();
    flush_barrier();
    finishing_elidable_tail_ = false;
    if (!seg_entry_emitted_)
        ++tel_seg_entry_skipped_;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_finish_segment_cold();
    close_run();
    if (pgo_repeated_pso_)
        count_repeated_pgo_lookups(pgo_repeated_pso_, pgo_repeats_);
    ctx_.record_barrier_telemetry(tel_narrow_, tel_full_, tel_coalesced_, tel_uav_narrow_, tel_state_narrow_,
                                  tel_prod_narrow_, tel_seg_entry_narrow_, tel_seg_entry_skipped_, tel_clears_fused_,
                                  tel_indirect_narrow_, tel_alias_handoff_undef_, tel_dont_care_loads_);
    ctx_.record_barrier_census(census_);
    if (__builtin_expect(!sentinel_writers_.empty(), 0)) {
        ctx_.indirect_sentinel().commit_writers(sentinel_writers_);
        sentinel_writers_.clear();
    }
    rec_->timestamps_reset_hint = rec_->timestamps_used;
    rec_->segments[seg_idx_].host_writes = host_writes_;
    finalize_segment_uav_reads(rec_->segments[seg_idx_].uav_reads);
    finalize_seg_use_meta();
    if (cb_open_) {
        if (__builtin_expect(shader_run_query_ != UINT32_MAX, 0))
            end_shader_run();
        profile_span_end(profile_list_q_, Recording::kProfileList, seg_idx_);
        profile_list_q_ = UINT32_MAX;
    }
    finish_segment_cb_content();
    for (uint32_t s = 0; s < 2; ++s) {
        if (!open_queries_[s].empty()) {
            const uint32_t idx = open_queries_[s].back().index;
            if (cb_open_)
                end_active_vk_queries(nullptr, /*allow_open_cb=*/false);
            stop_close(s == 1u ? "command list closed with an unclosed pipeline_stats query (index %llu)"
                               : "command list closed with an unclosed occlusion query (index %llu)",
                       idx);
        }
    }
    close_segment_command_buffers();
    release_pool_leases();
    const bool had_wc_writes = !table_chunks_.empty();
    if (!table_chunks_.empty()) // the recording reads its tables until it is reset or destroyed
        rec_->on_reset.push_back([&arena = ctx_.root_tables(), chunks = std::move(table_chunks_)] {
            for (uint32_t c : chunks)
                arena.give_back(c);
        });
    flush_lowered_descriptor_witnesses();
#if defined(__x86_64__)
    if (had_wc_writes)
        _mm_sfence();
#endif
    if (crumb_markers_)
        ctx_.count_breadcrumbs(crumb_markers_);
    rec_->translated = true;
    Recording* out = rec_;
    out_stats = stats_;
    active_ = false;
    rec_started_ = false;
    rec_ = nullptr;
    return out;
}

} // namespace xlat_detail

using namespace xlat_detail;

// ============================================================================
// DirectRecorder lifecycle wrapper
// ============================================================================

DirectRecorder::DirectRecorder(VkDeviceContext& ctx) : impl_(std::make_unique<Translator>(ctx)) {}

DirectRecorder::DirectRecorder(VkDeviceContext& ctx, Recording& rec, TranslateStats& stats)
    : impl_(std::make_unique<Translator>(ctx)), bound_stats_(&stats) {
    impl_->begin_recording(&rec, rec.compute_family, rec.initial_render_pass_id, nullptr, nullptr, rec.compute_family);
}

DirectRecorder::~DirectRecorder() = default;

void DirectRecorder::begin(Recording* rec, bool compute_list, uint32_t initial_pass_id, AcquireRecordingFn acquire_fn,
                           void* acquire_ctx, TranslateStats* external_stats) {
    bound_stats_ = external_stats;
    impl_->begin_recording(rec, compute_list, initial_pass_id, acquire_fn, acquire_ctx);
}

void DirectRecorder::begin(Recording& rec) {
    bound_stats_ = nullptr;
    impl_->begin_recording(&rec, rec.compute_family, rec.initial_render_pass_id, nullptr, nullptr, rec.compute_family);
}

Recording* DirectRecorder::finish(TranslateStats& out_stats) {
    Recording* r = impl_->finish_recording(out_stats);
    if (bound_stats_ && bound_stats_ != &out_stats)
        *bound_stats_ = out_stats;
    return r;
}

void DirectRecorder::abort() {
    impl_->abort_recording();
}

bool DirectRecorder::has_any_commands() const noexcept {
    return impl_->has_any_commands();
}

Recording* DirectRecorder::active_recording() const noexcept {
    return impl_->active_recording();
}

uint32_t DirectRecorder::copy_back_count_for_test() const noexcept {
    return impl_->copy_back_count_for_test();
}

void last_translated_sample_mask_for_test(uint64_t& out_mask, bool& out_overridden) noexcept {
    out_mask = tl_last_sample_mask;
    out_overridden = tl_last_sample_mask_overridden;
}

void indirect_span_reuse_stats(uint64_t& out_reuses, uint64_t& out_resolves) noexcept {
    out_reuses = g_indirect_span_reuses.load(std::memory_order_relaxed);
    out_resolves = g_indirect_span_resolves.load(std::memory_order_relaxed);
}

void reset_indirect_span_reuse_stats() noexcept {
    g_indirect_span_reuses.store(0, std::memory_order_relaxed);
    g_indirect_span_resolves.store(0, std::memory_order_relaxed);
}

void set_indirect_span_reuse_enabled_for_test(bool enabled) noexcept {
    g_indirect_span_reuse_enabled = enabled;
}

DescriptorProvenanceBarrierStats descriptor_provenance_barrier_stats() noexcept {
    return {xlat_detail::g_prov_cs_all_addrs_dispatches.load(std::memory_order_relaxed),
            xlat_detail::g_prov_cs_global_store_admitted.load(std::memory_order_relaxed),
            xlat_detail::g_prov_cs_global_store_rejected.load(std::memory_order_relaxed),
            xlat_detail::g_prov_cs_global_store_uav_deferred.load(std::memory_order_relaxed)};
}

void reset_descriptor_provenance_barrier_stats() noexcept {
    xlat_detail::g_prov_cs_all_addrs_dispatches.store(0, std::memory_order_relaxed);
    xlat_detail::g_prov_cs_global_store_admitted.store(0, std::memory_order_relaxed);
    xlat_detail::g_prov_cs_global_store_rejected.store(0, std::memory_order_relaxed);
    xlat_detail::g_prov_cs_global_store_uav_deferred.store(0, std::memory_order_relaxed);
}

} // namespace host::gfx
