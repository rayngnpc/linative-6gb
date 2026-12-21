#include "diag/diag.h"
#include "gfx/vk_translate_internal.h"
#include "gfx/ab_toggle.h"

namespace host::gfx {

namespace xlat_detail {

// Whether an operation does work on the card (a breadcrumb follows it, or the run of draws it is in).
constexpr uint8_t card_work_kind(uint8_t op) {
    if (CmdOp(op) == kCmdOpDlssEvaluate || CmdOp(op) == kCmdOpDlssRrCapture || CmdOp(op) == kCmdOpRtLocalShadowUnpack)
        return 1;
    switch (CmdOp(op)) {
    case CmdOp::DrawInstanced:
    case CmdOp::DrawIndexedInstanced:
    case CmdOp::Dispatch:
    case CmdOp::DispatchMesh:
    case CmdOp::ExecuteIndirect:
    case CmdOp::RtOp:
    case CmdOp::ClearRenderTargetView:
    case CmdOp::ClearDepthStencilView:
    case CmdOp::CopyBufferRegion:
    case CmdOp::CopyBufferToImage:
    case CmdOp::CopyImageToBuffer:
    case CmdOp::CopyImage:
    case CmdOp::CopyMemory:
    case CmdOp::CopyBack:
    case CmdOp::ResolveQueryData:
        return 1;
    default:
        return 0;
    }
}
constexpr std::array<uint8_t, 256> kCardWork = [] {
    std::array<uint8_t, 256> t{};
    for (uint32_t k = 0; k < 256; ++k)
        t[k] = card_work_kind(uint8_t(k));
    return t;
}();

// The class of GPU-visible command (Recording::kSegCb*) an op reaching the emitter puts in its segment's command
// buffer. A native RT op records into its own admitted buffer, so it puts nothing in the segment's; dependencies
// are counted where they are emitted (Translator::emit_dep). An op that ends up emitting nothing still counts.
constexpr uint8_t segment_cb_content_of(uint8_t op) {
    if (op == uint8_t(kCmdOpWriteQword))
        return 0; // write_qword sets kSegCbMarker only when it emits a GPU buffer write (not for timeline sync cells)
    if (op == uint8_t(kCmdOpDlssEvaluate) || op == uint8_t(kCmdOpSetRenderPassId))
        return 0;
    switch (CmdOp(op)) {
    case CmdOp::RtOp:
    case CmdOp::WaitMemory:
    case CmdOp::WriteDword: // write_dword sets kSegCbMarker only when it emits a GPU buffer write
        return 0;
    case CmdOp::WriteTimestamp:
        return Recording::kSegCbTimestamp;
    case CmdOp::BeginQuery:
    case CmdOp::EndQuery:
    case CmdOp::ResolveQueryData:
        return Recording::kSegCbQuery;
    default:
        return Recording::kSegCbWork;
    }
}
constexpr std::array<uint8_t, 256> kSegmentCbContent = [] {
    std::array<uint8_t, 256> t{};
    for (uint32_t k = 0; k < 256; ++k)
        t[k] = segment_cb_content_of(uint8_t(k));
    return t;
}();

uint32_t Translator::prepare_work_op(CmdOp op, bool needs_gfx, const ConsumerInfo& ci_in, const DecodedIndirect* ind,
                                     const CmdCopyImage* copy_img, const CmdCopyBufferImage* copy_bi,
                                     bool host_marker_dword) {
    any_commands_ = true;
    if (__builtin_expect(!rec_started_, 0))
        ensure_recording_started();
    if (__builtin_expect(mb_enabled(), 0)) // gate 73: M-b Phase 2a segment offload
        mb_pre_op(op);
    // After a mid-list Slot 72 flag 0 write, DlssEvaluate, or a native RtOp, split before any following GPU
    // work so cross-queue waiters see the signal immediately and RtOps run in their own admitted RT command
    // buffer cleanly ordered between preceding and following segment work (WaitMemory handles its own split;
    // an RtOp only skips the split when coalescing onto an existing RtOp in the same segment, never after a
    // write_qword / write_dword / DlssEvaluate signal segment).
    if (__builtin_expect(compute_family_ && (capturing_ || needs_gfx), 0))
        split_segment(true);
    else if (__builtin_expect(split_before_next_work_ && op != CmdOp::WaitMemory &&
                                  (op != CmdOp::RtOp || rec_->segments[seg_idx_].rt_ops.empty()),
                              0))
        split_segment(false);
    if (__builtin_expect(profile_shader_runs_, 0))
        profile_shader_work(op);
    ConsumerInfo ci = ci_in;
    const bool is_ind = (op == CmdOp::ExecuteIndirect && ind != nullptr);
    bool narrowed_enhanced_indirect = false;
    if (__builtin_expect(!conservative_barriers_ && is_ind && ind->is_known_single(), 0)) {
        const bool is_compute_indirect = ind->is_compute();
        const bool disjoint = pending_barrier_disjoint_from_indirect(*ind, cur_pre_ind_buf_);
        if (deferred_indirect_prods_ && deferred_indirect_ranges_.count && (!pb_.pending || disjoint) &&
            !indirect_disjoint(*ind, deferred_indirect_ranges_, cur_pre_ind_buf_, false))
            require_deferred_indirect();
        if (disjoint && !owed_prods_[kDomIdxIndirect]) {
            ci.domains &= uint8_t(~kDomIndirect);
            ci.keep_indirect_clear = true;
            if (is_compute_indirect)
                ci.compute_only_dispatch = true;
            narrowed_enhanced_indirect = pb_.has_enhanced_buffer;
        }
        if (is_compute_indirect && __builtin_expect(profiling_ && ctx_.frame_profile_indirect_args(), 0)) {
            ci.domains |= kDomTransfer;
            ci.compute_only_dispatch = false;
        }
    } else if (deferred_indirect_prods_ && (ci.domains & kDomIndirect)) {
        require_deferred_indirect();
    }
    if (__builtin_expect(uav_barrier_elision_ && (pb_.pending || deferred_cs_pending_), 0)) {
        const bool had_deferred = deferred_cs_pending_;
        if (ci.compute_only_dispatch) {
            if (deferred_cs_pending_ || pb_.dst_domains == 0 || (pb_.dst_domains & ci.domains) != 0)
                handle_compute_dispatch_barrier(is_ind ? ind : nullptr);
        } else if (!ci.defer_barrier) {
            promote_deferred_cs_into_pending();
        }
        if (is_ind && ci.keep_indirect_clear && had_deferred && !deferred_cs_pending_ &&
            !pending_barrier_disjoint_from_indirect(*ind, cur_pre_ind_buf_)) {
            // The indirect range check preceded promotion. The promoted barrier may also publish argument writes.
            ci.domains |= kDomIndirect;
            ci.compute_only_dispatch = false;
            ci.keep_indirect_clear = false;
        }
    }
    if (__builtin_expect(ci.keep_indirect_clear, 0)) {
        ++tel_indirect_narrow_;
        census_.enh_ind_elided += narrowed_enhanced_indirect;
    }
    const bool is_clear_op = (op == CmdOp::ClearRenderTargetView || op == CmdOp::ClearDepthStencilView);
    const bool is_draw_or_mesh = op == CmdOp::DrawInstanced || op == CmdOp::DrawIndexedInstanced ||
                                 op == CmdOp::DispatchMesh || (is_ind && (ind->is_draw() || ind->is_mesh()));
    if (__builtin_expect(pending_twin_count_ != 0, 0)) {
        if (is_draw_or_mesh) {
            if (!st_.pso || pipeline_ps_hash(st_.pso) != kPrepassStencilCullingPsHash)
                flush_pending_twins(TwinFlush::kDraw, uint8_t(op));
        } else if (op == CmdOp::CopyBufferRegion) {
            flush_aliased_pending_twins();
        } else if (op == CmdOp::CopyImage) {
            if (copy_img && copy_img->src && copy_img->dst) {
                flush_pending_twins_for_image(copy_img->src);
                flush_pending_twins_for_image(copy_img->dst);
            } else {
                flush_pending_twins(TwinFlush::kImageOp);
            }
        } else if (op == CmdOp::CopyBufferToImage || op == CmdOp::CopyImageToBuffer) {
            if (copy_bi && copy_bi->image)
                flush_pending_twins_for_image(copy_bi->image);
            else
                flush_pending_twins(TwinFlush::kImageOp);
        } else if (is_ind && ind->valid_single_arg && ind->is_compute()) {
            flush_pending_twins(TwinFlush::kDispatch, uint8_t(op));
        } else {
            const bool keeps_pending_twins = op == CmdOp::Dispatch || is_clear_op || op == CmdOp::WriteTimestamp ||
                                             op == CmdOp::BeginQuery || op == CmdOp::EndQuery || host_marker_dword;
            if (!keeps_pending_twins)
                flush_pending_twins(TwinFlush::kOp, uint8_t(op));
        }
    }
    if (pb_.pending && !host_marker_dword && (!ci.defer_barrier || conservative_barriers_)) {
        const bool coalesced_rt_op =
            op == CmdOp::RtOp && !rec_->segments[seg_idx_].rt_ops.empty() && !capturing_ && !conservative_barriers_;
        // Only elide a barrier before a coalesced RtOp when prior `seg->cmd` work is provably already synced for
        // `ci.domains` (everything `all_synced_no_work()` checks except `work_since_barrier_`,
        // `copy_ran_since_barrier_`, and non-RT owed domains — `split_before_next_work_ = true` guarantees no non-RtOp
        // command can follow in this segment). This prevents dropping barriers after unbarriered prior `seg->cmd` work
        // (e.g. SyncTopOfPipeX -> ExecuteIndirect/Dispatch -> RtOp(1) -> Barrier -> RtOp(2)) or deferred clears
        // flushed after RtOp(1)'s `prepare_work_op`.
        bool rt_owed_clear = true;
        for (uint32_t d = 0; d < kNumDoms; ++d) {
            if ((ci.domains & (1u << d)) != 0u && owed_prods_[d] != 0u) {
                rt_owed_clear = false;
                break;
            }
        }
        const bool prior_cmd_synced =
            coalesced_rt_op && unbarriered_prods_ == 0 && (seg_entry_owed_ & ci.domains) == 0 &&
            !deferred_cs_pending_ && !indirect_read_since_barrier_ && (indirect_war_owed_ & ci.domains) == 0 &&
            stored_count_ == 0 && !stored_overflow_ && !marker_written_ && pending_clear_count_ == 0 && rt_owed_clear;
        if (prior_cmd_synced && !pb_.force_full && !pb_.has_enhanced_global) {
            if (!pending_handoff_images_.empty()) {
                end_rendering();
                flush_crumb();
                flush_pending_handoffs_only(ci);
                if (pb_.has_alias_handoff)
                    ++census_.alias_handoff_narrow;
            }
            pb_.reset();
            if (__builtin_expect(uav_barrier_elision_, 1))
                reset_pb_uav_meta();
            ++tel_coalesced_;
        } else if (!conservative_barriers_ && all_synced_no_work() && pending_handoff_images_.empty()) {
            pb_.reset();
            if (__builtin_expect(uav_barrier_elision_, 1))
                reset_pb_uav_meta();
            ++tel_coalesced_;
        } else if (!conservative_barriers_ && !capturing_ && !ci.force_full && !ci.is_segment_end &&
                   !ci.defer_barrier && ci.domains != 0 && pb_.dst_domains != 0 &&
                   (pb_.dst_domains & ci.domains) == 0 && !pb_.force_full && !pb_.has_generic &&
                   !pb_.has_legacy_transition && !pb_.has_enhanced_global && !pb_.has_alias_handoff &&
                   !pb_.enh_had_split && pending_handoff_images_.empty() && pending_clear_count_ == 0 &&
                   !deferred_cs_pending_ && !marker_written_ && (!work_since_barrier_ || unbarriered_prods_ != 0)) {
            // Pure Enhanced Barrier(s) whose SyncAfter consumer domains (`pb_.dst_domains`) do not intersect this
            // command's consumer domains (`ci.domains`): move `unbarriered_prods_` (and any active indirect WAR /
            // indirect buffer spans) onto the targeted `owed_prods_[d]` / `deferred_indirect_*` without clearing
            // `unbarriered_prods_`, ending dynamic rendering, or stalling unrelated work on `ci.domains`.
            const bool pb_ind_war = indirect_read_since_barrier_ && pb_.enh_src_has_indirect;
            const uint8_t pb_prods = unbarriered_prods_;
            for (uint32_t d = 0; d < kNumDoms; ++d) {
                if (!(pb_.dst_domains & (1u << d)))
                    continue;
                if (d == kDomIdxIndirect) {
                    if (!pb_.indirect_affected && !pb_.has_generic && pb_.buffers.count > 0 && !pb_.has_image_barrier)
                        defer_indirect(pb_prods, pb_.buffers);
                    else {
                        owed_prods_[kDomIdxIndirect] |= pb_prods;
                        require_deferred_indirect();
                    }
                } else {
                    owed_prods_[d] |= pb_prods;
                }
                if (pb_ind_war && (indirect_war_owed_ & (1u << d)))
                    owed_prods_[d] |= kProdIndirectRead;
            }
            pb_.reset();
            if (__builtin_expect(uav_barrier_elision_, 1))
                reset_pb_uav_meta();
            ++tel_coalesced_;
        } else {
            end_rendering();
            const bool upcoming_draw = (op == CmdOp::DrawInstanced || op == CmdOp::DrawIndexedInstanced ||
                                        op == CmdOp::DispatchMesh || (is_ind && (ind->is_draw() || ind->is_mesh())));
            const bool keep_clears_for_draw = pending_clear_count_ > 0 && pb_.has_legacy_transition &&
                                              !pb_.has_enhanced_buffer && !pb_.has_generic && !pb_.has_uav &&
                                              !pb_.force_full && !pb_.has_image_barrier && upcoming_draw &&
                                              pending_clears_all_fold_for_current_targets();
            if (!keep_clears_for_draw)
                flush_pending_clears();
            flush_barrier(ci);
        }
    }
    if (rendering_ && op != CmdOp::DrawInstanced && op != CmdOp::DrawIndexedInstanced && !is_ind &&
        op != CmdOp::DispatchMesh && op != CmdOp::WriteTimestamp && !is_clear_op && op != CmdOp::BeginQuery &&
        op != CmdOp::EndQuery && !host_marker_dword && !(op == CmdOp::WriteDword && ctx_.cmd_write_buffer_marker())) {
        end_rendering();
    }
    if (!is_clear_op && (op != CmdOp::Dispatch || capturing_)) {
        last_ind_only_owed_prods_ = 0;
        last_ind_only_seg_entry_ = false;
        if (is_ind && ind->is_compute() && (ci.domains & kDomIndirect) != 0) {
            // Track any producers settled only to DRAW_INDIRECT (not COMPUTE_SHADER) so indirect_batch_prep.comp
            // can acquire them for SHADER_STORAGE_READ if this run actually folds, without widening unbatched
            // vkCmdDispatchIndirect barriers.
            last_ind_only_owed_prods_ = uint8_t(owed_prods_[kDomIdxIndirect] & ~owed_prods_[kDomIdxCompute]);
            last_ind_only_seg_entry_ =
                ((seg_entry_owed_ & kDomIndirect) != 0) && ((seg_entry_owed_ & kDomCompute) == 0);
        }
        if (has_owed_dependency(ci))
            settle_owed_dependency(ci);
    }
    // Open the segment's VkCommandBuffer lazily before any GPU-visible op (except WaitMemory, RtOp, DlssEvaluate,
    // full clears that may fold, queries that may defer/hoist, and WriteDword/WriteQword which may resolve to
    // host-only marker/sync cells).
    if (op != CmdOp::WaitMemory && op != CmdOp::RtOp && op != kCmdOpDlssEvaluate && !is_clear_op &&
        op != CmdOp::WriteDword && op != kCmdOpWriteQword && op != CmdOp::BeginQuery && op != CmdOp::EndQuery) {
        if (__builtin_expect(!cb_open_, 0))
            ensure_cb_open();
    }
    const uint32_t this_op = diag_op_idx_++;
    if (__builtin_expect(ctx_.cmd_set_checkpoint_nv() != nullptr && op != CmdOp::WaitMemory && !host_marker_dword, 0)) {
        if (__builtin_expect(!cb_open_, 0))
            ensure_cb_open();
        emit_checkpoint(this_op, uint8_t(op), 0);
    }
    return this_op;
}

void Translator::finish_work_op(CmdOp op, uint32_t this_op, bool record_card_work) {
    if (__builtin_expect(ctx_.cmd_set_checkpoint_nv() != nullptr && cb_open_ && record_card_work, 0))
        emit_checkpoint(this_op, uint8_t(op), 1);
    if (record_card_work)
        seg_cb_content_ |= kSegmentCbContent[uint8_t(op)];
    if (op != CmdOp::WaitMemory) {
        seg_has_work_ = true;
        note_segment_pass();
        if (record_card_work && (kCardWork[uint8_t(op)] || op == CmdOp::WriteDword || op == kCmdOpWriteQword))
            work_since_barrier_ = true;
    }
}

// ============================================================================
// Direct call-time draw, dispatch, indirect, clear, copy, query, & sync ops
// ============================================================================

void Translator::cmd_draw_instanced(uint32_t v, uint32_t i, uint32_t sv, uint32_t si) {
    flush_cs_run_if_active();
    const CmdDraw c{12u, v, i, sv, si, 0};
    const ConsumerInfo ci{.domains = kDomGfxShader | kDomAttachment | kDomVertexInput, .force_full = capturing_};
    const uint32_t this_op = prepare_work_op(CmdOp::DrawInstanced, true, ci);
    if (__builtin_expect(ctx_.dlss_fg_active(), 0))
        for (uint32_t k = 0; k < st_.rtv_count; ++k)
            note_dlss_written_rtv(st_.rtvs[k]);
    draw(&c, false);
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_op_cold(false, 1);
    crumb_run(CmdOp::DrawInstanced);
    finish_work_op(CmdOp::DrawInstanced, this_op);
}

void Translator::cmd_draw_indexed(uint32_t n, uint32_t i, uint32_t si, int32_t bv, uint32_t st) {
    flush_cs_run_if_active();
    const CmdDraw c{13u, n, i, si, uint32_t(bv), st};
    const ConsumerInfo ci{.domains = kDomGfxShader | kDomAttachment | kDomVertexInput, .force_full = capturing_};
    const uint32_t this_op = prepare_work_op(CmdOp::DrawIndexedInstanced, true, ci);
    if (__builtin_expect(ctx_.dlss_fg_active(), 0))
        for (uint32_t k = 0; k < st_.rtv_count; ++k)
            note_dlss_written_rtv(st_.rtvs[k]);
    draw(&c, true);
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_op_cold(false, 1);
    crumb_run(CmdOp::DrawIndexedInstanced);
    finish_work_op(CmdOp::DrawIndexedInstanced, this_op);
}

void Translator::cmd_dispatch(uint32_t slot, uint32_t x, uint32_t y, uint32_t z, uint32_t word) {
    const CmdDraw c{slot, x, y, z, word, 0};
    const DispatchShape shape = dispatch_shape(c.slot, c.a, c.b, c.c, c.d);
    if (!shape.ok) {
        flush_cs_run_if_active();
        stop_close("dispatch (list slot %llu) with initiator word 0x%llx: bits 0x%llx are not understood", c.slot, c.d,
                   shape.unknown_bits);
    }
    // Online compute-run instancing holdback: if already accumulating a run, try to append directly with zero
    // prepare_work_op / barrier overhead (any barrier or incompatible op already flushed pending_cs_run_).
    if (__builtin_expect(!deferred_family_runs_.empty(), 0))
        flush_deferred_family_runs();
    if (!pending_cs_run_.empty()) {
        if (try_hold_compute_dispatch(&c, shape))
            return;
        // Not compatible (e.g. twin hit, max instances/wg reached, or shape ineligible): flush existing run first.
        // try_hold_compute_dispatch already flushed if needed, or we flush here before executing c.
    }
    const ConsumerInfo ci = __builtin_expect(capturing_, 0)
                                ? ConsumerInfo{.domains = kDomAll, .force_full = true}
                                : ConsumerInfo{.domains = kDomCompute, .compute_only_dispatch = true};
    const uint32_t this_op = prepare_work_op(CmdOp::Dispatch, false, ci);
    refresh_compute_info();
    if (__builtin_expect(ctx_.instance_compute_runs_enabled(), 1)) {
        const bool env_blocked = cs_inst_env_blocked_ || active_queries_ != 0 || statistics_queries_ != 0 ||
                                 pending_twin_count_ != 0 || deferred_cs_pending_ || !cur_sig_[1] || !binder_ ||
                                 (bind_flags_ & kBindRootBeforeSig) != 0;
        if (__builtin_expect(env_blocked, 0)) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Env);
        } else if (__builtin_expect(shape.by_threads, 0)) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Shape);
        } else if (__builtin_expect(!compute_batch_static_ok_ || compute_batch_skip_scan_, 0)) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Program);
        } else if (__builtin_expect(compute_batch_override_reject_, 0)) {
            note_cs_reject(VkDeviceContext::ComputeInstancingReject::Env);
        } else {
            // Put diag_op_idx_ back for try_hold_compute_dispatch which assigns per-instance diag_op_idx cleanly.
            diag_op_idx_ = this_op;
            if (try_hold_compute_dispatch(&c, shape))
                return;
            diag_op_idx_ = this_op + 1u;
        }
    }
    flush_pending_clears();
    clear_all_discarded_attachments();
    if (!st_.pso || !compute_info_.pipeline)
        needs_program(&c, shape.by_threads ? "Dispatch by threads" : "Dispatch");
    if (__builtin_expect(nvperf_ranges_, 0))
        nvperf_note_op_cold(true, 1);
    uint32_t block[4] = {};
    shape.thread_block(block);
    if (std::memcmp(block, dispatch_block_, sizeof block) != 0) {
        std::memcpy(dispatch_block_, block, sizeof block);
        bind_flags_ |= kBindDispatchDirty;
    }
    const uint64_t prog_hash = compute_prog_hash_;
    bool has_lowering_fallback = false;
    DepthCopyFallbackReason lowering_reason = DepthCopyFallbackReason::Precondition;
    if (__builtin_expect(compute_is_lowering_, 0)) {
        if (is_native_depth_copy_hash(prog_hash) && try_lower_depth_copy(&c, shape, prog_hash, lowering_reason)) {
            crumb_run(CmdOp::Dispatch);
            if (__builtin_expect(uav_barrier_elision_, 1))
                record_compute_dispatch_accesses();
            finish_work_op(CmdOp::Dispatch, this_op);
            return;
        }
        if (prog_hash == kPostfxDepthUpscaleHash && try_lower_depth_upscale(&c, shape, lowering_reason)) {
            crumb_run(CmdOp::Dispatch);
            if (__builtin_expect(uav_barrier_elision_, 1))
                record_compute_dispatch_accesses();
            finish_work_op(CmdOp::Dispatch, this_op);
            return;
        }
        has_lowering_fallback = true;
    }
    prepare_compute_binder();
    uint32_t disp_groups[3]{};
    shape.groups(compute_info_.console_group, disp_groups);
    const bool has_groups = (disp_groups[0] && disp_groups[1] && disp_groups[2] && compute_info_.wave_groups != 0u);
    TwinUse twins[kMaxTwinViews];
    uint32_t ntwins = 0;
    const bool skip_twin_scan = !has_lowering_fallback && compute_info_.uav_slots.known &&
                                compute_info_.uav_slots.runs == 0 && !compute_info_.uav_slots.overflow &&
                                !compute_info_.uav_has_unbounded && !compute_info_.direct_uav_image_possible &&
                                st_.pso == trace_pso_ && binder_ && trace_pso_rl_[1] == cmp_uav_prog_layout_ &&
                                binder_->layout(true) == cmp_uav_bound_layout_ && !cmp_uav_layout_unbounded_;
    if (__builtin_expect(!skip_twin_scan, 1))
        ntwins = twin_views_of_dispatch(twins, &shape, has_lowering_fallback, lowering_reason);
    if (__builtin_expect((seg_entry_owed_ & kDomCompute) || owed_prods_[kDomIdxCompute], 0))
        settle_owed_dependency(ConsumerInfo{.domains = kDomCompute});
    bool defer_twins = false;
    if (__builtin_expect(ntwins || (has_groups && pending_twin_count_), 0))
        prepare_dispatch_twins(twins, ntwins, defer_twins);
    std::vector<std::pair<uint32_t, ImageView*>> cap_uavs, cap_srvs;
    uint32_t cap_pre_idx = UINT32_MAX;
    PipelineProfileInfo cap_pi{};
    uint32_t cap_dim[3] = {};
    if (__builtin_expect(capturing_, 0)) {
        shape.groups(compute_info_.console_group, cap_dim);
        cap_pi = pipeline_profile_info(st_.pso);
        if (ctx_.frame_capture().needs_compute_views(cap_pi))
            collect_compute_views(cap_uavs, cap_srvs);
        cap_pre_idx = ctx_.frame_capture().record_compute_pre(
            *rec_, cmd_, capture_frame_, false, cap_pi, cap_dim, compute_info_.console_group, cap_uavs, cap_srvs,
            binder_, &compute_info_.uav_slots, this_op, nullptr, pipeline_own_root_layout(st_.pso, true),
            pipeline_used_table_slots(st_.pso));
        if (cap_pre_idx != UINT32_MAX && ctx_.frame_capture().captures_refs_at(this_op)) {
            bound_compute_ = VK_NULL_HANDLE;
            bind_flags_ |= kBindNoInitial;
        }
        launch_packet_dispatch(&c, shape, ntwins == 0 && pending_twin_count_ == 0, cap_pre_idx);
    } else {
        launch_dispatch(&c, shape, /*allow_spec_in=*/ntwins == 0 && pending_twin_count_ == 0);
    }
    if (__builtin_expect(ntwins, 0))
        finish_dispatch_twins(twins, ntwins, prog_hash, defer_twins);
    if (__builtin_expect(capturing_, 0)) {
        const FrameCaptureExecMeta em = make_capture_exec_meta(cap_pi, last_pipe_mode_);
        ctx_.frame_capture().record_compute_post(*rec_, cmd_, cap_pre_idx, capture_frame_, false, cap_pi, cap_dim,
                                                 compute_info_.console_group, cap_uavs, cap_srvs, &em);
    }
    crumb_run(CmdOp::Dispatch);
    if (__builtin_expect(uav_barrier_elision_, 1))
        record_compute_dispatch_accesses();
    finish_work_op(CmdOp::Dispatch, this_op);
}

void Translator::cmd_execute_indirect(const CmdExecuteIndirect& c) {
    cur_ind_buf_.cmd = &c;
    cur_ind_buf_.arg_type = 0;
    cur_ind_buf_.stride = 0;
    cur_ind_buf_.valid_single_arg =
        command_signature_single_arg(c.signature, cur_ind_buf_.arg_type, cur_ind_buf_.stride);
    cur_pre_ind_buf_.clear();
    const bool is_single_indirect_dispatch = cur_ind_buf_.valid_single_arg &&
                                             (cur_ind_buf_.arg_type == 2u || cur_ind_buf_.arg_type == 0x69u) &&
                                             c.count_address == 0 && c.max_count == 1u && cur_ind_buf_.stride >= 12u;
    if (is_single_indirect_dispatch) {
        bool deferred_ind_ok = (deferred_indirect_prods_ == 0);
        const PreResolvedIndirectSpans* pre_for_hold = nullptr;
        if (!deferred_ind_ok && !pb_.pending && !conservative_barriers_ &&
            (!pending_cs_run_.empty() || !deferred_family_runs_.empty())) {
            if (deferred_indirect_ranges_.count == 0) {
                deferred_ind_ok = true;
            } else if (indirect_disjoint(cur_ind_buf_, deferred_indirect_ranges_, cur_pre_ind_buf_, false)) {
                deferred_ind_ok = true;
                pre_for_hold = &cur_pre_ind_buf_;
            }
        }
        if (!pending_cs_run_.empty() && pending_cs_indirect_ && !pb_.pending) {
            if (deferred_ind_ok && try_hold_indirect_dispatch(&c, cur_ind_buf_.stride, pre_for_hold))
                return;
        }
        if (pb_.pending || (!deferred_ind_ok && deferred_indirect_prods_ != 0))
            flush_cs_run_if_active();
        else if (!pending_cs_run_.empty())
            flush_pending_cs_run();
        const uint32_t this_op = prepare_work_op(
            CmdOp::ExecuteIndirect, false, classify_consumer(CmdOp::ExecuteIndirect, &cur_ind_buf_), &cur_ind_buf_);
        if (__builtin_expect(ctx_.instance_compute_runs_enabled(), 0)) {
            diag_op_idx_ = this_op;
            if (try_hold_indirect_dispatch(&c, cur_ind_buf_.stride, &cur_pre_ind_buf_))
                return;
            diag_op_idx_ = this_op + 1u;
        }
        if (__builtin_expect(!deferred_family_runs_.empty() || !deferred_nonfamily_dispatches_.empty(), 0))
            flush_deferred_family_runs();
        cur_ind_ = &cur_ind_buf_;
        cur_pre_ind_ = &cur_pre_ind_buf_;
        dispatch_indirect(&c, cur_ind_buf_.stride, cur_pre_ind_);
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(true, 1u);
        crumb_run(CmdOp::ExecuteIndirect);
        cur_ind_ = nullptr;
        cur_pre_ind_ = nullptr;
        finish_work_op(CmdOp::ExecuteIndirect, this_op);
        return;
    }
    flush_cs_run_if_active();
    // perf-frametime: split geometry: a stretch's first draw cuts the segment before prepare_work_op, so the new
    // segment's entry dependency is settled here, outside the render pass, and not by the stretch's next draw.
    if (__builtin_expect(split_geometry_on(), 0) && !split_zerocut_mode() && cur_ind_buf_.valid_single_arg &&
        cur_ind_buf_.arg_type == 10u &&
        c.max_count == 1u && !c.count_address && !(split_open_ && split_seg_ == seg_idx_)) {
        refresh_graphics_draw_info();
        if (info_.split && split_eligible(&c, cur_ind_buf_.stride))
            split_open_stretch();
    }
    const bool gfx = needs_graphics(CmdOp::ExecuteIndirect, &cur_ind_buf_);
    const uint32_t this_op = prepare_work_op(CmdOp::ExecuteIndirect, gfx,
                                             classify_consumer(CmdOp::ExecuteIndirect, &cur_ind_buf_), &cur_ind_buf_);
    cur_ind_ = &cur_ind_buf_;
    cur_pre_ind_ = &cur_pre_ind_buf_;
    bool handled = false;
    if (cur_ind_buf_.valid_single_arg) {
        const uint32_t arg_type = cur_ind_buf_.arg_type;
        const uint32_t stride = cur_ind_buf_.stride;
        if (arg_type == 10u) {
            if (__builtin_expect(ctx_.dlss_fg_active(), 0))
                for (uint32_t i = 0; i < st_.rtv_count; ++i)
                    note_dlss_written_rtv(st_.rtvs[i]);
            draw_mesh_indirect(&c, stride, cur_pre_ind_);
            if (__builtin_expect(c.max_count != 0, 1)) {
                if (__builtin_expect(nvperf_ranges_, 0))
                    nvperf_note_op_cold(false, c.count_address ? 1u : c.max_count);
                crumb_run(CmdOp::ExecuteIndirect);
            } else {
                crumb_zero_work(CmdOp::ExecuteIndirect);
            }
            handled = true;
        } else if (arg_type == 2u || arg_type == 0x69u) {
            dispatch_indirect(&c, stride, cur_pre_ind_);
            if (__builtin_expect(c.max_count != 0, 1)) {
                if (__builtin_expect(nvperf_ranges_, 0))
                    nvperf_note_op_cold(true, c.count_address ? 1u : c.max_count);
                crumb_run(CmdOp::ExecuteIndirect);
            } else {
                crumb_zero_work(CmdOp::ExecuteIndirect);
            }
            handled = true;
        } else if (arg_type == 0u || arg_type == 1u) {
            if (__builtin_expect(ctx_.dlss_fg_active(), 0))
                for (uint32_t i = 0; i < st_.rtv_count; ++i)
                    note_dlss_written_rtv(st_.rtvs[i]);
            draw_indirect(&c, stride, arg_type == 1u, cur_pre_ind_);
            if (__builtin_expect(c.max_count != 0, 1)) {
                if (__builtin_expect(nvperf_ranges_, 0))
                    nvperf_note_op_cold(false, c.count_address ? 1u : c.max_count);
                crumb_run(CmdOp::ExecuteIndirect);
            } else {
                crumb_zero_work(CmdOp::ExecuteIndirect);
            }
            handled = true;
        }
    }
    cur_ind_ = nullptr;
    cur_pre_ind_ = nullptr;
    if (!handled) {
        end_rendering();
        flush_pending_clears();
        CmdDraw fake{};
        fake.slot = 61;
        needs_program(&fake, "ExecuteIndirect");
    }
    finish_work_op(CmdOp::ExecuteIndirect, this_op);
}

void Translator::cmd_dispatch_mesh(uint32_t x, uint32_t y, uint32_t z) {
    flush_cs_run_if_active();
    const CmdDraw c{129u, x, y, z, 0, 0};
    const uint32_t this_op = prepare_work_op(CmdOp::DispatchMesh, true, classify_consumer(CmdOp::DispatchMesh));
    if (__builtin_expect(ctx_.dlss_fg_active(), 0))
        for (uint32_t i = 0; i < st_.rtv_count; ++i)
            note_dlss_written_rtv(st_.rtvs[i]);
    draw_mesh_direct(&c);
    const bool has_work = (c.a != 0u) && ((c.b == 0u && c.c == 0u) || (c.b != 0u && c.c != 0u));
    if (__builtin_expect(has_work, 1)) {
        if (__builtin_expect(nvperf_ranges_, 0))
            nvperf_note_op_cold(false, 1);
        crumb_run(CmdOp::DispatchMesh);
    } else {
        crumb_zero_work(CmdOp::DispatchMesh);
    }
    finish_work_op(CmdOp::DispatchMesh, this_op);
}

void Translator::cmd_clear_rtv(const CmdClearRtv& c) {
    if (__builtin_expect(census::enabled(), 0))
        census_clear(c.rtv, DescriptorKind::Rtv); // gate 67
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const uint32_t this_op =
        prepare_work_op(CmdOp::ClearRenderTargetView, true, classify_consumer(CmdOp::ClearRenderTargetView));
    if (__builtin_expect(ctx_.dlss_fg_active(), 0))
        note_dlss_written_rtv(c.rtv);
    clear_rtv(&c);
    if (cb_open_)
        crumb(CmdOp::ClearRenderTargetView);
    finish_work_op(CmdOp::ClearRenderTargetView, this_op);
}

void Translator::cmd_clear_dsv(const CmdClearDsv& c) {
    if (__builtin_expect(cur_pass_id_ == 178 && mb_p3_enabled(), 0)) { // gate 78: Phase 3 step 5 (clear replay)
        static std::atomic<uint32_t> n{0};
        const uint32_t k = n.fetch_add(1, std::memory_order_relaxed);
        if (k < 24 || k % 500 == 0)
            std::fprintf(stderr, "[gfx] P3: pass 178 depth clear #%u frame %llu flags %u depth %.9g stencil %u rects %u\n", k,
                         static_cast<unsigned long long>(rec_ ? rec_->closed_frame : 0), c.clear_flags, double(c.depth),
                         c.stencil, c.num_rects);
    }
    if (__builtin_expect(census::enabled(), 0))
        census_clear(c.dsv, DescriptorKind::Dsv); // gate 67
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const uint32_t this_op =
        prepare_work_op(CmdOp::ClearDepthStencilView, true, classify_consumer(CmdOp::ClearDepthStencilView));
    clear_dsv(&c);
    if (cb_open_)
        crumb(CmdOp::ClearDepthStencilView);
    finish_work_op(CmdOp::ClearDepthStencilView, this_op);
}

void Translator::cmd_copy_buffer_region(uint64_t dst_va, uint64_t src_va, uint64_t bytes) {
    if (__builtin_expect(census::enabled(), 0))
        census_copy(nullptr, nullptr, dst_va, src_va, bytes); // gate 67
    flush_cs_run_if_active();
    const uint32_t this_op =
        prepare_work_op(CmdOp::CopyBufferRegion, false, classify_consumer(CmdOp::CopyBufferRegion));
    flush_pending_clears();
    sync_before_copy_if_needed();
    if (bytes != 0) {
        note_seg_buffer_use();
        note_same_cl_guest_write(dst_va, bytes);
        note_pool_buffer_write_if_checking(dst_va, "CopyBufRegion");
        check_frame_suffix_gpu_write_if_checking(dst_va, bytes, "CopyBufferRegion");
        emit_buffer_copy(src_va, dst_va, bytes);
        copy_ran_since_barrier_ = true;
        unbarriered_prods_ |= kProdTransfer;
        host_write_follows();
        crumb(CmdOp::CopyBufferRegion);
    }
    finish_work_op(CmdOp::CopyBufferRegion, this_op);
}

void Translator::cmd_copy_buffer_image(bool to_image, const CmdCopyBufferImage& c) {
    if (__builtin_expect(census::enabled(), 0))
        census_copy(to_image ? c.image : nullptr, to_image ? nullptr : c.image, to_image ? 0 : c.buffer_address, to_image ? c.buffer_address : 0, uint64_t(c.buffer_row_pitch) * std::max(1u, c.h)); // gate 67
    flush_cs_run_if_active();
    const CmdOp op = to_image ? CmdOp::CopyBufferToImage : CmdOp::CopyImageToBuffer;
    const uint32_t this_op = prepare_work_op(op, needs_graphics(op), classify_consumer(op), nullptr, nullptr, &c);
    flush_pending_clears();
    sync_before_copy_if_needed();
    if (to_image && __builtin_expect(ctx_.dlss_fg_active(), 0))
        note_dlss_written_img(c.image);
    note_seg_buffer_use();
    copy_buffer_image(&c, to_image);
    crumb(op);
    finish_work_op(op, this_op);
}

void Translator::cmd_copy_image(const CmdCopyImage& c) {
    if (__builtin_expect(census::enabled(), 0))
        census_copy(c.dst, c.src, 0, 0, 0); // gate 67
    flush_cs_run_if_active();
    const uint32_t this_op = prepare_work_op(CmdOp::CopyImage, needs_graphics(CmdOp::CopyImage),
                                             classify_consumer(CmdOp::CopyImage), nullptr, &c);
    flush_pending_clears();
    if (__builtin_expect(ctx_.dlss_fg_active(), 0))
        note_dlss_written_img(c.dst);
    copy_image(&c);
    crumb(CmdOp::CopyImage);
    finish_work_op(CmdOp::CopyImage, this_op);
}

void Translator::cmd_copy_memory(uint64_t dst_va, uint64_t src_va, uint64_t bytes, uint32_t flags,
                                 uint64_t /*caller*/) {
    flush_cs_run_if_active();
    if (__builtin_expect(census::enabled(), 0))
        census_copy(nullptr, nullptr, dst_va, src_va, bytes); // gate 67
    const uint32_t this_op = prepare_work_op(CmdOp::CopyMemory, false, classify_consumer(CmdOp::CopyMemory));
    flush_pending_clears();
    sync_before_copy_if_needed();
    if (flags != 0)
        stop_close("list slot 62 (CopyMemory) with flags 0x%llx (only 0 is understood)", flags);
    if (bytes == 0) {
        finish_work_op(CmdOp::CopyMemory, this_op);
        return;
    }
    note_same_cl_guest_write(dst_va, bytes);
    uint32_t readback_mip_mask = ~0u;
    uint64_t streamed_base_va = 0;
    Image* img =
        ctx_.streamed_textures()
            ? ctx_.streamed_textures()->find_image_by_backing_va(src_va, bytes, readback_mip_mask, streamed_base_va)
            : nullptr;
    if (!img) {
        readback_mip_mask = ~0u;
        streamed_base_va = 0;
        img = ctx_.find_placed_or_guest_image(src_va);
    }
    if (img) {
        if (__builtin_expect(compute_family_, 0)) {
            split_segment(true);
            ensure_cb_open();
            if (__builtin_expect((seg_entry_owed_ & kDomTransfer) != 0, 0))
                settle_owed_dependency(ConsumerInfo{.domains = kDomTransfer});
        }
        use_image(img);
        (void)note_intralist_pool_handoff(img);
        if (__builtin_expect(placed_census_enabled(), 0))
            ctx_.placed_census().on_exposure(*img, kCensusExpRawAddressCopy, 0u,
                                             img->mips ? img->first_mip + img->mips - 1u : 0u);
        img->release();
        if (img->samples > 1) {
            char buf[260];
            std::snprintf(buf, sizeof buf,
                          "list slot 62 readback of multisampled texture at 0x%llx (DXGI %u, %ux%u, %u samples): "
                          "its layout on the console is unknown (q24)",
                          static_cast<unsigned long long>(img->guest_va), img->dxgi_format, img->width, img->height,
                          img->samples);
            stop_loudly(buf, 0);
        }
        const memory::Classification dst_cls = ctx_.gpu_memory().classification_of(dst_va);
        if (dst_cls.arena_alias || dst_cls.row == memory::Row::VideoOnly) {
            char buf[240];
            std::snprintf(buf, sizeof buf, "list slot 62 texture readback into non-CPU-writable address 0x%llx (in %s)",
                          static_cast<unsigned long long>(dst_va), dst_cls.pool);
            stop_loudly(buf, 0);
        }
        alias_event(img, Recording::AliasEvent::Read, "a slot-62 texture readback of");
        Recording::RetileOp rop{};
        rop.rb = ctx_.prepare_retile_readback(img, readback_mip_mask);
        record_cmd([&](VkCommandBuffer cb) { ctx_.record_retile_copy(img, rop.rb, cb); });
        rop.dst_va = dst_va;
        rop.dst_bytes = bytes;
        rop.src_offset = (streamed_base_va != 0 && src_va > streamed_base_va) ? (src_va - streamed_base_va) : 0;
        rec_->retiles.push_back(std::move(rop));
        copy_ran_since_barrier_ = true;
        unbarriered_prods_ |= kProdTransfer;
        host_write_follows();
        finish_work_op(CmdOp::CopyMemory, this_op);
        return;
    }
    note_pool_buffer_write_if_checking(dst_va, "CopyMemory");
    check_frame_suffix_gpu_write_if_checking(dst_va, bytes, "CopyMemory");
    emit_buffer_copy(src_va, dst_va, bytes);
    copy_ran_since_barrier_ = true;
    unbarriered_prods_ |= kProdTransfer;
    host_write_follows();
    crumb(CmdOp::CopyMemory);
    finish_work_op(CmdOp::CopyMemory, this_op);
}

void Translator::cmd_texture_readback(Image* img, std::shared_ptr<textures::TextureReadbackBuffer> handoff,
                                      uint64_t handoff_gen, uint32_t mip_mask, uint64_t src_offset,
                                      uint64_t /*caller*/) {
    if (!img || !handoff || handoff->byte_size() == 0)
        return;
    flush_cs_run_if_active();
    const uint32_t this_op = prepare_work_op(CmdOp::CopyMemory, false, classify_consumer(CmdOp::CopyMemory));
    flush_pending_clears();
    sync_before_copy_if_needed();
    if (__builtin_expect(compute_family_, 0)) {
        split_segment(true);
        ensure_cb_open();
        if (__builtin_expect((seg_entry_owed_ & kDomTransfer) != 0, 0))
            settle_owed_dependency(ConsumerInfo{.domains = kDomTransfer});
    }
    use_image(img);
    (void)note_intralist_pool_handoff(img);
    if (__builtin_expect(placed_census_enabled(), 0))
        ctx_.placed_census().on_exposure(*img, kCensusExpRawAddressCopy, 0u,
                                         img->mips ? img->first_mip + img->mips - 1u : 0u);
    if (img->samples > 1) {
        char buf[260];
        std::snprintf(buf, sizeof buf,
                      "raw texture readback of multisampled texture at 0x%llx (DXGI %u, %ux%u, %u samples): "
                      "its layout on the console is unknown (q24)",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, img->width, img->height,
                      img->samples);
        stop_loudly(buf, 0);
    }
    alias_event(img, Recording::AliasEvent::Read, "a raw texture readback of");
    Recording::RetileOp rop{};
    rop.rb = ctx_.prepare_retile_readback(img, mip_mask);
    record_cmd([&](VkCommandBuffer cb) { ctx_.record_retile_copy(img, rop.rb, cb); });
    rop.dst_va = reinterpret_cast<uint64_t>(handoff->cpu_ptr());
    rop.dst_bytes = handoff->byte_size();
    rop.src_offset = src_offset;
    rop.host_write_bracket = false;
    rop.handoff = std::move(handoff);
    rop.handoff_gen = handoff_gen;
    rec_->retiles.push_back(std::move(rop));
    copy_ran_since_barrier_ = true;
    unbarriered_prods_ |= kProdTransfer;
    host_write_follows();
    finish_work_op(CmdOp::CopyMemory, this_op);
}

void Translator::cmd_copy_back(uint64_t va, uint64_t bytes) {
    flush_cs_run_if_active();
    ++copy_back_count_;
    const uint32_t this_op = prepare_work_op(CmdOp::CopyBack, false, classify_consumer(CmdOp::CopyBack));
    flush_pending_clears();
    note_same_cl_guest_write(va, bytes);
    if (auto lease = ctx_.gpu_memory().record_copy_back(cmd_, va, bytes)) {
        rec_->copy_backs.push_back(std::move(lease));
        copy_ran_since_barrier_ = true;
        unbarriered_prods_ |= kProdTransfer;
        host_write_follows();
    }
    crumb(CmdOp::CopyBack);
    finish_work_op(CmdOp::CopyBack, this_op);
}

void Translator::cmd_begin_query(QueryPool* qp, uint32_t d3d_type, uint32_t index) {
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const uint32_t this_op =
        prepare_work_op(CmdOp::BeginQuery, needs_graphics(CmdOp::BeginQuery), classify_consumer(CmdOp::BeginQuery));
    retain(qp);
    if (index >= qp->count)
        stop_close("query index %llu outside a heap of %llu", index, qp->count);
    if (d3d_type == kQueryTimestamp)
        stop_close("BeginQuery on a timestamp, or a timestamp on a non-timestamp heap (type %llu)", qp->d3d_type);
    const bool occl = d3d_type == kQueryOcclusion || d3d_type == kQueryBinaryOcclusion;
    if ((occl && qp->d3d_type != 0) || (d3d_type == kQueryPipelineStats && qp->d3d_type != 2) ||
        (!occl && d3d_type != kQueryPipelineStats))
        stop_close("query type %llu on a heap of type %llu", d3d_type, qp->d3d_type);
    const uint32_t qslot = (d3d_type == kQueryPipelineStats) ? 1u : 0u;
    const char* qtype = (qslot == 1u) ? "pipeline_stats" : "occlusion";
    const VkQueryControlFlags flags = d3d_type == kQueryOcclusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0;
    if (occl) {
        for (auto& q : open_queries_[0]) {
            if (q.vk_active) {
                DIAG(gpu_query_truncated, "reason=nested_begin type=%s index=%u inner=%u", qtype, q.index, index);
                if (q.deferred_begin) {
                    if (!cb_open_)
                        ensure_cb_open();
                    record_cmd(vkCmdBeginQuery, q.pool, q.index, q.flags);
                    record_cmd(vkCmdEndQuery, q.pool, q.index);
                    q.deferred_begin = false;
                } else {
                    if (!q.began_in_rendering && rendering_)
                        end_rendering();
                    record_cmd(vkCmdEndQuery, q.pool, q.index);
                }
                q.vk_active = false;
                q.began_in_rendering = false;
            }
        }
        if (can_hoist_query_reset(qp->pool, index)) {
            queue_seg_query_reset(qp->pool, index);
            mark_query_range_touched(qp->pool, index, 1u);
        } else {
            end_rendering();
            flush_pending_clears();
            ensure_cb_open();
            if (seg_entry_owed_ & kDomTransfer)
                settle_owed_dependency(ConsumerInfo{.domains = kDomTransfer});
            record_cmd(vkCmdResetQueryPool, qp->pool, index, 1);
            mark_query_range_touched(qp->pool, index, 1u);
        }
        // Defer vkCmdBeginQuery until the first draw inside dynamic rendering so consecutive
        // BeginQuery -> Draw -> EndQuery brackets share a single render pass without attachment barriers
        // (VUID-vkCmdEndRendering-None-06999 / VUID-vkCmdEndQuery-None-07007).
        open_queries_[0].push_back({qp->pool, index, flags, true, true, false});
        ++active_queries_;
    } else {
        end_rendering();
        flush_pending_clears();
        ensure_cb_open();
        if (seg_entry_owed_ & kDomTransfer)
            settle_owed_dependency(ConsumerInfo{.domains = kDomTransfer});
        for (auto& q : open_queries_[1]) {
            if (q.vk_active) {
                DIAG(gpu_query_truncated, "reason=nested_begin type=%s index=%u inner=%u", qtype, q.index, index);
                record_cmd(vkCmdEndQuery, q.pool, q.index);
                q.vk_active = false;
            }
        }
        record_cmd(vkCmdResetQueryPool, qp->pool, index, 1);
        mark_query_range_touched(qp->pool, index, 1u);
        record_cmd(vkCmdBeginQuery, qp->pool, index, flags);
        open_queries_[1].push_back({qp->pool, index, flags, true, false, false});
        ++active_queries_;
        ++statistics_queries_;
    }
    finish_work_op(CmdOp::BeginQuery, this_op);
}

void Translator::cmd_end_query(QueryPool* qp, uint32_t d3d_type, uint32_t index) {
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const uint32_t this_op =
        prepare_work_op(CmdOp::EndQuery, needs_graphics(CmdOp::EndQuery), classify_consumer(CmdOp::EndQuery));
    retain(qp);
    if (index >= qp->count)
        stop_close("query index %llu outside a heap of %llu", index, qp->count);
    if (d3d_type == kQueryTimestamp) {
        if (qp->d3d_type != 1)
            stop_close("BeginQuery on a timestamp, or a timestamp on a non-timestamp heap (type %llu)", qp->d3d_type);
        if (can_hoist_query_reset(qp->pool, index)) {
            queue_seg_query_reset(qp->pool, index);
            mark_query_range_touched(qp->pool, index, 1u);
            ensure_cb_open();
        } else {
            end_rendering();
            flush_pending_clears();
            ensure_cb_open();
            if (seg_entry_owed_ & kDomTransfer)
                settle_owed_dependency(ConsumerInfo{.domains = kDomTransfer});
            record_cmd(vkCmdResetQueryPool, qp->pool, index, 1);
            mark_query_range_touched(qp->pool, index, 1u);
        }
        record_cmd(vkCmdWriteTimestamp2, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp->pool, index);
    } else {
        const uint32_t qslot = (qp->d3d_type == 2) ? 1u : 0u;
        if (qslot == 1u) {
            end_rendering();
            flush_pending_clears();
            ensure_cb_open();
            if (seg_entry_owed_ & kDomTransfer)
                settle_owed_dependency(ConsumerInfo{.domains = kDomTransfer});
        }
        auto& list = open_queries_[qslot];
        for (size_t i = list.size(); i > 0; --i) {
            auto& q = list[i - 1];
            if (q.pool == qp->pool && q.index == index) {
                if (q.vk_active) {
                    if (q.deferred_begin) {
                        ensure_cb_open();
                        record_cmd(vkCmdBeginQuery, q.pool, q.index, q.flags);
                        record_cmd(vkCmdEndQuery, q.pool, q.index);
                    } else {
                        if (!q.began_in_rendering && rendering_)
                            end_rendering();
                        ensure_cb_open();
                        record_cmd(vkCmdEndQuery, q.pool, q.index);
                    }
                }
                list.erase(list.begin() + ptrdiff_t(i - 1));
                break;
            }
        }
        if (active_queries_)
            --active_queries_;
        if (qp->d3d_type == 2 && statistics_queries_)
            --statistics_queries_;
    }
    finish_work_op(CmdOp::EndQuery, this_op);
}

void Translator::cmd_resolve_query(QueryPool* qp, uint32_t /*d3d_type*/, uint32_t start, uint32_t count,
                                   uint64_t dst_va) {
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const uint32_t this_op = prepare_work_op(CmdOp::ResolveQueryData, needs_graphics(CmdOp::ResolveQueryData),
                                             classify_consumer(CmdOp::ResolveQueryData));
    flush_pending_clears();
    sync_before_copy_if_needed();
    retain(qp);
    if (uint64_t(start) + count > qp->count)
        stop_close("ResolveQueryData of queries %llu+%llu outside a heap of %llu", start, count, qp->count);
    mark_query_range_touched(qp->pool, start, count);
    const uint64_t stride = qp->d3d_type == 2 ? 0x58 : 8;
    note_same_cl_guest_write(dst_va, stride * count);
    check_frame_suffix_gpu_write_if_checking(dst_va, stride * count, "ResolveQueryData");
    const memory::GpuSpan dst = resolve(dst_va, stride * count, /*for_read=*/false);
    record_cmd(vkCmdCopyQueryPoolResults, qp->pool, start, count, dst.buffer, dst.offset, stride,
               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    unbarriered_prods_ |= kProdTransfer;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_seg_meta_.wrote_storage = true;
        inv_record_write_cold(dst.device_address, stride * count, kProdTransfer);
    }
    host_write_follows();
    crumb(CmdOp::ResolveQueryData);
    finish_work_op(CmdOp::ResolveQueryData, this_op);
}

void Translator::cmd_write_dword(const CmdWriteDword& c) {
    const bool host_marker = ctx_.is_host_marker_cell(c.address);
    if (!host_marker) {
        flush_cs_run_if_active();
        flush_indirect_draw_run_if_active();
    }
    const ConsumerInfo ci =
        host_marker ? ConsumerInfo{.domains = 0, .defer_barrier = true} : classify_consumer(CmdOp::WriteDword);
    const uint32_t this_op = prepare_work_op(CmdOp::WriteDword, false, ci, nullptr, nullptr, nullptr, host_marker);
    note_pool_buffer_write_if_checking(c.address, "WriteDword");
    write_dword(&c);
    finish_work_op(CmdOp::WriteDword, this_op, /*record_card_work=*/!host_marker);
}

void Translator::cmd_write_qword(const CmdWriteQword& c) {
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const bool sync_cell_noop = ctx_.sync_cell_index(c.address) >= 0 && c.mode == 0;
    const ConsumerInfo ci =
        sync_cell_noop ? ConsumerInfo{.domains = 0, .defer_barrier = true} : classify_consumer(kCmdOpWriteQword);
    const uint32_t this_op = prepare_work_op(kCmdOpWriteQword, false, ci);
    note_pool_buffer_write_if_checking(c.address, "WriteQword");
    write_qword(&c);
    finish_work_op(kCmdOpWriteQword, this_op, /*record_card_work=*/!sync_cell_noop);
}

void Translator::cmd_write_timestamp(const CmdWriteTimestamp& c) {
    flush_cs_run_if_active();
    flush_indirect_draw_run_if_active();
    const uint32_t this_op = prepare_work_op(CmdOp::WriteTimestamp, false, classify_consumer(CmdOp::WriteTimestamp));
    write_timestamp(&c);
    finish_work_op(CmdOp::WriteTimestamp, this_op);
}

void Translator::cmd_wait_memory(const CmdWaitMemory& c) {
    flush_cs_run_if_active();
    const uint32_t this_op = prepare_work_op(CmdOp::WaitMemory, false, classify_consumer(CmdOp::WaitMemory));
    if (c.selector != 7)
        stop_close("list slot 74 with comparison selector %llu at 0x%llx (only 7 is read)", c.selector, c.address);
    if (c.flags > 1u)
        stop_close("list slot 74 with flag %llu at 0x%llx (only 0 and 1 are read)", c.flags, c.address);
    const int32_t wait_cell_idx = ctx_.sync_cell_index(c.address);
    const bool known_sync = wait_cell_idx >= 0 || ctx_.is_frame_flag_cell(c.address);
    if (!known_sync) {
        const memory::Classification cls = ctx_.gpu_memory().classification_of(c.address);
        if (cls.row != memory::Row::Shared && cls.row != memory::Row::CpuHeap)
            stop_close("list slot 74 waits on 0x%llx, which is not CPU-coherent memory (row %llu)", c.address,
                       unsigned(cls.row));
    }
    if (seg_has_work_ || !rec_->segments[seg_idx_].signals.empty() || !rec_->segments[seg_idx_].rt_ops.empty() ||
        !rec_->segments[seg_idx_].dlss_evals.empty() || !rec_->segments[seg_idx_].dlss_nr_evals.empty() ||
        !rec_->segments[seg_idx_].dlss_rr_commits.empty() ||
        !rec_->segments[seg_idx_].dlss_rr_pre_transp_commits.empty())
        split_segment(false);
    const uint64_t wait_cell_gen = wait_cell_idx >= 0 ? ctx_.sync_cell_generation(uint32_t(wait_cell_idx)) : 0ull;
    rec_->segments[seg_idx_].waits.push_back({c.address, c.datum, wait_cell_idx, wait_cell_gen});
    finish_work_op(CmdOp::WaitMemory, this_op);
}

void Translator::cmd_list_config_sync(bool is_131, const uint64_t q[4]) {
    flush_cs_run_if_active();
    any_commands_ = true;
    ensure_recording_started();
    if (is_131)
        std::memcpy(st_.config_131, q, 32);
    else
        std::memcpy(st_.config_132, q, 32);
    // P1-02 + S9: GDK SyncTopOfPipeX (slot 131) / SyncBottomOfPipeX (slot 132): flush deferred clears and
    // depth-twin writebacks, then emit a full memory dependency covering all memory accesses (including uniform
    // reads and native acceleration-structure accesses). Duplicate back-to-back sync points with zero intervening
    // work and no pending alias handoffs elide cleanly.
    end_rendering();
    flush_pending_clears();
    flush_pending_twins(TwinFlush::kSyncPoint);
    if (!conservative_barriers_ && all_synced_no_work() && pending_handoff_images_.empty()) {
        ++tel_coalesced_;
        return;
    }
    full_dependency_now();
}

} // namespace xlat_detail

using namespace xlat_detail;

// ============================================================================
// DirectRecorder GPU work command wrappers
// ============================================================================

void DirectRecorder::cmd_draw_instanced(uint32_t v, uint32_t i, uint32_t sv, uint32_t si) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(0, "cmd_draw_instanced");
    if (__builtin_expect(census::enabled(), 0))
        impl_->census_draw();
    impl_->cmd_draw_instanced(v, i, sv, si);
}
void DirectRecorder::cmd_draw_indexed(uint32_t n, uint32_t i, uint32_t si, int32_t bv, uint32_t st) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(0, "cmd_draw_indexed");
    if (__builtin_expect(census::enabled(), 0))
        impl_->census_draw();
    impl_->cmd_draw_indexed(n, i, si, bv, st);
}
void DirectRecorder::cmd_dispatch(uint32_t slot, uint32_t x, uint32_t y, uint32_t z, uint32_t word) {
    const bool split = Translator::split_geometry_on_hook();
    if (__builtin_expect(split, 0))
        impl_->split_before_op(1, "cmd_dispatch");
    const bool nvp = Translator::nvp_dispatch_on();
    if (__builtin_expect(nvp, 0))
        impl_->nvp_dispatch_begin();
    impl_->cmd_dispatch(slot, x, y, z, word);
    if (__builtin_expect(nvp, 0))
        impl_->nvp_dispatch_end();
    if (__builtin_expect(split, 0))
        impl_->split_after_dispatch();
}
void DirectRecorder::cmd_execute_indirect(const CmdExecuteIndirect& c) {
    // split geometry: an indirect dispatch counts as a dispatch (it may be the culling that writes the arguments)
    const bool split = Translator::split_geometry_on_hook();
    const bool dispatch = split && impl_->split_ei_is_dispatch(c);
    if (__builtin_expect(split, 0))
        impl_->split_before_op(dispatch ? 1 : 0, "cmd_execute_indirect");
    const bool nvp = Translator::nvp_dispatch_on() && impl_->split_ei_is_dispatch(c);
    if (__builtin_expect(nvp, 0))
        impl_->nvp_dispatch_begin();
    if (__builtin_expect(census::enabled(), 0) && !impl_->split_ei_is_dispatch(c))
        impl_->census_draw(); // gate 67 (an indirect dispatch is censused where its pipeline is bound)
    impl_->cmd_execute_indirect(c);
    if (__builtin_expect(nvp, 0))
        impl_->nvp_dispatch_end();
    if (__builtin_expect(dispatch, 0))
        impl_->split_after_dispatch();
}
void DirectRecorder::cmd_dispatch_mesh(uint32_t x, uint32_t y, uint32_t z) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(0, "cmd_dispatch_mesh");
    if (__builtin_expect(census::enabled(), 0))
        impl_->census_draw();
    impl_->cmd_dispatch_mesh(x, y, z);
}
void DirectRecorder::cmd_clear_rtv(const CmdClearRtv& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_clear_rtv");
    impl_->cmd_clear_rtv(c);
}
void DirectRecorder::cmd_clear_dsv(const CmdClearDsv& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_clear_dsv");
    impl_->cmd_clear_dsv(c);
}
void DirectRecorder::cmd_copy_buffer_region(uint64_t dst_va, uint64_t src_va, uint64_t bytes) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_copy_buffer_region");
    impl_->cmd_copy_buffer_region(dst_va, src_va, bytes);
}
void DirectRecorder::cmd_copy_buffer_image(bool to_image, const CmdCopyBufferImage& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_copy_buffer_image");
    impl_->cmd_copy_buffer_image(to_image, c);
}
void DirectRecorder::cmd_copy_image(const CmdCopyImage& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_copy_image");
    impl_->cmd_copy_image(c);
}
void DirectRecorder::cmd_copy_memory(uint64_t dst_va, uint64_t src_va, uint64_t bytes, uint32_t flags,
                                     uint64_t caller) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_copy_memory");
    impl_->cmd_copy_memory(dst_va, src_va, bytes, flags, caller);
}
void DirectRecorder::cmd_texture_readback(Image* img, std::shared_ptr<textures::TextureReadbackBuffer> handoff,
                                          uint64_t handoff_gen, uint32_t mip_mask, uint64_t src_offset,
                                          uint64_t caller) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_texture_readback");
    impl_->cmd_texture_readback(img, std::move(handoff), handoff_gen, mip_mask, src_offset, caller);
}
void DirectRecorder::cmd_copy_back(uint64_t va, uint64_t bytes) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_copy_back");
    impl_->cmd_copy_back(va, bytes);
}
void DirectRecorder::cmd_begin_query(QueryPool* pool, uint32_t d3d_type, uint32_t index) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_begin_query");
    impl_->cmd_begin_query(pool, d3d_type, index);
}
void DirectRecorder::cmd_end_query(QueryPool* pool, uint32_t d3d_type, uint32_t index) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_end_query");
    impl_->cmd_end_query(pool, d3d_type, index);
}
void DirectRecorder::cmd_resolve_query(QueryPool* pool, uint32_t d3d_type, uint32_t start, uint32_t count,
                                       uint64_t dst_va) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_resolve_query");
    impl_->cmd_resolve_query(pool, d3d_type, start, count, dst_va);
}
void DirectRecorder::cmd_write_dword(const CmdWriteDword& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_write_dword");
    impl_->cmd_write_dword(c);
}
void DirectRecorder::cmd_write_qword(const CmdWriteQword& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_write_qword");
    impl_->cmd_write_qword(c);
}
void DirectRecorder::cmd_write_timestamp(const CmdWriteTimestamp& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_write_timestamp");
    impl_->cmd_write_timestamp(c);
}
void DirectRecorder::cmd_wait_memory(const CmdWaitMemory& c) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_wait_memory");
    impl_->cmd_wait_memory(c);
}
void DirectRecorder::cmd_list_config_sync(bool is_131, const uint64_t q[4]) {
    if (__builtin_expect(Translator::split_geometry_on_hook(), 0))
        impl_->split_before_op(2, "cmd_list_config_sync");
    impl_->cmd_list_config_sync(is_131, q);
}

bool op_does_card_work(uint8_t op) {
    return kCardWork[op] != 0;
}

} // namespace host::gfx
