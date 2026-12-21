#include "gfx/vk_translate_internal.h"

// Guest barrier ingestion, D3D12 resource-state mapping, consumer classification, buffer-span resolution, and
// ExecuteIndirect disjointness tracking.

namespace host::gfx::xlat_detail {

// Maps standard D3D12_RESOURCE_STATES bitmasks to exact Vulkan sync2 stage and access flags.
// Returns false on COMMON (0) or any unrecognized/unsupported state bit so the caller falls back safely.
bool map_d3d12_state(uint32_t state, bool is_src, bool compute_family, bool native_rt, VkPipelineStageFlags2& out_stage,
                     VkAccessFlags2& out_access) noexcept {
    constexpr uint32_t kKnownStates =
        0x1u | 0x2u | 0x4u | 0x8u | 0x10u | 0x20u | 0x40u | 0x80u | 0x200u | 0x400u | 0x800u | 0x1000u | 0x2000u;
    if (state == 0u || (state & ~kKnownStates) != 0u)
        return false;
    const VkAccessFlags2 rt_read = (!is_src && native_rt) ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR : 0ull;
    VkPipelineStageFlags2 st = 0;
    VkAccessFlags2 ac = 0;
    if (state & 0x1u) { // VERTEX_AND_CONSTANT_BUFFER
        st |= compute_family ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                             : (VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | kGraphicsShaderStages |
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        if (!is_src)
            ac |= (compute_family ? 0ull : VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT) | VK_ACCESS_2_UNIFORM_READ_BIT |
                  VK_ACCESS_2_SHADER_READ_BIT;
    }
    if (state & 0x2u) { // INDEX_BUFFER
        if (!compute_family) {
            st |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
            if (!is_src)
                ac |= VK_ACCESS_2_INDEX_READ_BIT;
        }
    }
    if (state & 0x4u) { // RENDER_TARGET
        if (!compute_family) {
            st |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            if (is_src) {
                ac |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            } else {
                // Entering RENDER_TARGET may execute ClearRenderTargetView via vkCmdClearColorImage.
                st |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
                ac |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT;
            }
        }
    }
    if (state & 0x8u) { // UNORDERED_ACCESS
        st |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        if (!compute_family)
            st |= kGraphicsShaderStages;
        ac |= is_src ? VK_ACCESS_2_SHADER_WRITE_BIT
                     : (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | rt_read);
    }
    if (state & 0x10u) { // DEPTH_WRITE
        if (!compute_family) {
            st |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            ac |=
                is_src
                    ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                    : (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        }
    }
    if (state & 0x20u) { // DEPTH_READ
        if (!compute_family) {
            st |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            if (!is_src)
                ac |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        }
    }
    if (state & 0x40u) { // NON_PIXEL_SHADER_RESOURCE
        st |= compute_family
                  ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                  : (VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        if (!is_src)
            ac |= VK_ACCESS_2_SHADER_READ_BIT | rt_read;
    }
    if (state & 0x80u) { // PIXEL_SHADER_RESOURCE
        if (!compute_family) {
            st |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            if (!is_src)
                ac |= VK_ACCESS_2_SHADER_READ_BIT | rt_read;
        }
    }
    if (state & 0x200u) { // INDIRECT_ARGUMENT / PREDICATION
        st |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        if (!is_src)
            ac |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    }
    if (state & 0x400u) { // COPY_DEST
        st |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        ac |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (state & 0x800u) { // COPY_SOURCE
        st |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        if (!is_src)
            ac |= VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    if (state & 0x1000u) { // RESOLVE_DEST
        st |= VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        ac |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    if (state & 0x2000u) { // RESOLVE_SOURCE
        st |= VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        if (!is_src)
            ac |= VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    if (st == 0)
        return false;
    sanitize_for_queue(st, ac, compute_family);
    out_stage = st;
    out_access = ac;
    return true;
}

ConsumerInfo Translator::classify_consumer(CmdOp op, const DecodedIndirect* ind) const noexcept {
    ConsumerInfo ci{};
    if (op == kCmdOpDlssEvaluate || op == kCmdOpDlssRrCapture) {
        // NGX DLSS SR/RR/NR and RR/FG capture helpers touch compute/graphics/attachment/transfer stages (never guest
        // DRAW_INDIRECT buffers) and emit their own narrowed fallback pre-barriers when `!pb_.pending`. Avoiding
        // `force_full` eliminates the per-frame `ALL_COMMANDS | MEMORY_READ|MEMORY_WRITE` global stall and FE WFI
        // while keeping every producer->consumer domain 100% covered.
        ci.domains = kDomAll & uint8_t(~kDomIndirect);
        ci.force_full = capturing_;
        return ci;
    }
    if (op == kCmdOpRtLocalShadowUnpack) {
        // RT local shadow unpack reads/writes guest images strictly in COMPUTE_SHADER (its internal TRANSFER +
        // DRAW_INDIRECT operates exclusively on private host counters) and splits the segment afterward.
        ci.domains = kDomCompute | kDomTransfer;
        ci.force_full = capturing_;
        return ci;
    }
    if (op == kCmdOpWriteQword) {
        ci.domains = kDomTransfer;
        return ci;
    }
    switch (op) {
    case CmdOp::Dispatch:
        if (capturing_) {
            ci.domains = kDomAll;
            ci.force_full = true;
        } else {
            ci.domains = kDomCompute;
            ci.compute_only_dispatch = true;
        }
        return ci;
    case CmdOp::ExecuteIndirect: {
        if (capturing_) {
            ci.domains = kDomAll;
            ci.force_full = true;
            return ci;
        }
        uint32_t arg_type = 0;
        bool ok = false;
        if (ind) {
            ok = ind->valid_single_arg;
            arg_type = ind->arg_type;
        }
        if (ok) {
            if (arg_type == 2u || arg_type == 0x69u) {
                ci.domains = kDomCompute | kDomIndirect;
                return ci;
            }
            if (arg_type == 10u) {
                ci.domains = kDomGfxShader | kDomAttachment | kDomIndirect;
                return ci;
            }
            if (arg_type == 0u || arg_type == 1u) {
                ci.domains = kDomGfxShader | kDomAttachment | kDomVertexInput | kDomIndirect;
                return ci;
            }
        }
        ci.domains = kDomAll;
        ci.force_full = true;
        return ci;
    }
    case CmdOp::DrawInstanced:
    case CmdOp::DrawIndexedInstanced:
        ci.domains = kDomGfxShader | kDomAttachment | kDomVertexInput;
        ci.force_full = capturing_;
        return ci;
    case CmdOp::DispatchMesh:
        ci.domains = kDomGfxShader | kDomAttachment;
        ci.force_full = capturing_;
        return ci;
    case CmdOp::ClearRenderTargetView:
    case CmdOp::ClearDepthStencilView:
        // Clears only touch clear/attachment domains; never clear owed shader/vertex-input/transfer domains!
        ci.domains = kDomClear | kDomAttachment;
        return ci;
    case CmdOp::CopyBufferRegion:
    case CmdOp::CopyBufferToImage:
    case CmdOp::CopyImageToBuffer:
    case CmdOp::CopyImage:
    case CmdOp::CopyMemory:
    case CmdOp::CopyBack:
    case CmdOp::ResolveQueryData:
    case CmdOp::WriteDword:
        ci.domains = kDomTransfer;
        return ci;
    case CmdOp::RtOp:
        // RT acceleration-structure builds run in their own admitted CB (`rt_cb`), which emits its own
        // `rt_build_input_src_stages -> COMPUTE | AS_BUILD` (and `ALL_COMMANDS -> TRANSFER` for postbuild writes).
        // Settle prior `seg->cmd` work onto compute/transfer domains without forcing an `ALL_COMMANDS` drain or
        // `DRAW_INDIRECT` FE WFI.
        ci.domains = kDomCompute | kDomTransfer;
        ci.force_full = capturing_;
        return ci;
    case CmdOp::WriteTimestamp:
    case CmdOp::BeginQuery:
    case CmdOp::EndQuery:
    case CmdOp::WaitMemory:
        // Queries/timestamps/waits do not consume guest memory directly; keep any pending guest barrier alive until
        // the following memory-accessing command (or split_segment() for WaitMemory) instead of forcing a full drain.
        ci.domains = 0;
        ci.defer_barrier = true;
        return ci;
    default:
        ci.domains = kDomAll;
        ci.force_full = true;
        return ci;
    }
}

bool Translator::try_resolve_buffer_span(uint64_t va, uint64_t bytes, BackingSpan& out_span, uint64_t& out_base_dev_va,
                                         bool announce, memory::GpuSpan* out_gpu_span, bool* out_announced,
                                         SpanCache* cache) noexcept {
    if (va == 0 || bytes == 0 || bytes > UINT64_MAX - va)
        return false;
    if (g_indirect_span_reuse_enabled && cache && cache->non_aliased && cache->span.buffer && va >= cache->va &&
        va - cache->va <= cache->span.bytes && bytes <= cache->span.bytes - (va - cache->va)) {
        const uint64_t delta = va - cache->va;
        memory::GpuSpan s = cache->span;
        s.offset += delta;
        s.device_address += delta;
        s.bytes -= delta;
        const uint64_t backing_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.buffer));
        out_span = BackingSpan::buffer(backing_id, s.offset, bytes, false);
        out_base_dev_va = (s.device_address >= s.offset) ? (s.device_address - s.offset) : 0;
        if (out_gpu_span)
            *out_gpu_span = s;
        if (out_announced)
            *out_announced = true; // Shared/CpuHeap: note_address_view is a no-op
        return true;
    }
    const uint64_t last_va = va + bytes - 1u;
    const bool same_page = (va >> 12) == (last_va >> 12);
    const memory::Classification cls0 = ctx_.gpu_memory().classification_of(va);
    const memory::Classification cls1 = same_page ? cls0 : ctx_.gpu_memory().classification_of(last_va);
    // Reject non-GPU, frame-source, streaming-arena aliases, and VideoOnly / RT-pool ranges: MapPhysicalPages and
    // RtPooledBuffer can alias distinct guest VAs or distinct VkBuffer handles onto the same VkDeviceMemory.
    if (cls0.row == memory::Row::NotGpu || cls0.row == memory::Row::FrameSource || cls0.row == memory::Row::VideoOnly ||
        cls1.row == memory::Row::NotGpu || cls1.row == memory::Row::FrameSource || cls1.row == memory::Row::VideoOnly)
        return false;
    if (cls0.arena_alias || cls1.arena_alias || cls0.arena_cpu_view || cls1.arena_cpu_view ||
        ctx_.gpu_memory().is_committed_pool_va(va) || (!same_page && ctx_.gpu_memory().is_committed_pool_va(last_va)))
        return false;
    (void)announce;
    const memory::GpuSpan s = ctx_.gpu_memory().resolve(va, bytes);
    if (!s.buffer || s.bytes < bytes || s.row == memory::Row::VideoOnly)
        return false;
    const uint64_t backing_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.buffer));
    if (backing_id == kGlobalBacking)
        return false;
    const bool is_shared = (s.row == memory::Row::Shared || s.row == memory::Row::CpuHeap);
    if (cache && is_shared) {
        cache->span = s;
        cache->va = va;
        cache->non_aliased = true;
    }
    out_span = BackingSpan::buffer(backing_id, s.offset, bytes, false);
    out_base_dev_va = (s.device_address >= s.offset) ? (s.device_address - s.offset) : 0;
    if (out_gpu_span)
        *out_gpu_span = s;
    if (out_announced)
        *out_announced = true;
    return true;
}

// A barrier's buffer range as one backing span (a range never resolves to more than one VkBuffer).
// Non-aliased Row::Shared / Row::CpuHeap ranges resolve to exact (VkBuffer, offset, size) spans in
// kBackingDomainNormal; contiguous Row::VideoOnly / committed RT-pool ranges and streaming arena_alias ranges resolve
// to their isolated domain spans (disjoint from kBackingDomainNormal, conservatively aliasing within their own domain)
// while `try_resolve_buffer_span` continues rejecting them so ExecuteIndirect reads on those domains fail closed.
bool Translator::resolve_barrier_span(uint64_t va, uint64_t bytes, BackingSpan& out_span) noexcept {
    if (va == 0 || bytes == 0 || bytes > UINT64_MAX - va)
        return false;
    SpanCache* cache = nullptr;
    for (SpanCache& c : barrier_span_)
        if (c.non_aliased && c.span.buffer && va >= c.va && va - c.va <= c.span.bytes &&
            bytes <= c.span.bytes - (va - c.va)) {
            cache = &c; // try_resolve_buffer_span takes the hit
            break;
        }
    if (!cache) // a miss fills the next entry when the backing is Shared/CpuHeap
        cache = &barrier_span_[barrier_span_next_++ % kBarrierSpanCaches];
    uint64_t base_dev_va = 0;
    if (try_resolve_buffer_span(va, bytes, out_span, base_dev_va, false, nullptr, nullptr, cache))
        return true;
    auto& gm = ctx_.gpu_memory();
    if (gm.is_committed_pool_va(va)) {
        const memory::GpuSpan s = gm.try_resolve(va, bytes);
        if (s.buffer && s.bytes >= bytes && s.row == memory::Row::VideoOnly) {
            out_span = BackingSpan::video_only_pool();
            return true;
        }
    }
    const memory::Classification cls0 = gm.classification_of(va);
    if (cls0.row == memory::Row::VideoOnly) {
        const uint64_t rem = gm.bytes_to_range_end(va);
        if (rem != UINT64_MAX && rem >= bytes) {
            out_span = BackingSpan::video_only_pool();
            return true;
        }
    }
    if (cls0.arena_alias && !cls0.arena_cpu_view) {
        const uint64_t rem = gm.bytes_to_range_end(va);
        if (rem != UINT64_MAX && rem >= bytes) {
            out_span = BackingSpan::arena_alias_pool();
            return true;
        }
    }
    return false;
}
void Translator::cmd_barrier(const CmdBarrier& barrier) {
    any_commands_ = true;
    ensure_recording_started();
    const CmdBarrier* c = &barrier;
    const CmdBarrierKind bkind = unpack_cmd_barrier_kind(c->aux);
    const CmdBarrierResKind rkind = unpack_cmd_barrier_res_kind(c->aux);
    const bool has_extent = (c->aux & kCmdBarrierFlagHasExtent) != 0;
    if (bkind != CmdBarrierKind::EnhancedBuffer || pending_twin_count_ != 0) {
        flush_cs_run_if_active();
        if (__builtin_expect(pending_twin_count_ != 0, 0))
            note_barrier_for_pending_twins(c);
    }

    switch (bkind) {
    case CmdBarrierKind::LegacyUav:
        if (rkind == CmdBarrierResKind::Null)
            ++census_.legacy_uav_null;
        else if (rkind == CmdBarrierResKind::Buffer)
            ++census_.legacy_uav_buffer;
        else if (rkind == CmdBarrierResKind::Image || rkind == CmdBarrierResKind::Aliased)
            ++census_.legacy_uav_image;
        else
            ++census_.legacy_uav_other;
        break;
    case CmdBarrierKind::LegacyTransition:
        ++census_.legacy_transition_buffer;
        break;
    case CmdBarrierKind::LegacyAliasing:
        ++census_.legacy_aliasing;
        break;
    case CmdBarrierKind::EnhancedGlobal:
        ++census_.enhanced_global;
        break;
    case CmdBarrierKind::EnhancedBuffer:
        ++census_.enhanced_buffer;
        break;
    }

    if (bkind == CmdBarrierKind::EnhancedBuffer) {
        const bool is_split = ((c->sync_before & kEnhSyncSplit) != 0u) || ((c->sync_after & kEnhSyncSplit) != 0u);
        const bool unknown_bits = ((c->sync_before & ~(kEnhSyncKnown | kEnhSyncSplit)) != 0u) ||
                                  ((c->sync_after & ~(kEnhSyncKnown | kEnhSyncSplit)) != 0u) ||
                                  ((c->access_before & ~kEnhAccessKnown) != 0u) ||
                                  ((c->access_after & ~kEnhAccessKnown) != 0u);
        // D3D12_BARRIER_ACCESS_NO_ACCESS with non-NONE sync is a canonical execution-only barrier (e.g. WAR
        // SyncBefore=EXECUTE_INDIRECT|DRAW|ALL, AccessBefore=NO_ACCESS -> COMPUTE/UAV or RAW
        // SyncAfter=EXECUTE_INDIRECT, AccessAfter=NO_ACCESS); only SYNC_NONE excludes indirect ordering.
        const bool after_has_sync_indirect = (c->sync_after & kEnhSyncIndirect) != 0u;
        const bool after_has_access_indirect =
            (c->access_after == 0u) || ((c->access_after & (kEnhAccessIndirect | kEnhAccessNoAccess)) != 0u);
        const bool after_may_indirect = after_has_sync_indirect && after_has_access_indirect;
        const bool before_has_sync_indirect = (c->sync_before & kEnhSyncIndirect) != 0u;
        const bool before_has_access_indirect =
            (c->access_before == 0u) || ((c->access_before & (kEnhAccessIndirect | kEnhAccessNoAccess)) != 0u);
        const bool before_may_indirect =
            is_split || unknown_bits ||
            (tight_indirect_barriers_ ? (before_has_sync_indirect && before_has_access_indirect)
                                      : before_has_sync_indirect);
        // When B3a (tight_indirect_barriers_) skips adding non-indirect buffer spans to pb_.buffers /
        // deferred_indirect_ranges_, keep any barrier that can genuinely complete a 2-step write->indirect chain
        // (or an acquire paired with a prior dropped release), while still dropping strictly read->read barriers when
        // no prior write is pending or deferred and zero-write acquires at clean segment entry.
        const bool keep_for_deferred_ind =
            tight_indirect_barriers_ &&
            enh_barrier_keep_for_deferred_indirect(c->sync_before, c->sync_after, c->access_before, c->access_after,
                                                   after_may_indirect, pb_.pending, deferred_indirect_prods_,
                                                   unbarriered_prods_);
        const bool may_order_indirect_reads = !tight_indirect_barriers_ || before_may_indirect;
        if (indirect_read_since_barrier_ && may_order_indirect_reads)
            flush_cs_run_if_active(); // any dependency emitted for the held work can retire earlier indirect reads
        const bool war_for_noop = indirect_read_since_barrier_ && may_order_indirect_reads;
        if (!is_split && !unknown_bits && !keep_for_deferred_ind &&
            is_enh_barrier_noop(c->sync_before, c->sync_after, c->access_before, c->access_after, war_for_noop)) {
            ++tel_coalesced_;
            return;
        }
        // A buffer barrier already discarded by the synchronization classifier has no work to order or record.
        // Materialize held dispatches only when this barrier can contribute a dependency before the next launch.
        flush_cs_run_if_active();
        if (pb_.pending)
            ++tel_coalesced_;
        pb_.pending = true;
        pb_.has_enhanced_buffer = true;
        if (__builtin_expect(uav_barrier_elision_, 1) &&
            (c->access_before == 0u || (c->access_before & ~kEnhAccessReadOnly) != 0u))
            pb_uav_has_write_src_ = true;
        if (is_split) {
            pb_.enh_src_has_indirect = true;
            pb_.has_generic = true;
            pb_.indirect_affected = true;
            pb_.enh_had_split = true;
            pb_.dst_domains = kDomAll;
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
            return;
        }
        if (unknown_bits || rkind != CmdBarrierResKind::Buffer || !has_extent || c->address == 0 || c->size == 0) {
            if (before_may_indirect)
                pb_.enh_src_has_indirect = true;
            ++census_.buffer_span_unresolved;
            pb_.has_generic = true;
            pb_.indirect_affected = true;
            pb_.enh_had_unknown_range = true;
            pb_.dst_domains = kDomAll;
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
            return;
        }
        BackingSpan span{};
        if (!resolve_barrier_span(c->address, c->size, span)) {
            if (before_may_indirect)
                pb_.enh_src_has_indirect = true;
            ++census_.buffer_span_unresolved;
            // Under B3a (tight_indirect_barriers_), a valid VideoOnly/rt_pool buffer barrier with !after_may_indirect
            // cannot publish an ExecuteIndirect argument buffer: preserve WAR and fail-closed UAV elision without
            // poisoning Fast Path 1 or forcing a DRAW_INDIRECT FE WFI on unrelated ExecuteIndirect calls.
            if (!tight_indirect_barriers_ || after_may_indirect) {
                pb_.has_generic = true;
                pb_.indirect_affected = true;
                pb_.enh_had_unknown_range = true;
                pb_.dst_domains = kDomAll;
            } else {
                pb_.dst_domains |= map_enh_sync_to_domains(c->sync_after, c->access_after);
            }
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
            return;
        }
        pb_.dst_domains |= map_enh_sync_to_domains(c->sync_after, c->access_after);
        ++census_.buffer_span_resolved;
        ++census_.enh_buf_span_resolved;
        if (before_may_indirect) {
            if (!tight_indirect_barriers_ || !indirect_read_since_barrier_ || indirect_read_spans_overflow_ ||
                indirect_read_spans_.overlaps(span))
                pb_.enh_src_has_indirect = true;
        }
        if (!tight_indirect_barriers_ || after_may_indirect) {
            if (!pb_.add_buf_span(span))
                pb_.enh_had_unknown_range = true;
        }
        // Only non-aliased kBackingDomainNormal ranges satisfy guest_buffer_range_safe(); aliased VideoOnlyPool /
        // ArenaAlias ranges stay fail-closed for compute UAV barrier elision because distinct guest VAs can alias.
        if (__builtin_expect(uav_barrier_elision_, 1)) {
            if (span.domain != kBackingDomainNormal || !pb_uav_guest_ranges_.add(c->address, c->size))
                pb_uav_overflow_ = true;
        }
        return;
    }

    // B3c: Unmaterialized lazy-placed texture enhanced barrier (emitted by d3d12_xs_list.cpp as EnhancedGlobal with
    // rkind == Image; bit 16 aliases kCmdBarrierFlagHasExtent as DISCARD). Non-discard image barriers cannot alias an
    // indirect argument buffer; lazy_discard may reuse aliased heap backing, so it conservatively marks
    // pb_.indirect_affected (and pb_.enh_src_has_indirect when sync_before can include indirect reads).
    if (bkind == CmdBarrierKind::EnhancedGlobal && rkind == CmdBarrierResKind::Image && tight_indirect_barriers_) {
        constexpr uint32_t kCmdBarrierFlagLazyDiscard = kCmdBarrierFlagHasExtent;
        const bool lazy_discard = (c->aux & kCmdBarrierFlagLazyDiscard) != 0u;
        const bool is_split = ((c->sync_before & kEnhSyncSplit) != 0u) || ((c->sync_after & kEnhSyncSplit) != 0u);
        const bool unknown_bits = ((c->sync_before & ~(kEnhSyncKnown | kEnhSyncSplit)) != 0u) ||
                                  ((c->sync_after & ~(kEnhSyncKnown | kEnhSyncSplit)) != 0u) ||
                                  ((c->access_before & ~kEnhAccessKnown) != 0u) ||
                                  ((c->access_after & ~kEnhAccessKnown) != 0u);
        if (!lazy_discard && !is_split && !unknown_bits &&
            is_enh_barrier_noop(c->sync_before, c->sync_after, c->access_before, c->access_after, false)) {
            ++tel_coalesced_;
            return;
        }
        if (pb_.pending)
            ++tel_coalesced_;
        pb_.pending = true;
        pb_.has_image_barrier = true;
        if (lazy_discard) {
            pb_.has_alias_handoff = true;
            pb_.indirect_affected = true;
            pb_.dst_domains = kDomAll;
            if ((c->sync_before & kEnhSyncIndirect) != 0u || is_split || unknown_bits)
                pb_.enh_src_has_indirect = true;
        }
        if (__builtin_expect(uav_barrier_elision_, 1)) {
            if (lazy_discard || c->access_before == 0u || (c->access_before & ~kEnhAccessReadOnly) != 0u)
                pb_uav_has_write_src_ = true;
            pb_uav_overflow_ = true;
        }
        if (is_split) {
            pb_.has_generic = true;
            pb_.enh_had_split = true;
            pb_.dst_domains = kDomAll;
            return;
        }
        if (unknown_bits) {
            pb_.has_generic = true;
            pb_.dst_domains = kDomAll;
            return;
        }
        pb_.has_enhanced_texture = true;
        if (!lazy_discard)
            pb_.dst_domains |= map_enh_sync_to_domains(c->sync_after, c->access_after);
        return;
    }

    if (pb_.pending)
        ++tel_coalesced_;
    pb_.pending = true;
    pb_.dst_domains = kDomAll;
    if (__builtin_expect(uav_barrier_elision_, 1))
        pb_uav_has_write_src_ = true;
    if (bkind == CmdBarrierKind::LegacyUav) {
        pb_.has_uav = true;
        if (rkind == CmdBarrierResKind::Image) {
            // Non-aliased VkImage UAV barrier cannot target an indirect argument VkBuffer; CmdBarrier carries no
            // Image*, so mark pb_uav_overflow_ conservatively when compute-barrier deferral is enabled.
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
        } else if (rkind == CmdBarrierResKind::Buffer && has_extent && c->address != 0 && c->size != 0) {
            if (BackingSpan span{}; resolve_barrier_span(c->address, c->size, span)) {
                ++census_.buffer_span_resolved;
                pb_.add_buf_span(span);
                if (!tight_indirect_barriers_ || !indirect_read_since_barrier_ || indirect_read_spans_overflow_ ||
                    indirect_read_spans_.overlaps(span))
                    pb_.enh_src_has_indirect = true;
                // Only non-aliased kBackingDomainNormal ranges satisfy guest_buffer_range_safe().
                if (__builtin_expect(uav_barrier_elision_, 1)) {
                    if (span.domain != kBackingDomainNormal || !pb_uav_guest_ranges_.add(c->address, c->size))
                        pb_uav_overflow_ = true;
                }
            } else {
                ++census_.buffer_span_unresolved;
                pb_.indirect_affected = true;
                pb_.enh_src_has_indirect = true;
                if (__builtin_expect(uav_barrier_elision_, 1))
                    pb_uav_overflow_ = true;
            }
        } else if (rkind == CmdBarrierResKind::Null) {
            pb_.has_wildcard_uav = true;
            pb_.indirect_affected = true;
            pb_.enh_src_has_indirect = true;
        } else {
            pb_.indirect_affected = true;
            pb_.enh_src_has_indirect = true;
            if (__builtin_expect(uav_barrier_elision_, 1))
                pb_uav_overflow_ = true;
        }
        return;
    }
    if (bkind == CmdBarrierKind::LegacyAliasing) {
        pb_.force_full = true;
        pb_.indirect_affected = true;
        return;
    }
    if (bkind == CmdBarrierKind::EnhancedGlobal) {
        pb_.has_enhanced_global = true;
        pb_.has_generic = true;
        pb_.indirect_affected = true;
        const bool before_has_access_indirect =
            (c->access_before == 0u) || ((c->access_before & (kEnhAccessIndirect | kEnhAccessNoAccess)) != 0u);
        if ((c->sync_before & kEnhSyncSplit) != 0u || (c->sync_before & ~kEnhSyncKnown) != 0u ||
            (c->access_before & ~kEnhAccessKnown) != 0u ||
            ((c->sync_before & kEnhSyncIndirect) != 0u && (!tight_indirect_barriers_ || before_has_access_indirect)))
            pb_.enh_src_has_indirect = true;
        return;
    }
    // Legacy buffer transition (split barriers with non-zero flags route to generic producer->consumer path).
    bool legacy_src_mapped = false;
    if (bkind == CmdBarrierKind::LegacyTransition && c->access_before == 0u) {
        VkPipelineStageFlags2 ss = 0, ds = 0;
        VkAccessFlags2 sa = 0, da = 0;
        const bool nrt = ctx_.supports_native_rt();
        legacy_src_mapped = map_d3d12_state(c->sync_before, true, compute_family_, nrt, ss, sa);
        if (legacy_src_mapped && map_d3d12_state(c->sync_after, false, compute_family_, nrt, ds, da)) {
            pb_.has_legacy_transition = true;
            pb_.legacy_src_stage |= ss;
            pb_.legacy_src_access |= sa;
            pb_.legacy_dst_stage |= ds;
            pb_.legacy_dst_access |= da;
            if (c->sync_before & 0x4u)
                pb_.legacy_src_has_rt = true;
            if ((c->sync_after & 0x200u) != 0u) {
                pb_.indirect_affected = true;
            } else if (rkind == CmdBarrierResKind::Buffer && has_extent && c->address != 0 && c->size != 0) {
                if (BackingSpan span{}; resolve_barrier_span(c->address, c->size, span)) {
                    ++census_.buffer_span_resolved;
                    pb_.add_buf_span(span);
                } else {
                    ++census_.buffer_span_unresolved;
                    pb_.indirect_affected = true;
                }
            } else if (rkind != CmdBarrierResKind::Image) {
                pb_.indirect_affected = true;
            }
            return;
        }
    }
    pb_.has_generic = true;
    pb_.indirect_affected = true;
    if (bkind != CmdBarrierKind::LegacyTransition || !legacy_src_mapped || (c->sync_before & 0x200u) != 0u ||
        c->access_before != 0u)
        pb_.enh_src_has_indirect = true;
}

bool Translator::pending_barrier_disjoint_from_indirect(const DecodedIndirect& ind,
                                                        PreResolvedIndirectSpans& out_spans) noexcept {
    if (capturing_ || !pb_.pending)
        return false;
    const CmdExecuteIndirect* c = ind.cmd;
    const uint32_t arg_type = ind.arg_type;
    const uint32_t stride = ind.stride;
    const bool track_enh = pb_.has_enhanced_buffer || pb_.has_enhanced_global;
    const uint32_t elem_bytes = (arg_type == 1u) ? 20u : (arg_type == 0u ? 16u : 12u);
    if ((seg_entry_owed_ & kDomIndirect) != 0 || owed_prods_[kDomIdxIndirect] != 0 || unbarriered_prods_ == 0)
        return false;
    // For legacy-only paths without enhanced buffer/texture barriers, preserve the existing compute-only fast-path
    // gate.
    if (!pb_.has_enhanced_buffer && !pb_.has_enhanced_texture &&
        (unbarriered_prods_ != kProdCompute || (arg_type != 2u && arg_type != 0x69u)))
        return false;
    if (!c || c->max_count == 0 || stride < elem_bytes) {
        if (track_enh)
            ++census_.enh_ind_fb_unknown;
        return false;
    }
    if (pb_.force_full || pb_.has_enhanced_global || pb_.enh_had_split || pb_.has_wildcard_uav) {
        if (track_enh)
            ++census_.enh_ind_fb_global;
        return false;
    }
    if (pb_.enh_had_unknown_range || pb_.buf_span_overflow) {
        if (track_enh)
            ++census_.enh_ind_fb_unknown;
        return false;
    }
    if (pb_.has_generic) {
        if (track_enh)
            ++census_.enh_ind_fb_global;
        return false;
    }
    if (pb_.buffers.count == 0) {
        if (pb_.indirect_affected) {
            if (track_enh)
                ++census_.enh_ind_fb_unknown;
            return false;
        }
        return true; // pure non-aliased image UAV / transition barriers cannot target an indirect VkBuffer
    }
    if (!indirect_disjoint(ind, pb_.buffers, out_spans, track_enh))
        return false;
    if (track_enh && pb_.enh_had_access_match)
        ++census_.enh_ind_fb_access;
    else if (track_enh && pb_.indirect_affected)
        ++census_.enh_ind_fb_unknown;
    return !pb_.indirect_affected;
}

bool Translator::indirect_disjoint(const DecodedIndirect& ind, const BarrierBufferRanges& buffers,
                                   PreResolvedIndirectSpans& out_spans, bool track_enh) noexcept {
    const auto* c = ind.cmd;
    const uint32_t arg_type = ind.arg_type;
    const uint32_t elem_bytes = arg_type == 1u ? 20u : (arg_type == 0u ? 16u : 12u);
    if (!c || !c->max_count || ind.stride < elem_bytes)
        return false;
    const uint64_t arg_bytes = uint64_t(c->max_count - 1u) * ind.stride + elem_bytes;
    const bool can_announce = (c->count_address == 0 || arg_type == 0u || arg_type == 1u);
    // A merged draw or a check against the current barrier may already have resolved these
    // exact bytes. Use the same physical buffer and offset for every decision and for emission.
    auto disjoint = [&](uint64_t va, uint64_t bytes, const memory::GpuSpan* known, SpanCache& cache,
                        memory::GpuSpan& gpu, bool& announced) {
        BackingSpan physical;
        if (known) {
            physical = BackingSpan::buffer(uint64_t(known->buffer), known->offset, bytes);
        } else {
            uint64_t base_va = 0;
            if (!try_resolve_buffer_span(va, bytes, physical, base_va, can_announce, &gpu, &announced, &cache)) {
                gpu.buffer = VK_NULL_HANDLE;
                if (track_enh)
                    ++census_.enh_ind_fb_unknown;
                return false;
            }
        }
        if (!buffers.overlaps(physical))
            return true;
        if (track_enh)
            ++census_.enh_ind_fb_overlap;
        return false;
    };
    const bool arg_disjoint = disjoint(c->arg_address, arg_bytes, out_spans.match_arg(c->arg_address, arg_bytes),
                                       ind_span_, out_spans.arg, out_spans.arg_announced);
    out_spans.arg_va = c->arg_address;
    out_spans.arg_bytes = arg_bytes;
    if (!arg_disjoint)
        return false;
    if (c->count_address) {
        const bool count_disjoint = disjoint(c->count_address, 4u, out_spans.match_cnt(c->count_address, 4u), cnt_span_,
                                             out_spans.cnt, out_spans.cnt_announced);
        out_spans.cnt_va = c->count_address;
        return count_disjoint;
    }
    return true;
}

void Translator::note_indirect_read(uint64_t arg_va, const memory::GpuSpan& args, uint64_t arg_bytes, uint64_t cnt_va,
                                    const memory::GpuSpan* cnt) noexcept {
    indirect_read_since_barrier_ = true;
    indirect_war_owed_ = compute_family_ ? (kDomCompute | kDomTransfer | kDomClear) : kDomIndirectWar;
    if (!tight_indirect_barriers_ || indirect_read_spans_overflow_)
        return;
    auto record_one = [&](uint64_t va, const memory::GpuSpan& s, uint64_t bytes) noexcept {
        if (!s.buffer || !bytes || bytes > UINT64_MAX - va) {
            indirect_read_spans_overflow_ = true;
            return;
        }
        const uint64_t backing_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.buffer));
        if (backing_id == kGlobalBacking) {
            indirect_read_spans_overflow_ = true;
            return;
        }
        // Reject VideoOnly and committed RT-pool ranges: MapPhysicalPages and RtPooledBuffer can alias distinct
        // guest VAs or distinct VkBuffer handles onto the same VkDeviceMemory, making VkBuffer-handle span
        // disjointness unsound.
        if (s.row == memory::Row::VideoOnly) {
            indirect_read_spans_overflow_ = true;
            return;
        }
        const uint64_t end = va + bytes;
        const bool in_backed_fa =
            cached_fa_dev_lo_ != 0 && ((va >= cached_fa_guest_lo_ && end <= cached_fa_guest_hi_) ||
                                       (va >= cached_fa_suffix_lo_ && end <= cached_fa_suffix_hi_));
        if (!in_backed_fa) {
            const uint64_t p0 = va >> 12;
            const uint64_t p1 = (end - 1u) >> 12;
            const bool same_page = (p0 == p1);
            if (!(same_page && p0 == verified_ind_page_)) {
                if (ctx_.gpu_memory().is_committed_pool_va(va) ||
                    (!same_page && ctx_.gpu_memory().is_committed_pool_va(end - 1u))) {
                    indirect_read_spans_overflow_ = true;
                    return;
                }
                const memory::Classification cls0 = ctx_.gpu_memory().classification_of(va);
                const memory::Classification cls1 = same_page ? cls0 : ctx_.gpu_memory().classification_of(end - 1u);
                if (cls0.row == memory::Row::VideoOnly || cls1.row == memory::Row::VideoOnly || cls0.arena_alias ||
                    cls1.arena_alias) {
                    indirect_read_spans_overflow_ = true;
                    return;
                }
                if (same_page)
                    verified_ind_page_ = p0;
            }
        }
        if (!indirect_read_spans_.add(BackingSpan::buffer(backing_id, s.offset, bytes, false)))
            indirect_read_spans_overflow_ = true;
    };
    record_one(arg_va, args, arg_bytes);
    if (!indirect_read_spans_overflow_ && cnt_va && cnt)
        record_one(cnt_va, *cnt, 4u);
}

} // namespace host::gfx::xlat_detail
