#include "gfx/native_binding_abi.h"
#include "gfx/vk_translate_internal.h"

// Compute UAV barrier elision, closed-world dispatch access collection, UAV word7 descriptor cache, and witnesses.

namespace host::gfx::xlat_detail {

namespace {
// Decodes `(dev_va, byte_size)` from a raw 16-byte RDNA2 V# (`SQ_BUF_RSRC_WORD0..3`) when `BufferSlotMeta` is
// absent (e.g., Range C transient descriptor tables copied via raw 32-byte stores, bypassing CopyDescriptorsSimple).
// Fails closed on non-buffer TYPE, non-canonical bit 47, swizzled/ADD_TID views, OOB_SELECT_DISABLED (mode 2),
// ambiguous stride/OOB combinations that could underestimate accessed bounds, or zero-size/overflowing extents.
bool decode_raw_buffer_vsharp_bounds(const uint32_t w[4], uint64_t& out_dev_va, uint64_t& out_byte_size) noexcept {
    // Reject non-buffer descriptors (T# has TYPE != 0 in w3[31:30]), non-canonical/split-span bit 47 (w1[15]),
    // SWIZZLE_ENABLE (w1[31]), and ADD_TID_ENABLE (w3[23]).
    if ((w[3] >> 30) != 0u || (w[1] & 0x80008000u) != 0u || (w[3] & (1u << 23)) != 0u)
        return false;
    const uint64_t dev_va = uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32);
    const uint32_t num_records = w[2];
    if (!dev_va || !num_records)
        return false;
    const uint32_t stride = (w[1] >> 16) & 0x3FFFu;
    const uint32_t oob = (w[3] >> 28) & 3u;
    // Only OOB_SELECT_RAW (3) with stride == 0 bounds every scalar and vector access strictly to [0, num_records).
    // Mode 1 (OOB_SELECT_STRUCTURED) checks only the record index so vector ops can exceed the last stride, and
    // mode 0 (OOB_SELECT_STRUCTURED_WITH_OFFSET) requires an instruction-level soffset proof (desc_plan.cpp).
    if (oob != 3u || stride != 0u)
        return false;
    const uint64_t byte_size = uint64_t(num_records);
    if (!byte_size || byte_size > UINT64_MAX - dev_va)
        return false;
    out_dev_va = dev_va;
    out_byte_size = byte_size;
    return true;
}

// Decodes `(dev_va, byte_size)` from a host-written `native-v1` buffer or CBV descriptor (`kNativeTag` set in w7,
// exact byte extent in w6) when `BufferSlotMeta` is absent (e.g., Range C transient descriptor tables populated via
// raw 32-byte copies bypassing `CopyDescriptorsSimple`). Cross-checks w1..w3 against `SlotKind` so a stale w4..w7
// beside a freshly hand-written 16-byte V# fails closed.
bool decode_native_buffer_slot_bounds(const uint32_t w[8], uint64_t& out_dev_va, uint64_t& out_byte_size) noexcept {
    if (!native_abi::is_native_tagged(w) || (w[native_abi::kWordTag] & native_abi::kFlagArenaWindow) != 0u)
        return false;
    if ((w[3] >> 30) != 0u || (w[1] & 0x80008000u) != 0u || (w[3] & (1u << 23)) != 0u)
        return false;
    const uint64_t dev_va = uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32);
    uint64_t byte_size = uint64_t(w[native_abi::kWordBytes]);
    if (!dev_va || !byte_size || byte_size > UINT64_MAX - dev_va)
        return false;
    const uint32_t stride = (w[1] >> 16) & 0x3FFFu;
    const uint32_t oob = (w[3] >> 28) & 3u;
    const uint32_t tag_stride = w[native_abi::kWordTag] & native_abi::kStrideMask;
    switch (native_abi::slot_kind(w)) {
    case native_abi::SlotKind::BufRaw:
        if (oob != 3u || stride != 0u || uint64_t(w[2]) != byte_size)
            return false;
        break;
    case native_abi::SlotKind::BufStructured:
    case native_abi::SlotKind::BufTyped:
        if (oob != 1u || stride == 0u || tag_stride != stride || uint64_t(w[2]) * uint64_t(stride) != byte_size)
            return false;
        break;
    case native_abi::SlotKind::Cbv: {
        const uint64_t vsharp_bytes = uint64_t(w[2]) * 16ull;
        const uint64_t rounded_bytes = (byte_size + 15ull) & ~15ull;
        if (oob != 0u || stride != 16u || vsharp_bytes == 0u || vsharp_bytes != rounded_bytes ||
            vsharp_bytes > UINT64_MAX - dev_va)
            return false;
        byte_size = vsharp_bytes;
        break;
    }
    default:
        return false;
    }
    out_dev_va = dev_va;
    out_byte_size = byte_size;
    return true;
}
} // namespace

bool Translator::collect_compute_dispatch_accesses(DispatchAccessSet& out, uint64_t args_va,
                                                   uint64_t args_bytes) noexcept {
    out.reset();
    auto fail = [&](UavElisionReject reason) noexcept -> bool {
        out.reject_reason = reason;
        return false;
    };
    if (capturing_ || !st_.pso || !binder_ || binder_->table_form() ||
        compute_info_.launch != LaunchLayout::RootRegisters || compute_info_.table_uav_unbounded)
        return fail(UavElisionReject::Unb);
    // Soundness invariant (pass_origins.cpp + translate.cpp): when all_addresses_from_descriptors == true (which also
    // implies !builder && !compute_shell), every live GlobalStore/GlobalAtomic has IF_HasSAddr and
    // a host_pair(lo, hi) SGPR base originating strictly from a Root Descriptor (view_lo/view_hi) or a descriptor table
    // entry (A_HEAP; dynamic ResourceDescriptorHeap loads are rejected below whenever global_store_proven is active)
    // with zero RangeTable lookups and zero pointer chasing (A_LOAD fails host_pair). We additionally require the
    // layout to declare at least one UAV parameter or UAV descriptor range so non-UAV global stores always fail closed.
    const bool global_store_proven = compute_info_.has_global_store && compute_all_addrs_from_desc_;
    if (compute_info_.has_global_store && !global_store_proven) {
        ++prov_cs_global_store_rejected_;
        return fail(UavElisionReject::Gs);
    }
    if (compute_all_addrs_from_desc_)
        ++prov_cs_all_addrs_dispatches_;
    if (__builtin_expect(st_.pso != trace_pso_, 0))
        refresh_trace_pso();
    const bool pso_cached = (st_.pso == compute_pso_);
    const RootLayout* own_layout =
        pso_cached ? compute_own_layout_ : (st_.pso ? pipeline_own_root_layout(st_.pso, true) : nullptr);
    const RootLayout* bound_layout = binder_->layout(true);
    const RootLayout* prog_layout = own_layout ? own_layout : trace_pso_rl_[1];
    const RootLayout* auth_layout = own_layout ? own_layout : bound_layout;
    if (!auth_layout)
        return fail(UavElisionReject::Unb);
    const bool auth_di = (auth_layout->flags & kRootHeapDirectlyIndexed) != 0;
    const bool prog_di = !own_layout && prog_layout && (prog_layout->flags & kRootHeapDirectlyIndexed) != 0;
    if (auth_di || prog_di) {
        // Directly-indexed root signatures (shared across most the title compute shaders) stay closed-world whenever
        // FSSM CombinedDescriptorLoadInfo (type 7) proves zero dynamic ResourceDescriptorHeap UAV accesses.
        // Read-only dynamic SRV/CBV loads are tracked conservatively via reads_any_buffer / reads_any_image so RAW
        // against prior writes and WAR against later writes always flush while disjoint domains (e.g. buffer-only UAV
        // writes vs dynamic texture SRV reads) remain provably independent.
        const FssmDirectHeapAccess& dha = compute_info_.direct_heap_access;
        if (!own_layout || !dha.known || dha.uav_any) {
            if (global_store_proven)
                ++prov_cs_global_store_rejected_;
            return fail(UavElisionReject::Dir);
        }
        if (global_store_proven && (dha.read_buffer || dha.read_image)) {
            ++prov_cs_global_store_rejected_;
            return fail(UavElisionReject::Dir);
        }
        out.reads_any_buffer = dha.read_buffer;
        out.reads_any_image = dha.read_image;
    }
    if (own_layout && bound_layout && own_layout != bound_layout) {
        if (__builtin_expect(st_.pso != cmp_layout_compat_pso_ || own_layout != cmp_layout_compat_own_ ||
                                 bound_layout != cmp_layout_compat_bound_,
                             0)) {
            bool compat = own_layout->parameters.size() <= bound_layout->parameters.size();
            if (compat) {
                for (size_t p = 0; p < own_layout->parameters.size(); ++p) {
                    if (bound_layout->parameters[p].parameter_type != own_layout->parameters[p].parameter_type) {
                        compat = false;
                        break;
                    }
                }
            }
            cmp_layout_compat_pso_ = st_.pso;
            cmp_layout_compat_own_ = own_layout;
            cmp_layout_compat_bound_ = bound_layout;
            cmp_layout_compat_ok_ = compat;
        }
        if (!cmp_layout_compat_ok_)
            return fail(UavElisionReject::Unb);
    } else if (!own_layout && prog_layout && prog_layout != bound_layout) {
        const size_t shared = std::min(bound_layout->parameters.size(), prog_layout->parameters.size());
        for (size_t p = 0; p < shared; ++p)
            if (bound_layout->parameters[p].parameter_type != prog_layout->parameters[p].parameter_type)
                return fail(UavElisionReject::Unb);
    }

    constexpr uint32_t kMaxScanSlots = 64u;
    uint32_t scanned_slots = 0;
    bool layout_has_uav = false;
    const HeapBinding& heap = binder_->resource_heap();
    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    // Live UAV barrier elision requires immutable Range C descriptor slots (no submit-time witness needed). Standalone
    // scanner unit tests (`cmd_ == VK_NULL_HANDLE`) also exercise witness generation on mutable slots.
    const bool allow_witnesses = cmd_ == VK_NULL_HANDLE;
    const ShaderUsedTableSlots* used_slots =
        own_layout ? (pso_cached ? compute_used_slots_ : pipeline_used_table_slots(st_.pso)) : nullptr;
    if (used_slots && used_slots->known) {
        for (const ShaderUsedTableSlots::Slot& sl : used_slots->slots) {
            if (sl.param >= own_layout->parameters.size() || own_layout->parameters[sl.param].parameter_type != 0u)
                return fail(UavElisionReject::Unb);
        }
    }

    struct PreScannedSlot {
        uint64_t slot_va;
        uint32_t range_type;
        uint32_t w[8];
        bool immutable_rc;
        bool all_zero;
    };

    auto scan_one_slot = [&](const PreScannedSlot& ps) noexcept -> bool {
        if (heaps.is_guest_slot_unwitnessable(ps.slot_va, 32u))
            return fail(UavElisionReject::Buf);
        auto make_witness = [&]() noexcept {
            DescriptorHeapStore::RecordingImageWitness wit{};
            wit.guest_slot_va = ps.slot_va;
            wit.word0_ptr = reinterpret_cast<const uint32_t*>(ps.slot_va);
            std::memcpy(wit.expected_words, ps.w, sizeof wit.expected_words);
            return wit;
        };
        if (ps.all_zero) {
            if (!ps.immutable_rc) {
                if (!out.add_witness(make_witness()))
                    return fail(UavElisionReject::Ovf);
            }
            return true; // null slot (immutable Range C needs no submit-time witness)
        }
        if (native_abi::is_native_tagged(ps.w) && native_abi::slot_kind(ps.w) == native_abi::SlotKind::As) {
            // Read-only TLAS acceleration-structure SRV (TLAS builds execute in split `rt_cb` segments and never alias
            // compute UAV `write_ranges` or `write_images`).
            if (ps.range_type != 0u)
                return fail(UavElisionReject::Buf);
            if (!ps.immutable_rc) {
                if (!out.add_witness(make_witness()))
                    return fail(UavElisionReject::Ovf);
            }
            return true;
        }
        BufferSlotMeta meta{};
        uint64_t buf_guest_va = 0;
        uint64_t buf_byte_size = 0;
        bool is_buffer_slot = false;
        bool is_arena_window_slot = false;
        uint64_t arena_dev_va = 0;
        uint64_t arena_bytes = 0;
        uint64_t arena_gva = 0;
        uint64_t arena_end_gva = 0;
        if (native_abi::decode_native_arena_window_bounds(ps.w, arena_dev_va, arena_bytes) &&
            ctx_.gpu_memory().frame_arena_guest_for_device(arena_dev_va, arena_gva) &&
            ctx_.gpu_memory().frame_arena_guest_for_device(arena_dev_va + arena_bytes - 1u, arena_end_gva) &&
            arena_gva != 0u && arena_end_gva >= arena_gva && (arena_end_gva - arena_gva) == (arena_bytes - 1u) &&
            !ctx_.gpu_memory().is_committed_pool_va(arena_gva)) {
            // FrameArena SSBO (`arena_window`) and CBV (`cbv_window`) descriptors skip `BufferSlotTable` tracking:
            // decode `(dev_va, byte_size)` directly from `w[0..1]` + `w[6]` and reverse-map via FrameArena bounds
            // (which are contiguous, non-aliased `Row::Shared` by construction).
            buf_guest_va = arena_gva;
            buf_byte_size = arena_bytes;
            is_buffer_slot = true;
            is_arena_window_slot = true;
        } else if (ctx_.lookup_buffer_slot(ps.slot_va, meta)) {
            if (!native_abi::slot_is_buffer(ps.w) || std::memcmp(ps.w, meta.vsharp, sizeof meta.vsharp) != 0)
                return fail(UavElisionReject::Buf);
            buf_guest_va = meta.guest_va;
            buf_byte_size = meta.byte_size;
            is_buffer_slot = true;
        } else if (native_abi::slot_is_buffer(ps.w)) {
            // Native-tagged buffer/CBV descriptors copied raw into Range C (bypassing CopyDescriptorsSimple) carry
            // their exact host-computed byte extent in w6 (`kWordBytes`) beside the console V# in w0..w3. Untagged
            // legacy V# descriptors fall back to `decode_raw_buffer_vsharp_bounds` (strict OOB_SELECT=3, stride=0).
            uint64_t dev_va = 0;
            if (native_abi::is_native_tagged(ps.w)) {
                if (!decode_native_buffer_slot_bounds(ps.w, dev_va, buf_byte_size))
                    return fail(UavElisionReject::Buf);
            } else if (!decode_raw_buffer_vsharp_bounds(ps.w, dev_va, buf_byte_size)) {
                return fail(UavElisionReject::Buf);
            }
            if (ctx_.gpu_memory().find_guest_for_device(dev_va, dev_va, buf_guest_va) !=
                memory::GpuMemory::DeviceLookupResult::Found)
                return fail(UavElisionReject::Buf);
            is_buffer_slot = true;
        }
        if (is_buffer_slot) {
            if (!is_arena_window_slot && !guest_buffer_range_safe(buf_guest_va, buf_byte_size))
                return fail(UavElisionReject::Buf);
            if (ps.range_type == 1u) {
                if (heap.bytes && buf_guest_va < heap.game_va + heap.bytes &&
                    heap.game_va < buf_guest_va + buf_byte_size)
                    return fail(UavElisionReject::Buf);
                if (!out.write_ranges.add(buf_guest_va, buf_byte_size))
                    return fail(UavElisionReject::Ovf);
            } else if (ps.range_type == 0u || ps.range_type == 2u) {
                if (!out.read_ranges.add(buf_guest_va, buf_byte_size))
                    return fail(UavElisionReject::Ovf);
                if (global_store_proven) {
                    if (heap.bytes && buf_guest_va < heap.game_va + heap.bytes &&
                        heap.game_va < buf_guest_va + buf_byte_size)
                        return fail(UavElisionReject::Buf);
                    if (!out.write_ranges.add(buf_guest_va, buf_byte_size))
                        return fail(UavElisionReject::Ovf);
                }
            } else {
                return fail(UavElisionReject::Buf);
            }
            if (!ps.immutable_rc) {
                if (!out.add_witness(make_witness()))
                    return fail(UavElisionReject::Ovf);
            }
        } else {
            // Host 32-byte T# image descriptor.
            if (ps.range_type != 0u && ps.range_type != 1u)
                return fail(UavElisionReject::Img);
            const uint32_t idx = (ps.range_type == 1u ? ps.w[7] : ps.w[0]) & (DescriptorHeapStore::kMaxImageIndex - 1);
            if (idx == 0u || idx >= heaps.image_capacity() || heaps.replaced(idx) || heaps.rebind_inflight(idx))
                return fail(UavElisionReject::Img);
            Image* img = nullptr;
            bool ok_img = false;
            const bool retain_live = (rec_ != nullptr);
            heaps.with_owner(idx, [&](void* raw) {
                const auto* rv = static_cast<const ImageView*>(raw);
                if (!rv || !rv->image || rv->image->twin_of)
                    return;
                Image* cand = rv->image;
                // Non-aliased images and bound host-planned RT-pool images (whose aliasing is tracked exactly via
                // `(memory, memory_offset, memory_bytes)` in `images_may_alias()`) are safe; non-pooled aliased
                // placed images fail closed.
                const bool alias_safe =
                    !cand->has_aliased_backing() ||
                    (cand->rt_pool_planned && cand->memory != VK_NULL_HANDLE && cand->memory_bytes != 0u);
                if (!alias_safe)
                    return;
                // Streamed textures can rebind mip levels in place via `rebind_streamed_heap_slot`, so allow them
                // strictly as read-only non-storage SRVs (never compute UAV targets).
                if (cand->streamed_managed && (ps.range_type != 0u || (cand->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u))
                    return;
                img = cand;
                if (retain_live)
                    img->retain();
                ok_img = true;
            });
            if (!ok_img || !img)
                return fail(UavElisionReject::Img);
            if (retain_live)
                adopt_retained(img);
            if (ps.range_type == 1u) {
                if (!out.write_images.add(img))
                    return fail(UavElisionReject::Ovf);
            } else {
                if (!out.read_images.add(img))
                    return fail(UavElisionReject::Ovf);
            }
            // Immutable Range C T# slots have a fixed heap index and `img` is retained by `rec_` for the recording's
            // lifetime (preventing slot release), so live recording needs zero submit-time witnesses. Standalone
            // scanner tests (`allow_witnesses`) and mutable slots still record image_slot_gen witnesses.
            if (allow_witnesses || !ps.immutable_rc) {
                DescriptorHeapStore::RecordingImageWitness wit = make_witness();
                wit.expected_heap_index = idx;
                wit.expected_slot_gen = heaps.image_slot_gen(idx);
                if (!out.add_witness(wit))
                    return fail(UavElisionReject::Ovf);
            }
        }
        return true;
    };

    auto scan_layout = [&](const RootLayout& rl) noexcept -> bool {
        const ShaderUsedTableSlots* fssm =
            (&rl == own_layout && used_slots && used_slots->known) ? used_slots : nullptr;
        PreScannedSlot pre_slots[kMaxScanSlots];
        uint32_t pre_count = 0;

        auto prescan_one = [&](uint64_t slot_va, uint32_t range_type) noexcept -> bool {
            const bool immutable_rc = memory::is_immutable_range_c(slot_va, 32u);
            if (!allow_witnesses && !immutable_rc)
                return fail(UavElisionReject::NonRc);
            PreScannedSlot& ps = pre_slots[pre_count];
            ps.slot_va = slot_va;
            ps.range_type = range_type;
            ps.immutable_rc = immutable_rc;
            std::memcpy(ps.w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(slot_va), 32), 32);
            ps.all_zero = (ps.w[0] | ps.w[1] | ps.w[2] | ps.w[3] | ps.w[4] | ps.w[5] | ps.w[6] | ps.w[7]) == 0u;
            ++pre_count;
            return true;
        };

        // Pass 1 (lock-free): validate parameter types and pre-screen descriptor-table slots before touching
        // BufferSlotShard::mutex, heaps.with_owner(), or GpuMemory lookups.
        for (size_t p = 0; p < rl.parameters.size() && p < RootValues::kMaxParameters; ++p) {
            const RootParameterLayout& param = rl.parameters[p];
            if (param.parameter_type == 1u) {
                if (param.constants.num_32bit_values > 16u)
                    return fail(UavElisionReject::Unb);
                continue;
            }
            if (param.parameter_type == 2u || param.parameter_type == 3u || param.parameter_type == 4u) {
                if (param.parameter_type == 4u)
                    layout_has_uav = true;
                continue;
            }
            if (param.parameter_type != 0u)
                return fail(UavElisionReject::Unb);

            const uint64_t table = binder_->view_value(true, uint32_t(p)) & RootValues::kValueMask;
            if (fssm && !fssm->table_dynamic(uint32_t(p))) {
                // FSSM proves the exact static descriptor-table slots this shader accesses in table `p`; scan only
                // those slots instead of the full shared root-signature table (often 197–261 slots).
                for (const ShaderUsedTableSlots::Slot& sl : fssm->slots) {
                    if (sl.param < p)
                        continue;
                    if (sl.param > p)
                        break;
                    const uint32_t range_type = (sl.resource_type == 3u) ? 1u : uint32_t(sl.resource_type);
                    if (range_type == 1u)
                        layout_has_uav = true;
                    if (scanned_slots >= kMaxScanSlots)
                        return fail(UavElisionReject::Ovf);
                    ++scanned_slots;
                    if (!table || !heap.game_va || !heap.bytes)
                        return fail(UavElisionReject::Buf);
                    const uint64_t slot_off = uint64_t(sl.slot) * 32u;
                    if (slot_off > UINT64_MAX - table)
                        return fail(UavElisionReject::Buf);
                    const uint64_t slot_va = table + slot_off;
                    if (slot_va < heap.game_va || 32u > heap.bytes || slot_va > heap.game_va + heap.bytes - 32u)
                        return fail(UavElisionReject::Buf);
                    if (!prescan_one(slot_va, range_type))
                        return false;
                }
                continue;
            }
            uint32_t next = 0;
            for (const RootDescriptorRangeLayout& r : param.ranges) {
                if (r.range_type == 3u) // Sampler range does not access mutable buffers or images
                    continue;
                if (r.num_descriptors == 0xFFFFFFFFu)
                    return fail(UavElisionReject::Unb);
                const uint32_t first = r.offset_in_descriptors_from_table_start == 0xFFFFFFFFu
                                           ? next
                                           : r.offset_in_descriptors_from_table_start;
                if (first > UINT32_MAX - r.num_descriptors)
                    return fail(UavElisionReject::Unb);
                next = first + r.num_descriptors;
                if (r.num_descriptors == 0u)
                    continue;
                if (r.range_type == 1u)
                    layout_has_uav = true;
                if (r.num_descriptors > kMaxScanSlots || scanned_slots + r.num_descriptors > kMaxScanSlots)
                    return fail(UavElisionReject::Ovf);
                scanned_slots += r.num_descriptors;
                if (!table || !heap.game_va || !heap.bytes)
                    return fail(UavElisionReject::Buf);
                const uint64_t at = table + uint64_t(first) * 32u;
                const uint64_t bytes = uint64_t(r.num_descriptors) * 32u;
                if (at < heap.game_va || bytes > heap.bytes || at + bytes > heap.game_va + heap.bytes)
                    return fail(UavElisionReject::Buf);
                for (uint32_t s = 0; s < r.num_descriptors; ++s) {
                    if (!prescan_one(at + uint64_t(s) * 32u, r.range_type))
                        return false;
                }
            }
        }

        // Pass 2: resolve root descriptors and surviving table slots.
        for (size_t p = 0; p < rl.parameters.size() && p < RootValues::kMaxParameters; ++p) {
            const RootParameterLayout& param = rl.parameters[p];
            if (param.parameter_type != 2u && param.parameter_type != 3u && param.parameter_type != 4u)
                continue;
            const uint64_t gva = binder_->view_value(true, uint32_t(p)) & RootValues::kValueMask;
            if (!gva)
                continue;
            uint64_t avail = 0;
            if (!guest_buffer_range_safe(gva, 4u, &avail) || !avail)
                return fail(UavElisionReject::Buf);
            // Root descriptors carry no byte extent (and root CBVs can exceed 64 KiB): cover [gva, region_end).
            if (param.parameter_type == 4u) {
                if (heap.bytes && gva < heap.game_va + heap.bytes && heap.game_va < gva + avail)
                    return fail(UavElisionReject::Buf); // root UAV may write into bound descriptor heap: fail closed
                if (!out.write_ranges.add(gva, avail))
                    return fail(UavElisionReject::Ovf);
            } else {
                if (!out.read_ranges.add(gva, avail))
                    return fail(UavElisionReject::Ovf);
                // Translator's all_addresses_from_descriptors proves bases come from root/table descriptors,
                // including SRV/CBV slots; when a shader executes global stores, conservatively record SRV/CBV
                // ranges as potential write targets as well so no RAW hazard can escape.
                if (global_store_proven) {
                    if (heap.bytes && gva < heap.game_va + heap.bytes && heap.game_va < gva + avail)
                        return fail(UavElisionReject::Buf);
                    if (!out.write_ranges.add(gva, avail))
                        return fail(UavElisionReject::Ovf);
                }
            }
        }
        for (uint32_t i = 0; i < pre_count; ++i) {
            if (!scan_one_slot(pre_slots[i]))
                return false;
        }
        return true;
    };

    if (!scan_layout(*auth_layout)) {
        if (global_store_proven)
            ++prov_cs_global_store_rejected_;
        return false;
    }
    if (!own_layout && prog_layout && prog_layout != bound_layout && !scan_layout(*prog_layout)) {
        if (global_store_proven)
            ++prov_cs_global_store_rejected_;
        return false;
    }
    if (global_store_proven && !layout_has_uav) {
        ++prov_cs_global_store_rejected_;
        return fail(UavElisionReject::Gs);
    }
    // Include the indirect argument fetch [args_va, args_va + args_bytes) in the same disjointness proof as the shader
    // accesses (`prep_indirect_args` for wave_groups > 1 reads only [args_va, args_va + args_bytes) into a fresh
    // host-private recording scratch slice, and batched indirect runs read only the same argument span).
    if (args_bytes) {
        if (!guest_buffer_range_safe(args_va, args_bytes))
            return fail(UavElisionReject::Buf);
        if (!out.read_ranges.add(args_va, args_bytes))
            return fail(UavElisionReject::Ovf);
    }
    if (global_store_proven)
        ++prov_cs_global_store_admitted_;
    out.closed_world = true;
    return true;
}

void Translator::commit_lowered_descriptor_witnesses(const DescriptorHeapStore::RecordingImageWitness* w, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        bool dup = false;
        for (auto& e : lowered_descriptor_witnesses_) {
            if (e.guest_slot_va == w[i].guest_slot_va &&
                std::memcmp(e.expected_words, w[i].expected_words, sizeof e.expected_words) == 0 &&
                e.expected_heap_index == w[i].expected_heap_index && e.expected_slot_gen == w[i].expected_slot_gen) {
                dup = true;
                break;
            }
        }
        if (!dup)
            lowered_descriptor_witnesses_.push_back(w[i]);
    }
}

void Translator::promote_deferred_cs_into_pending() noexcept {
    if (!deferred_cs_pending_)
        return;
    pb_.pending = true;
    pb_.dst_domains = kDomAll;
    pb_uav_has_write_src_ = true;
    if (deferred_cs_had_uav_ || (!deferred_cs_had_enh_buf_ && !deferred_cs_had_enh_tex_))
        pb_.has_uav = true;
    if (deferred_cs_had_enh_buf_)
        pb_.has_enhanced_buffer = true;
    if (deferred_cs_had_enh_tex_)
        pb_.has_enhanced_texture = true;
    if (deferred_cs_indirect_affected_)
        pb_.indirect_affected = true;
    for (uint8_t i = 0; i < deferred_cs_backing_spans_.count; ++i)
        pb_.add_buf_span(deferred_cs_backing_spans_.spans[i]);
    if (deferred_cs_absorbed_ > 1u)
        census_.uav_barriers_elided += (deferred_cs_absorbed_ - 1u);
    clear_deferred_cs();
}

void Translator::handle_compute_dispatch_barrier(const DecodedIndirect* ind) {
    cur_dispatch_acc_valid_ = false;

    auto collect_next = [&]() noexcept {
        refresh_compute_info();
        ensure_binder();
        if (ind) {
            const auto& c = *ind->cmd;
            const uint64_t bytes = uint64_t(c.max_count - 1u) * ind->stride + sizeof(VkDispatchIndirectCommand);
            collect_compute_dispatch_accesses(cur_dispatch_acc_, c.arg_address, bytes);
        } else {
            collect_compute_dispatch_accesses(cur_dispatch_acc_);
        }
        cur_dispatch_acc_valid_ = true;
    };

    const auto conflicts_next = [&](const GuestVaRanges& w_ranges, const GuestVaRanges& r_ranges,
                                    const BarrierImageSet& w_imgs, const BarrierImageSet& r_imgs, bool r_any_buf,
                                    bool r_any_img) noexcept -> bool {
        if (!cur_dispatch_acc_.closed_world)
            return true;
        if (w_ranges.count > 0 && cur_dispatch_acc_.reads_any_buffer)
            return true;
        if (w_imgs.count > 0 && cur_dispatch_acc_.reads_any_image)
            return true;
        if (r_any_buf && cur_dispatch_acc_.write_ranges.count > 0)
            return true;
        if (r_any_img && cur_dispatch_acc_.write_images.count > 0)
            return true;
        if (w_ranges.overlaps_any(cur_dispatch_acc_.read_ranges) ||
            w_ranges.overlaps_any(cur_dispatch_acc_.write_ranges))
            return true;
        if (r_ranges.overlaps_any(cur_dispatch_acc_.write_ranges))
            return true;
        if (w_imgs.overlaps_any(cur_dispatch_acc_.read_images) || w_imgs.overlaps_any(cur_dispatch_acc_.write_images))
            return true;
        if (r_imgs.overlaps_any(cur_dispatch_acc_.write_images))
            return true;
        return false;
    };

    if (!pb_.pending) {
        if (!lowered_descriptor_witnesses_.empty()) {
            promote_deferred_cs_into_pending();
            return;
        }
        collect_next();
        if (!conflicts_next(deferred_cs_write_ranges_, deferred_cs_read_ranges_, deferred_cs_write_images_,
                            deferred_cs_read_images_, deferred_cs_reads_any_buffer_, deferred_cs_reads_any_image_)) {
            const bool needs_witness = cur_dispatch_acc_.witness_count > 0;
            if (!needs_witness) {
                return; // stay deferred: upcoming dispatch is provably disjoint
            }
        }
        promote_deferred_cs_into_pending();
        return;
    }

    ++census_.uav_barriers_total;
    auto count_collect_reject = [&](UavElisionReject r) noexcept {
        switch (r) {
        case UavElisionReject::Unb:
            ++census_.uav_rej_unb;
            break;
        case UavElisionReject::Dir:
            ++census_.uav_rej_dir;
            break;
        case UavElisionReject::Gs:
            ++census_.uav_rej_gs;
            break;
        case UavElisionReject::NonRc:
            ++census_.uav_rej_nonrc;
            break;
        case UavElisionReject::Buf:
            ++census_.uav_rej_buf;
            break;
        case UavElisionReject::Img:
            ++census_.uav_rej_img;
            break;
        case UavElisionReject::Ovf:
            ++census_.uav_rej_ovf;
            break;
        case UavElisionReject::None:
            ++census_.uav_rej_state;
            break;
        }
    };
    // Check all cheap state & barrier preconditions BEFORE scanning descriptor-table slots in
    // collect_compute_dispatch_accesses(). When unbarriered_cs_unknown_ or pb_uav_overflow_ is already set (or the
    // barrier/state is not pure CS), deferral is impossible and scanning would be pure wasted CPU.
    // Only an enhanced barrier can explicitly rule out earlier indirect fetches from its source scope.
    const bool indirect_war = ((owed_prods_[kDomIdxCompute] & kProdIndirectRead) != 0) ||
                              (indirect_read_since_barrier_ && (indirect_war_owed_ & kDomCompute) != 0 &&
                               (pb_.has_uav || pb_.enh_src_has_indirect));
    const bool pure_cs_state = (unbarriered_prods_ == kProdCompute) && (owed_prods_[kDomIdxCompute] == 0) &&
                               ((seg_entry_owed_ & kDomCompute) == 0) && !indirect_war && (pending_twin_count_ == 0);
    const bool clean_pb = !pb_.force_full && !pb_.has_generic && !pb_.has_legacy_transition &&
                          !pb_.has_enhanced_global && !pb_.has_alias_handoff && !pb_.enh_had_split &&
                          !pb_.enh_had_unknown_range && !pb_.buf_span_overflow && !pb_uav_overflow_ &&
                          (pb_.has_uav || pb_.has_enhanced_buffer || pb_.has_enhanced_texture);
    // Preserve console UAV barrier semantics (B2): a compute barrier synchronizes ALL prior unbarriered compute
    // writes/reads, not only the explicitly named resource. Both named and wildcard paths therefore require
    // !unbarriered_cs_unknown_ and merge all unbarriered_cs_* accesses into the candidate dependency sets.
    const bool named_ok = !pb_.has_wildcard_uav && !unbarriered_cs_unknown_ &&
                          (pb_uav_guest_ranges_.count > 0 || pb_uav_images_.count > 0);
    const bool wildcard_ok = pb_.has_wildcard_uav && !unbarriered_cs_unknown_;

    if (!pure_cs_state || !clean_pb || (!named_ok && !wildcard_ok)) {
        if (!pure_cs_state)
            ++census_.uav_rej_state;
        else if (pb_uav_overflow_ || pb_.buf_span_overflow)
            ++census_.uav_rej_ovf;
        else if (!clean_pb)
            ++census_.uav_rej_state;
        else if (unbarriered_cs_unknown_)
            ++census_.uav_rej_unk;
        else
            ++census_.uav_rej_state;
        if (deferred_cs_pending_) {
            const uint32_t prior = deferred_cs_absorbed_;
            promote_deferred_cs_into_pending();
            if (prior >= 1u)
                ++census_.uav_barriers_elided; // prior deferred barrier(s) collapse with pb_ into 1 flush
        }
        return;
    }

    // Pure dead/zero-touch wildcard UAV barrier: no reads or writes recorded since the last barrier.
    if (wildcard_ok && !deferred_cs_pending_ && unbarriered_cs_write_ranges_.count == 0 &&
        unbarriered_cs_write_images_.count == 0 && unbarriered_cs_read_ranges_.count == 0 &&
        unbarriered_cs_read_images_.count == 0 && !unbarriered_cs_reads_any_buffer_ &&
        !unbarriered_cs_reads_any_image_) {
        pb_.reset();
        reset_pb_uav_meta();
        ++census_.uav_barriers_elided;
        ++tel_coalesced_;
        return;
    }

    GuestVaRanges cand_w_ranges;
    cand_w_ranges.copy_from(deferred_cs_write_ranges_);
    GuestVaRanges cand_r_ranges;
    cand_r_ranges.copy_from(deferred_cs_read_ranges_);
    BarrierImageSet cand_w_imgs;
    cand_w_imgs.copy_from(deferred_cs_write_images_);
    BarrierImageSet cand_r_imgs;
    cand_r_imgs.copy_from(deferred_cs_read_images_);
    BarrierBufferRanges cand_backing;
    cand_backing.copy_from(deferred_cs_backing_spans_);
    bool cand_r_any_buf = deferred_cs_reads_any_buffer_ || unbarriered_cs_reads_any_buffer_;
    bool cand_r_any_img = deferred_cs_reads_any_image_ || unbarriered_cs_reads_any_image_;
    bool cand_ind_aff = deferred_cs_indirect_affected_ || pb_.indirect_affected || wildcard_ok;
    bool merge_ok = true;

    // Always merge all prior unbarriered compute accesses (preserves console UAV barrier semantics).
    merge_ok &= cand_w_ranges.merge_from(unbarriered_cs_write_ranges_);
    merge_ok &= cand_w_imgs.merge_from(unbarriered_cs_write_images_);
    merge_ok &= cand_r_ranges.merge_from(unbarriered_cs_read_ranges_);
    merge_ok &= cand_r_imgs.merge_from(unbarriered_cs_read_images_);
    if (named_ok) {
        if (pb_uav_has_write_src_) {
            merge_ok &= cand_w_ranges.merge_from(pb_uav_guest_ranges_);
            merge_ok &= cand_w_imgs.merge_from(pb_uav_images_);
        } else {
            merge_ok &= cand_r_ranges.merge_from(pb_uav_guest_ranges_);
            merge_ok &= cand_r_imgs.merge_from(pb_uav_images_);
        }
        for (uint8_t i = 0; merge_ok && i < pb_.buffers.count; ++i)
            if (!cand_backing.add(pb_.buffers.spans[i]))
                cand_ind_aff = true;
    }

    if (!merge_ok) {
        ++census_.uav_rej_ovf;
    } else {
        collect_next();
        if (!cur_dispatch_acc_.closed_world) {
            count_collect_reject(cur_dispatch_acc_.reject_reason);
        } else if (conflicts_next(cand_w_ranges, cand_r_ranges, cand_w_imgs, cand_r_imgs, cand_r_any_buf,
                                  cand_r_any_img)) {
            ++census_.uav_rej_conflict;
        } else if (cur_dispatch_acc_.witness_count > 0) {
            ++census_.uav_rej_nonrc;
        } else {
            const bool pb_had_uav = pb_.has_uav;
            const bool pb_had_enh_buf = pb_.has_enhanced_buffer;
            const bool pb_had_enh_tex = pb_.has_enhanced_texture;
            deferred_cs_pending_ = true;
            ++deferred_cs_absorbed_;
            ++census_.uav_barriers_deferred;
            if (compute_info_.has_global_store && compute_all_addrs_from_desc_)
                ++prov_cs_global_store_uav_deferred_;
            deferred_cs_indirect_affected_ = cand_ind_aff;
            deferred_cs_had_uav_ |= pb_had_uav;
            deferred_cs_had_enh_buf_ |= pb_had_enh_buf;
            deferred_cs_had_enh_tex_ |= pb_had_enh_tex;
            deferred_cs_reads_any_buffer_ = cand_r_any_buf;
            deferred_cs_reads_any_image_ = cand_r_any_img;
            deferred_cs_write_ranges_.copy_from(cand_w_ranges);
            deferred_cs_read_ranges_.copy_from(cand_r_ranges);
            deferred_cs_write_images_.copy_from(cand_w_imgs);
            deferred_cs_read_images_.copy_from(cand_r_imgs);
            deferred_cs_backing_spans_.copy_from(cand_backing);
            pb_.reset();
            reset_pb_uav_meta();
            return;
        }
    }

    if (deferred_cs_pending_) {
        const uint32_t prior = deferred_cs_absorbed_;
        promote_deferred_cs_into_pending();
        if (prior >= 1u)
            ++census_.uav_barriers_elided; // prior deferred barrier(s) + current pb_ coalesce into 1 emitted barrier
    }
}

void Translator::record_compute_dispatch_accesses(uint64_t args_va, uint64_t args_bytes) noexcept {
    if (!uav_barrier_elision_)
        return;
    if (unbarriered_cs_unknown_) {
        cur_dispatch_acc_valid_ = false;
        return;
    }
    if (!cur_dispatch_acc_valid_)
        collect_compute_dispatch_accesses(cur_dispatch_acc_, args_va, args_bytes);
    cur_dispatch_acc_valid_ = false;
    if (!cur_dispatch_acc_.closed_world || cur_dispatch_acc_.witness_count != 0 ||
        !unbarriered_cs_write_ranges_.merge_from(cur_dispatch_acc_.write_ranges) ||
        !unbarriered_cs_read_ranges_.merge_from(cur_dispatch_acc_.read_ranges) ||
        !unbarriered_cs_write_images_.merge_from(cur_dispatch_acc_.write_images) ||
        !unbarriered_cs_read_images_.merge_from(cur_dispatch_acc_.read_images)) {
        unbarriered_cs_unknown_ = true;
    } else {
        unbarriered_cs_reads_any_buffer_ |= cur_dispatch_acc_.reads_any_buffer;
        unbarriered_cs_reads_any_image_ |= cur_dispatch_acc_.reads_any_image;
    }
}

bool Translator::layout_has_unbounded_uav(const RootLayout& rl) noexcept {
    for (const RootParameterLayout& param : rl.parameters) {
        if (param.parameter_type != 0)
            continue;
        bool table_unbounded = false;
        for (const RootDescriptorRangeLayout& r : param.ranges) {
            if (r.offset_in_descriptors_from_table_start != 0xFFFFFFFFu)
                table_unbounded = false;
            if (r.num_descriptors == 0xFFFFFFFFu) {
                table_unbounded = true;
                if (r.range_type == 1)
                    return true;
            } else if (table_unbounded && r.offset_in_descriptors_from_table_start == 0xFFFFFFFFu &&
                       r.range_type == 1 && r.num_descriptors != 0) {
                return true;
            }
        }
    }
    return false;
}

void Translator::init_uav_cache() noexcept {
    std::memset(uav_cache_inline_, 0, sizeof(uav_cache_inline_));
    uav_cache_inited_ = true;
}

void Translator::rehash_uav_cache() {
    const size_t old_cap = uav_cache_cap_;
    const size_t new_cap = old_cap * 2;
    std::vector<UavWord7CacheEntry> next(new_cap, UavWord7CacheEntry{nullptr, 0, 0});
    for (size_t idx = 0; idx < old_cap; ++idx) {
        const UavWord7CacheEntry& e = uav_cache_data_[idx];
        if (!e.word7)
            continue;
        const size_t h = (reinterpret_cast<uintptr_t>(e.word7) >> 5) * 0x9E3779B97F4A7C15ull >> 40;
        for (size_t i = 0;; ++i) {
            UavWord7CacheEntry& dst = next[(h + i) & (new_cap - 1)];
            if (!dst.word7) {
                dst = e;
                break;
            }
        }
    }
    uav_cache_heap_.swap(next);
    uav_cache_data_ = uav_cache_heap_.data();
    uav_cache_cap_ = new_cap;
}

void Translator::emit_uav_read_in_segment(const uint32_t* word7, uint32_t index) {
    if (memory::is_immutable_range_c(reinterpret_cast<uintptr_t>(word7), sizeof(uint32_t))) {
        // Immutable Range C slots cannot mutate post-Close: skip non-image (index == 0) slots completely, and
        // store `word7 = nullptr` for image UAVs so submit admission uses cached `index` with zero memory reads.
        if (index != 0u)
            rec_->segments[seg_idx_].uav_reads.push_back({nullptr, index});
        return;
    }
    rec_->segments[seg_idx_].uav_reads.push_back({word7, index});
}

bool Translator::record_uav_word7_in_segment(const uint32_t* word7, uint32_t index) {
    ensure_uav_cache();
    const size_t cap = uav_cache_cap_;
    const size_t h = (reinterpret_cast<uintptr_t>(word7) >> 5) * 0x9E3779B97F4A7C15ull >> 40;
    for (size_t i = 0; i < cap; ++i) {
        UavWord7CacheEntry& slot = uav_cache_data_[(h + i) & (cap - 1)];
        if (slot.word7 == word7) {
            if (slot.seg_gen != uav_seg_gen_) {
                slot.seg_gen = uav_seg_gen_;
                emit_uav_read_in_segment(word7, index);
                return true;
            }
            return false;
        }
        if (!slot.word7)
            break;
    }
    emit_uav_read_in_segment(word7, index);
    return true;
}

void Translator::finalize_segment_uav_reads(std::vector<Recording::UavSlotRead>& reads) {
    if (reads.size() <= 1)
        return;
    std::sort(reads.begin(), reads.end(), [](const Recording::UavSlotRead& a, const Recording::UavSlotRead& b) {
        if (a.word7 != b.word7)
            return a.word7 < b.word7;
        return a.index < b.index;
    });
    // Collapse duplicate immutable Range C image entries (`word7 == nullptr` with identical `index`).
    size_t out = 0;
    for (size_t i = 0; i < reads.size(); ++i) {
        if (out > 0 && reads[i].word7 == nullptr && reads[out - 1].word7 == nullptr &&
            reads[i].index == reads[out - 1].index)
            continue;
        reads[out++] = reads[i];
    }
    reads.resize(out);
}

void Translator::note_recording_witness_registered() {
    if (!rec_)
        return;
    rec_->has_witnesses = true;
    if (!witness_cleanup_installed_) {
        witness_cleanup_installed_ = true;
        rec_->on_reset.push_back(
            [&heaps = ctx_.descriptor_heaps(), rk = rec_] { heaps.clear_recording_witnesses(rk); });
    }
}

void Translator::flush_lowered_descriptor_witnesses() {
    if (__builtin_expect(lowered_descriptor_witnesses_.empty(), 1))
        return;
    ctx_.descriptor_heaps().record_recording_witnesses(rec_, lowered_descriptor_witnesses_.data(),
                                                       lowered_descriptor_witnesses_.size(), seg_idx_);
    lowered_descriptor_witnesses_.clear();
    note_recording_witness_registered();
}

} // namespace host::gfx::xlat_detail

namespace host::gfx {

namespace {
thread_local bool g_force_no_uav_barrier_elision = false;
}

ScopedForceNoUavBarrierElision::ScopedForceNoUavBarrierElision() noexcept : prev(g_force_no_uav_barrier_elision) {
    g_force_no_uav_barrier_elision = true;
}

ScopedForceNoUavBarrierElision::~ScopedForceNoUavBarrierElision() noexcept {
    g_force_no_uav_barrier_elision = prev;
}

bool force_no_uav_barrier_elision_active() noexcept {
    return g_force_no_uav_barrier_elision;
}

} // namespace host::gfx
