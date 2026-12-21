#include "gfx/buffer_fault_match.h"
#include "gfx/native_binding_abi.h"
#include "gfx/vk_translate_internal.h"
#include "os/vm.h"

namespace host::gfx {

namespace {

const char* op_trace_name(uint8_t op) noexcept {
    switch (CmdOp(op)) {
    case CmdOp::DrawInstanced:
        return "DrawInstanced";
    case CmdOp::DrawIndexedInstanced:
        return "DrawIndexedInstanced";
    case CmdOp::Dispatch:
        return "Dispatch";
    case CmdOp::DispatchMesh:
        return "DispatchMesh";
    case CmdOp::ExecuteIndirect:
        return "ExecuteIndirect";
    case CmdOp::ClearRenderTargetView:
        return "ClearRenderTargetView";
    case CmdOp::ClearDepthStencilView:
        return "ClearDepthStencilView";
    case CmdOp::CopyBufferRegion:
    case CmdOp::CopyBufferToImage:
    case CmdOp::CopyImageToBuffer:
    case CmdOp::CopyImage:
    case CmdOp::CopyMemory:
        return "Copy";
    case CmdOp::RtOp:
        return "RtOp";
    case CmdOp::WriteDword:
        return "WriteDword";
    case CmdOp::WaitMemory:
        return "WaitMemory";
    default:
        if (CmdOp(op) == kCmdOpDlssEvaluate)
            return "DlssEvaluate";
        if (CmdOp(op) == kCmdOpDlssRrCapture)
            return "DlssRrCapture";
        if (CmdOp(op) == kCmdOpRtLocalShadowUnpack)
            return "RtLocalShadowUnpack";
        if (CmdOp(op) == kCmdOpWriteQword)
            return "WriteQword";
        return nullptr;
    }
}

void print_op_trace_impl(VkDeviceContext* ctx, const Recording& rec, FILE* out, size_t first, size_t last,
                         DeviceFaultAddresses faults) {
    if (rec.op_trace.empty() && !rec.list_pipelines.empty()) {
        std::fprintf(out, "      list pipelines (%zu%s):\n", rec.list_pipelines.size(),
                     rec.list_pipelines_overflow ? "+" : "");
        for (size_t i = 0; i < rec.list_pipelines.size(); ++i)
            std::fprintf(out, "        [%zu] %s\n", i, describe_pipeline_entry(rec.list_pipelines[i]).c_str());
        if (rec.list_pipelines_overflow)
            std::fprintf(out, "        (+%u more untracked pipeline switches; list truncated at %zu)\n",
                         rec.list_pipelines_overflow, rec.list_pipelines.size());
        return;
    }
    constexpr size_t kMaxLines = 64; // the card work among them, the first 64
    size_t printed = 0, more = 0;
    for (const Recording::OpTrace& t : rec.op_trace) { // the operations with card work, in order
        if (t.last < first || t.first > last)
            continue;
        const bool listed = printed < kMaxLines;
        const char* n = op_trace_name(t.op);
        const uint32_t from = std::max<uint32_t>(t.first, uint32_t(first));
        char label[96];
        if (from == t.last)
            std::snprintf(label, sizeof label, "op[%u]: %s", from, n ? n : "work");
        else
            std::snprintf(label, sizeof label, "op[%u..%u]: %s", from, t.last, n ? n : "work");
        if (listed)
            std::fprintf(out, "      >> %s pso=%s\n", label, describe_pipeline_entry(t.pipeline).c_str());
        else
            ++more;
        // For the first unfinished ops, also dump their bound root views, bound root tables (decoded V#/T#
        // descriptors + GpuMemory owners), root signature key, and active pipeline variant flags; every other one's
        // bound buffer views are only matched against the fault addresses.
        const bool inputs = listed && printed < kOpTraceInputDumps;
        if (ctx && (inputs || !faults.empty()) &&
            (t.pipeline || t.root_view_count || t.root_table_count || t.root_key || t.variant_flags)) {
            OpInputDumpDesc desc{};
            desc.faults = faults;
            desc.print_inputs = inputs;
            desc.label = label;
            desc.pipeline_entry = t.pipeline;
            desc.root_key = t.root_key;
            desc.variant_flags = t.variant_flags;
            desc.compute = (t.variant_flags & Recording::kOpVarCompute) != 0;
            if (t.root_view_count &&
                size_t(t.root_view_offset) + size_t(t.root_view_count) <= rec.op_root_views.size()) {
                desc.root_views = rec.op_root_views.data() + t.root_view_offset;
                desc.root_view_count = t.root_view_count;
            }
            if (t.root_table_count &&
                size_t(t.root_table_offset) + size_t(t.root_table_count) <= rec.op_root_tables.size()) {
                desc.root_tables = rec.op_root_tables.data() + t.root_table_offset;
                desc.root_table_count = t.root_table_count;
            }
            desc.res_heap_end = t.res_heap_end;
            dump_op_bound_inputs(*ctx, desc, out);
        }
        if (listed)
            ++printed;
    }
    if (more)
        std::fprintf(out, "      (%zu more operations with card work)\n", more);
}

} // namespace

namespace {

// A buffer view the dump decoded: where its words are read when a fault lands in its operation.
struct SmallBuffer {
    uint32_t table = 0, slot = 0;
    uint64_t base = 0, bytes = 0;
};
constexpr uint64_t kSmallBufferBytes = 4096; // constants and parameter blocks, where an operation's sizes come from

// Prints which of `faults` the buffer view at `base` can reach (buffer_fault_match.h); true when one does. `label`
// names the operation first where its inputs were not printed.
bool print_fault_matches(const OpInputDumpDesc& desc, uint64_t base, uint64_t bytes, uint32_t stride, const char* what,
                         FILE* out) {
    bool any = false;
    for (const auto& [fault, precision] : desc.faults) {
        const BufferFaultMatch m = match_buffer_fault(fault, precision, base, bytes, stride);
        if (!m.hit)
            continue;
        if (!desc.print_inputs && !desc.label.empty())
            std::fprintf(out, "      fault match in %.*s:\n", int(desc.label.size()), desc.label.data());
        std::fprintf(out, "            ^ FAULT 0x%llx (page 0x%llx) lands in %s at +0x%llx: element %llu of %llu%s\n",
                     static_cast<unsigned long long>(fault), static_cast<unsigned long long>(precision), what,
                     static_cast<unsigned long long>(m.offset), static_cast<unsigned long long>(m.element),
                     static_cast<unsigned long long>(stride ? bytes / stride : bytes),
                     m.past_end ? " (past the view's end)" : "");
        any = true;
    }
    return any;
}

// The words of an operation's small buffers as the CPU sees them (BAR-placed and imported memory: what the card
// reads too), nonzero rows only. Also compares FrameArena suffix twin bytes when active.
void print_small_buffer_words(const memory::GpuMemory& gm, const std::vector<SmallBuffer>& bufs, FILE* out) {
    for (const SmallBuffer& b : bufs) {
        const auto owner = gm.device_va_owner(b.base);
        if (!owner.game_va) {
            std::fprintf(out, "        words of root_table[%u] desc[%u]: no guest address for dev 0x%llx\n", b.table,
                         b.slot, static_cast<unsigned long long>(b.base));
            continue;
        }
        uint32_t w[kSmallBufferBytes / 4]{};
        const size_t n = size_t((b.bytes + 3) & ~uint64_t(3));
        if (!safe_read_guest_bytes(owner.game_va, w, n)) {
            std::fprintf(out, "        words of root_table[%u] desc[%u]: UNREADABLE(game_va=0x%llx)\n", b.table, b.slot,
                         static_cast<unsigned long long>(owner.game_va));
            continue;
        }
        uint32_t tw[kSmallBufferBytes / 4]{};
        const bool has_twin = gm.read_frame_arena_twin_bytes(owner.game_va, tw, n);
        const bool twin_diff = has_twin && std::memcmp(w, tw, n) != 0;
        std::fprintf(out, "        words of root_table[%u] desc[%u] (game_va=0x%llx, %llu bytes%s, nonzero rows):\n",
                     b.table, b.slot, static_cast<unsigned long long>(owner.game_va),
                     static_cast<unsigned long long>(b.bytes),
                     has_twin ? (twin_diff ? ", SUFFIX_TWIN DIFF!" : ", suffix_twin==guest") : "");
        for (size_t i = 0; i < n / 4; i += 4) {
            uint32_t r[4]{};
            for (size_t k = 0; k < 4 && i + k < n / 4; ++k)
                r[k] = w[i + k];
            if ((r[0] | r[1] | r[2] | r[3]) != 0)
                std::fprintf(out, "          +0x%03zx: %08x %08x %08x %08x\n", i * 4, r[0], r[1], r[2], r[3]);
        }
        if (twin_diff) {
            std::fprintf(out, "        SUFFIX_TWIN words of root_table[%u] desc[%u]:\n", b.table, b.slot);
            for (size_t i = 0; i < n / 4; i += 4) {
                uint32_t r[4]{};
                for (size_t k = 0; k < 4 && i + k < n / 4; ++k)
                    r[k] = tw[i + k];
                if ((r[0] | r[1] | r[2] | r[3]) != 0)
                    std::fprintf(out, "          +0x%03zx: %08x %08x %08x %08x\n", i * 4, r[0], r[1], r[2], r[3]);
            }
        }
    }
}

} // namespace

void dump_op_bound_inputs(VkDeviceContext& ctx, const OpInputDumpDesc& desc, FILE* out) {
    const auto& gm = ctx.gpu_memory();
    const bool verbose = desc.print_inputs;
    bool fault_here = false;
    bool printed_op_hdr = false;
    uint32_t twin_diff_printed = 0;
    std::vector<SmallBuffer> small;
    if (verbose && (desc.pipeline_entry || desc.root_key || desc.variant_flags)) {
        std::fprintf(out, "        variant: pgo_spec=%d split_span=%d native_rq=%d root_sig_key=0x%x\n",
                     int((desc.variant_flags & Recording::kOpVarPgoSpec) != 0),
                     int((desc.variant_flags & Recording::kOpVarSplitSpan) != 0),
                     int((desc.variant_flags & Recording::kOpVarNativeRq) != 0), desc.root_key);
    }
    std::vector<DeclaredBufferSlot> decl_buf_slots;
    if (desc.pipeline_entry)
        (void)ctx.pipeline_native_buffer_slots(desc.pipeline_entry, decl_buf_slots);
    auto is_declared_buf_slot = [&](uint8_t table_ordinal, uint32_t d) -> bool {
        const uint32_t byte_off = d * 32u;
        for (const auto& s : decl_buf_slots)
            if (s.table_slot == table_ordinal && s.byte_offset == byte_off)
                return true;
        return false;
    };

    for (size_t i = 0; i < desc.root_view_count; ++i) {
        const BoundRootInput& v = desc.root_views[i];
        if (!v.guest_va)
            continue;
        char what[32];
        std::snprintf(what, sizeof what, "root_view[%u]", unsigned(v.slot));
        if (!verbose) {
            fault_here |= v.dev_va && print_fault_matches(desc, v.dev_va, 0, 0, what, out);
            continue;
        }
        std::fprintf(out, "        root_view[%u]: va=0x%llx", unsigned(v.slot),
                     static_cast<unsigned long long>(v.guest_va));
        if (v.dev_va)
            std::fprintf(out, " dev=0x%llx", static_cast<unsigned long long>(v.dev_va));
        std::fprintf(out, " | %s\n", gm.describe_va(v.guest_va).c_str());
        fault_here |= v.dev_va && print_fault_matches(desc, v.dev_va, 0, 0, what, out);
    }

    for (size_t i = 0; i < desc.root_table_count; ++i) {
        const BoundRootInput& t = desc.root_tables[i];
        if (!t.guest_va)
            continue;
        // Every declared slot is printed: programs read their scene table past slot 63 (ScreenProbes: 126 slots), and
        // a report is written once.
        constexpr uint32_t kMaxDumpSlots = 1024;
        const uint32_t max_d = t.declared_slots ? uint32_t(t.declared_slots) : 16u;
        uint32_t dump_d = std::min<uint32_t>(max_d, kMaxDumpSlots);
        // The heap end bounds only a table inside the heap (as snapshot_trace_tables clamps): a table past it (a range
        // C transient table, where a dispatch's UAVs live) is bounded by its own range below.
        if (desc.res_heap_end && t.guest_va < desc.res_heap_end) {
            const uint64_t rem_bytes = desc.res_heap_end - t.guest_va;
            dump_d =
                std::min<uint32_t>(dump_d, static_cast<uint32_t>(std::min<uint64_t>(rem_bytes / 32u, kMaxDumpSlots)));
        }
        const uint64_t range_rem = gm.bytes_to_range_end(t.guest_va);
        if (range_rem)
            dump_d =
                std::min<uint32_t>(dump_d, static_cast<uint32_t>(std::min<uint64_t>(range_rem / 32u, kMaxDumpSlots)));
        if (verbose) {
            std::fprintf(out, "        root_table[%u]: va=0x%llx", unsigned(t.slot),
                         static_cast<unsigned long long>(t.guest_va));
            if (t.dev_va)
                std::fprintf(out, " dev=0x%llx", static_cast<unsigned long long>(t.dev_va));
            std::fprintf(out, " slots=%u", max_d);
            if (t.bound_slots && t.bound_slots != max_d)
                std::fprintf(out, " (bound signature: %u)", unsigned(t.bound_slots));
            std::fprintf(out, " | %s\n", gm.describe_va(t.guest_va).c_str());
        }

        const auto cls = gm.classification_of(t.guest_va);
        if (cls.row != memory::Row::Shared && cls.row != memory::Row::CpuHeap)
            continue;
        for (uint32_t d = 0; d < dump_d; ++d) {
            uint32_t w[8]{};
            const uint64_t slot_va = t.guest_va + uint64_t(d) * 32u;
            const uint64_t read_va = reinterpret_cast<uintptr_t>(
                memory::descriptor_read_ptr(reinterpret_cast<const void*>(slot_va), sizeof w));
            if (!safe_read_guest_bytes(read_va, w, sizeof w)) {
                std::fprintf(out, "          desc[%u] UNREADABLE(va=0x%llx)\n", d,
                             static_cast<unsigned long long>(slot_va));
                break;
            }
            // Range C tables are read from the CPU's write-back shadow; the card reads the live copy at the guest
            // address. A table the two disagree on is not the one the card ran with.
            if (read_va != slot_va) {
                uint32_t live[8]{};
                if (safe_read_guest_bytes(slot_va, live, sizeof live) && std::memcmp(live, w, sizeof w) != 0) {
                    if (!verbose && !desc.label.empty())
                        std::fprintf(out, "      in %.*s:\n", int(desc.label.size()), desc.label.data());
                    std::fprintf(out,
                                 "          desc[%u] SHADOW != LIVE: shadow=[%08x %08x %08x %08x %08x %08x %08x %08x] "
                                 "live=[%08x %08x %08x %08x %08x %08x %08x %08x]\n",
                                 d, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], live[0], live[1], live[2], live[3],
                                 live[4], live[5], live[6], live[7]);
                }
            }
            uint32_t twin_slot[8]{};
            if (gm.read_frame_arena_twin_bytes(slot_va, twin_slot, sizeof twin_slot) &&
                std::memcmp(twin_slot, w, sizeof w) != 0) {
                if (verbose || twin_diff_printed < 8u) {
                    if (!verbose && !printed_op_hdr && !desc.label.empty()) {
                        std::fprintf(out, "      in %.*s:\n", int(desc.label.size()), desc.label.data());
                        printed_op_hdr = true;
                    }
                    std::fprintf(out,
                                 "          desc[%u] GUEST != SUFFIX_TWIN: guest=[%08x %08x %08x %08x %08x %08x %08x "
                                 "%08x] twin=[%08x %08x %08x %08x %08x %08x %08x %08x]\n",
                                 d, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], twin_slot[0], twin_slot[1],
                                 twin_slot[2], twin_slot[3], twin_slot[4], twin_slot[5], twin_slot[6], twin_slot[7]);
                    ++twin_diff_printed;
                }
            }
            if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0)
                continue;
            const bool decl_buf = is_declared_buf_slot(t.table_ordinal, d);
            const bool is_buf_desc = decl_buf || native_abi::diagnostic_buffer_slot(w);
            if (is_buf_desc) {
                const uint64_t raw48 = uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32);
                const bool is_split_span = (raw48 & (1ull << 47)) != 0;
                const uint64_t base_va = is_split_span ? (raw48 & ~(1ull << 47)) : raw48;
                const uint32_t stride = (w[1] >> 16) & 0x3FFFu;
                const uint64_t bytes = stride ? uint64_t(w[2]) * uint64_t(stride) : uint64_t(w[2]);
                if (!is_split_span && bytes && bytes <= kSmallBufferBytes)
                    small.push_back({unsigned(t.slot), d, base_va, bytes});
                char what[48];
                std::snprintf(what, sizeof what, "root_table[%u] desc[%u]", unsigned(t.slot), d);
                // A split-span base is a guest address: the card's accesses through it are resolved per span.
                const bool reaches = !is_split_span && [&] {
                    for (const auto& [fault, precision] : desc.faults)
                        if (match_buffer_fault(fault, precision, base_va, bytes, stride).hit)
                            return true;
                    return false;
                }();
                if (!verbose && !reaches)
                    continue;
                const std::string owner = is_split_span ? gm.describe_va(base_va) : gm.describe_device_va(base_va);
                if (verbose)
                    std::fprintf(out,
                                 "          desc[%u]%s BUF base=0x%llx bytes=%llu num=%u stride=%u split_span=%d "
                                 "w3=0x%x w4..7=[%08x %08x %08x %08x] | %s\n",
                                 d, decl_buf ? "*" : "", static_cast<unsigned long long>(base_va),
                                 static_cast<unsigned long long>(bytes), w[2], stride, int(is_split_span), w[3], w[4],
                                 w[5], w[6], w[7], owner.c_str());
                if (reaches) {
                    fault_here |= print_fault_matches(desc, base_va, bytes, stride, what, out);
                    if (!verbose)
                        std::fprintf(out, "          %s BUF base=0x%llx bytes=%llu num=%u stride=%u w3=0x%x | %s\n",
                                     what, static_cast<unsigned long long>(base_va),
                                     static_cast<unsigned long long>(bytes), w[2], stride, w[3], owner.c_str());
                }
            } else if (verbose && !native_abi::slot_is_image(w)) {
                std::fprintf(out, "          desc[%u] unclassified w=[%08x %08x %08x %08x]\n", d, w[0], w[1], w[2], w[3]);
            } else if (verbose) {
                const uint32_t img_idx = w[0] & 0x7FFFFFu;
                const uint32_t raw_first_mip = w[3] & 0xFu;
                std::string idesc;
                if (img_idx == 0) {
                    idesc = "NULL_IMG";
                } else {
                    // Capture immutable diagnostic fields under with_owner() and format unlocked.
                    const void* im_ptr = nullptr;
                    uint64_t guest_va = 0, image_id = 0, vk_bytes = 0;
                    uint32_t width = 0, height = 0, dxgi = 0, base_mip = 0, mip_count = 0;
                    int32_t vkfmt = 0;
                    bool init = false, pool_shared = false;
                    bool found = false;
                    const bool heap_free = ctx.descriptor_heaps().try_with_owner(img_idx, [&](void* raw) {
                        const auto* iv = static_cast<const ImageView*>(raw);
                        if (iv && iv->image) {
                            const Image* im = iv->image;
                            found = true;
                            im_ptr = im;
                            image_id = im->image_id;
                            vk_bytes = im->memory_bytes;
                            pool_shared = im->rt_pool_shared_memory;
                            guest_va = im->guest_va;
                            width = im->width;
                            height = im->height;
                            vkfmt = int32_t(im->format);
                            dxgi = im->dxgi_format;
                            base_mip = iv->key.base_mip;
                            mip_count = iv->key.mip_count;
                            init = im->initialized.load(std::memory_order_acquire);
                        }
                    });
                    if (!heap_free) {
                        idesc = "(descriptor heap lock held)";
                    } else if (found) {
                        char ibuf[320];
                        std::snprintf(ibuf, sizeof ibuf,
                                      "img=%p img_id=%llu va=0x%llx %ux%u vkfmt=%d dxgi=%u first_mip=%u+%u init=%d "
                                      "pool_shared=%d vk_bytes=0x%llx",
                                      im_ptr, static_cast<unsigned long long>(image_id),
                                      static_cast<unsigned long long>(guest_va), width, height, vkfmt, dxgi, base_mip,
                                      mip_count, int(init), int(pool_shared),
                                      static_cast<unsigned long long>(vk_bytes));
                        idesc = ibuf;
                        if (guest_va)
                            idesc += " | " + gm.describe_va(guest_va);
                    } else {
                        idesc = "FREED_OR_INVALID_HEAP_SLOT";
                        const auto hist = ctx.fault_history().query_desc_slot(img_idx);
                        if (!hist.empty()) {
                            const auto& last_h = hist.back();
                            char hbuf[160];
                            std::snprintf(hbuf, sizeof hbuf,
                                          " (last: img_id=%llu va=0x%llx bytes=0x%llx gen=%u storage=%d)",
                                          static_cast<unsigned long long>(last_h.image_id),
                                          static_cast<unsigned long long>(last_h.guest_va),
                                          static_cast<unsigned long long>(last_h.guest_bytes), last_h.slot_gen,
                                          int(last_h.storage));
                            idesc += hbuf;
                        }
                    }
                }
                std::fprintf(out, "          desc[%u] IMG idx=%u first_mip=%u (%s) w=[%08x %08x %08x %08x]\n", d,
                             img_idx, raw_first_mip, idesc.c_str(), w[0], w[1], w[2], w[3]);
            }
        }
        if (verbose && max_d > dump_d)
            std::fprintf(out, "          (... %u more table slots omitted)\n", max_d - dump_d);
    }
    if (fault_here || (verbose && desc.faults.empty()))
        print_small_buffer_words(gm, small, out);
}

void print_op_trace(const Recording& rec, FILE* out, size_t first, size_t last) {
    print_op_trace_impl(nullptr, rec, out, first, last, {});
}

void print_op_trace(VkDeviceContext& ctx, const Recording& rec, FILE* out, size_t first, size_t last,
                    DeviceFaultAddresses faults) {
    print_op_trace_impl(&ctx, rec, out, first, last, faults);
}

void dump_recording_ops(VkDeviceContext& ctx, const Recording& rec, FILE* out, size_t focus, size_t focus_last) {
    const size_t first = (focus == SIZE_MAX) ? 0 : focus;
    const size_t last = (focus == SIZE_MAX) ? SIZE_MAX : std::max(focus, focus_last);
    print_op_trace_impl(&ctx, rec, out, first, last, {});
}

} // namespace host::gfx
