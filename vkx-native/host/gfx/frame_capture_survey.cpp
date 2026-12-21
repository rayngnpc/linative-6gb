#include "gfx/frame_capture.h"
#include "gfx/frame_capture_internal.h"

#include "gfx/fssm_used_resources.h"
#include "gfx/native_binding_abi.h"
#include "gfx/root_binding.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"

#include <xlat/heap_trace.h>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>

namespace host::gfx {

using namespace frame_capture_detail;

void coalesce_bda_ranges(std::vector<DispatchPacketRange>& ranges) {
    // Drop zero-sized entries, then merge overlapping/adjacent spans with an identical (device_va - guest_va) delta.
    std::erase_if(ranges, [](const DispatchPacketRange& r) { return r.bytes == 0; });
    std::sort(ranges.begin(), ranges.end(), [](const DispatchPacketRange& a, const DispatchPacketRange& b) {
        const uint64_t da = a.device_va - a.guest_va;
        const uint64_t db = b.device_va - b.guest_va;
        if (da != db)
            return da < db;
        if (a.device_va != b.device_va)
            return a.device_va < b.device_va;
        return a.bytes > b.bytes;
    });
    size_t out = 0;
    for (const DispatchPacketRange& r : ranges) {
        if (out > 0) {
            DispatchPacketRange& prev = ranges[out - 1];
            const uint64_t prev_delta = prev.device_va - prev.guest_va;
            const uint64_t cur_delta = r.device_va - r.guest_va;
            if (prev_delta == cur_delta && r.device_va - prev.device_va <= prev.bytes) {
                const uint64_t rel_end = (r.device_va - prev.device_va) + r.bytes;
                if (rel_end >= r.bytes && rel_end > prev.bytes)
                    prev.bytes = rel_end;
                continue;
            }
        }
        ranges[out++] = r;
    }
    ranges.resize(out);
    // Restore device_va ordering for deterministic manifests.
    std::sort(ranges.begin(), ranges.end(), [](const DispatchPacketRange& a, const DispatchPacketRange& b) {
        if (a.device_va != b.device_va)
            return a.device_va < b.device_va;
        if (a.guest_va != b.guest_va)
            return a.guest_va < b.guest_va;
        return a.bytes > b.bytes;
    });
}

SurveyEvent FrameCapture::build_survey_event(SurveyOpKind kind, bool compute, uint64_t frame,
                                             const PipelineProfileInfo& pi, const uint32_t dim[3], const uint32_t wg[3],
                                             const RootBinder* binder, const TableUavSlots* shader_uavs,
                                             uint32_t list_op) const {
    SurveyEvent ev{};
    ev.kind = kind;
    ev.frame = frame;
    ev.list_op = list_op;
    ev.scene = active_scene();
    ev.pso_hash = pi.pso_hash;
    for (int i = 0; i < 3; ++i) {
        ev.stage_hash[i] = pi.stage_hash[i];
        ev.dim[i] = dim ? dim[i] : 0;
        ev.wg[i] = wg ? wg[i] : 0;
    }
    if (kind == SurveyOpKind::DrawIndirect || kind == SurveyOpKind::MeshIndirect ||
        kind == SurveyOpKind::DispatchIndirect)
        ev.unknown_flags |= kSurveyUnkIndirectDims;
    if (!binder) {
        ev.unknown_flags |= kSurveyUnkNoBinder;
        return ev;
    }
    const RootLayout* layout = binder->layout(compute);
    ev.root_key = binder->bound_key(compute);
    if (!layout) {
        ev.unknown_flags |= kSurveyUnkNoLayout;
        return ev;
    }
    ev.root_flags = layout->flags;
    if (layout->flags & (kRootHeapDirectlyIndexed | kSamplerHeapDirectlyIndexed))
        ev.unknown_flags |= kSurveyUnkBindlessDynamic;
    const TableUavSlots slots =
        (compute && shader_uavs && shader_uavs->known) ? *shader_uavs : table_uav_slots(*layout);
    const HeapBinding& rh = binder->resource_heap();
    const DescriptorHeapStore& heaps = ctx_->descriptor_heaps();
    uint64_t va_hash = 14695981039346656037ull;
    constexpr uint32_t kMaxSurveySlotsPerTable = 256u;
    std::string spec;
    char buf[256];
    for (uint32_t p = 0; p < layout->parameters.size() && p < RootValues::kMaxParameters; ++p) {
        const auto& param = layout->parameters[p];
        if (param.parameter_type != 0)
            continue;
        const uint64_t table_va = binder->view_value(compute, p) & RootValues::kValueMask;
        if (!table_va)
            continue;
        if (!ev.first_table_va)
            ev.first_table_va = table_va;
        va_hash = fnv1a64_mix(va_hash, (uint64_t(p) << 48) | (table_va & 0xffffffffffffull));
        if (table_va < rh.game_va || table_va >= rh.game_va + rh.bytes) {
            ev.unknown_flags |= kSurveyUnkHeapUnreadable;
            continue;
        }
        uint32_t count = table_slots(param);
        for (uint32_t r = 0; r < slots.runs; ++r)
            if (slots.run[r].parameter == p)
                count = std::max(count, uint32_t(slots.run[r].first + slots.run[r].count));
        if (count > kMaxSurveySlotsPerTable) {
            count = kMaxSurveySlotsPerTable;
            ev.unknown_flags |= kSurveyUnkTruncatedSlots;
        }
        const uint64_t avail = (rh.game_va + rh.bytes - table_va) / 32u;
        count = uint32_t(std::min<uint64_t>(count, avail));
        for (uint32_t s = 0; s < count; ++s) {
            uint32_t w[8] = {};
            const uint64_t read_va = reinterpret_cast<uintptr_t>(
                memory::descriptor_read_ptr(reinterpret_cast<const void*>(table_va + uint64_t(s) * 32u), sizeof w));
            if (!read_guest_bytes(read_va, reinterpret_cast<uint8_t*>(w), sizeof w)) {
                ev.unknown_flags |= kSurveyUnkHeapUnreadable;
                break;
            }
            if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0)
                continue;
            bool is_uav = false;
            for (uint32_t r = 0; r < slots.runs; ++r) {
                const auto& run = slots.run[r];
                if (run.parameter == p && s >= run.first && s - run.first < run.count) {
                    is_uav = true;
                    break;
                }
            }
            if (native_abi::slot_is_image(w)) {
                const uint32_t gfx10_fmt = (w[1] >> 20) & 0x1ffu;
                const uint8_t cls = gfx10_tsharp_class(gfx10_fmt);
                const uint32_t img_type = (w[3] >> 28) & 0xfu;
                const uint32_t sampled_idx = w[0] & (DescriptorHeapStore::kMaxImageIndex - 1);
                const uint32_t storage_idx = w[7] & (DescriptorHeapStore::kMaxImageIndex - 1);
                const uint32_t owner_idx = (is_uav && storage_idx) ? storage_idx : sampled_idx;
                int view_vk = 0;
                int view_dim = -1;
                bool owned = false;
                const int replaced = int(heaps.replaced(owner_idx));
                heaps.with_owner(owner_idx, [&](void* o) {
                    const auto* v = static_cast<const ImageView*>(o);
                    if (!v || !v->image)
                        return;
                    owned = true;
                    view_vk = int(v->key.format);
                    view_dim = int(v->key.type);
                });
                if (!owned && owner_idx != 0)
                    ev.unknown_flags |= kSurveyUnkMissingOwner;
                std::snprintf(buf, sizeof buf, "%s%u:%u:img:%s:c%u:gf%u:gt%u:vk%d:vt%d:s%u:u%u:r%d",
                              spec.empty() ? "" : ";", p, s, is_uav ? "uav" : "srv", unsigned(cls), gfx10_fmt, img_type,
                              view_vk, view_dim, sampled_idx, storage_idx, replaced);
                spec += buf;
                ++ev.slot_count;
            } else if ((w[3] >> 30) == 0 && w[3] != 0) {
                const uint32_t stride = (w[1] >> 16) & 0x3fffu;
                const uint32_t oob = (w[3] >> 28) & 3u;
                std::snprintf(buf, sizeof buf, "%s%u:%u:buf:%s:st%u:oob%u:n%u", spec.empty() ? "" : ";", p, s,
                              is_uav ? "uav" : "srv", stride, oob, w[2]);
                spec += buf;
                ++ev.slot_count;
            }
        }
    }
    ev.table_va_hash = ev.first_table_va ? va_hash : 0;
    ev.schema_spec = std::move(spec);
    return ev;
}

void FrameCapture::record_survey_draw(Recording& rec, uint64_t frame, SurveyOpKind kind, const PipelineProfileInfo& pi,
                                      const RootBinder* binder, uint32_t d0, uint32_t d1, uint32_t d2,
                                      uint32_t list_op) {
    if (!cfg_.survey)
        return;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    const uint32_t dim[3] = {d0, d1, d2};
    const uint32_t wg[3] = {0, 0, 0};
    rec.capture->survey_events.push_back(build_survey_event(kind, false, frame, pi, dim, wg, binder, nullptr, list_op));
}

void FrameCapture::record_survey_compute(Recording& rec, uint64_t frame, bool indirect, const PipelineProfileInfo& pi,
                                         const uint32_t dim[3], const uint32_t wg[3], const RootBinder* binder,
                                         const TableUavSlots* shader_uavs, uint32_t list_op) {
    if (!cfg_.survey)
        return;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    const SurveyOpKind kind = indirect ? SurveyOpKind::DispatchIndirect : SurveyOpKind::Dispatch;
    rec.capture->survey_events.push_back(
        build_survey_event(kind, true, frame, pi, dim, wg, binder, shader_uavs, list_op));
}

void FrameCapture::write_survey_recording_locked(const FrameCaptureRecording& rec, uint32_t vk_queue,
                                                 uint64_t vk_serial) {
    if (!survey_events_file_ || !survey_schemas_file_ || !survey_transitions_file_)
        return;
    auto try_write = [&](FILE* f, const std::string& row) -> bool {
        if (survey_truncated_ || survey_serialized_bytes_ + row.size() > cfg_.survey_max_bytes) {
            survey_truncated_ = true;
            return false;
        }
        if (std::fwrite(row.data(), 1, row.size(), f) != row.size()) {
            survey_truncated_ = true;
            return false;
        }
        survey_serialized_bytes_ += row.size();
        return true;
    };
    char line[512];
    for (const SurveyEvent& ev : rec.survey_events) {
        const uint64_t seq = survey_seq_++;
        ++survey_total_events_;
        const bool complete = ev.unknown_flags == 0;
        if (complete)
            ++survey_complete_events_;
        else
            ++survey_incomplete_events_;
        survey_scene_counts_[ev.scene]++;

        const std::string key =
            std::to_string(ev.root_key) + "|" + std::to_string(ev.root_flags) + "|" + ev.schema_spec;
        uint32_t schema_id = 0;
        auto it = survey_schema_ids_.find(key);
        if (it == survey_schema_ids_.end()) {
            schema_id = uint32_t(survey_schema_ids_.size());
            survey_schema_ids_.emplace(key, schema_id);
            std::string sc_row = std::to_string(schema_id) + "\t" + std::to_string(ev.root_key) + "\t" +
                                 std::to_string(ev.root_flags) + "\t" + std::to_string(ev.slot_count) + "\t" +
                                 ev.schema_spec + "\n";
            if (!try_write(survey_schemas_file_, sc_row)) {
                ++survey_truncated_events_;
                continue;
            }
        } else {
            schema_id = it->second;
        }

        const std::pair<uint64_t, uint64_t> prog_key{ev.pso_hash, ev.stage_hash[0]};
        auto prev_it = survey_last_schema_.find(prog_key);
        if (prev_it != survey_last_schema_.end() && prev_it->second.first != schema_id) {
            const uint32_t prev_id = prev_it->second.first;
            const bool same_va = (ev.table_va_hash != 0 && prev_it->second.second == ev.table_va_hash);
            ++survey_transitions_count_;
            if (same_va)
                ++survey_same_addr_mutations_;
            std::snprintf(line, sizeof line, "%llu\t%llu\t%s\t0x%016llx\t0x%016llx\t0x%llx\t%u\t%u\t%u\n",
                          static_cast<unsigned long long>(seq), static_cast<unsigned long long>(ev.frame),
                          ev.scene.c_str(), static_cast<unsigned long long>(ev.pso_hash),
                          static_cast<unsigned long long>(ev.stage_hash[0]),
                          static_cast<unsigned long long>(ev.first_table_va), prev_id, schema_id, unsigned(same_va));
            (void)try_write(survey_transitions_file_, line);
        }
        survey_last_schema_[prog_key] = {schema_id, ev.table_va_hash};

        std::snprintf(
            line, sizeof line,
            "%llu\t%llu\t%u\t%llu\t%u\t%s\t%s\t0x%016llx\t0x%016llx\t0x%016llx\t0x%016llx\t0x%x\t0x%x\t"
            "%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t0x%x\t0x%llx\n",
            static_cast<unsigned long long>(seq), static_cast<unsigned long long>(ev.frame), vk_queue,
            static_cast<unsigned long long>(vk_serial), ev.list_op, survey_kind_name(ev.kind), ev.scene.c_str(),
            static_cast<unsigned long long>(ev.pso_hash), static_cast<unsigned long long>(ev.stage_hash[0]),
            static_cast<unsigned long long>(ev.stage_hash[1]), static_cast<unsigned long long>(ev.stage_hash[2]),
            ev.root_key, ev.root_flags, ev.dim[0], ev.dim[1], ev.dim[2], ev.wg[0], ev.wg[1], ev.wg[2], schema_id,
            unsigned(complete), ev.unknown_flags, static_cast<unsigned long long>(ev.first_table_va));
        if (!try_write(survey_events_file_, line))
            ++survey_truncated_events_;
    }
    std::fflush(survey_events_file_);
    std::fflush(survey_schemas_file_);
    std::fflush(survey_transitions_file_);
    write_survey_summary_locked();
}

void FrameCapture::write_survey_summary_locked() {
    if (!cfg_.survey || cfg_.dir.empty())
        return;
    const std::string path = cfg_.dir + "/survey_summary.json";
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f)
        return;
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"schema_version\": 1,\n");
    std::fprintf(f, "  \"serialized_bytes\": %llu,\n", static_cast<unsigned long long>(survey_serialized_bytes_));
    std::fprintf(f, "  \"budget_bytes\": %llu,\n", static_cast<unsigned long long>(cfg_.survey_max_bytes));
    std::fprintf(f, "  \"truncated\": %s,\n", survey_truncated_ ? "true" : "false");
    std::fprintf(f, "  \"truncated_events\": %llu,\n", static_cast<unsigned long long>(survey_truncated_events_));
    std::fprintf(f, "  \"total_events\": %llu,\n", static_cast<unsigned long long>(survey_total_events_));
    std::fprintf(f, "  \"complete_events\": %llu,\n", static_cast<unsigned long long>(survey_complete_events_));
    std::fprintf(f, "  \"incomplete_events\": %llu,\n", static_cast<unsigned long long>(survey_incomplete_events_));
    std::fprintf(f, "  \"unique_schemas\": %zu,\n", survey_schema_ids_.size());
    std::fprintf(f, "  \"schema_transitions\": %llu,\n", static_cast<unsigned long long>(survey_transitions_count_));
    std::fprintf(f, "  \"same_address_mutations\": %llu,\n",
                 static_cast<unsigned long long>(survey_same_addr_mutations_));
    std::fprintf(f, "  \"scenes\": {");
    bool first = true;
    for (const auto& [sc, cnt] : survey_scene_counts_) {
        std::fprintf(f, "%s\n    \"%s\": %llu", first ? "" : ",", json_escape(sc).c_str(),
                     static_cast<unsigned long long>(cnt));
        first = false;
    }
    std::fprintf(f, "%s}\n}\n", first ? "" : "\n  ");
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
}

namespace {

bool table_slot_is_cbv(const RootParameterLayout& param, uint32_t slot) noexcept {
    if (param.parameter_type != 0)
        return false;
    uint64_t next = 0;
    for (const RootDescriptorRangeLayout& r : param.ranges) {
        const uint64_t first =
            r.offset_in_descriptors_from_table_start == 0xFFFFFFFFu ? next : r.offset_in_descriptors_from_table_start;
        if (r.num_descriptors == 0xFFFFFFFFu) {
            if (r.range_type == 2u && slot >= first)
                return true;
            return false;
        }
        next = first + uint64_t(r.num_descriptors);
        if (r.range_type == 2u && slot >= first && slot < next)
            return true;
    }
    return false;
}

VkImageAspectFlags normalize_packet_view_aspect(const Image& img, VkImageAspectFlags raw) noexcept {
    if ((img.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) == 0)
        return VK_IMAGE_ASPECT_COLOR_BIT;
    if (raw == VK_IMAGE_ASPECT_STENCIL_BIT && (img.aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    if (img.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    if (img.aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    return 0;
}

VkBufferCopy buffer_overlap(uint64_t src, uint64_t src_bytes, uint64_t dst, uint64_t dst_bytes) {
    const uint64_t begin = std::max(src, dst);
    const uint64_t src_off = begin - src;
    const uint64_t dst_off = begin - dst;
    if (src_off >= src_bytes || dst_off >= dst_bytes)
        return {};
    return {src_off, dst_off, std::min(src_bytes - src_off, dst_bytes - dst_off)};
}

std::pair<uint32_t, uint32_t> heap_slots(const VkBufferCopy& overlap) {
    return {uint32_t(overlap.srcOffset / sizeof(HwDescriptorSlot)),
            uint32_t((overlap.srcOffset + overlap.size - 1) / sizeof(HwDescriptorSlot))};
}

} // namespace

bool FrameCapture::prepare_packet_trace(DispatchPacketData& pkt, VkCommandBuffer cmd, uint64_t pso_hash,
                                        const RootBinder* binder, const RootLayout* own_layout) {
    const RootLayout* layout = binder ? binder->layout(!pkt.graphics) : nullptr;
    if (!layout || ((layout->flags | (own_layout ? own_layout->flags : 0u) |
                     (pkt.graphics ? pkt.graphics->pipeline->root_flags : 0u)) &
                    kRootHeapDirectlyIndexed) == 0)
        return true;

    static_assert(sizeof(HwDescriptorSlot) == xlat::kHeapTraceSlotBytes);
    const HeapBinding& heap = binder->resource_heap();
    if (!heap.game_va || !heap.final_va || !heap.bytes || heap.bytes % sizeof(HwDescriptorSlot) ||
        heap.bytes / sizeof(HwDescriptorSlot) > UINT32_MAX || heap.final_va > UINT64_MAX - heap.bytes) {
        pkt.missing_reasons.push_back("bindless:resource_heap:invalid_trace_range");
        return true;
    }
    auto& trace = pkt.trace;
    trace.key = {pso_hash, heap.game_va, heap.bytes};
    {
        std::lock_guard lock(heap_trace_mutex_);
        auto& history = heap_trace_history_[trace.key];
        if (history.probing)
            return false;
        trace.probe = !history.initialized;
        if (trace.probe)
            history.probing = true;
        else
            trace.expected_slots.assign(history.slots.begin(), history.slots.end());
    }
    const uint64_t count = heap.bytes / sizeof(HwDescriptorSlot);
    const uint64_t bytes = sizeof(xlat::HeapTraceHeader) + ((count + 31) / 32) * sizeof(uint32_t);
    if (pkt.staging_slices >= cfg_.max_slices ||
        !allocate_bounded_slice(trace.staging, bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
        pkt.missing_reasons.push_back("bindless:resource_heap:trace_budget");
        return true;
    }
    ++pkt.staging_slices;
    *static_cast<xlat::HeapTraceHeader*>(trace.staging.map) = {heap.final_va, heap.bytes, 0, 0};
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = trace.staging.buffer;
    trace.address = vkGetBufferDeviceAddress(ctx_->device(), &info);
    constexpr size_t clear_start = offsetof(xlat::HeapTraceHeader, heap_written);
    // Command-ordered clear also covers a recording that is submitted more than once.
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdFillBuffer(cmd, trace.staging.buffer, clear_start, bytes - clear_start, 0);
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 pkt.graphics ? VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    return true;
}

DispatchPacketTrace* FrameCapture::packet_trace(Recording& rec, uint32_t pre_op_idx) {
    if (!rec.capture || pre_op_idx >= rec.capture->ops.size())
        return nullptr;
    auto& pkt = rec.capture->ops[pre_op_idx].packet;
    return pkt && pkt->trace.address ? &pkt->trace : nullptr;
}

std::array<uint32_t, 5> PacketLaunch::args(uint32_t index) const {
    if (!indirect)
        return direct;
    std::array<uint32_t, 5> result{};
    std::memcpy(result.data(), indirect + uint64_t(index) * stride, words * sizeof(uint32_t));
    return result;
}

static const uint8_t* packet_pre_data(const DispatchPacketData& pkt, const DispatchPacketBuffer& b) {
    if (b.pre_span >= pkt.pre_spans.size())
        return nullptr;
    const auto& span = pkt.pre_spans[b.pre_span];
    if (!span.staging.map || b.pre_span_offset > span.staging.bytes || b.bytes > span.staging.bytes - b.pre_span_offset)
        return nullptr;
    return static_cast<const uint8_t*>(span.staging.map) + b.pre_span_offset;
}

PacketLaunch frame_capture_detail::read_packet_launch(const FrameCaptureOp& op) {
    const auto& pkt = *op.packet;
    PacketLaunch launch{};
    launch.words = pkt.graphics ? pkt.graphics->argument_words() : 3;
    if (!pkt.indirect) {
        launch.count = 1;
        launch.direct = pkt.graphics ? pkt.graphics->args : std::array<uint32_t, 5>{op.dim[0], op.dim[1], op.dim[2]};
    } else {
        launch.count = pkt.indirect_count;
        if (const auto it = std::ranges::find(pkt.buffers, "draw_count", &DispatchPacketBuffer::source);
            it != pkt.buffers.end()) {
            uint32_t count = 0;
            const auto* data = packet_pre_data(pkt, *it);
            if (data && it->bytes >= sizeof(count))
                std::memcpy(&count, data, sizeof(count));
            launch.count = std::min(launch.count, count);
        }
        const auto it =
            std::ranges::find(pkt.buffers, pkt.graphics ? "draw_args" : "dispatch_args", &DispatchPacketBuffer::source);
        if (launch.count && it != pkt.buffers.end()) {
            const uint32_t bytes = launch.words * sizeof(uint32_t);
            const uint64_t end = uint64_t(launch.count - 1) * it->stride + bytes;
            const auto* data = packet_pre_data(pkt, *it);
            if (it->stride >= bytes && data && end <= it->bytes) {
                launch.indirect = data;
                launch.stride = it->stride;
            }
        }
        if (!launch.indirect)
            launch.count = 0;
    }
    for (uint32_t i = 0; i < launch.count; ++i) {
        const auto args = launch.args(i);
        if (args[0] && args[1] && (launch.words != 3 || args[2])) {
            launch.positive_work = true;
            break;
        }
    }
    return launch;
}

bool FrameCapture::retire_packet_trace(FrameCaptureOp& op, bool positive_work) {
    auto& pkt = *op.packet;
    auto& trace = pkt.trace;
    trace.retired = true;
    if (pkt.indirect && !positive_work) {
        release_packet_budget(trace);
        if (trace.probe) {
            std::lock_guard lock(heap_trace_mutex_);
            heap_trace_history_.at(trace.key).probing = false;
            return false;
        }
        if (zero_work_packets_.contains(trace.slot_budget_key) ||
            std::ranges::any_of(trace.extra_budget_keys,
                                [&](uint64_t key) { return zero_work_packets_.contains(key); }))
            return false;
        zero_work_packets_.insert(trace.slot_budget_key);
        zero_work_packets_.insert(trace.extra_budget_keys.begin(), trace.extra_budget_keys.end());
        return true;
    }
    if ((pkt.root_flags & kRootHeapDirectlyIndexed) == 0)
        return true;
    if (!trace.dispatched) {
        if (trace.probe) {
            std::lock_guard lock(heap_trace_mutex_);
            heap_trace_history_.at(trace.key).probing = false;
        }
        pkt.missing_reasons.push_back("bindless:resource_heap:trace_unavailable");
        return true;
    }

    const auto* header = static_cast<const xlat::HeapTraceHeader*>(trace.staging.map);
    const auto* bitmap = reinterpret_cast<const uint32_t*>(header + 1);
    const size_t words = (trace.staging.bytes - sizeof(*header)) / sizeof(*bitmap);
    auto is_ignored_slot = [&](uint32_t slot) {
        for (const auto& [lo, hi] : trace.ignored_slot_ranges) {
            if (slot >= lo && slot <= hi)
                return true;
        }
        return false;
    };
    // A historical descriptor that this dispatch never read cannot explain touches anywhere in the heap.
    // Only an observed descriptor whose CPU lookup agrees with the execution snapshot supplies a data range.
    std::vector<std::pair<uint32_t, uint32_t>> direct_data_ranges;
    if (pkt.resource_heap_buffer != SIZE_MAX) {
        const auto& heap = pkt.buffers[pkt.resource_heap_buffer];
        const auto* snapshot = packet_pre_data(pkt, heap);
        for (const auto& b : pkt.buffers) {
            if (b.source != "heap_slot" || b.pre_status != "ok" || !snapshot || !b.device_va)
                continue;
            const uint32_t slot = b.slot_index;
            if (slot / 32 >= words || !(bitmap[slot / 32] & (1u << (slot % 32))) || is_ignored_slot(slot))
                continue;
            const auto overlap = buffer_overlap(heap.device_va, heap.bytes, b.device_va, b.bytes);
            if (!overlap.size)
                continue;
            const uint64_t offset = uint64_t(slot) * sizeof(HwDescriptorSlot);
            const auto descriptor = pkt.heap_descriptors.find(offset);
            if (descriptor == pkt.heap_descriptors.end() ||
                std::memcmp(snapshot + offset, &descriptor->second, sizeof(HwDescriptorSlot)))
                continue;
            const auto [first, last] = heap_slots(overlap);
            if (first < slot)
                direct_data_ranges.emplace_back(first, std::min(last, slot - 1));
            if (slot < last)
                direct_data_ranges.emplace_back(std::max(first, slot + 1), last);
        }
    }
    trace.ignored_slot_ranges.insert(trace.ignored_slot_ranges.end(), direct_data_ranges.begin(),
                                     direct_data_ranges.end());
    bool escaped = false;
    bool retry_escape = false;
    bool suppress_retry_write = false;
    constexpr uint32_t kMaxEscapedRetries = 24;
    {
        std::lock_guard lock(heap_trace_mutex_);
        auto& history = heap_trace_history_.at(trace.key);
        history.initialized = true;
        if (trace.probe)
            history.probing = false;
        for (size_t i = 0; i < words; ++i) {
            for (uint32_t bits = bitmap[i]; bits; bits &= bits - 1) {
                const uint32_t slot = uint32_t(32 * i + std::countr_zero(bits));
                if (is_ignored_slot(slot))
                    continue;
                trace.touched_slots.push_back(slot);
                history.slots.insert(slot);
                escaped |= !std::binary_search(trace.expected_slots.begin(), trace.expected_slots.end(), slot);
            }
        }
        if (!trace.probe && escaped && history.escaped_retries < kMaxEscapedRetries) {
            ++history.escaped_retries;
            retry_escape = true;
            // Keep the first escape (diagnostic + test contract) and any final exhausted escape, while skipping
            // intermediate multi-hundred-MiB disk dumps as stochastic bindless shaders saturate their slot set.
            suppress_retry_write = history.escaped_retries > 1;
        }
    }
    if (trace.probe) {
        release_packet_budget(trace);
        return false;
    }
    if (escaped) {
        pkt.missing_reasons.push_back("bindless:resource_heap:untraced_slot_touched");
        if (retry_escape)
            release_packet_budget(trace);
        if (suppress_retry_write)
            return false;
    }
    if (header->heap_written)
        pkt.missing_reasons.push_back("bindless:resource_heap:shader_wrote_descriptor");
    return true;
}

void FrameCapture::release_packet_budget(const DispatchPacketTrace& trace) {
    release_packet_slot(trace.slot_budget_key);
    for (auto key : trace.extra_budget_keys)
        release_packet_slot(key);
}

void FrameCapture::release_packet_trace(DispatchPacketTrace& trace) {
    if (!trace.retired) {
        if (trace.probe) {
            std::lock_guard lock(heap_trace_mutex_);
            if (auto it = heap_trace_history_.find(trace.key); it != heap_trace_history_.end())
                it->second.probing = false;
        }
        release_packet_budget(trace);
    }
    free_slice(trace.staging);
}

bool FrameCapture::copy_packet_span(DispatchPacketData& pkt, VkCommandBuffer cmd, VkBuffer vk_source,
                                    VkDeviceSize vk_offset, uint64_t device_va, uint64_t bytes, size_t& out_span,
                                    uint64_t& out_offset) {
    struct SpanOverlap {
        uint64_t dst_off;
        uint64_t size;
        size_t span_index;
        uint64_t src_off;
    };
    std::vector<SpanOverlap> overlaps;
    // Sample every live GPU byte at most once across all pre-dispatch buffer views in this packet.
    for (size_t i = 0; i < pkt.pre_spans.size(); ++i) {
        const auto& s = pkt.pre_spans[i];
        VkBufferCopy ov{};
        if (s.vk_source == vk_source)
            ov = buffer_overlap(s.vk_offset, s.bytes, vk_offset, bytes);
        else if (s.device_va && device_va)
            ov = buffer_overlap(s.device_va, s.bytes, device_va, bytes);
        if (ov.size == bytes) {
            out_span = i;
            out_offset = ov.srcOffset;
            return true;
        }
        if (ov.size)
            overlaps.push_back({ov.dstOffset, ov.size, i, ov.srcOffset});
    }
    DispatchPacketBufferSpan span{};
    span.vk_source = vk_source;
    span.vk_offset = vk_offset;
    span.device_va = device_va;
    span.bytes = bytes;
    if (pkt.staging_slices >= cfg_.max_slices ||
        !allocate_bounded_slice(span.staging, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return false;
    ++pkt.staging_slices;
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);

    std::sort(overlaps.begin(), overlaps.end(),
              [](const SpanOverlap& a, const SpanOverlap& c) { return a.dst_off < c.dst_off; });
    uint64_t copied = 0;
    for (const auto& ov : overlaps) {
        if (ov.dst_off > copied) {
            const VkBufferCopy gap{vk_offset + copied, copied, ov.dst_off - copied};
            vkCmdCopyBuffer(cmd, vk_source, span.staging.buffer, 1, &gap);
            copied = ov.dst_off;
        }
        const uint64_t ov_end = ov.dst_off + ov.size;
        if (ov_end > copied) {
            const uint64_t skip = copied - ov.dst_off;
            const VkBufferCopy sub{ov.src_off + skip, copied, ov_end - copied};
            vkCmdCopyBuffer(cmd, pkt.pre_spans[ov.span_index].staging.buffer, span.staging.buffer, 1, &sub);
            copied = ov_end;
        }
    }
    if (copied < bytes) {
        const VkBufferCopy tail{vk_offset + copied, copied, bytes - copied};
        vkCmdCopyBuffer(cmd, vk_source, span.staging.buffer, 1, &tail);
    }
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    out_span = pkt.pre_spans.size();
    out_offset = 0;
    pkt.pre_spans.push_back(std::move(span));
    return true;
}

void FrameCapture::packet_copy_buffer(DispatchPacketData& pkt, VkCommandBuffer cmd, DispatchPacketBuffer& b) {
    auto& status = b.pre_status;
    const uint32_t heap_slot = b.source == "heap_slot" ? b.slot_index : UINT32_MAX;
    if (!b.bytes) {
        status = "empty";
        return;
    }
    if (!b.vk_source) {
        if (status != "short_backing")
            status = "no_backing";
        pkt.missing("buffer:" + b.name + ":" + status, heap_slot);
        return;
    }
    size_t span_idx = SIZE_MAX;
    uint64_t span_off = 0;
    if (!copy_packet_span(pkt, cmd, b.vk_source, b.vk_offset, b.device_va, b.bytes, span_idx, span_off)) {
        status = "over_budget";
        pkt.missing("buffer:" + b.name + ":over_budget", heap_slot);
        return;
    }
    b.pre_span = span_idx;
    b.pre_span_offset = span_off;
    status = "ok";
}

void FrameCapture::flush_packet_pre_buffers(DispatchPacketData& pkt, VkCommandBuffer cmd) {
    std::vector<size_t> pending;
    pending.reserve(pkt.buffers.size());
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        auto& b = pkt.buffers[i];
        if (b.pre_span != SIZE_MAX || (b.pre_status != "pending" && b.pre_status != "short_backing"))
            continue;
        if (!b.bytes) {
            b.pre_status = "empty";
            continue;
        }
        if (!b.vk_source) {
            if (b.pre_status != "short_backing")
                b.pre_status = "no_backing";
            pkt.missing("buffer:" + b.name + ":" + b.pre_status, b.source == "heap_slot" ? b.slot_index : UINT32_MAX);
            continue;
        }
        pending.push_back(i);
    }
    if (pending.empty())
        return;
    // Coalesce strictly overlapping views of the same VkBuffer into one atomic pre-dispatch readback span.
    std::sort(pending.begin(), pending.end(), [&](size_t a, size_t c) {
        const auto& ba = pkt.buffers[a];
        const auto& bc = pkt.buffers[c];
        if (ba.vk_source != bc.vk_source)
            return ba.vk_source < bc.vk_source;
        if (ba.vk_offset != bc.vk_offset)
            return ba.vk_offset < bc.vk_offset;
        if (ba.bytes != bc.bytes)
            return ba.bytes > bc.bytes;
        return a < c;
    });
    size_t pos = 0;
    while (pos < pending.size()) {
        const auto& first = pkt.buffers[pending[pos]];
        const VkBuffer vk_source = first.vk_source;
        const VkDeviceSize start = first.vk_offset;
        uint64_t bytes = first.bytes;
        uint64_t device_va = first.device_va;
        size_t end = pos + 1;
        while (end < pending.size()) {
            const auto& cur = pkt.buffers[pending[end]];
            if (cur.vk_source != vk_source || cur.vk_offset - start >= bytes)
                break;
            const uint64_t rel_end = (cur.vk_offset - start) + cur.bytes;
            if (rel_end > bytes)
                bytes = rel_end;
            if (!device_va && cur.device_va)
                device_va = cur.device_va - (cur.vk_offset - start);
            ++end;
        }
        size_t span_idx = SIZE_MAX;
        uint64_t base_off = 0;
        if (copy_packet_span(pkt, cmd, vk_source, start, device_va, bytes, span_idx, base_off)) {
            for (size_t k = pos; k < end; ++k) {
                auto& b = pkt.buffers[pending[k]];
                b.pre_span = span_idx;
                b.pre_span_offset = base_off + (b.vk_offset - start);
                b.pre_status = "ok";
            }
        } else {
            std::vector<size_t> failed(pending.begin() + ptrdiff_t(pos), pending.begin() + ptrdiff_t(end));
            std::sort(failed.begin(), failed.end());
            for (size_t idx : failed) {
                auto& b = pkt.buffers[idx];
                b.pre_status = "over_budget";
                pkt.missing("buffer:" + b.name + ":over_budget", b.source == "heap_slot" ? b.slot_index : UINT32_MAX);
            }
        }
        pos = end;
    }
}

void FrameCapture::capture_packet_pre(FrameCaptureRecording& rec, FrameCaptureOp& op, VkCommandBuffer cmd,
                                      bool indirect, const RootBinder* binder, const TableUavSlots* shader_uavs,
                                      const FrameCaptureIndirectArgs* args, const RootLayout* own_layout,
                                      const ShaderUsedTableSlots* used_slots) {
    DispatchPacketData& pkt = *op.packet;
    pkt.scene = active_scene();
    pkt.indirect = indirect;
    if (args) {
        pkt.indirect_count = args->count;
        pkt.indirect_stride = args->stride;
    }
    auto capture_args = [&] {
        if (!indirect)
            return;
        if (args && args->count && args->buffer != VK_NULL_HANDLE) {
            DispatchPacketBuffer b{};
            b.name = pkt.graphics ? "draw_args" : "dispatch_args";
            b.source = b.name;
            b.access = "indirect";
            b.guest_va = args->guest;
            b.device_va = args->device;
            b.stride = args->stride;
            b.num_records = args->count;
            const uint32_t words = pkt.graphics ? pkt.graphics->argument_words() : 3;
            b.bytes = uint64_t(args->count - 1) * args->stride + words * sizeof(uint32_t);
            b.vk_source = args->buffer;
            b.vk_offset = args->offset;
            pkt.buffers.push_back(std::move(b));
        } else {
            pkt.missing_reasons.push_back("indirect_args_missing");
        }
    };

    if (!binder) {
        capture_args();
        flush_packet_pre_buffers(pkt, cmd);
        pkt.missing_reasons.push_back("no_root_binder");
        return;
    }
    pkt.root_key = binder->bound_key(!pkt.graphics);
    pkt.table_form = !pkt.graphics && binder->table_form();
    const RootLayout* layout = binder->layout(!pkt.graphics);
    if (!layout) {
        capture_args();
        flush_packet_pre_buffers(pkt, cmd);
        pkt.missing_reasons.push_back("no_root_layout");
        return;
    }
    const uint32_t eff_flags = layout->flags | (own_layout ? own_layout->flags : 0u) |
                               (pkt.graphics ? pkt.graphics->pipeline->root_flags : 0u);
    pkt.root_flags = eff_flags;
    const HeapBinding& rh = binder->resource_heap();
    const auto add_ignored_slot = [&](uint32_t slot) { pkt.trace.ignored_slot_ranges.emplace_back(slot, slot); };
    const auto add_ignored_va_range = [&](uint64_t dev_va, uint64_t bytes) {
        if (!rh.final_va || !dev_va)
            return;
        const auto overlap = buffer_overlap(rh.final_va, rh.bytes, dev_va, bytes);
        if (overlap.size)
            pkt.trace.ignored_slot_ranges.push_back(heap_slots(overlap));
    };
    const TableUavSlots uav_slots = (shader_uavs && shader_uavs->known) ? *shader_uavs : table_uav_slots(*layout);
    constexpr uint32_t kMaxPacketTableSlots = 256u;
    if (pkt.trace.probe) {
        capture_args();
        flush_packet_pre_buffers(pkt, cmd);
        // On a trace probe, skip staging copies but still record root-table and bound-buffer address ranges that fall
        // inside the resource heap (transient CBVs/SRVs live in the same linear ring) so data loads are not mistaken
        // for bindless descriptor fetches.
        if (rh.game_va && rh.final_va && rh.bytes) {
            auto probe_table_slot = [&](uint64_t table_va, uint32_t s) {
                const uint64_t offset = table_va - rh.game_va + uint64_t(s) * sizeof(HwDescriptorSlot);
                add_ignored_slot(uint32_t(offset / sizeof(HwDescriptorSlot)));
                HwDescriptorSlot descriptor{};
                const auto* guest = reinterpret_cast<const void*>(rh.game_va + offset);
                const uint64_t read_va =
                    reinterpret_cast<uintptr_t>(memory::descriptor_read_ptr(guest, sizeof(descriptor)));
                if (!read_guest_bytes(read_va, reinterpret_cast<uint8_t*>(&descriptor), sizeof(descriptor)))
                    return;
                const auto& w = descriptor.words;
                if (native_abi::slot_is_buffer(w) && (w[3] >> 30) == 0 && w[3] != 0) {
                    const uint64_t low48 = uint64_t(w[0]) | (uint64_t(w[1] & 0xffffu) << 32);
                    const uint64_t dev_va = (low48 ^ (1ull << 47)) - (1ull << 47);
                    add_ignored_va_range(dev_va, gfx10_buf_scalar_extent(w[1], w[2]));
                }
            };
            for (uint32_t p = 0; p < layout->parameters.size() && p < RootValues::kMaxParameters; ++p) {
                const auto& param = layout->parameters[p];
                const uint64_t val = binder->view_value(!pkt.graphics, p) & RootValues::kValueMask;
                if (!val)
                    continue;
                if (param.parameter_type == 2 || param.parameter_type == 3 || param.parameter_type == 4) {
                    memory::GpuMemory::CaptureRange cr{};
                    const auto span = ctx_->gpu_memory().try_resolve(val, 64);
                    if (span.buffer) {
                        (void)ctx_->gpu_memory().existing_capture_span(val, span.device_address, 64, &cr);
                        const uint64_t bytes =
                            cr.bytes ? std::min<uint64_t>(cr.bytes - (span.device_address - cr.address), 16ull << 20)
                                     : 0;
                        add_ignored_va_range(span.device_address, bytes);
                    }
                    continue;
                }
                if (param.parameter_type != 0 || val < rh.game_va || val >= rh.game_va + rh.bytes)
                    continue;
                const uint64_t avail_slots = (rh.game_va + rh.bytes - val) / sizeof(HwDescriptorSlot);
                if (used_slots && used_slots->known && !used_slots->table_dynamic(p)) {
                    for (const auto& us : used_slots->slots) {
                        if (us.param == p && us.slot < avail_slots)
                            probe_table_slot(val, us.slot);
                    }
                    continue;
                }
                const RootParameterLayout* eff_param =
                    (own_layout && p < own_layout->parameters.size() && own_layout->parameters[p].parameter_type == 0)
                        ? &own_layout->parameters[p]
                        : &param;
                uint32_t end = table_slots(*eff_param);
                if (end != UINT32_MAX) {
                    for (uint32_t r = 0; r < uav_slots.runs; ++r)
                        if (uav_slots.run[r].parameter == p)
                            end = std::max(end, uint32_t(uav_slots.run[r].first + uav_slots.run[r].count));
                }
                end = uint32_t(std::min<uint64_t>(std::min(end, kMaxPacketTableSlots), avail_slots));
                for (uint32_t s = 0; s < end; ++s)
                    probe_table_slot(val, s);
            }
        }
        return;
    }
    // Snapshot the resource heap before copying any potentially overlapping buffer views.
    pkt.res_heap_game_va = rh.game_va;
    pkt.res_heap_final_va = rh.final_va;
    pkt.res_heap_bytes = rh.bytes;
    auto capture_heap = [&](const HeapBinding& heap, const char* name) {
        if (!heap.game_va || !heap.bytes) {
            pkt.missing_reasons.push_back(std::string("bindless:") + name + ":unbound");
            return;
        }
        DispatchPacketBuffer b{};
        b.name = name;
        b.source = name;
        b.access = "heap";
        b.guest_va = heap.game_va;
        b.device_va = heap.final_va;
        b.bytes = heap.bytes;
        const auto span = ctx_->gpu_memory().existing_capture_span(b.guest_va, b.device_va, b.bytes);
        b.vk_source = span.buffer;
        b.vk_offset = span.offset;
        pkt.buffers.push_back(std::move(b));
    };
    if ((rh.game_va && rh.bytes) || (eff_flags & kRootHeapDirectlyIndexed)) {
        const size_t index = pkt.buffers.size();
        capture_heap(rh, "resource_heap");
        if (pkt.buffers.size() > index)
            pkt.resource_heap_buffer = index;
    }
    if (eff_flags & kSamplerHeapDirectlyIndexed) {
        const HeapBinding& sh = binder->sampler_heap();
        pkt.smp_heap_game_va = sh.game_va;
        pkt.smp_heap_final_va = sh.final_va;
        pkt.smp_heap_bytes = sh.bytes;
        if (sh.bytes % sizeof(HwSamplerDescriptor))
            pkt.missing_reasons.push_back("bindless:sampler_heap:misaligned_size");
        else
            capture_heap(sh, "sampler_heap");
    }
    capture_args();

    // 3. Snapshot live BDA address ranges for range-table/relocation reconstruction.
    {
        std::lock_guard<std::mutex> lock(views_mutex_);
        pkt.bda_ranges.reserve(buffer_views_.size() + 1);
        for (const auto& [dev_va, gv] : buffer_views_)
            pkt.bda_ranges.push_back({gv.first, dev_va, gv.second});
    }
    if (rh.game_va && rh.final_va && rh.bytes)
        pkt.bda_ranges.push_back({rh.game_va, rh.final_va, rh.bytes});
    coalesce_bda_ranges(pkt.bda_ranges);

    // 4. Root parameters, direct tables, reachable buffers, and reachable SRV/UAV images.
    const DescriptorHeapStore& heaps = ctx_->descriptor_heaps();

    auto read_descriptor = [&](uint64_t offset, HwDescriptorSlot& descriptor) {
        // Root tables can alias absolute bindless slots. Resolve them from the same CPU snapshot.
        if (const auto it = pkt.heap_descriptors.find(offset); it != pkt.heap_descriptors.end()) {
            descriptor = it->second;
            return true;
        }
        const auto* guest = reinterpret_cast<const void*>(rh.game_va + offset);
        const uint64_t read_va = reinterpret_cast<uintptr_t>(memory::descriptor_read_ptr(guest, sizeof(descriptor)));
        if (!read_guest_bytes(read_va, reinterpret_cast<uint8_t*>(&descriptor), sizeof(descriptor)))
            return false;
        if (eff_flags & kRootHeapDirectlyIndexed)
            pkt.heap_descriptors.emplace(offset, descriptor);
        return true;
    };

    std::map<std::pair<const Image*, VkImageAspectFlags>, size_t> image_inputs;
    auto capture_image = [&](uint32_t p, uint32_t s, const uint32_t* w, uint32_t word, bool is_uav, bool direct,
                             const char* suffix = "") {
        const uint32_t owner_idx = w[word] & (DescriptorHeapStore::kMaxImageIndex - 1);
        if (!owner_idx)
            return;
        DispatchPacketImage im{};
        im.name = direct ? "heap_img_" + std::to_string(s) + "_" + std::to_string(word)
                         : "img_" + std::to_string(p) + "_" + std::to_string(s) + suffix;
        im.access = is_uav ? "uav" : "srv";
        im.param_index = p;
        im.slot_index = s;
        im.heap_index = owner_idx;
        im.descriptor_word = direct ? word : UINT32_MAX;
        im.replaced = heaps.replaced(owner_idx);
        im.writable = is_uav;
        const uint32_t heap_slot = direct ? s : UINT32_MAX;
        bool empty_mip_range = false;
        bool twin_unbound = false;
        heaps.with_owner(owner_idx, [&](void* o) {
            const auto* v = static_cast<const ImageView*>(o);
            if (v && heaps.storage_twin(owner_idx)) {
                // The heap keeps the depth view as owner. The translator has already prepared any twin the launch
                // uses, so read the published storage view without creating a new one or changing coherence.
                v = v->twin.load(std::memory_order_acquire);
                twin_unbound = v == nullptr;
            }
            if (!v || !v->image || !v->image->try_retain())
                return;
            empty_mip_range = v->key.empty_mip_range;
            Image* img = v->image;
            im.image = img;
            im.view_generation = heaps.image_slot_gen(owner_idx);
            im.image_id = img->image_id;
            im.guest_va = img->guest_va;
            im.dxgi_format = img->dxgi_format;
            im.vk_format = img->format;
            im.view_vk_format = v->key.format;
            im.image_type = img->type;
            im.view_type = v->key.type;
            im.view_aspect = normalize_packet_view_aspect(*img, v->key.aspect);
            im.width = img->width;
            im.height = img->height;
            im.depth = img->depth;
            im.layers = img->layers;
            im.mips = img->mips;
            im.base_mip = v->key.base_mip;
            im.mip_count = v->key.mip_count;
            im.base_layer = v->key.base_layer;
            im.layer_count = v->key.layer_count;
            if (!is_uav)
                std::memcpy(im.swizzle, v->key.swizzle, 4);
        });
        if (!im.image) {
            im.pre_status = twin_unbound ? "storage_twin_unbound" : "missing_owner";
            pkt.missing("image:" + im.name + ":" + im.pre_status, heap_slot);
        } else if (empty_mip_range ||
                   !packet_image_supported(im.image->type, im.image->aspects, im.image->samples, im.image->usage) ||
                   im.view_aspect == 0) {
            im.pre_status = "unsupported_image";
            pkt.missing("image:" + im.name + ":unsupported_image", heap_slot);
        } else if (direct && (heaps.rebind_inflight(owner_idx) || heaps.publish_inflight(owner_idx) ||
                              (im.image->newly_created_unpublished.load(std::memory_order_acquire) &&
                               !im.image->published_to_gpu.load(std::memory_order_acquire)))) {
            im.pre_status = "image_not_published";
            pkt.missing("image:" + im.name + ":image_not_published", heap_slot);
        } else if (const auto it = image_inputs.find({im.image, im.view_aspect}); it != image_inputs.end()) {
            im.pre_owner = it->second;
            im.pre_status = "ok";
        } else {
            if (pkt.staging_slices >= cfg_.max_slices)
                im.pre_staging.skipped_budget = true;
            else
                copy_mips(cmd, *im.image, im.pre_staging, im.view_aspect);
            if (im.pre_staging.map) {
                ++pkt.staging_slices;
                im.pre_status = "ok";
                image_inputs.emplace(std::pair{im.image, im.view_aspect}, pkt.images.size());
            } else if (im.pre_staging.skipped_format) {
                im.pre_status = "unsupported_image";
                pkt.missing("image:" + im.name + ":unsupported_image", heap_slot);
            } else {
                im.pre_status = "over_budget";
                pkt.missing("image:" + im.name + ":over_budget", heap_slot);
            }
        }
        if (im.writable)
            im.post_status = "pending";
        pkt.images.push_back(std::move(im));
    };
    auto capture_buffer = [&](uint32_t p, uint32_t s, const uint32_t* w, bool is_uav, bool is_cbv, bool direct) {
        DispatchPacketBuffer b{};
        const char* prefix = is_uav ? "uav_" : (is_cbv ? "cbv_" : "srv_");
        b.name = direct ? "heap_buf_" + std::to_string(s) : prefix + std::to_string(p) + "_" + std::to_string(s);
        b.source = direct ? "heap_slot" : "table_slot";
        b.access = is_uav ? "uav" : (is_cbv ? "cbv" : "srv");
        b.param_index = p;
        b.slot_index = s;
        const uint64_t low48 = uint64_t(w[0]) | (uint64_t(w[1] & 0xffffu) << 32);
        b.device_va = (low48 ^ (1ull << 47)) - (1ull << 47);
        b.guest_va = game_address_of(b.device_va);
        if (!b.guest_va && rh.final_va && b.device_va >= rh.final_va && b.device_va - rh.final_va < rh.bytes)
            b.guest_va = rh.game_va + (b.device_va - rh.final_va);
        b.stride = (w[1] >> 16) & 0x3fffu;
        b.num_records = w[2];
        b.word3 = w[3];
        b.bytes = gfx10_buf_scalar_extent(w[1], w[2]);
        b.writable = is_uav;
        if (!direct)
            add_ignored_va_range(b.device_va, b.bytes);
        if (b.device_va && b.bytes) {
            const auto span =
                ctx_->gpu_memory().existing_capture_span(b.guest_va, b.device_va, b.bytes, nullptr, &b.guest_va);
            b.vk_source = span.buffer;
            b.vk_offset = span.offset;
            if (!span.buffer &&
                ctx_->gpu_memory().existing_capture_span(b.guest_va, b.device_va, 1, nullptr, &b.guest_va).buffer)
                b.pre_status = "short_backing";
        }
        if (direct)
            packet_copy_buffer(pkt, cmd, b);
        if (b.writable)
            b.post_status = "pending";
        pkt.buffers.push_back(std::move(b));
    };

    for (uint32_t p = 0; p < layout->parameters.size() && p < RootValues::kMaxParameters; ++p) {
        const auto& param = layout->parameters[p];
        DispatchPacketRootParam rp{};
        rp.index = p;
        rp.type = param.parameter_type;
        rp.value = binder->view_value(!pkt.graphics, p) & RootValues::kValueMask;
        if (param.parameter_type == 1) {
            const uint32_t n = std::min<uint32_t>(param.constants.num_32bit_values, kMaxRootConstants);
            const uint32_t* d = binder->constants_data(!pkt.graphics, p);
            rp.constants.resize(n, 0);
            if (d)
                std::memcpy(rp.constants.data(), d, n * sizeof(uint32_t));
        } else if (param.parameter_type == 0 && rp.value >= rh.game_va && rp.value < rh.game_va + rh.bytes) {
            rp.table_offset = rp.value - rh.game_va;
        }
        pkt.root_params.push_back(rp);

        if (param.parameter_type == 2 || param.parameter_type == 3 || param.parameter_type == 4) {
            // Root CBV (2), SRV (3), UAV (4)
            if (rp.value) {
                DispatchPacketBuffer rb{};
                rb.name = "root_" + std::to_string(p);
                rb.source = "root_view";
                rb.access = param.parameter_type == 4 ? "uav" : (param.parameter_type == 2 ? "cbv" : "srv");
                rb.param_index = p;
                rb.guest_va = rp.value;
                rb.writable = (param.parameter_type == 4);
                memory::GpuMemory::CaptureRange cr{};
                const auto span = ctx_->gpu_memory().try_resolve(rp.value, 64);
                rb.device_va = span.device_address;
                if (span.buffer) {
                    const auto exact = ctx_->gpu_memory().existing_capture_span(rp.value, span.device_address, 64, &cr);
                    rb.vk_source = exact.buffer;
                    rb.vk_offset = exact.offset;
                    rb.bytes =
                        cr.bytes ? std::min<uint64_t>(cr.bytes - (span.device_address - cr.address), 16ull << 20) : 0;
                }
                if (rb.bytes) {
                    add_ignored_va_range(rb.device_va, rb.bytes);
                } else {
                    rb.pre_status = "no_backing";
                    pkt.missing_reasons.push_back("buffer:" + rb.name + ":no_backing");
                }
                if (rb.writable)
                    rb.post_status = "pending";
                pkt.buffers.push_back(std::move(rb));
            }
            continue;
        }
        if (param.parameter_type != 0 || !rp.value)
            continue;
        if (rp.value < rh.game_va || rp.value >= rh.game_va + rh.bytes) {
            pkt.missing_reasons.push_back("table:" + std::to_string(p) + ":outside_resource_heap");
            continue;
        }
        auto is_uav_slot = [&](uint32_t s) -> bool {
            for (uint32_t r = 0; r < uav_slots.runs; ++r) {
                const auto& run = uav_slots.run[r];
                if (run.parameter == p && s >= run.first && s - run.first < run.count)
                    return true;
            }
            return false;
        };

        auto capture_table_slot = [&](uint32_t s, bool is_uav, bool is_cbv) {
            HwDescriptorSlot descriptor{};
            const uint64_t offset = rp.value - rh.game_va + uint64_t(s) * sizeof(descriptor);
            add_ignored_slot(uint32_t(offset / sizeof(descriptor)));
            pkt.table_descriptor_offsets.insert(offset);
            if (!read_descriptor(offset, descriptor)) {
                pkt.missing_reasons.push_back("table:" + std::to_string(p) + "_" + std::to_string(s) + ":unreadable");
                return;
            }
            const auto& w = descriptor.words;
            if (native_abi::slot_is_image(w)) {
                const uint32_t word = is_uav && (w[7] & (DescriptorHeapStore::kMaxImageIndex - 1)) ? 7u : 0u;
                capture_image(p, s, w, word, is_uav, false);
                // A twin UAV's sampled descriptor still points to the original depth/stencil plane.
                if (word == 7 && heaps.storage_twin(w[7] & (DescriptorHeapStore::kMaxImageIndex - 1)))
                    capture_image(p, s, w, 0, false, false, "_srv");
            } else if ((w[3] >> 30) == 0 && w[3] != 0) {
                capture_buffer(p, s, w, is_uav, is_cbv, false);
            } else if (w[0] | w[1] | w[2] | w[3]) {
                pkt.missing_reasons.push_back("table:" + std::to_string(p) + "_" + std::to_string(s) +
                                              ":unsupported_descriptor");
            }
        };

        const uint64_t avail_slots = (rh.game_va + rh.bytes - rp.value) / 32u;
        if (used_slots && used_slots->known && !used_slots->table_dynamic(p)) {
            pkt.used_slots_filtered = true;
            for (const auto& us : used_slots->slots) {
                if (us.param != p)
                    continue;
                if (us.slot >= avail_slots) {
                    pkt.missing_reasons.push_back("table:" + std::to_string(p) + "_" + std::to_string(us.slot) +
                                                  ":outside_resource_heap");
                    continue;
                }
                const bool is_uav = (us.resource_type == 3u) || is_uav_slot(us.slot);
                const bool is_cbv = !is_uav && (us.resource_type == 2u);
                capture_table_slot(us.slot, is_uav, is_cbv);
            }
            continue;
        }

        const RootParameterLayout* eff_param =
            (own_layout && p < own_layout->parameters.size() && own_layout->parameters[p].parameter_type == 0)
                ? &own_layout->parameters[p]
                : &param;
        uint32_t end = table_slots(*eff_param);
        if (end != UINT32_MAX) {
            for (uint32_t r = 0; r < uav_slots.runs; ++r)
                if (uav_slots.run[r].parameter == p)
                    end = std::max(end, uint32_t(uav_slots.run[r].first + uav_slots.run[r].count));
        }
        if (end > kMaxPacketTableSlots) {
            end = kMaxPacketTableSlots;
            pkt.missing_reasons.push_back("table:" + std::to_string(p) + ":slots_truncated");
        }
        end = uint32_t(std::min<uint64_t>(end, avail_slots));
        for (uint32_t s = 0; s < end; ++s) {
            const bool is_uav = is_uav_slot(s);
            const bool is_cbv = !is_uav && table_slot_is_cbv(*eff_param, s);
            capture_table_slot(s, is_uav, is_cbv);
        }
    }

    // Copy all non-speculative pre-dispatch buffers once, coalescing overlapping views before bindless slots run.
    flush_packet_pre_buffers(pkt, cmd);

    if (!(eff_flags & kRootHeapDirectlyIndexed) || !rh.game_va || !rh.bytes)
        return;
    if (rh.bytes % sizeof(HwDescriptorSlot) || rh.bytes / sizeof(HwDescriptorSlot) > UINT32_MAX) {
        pkt.missing_reasons.push_back("bindless:resource_heap:invalid_size");
        return;
    }
    for (const uint32_t slot : pkt.trace.expected_slots) {
        HwDescriptorSlot descriptor{};
        if (!read_descriptor(uint64_t(slot) * sizeof(descriptor), descriptor)) {
            pkt.missing("bindless:resource_heap:unreadable:" + std::to_string(slot), slot);
            continue;
        }
        const auto& w = descriptor.words;
        if (!(w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]))
            continue;
        if ((w[3] >> 31) != 0) {
            capture_image(0, slot, w, 0, false, true);
            capture_image(0, slot, w, 7, true, true);
            // Word 6 is an R64 storage index only on a UAV; an SRV's word 6 is its meta word (native_binding_abi.h),
            // kept as it is in the replayed heap.
            if (const uint32_t wide = native_abi::image_uav_wide_index(w);
                wide && wide != (w[7] & native_abi::kImageIndexMask))
                capture_image(0, slot, w, 6, true, true);
        } else if (w[3] && native_abi::slot_is_buffer(w)) {
            // V# carries no read/write tag. Capture both sides of the dispatch.
            capture_buffer(0, slot, w, true, false, true);
        } else {
            pkt.missing("bindless:resource_heap:unsupported_descriptor:" + std::to_string(slot), slot);
        }
    }
}

void FrameCapture::capture_packet_post(FrameCaptureOp& op, VkCommandBuffer cmd) {
    if (!op.packet)
        return;
    DispatchPacketData& pkt = *op.packet;
    if (pkt.trace.dispatched)
        emit_barrier(cmd,
                     (pkt.graphics ? VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) |
                         VK_PIPELINE_STAGE_2_CLEAR_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    for (auto& b : pkt.buffers) {
        if (!b.writable)
            continue;
        const uint32_t heap_slot = b.source == "heap_slot" ? b.slot_index : UINT32_MAX;
        if (b.vk_source == VK_NULL_HANDLE || !b.bytes) {
            b.post_status = "no_backing";
            pkt.missing("buffer:" + b.name + ":post_no_backing", heap_slot);
            continue;
        }
        if (pkt.staging_slices >= cfg_.max_slices || !allocate_bounded_slice(b.post_staging, b.bytes)) {
            b.post_status = "over_budget";
            pkt.missing("buffer:" + b.name + ":post_over_budget", heap_slot);
            continue;
        }
        emit_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        ++pkt.staging_slices;
        VkBufferCopy region{b.vk_offset, 0, b.bytes};
        vkCmdCopyBuffer(cmd, b.vk_source, b.post_staging.buffer, 1, &region);
        emit_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        b.post_status = "ok";
    }
    std::map<std::pair<const Image*, VkImageAspectFlags>, size_t> image_outputs;
    for (size_t i = 0; i < pkt.images.size(); ++i) {
        auto& im = pkt.images[i];
        if (!im.writable)
            continue;
        const uint32_t heap_slot = im.descriptor_word != UINT32_MAX ? im.slot_index : UINT32_MAX;
        if (im.pre_status != "ok") {
            im.post_status = im.pre_status;
            continue;
        }
        if (const auto it = image_outputs.find({im.image, im.view_aspect}); it != image_outputs.end()) {
            im.post_owner = it->second;
            im.post_status = "ok";
            continue;
        }
        if (pkt.staging_slices >= cfg_.max_slices)
            im.post_staging.skipped_budget = true;
        else
            copy_mips(cmd, *im.image, im.post_staging, im.view_aspect);
        if (im.post_staging.map) {
            ++pkt.staging_slices;
            im.post_status = "ok";
            image_outputs.emplace(std::pair{im.image, im.view_aspect}, i);
        } else if (im.post_staging.skipped_format) {
            im.post_status = "unsupported_image";
            pkt.missing("image:" + im.name + ":post_unsupported_image", heap_slot);
        } else {
            im.post_status = "over_budget";
            pkt.missing("image:" + im.name + ":post_over_budget", heap_slot);
        }
    }
}

void FrameCapture::remember_compute_program(uint64_t hash, const void* bytes, size_t size) {
    // Only copy explicitly targeted programs. A survey must never retain the whole corpus.
    if (!cfg_.dispatch_packet || !cfg_.matches_focus_hash(hash) || !bytes || !size)
        return;
    const auto* begin = static_cast<const uint8_t*>(bytes);
    std::lock_guard lock(io_mutex_);
    compute_programs_.try_emplace(hash, begin, begin + size);
}

void FrameCapture::write_dispatch_packet_locked(uint64_t seq, const Recording& rec, const FrameCaptureOp& op,
                                                uint32_t vk_queue, uint64_t vk_serial, const PacketLaunch& launch) {
    const DispatchPacketData& pkt = *op.packet;
    char dir_buf[64];
    std::snprintf(dir_buf, sizeof dir_buf, "/packet_%05llu", static_cast<unsigned long long>(seq));
    const std::string pdir = cfg_.dir + dir_buf;
    if (!ensure_dir(pdir))
        return;

    std::vector<std::string> missing = pkt.missing_reasons;
    const auto groups = pkt.graphics ? std::array<uint32_t, 5>{} : launch.args(0);
    const auto touched = [&](uint32_t slot) {
        return std::binary_search(pkt.trace.touched_slots.begin(), pkt.trace.touched_slots.end(), slot);
    };
    const auto keep_buffer = [&](const DispatchPacketBuffer& b) {
        return b.source != "heap_slot" || touched(b.slot_index);
    };
    const auto keep_image = [&](const DispatchPacketImage& im) {
        return im.descriptor_word == UINT32_MAX || touched(im.slot_index);
    };
    for (const auto& [slot, reason] : pkt.heap_missing_reasons)
        if (touched(slot))
            missing.push_back(reason);

    for (const auto& b : pkt.buffers) {
        const auto* data = b.source == "resource_heap" ? packet_pre_data(pkt, b) : nullptr;
        if (!data)
            continue;
        for (const auto& [offset, descriptor] : pkt.heap_descriptors) {
            if (!pkt.table_descriptor_offsets.contains(offset) && !touched(uint32_t(offset / sizeof(HwDescriptorSlot))))
                continue;
            if (std::memcmp(data + offset, &descriptor, sizeof(descriptor))) {
                missing.push_back("bindless:resource_heap:changed_before_dispatch");
                break;
            }
        }
    }

    // Write binary blobs for buffers & images. Contained buffer views reuse their containing owner's pre_file.
    auto owner_rank = [](const DispatchPacketBuffer& b) -> int {
        if (b.source == "resource_heap")
            return 3;
        if (b.source == "sampler_heap")
            return 2;
        return b.writable ? 0 : 1;
    };
    auto better_owner = [&](size_t a, size_t c) {
        const auto& ba = pkt.buffers[a];
        const auto& bc = pkt.buffers[c];
        if (ba.bytes != bc.bytes)
            return ba.bytes > bc.bytes;
        const int ra = owner_rank(ba);
        const int rc = owner_rank(bc);
        if (ra != rc)
            return ra > rc;
        return a < c;
    };
    auto contains_pre = [&](size_t outer_idx, size_t inner_idx, uint64_t& rel_offset) {
        const auto& outer = pkt.buffers[outer_idx];
        const auto& inner = pkt.buffers[inner_idx];
        if (outer.pre_span == inner.pre_span && outer.pre_span != SIZE_MAX) {
            if (outer.pre_span_offset <= inner.pre_span_offset &&
                inner.pre_span_offset - outer.pre_span_offset <= outer.bytes &&
                inner.bytes <= outer.bytes - (inner.pre_span_offset - outer.pre_span_offset)) {
                rel_offset = inner.pre_span_offset - outer.pre_span_offset;
                return true;
            }
            return false;
        }
        if (outer.vk_source && outer.vk_source == inner.vk_source && outer.vk_offset <= inner.vk_offset &&
            inner.vk_offset - outer.vk_offset <= outer.bytes &&
            inner.bytes <= outer.bytes - (inner.vk_offset - outer.vk_offset)) {
            rel_offset = inner.vk_offset - outer.vk_offset;
            return true;
        }
        return false;
    };
    std::vector<size_t> pre_owner(pkt.buffers.size(), SIZE_MAX);
    std::vector<uint64_t> pre_owner_off(pkt.buffers.size(), 0);
    std::vector<uint8_t> has_pre(pkt.buffers.size(), 0);
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        const auto& b = pkt.buffers[i];
        if (keep_buffer(b) && b.bytes && packet_pre_data(pkt, b)) {
            has_pre[i] = 1;
            pre_owner[i] = i;
        }
    }
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        if (!has_pre[i])
            continue;
        size_t best = i;
        uint64_t best_off = 0;
        for (size_t j = 0; j < pkt.buffers.size(); ++j) {
            if (j == i || !has_pre[j] || !better_owner(j, best))
                continue;
            uint64_t rel = 0;
            if (contains_pre(j, i, rel)) {
                best = j;
                best_off = rel;
            }
        }
        pre_owner[i] = best;
        pre_owner_off[i] = best_off;
    }
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        if (!has_pre[i])
            continue;
        size_t root = pre_owner[i];
        uint64_t off = pre_owner_off[i];
        while (pre_owner[root] != root) {
            off += pre_owner_off[root];
            root = pre_owner[root];
        }
        pre_owner[i] = root;
        pre_owner_off[i] = off;
    }

    std::vector<std::pair<std::string, std::string>> buf_files(pkt.buffers.size());
    std::vector<uint64_t> buf_pre_offset(pkt.buffers.size(), UINT64_MAX);
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        if (!has_pre[i] || pre_owner[i] != i)
            continue;
        const auto& b = pkt.buffers[i];
        const std::string pre_rel = b.source == "sampler_heap" ? "sampler_heap.bin" : b.name + "_pre.bin";
        if (write_binary_file(pdir + "/" + pre_rel, packet_pre_data(pkt, b), size_t(b.bytes)))
            buf_files[i].first = pre_rel;
        else
            missing.push_back("buffer:" + b.name + ":pre_write_failed");
    }
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        const auto& b = pkt.buffers[i];
        if (!keep_buffer(b))
            continue;
        if (has_pre[i] && pre_owner[i] != i) {
            const size_t owner = pre_owner[i];
            if (!buf_files[owner].first.empty()) {
                buf_files[i].first = buf_files[owner].first;
                buf_pre_offset[i] = pre_owner_off[i];
            } else {
                missing.push_back("buffer:" + b.name + ":pre_write_failed");
            }
        }
        if (b.bytes && b.pre_status == "ok" && !has_pre[i])
            missing.push_back("buffer:" + b.name + ":pre_data_unavailable");
        if (b.writable) {
            const std::string post_rel = b.name + "_post.bin";
            if (b.post_staging.map && b.post_staging.bytes && b.post_staging.bytes == b.bytes) {
                if (write_binary_file(pdir + "/" + post_rel, b.post_staging.map, size_t(b.post_staging.bytes)))
                    buf_files[i].second = post_rel;
                else
                    missing.push_back("buffer:" + b.name + ":post_write_failed");
            } else if (b.post_status == "ok" || b.post_status == "pending") {
                missing.push_back("buffer:" + b.name + ":post_data_unavailable");
            }
        }
    }

    std::vector<std::pair<std::string, std::string>> img_files(pkt.images.size());
    for (size_t i = 0; i < pkt.images.size(); ++i) {
        const auto& im = pkt.images[i];
        if (!keep_image(im))
            continue;
        // A touched view can share staging with an earlier candidate that the dispatch did not touch.
        const auto write_image = [&](size_t owner, bool post) -> const std::string& {
            if (owner == SIZE_MAX)
                owner = i;
            auto& file = post ? img_files[owner].second : img_files[owner].first;
            const auto& staging = post ? pkt.images[owner].post_staging : pkt.images[owner].pre_staging;
            if (file.empty() && staging.map && staging.bytes) {
                const std::string rel = im.name + (post ? "_post.bin" : "_pre.bin");
                if (write_binary_file(pdir + "/" + rel, staging.map, size_t(staging.bytes)))
                    file = rel;
                else
                    missing.push_back("image:" + im.name + (post ? ":post_write_failed" : ":pre_write_failed"));
            }
            return file;
        };
        img_files[i].first = write_image(im.pre_owner, false);
        if (im.pre_status == "ok" && img_files[i].first.empty())
            missing.push_back("image:" + im.name + ":pre_data_unavailable");
        if (im.writable) {
            img_files[i].second = write_image(im.post_owner, true);
            if ((im.post_status == "ok" || im.post_status == "pending") && img_files[i].second.empty())
                missing.push_back("image:" + im.name + ":post_data_unavailable");
        }
    }

    for (const auto& im : pkt.images)
        if (im.descriptor_word != UINT32_MAX && keep_image(im) && im.image &&
            ctx_->descriptor_heaps().image_slot_gen(im.heap_index) != im.view_generation)
            missing.push_back("image:" + im.name + ":owner_changed");
    std::map<uint32_t, CustomBorderColorKey> borders;
    if (pkt.smp_heap_bytes) {
        const auto custom = ctx_->descriptor_heaps().capture_sampler_borders();
        for (const auto& b : pkt.buffers) {
            const auto* data = b.source == "sampler_heap" ? packet_pre_data(pkt, b) : nullptr;
            if (!data)
                continue;
            const auto* samples = reinterpret_cast<const HwSamplerDescriptor*>(data);
            for (size_t i = 0; i < b.bytes / sizeof(*samples); ++i) {
                const auto w3 = samples[i].words[3];
                const uint32_t index = w3 & (DescriptorHeapStore::kMaxSamplerIndex - 1);
                if (!index || (w3 >> 30) != kSqBorderRegister)
                    continue;
                if (auto it = custom.find(index); it != custom.end())
                    borders.emplace(*it);
                else {
                    missing.push_back("bindless:sampler_heap:missing_border:" + std::to_string(index));
                    break;
                }
            }
        }
    }

    const std::string mpath = pdir + "/manifest.json";
    const std::string mtmp = mpath + ".tmp";
    FILE* f = std::fopen(mtmp.c_str(), "w");
    if (!f)
        return;
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"schema_version\": 1,\n");
    if (pkt.graphics)
        write_graphics_packet(f, pkt, pdir, missing, launch);
    else if (cfg_.matches_focus_hash(op.stage_hash[0])) {
        auto cs = compute_programs_.find(op.stage_hash[0]);
        if (cs == compute_programs_.end() || !write_binary_file(pdir + "/cs.dxbc", cs->second.data(), cs->second.size()))
            missing.push_back("compute:container_unavailable");
        else
            std::fputs("  \"container_file\": \"cs.dxbc\", \"payload\": 0,\n", f);
    }
    const bool complete = missing.empty();
    std::fprintf(f, "  \"seq\": %llu,\n", static_cast<unsigned long long>(seq));
    std::fprintf(f, "  \"frame\": %llu,\n", static_cast<unsigned long long>(op.frame));
    std::fprintf(f, "  \"queue\": %u,\n", vk_queue);
    std::fprintf(f, "  \"vk_serial\": %llu,\n", static_cast<unsigned long long>(vk_serial));
    std::fprintf(f, "  \"recording\": %u,\n", rec.diag_rec_id);
    std::fprintf(f, "  \"list_op\": %u,\n", op.list_op);
    std::fprintf(f, "  \"scene\": \"%s\",\n", json_escape(pkt.scene).c_str());
    std::fprintf(f, "  \"indirect\": %s,\n", pkt.indirect ? "true" : "false");
    std::fprintf(f, "  \"indirect_count\": %u,\n", pkt.indirect_count);
    std::fprintf(f, "  \"indirect_stride\": %u,\n", pkt.indirect_stride);
    std::fprintf(f, "  \"pso_hash\": \"0x%016llx\",\n", static_cast<unsigned long long>(op.pso_hash));
    std::fprintf(f, "  \"stage_hash\": [\"0x%016llx\", \"0x%016llx\", \"0x%016llx\"],\n",
                 static_cast<unsigned long long>(op.stage_hash[0]), static_cast<unsigned long long>(op.stage_hash[1]),
                 static_cast<unsigned long long>(op.stage_hash[2]));
    std::fprintf(f, "  \"root_key\": %u,\n", pkt.root_key);
    std::fprintf(f, "  \"root_flags\": %u,\n", pkt.root_flags);
    std::fprintf(f, "  \"used_slots_filtered\": %s,\n", pkt.used_slots_filtered ? "true" : "false");
    std::fprintf(f, "  \"launch_form\": \"%s\",\n", pkt.table_form ? "table" : "registers");
    std::fprintf(f, "  \"groups\": [%u, %u, %u],\n", groups[0], groups[1], groups[2]);
    std::fprintf(f, "  \"console_wg\": [%u, %u, %u],\n", op.wg[0], op.wg[1], op.wg[2]);
    std::fprintf(f, "  \"positive_work\": %s,\n", launch.positive_work ? "true" : "false");
    std::fprintf(f, "  \"resource_heap\": {\"game_va\": \"0x%llx\", \"final_va\": \"0x%llx\", \"bytes\": %llu},\n",
                 static_cast<unsigned long long>(pkt.res_heap_game_va),
                 static_cast<unsigned long long>(pkt.res_heap_final_va),
                 static_cast<unsigned long long>(pkt.res_heap_bytes));
    if (pkt.smp_heap_bytes) {
        std::fprintf(f,
                     "  \"sampler_heap\": {\"game_va\": \"0x%llx\", \"final_va\": \"0x%llx\", \"bytes\": %llu, "
                     "\"custom_borders\": {",
                     static_cast<unsigned long long>(pkt.smp_heap_game_va),
                     static_cast<unsigned long long>(pkt.smp_heap_final_va),
                     static_cast<unsigned long long>(pkt.smp_heap_bytes));
        const char* sep = "";
        for (const auto& [index, color] : borders) {
            const auto& rgba = color.rgba_bits;
            std::fprintf(f, "%s\"%u\": [%u, %u, %u, %u]", sep, index, rgba[0], rgba[1], rgba[2], rgba[3]);
            sep = ", ";
        }
        std::fprintf(f, "}},\n");
    }
    std::fprintf(f, "  \"root_parameters\": [");
    for (size_t i = 0; i < pkt.root_params.size(); ++i) {
        const auto& rp = pkt.root_params[i];
        std::fprintf(f, "%s\n    {\"index\": %u, \"type\": %u, \"value\": \"0x%llx\"", i ? "," : "", rp.index, rp.type,
                     static_cast<unsigned long long>(rp.value));
        if (rp.table_offset != UINT64_MAX)
            std::fprintf(f, ", \"table_offset\": %llu", static_cast<unsigned long long>(rp.table_offset));
        if (!rp.constants.empty()) {
            std::fprintf(f, ", \"constants\": [");
            for (size_t k = 0; k < rp.constants.size(); ++k)
                std::fprintf(f, "%s%u", k ? ", " : "", rp.constants[k]);
            std::fprintf(f, "]");
        }
        std::fprintf(f, "}");
    }
    std::fprintf(f, "%s],\n", pkt.root_params.empty() ? "" : "\n  ");

    std::fprintf(f, "  \"buffers\": [");
    const char* buf_sep = "";
    for (size_t i = 0; i < pkt.buffers.size(); ++i) {
        const auto& b = pkt.buffers[i];
        if (!keep_buffer(b))
            continue;
        std::fprintf(f,
                     "%s\n    {\"name\": \"%s\", \"source\": \"%s\", \"access\": \"%s\", \"param_index\": %u, "
                     "\"slot_index\": %u, \"guest_va\": \"0x%llx\", \"device_va\": \"0x%llx\", \"stride\": %u, "
                     "\"num_records\": %u, \"word3\": %u, \"bytes\": %llu, \"writable\": %s, \"pre_status\": \"%s\", "
                     "\"pre_file\": \"%s\"",
                     buf_sep, json_escape(b.name).c_str(), b.source.c_str(), b.access.c_str(), b.param_index,
                     b.slot_index, static_cast<unsigned long long>(b.guest_va),
                     static_cast<unsigned long long>(b.device_va), b.stride, b.num_records, b.word3,
                     static_cast<unsigned long long>(b.bytes), b.writable ? "true" : "false", b.pre_status.c_str(),
                     buf_files[i].first.c_str());
        if (buf_pre_offset[i] != UINT64_MAX)
            std::fprintf(f, ", \"pre_file_offset\": %llu", static_cast<unsigned long long>(buf_pre_offset[i]));
        std::fprintf(f, ", \"post_status\": \"%s\", \"post_file\": \"%s\"}", b.post_status.c_str(),
                     buf_files[i].second.c_str());
        buf_sep = ",";
    }
    std::fprintf(f, "%s],\n", *buf_sep ? "\n  " : "");

    std::fprintf(f, "  \"images\": [");
    const char* img_sep = "";
    for (size_t i = 0; i < pkt.images.size(); ++i) {
        const auto& im = pkt.images[i];
        if (!keep_image(im))
            continue;
        std::fprintf(f,
                     "%s\n    {\"name\": \"%s\", \"access\": \"%s\", \"param_index\": %u, \"slot_index\": %u, "
                     "\"heap_index\": %u, \"descriptor_word\": %u, \"replaced\": %s, \"image_id\": %llu, \"guest_va\": "
                     "\"0x%llx\", "
                     "\"dxgi_format\": %u, \"vk_format\": %d, \"view_vk_format\": %d, \"image_type\": \"%s\", "
                     "\"view_type\": %d, \"view_aspect\": \"%s\", \"width\": %u, \"height\": %u, \"depth\": %u, "
                     "\"layers\": %u, \"mips\": %u, "
                     "\"base_mip\": %u, \"mip_count\": %u, \"base_layer\": %u, \"layer_count\": %u, "
                     "\"swizzle\": [%u, %u, %u, %u], \"writable\": %s, \"pre_status\": \"%s\", \"pre_file\": \"%s\", "
                     "\"post_status\": \"%s\", \"post_file\": \"%s\", \"bytes\": %llu}",
                     img_sep, json_escape(im.name).c_str(), im.access.c_str(), im.param_index, im.slot_index,
                     im.heap_index, im.descriptor_word, im.replaced ? "true" : "false",
                     static_cast<unsigned long long>(im.image_id), static_cast<unsigned long long>(im.guest_va),
                     im.dxgi_format, int(im.vk_format), int(im.view_vk_format), image_type_name(im.image_type),
                     int(im.view_type), image_aspect_name(im.view_aspect), im.width, im.height, im.depth, im.layers,
                     im.mips, im.base_mip, im.mip_count, im.base_layer, im.layer_count, im.swizzle[0], im.swizzle[1],
                     im.swizzle[2], im.swizzle[3], im.writable ? "true" : "false", im.pre_status.c_str(),
                     img_files[i].first.c_str(), im.post_status.c_str(), img_files[i].second.c_str(),
                     static_cast<unsigned long long>(pkt.images[im.pre_owner == SIZE_MAX ? i : im.pre_owner].pre_staging.bytes));
        img_sep = ",";
    }
    std::fprintf(f, "%s],\n", *img_sep ? "\n  " : "");

    std::fprintf(f, "  \"bda_ranges\": [");
    for (size_t i = 0; i < pkt.bda_ranges.size(); ++i) {
        const auto& r = pkt.bda_ranges[i];
        std::fprintf(f, "%s\n    {\"guest_va\": \"0x%llx\", \"device_va\": \"0x%llx\", \"bytes\": %llu}", i ? "," : "",
                     static_cast<unsigned long long>(r.guest_va), static_cast<unsigned long long>(r.device_va),
                     static_cast<unsigned long long>(r.bytes));
    }
    std::fprintf(f, "%s],\n", pkt.bda_ranges.empty() ? "" : "\n  ");

    std::fprintf(f, "  \"completeness\": {\n");
    std::fprintf(f, "    \"complete\": %s,\n", complete ? "true" : "false");
    std::fprintf(f, "    \"missing_reasons\": [");
    for (size_t i = 0; i < missing.size(); ++i)
        std::fprintf(f, "%s\"%s\"", i ? ", " : "", json_escape(missing[i]).c_str());
    std::fprintf(f, "]\n  },\n");
    std::fprintf(f, "  \"replay_status\": \"captured_unverified\"\n");
    std::fprintf(f, "}\n");
    std::fclose(f);
    std::rename(mtmp.c_str(), mpath.c_str());
}

} // namespace host::gfx
