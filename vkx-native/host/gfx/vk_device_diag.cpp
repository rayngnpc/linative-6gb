#include "diag/diag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gfx/d3d12_xs_internal.h"
#include "gfx/runtime_invariants.h"
#include "gfx/vk_backend.h"
#include "os/file.h"

namespace host::gfx {

class VkDeviceContext::FaultMemoryObserver final : public memory::GpuMemory::DiagObserver {
  public:
    explicit FaultMemoryObserver(VkDeviceContext* ctx) : ctx_(ctx) {}
    void on_map_device(uint64_t dev_va, uint64_t bytes, const char* purpose) override {
        if (!ctx_->fault_history_.enabled())
            return;
        const uint64_t gen = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        ctx_->fault_history_.on_map_device(dev_va, bytes, gen, ctx_->snapshot_queues(), purpose);
    }
    void on_unmap_device(uint64_t dev_va, uint64_t bytes) override {
        if (!ctx_->fault_history_.enabled())
            return;
        const uint64_t gen = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        ctx_->fault_history_.on_unmap_device(dev_va, bytes, gen, ctx_->snapshot_queues());
    }
    void on_map_guest(uint64_t guest_va, uint64_t bytes, uint64_t dev_va, const char* purpose) override {
        if (!ctx_->fault_history_.enabled())
            return;
        const uint64_t gen = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        ctx_->fault_history_.on_map_game(guest_va, bytes, dev_va, gen, ctx_->snapshot_queues(), purpose);
    }
    void on_unmap_guest(uint64_t guest_va, uint64_t bytes, uint64_t dev_va) override {
        if (!ctx_->fault_history_.enabled())
            return;
        const uint64_t gen = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        ctx_->fault_history_.on_unmap_game(guest_va, bytes, gen, ctx_->snapshot_queues(), dev_va);
    }

  private:
    VkDeviceContext* ctx_;
    std::atomic<uint64_t> seq_{0};
};

template <>
void VkDeviceContext::PimplDeleter<VkDeviceContext::FaultMemoryObserver>::operator()(
    FaultMemoryObserver* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::FaultMemoryObserver>
VkDeviceContext::make_fault_memory_observer(VkDeviceContext* ctx) {
    return PimplPtr<FaultMemoryObserver>(new FaultMemoryObserver(ctx));
}

memory::GpuMemory::DiagObserver* VkDeviceContext::fault_memory_observer_ptr() noexcept {
    return fault_memory_observer_.get();
}

void VkDeviceContext::set_detailed_fault_tracing(bool on) {
    detailed_fault_tracing_.store(on, std::memory_order_release);
    fault_history_.configure_detailed(on);
    if (!on)
        fault_history_.set_enabled(config_.fault.enabled());
}

std::string VkDeviceContext::format_rt_stats_lockfree() const {
    return caps_.native_rt ? format_rt_manager_stats_lockfree(rt_manager_) : std::string{};
}

RtOpResult VkDeviceContext::consume_last_rt_error_for_test() {
    std::lock_guard<std::mutex> lk(rt_err_mutex_);
    RtOpResult r = std::move(last_rt_error_);
    last_rt_error_ = RtOpResult::success();
    return r;
}

VKAPI_ATTR VkBool32 VKAPI_CALL VkDeviceContext::on_validation(VkDebugUtilsMessageSeverityFlagBitsEXT sev,
                                                              VkDebugUtilsMessageTypeFlagsEXT,
                                                              const VkDebugUtilsMessengerCallbackDataEXT* d,
                                                              void* user) {
    auto* self = static_cast<VkDeviceContext*>(user);
    if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        const char* msg = (d && d->pMessage) ? d->pMessage : "?";
        const std::string id = d && d->pMessageIdName ? d->pMessageIdName : std::to_string(d ? d->messageIdNumber : 0);
        const bool is_syncval = id.starts_with("SYNC-");
        if (self && is_syncval && std::strstr(msg, "WRITE_AFTER_WRITE hazard detected") != nullptr) {
            const bool is_dlssg_internal = self->dlss_fg_active_ &&
                                           std::strstr(msg, "[nv.ngx.dlssg.resource]") != nullptr &&
                                           std::strstr(msg, "[nv.ngx.dlssg.Evaluate]") != nullptr;
            const bool is_dlssd_internal = self->dlss_rr_available_ && self->config_.dlss_rr &&
                                           std::strstr(msg, "vkCmdClearColorImage():") != nullptr &&
                                           std::strstr(msg, "[nv.ngx.dlssd.resource]") != nullptr &&
                                           std::strstr(msg, "[nv.ngx.dlssd.Evaluate]") != nullptr;
            if (is_dlssg_internal || is_dlssd_internal) {
                self->ngx_dlssg_internal_syncval_.fetch_add(1, std::memory_order_relaxed);
                return VK_FALSE;
            }
        }
        // Sites have process lifetime: diag totals (including stops on another thread) refer to them.
        static std::mutex sites_mutex;
        static auto& sites = *new std::map<std::string, std::optional<diag::Site>>; // retained by diag::write_totals
        const std::string group = "count_by=vuid vuid=" + id;
        if (is_syncval) {
            // Rate-limit each SyncVal hazard class via diag::hit (first 8 in full, then 16, 32, ...) so distinct
            // conflicting commands under the same SYNC-HAZARD-* VUID remain visible in events.log while exact per-VUID
            // totals are still emitted by diag.count.
            diag::Site* site = nullptr;
            {
                std::lock_guard lock(sites_mutex);
                auto [it, first] = sites.try_emplace(group);
                if (first)
                    it->second.emplace(diag::Ev::gpu_vk_syncval, __FILE__, __LINE__, it->first.c_str());
                site = &*it->second;
            }
            uint64_t n = 0;
            if (diag::hit(*site, n)) {
                char quoted[1200];
                diag::emit(*site, n, "text=%s", diag::quote(quoted, sizeof quoted, msg));
            }
            if (self)
                self->syncval_errors_.fetch_add(1, std::memory_order_relaxed);
        } else {
            std::lock_guard lock(sites_mutex);
            auto [it, first] = sites.try_emplace(group);
            if (first) {
                // The map node and its key remain stable for the rest of the process.
                auto& site = it->second.emplace(diag::Ev::gpu_validation, __FILE__, __LINE__, it->first.c_str());
                char quoted[1200];
                diag::emit_raw(site, (std::string("text=") + diag::quote(quoted, sizeof quoted, msg)).c_str());
            } else
                it->second->count.fetch_add(1, std::memory_order_relaxed);
        }
        if (self)
            self->validation_errors_.fetch_add(1, std::memory_order_relaxed);
    }
    return VK_FALSE;
}

QueueSnapshot VkDeviceContext::snapshot_queues() const noexcept {
    QueueSnapshot qs{};
    qs.queue_count = std::min<uint32_t>(vk_queue_count_, kFaultMaxQueues);
    for (uint32_t q = 0; q < qs.queue_count; ++q) {
        qs.submitted[q] = q_submitted_[q].load(std::memory_order_acquire);
        qs.completed[q] = q_completed_[q].load(std::memory_order_acquire);
    }
    qs.enqueued_ticket = enqueued_serial_.load(std::memory_order_acquire);
    qs.completed_ticket = completion_.completed_serial();
    return qs;
}

VKAPI_ATTR VkBool32 VKAPI_CALL VkDeviceContext::on_address_binding(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                                   VkDebugUtilsMessageTypeFlagsEXT types,
                                                                   const VkDebugUtilsMessengerCallbackDataEXT* d,
                                                                   void* user) {
    if (!(types & VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) || !d || !user)
        return VK_FALSE;
    auto* self = static_cast<VkDeviceContext*>(user);
    const QueueSnapshot qs = self->snapshot_queues();
    for (const auto* hdr = static_cast<const VkBaseInStructure*>(d->pNext); hdr; hdr = hdr->pNext) {
        if (hdr->sType != VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT)
            continue;
        const auto* ab = reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(hdr);
        uint32_t obj_type = 0;
        uint64_t handle = 0;
        if (d->objectCount > 0 && d->pObjects) {
            obj_type = uint32_t(d->pObjects[0].objectType);
            handle = d->pObjects[0].objectHandle;
        }
        self->fault_history_.on_driver_binding(ab->baseAddress, ab->size, uint32_t(ab->bindingType),
                                               uint32_t(ab->flags), obj_type, handle, qs);
    }
    return VK_FALSE;
}

// The breadcrumbs (vk_backend.h): one host-visible, coherent buffer the card writes with VK_AMD_buffer_marker.

bool VkDeviceContext::create_breadcrumbs() {
    if (!procs_.cmd_write_buffer_marker)
        return true; // no extension: the hang report falls back to the queue counters (and NV checkpoints if on)
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = VkDeviceSize(vk_detail::kBreadcrumbSlots) * sizeof(Breadcrumb);
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    gpu_memory_.card().share_between_queues(bi);
    if (vkCreateBuffer(device_, &bi, nullptr, &breadcrumbs_.buf) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, breadcrumbs_.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* map = nullptr;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &ai, nullptr, &breadcrumbs_.mem) != VK_SUCCESS ||
        vkBindBufferMemory(device_, breadcrumbs_.buf, breadcrumbs_.mem, 0) != VK_SUCCESS ||
        vkMapMemory(device_, breadcrumbs_.mem, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS)
        return false;
    std::memset(map, 0, size_t(bi.size));
    breadcrumbs_.map = static_cast<volatile Breadcrumb*>(map);
    return true;
}

uint32_t VkDeviceContext::take_breadcrumb_slot(uint32_t rec_id) noexcept {
    if (!breadcrumbs_.map)
        return UINT32_MAX;
    const uint32_t slot = breadcrumbs_.next.fetch_add(1, std::memory_order_relaxed) % vk_detail::kBreadcrumbSlots;
    breadcrumbs_.map[slot].finished = 0; // nothing finished yet, whatever the slot's last owner left
    breadcrumbs_.map[slot].rec_id = rec_id;
    return slot;
}

std::array<uint32_t, 2> VkDeviceContext::last_breadcrumb_for_test() const noexcept {
    if (!breadcrumbs_.map || !breadcrumbs_.next.load(std::memory_order_relaxed))
        return {0, 0};
    const volatile Breadcrumb& b =
        breadcrumbs_.map[(breadcrumbs_.next.load(std::memory_order_relaxed) - 1) % vk_detail::kBreadcrumbSlots];
    return {b.finished, b.rec_id};
}

void VkDeviceContext::write_breadcrumb(VkCommandBuffer cmd, uint32_t slot, uint32_t value,
                                       bool serialize) const noexcept {
    if (__builtin_expect(serialize, 0)) {
        // Under GFX_BREADCRUMBS=full, serialize around the marker write so prior work completes before the marker is
        // written and subsequent work cannot begin until the marker lands, pinpointing the exact single faulting op.
        VkMemoryBarrier2 pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        pre.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &pre;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    procs_.cmd_write_buffer_marker(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, breadcrumbs_.buf,
                                   VkDeviceSize(slot) * sizeof(Breadcrumb) + offsetof(Breadcrumb, finished), value);
    if (__builtin_expect(serialize, 0)) {
        VkMemoryBarrier2 post{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        post.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &post;
        vkCmdPipelineBarrier2(cmd, &dep);
        breadcrumbs_.barriers_recorded.fetch_add(1, std::memory_order_relaxed);
    }
}

void VkDeviceContext::reset_breadcrumb_on_host(uint32_t slot, uint32_t rec_id) noexcept {
    if (breadcrumbs_.map && slot < vk_detail::kBreadcrumbSlots && breadcrumbs_.map[slot].rec_id == rec_id)
        breadcrumbs_.map[slot].finished = 0;
}

std::vector<VkDeviceContext::UnfinishedRecording> VkDeviceContext::unfinished_recordings() const {
    std::vector<UnfinishedRecording> found;
    if (!breadcrumbs_.map)
        return found;
    for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
        const auto& entries = completion_.in_flight[qi];
        for (size_t ei = 0; ei < entries.size(); ++ei) {
            for (const Recording* rec : entries[ei].recordings) {
                if (rec->breadcrumb_slot == UINT32_MAX || rec->op_trace.empty())
                    continue;
                const volatile Breadcrumb& b = breadcrumbs_.map[rec->breadcrumb_slot];
                const uint32_t finished = b.finished;
                if (b.rec_id != rec->diag_rec_id || (ei > 0 && finished == 0))
                    continue;
                if (rec->op_trace.back().last >= finished) // the op trace holds the operations with card work, in order
                    found.push_back({qi, ei, rec, finished});
            }
        }
    }
    return found;
}

namespace {
// diag.push_history: the push bytes of the compute dispatches among ops [first, last] (and the two before, for
// comparison), as 8-byte words at their offsets. "?" marks a byte never pushed in that command buffer.
// Layout: 0 resource heap, 8 sampler heap, 16..63 arguments, 64 dispatch, 80..119 table blocks 0..4, 120 range table,
// 128 zero span, 144 quad sample mask, 168 heap trace, 176 native heap words index, 180 expected heap words.
void print_push_history(const Recording& rec, FILE* out, size_t first, size_t last) {
    if (rec.push_history.empty())
        return;
    const size_t lo = first >= 2 ? first - 2 : 0;
    size_t shown = 0;
    for (const Recording::PushSnapshot& s : rec.push_history) {
        if (s.op < lo || s.op > last)
            continue;
        if (++shown > 24) {
            std::fputs("    push: more dispatches not shown\n", out);
            break;
        }
        std::fprintf(out, "    push op %u pso=0x%016llx stage=0x%016llx%s\n", s.op,
                     static_cast<unsigned long long>(s.pso_hash), static_cast<unsigned long long>(s.stage_hash),
                     s.op < first ? " (finished)" : "");
        for (uint32_t row = 0; row < Recording::PushSnapshot::kBytes; row += 48) {
            std::fprintf(out, "      %3u:", row);
            for (uint32_t w = row; w < row + 48; w += 8) {
                char word[17];
                for (int b = 7; b >= 0; --b) {
                    const uint32_t i = w + uint32_t(b);
                    const bool known = (s.defined[i / 8] >> (i % 8)) & 1u;
                    std::snprintf(word + 2 * (7 - b), 3, known ? "%02x" : "??", s.bytes[i]);
                }
                std::fprintf(out, " %s", word);
            }
            std::fputc('\n', out);
        }
    }
    if (rec.push_history_dropped)
        std::fprintf(out, "    push: %u later dispatches not kept\n", rec.push_history_dropped);
}
} // namespace

// For every in-flight submission: each recording's breadcrumb; then the operations of each recording that began an
// operation it never finished (that operation marked ">>"), on any submission, not just a queue's oldest: one waiting
// on another queue lets a later one run first. Caller holds completion_.mutex.
void VkDeviceContext::report_breadcrumbs(FILE* out, bool lost, DeviceFaultAddresses faults) {
    if (!breadcrumbs_.map)
        return;
    for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
        for (const Retire& entry : completion_.in_flight[qi]) {
            if (entry.recordings.empty())
                continue;
            std::fprintf(
                out, "  breadcrumbs q%u vk_serial=%llu%s:", qi, static_cast<unsigned long long>(entry.vk_serial),
                breadcrumb_mode() == BreadcrumbMode::List ? " (list mode: segment ends, no op trace)" : "");
            for (const Recording* rec : entry.recordings) {
                if (rec->breadcrumb_slot == UINT32_MAX)
                    continue;
                const volatile Breadcrumb& b = breadcrumbs_.map[rec->breadcrumb_slot];
                const uint32_t finished = b.finished, owner = b.rec_id;
                if (owner != rec->diag_rec_id)
                    std::fprintf(out, " [rec %u: slot reused]", rec->diag_rec_id);
                else
                    std::fprintf(out, " [rec %u: finished through op %d]", rec->diag_rec_id, int(finished) - 1);
            }
            std::fprintf(out, "\n");
        }
    }
    // A recording with card work after its last finished operation: those operations, the first of which (or any, as
    // later ones may already run) is where the card stopped.
    for (const UnfinishedRecording& u : unfinished_recordings()) {
        const Recording* rec = u.rec;
        const uint32_t finished = u.finished, qi = u.queue;
        const auto unfinished = std::find_if(rec->op_trace.begin(), rec->op_trace.end(),
                                             [&](const Recording::OpTrace& t) { return t.last >= finished; });
        const size_t first = std::max<size_t>(unfinished->first, finished), last = rec->op_trace.back().last;
        std::fprintf(out,
                     "  breadcrumbs q%u vk_serial=%llu: recording %u finished through op %d; ops %zu..%zu not "
                     "finished:\n",
                     qi, static_cast<unsigned long long>(completion_.in_flight[qi][u.entry].vk_serial),
                     rec->diag_rec_id, int(finished) - 1, first, last);
        print_op_trace(*this, *rec, out, first, last, faults);
        print_push_history(*rec, out, first, last);
    }
    std::fflush(out);
}

void emit_log_and_stderr(std::string_view text) {
    if (text.empty())
        return;
    FILE* log = runtime_config().log;
    bool log_is_stderr = (log == stderr);
    if (log && !log_is_stderr) {
        os::FileMeta st_log{}, st_err{};
        if (os::stat_fd(os::fd_of(log), st_log) == 0 && os::stat_fd(os::standard_error(), st_err) == 0 &&
            st_log.dev == st_err.dev && st_log.ino == st_err.ino)
            log_is_stderr = true;
    }
    auto emit = [&](FILE* file) {
        std::fwrite(text.data(), 1, text.size(), file);
        std::fflush(file);
    };
    if (log)
        emit(log);
    if (!log_is_stderr)
        emit(stderr);
}

void VkDeviceContext::log_native_slot_stats() {
    // Live/peak/cap per partition and the native ABI's slot counters, also from watchdog and timeout stops.
    const std::string summary = format_native_slot_stats();
    if (summary.empty() || ns_.stats_logged.exchange(true, std::memory_order_acq_rel))
        return;
    emit_log_and_stderr("[native-slots] " + summary + "\n");
}

std::string VkDeviceContext::format_compute_instancing_stats() const {
    const ComputeInstancingStats s = compute_instancing_stats();
    if (!instance_compute_runs_enabled() && !s.runs_instanced && !s.variants_built)
        return {};
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "compute_instancing: runs_instanced=%llu dispatches_folded=%llu variants_built=%llu "
                  "(reject: env=%llu twin=%llu shape=%llu short=%llu pipe=%llu arena=%llu) "
                  "shape_program=%llu short_singleton=%llu",
                  static_cast<unsigned long long>(s.runs_instanced),
                  static_cast<unsigned long long>(s.dispatches_folded),
                  static_cast<unsigned long long>(s.variants_built), static_cast<unsigned long long>(s.reject_env),
                  static_cast<unsigned long long>(s.reject_twin), static_cast<unsigned long long>(s.reject_shape),
                  static_cast<unsigned long long>(s.reject_short), static_cast<unsigned long long>(s.reject_pipe),
                  static_cast<unsigned long long>(s.reject_arena), static_cast<unsigned long long>(s.reject_program),
                  static_cast<unsigned long long>(s.reject_singleton));
    return buf;
}

void VkDeviceContext::log_compute_instancing_stats() {
    const std::string summary = format_compute_instancing_stats();
    if (cs_inst_.stats_logged.exchange(true, std::memory_order_acq_rel))
        return;
    if (!summary.empty())
        emit_log_and_stderr("[cs-inst] " + summary + "\n");
}

std::string VkDeviceContext::format_multi_draw_mesh_stats() const {
    const MultiDrawMeshStats s = multi_draw_mesh_stats();
    if (!s.runs_folded && !s.draws_folded && !s.singletons && !s.indirect_noncontig && !s.variants_built)
        return {};
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "runs_folded=%llu draws_folded=%llu singletons=%llu indirect_noncontig=%llu variants_built=%llu",
                  static_cast<unsigned long long>(s.runs_folded), static_cast<unsigned long long>(s.draws_folded),
                  static_cast<unsigned long long>(s.singletons), static_cast<unsigned long long>(s.indirect_noncontig),
                  static_cast<unsigned long long>(s.variants_built));
    return buf;
}

void VkDeviceContext::log_multi_draw_mesh_stats() {
    const std::string summary = format_multi_draw_mesh_stats();
    if (ms_multidraw_.stats_logged.exchange(true, std::memory_order_acq_rel))
        return;
    if (!summary.empty())
        emit_log_and_stderr("[ms-multidraw] " + summary + "\n");
}

VkDeviceContext::BreadcrumbMode VkDeviceContext::set_breadcrumb_mode_for_test(BreadcrumbMode mode) {
    return BreadcrumbMode(breadcrumbs_.mode.exchange(uint8_t(mode)));
}

uint64_t VkDeviceContext::breadcrumbs_recorded_for_test() const noexcept {
    return breadcrumbs_.recorded.load();
}

uint64_t VkDeviceContext::breadcrumb_barriers_for_test() const noexcept {
    return breadcrumbs_.barriers_recorded.load(std::memory_order_relaxed);
}

bool VkDeviceContext::checking_mode() const noexcept {
    return config_.use_explicit_memory_options ? config_.memory.write_guard : config_.memory_write_guard;
}

bool VkDeviceContext::alias_verifier_enabled() const noexcept {
    return checking_mode() || config_.continue_past_alias || RuntimeInvariants::enabled();
}

VkExtent2D VkDeviceContext::target_extent() const noexcept {
    return {display_target_w_.load(std::memory_order_acquire), display_target_h_.load(std::memory_order_acquire)};
}

void VkDeviceContext::set_native_display_extent(uint32_t w, uint32_t h) noexcept {
    native_display_w_.store(w, std::memory_order_release);
    native_display_h_.store(h, std::memory_order_release);
}

VkExtent2D VkDeviceContext::native_display_extent() const noexcept {
    return {native_display_w_.load(std::memory_order_acquire), native_display_h_.load(std::memory_order_acquire)};
}

bool VkDeviceContext::swapchain_is_hdr10() const noexcept {
    return VkColorSpaceKHR(display_target_color_space_.load(std::memory_order_acquire)) ==
           VK_COLOR_SPACE_HDR10_ST2084_EXT;
}

bool VkDeviceContext::present_metering_enabled() const noexcept {
    return present_metering_ext_ && !present_metering_disabled_.load(std::memory_order_acquire);
}

bool VkDeviceContext::present_metering_disabled() const noexcept {
    return present_metering_disabled_.load(std::memory_order_acquire);
}

uint64_t VkDeviceContext::present_metering_batches() const noexcept {
    return present_metering_batches_.load(std::memory_order_relaxed);
}

uint32_t VkDeviceContext::tier1_xlat_ext_mask() const noexcept {
    return (raw_access_chains_enabled() ? 1u : 0u) | (subgroup_partitioned_enabled() ? 8u : 0u) |
           (vulkan_memory_model_enabled() ? 256u : 0u) | (compute_shader_derivatives_enabled() ? 512u : 0u);
}

uint64_t VkDeviceContext::q_vk_submitted_for_test(uint32_t q) const noexcept {
    return q < kMaxQueues ? (q_vk_submitted_[q].load(std::memory_order_acquire) & ~kDirectLost) : 0ull;
}

bool VkDeviceContext::submit_worker_paused_for_test() const noexcept {
    return submit_q_.worker_paused_for_test.load(std::memory_order_acquire);
}

uint64_t VkDeviceContext::observed_q0_wait_value_for_test() const noexcept {
    return test_seams_.q0_wait_watch_val.load(std::memory_order_acquire);
}

void VkDeviceContext::set_direct_upload_staging_fail_after_for_test(uint32_t nth) noexcept {
    direct_upload_staging_fail_after_.store(nth, std::memory_order_release);
}

void VkDeviceContext::set_arena_write_staging_slice_bytes_for_test(uint64_t bytes) noexcept {
    arena_write_staging_slice_bytes_for_test_.store(bytes, std::memory_order_release);
}

uint64_t VkDeviceContext::arena_write_staging_slices_for_test() const noexcept {
    return arena_write_staging_slices_.load(std::memory_order_acquire);
}

uint64_t VkDeviceContext::frame_flag_submitted_for_test() const noexcept {
    return sync_cells_.frame_flag_submitted.load(std::memory_order_acquire);
}

VkSemaphore VkDeviceContext::sync_cell_semaphore_for_test(uint32_t idx) const noexcept {
    return idx < kSyncCellCount ? sync_cells_.sems[idx] : VK_NULL_HANDLE;
}

void VkDeviceContext::set_swapchain_needs_recreate_for_test(bool v) noexcept {
    swapchain_needs_recreate_.store(v, std::memory_order_release);
}

bool VkDeviceContext::swapchain_needs_recreate_for_test() const noexcept {
    return swapchain_needs_recreate_.load(std::memory_order_acquire);
}

void VkDeviceContext::set_window_hidden_for_test(bool hidden) noexcept {
    window_hidden_.store(hidden, std::memory_order_release);
}

void VkDeviceContext::set_image_destroy_test_hook(void (*hook)(uint64_t)) {
    test_seams_.image_destroy_hook.store(hook, std::memory_order_release);
}

uint32_t VkDeviceContext::detile_fixup_max_cold_views() const noexcept {
    const int32_t ov = detile_fixup_max_cold_views_override_.load(std::memory_order_relaxed);
    return ov >= 0 ? uint32_t(ov) : config_.perf.detile_fixup_max_cold_views;
}

void VkDeviceContext::set_detile_fixup_max_cold_views_for_test(int32_t n) noexcept {
    detile_fixup_max_cold_views_override_.store(n, std::memory_order_relaxed);
}

int32_t VkDeviceContext::set_instance_compute_runs_for_test(int32_t on) noexcept {
    return cs_inst_.override_flag.exchange(on, std::memory_order_relaxed);
}

uint64_t VkDeviceContext::placed_alias_query_visits_for_test() const noexcept {
    return alias_.query_visits.load(std::memory_order_relaxed);
}

} // namespace host::gfx
