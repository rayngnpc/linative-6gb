// The GPU side of the timeline at device creation (gpu_timeline.h), channel gpu_op (per-operation GPU stamps baked
// into the lists of the selected frames; perturbing), channel phases (slow host operations broken into their phases),
// and metrics.frames.
#include "diag/diag.h"
#include "diag/frame_spec.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "gfx/adaptive_res.h"
#include "gfx/runtime_invariants.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_present_state.h"

#include "gfx/vk_submit_internal.h"
#include "os/clock.h"
#include "os/thread.h"

namespace host::gfx {

using namespace vk_submit_detail;
namespace tl = diag::tl;

namespace {

// One gpu_op site per operation kind (Recording::ProfileOp::kind and the kProfile kinds); the site names the kind.
constinit tl::Site g_op_sites[] = {
    {"NONE", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DISPATCH", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DRAW", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DRAW_INDEXED", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"MESH_INDIRECT", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DISPATCH_INDIRECT", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DRAW_INDIRECT", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"COPY", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"TWIN_COPY", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"CLEAR", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"LIST", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"SHADER_RUN", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"BARRIER", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DETILE", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"RT_BLAS_BUILD", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"RT_TLAS_BUILD", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"RT_AS_COPY", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"RT_TLAS_PUBLISH", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"FIXUP", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
    {"DLSS", __FILE__, __LINE__, tl::Ch::gpu_op, tl::Bucket::none},
};
constexpr uint8_t kOpFixup = Recording::kProfileFixup;
static_assert(Recording::kProfileDlss == 19);

tl::Site& op_site(uint8_t kind) {
    return g_op_sites[kind < std::size(g_op_sites) ? kind : 0];
}

} // namespace

// ---------------------------------------------------------------- at device creation, and at its end
void VkDeviceContext::init_frame_profiler() {
    RuntimeInvariants::instance().configure_for_device(checking_mode(), config_.diag.check_invariants);
    // The GPU timeline: brackets on every submission, calibrated against CLOCK_MONOTONIC when the device can.
    GpuTimeline::Setup gs;
    gs.device = device_;
    gs.families[0] = family_;
    gs.families[1] = compute_family_;
    gs.period_ns = double(phys_props_.limits.timestampPeriod);
    gs.valid_bits = timestamp_valid_bits_;
    gs.calibrated = profile_.calibrated_domains ? procs_.calibrated_timestamps : nullptr;
    gs.host_domain = profile_.calibrated_host_domain;
    mem_queue_timeline_idx_ =
        (mem_queue_ != VK_NULL_HANDLE && vk_queue_count_ < GpuTimeline::kQueues) ? vk_queue_count_ : 0u;
    gs.queues = std::min<uint32_t>(GpuTimeline::kQueues, vk_queue_count_ + (mem_queue_timeline_idx_ != 0u ? 1u : 0u));
    gpu_timeline_.init(gs);
    if (!config_.profile.gpu_brackets)
        gpu_timeline_.set_enabled(false); // A/B measurements of their cost only
    // Adaptive resolution's GPU time per rendered frame (adaptive_res.h): the ledger's busy time; and q0's busy time
    // and submit-to-start delay for the low-latency pacer (q0_pacer.h). Both on the completion thread.
    const bool adaptive = adaptive_res_settings().on;
    q0_pacer_.start(gpu_timeline_.on() && config_.profile.gpu_brackets);
    if (adaptive || q0_pacer_.measuring())
        gpu_timeline_.set_row_observer([this, adaptive](const GpuLedger::Row& r) {
            q0_pacer_.observe(r);
            if (!adaptive)
                return;
            AdaptiveResFrame f;
            f.busy_ns = r.busy_ns;
            f.refresh_ns = present_->display_refresh_ns.load(std::memory_order_relaxed);
            f.presented = dlss_fg_active_ ? 1 + dlss_fg_multi_frame_count_ : 1;
            adaptive_res_observe(f, os::mono_ns());
        });
    memory::GpuMemory::SubmissionListener ml;
    ml.posted = [this](const char* kind, uint64_t value, uint64_t) {
        if (kind[0] == 'B') // BIND: sparse binds run on mem_queue (or q0) with no stamp around them
            gpu_timeline_.note_unbracketed(mem_queue_timeline_idx_);
        else // COPY, COMPACT: stamped; their flow starts here (gpu.copy spans carry its ticket)
            gpu_timeline_.copy_posted(value);
        tl::instant(tl::text_site(kind, tl::Ch::memory, tl::Bucket::none), tl::Ch::memory, value);
    };
    ml.copied = [this](uint64_t value, uint64_t t0, uint64_t t1) {
        gpu_timeline_.copy_span(t0, t1, value, uint32_t(frame_number()), mem_queue_timeline_idx_);
    };
    gpu_memory_.set_submission_listener(std::move(ml));
    if (stutter_log_active()) {
        profile_.stutter_threshold_ns.store(config_.profile.stutter_threshold_us * 1000ull, std::memory_order_relaxed);
        install_flush_phase_listener();
    }
    if (tl::enabled(tl::Ch::gpu_op))
        start_gpu_op(config_.profile.gpu_op_frames.c_str(), config_.profile.gpu_op.c_str(),
                     config_.profile.gpu_op_shaders.c_str());
}

void VkDeviceContext::finish_frame_profiler() {
    adaptive_res_finish();
    RuntimeInvariants::instance().dump_summary();
    gpu_memory_.set_flush_stutter_listener({}, 2'000'000ull);
    gpu_memory_.set_submission_listener({});
    stop_gpu_op();
    q0_pacer_.finish();
    gpu_timeline_.shutdown();
    log_pgo_stats(nullptr);
    log_compute_instancing_stats();
    log_multi_draw_mesh_stats();
}

// ---------------------------------------------------------------- channel gpu_op
bool VkDeviceContext::frame_profile_matches_shader(uint64_t hash) const noexcept {
    return std::binary_search(profile_.shader_set.begin(), profile_.shader_set.end(), hash);
}

bool VkDeviceContext::start_gpu_op(const char* spec, const char* rows, const char* shader_set) {
    stop_gpu_op();
    profile_.shader_set.clear();
    if (shader_set && *shader_set) {
        std::ifstream input(shader_set);
        for (std::string token; input >> token;) {
            std::string_view hex(token);
            if (hex.starts_with("0x") || hex.starts_with("0X"))
                hex.remove_prefix(2);
            uint64_t hash = 0;
            const auto [end, error] = std::from_chars(hex.data(), hex.data() + hex.size(), hash, 16);
            if (error != std::errc{} || end != hex.data() + hex.size()) {
                profile_.shader_set.clear();
                break;
            }
            profile_.shader_set.push_back(hash);
        }
        if (!input.eof() || input.bad() || profile_.shader_set.empty()) {
            DIAG(gpu_profile_config, "var=GFX_GPU_OP_SHADERS file=\"%s\" why=unreadable_or_empty", shader_set);
            profile_.shader_set.clear();
            return false;
        }
        std::sort(profile_.shader_set.begin(), profile_.shader_set.end());
    }
    profile_.start = std::chrono::steady_clock::now();
    // diag/frame_spec.h: N, A-B, busy+N, busy+A-B, t+S, t+A-B, all; unset: every frame.
    (void)profile_.spec.parse(spec && spec[0] ? spec : "all");
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = kFixupTsSlots;
    if (vkCreateQueryPool(device_, &qci, nullptr, &fixup_ts_pool_) != VK_SUCCESS)
        fixup_ts_pool_ = VK_NULL_HANDLE;
    const auto asks = [rows](const char* word) {
        const size_t n = std::strlen(word);
        for (const char* p = rows; p && *p; p = std::strchr(p, ',') ? std::strchr(p, ',') + 1 : nullptr)
            if (std::strncmp(p, word, n) == 0 && (p[n] == ',' || p[n] == 0))
                return true;
        return false;
    };
    profile_.lists_only = asks("lists") || frame_profile_shader_runs();
    profile_.detail_frames = 0;
    profile_.detail_base.store(UINT64_MAX, std::memory_order_relaxed);
    if (const char* d = std::getenv("GFX_GPU_OP_DETAIL")) { // DIAGNOSTIC (perf-frametime)
        char* end = nullptr;
        const double at = std::strtod(d, &end);
        if (end && *end == ':' && at >= 0.0) {
            profile_.detail_at_s = at;
            profile_.detail_frames = uint32_t(std::strtoul(end + 1, nullptr, 10));
        }
    }
    profile_.drain_compute = !profile_.lists_only && asks("compute-drain");
    profile_.barriers = asks("barriers") || asks("breakdown");
    profile_.indirect_args = !asks("no-indirect-args");
    tl::set_channels(tl::channels() | tl::bit(tl::Ch::gpu_op));
    profile_.gpu_op_on = true;
    const uint64_t frame = frame_number();
    profile_.armed.store(is_profiled_frame(frame), std::memory_order_release);
    profile_.list_close_armed.store(is_profiled_list_close_frame(frame), std::memory_order_release);
    return true;
}

void VkDeviceContext::stop_gpu_op() {
    if (!profile_.gpu_op_on)
        return;
    profile_.gpu_op_on = false;
    profile_.armed.store(false, std::memory_order_release);
    profile_.list_close_armed.store(false, std::memory_order_release);
    tl::set_channels(tl::channels() & ~tl::bit(tl::Ch::gpu_op));
    profile_.barriers = false;
    if (fixup_ts_pool_) {
        vkDestroyQueryPool(device_, fixup_ts_pool_, nullptr);
        fixup_ts_pool_ = VK_NULL_HANDLE;
    }
}

bool VkDeviceContext::is_profiled_frame(uint64_t frame) const noexcept {
    if (profile_.spec.has_frame(frame, profile_.busy_base))
        return true;
    if (profile_.spec.seconds.empty())
        return false;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - profile_.start).count();
    return profile_.spec.has_second(t);
}

// The profiled frames and the one before each window (and 0.1 s before a t+ window): lists closed a frame early carry
// LIST timestamps when they run inside it.
bool VkDeviceContext::is_profiled_list_close_frame(uint64_t frame) const noexcept {
    if (profile_.spec.has_frame(frame, profile_.busy_base) || profile_.spec.has_frame(frame + 1, profile_.busy_base))
        return true;
    if (profile_.spec.seconds.empty())
        return false;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - profile_.start).count();
    return profile_.spec.has_second(t, 0.1);
}

uint32_t VkDeviceContext::take_profile_args_row(Recording& rec) {
    if (rec.profile_args_used >= Recording::kProfileArgsRows)
        return UINT32_MAX;
    if (!rec.profile_args) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = uint64_t(Recording::kProfileArgsRows) * 12;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buf = VK_NULL_HANDLE;
        gpu_memory_.card().share_between_queues(bci);
        if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS)
            return UINT32_MAX;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* map = nullptr;
        if (ai.memoryTypeIndex == UINT32_MAX ||
            gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &mem) != VK_SUCCESS ||
            vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS ||
            vkMapMemory(device_, mem, 0, bci.size, 0, &map) != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf, nullptr);
            if (mem)
                gpu_memory_.card().free(mem);
            return UINT32_MAX;
        }
        rec.profile_args = buf;
        rec.profile_args_memory = mem;
        rec.profile_args_map = static_cast<const uint32_t*>(map);
    }
    return rec.profile_args_used++;
}

// A recording's per-operation spans, once the batch that ran its last segment retired (the completion thread).
void VkDeviceContext::write_profile_ops(const Recording& rec, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket) {
    if (os::process_id() != worker_pid_ || rec.profile_ops.empty() || rec.profile_ts_used == 0 ||
        !tl::enabled(tl::Ch::gpu_op))
        return;
    gpu_timeline_.calibrate_if_due();
    // Read all used pools once; each query returns {value, availability}.
    const uint32_t total_q = rec.profile_ts_used;
    std::vector<uint64_t> ts_val(total_q, 0);
    std::vector<uint8_t> ts_ok(total_q, 0);
    std::vector<uint64_t> scratch;
    for (size_t pi = 0; pi < rec.profile_ts_pools.size(); ++pi) {
        const uint32_t base = uint32_t(pi) * Recording::kProfileTsPerPool;
        if (base >= total_q)
            break;
        const uint32_t cnt = std::min(Recording::kProfileTsPerPool, total_q - base);
        scratch.resize(size_t(cnt) * 2);
        const VkResult r =
            vkGetQueryPoolResults(device_, rec.profile_ts_pools[pi], 0, cnt, scratch.size() * sizeof(uint64_t),
                                  scratch.data(), 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (r != VK_SUCCESS && r != VK_NOT_READY)
            continue;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (scratch[2 * i + 1] != 0) {
                ts_val[base + i] = scratch[2 * i];
                ts_ok[base + i] = 1;
            }
        }
    }
    // The segment of each operation: a list split at the game's waits is several command buffers, each submitted in
    // a batch of its own, and a segment ends with its LIST op, which names it. An operation carries its segment and
    // that batch's serial; under the recording's one serial the wait between two segments read as time inside the
    // operation before it (a 20 ms program that took 0.03).
    std::vector<uint32_t> seg_of(rec.profile_ops.size(), 0);
    for (size_t i = rec.profile_ops.size(), seg = 0; i-- > 0;) {
        if (rec.profile_ops[i].kind == Recording::kProfileList)
            seg = rec.profile_ops[i].dim0;
        seg_of[i] = uint32_t(seg);
    }
    const uint32_t frame = uint32_t(rec.profile_frame);
    // DIAGNOSTIC (perf-frametime): GFX_GPU_OP_TRIGGER=<pass>:<ms>:<hold_s> arms the GFX_GPU_OP_DETAIL frames once the
    // pass's list time per frame has stayed above <ms> for <hold_s> seconds (graphics queue, list-level runs).
    static const struct Trigger {
        int pass = -1;
        double ms = 0, hold_s = 0;
    } trig = [] {
        Trigger t;
        if (const char* v = std::getenv("GFX_GPU_OP_TRIGGER"))
            if (std::sscanf(v, "%d:%lf:%lf", &t.pass, &t.ms, &t.hold_s) != 3)
                t.pass = -1;
        return t;
    }();
    static uint64_t trig_frame = 0;
    static double trig_sum_ms = 0;
    static std::chrono::steady_clock::time_point trig_since{};
    static bool trig_in_spike = false, trig_fired = false;
    const double tick_ns = double(phys_props_.limits.timestampPeriod);
    for (size_t i = 0; i < rec.profile_ops.size(); ++i) {
        const Recording::ProfileOp& op = rec.profile_ops[i];
        if (op.ts_end >= total_q || !ts_ok[op.ts_begin] || !ts_ok[op.ts_end])
            continue;
        // A buffer left out of its submission (Segment::cb_skip) never ran its stamps: what its queries hold is an
        // earlier execution's.
        if (seg_of[i] < rec.segments.size() && rec.segments[seg_of[i]].cb_skip)
            continue;
        const uint64_t seg_serial = seg_of[i] < rec.segments.size() ? rec.segments[seg_of[i]].vk_serial : 0;
        // An indirect dispatch: the groups the card read (its work has completed, so they are there to read).
        const uint32_t* groups = op.args_row != UINT32_MAX && rec.profile_args_map
                                     ? rec.profile_args_map + size_t(op.args_row) * 3
                                     : nullptr;
        tl::GpuOpMeta m;
        m.pso_hash = op.pso_hash;
        std::copy(std::begin(op.stage_hash), std::end(op.stage_hash), m.stage_hash);
        m.dim[0] = op.dim0, m.dim[1] = op.dim1, m.dim[2] = op.dim2;
        m.groups[0] = groups ? groups[0] : op.wg0;
        m.groups[1] = groups ? groups[1] : op.wg1;
        m.groups[2] = groups ? groups[2] : op.wg2;
        if (!groups && op.kind == Recording::kProfileDispatchIndirect)
            std::fill(std::begin(m.groups), std::end(m.groups), UINT32_MAX);
        m.rt_w = op.rt_w, m.rt_h = op.rt_h, m.rtv_count = op.rtv_count, m.has_dsv = op.has_dsv;
        m.pass_id = op.pass_id;
        m.op_index = uint32_t(i), m.segment = seg_of[i];
        m.vk_serial = seg_serial ? seg_serial : vk_serial;
        tl::gpu_op(op_site(op.kind), vk_queue, ts_val[op.ts_begin] & gpu_ts_mask(), ts_val[op.ts_end] & gpu_ts_mask(),
                   frame, ticket, m);
        if (trig.pass >= 0 && !trig_fired && vk_queue == 0 && op.kind == Recording::kProfileList &&
            op.pass_id == uint32_t(trig.pass)) {
            if (frame != trig_frame) {
                if (trig_frame != 0) { // evaluate the frame just completed
                    const auto now = std::chrono::steady_clock::now();
                    if (trig_sum_ms > trig.ms) {
                        if (!trig_in_spike)
                            trig_since = now, trig_in_spike = true;
                        const double held = std::chrono::duration<double>(now - trig_since).count();
                        if (held >= trig.hold_s && profile_.detail_frames != 0) {
                            uint64_t expected = UINT64_MAX;
                            const uint64_t base = frame_number() + 2;
                            if (profile_.detail_base.compare_exchange_strong(expected, base)) {
                                std::fprintf(stderr,
                                             "[gfx] gpu_op trigger: pass %d at %.2f ms held %.2f s (frame %llu): "
                                             "per-operation frames %llu..%llu\n",
                                             trig.pass, trig_sum_ms, held, static_cast<unsigned long long>(trig_frame),
                                             static_cast<unsigned long long>(base),
                                             static_cast<unsigned long long>(base + profile_.detail_frames - 1));
                            }
                            trig_fired = true;
                        }
                    } else {
                        trig_in_spike = false;
                    }
                }
                trig_frame = frame;
                trig_sum_ms = 0;
            }
            const uint64_t mask = gpu_ts_mask();
            trig_sum_ms += double(((ts_val[op.ts_end] & mask) - (ts_val[op.ts_begin] & mask)) & mask) * tick_ns * 1e-6;
        }
    }
}

// The fix-up buffer of a submission in a profiled frame: `dim0` images converted, `dim1` images first laid out.
void VkDeviceContext::write_profile_fixup(const Retire& r) {
    if (os::process_id() != worker_pid_ || !fixup_ts_pool_ || !tl::enabled(tl::Ch::gpu_op))
        return;
    uint64_t v[4] = {};
    const VkResult res = vkGetQueryPoolResults(device_, fixup_ts_pool_, r.fixup_ts, 2, sizeof v, v, 16,
                                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if ((res != VK_SUCCESS && res != VK_NOT_READY) || !v[1] || !v[3])
        return;
    tl::GpuOpMeta m;
    m.dim[0] = r.fixup_converted, m.dim[1] = r.fixup_laid_out, m.vk_serial = r.vk_serial;
    tl::gpu_op(op_site(kOpFixup), r.vk_queue, v[0] & gpu_ts_mask(), v[2] & gpu_ts_mask(), uint32_t(r.fixup_frame),
               r.exec_ticket, m);
}

// DETILE and native RT spans of a submission in a profiled frame.
void VkDeviceContext::write_profile_submit_spans(const Retire& r) {
    if (os::process_id() != worker_pid_ || !fixup_ts_pool_ || r.submit_profile_spans.empty() ||
        !tl::enabled(tl::Ch::gpu_op))
        return;
    for (const Retire::SubmitProfileSpan& sp : r.submit_profile_spans) {
        if (sp.ts_begin == UINT32_MAX || sp.ts_begin + 1 >= kFixupTsSlots)
            continue;
        uint64_t v[4] = {};
        const VkResult res = vkGetQueryPoolResults(device_, fixup_ts_pool_, sp.ts_begin, 2, sizeof v, v, 16,
                                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if ((res != VK_SUCCESS && res != VK_NOT_READY) || !v[1] || !v[3])
            continue;
        tl::GpuOpMeta m;
        m.dim[0] = sp.dim0, m.dim[1] = sp.dim1, m.dim[2] = sp.dim2;
        m.groups[0] = sp.wg0, m.groups[1] = sp.wg1, m.groups[2] = sp.wg2;
        m.op_index = sp.op_idx, m.segment = sp.seg, m.pass_id = sp.pass_id, m.vk_serial = r.vk_serial;
        tl::gpu_op(op_site(sp.kind), r.vk_queue, v[0] & gpu_ts_mask(), v[2] & gpu_ts_mask(), uint32_t(sp.frame),
                   r.exec_ticket, m);
    }
}

// ---------------------------------------------------------------- channel phases
void VkDeviceContext::log_stutter_event(const char* kind, uint64_t total_ns, const char* detail) {
    if (!stutter_log_active() || total_ns < profile_.stutter_threshold_ns.load(std::memory_order_relaxed))
        return;
    // A zone ending now, as long as the operation took; its text the phases. kind is a literal: its own site.
    const uint64_t t1 = tl::now();
    const uint64_t ticks = uint64_t((unsigned __int128)total_ns * tl::tsc_hz() / 1'000'000'000ull);
    tl::emit(tl::text_site(kind, tl::Ch::phases, tl::Bucket::none), tl::Kind::Zone, t1 > ticks ? t1 - ticks : 0, t1,
             tl::kArgString, tl::intern(detail ? detail : "-"));
}

void VkDeviceContext::install_flush_phase_listener() {
    gpu_memory_.set_flush_stutter_listener(
        [this](uint64_t total_ns, const uint64_t (&p)[memory::Stats::kFlushPhases]) {
            char detail[384];
            std::snprintf(detail, sizeof detail,
                          "lock=%llu reclaim=%llu budget=%llu pending=%llu scan=%llu staging=%llu binds=%llu "
                          "ring=%llu copies=%llu retire=%llu guard=%llu unpin=%llu unmaps=%llu listeners=%llu "
                          "trim=%llu spare=%llu",
                          static_cast<unsigned long long>(p[memory::Stats::kFlushLock] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushReclaim] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushBudget] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushPending] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushScan] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushStaging] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushBinds] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushRingWait] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushCopies] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushRetire] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushGuardOps] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushUnpin] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushUnmaps] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushListeners] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushTrim] / 1000),
                          static_cast<unsigned long long>(p[memory::Stats::kFlushSpare] / 1000));
            log_stutter_event("FLUSH", total_ns, detail);
        },
        profile_.stutter_threshold_ns.load(std::memory_order_relaxed));
}

void VkDeviceContext::set_stutter_threshold_ns_for_test(uint64_t threshold_ns) {
    profile_.stutter_threshold_ns.store(threshold_ns, std::memory_order_relaxed);
    install_flush_phase_listener();
}

// ---------------------------------------------------------------- metrics.frames, and the timeline's present
void VkDeviceContext::finish_present_metrics(bool shown, bool stamp, uint64_t serial, uint64_t frame_override) {
    auto& m = profile_.metrics;
    // The timeline's frame (numbered as frame_number() counts) and the per-present ledger's row.
    const uint64_t frame = frame_override ? frame_override : profile_.frame.load(std::memory_order_relaxed);
    diag::tl::frame_mark(frame);
    diag::tl::ledger_present(frame, shown);
    if (shown) {
        const uint64_t now_us = diag::now_us();
        m.last_us.store(now_us, std::memory_order_relaxed);
        diag::key::last_present_us.set(now_us);
        diag::key::frame.set(++m.frames);
    }
    if (m.pending_serial && q_completed_[0].load(std::memory_order_acquire) >= m.pending_serial) {
        const uint64_t ticks = m.readback_map ? *m.readback_map : 0;
        if (m.sample_frame)
            report_frame_interval(ticks, m.readback_map != nullptr);
        m.pending_serial = 0;
        m.stamp_reserved.store(false, std::memory_order_release);
    }
    if (stamp) {
        const uint64_t last_us = m.last_us.load(std::memory_order_relaxed);
        m.sample_frame = shown ? m.frames : 0;
        m.sample_us = last_us;
        if (shown)
            m.next_sample_us.store(last_us + 1'000'000, std::memory_order_relaxed);
        if (m.pool) {
            m.pending_serial = serial;
        } else {
            m.stamp_reserved.store(false, std::memory_order_release);
            if (shown)
                report_frame_interval(0, false);
        }
    }
}

void VkDeviceContext::report_frame_interval(uint64_t ticks, bool gpu_time) {
    auto& m = profile_.metrics;
    if (m.previous_frame && m.sample_us > m.previous_us) {
        const uint64_t count = m.sample_frame - m.previous_frame;
        const double cpu_ms = double(m.sample_us - m.previous_us) / (1'000.0 * count);
        char gpu_ms[32] = "unavailable";
        if (gpu_time && m.previous_ticks != UINT64_MAX) {
            const auto ns = gpu_ticks_delta_ns(m.previous_ticks, ticks, timestamp_valid_bits_, timestamp_period_ns());
            if (ns)
                std::snprintf(gpu_ms, sizeof gpu_ms, "%.3f", double(ns) / (1'000'000.0 * count));
        }
        DIAG_ALWAYS(metrics_frames,
                    "fps=%.2f cpu_ms=%.3f gpu_ms=%s interval_frames=%" PRIu64 " frames=%" PRIu64
                    " last_present_us=%" PRIu64,
                    1000.0 / cpu_ms, cpu_ms, gpu_ms, count, m.sample_frame, m.sample_us);
    }
    m.previous_ticks = gpu_time ? ticks : UINT64_MAX;
    m.previous_frame = m.sample_frame;
    m.previous_us = m.sample_us;
}

} // namespace host::gfx
