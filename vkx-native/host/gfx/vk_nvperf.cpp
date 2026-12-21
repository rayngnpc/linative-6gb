// The Nsight Perf request's parsing and metric sets; the session itself is vk_nvperf_sdk.cpp (built only with the SDK).
// Without the SDK every request is a gpu.nvperf_unavailable event and nothing else.
#include "gfx/vk_nvperf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "diag/diag.h"

#ifndef HOST_GFX_NVPERF_DEFAULT_DIR
#define HOST_GFX_NVPERF_DEFAULT_DIR ""
#endif

namespace host::gfx {

namespace {

const char* stage_tag(uint8_t stage) noexcept {
    switch (stage) {
    case NvPerfRangeMeta::kStageCs:
        return "cs";
    case NvPerfRangeMeta::kStagePs:
        return "ps";
    case NvPerfRangeMeta::kStageMs:
        return "ms";
    case NvPerfRangeMeta::kStageVs:
        return "vs";
    case NvPerfRangeMeta::kStageGs:
        return "gs";
    default:
        return "unk";
    }
}

std::string sanitize_tsv_token(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\t' || c == '\r' || c == '\n' || c == '|')
            out.push_back(' ');
        else
            out.push_back(c);
    }
    return out;
}

std::vector<std::string> split_list(std::string_view text) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= text.size()) {
        size_t end = text.find(',', at);
        if (end == std::string_view::npos)
            end = text.size();
        if (end > at)
            out.emplace_back(text.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

} // namespace

const std::vector<std::string>& nvperf_default_metrics(NvPerfRequest::Mode mode) {
    // Periodic: "is the GPU (and its SMs) busy, and with what", device-wide, in one pass of the GB20x sampler
    // (checked with the SDK's Monitoring tool on the RTX 5080: these nine schedule in one pass; lts__throughput or
    // gpu__scheduler_engine_gr_gpfifo_cycles_idle do not). Nine metrics at the 1 ms default are 9,000 records a
    // second: the decoding thread's tail ring holds about two seconds of them.
    static const std::vector<std::string> periodic = {
        "gr__cycles_active.avg.pct_of_peak_sustained_elapsed",          // the graphics engine has work at all
        "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",          // SMs with at least one warp resident
        "sm__inst_executed_realtime.avg.pct_of_peak_sustained_elapsed", // issue rate: busy SMs doing work
        "sm__warps_active_realtime.avg.pct_of_peak_sustained_elapsed",  // occupancy (latency hiding)
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",           // VRAM bandwidth
        "lts__t_sectors_realtime.avg.pct_of_peak_sustained_elapsed",    // L2 traffic
        "pcie__read_bytes.sum.per_second",                              // host memory the GPU reads (uploads)
        "pcie__write_bytes.sum.per_second",                             // and writes (readbacks)
        "gpc__cycles_elapsed.avg.per_second",                           // the graphics clock (power state)
    };
    // Range: per recorded segment, where its time goes (duration, SM busy, issue and occupancy, memory), in one pass
    // so one frame gives every range all of them (the breakdown metrics sm__throughput and lts__throughput would
    // take 31 and 4 passes, i.e. as many frames, on GB203: counted offline with the SDK's config builder).
    static const std::vector<std::string> range = {
        "gpu__time_duration.sum",
        "gr__cycles_active.avg.pct_of_peak_sustained_elapsed",
        "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
        "sm__inst_executed_realtime.avg.pct_of_peak_sustained_elapsed",
        "sm__warps_active_realtime.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "lts__t_sectors_realtime.avg.pct_of_peak_sustained_elapsed",
    };
    return mode == NvPerfRequest::Mode::range ? range : periodic;
}

const char* nvperf_default_dir() noexcept {
    return HOST_GFX_NVPERF_DEFAULT_DIR;
}

void NvPerfRangeMeta::note_shader(uint64_t hash, uint8_t stage, uint32_t n) {
    if (!hash || !n)
        return;
    for (NvPerfShaderUse& u : shaders) {
        if (u.hash == hash && u.stage == stage) {
            u.count += n;
            return;
        }
    }
    constexpr size_t kMaxTrackedShaders = 128;
    if (shaders.size() < kMaxTrackedShaders)
        shaders.push_back({hash, stage, n});
}

void NvPerfRangeMeta::note_label(std::string_view label) {
    if (label.empty())
        return;
    constexpr size_t kMaxLabels = 16;
    if (pix_labels.size() >= kMaxLabels)
        return;
    std::string clean = sanitize_tsv_token(label);
    if (clean.empty())
        return;
    for (const auto& existing : pix_labels)
        if (existing == clean)
            return;
    pix_labels.push_back(std::move(clean));
}

std::string NvPerfRangeNames::next(uint64_t frame, uint16_t pass) {
    std::lock_guard lock(mutex_);
    const uint32_t ordinal = counters_[frame][pass]++;
    while (counters_.size() > 8)
        counters_.erase(counters_.begin());
    return "p" + std::to_string(pass) + "#" + std::to_string(ordinal);
}

std::string nvperf_range_meta_header() {
    return "# vkx gpu/nvperf/ranges_meta.tsv v2\n"
           "pass\tframe\trange\tqueue\tpix_labels\tdraws\tdispatches\trt_ops\ttop_shaders\tfolded_dispatches\n";
}

std::string format_nvperf_range_meta_row(uint64_t pass, uint64_t frame, uint32_t queue, const NvPerfRangeMeta& meta) {
    char range_buf[48];
    std::snprintf(range_buf, sizeof range_buf, "list r%u s%u", meta.rec_id, meta.seg_idx);
    std::string labels;
    if (meta.pix_labels.empty()) {
        labels = "-";
    } else {
        for (size_t i = 0; i < meta.pix_labels.size(); ++i) {
            if (i)
                labels.push_back('|');
            labels += sanitize_tsv_token(meta.pix_labels[i]);
        }
    }
    std::vector<NvPerfShaderUse> ranked = meta.shaders;
    std::sort(ranked.begin(), ranked.end(), [](const NvPerfShaderUse& a, const NvPerfShaderUse& b) {
        if (a.count != b.count)
            return a.count > b.count;
        if (a.stage != b.stage)
            return a.stage < b.stage;
        return a.hash < b.hash;
    });
    constexpr size_t kTopShaders = 12;
    if (ranked.size() > kTopShaders)
        ranked.resize(kTopShaders);
    std::string shaders;
    if (ranked.empty()) {
        shaders = "-";
    } else {
        char tok[48];
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (i)
                shaders.push_back(',');
            std::snprintf(tok, sizeof tok, "%s:0x%016llx:%u", stage_tag(ranked[i].stage),
                          static_cast<unsigned long long>(ranked[i].hash), ranked[i].count);
            shaders += tok;
        }
    }
    char prefix[128];
    std::snprintf(prefix, sizeof prefix, "%llu\t%llu\t%s\t%u\t", static_cast<unsigned long long>(pass),
                  static_cast<unsigned long long>(frame), meta.range_name.empty() ? range_buf : meta.range_name.c_str(), queue);
    char counts[64];
    std::snprintf(counts, sizeof counts, "\t%u\t%u\t%u\t", meta.draws, meta.dispatches, meta.rt_ops);
    std::string row;
    row.reserve(std::strlen(prefix) + labels.size() + std::strlen(counts) + shaders.size() + 1);
    row += prefix;
    row += labels;
    row += counts;
    row += shaders;
    row.push_back('\t');
    row += std::to_string(meta.folded_dispatches);
    row.push_back('\n');
    return row;
}

NvPerfRequest parse_nvperf_request(const char* v, const char* m, const char* iv, const char* dir) {
    NvPerfRequest r;
    r.dir = dir && *dir ? dir : "";
    if (!v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "off"))
        return r;
    const std::string_view text(v);
    const size_t colon = text.find(':');
    const std::string_view mode = text.substr(0, colon);
    const std::string_view arg = colon == std::string_view::npos ? std::string_view() : text.substr(colon + 1);
    if (mode == "periodic") {
        r.mode = NvPerfRequest::Mode::periodic;
        r.metrics = split_list(arg);
    } else if (mode == "range") {
        r.mode = NvPerfRequest::Mode::range;
        if (!r.frames.parse(std::string(arg).c_str()) || r.frames.empty()) {
            char quoted[256];
            DIAG(gpu_nvperf_failed, "op=config var=GFX_NVPERF text=%s why=frame_spec",
                 diag::quote(quoted, sizeof quoted, v));
            r.mode = NvPerfRequest::Mode::off;
            return r;
        }
    } else {
        char quoted[256];
        DIAG(gpu_nvperf_failed, "op=config var=GFX_NVPERF text=%s why=mode", diag::quote(quoted, sizeof quoted, v));
        return r;
    }
    if (m && *m)
        r.metrics = split_list(m);
    if (iv && *iv) {
        char* end = nullptr;
        const unsigned long us = std::strtoul(iv, &end, 10);
        if (end && !*end && us >= 10 && us <= 1000000)
            r.interval_us = uint32_t(us);
        else
            DIAG(gpu_nvperf_failed, "op=config var=GFX_NVPERF_INTERVAL_US why=range_10_to_1000000 default=%u",
                 r.interval_us);
    }
    if (r.metrics.empty())
        r.metrics = nvperf_default_metrics(r.mode);
    return r;
}

#if !HOST_GFX_HAVE_NVPERF
// This build has no SDK: a request says so, and nothing else happens.
struct NvPerf::Impl {};
NvPerf::NvPerf() = default;
NvPerf::~NvPerf() = default;
void NvPerf::configure(const NvPerfRequest& request) {
    request_ = request;
    if (request.mode != NvPerfRequest::Mode::off)
        DIAG(gpu_nvperf_unavailable, "why=not_built mode=%s",
             request.mode == NvPerfRequest::Mode::range ? "range" : "periodic");
}
bool NvPerf::wanted() const noexcept {
    return false;
}
void NvPerf::add_instance_extensions(uint32_t, std::vector<const char*>&) {}
void NvPerf::add_device_extensions(VkInstance, VkPhysicalDevice, std::vector<const char*>&) {}
void NvPerf::start(VkInstance, VkPhysicalDevice, VkDevice, const NvPerfQueue&) {}
void NvPerf::push_range(VkCommandBuffer, const char*) const {}
void NvPerf::pop_range(VkCommandBuffer) const {}
void NvPerf::note_submitted_ranges(std::vector<std::shared_ptr<const NvPerfRangeMeta>>, uint32_t) const {}
void NvPerf::on_present(uint64_t, uint64_t) {}
void NvPerf::stop() {}
NvPerf::Stats NvPerf::stats() const {
    return {};
}
#endif

} // namespace host::gfx
