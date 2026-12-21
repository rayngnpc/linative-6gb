// The Nsight Perf session behind vk_nvperf.h: built only when CMake found the SDK (its headers, included from
// local/third-party at build time; nothing of the SDK is copied here). nvperf_host_impl.h is the SDK's own loader:
// every NVPW_* call goes through the library it dlopens from GFX_NVPERF_DIR on first use.
//
// Periodic: the device-wide GPU periodic sampler (NVPW_GPU_PeriodicSampler_*), triggered by the GPU's own time
// interval, so nothing is inserted into any queue; its record buffer is drained and decoded by the gfx.nvperf thread.
// Range: the Vulkan range profiler on queue 0; ranges are pushed in recorded segments (open_segment_marks), passes
// begin and end at presents, and every profiler call that touches the queue runs on the queue's own thread.
#include "gfx/vk_nvperf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

// clang-format off
#include <nvperf_host_impl.h>
#include <NvPerfInit.h>
#include <NvPerfCounterConfiguration.h>
#include <NvPerfCounterData.h>
#include <NvPerfMetricsConfigBuilder.h>
#include <NvPerfMetricsEvaluator.h>
#include <NvPerfPeriodicSamplerCommon.h>
#include <NvPerfPeriodicSamplerGpu.h>
#include <NvPerfRangeProfilerVulkan.h>
#include <NvPerfVulkan.h>
// clang-format on

#include "diag/diag.h"

namespace host::gfx {

namespace {

using Mode = NvPerfRequest::Mode;

const char* mode_name(Mode m) {
    return m == Mode::range ? "range" : m == Mode::periodic ? "periodic" : "off";
}

const char* status_name(NVPA_Status s) {
    const char* name = "NVPA_STATUS_?";
    const char* comment = nullptr;
    NVPW_NVPAStatusToString(s, &name, &comment);
    return name;
}

// The SDK's own log: into <run>/gpu/nvperf/nvperf.log (never stderr), the last error kept for an event's text.
struct SdkLog {
    std::mutex mu;
    int fd = -1;
    char last_error[192] = {};
};
SdkLog& sdk_log() {
    static SdkLog l;
    return l;
}
void on_sdk_log(const char* prefix, const char*, const char*, const char* fn, const char* msg, void*) {
    SdkLog& l = sdk_log();
    std::lock_guard<std::mutex> g(l.mu);
    if (l.fd >= 0)
        dprintf(l.fd, "%s%s || %s", prefix, fn, msg);
    if (std::strstr(prefix, "ERR")) {
        std::snprintf(l.last_error, sizeof l.last_error, "%s", msg);
        if (char* nl = std::strchr(l.last_error, '\n'))
            *nl = 0;
    }
}
const char* last_sdk_error(char* quoted, size_t cap) {
    SdkLog& l = sdk_log();
    std::lock_guard<std::mutex> g(l.mu);
    return diag::quote(quoted, cap, l.last_error);
}

// A timeline site per metric name, made once per process (sites live for the whole run).
diag::tl::Site& metric_site(const std::string& metric) {
    static std::mutex mu;
    static std::map<std::string, diag::tl::Site*> sites;
    std::lock_guard<std::mutex> g(mu);
    auto [it, fresh] = sites.emplace(metric, nullptr);
    if (fresh) {
        const std::string name = "nvperf." + metric;
        it->second = &diag::tl::text_site(strdup(name.c_str()), diag::tl::Ch::counter, diag::tl::Bucket::none);
    }
    return *it->second;
}

// One worker thread ("gfx.nvperf"): the periodic decode loop, or range rows evaluated and written off the queue.
class Worker {
  public:
    void start(std::function<void(Worker&)> body) {
        stop_ = false;
        thread_ = std::thread([this, body = std::move(body)] {
            pthread_setname_np(pthread_self(), "gfx.nvperf");
            diag::set_thread_name("gfx.nvperf");
            const auto t0 = std::chrono::steady_clock::now();
            body(*this);
            timespec cpu{};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu);
            cpu_ns_ = uint64_t(cpu.tv_sec) * 1000000000ull + uint64_t(cpu.tv_nsec);
            wall_ns_ = uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        });
    }
    // The thread's CPU and wall time, once stopped (the session's cost, in its end event).
    uint64_t cpu_ns() const { return cpu_ns_; }
    uint64_t wall_ns() const { return wall_ns_; }
    // Sleeps up to ms; false once stop() was called.
    bool wait(uint32_t ms) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait_for(l, std::chrono::milliseconds(ms), [&] { return stop_ || !jobs_.empty(); });
        return !stop_;
    }
    void post(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> l(mu_);
            jobs_.push_back(std::move(job));
        }
        cv_.notify_one();
    }
    void run_jobs() {
        for (;;) {
            std::function<void()> job;
            {
                std::lock_guard<std::mutex> l(mu_);
                if (jobs_.empty())
                    return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            job();
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable())
            thread_.join();
        run_jobs();
    }
    bool running() const { return thread_.joinable(); }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    bool stop_ = false;
    std::thread thread_;
    uint64_t cpu_ns_ = 0, wall_ns_ = 0;
};

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v)
        s += (s.empty() ? "" : ",") + x;
    return s;
}

} // namespace

struct NvPerf::Impl {
    NvPerfRequest req;
    const NvPerf::SampleHook* hook = nullptr;
    size_t dev = ~size_t(0);
    std::string chip;
    nv::perf::MetricsEvaluator evaluator;
    std::vector<NVPW_MetricEvalRequest> requests;
    std::vector<diag::tl::Site*> sites;
    nv::perf::CounterConfiguration config;
    Worker worker;
    std::atomic<uint64_t> samples{0}, records{0}, merged{0}, lost_no_clock{0}, passes{0}, rows{0};
    std::atomic<uint64_t> overflows{0};

    // periodic
    bool sampling = false;
    nv::perf::sampler::RingBufferCounterData data;
    uint32_t ring_samples = 0;
    struct Pending {
        uint64_t gpu_ns;
        std::vector<int64_t> values;
    };
    std::deque<Pending> pending; // samples before the first GPU calibration (worker only)

    // range
    nv::perf::profiler::RangeProfilerVulkan profiler;
    bool session = false;
    NvPerfQueue queue;
    std::atomic<bool> active{false}; // a pass or a collection is open (queue thread writes)
    std::atomic<bool>* range_active_flag = nullptr;
    bool in_pass = false, collecting = false;
    uint64_t collect_frame = 0, pass_index = 0;
    uint32_t sub_pass = 0;
    int tsv_fd = -1;
    int meta_fd = -1;

    bool load();
    bool build_config(NVPW_MetricsEvaluator* ev, NVPW_RawCounterConfig* raw, bool one_pass);
    void start_periodic();
    void decode_once();
    void emit(uint64_t gpu_ns, const std::vector<int64_t>& values);
    void start_range(VkInstance instance, VkPhysicalDevice phys, VkDevice device);
    void range_step(uint64_t next_frame, bool want); // on the queue's thread
    void write_ranges(std::vector<uint8_t> image, uint64_t frame, uint64_t pass);
    void write_range_meta(const std::vector<std::shared_ptr<const NvPerfRangeMeta>>& metas, uint64_t frame,
                          uint64_t pass, uint32_t vk_q);
};

bool NvPerf::Impl::load() {
    struct stat st{};
    const std::string lib = req.dir + "/libnvperf_grfx_host.so";
    if (req.dir.empty() || stat(lib.c_str(), &st) != 0) {
        char quoted[512];
        DIAG(gpu_nvperf_unavailable, "why=no_library mode=%s dir=%s", mode_name(req.mode),
             diag::quote(quoted, sizeof quoted, req.dir.c_str()));
        return false;
    }
    nv::perf::UserLogEnableStderr(false);
    nv::perf::UserLogEnableCustom(&on_sdk_log, nullptr);
    {
        SdkLog& l = sdk_log();
        std::lock_guard<std::mutex> g(l.mu);
        if (l.fd < 0)
            l.fd = diag::create_file("gpu/nvperf", "nvperf.log");
    }
    const char* paths[] = {req.dir.c_str()};
    NVPW_SetLibraryLoadPaths_Params lp{NVPW_SetLibraryLoadPaths_Params_STRUCT_SIZE};
    lp.numPaths = 1;
    lp.ppPaths = paths;
    NVPW_SetLibraryLoadPaths(&lp);
    NVPW_InitializeHost_Params hp{NVPW_InitializeHost_Params_STRUCT_SIZE};
    NVPA_Status s = NVPW_InitializeHost(&hp);
    if (s == NVPA_STATUS_SUCCESS) {
        NVPW_InitializeTarget_Params tp{NVPW_InitializeTarget_Params_STRUCT_SIZE};
        s = NVPW_InitializeTarget(&tp);
    }
    if (s != NVPA_STATUS_SUCCESS) {
        char quoted[512];
        if (s == NVPA_STATUS_NOT_LOADED)
            DIAG(gpu_nvperf_unavailable, "why=not_loaded mode=%s dir=%s", mode_name(req.mode),
                 diag::quote(quoted, sizeof quoted, req.dir.c_str()));
        else
            DIAG(gpu_nvperf_failed, "op=NVPW_InitializeHost status=%s", status_name(s));
        return false;
    }
    return true;
}

// The metric set as a counter configuration; periodic needs one pass.
bool NvPerf::Impl::build_config(NVPW_MetricsEvaluator* ev, NVPW_RawCounterConfig* raw, bool one_pass) {
    nv::perf::MetricsConfigBuilder builder;
    if (!raw || !builder.Initialize(ev, raw, chip.c_str())) {
        char quoted[256];
        DIAG(gpu_nvperf_failed, "op=config_builder chip=%s text=%s", chip.c_str(),
             last_sdk_error(quoted, sizeof quoted));
        return false;
    }
    for (const std::string& m : req.metrics) {
        NVPW_MetricEvalRequest r{};
        if (!nv::perf::ToMetricEvalRequest(ev, m.c_str(), r) || !builder.AddMetrics(&r, 1, false)) {
            char quoted[256];
            DIAG(gpu_nvperf_failed, "op=metric metric=%s chip=%s", diag::quote(quoted, sizeof quoted, m.c_str()),
                 chip.c_str());
            return false;
        }
        requests.push_back(r);
        sites.push_back(&metric_site(m));
    }
    if (!nv::perf::CreateConfiguration(builder, config)) {
        char quoted[256];
        DIAG(gpu_nvperf_failed, "op=config text=%s", last_sdk_error(quoted, sizeof quoted));
        return false;
    }
    if (one_pass && config.numPasses != 1) {
        DIAG(gpu_nvperf_failed, "op=passes passes=%zu metrics=%zu why=periodic_needs_one_pass", config.numPasses,
             req.metrics.size());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- periodic
void NvPerf::Impl::start_periodic() {
    using namespace nv::perf;
    NVPW_GPU_PeriodicSampler_IsGpuSupported_Params sp{NVPW_GPU_PeriodicSampler_IsGpuSupported_Params_STRUCT_SIZE};
    sp.deviceIndex = dev;
    if (NVPA_Status s = NVPW_GPU_PeriodicSampler_IsGpuSupported(&sp); s != NVPA_STATUS_SUCCESS || !sp.isSupported) {
        DIAG(gpu_nvperf_unsupported, "what=periodic_sampler chip=%s status=%s arch=%u sku=%u", chip.c_str(),
             status_name(s), unsigned(sp.gpuArchitectureSupportLevel), unsigned(sp.skuSupportLevel));
        return;
    }
    std::vector<uint8_t> scratch;
    NVPW_MetricsEvaluator* ev = sampler::DeviceCreateMetricsEvaluator(scratch, chip.c_str());
    if (!ev) {
        DIAG(gpu_nvperf_failed, "op=metrics_evaluator chip=%s", chip.c_str());
        return;
    }
    evaluator = MetricsEvaluator(ev, std::move(scratch));
    if (!build_config(evaluator, sampler::DeviceCreateRawCounterConfig(chip.c_str()), true))
        return;

    std::set<NVPW_GPU_PeriodicSampler_TriggerSource> triggers;
    sampler::GpuPeriodicSamplerGetSupportedTriggers(dev, triggers);
    const bool time_trigger = triggers.count(NVPW_GPU_PERIODIC_SAMPLER_TRIGGER_SOURCE_GPU_TIME_INTERVAL) != 0;
    const uint32_t trigger = time_trigger ? NVPW_GPU_PERIODIC_SAMPLER_TRIGGER_SOURCE_GPU_TIME_INTERVAL
                                          : NVPW_GPU_PERIODIC_SAMPLER_TRIGGER_SOURCE_GPU_SYSCLK_INTERVAL;
    // Decoded every ~10 ms: room for 50 ms of samples in the decoded ring, 200 ms in the GPU's record buffer.
    ring_samples = std::max<uint32_t>(64, 50'000 / req.interval_us);
    size_t record_bytes = 0;
    if (!sampler::GpuPeriodicSamplerCalculateRecordBufferSize(dev, config.configImage, size_t(ring_samples) * 4,
                                                              record_bytes)) {
        DIAG(gpu_nvperf_failed, "op=record_buffer_size");
        return;
    }
    NVPW_GPU_PeriodicSampler_BeginSession_V2_Params bp{NVPW_GPU_PeriodicSampler_BeginSession_V2_Params_STRUCT_SIZE};
    bp.deviceIndex = dev;
    bp.maxNumUndecodedSamplingRanges = 1;
    bp.pTriggerSources = &trigger;
    bp.numTriggerSources = 1;
    // A GPU time interval is in ns; the SYSCLK fallback counts clocks of a <= 3 GHz clock (the SDK's convention).
    bp.samplingInterval = uint64_t(req.interval_us) * (time_trigger ? 1000 : 3000);
    bp.recordBufferSize = record_bytes;
    bp.recordBufferAppendMode = NVPW_GPU_PERIODIC_SAMPLER_RECORD_BUFFER_APPEND_MODE_KEEP_OLDEST;
    if (NVPA_Status s = NVPW_GPU_PeriodicSampler_BeginSession_V2(&bp); s != NVPA_STATUS_SUCCESS) {
        if (s == NVPA_STATUS_INSUFFICIENT_PRIVILEGE || s == NVPA_STATUS_PROFILING_NOT_ALLOWED)
            DIAG(gpu_nvperf_permission, "op=NVPW_GPU_PeriodicSampler_BeginSession status=%s mode=periodic",
                 status_name(s));
        else
            DIAG(gpu_nvperf_failed, "op=NVPW_GPU_PeriodicSampler_BeginSession status=%s", status_name(s));
        return;
    }
    sampling = true;
    const bool ok =
        data.Initialize(ring_samples, false,
                        [&](uint32_t n, NVPW_PeriodicSampler_CounterData_AppendMode mode, std::vector<uint8_t>& image) {
                            return sampler::GpuPeriodicSamplerCreateCounterData(
                                dev, config.counterDataPrefix.data(), config.counterDataPrefix.size(), n, mode, image);
                        }) &&
        MetricsEvaluatorSetDeviceAttributes(evaluator, data.GetCounterData().data(), data.GetCounterData().size());
    NVPW_GPU_PeriodicSampler_SetConfig_Params cp{NVPW_GPU_PeriodicSampler_SetConfig_Params_STRUCT_SIZE};
    cp.deviceIndex = dev;
    cp.pConfig = config.configImage.data();
    cp.configSize = config.configImage.size();
    cp.passIndex = 0;
    NVPW_GPU_PeriodicSampler_StartSampling_Params ssp{NVPW_GPU_PeriodicSampler_StartSampling_Params_STRUCT_SIZE};
    ssp.deviceIndex = dev;
    NVPA_Status s = NVPA_STATUS_ERROR;
    if (!ok || (s = NVPW_GPU_PeriodicSampler_SetConfig(&cp)) != NVPA_STATUS_SUCCESS ||
        (s = NVPW_GPU_PeriodicSampler_StartSampling(&ssp)) != NVPA_STATUS_SUCCESS) {
        char quoted[256];
        DIAG(gpu_nvperf_failed, "op=periodic_start status=%s text=%s", ok ? status_name(s) : "counter_data",
             last_sdk_error(quoted, sizeof quoted));
        NVPW_GPU_PeriodicSampler_EndSession_Params ep{NVPW_GPU_PeriodicSampler_EndSession_Params_STRUCT_SIZE};
        ep.deviceIndex = dev;
        NVPW_GPU_PeriodicSampler_EndSession(&ep);
        sampling = false;
        return;
    }
    DIAG(gpu_nvperf, "mode=periodic chip=%s interval_us=%u trigger=%s metrics=%zu channel=%s names=%s", chip.c_str(),
         req.interval_us, time_trigger ? "gpu_time" : "sysclk", req.metrics.size(),
         diag::tl::enabled(diag::tl::Ch::counter) ? "on" : "off", join(req.metrics).c_str());
    worker.start([this](Worker& w) {
        while (w.wait(10))
            decode_once();
        decode_once();
    });
}

void NvPerf::Impl::decode_once() {
    using namespace nv::perf;
    NVPW_GPU_PeriodicSampler_GetRecordBufferStatus_V2_Params st{
        NVPW_GPU_PeriodicSampler_GetRecordBufferStatus_V2_Params_STRUCT_SIZE};
    st.deviceIndex = dev;
    st.queryNumUnreadBytes = true;
    st.queryOverflow = true;
    if (NVPW_GPU_PeriodicSampler_GetRecordBufferStatus_V2(&st) != NVPA_STATUS_SUCCESS)
        return;
    size_t unread = st.numUnreadBytes;
    for (int round = 0; unread && round < 64; ++round) {
        NVPW_GPU_PeriodicSampler_DecodeCounters_V3_Params dp{
            NVPW_GPU_PeriodicSampler_DecodeCounters_V3_Params_STRUCT_SIZE};
        dp.deviceIndex = dev;
        dp.pCounterDataImage = data.GetCounterData().data();
        dp.counterDataImageSize = data.GetCounterData().size();
        dp.numBytesToRead = unread;
        if (NVPA_Status s = NVPW_GPU_PeriodicSampler_DecodeCounters_V3(&dp); s != NVPA_STATUS_SUCCESS) {
            DIAG(gpu_nvperf_failed, "op=NVPW_GPU_PeriodicSampler_DecodeCounters status=%s", status_name(s));
            return;
        }
        merged.fetch_add(dp.numSamplesMerged, std::memory_order_relaxed);
        NVPW_GPU_PeriodicSampler_AcknowledgeRecordBuffer_Params ap{
            NVPW_GPU_PeriodicSampler_AcknowledgeRecordBuffer_Params_STRUCT_SIZE};
        ap.deviceIndex = dev;
        ap.numBytes = dp.numBytesConsumed;
        NVPW_GPU_PeriodicSampler_AcknowledgeRecordBuffer(&ap);
        unread = unread > dp.numBytesConsumed ? unread - dp.numBytesConsumed : 0;
        if (!data.UpdatePut())
            return;
        std::vector<double> values(requests.size());
        std::vector<int64_t> scaled(requests.size());
        uint32_t consumed = 0;
        const uint32_t n = data.GetNumUnreadRanges();
        data.ConsumeData([&](const uint8_t* image, size_t image_bytes, uint32_t index, bool& stop) {
            ++consumed;
            stop = consumed == n;
            sampler::SampleTimestamp t{};
            if (!sampler::CounterDataGetSampleTime(image, index, t) || !t.start || !t.end)
                return true; // a range's first sample (no trigger before it) or a trailing one: not a sample
            if (!EvaluateToGpuValues(evaluator, image, image_bytes, index, requests.size(), requests.data(),
                                     values.data()))
                return true;
            for (size_t i = 0; i < values.size(); ++i)
                scaled[i] = std::isfinite(values[i]) ? int64_t(std::llround(values[i] * 1000.0)) : 0;
            samples.fetch_add(1, std::memory_order_relaxed);
            emit(t.start, scaled);
            return true;
        });
        if (consumed)
            data.UpdateGet(consumed);
        if (dp.decodeStopReason != NVPW_GPU_PERIODIC_SAMPLER_DECODE_STOP_REASON_COUNTER_DATA_FULL)
            break;
    }
    if (st.overflow) {
        // Keep-oldest mode stops writing once full: restart (SetConfig clears the sticky overflow).
        const uint64_t n = overflows.fetch_add(1, std::memory_order_relaxed) + 1;
        DIAG(gpu_nvperf_lost, "why=overflow restarts=%llu interval_us=%u metrics=%zu", (unsigned long long)n,
             req.interval_us, requests.size());
        NVPW_GPU_PeriodicSampler_StopSampling_Params sp{NVPW_GPU_PeriodicSampler_StopSampling_Params_STRUCT_SIZE};
        sp.deviceIndex = dev;
        NVPW_GPU_PeriodicSampler_StopSampling(&sp);
        NVPW_GPU_PeriodicSampler_SetConfig_Params cp{NVPW_GPU_PeriodicSampler_SetConfig_Params_STRUCT_SIZE};
        cp.deviceIndex = dev;
        cp.pConfig = config.configImage.data();
        cp.configSize = config.configImage.size();
        NVPW_GPU_PeriodicSampler_SetConfig(&cp);
        NVPW_GPU_PeriodicSampler_ResetDecoderState_Params rp{
            NVPW_GPU_PeriodicSampler_ResetDecoderState_Params_STRUCT_SIZE};
        rp.deviceIndex = dev;
        NVPW_GPU_PeriodicSampler_ResetDecoderState(&rp);
        NVPW_GPU_PeriodicSampler_StartSampling_Params ssp{NVPW_GPU_PeriodicSampler_StartSampling_Params_STRUCT_SIZE};
        ssp.deviceIndex = dev;
        NVPW_GPU_PeriodicSampler_StartSampling(&ssp);
    }
}

// Counter records at the sample's start on the timeline clock, through the latest GPU calibration; samples before
// the first calibration wait (up to 16k of them, then the oldest are dropped and counted).
void NvPerf::Impl::emit(uint64_t gpu_ns, const std::vector<int64_t>& values) {
    constexpr size_t kMaxPending = 16384;
    uint64_t tsc = 0;
    if (!diag::tl::gpu_tsc_of(gpu_ns, &tsc)) {
        if (pending.size() == kMaxPending) {
            pending.pop_front();
            if (lost_no_clock.fetch_add(1, std::memory_order_relaxed) == 0)
                DIAG(gpu_nvperf_lost, "why=no_gpu_clock lost=1 held=%zu", kMaxPending);
        }
        pending.push_back({gpu_ns, values});
        return;
    }
    const bool on = diag::tl::enabled(diag::tl::Ch::counter);
    auto write = [&](uint64_t at, const std::vector<int64_t>& v) {
        if (*hook)
            (*hook)(at, v);
        if (!on)
            return;
        for (size_t i = 0; i < v.size(); ++i)
            diag::tl::emit(*sites[i], diag::tl::Kind::Counter, at, uint64_t(v[i]), 0, 1000);
        records.fetch_add(v.size(), std::memory_order_relaxed);
    };
    for (const Pending& p : pending) {
        uint64_t at = 0;
        diag::tl::gpu_tsc_of(p.gpu_ns, &at);
        write(at, p.values);
    }
    pending.clear();
    write(tsc, values);
}

// ---------------------------------------------------------------- range
void NvPerf::Impl::start_range(VkInstance instance, VkPhysicalDevice phys, VkDevice device) {
    using namespace nv::perf;
    if (queue.queue_count != 1) { // only with a queue count set by hand (requested_vk_queue_count)
        DIAG(gpu_nvperf_unsupported, "what=range_multi_queue queues=%u fix=\"--exp vk_queues=1 (GFX_VK_QUEUES=1)\"",
             queue.queue_count);
        return;
    }
    if (!profiler::VulkanIsGpuSupported(instance, phys, device)) {
        char quoted[256];
        DIAG(gpu_nvperf_unsupported, "what=range_profiler chip=%s text=%s", chip.c_str(),
             last_sdk_error(quoted, sizeof quoted));
        return;
    }
    std::vector<uint8_t> scratch(VulkanCalculateMetricsEvaluatorScratchBufferSize(chip.c_str()));
    NVPW_MetricsEvaluator* ev =
        scratch.empty() ? nullptr : VulkanCreateMetricsEvaluator(scratch.data(), scratch.size(), chip.c_str());
    if (!ev) {
        DIAG(gpu_nvperf_failed, "op=metrics_evaluator chip=%s", chip.c_str());
        return;
    }
    evaluator = MetricsEvaluator(ev, std::move(scratch));
    if (!build_config(evaluator, profiler::VulkanCreateRawCounterConfig(chip.c_str()), false))
        return;
    profiler::SessionOptions options;
    options.maxNumRanges = 8192; // segment executions in one frame
    options.avgRangeNameLength = 24;
    options.numTraceBuffers = 8;
    bool ok = false;
    queue.run([&](VkQueue q) { ok = profiler.BeginSession(instance, phys, device, q, queue.family, options); });
    if (!ok) {
        char quoted[256];
        const char* text = last_sdk_error(quoted, sizeof quoted);
        if (std::strstr(quoted, "permission") || std::strstr(quoted, "ERR_NVGPUCTRPERM"))
            DIAG(gpu_nvperf_permission, "op=NVPW_VK_Profiler_Queue_BeginSession mode=range text=%s", text);
        else
            DIAG(gpu_nvperf_failed, "op=NVPW_VK_Profiler_Queue_BeginSession text=%s", text);
        return;
    }
    session = true;
    tsv_fd = diag::create_file("gpu/nvperf", "ranges.tsv");
    if (tsv_fd >= 0) {
        std::string head = "# vkx gpu/nvperf/ranges.tsv v1 chip=" + chip + "\npass\tframe\trange";
        for (const auto& m : req.metrics)
            head += "\t" + m;
        head += "\n";
        if (write(tsv_fd, head.data(), head.size()) < 0)
            DIAG(gpu_nvperf_failed, "op=write file=gpu/nvperf/ranges.tsv errno=%d", errno);
    }
    meta_fd = diag::create_file("gpu/nvperf", "ranges_meta.tsv");
    if (meta_fd >= 0) {
        const std::string head = nvperf_range_meta_header();
        if (write(meta_fd, head.data(), head.size()) < 0)
            DIAG(gpu_nvperf_failed, "op=write file=gpu/nvperf/ranges_meta.tsv errno=%d", errno);
    }
    worker.start([](Worker& w) {
        while (w.wait(1000))
            w.run_jobs();
    });
    DIAG(gpu_nvperf, "mode=range chip=%s passes_per_collection=%zu metrics=%zu names=%s", chip.c_str(),
         config.numPasses, req.metrics.size(), join(req.metrics).c_str());
}

// One present, on the queue's thread: end the frame's pass, decode a finished collection, begin the next frame's
// pass when the spec selects it.
void NvPerf::Impl::range_step(uint64_t next_frame, bool want) {
    if (in_pass) {
        profiler.EndPass();
        in_pass = false;
        ++sub_pass;
    }
    // Drain completed passes as they arrive. Waiting for the last submission first
    // exhausts the trace-buffer pool on long, multi-pass metric sets.
    if (collecting && sub_pass != 0) {
        nv::perf::profiler::DecodeResult r;
        if (!profiler.DecodeCounters(r)) {
            char quoted[256];
            DIAG(gpu_nvperf_failed, "op=range_decode text=%s", last_sdk_error(quoted, sizeof quoted));
            collecting = false;
        } else if (r.allStatisticalSamplesCollected) {
            const uint64_t pass = pass_index++;
            passes.fetch_add(1, std::memory_order_relaxed);
            worker.post([this, image = std::move(r.counterDataImage), frame = collect_frame, pass]() mutable {
                write_ranges(std::move(image), frame, pass);
            });
            collecting = false;
        }
    }
    if (want && !collecting) {
        // perf-frametime: per-dispatch ranges (GFX_NVPERF_DISPATCH_PASSES) nest inside the segment ranges: two levels
        static const uint16_t nesting = std::getenv("GFX_NVPERF_DISPATCH_PASSES") ? 2 : 1;
        if (profiler.EnqueueCounterCollection(config, nesting)) {
            collecting = true;
            collect_frame = next_frame;
            sub_pass = 0;
        }
    }
    if (want && collecting && !profiler.AllPassesSubmitted()) {
        in_pass = profiler.BeginPass();
    } else if (collecting && !want && !profiler.AllPassesSubmitted()) {
        DIAG(gpu_nvperf_failed, "op=passes passes=%zu frame=%llu why=window_shorter_than_passes", config.numPasses,
             (unsigned long long)collect_frame);
        collecting = false; // the state machine drops it at the next EnqueueCounterCollection
    }
    const bool is_active = in_pass || collecting;
    active.store(is_active, std::memory_order_relaxed);
    if (range_active_flag)
        range_active_flag->store(is_active, std::memory_order_relaxed);
}

void NvPerf::Impl::write_range_meta(const std::vector<std::shared_ptr<const NvPerfRangeMeta>>& metas, uint64_t frame,
                                    uint64_t pass, uint32_t vk_q) {
    if (meta_fd < 0 || metas.empty())
        return;
    std::string out;
    out.reserve(metas.size() * 96);
    for (const auto& meta : metas) {
        if (meta)
            out += format_nvperf_range_meta_row(pass, frame, vk_q, *meta);
    }
    if (!out.empty() && write(meta_fd, out.data(), out.size()) < 0)
        DIAG(gpu_nvperf_failed, "op=write file=gpu/nvperf/ranges_meta.tsv errno=%d", errno);
}

void NvPerf::Impl::write_ranges(std::vector<uint8_t> image, uint64_t frame, uint64_t pass) {
    using namespace nv::perf;
    if (image.empty() || !MetricsEvaluatorSetDeviceAttributes(evaluator, image.data(), image.size()))
        return;
    char name[64];
    std::snprintf(name, sizeof name, "pass%llu-f%llu.counterdata", (unsigned long long)pass, (unsigned long long)frame);
    if (int fd = diag::create_file("gpu/nvperf", name); fd >= 0) {
        if (write(fd, image.data(), image.size()) < 0)
            DIAG(gpu_nvperf_failed, "op=write file=gpu/nvperf/%s errno=%d", name, errno);
        close(fd);
    }
    const size_t n = CounterDataGetNumRanges(image.data());
    std::vector<double> values(requests.size());
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        if (!EvaluateToGpuValues(evaluator, image.data(), image.size(), i, requests.size(), requests.data(),
                                 values.data()))
            continue;
        out += std::to_string(pass) + "\t" + std::to_string(frame) + "\t" +
               profiler::CounterDataGetRangeName(image.data(), i, '/');
        for (double v : values) {
            char cell[32];
            std::snprintf(cell, sizeof cell, "\t%.6g", v);
            out += cell;
        }
        out += "\n";
        rows.fetch_add(1, std::memory_order_relaxed);
    }
    if (tsv_fd >= 0 && !out.empty() && write(tsv_fd, out.data(), out.size()) < 0)
        DIAG(gpu_nvperf_failed, "op=write file=gpu/nvperf/ranges.tsv errno=%d", errno);
}

// ---------------------------------------------------------------- the public face
NvPerf::NvPerf() = default;
NvPerf::~NvPerf() {
    stop();
}

void NvPerf::configure(const NvPerfRequest& request) {
    request_ = request;
    impl_.reset();
    ranges_ = false;
    if (request.mode == Mode::off)
        return;
    auto impl = std::make_unique<Impl>();
    impl->req = request;
    if (impl->load())
        impl_ = std::move(impl);
}

bool NvPerf::wanted() const noexcept {
    return impl_ != nullptr;
}

namespace {
bool listed(const std::vector<const char*>& v, const char* name) {
    for (const char* e : v)
        if (!std::strcmp(e, name))
            return true;
    return false;
}
} // namespace

void NvPerf::add_instance_extensions(uint32_t api_version, std::vector<const char*>& exts) {
    if (!impl_)
        return;
    std::vector<const char*> need;
    if (!nv::perf::VulkanAppendInstanceRequiredExtensions(need, api_version)) {
        char quoted[256];
        DIAG(gpu_nvperf_failed, "op=instance_extensions text=%s", last_sdk_error(quoted, sizeof quoted));
        impl_.reset();
        return;
    }
    for (const char* e : need)
        if (!listed(exts, e))
            exts.push_back(e);
}

void NvPerf::add_device_extensions(VkInstance instance, VkPhysicalDevice phys, std::vector<const char*>& exts) {
    if (!impl_)
        return;
    std::vector<const char*> need;
    if (!nv::perf::VulkanAppendDeviceRequiredExtensions(instance, phys, (void*)vkGetInstanceProcAddr, need)) {
        // Not an NVIDIA device (or a driver the SDK does not know): start() names it.
        return;
    }
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> have(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, have.data());
    for (const char* e : need) {
        bool ok = false;
        for (const auto& h : have)
            ok |= !std::strcmp(h.extensionName, e);
        if (ok && !listed(exts, e))
            exts.push_back(e);
    }
}

void NvPerf::start(VkInstance instance, VkPhysicalDevice phys, VkDevice device, const NvPerfQueue& queue) {
    if (!impl_)
        return;
    Impl& m = *impl_;
    m.queue = queue;
    m.hook = &sample_hook_;
    m.range_active_flag = &range_active_;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    if (props.vendorID != 0x10de) {
        DIAG(gpu_nvperf_unsupported, "what=not_nvidia vendor=%#x device=%s", props.vendorID, props.deviceName);
        impl_.reset();
        return;
    }
    if (!nv::perf::VulkanLoadDriver(instance)) {
        char quoted[256];
        DIAG(gpu_nvperf_failed, "op=NVPW_VK_LoadDriver text=%s", last_sdk_error(quoted, sizeof quoted));
        impl_.reset();
        return;
    }
    m.dev = nv::perf::VulkanGetNvperfDeviceIndex(instance, phys, device);
    if (m.dev == ~size_t(0)) {
        DIAG(gpu_nvperf_unsupported, "what=device_index device=%s", props.deviceName);
        impl_.reset();
        return;
    }
    const nv::perf::DeviceIdentifiers ids = nv::perf::GetDeviceIdentifiers(m.dev);
    m.chip = ids.pChipName ? ids.pChipName : "";
    // Clock guard (perf-frametime): never set clocks (no NVPW_Device_SetClockSetting anywhere in vkx); read the status
    // (read-only) before and after the session starts and refuse to collect while the clocks report locked.
    auto clock_status = [&](const char* when) -> int {
        NVPW_Device_GetClockStatus_Params cs{NVPW_Device_GetClockStatus_Params_STRUCT_SIZE};
        cs.deviceIndex = m.dev;
        const NVPA_Status st = NVPW_Device_GetClockStatus(&cs);
        std::fprintf(stderr, "[gfx] nvperf clock status %s: status=%d (%s) level=%d\n", when, int(st),
                     st == NVPA_STATUS_SUCCESS ? "ok" : "query failed", int(cs.clockStatus));
        return st == NVPA_STATUS_SUCCESS ? int(cs.clockStatus) : -1;
    };
    auto locked = [](int c) {
        return c == NVPW_DEVICE_CLOCK_STATUS_LOCKED_TO_RATED_TDP || c == NVPW_DEVICE_CLOCK_STATUS_LOCKED;
    };
    if (locked(clock_status("before"))) {
        DIAG(gpu_nvperf_failed, "op=clock_guard why=clocks_locked_before_session");
        impl_.reset();
        return;
    }
    if (request_.mode == Mode::periodic)
        m.start_periodic();
    else
        m.start_range(instance, phys, device);
    if (locked(clock_status("after"))) {
        DIAG(gpu_nvperf_failed, "op=clock_guard why=clocks_locked_after_session_start");
        impl_.reset();
        return;
    }
    ranges_ = m.session;
    if (!m.sampling && !m.session)
        impl_.reset();
}

void NvPerf::push_range(VkCommandBuffer cb, const char* name) const {
    nv::perf::profiler::VulkanPushRange(cb, name);
}

void NvPerf::pop_range(VkCommandBuffer cb) const {
    nv::perf::profiler::VulkanPopRange(cb);
}

void NvPerf::note_submitted_ranges(std::vector<std::shared_ptr<const NvPerfRangeMeta>> metas, uint32_t queue) const {
    if (!ranges_ || !impl_ || metas.empty())
        return;
    Impl* m = impl_.get();
    m->queue.post([m, metas = std::move(metas), queue](VkQueue) mutable {
        if (!m->in_pass || m->sub_pass != 0)
            return;
        const uint64_t frame = m->collect_frame;
        const uint64_t pass = m->pass_index;
        m->worker.post(
            [m, metas = std::move(metas), frame, pass, queue]() { m->write_range_meta(metas, frame, pass, queue); });
    });
}

void NvPerf::on_present(uint64_t next_frame, uint64_t busy_base) {
    if (!ranges_)
        return;
    Impl* m = impl_.get();
    const bool want = request_.frames.has_frame(next_frame, busy_base);
    if (!want && !m->active.load(std::memory_order_relaxed))
        return;
    m->active.store(true, std::memory_order_relaxed); // until the queue's thread has run the step
    range_active_.store(true, std::memory_order_release);
    m->queue.post([m, next_frame, want](VkQueue) { m->range_step(next_frame, want); });
}

void NvPerf::stop() {
    if (!impl_)
        return;
    Impl& m = *impl_;
    if (!m.sampling && !m.session) { // configured, never started (the device did not come up)
        impl_.reset();
        return;
    }
    if (m.sampling) {
        m.worker.stop();
        NVPW_GPU_PeriodicSampler_StopSampling_Params sp{NVPW_GPU_PeriodicSampler_StopSampling_Params_STRUCT_SIZE};
        sp.deviceIndex = m.dev;
        NVPW_GPU_PeriodicSampler_StopSampling(&sp);
        NVPW_GPU_PeriodicSampler_EndSession_Params ep{NVPW_GPU_PeriodicSampler_EndSession_Params_STRUCT_SIZE};
        ep.deviceIndex = m.dev;
        NVPW_GPU_PeriodicSampler_EndSession(&ep);
        m.sampling = false;
    }
    if (m.session) {
        m.queue.run([&](VkQueue) {
            if (m.in_pass)
                m.profiler.EndPass();
            m.in_pass = false;
            m.profiler.EndSession();
        });
        m.worker.stop();
        m.session = false;
    }
    if (m.tsv_fd >= 0)
        close(m.tsv_fd);
    m.tsv_fd = -1;
    if (m.meta_fd >= 0)
        close(m.meta_fd);
    m.meta_fd = -1;
    range_active_.store(false, std::memory_order_relaxed);
    const Stats s = stats();
    if (!m.pending.empty())
        DIAG(gpu_nvperf_lost, "why=no_gpu_clock lost=%llu", (unsigned long long)(s.lost_no_clock + m.pending.size()));
    const double wall_s = double(m.worker.wall_ns()) * 1e-9;
    DIAG(gpu_nvperf,
         "end mode=%s samples=%llu records=%llu merged=%llu overflow_restarts=%llu passes=%llu rows=%llu "
         "thread_cpu_ms=%.1f wall_s=%.2f cpu_pct=%.3f",
         mode_name(request_.mode), (unsigned long long)s.samples, (unsigned long long)s.records,
         (unsigned long long)s.merged, (unsigned long long)m.overflows.load(), (unsigned long long)s.passes,
         (unsigned long long)s.rows, double(m.worker.cpu_ns()) * 1e-6, wall_s,
         wall_s > 0 ? double(m.worker.cpu_ns()) * 1e-7 / wall_s : 0.0);
    ranges_ = false;
    impl_.reset();
}

NvPerf::Stats NvPerf::stats() const {
    Stats s;
    if (!impl_)
        return s;
    const Impl& m = *impl_;
    s.samples = m.samples.load();
    s.records = m.records.load();
    s.merged = m.merged.load();
    s.overflow_restarts = m.overflows.load();
    s.lost_no_clock = m.lost_no_clock.load();
    s.passes = m.passes.load();
    s.rows = m.rows.load();
    return s;
}

} // namespace host::gfx
