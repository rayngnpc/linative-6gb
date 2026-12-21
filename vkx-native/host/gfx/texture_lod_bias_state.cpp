// The process-wide part of texture_lod_bias.h: the environment, the counters and their log lines.
#include "gfx/texture_lod_bias.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "diag/diag.h"

namespace host::gfx {

namespace {

std::string_view env_view(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v ? std::string_view(v) : std::string_view();
}

constexpr int kSlots = 32;
std::atomic<int32_t> g_keys[kSlots];   // s6.8 bias; INT32_MIN: free
std::atomic<uint64_t> g_counts[kSlots];
std::atomic<uint64_t> g_eligible[kSlots];
std::atomic<uint64_t> g_overflow{0};
std::atomic<uint64_t> g_total{0};

void init_keys() noexcept {
    // Statics start zeroed; mark every slot free once (0 is a real bias value).
    static const bool once = [] {
        for (auto& k : g_keys)
            k.store(INT32_MIN, std::memory_order_relaxed);
        return true;
    }();
    (void)once;
}

void log_distribution(const char* why) noexcept {
    char buf[1024];
    size_t at = 0;
    int32_t lo = INT32_MAX, hi = INT32_MIN;
    for (int i = 0; i < kSlots && at + 40 < sizeof buf; ++i) {
        const int32_t k = g_keys[i].load(std::memory_order_relaxed);
        if (k == INT32_MIN)
            continue;
        lo = std::min(lo, k);
        hi = std::max(hi, k);
        const int n = std::snprintf(buf + at, sizeof buf - at, "%s%.3f:%llu/%llu", at ? "," : "", double(k) / 256.0,
                                    static_cast<unsigned long long>(g_counts[i].load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_eligible[i].load(std::memory_order_relaxed)));
        if (n > 0)
            at += size_t(n);
    }
    buf[std::min(at, sizeof buf - 1)] = '\0';
    DIAG(run_config,
         "texture_lod_bias_seen why=%s title_samplers=%llu values=%s min=%.3f max=%.3f other=%llu added=%.3f "
         "upscaler=%s scale=%s",
         why, static_cast<unsigned long long>(g_total.load(std::memory_order_relaxed)), at ? buf : "-",
         lo == INT32_MAX ? 0.0 : double(lo) / 256.0, hi == INT32_MIN ? 0.0 : double(hi) / 256.0,
         static_cast<unsigned long long>(g_overflow.load(std::memory_order_relaxed)), double(texture_lod_bias_add()),
         std::string(env_view("NATIV64_VKX_UPSCALER")).c_str(), std::string(env_view("NATIV64_VKX_UPSCALER_SCALE")).c_str());
}

} // namespace

float texture_lod_bias_add() noexcept {
    static const float add = [] {
        const std::string_view text = env_view("GFX_TEXTURE_LOD_BIAS");
        const TextureLodBiasSetting s = parse_texture_lod_bias(text);
        const float a = resolve_texture_lod_bias(s, env_view("NATIV64_VKX_UPSCALER"), env_view("NATIV64_VKX_UPSCALER_SCALE"));
        static constexpr const char* kModes[] = {"off", "auto", "fixed"};
        DIAG(run_config, "texture_lod_bias mode=%s valid=%d added=%.3f text=%s", kModes[int(s.mode)], int(s.valid),
             double(a), text.empty() ? "-" : std::string(text).c_str());
        if (!s.valid)
            std::fprintf(stderr, "vkx: GFX_TEXTURE_LOD_BIAS='%s' is not off, auto or a number: off\n",
                         std::string(text).c_str());
        return a;
    }();
    return add;
}

void note_title_sampler_bias(const DecodedSamplerState& st) noexcept {
    init_keys();
    const int32_t key = st.lod_bias_s6_8;
    const bool eligible = texture_lod_bias_applies(st);
    bool fresh = false;
    int slot = -1;
    for (int i = 0; i < kSlots; ++i) {
        int32_t k = g_keys[i].load(std::memory_order_relaxed);
        if (k == key) {
            slot = i;
            break;
        }
        if (k == INT32_MIN) {
            if (g_keys[i].compare_exchange_strong(k, key, std::memory_order_relaxed)) {
                slot = i;
                fresh = true;
                break;
            }
            if (k == key) {
                slot = i;
                break;
            }
        }
    }
    if (slot < 0)
        g_overflow.fetch_add(1, std::memory_order_relaxed);
    else {
        g_counts[slot].fetch_add(1, std::memory_order_relaxed);
        if (eligible)
            g_eligible[slot].fetch_add(1, std::memory_order_relaxed);
    }
    const uint64_t n = g_total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (fresh)
        log_distribution("new_value");
    else if (n >= 256 && (n & (n - 1)) == 0)
        log_distribution("count");
}

} // namespace host::gfx
