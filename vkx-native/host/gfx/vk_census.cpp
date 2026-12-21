// perf-frametime gate 67: access census (vk_census.h).
#include "gfx/vk_census.h"
#include <unordered_set>
#include <map>

#include "gfx/native_binding_abi.h"
#include "gfx/vk_backend.h"

#include "diag/frame_spec.h"

#include "census/spv_census.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <thread>
#include <tuple>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace host::gfx::census {
namespace {

struct State {
    bool parsed = false, on = false, gpu_all = true;
    diag::FrameSpec spec, gpu_spec;
    std::mutex mu;
    bool arena_tried = false;
    uint64_t arena_va = 0, arena_bytes = 0, arena_used = 0;
    uint8_t* arena_map = nullptr;
    FILE* out = nullptr;
    uint64_t granules_written = 0, dropped = 0;
};
State& st() {
    static State* s = new State();
    return *s;
}
void parse_once() {
    State& s = st();
    if (s.parsed)
        return;
    s.parsed = true;
    const char* e = std::getenv("GFX_CENSUS");
    s.on = e && *e && s.spec.parse(e) && !s.spec.empty();
    const char* g = std::getenv("GFX_CENSUS_GPU");
    if (g && *g && s.gpu_spec.parse(g) && !s.gpu_spec.empty())
        s.gpu_all = false;
}
const char* out_dir() {
    const char* d = std::getenv("GFX_CENSUS_DIR");
    return d && *d ? d : ".";
}
uint64_t census_mb() {
    const char* e = std::getenv("GFX_CENSUS_MB");
    const long n = e ? std::strtol(e, nullptr, 10) : 0;
    return uint64_t(n >= 64 && n <= 4096 ? n : 640) << 20;
}

// RDNA descriptor words: V# base (48-bit) and range, T# base (256-byte units, 40 bits) and shape
uint64_t vsharp_base(const uint32_t* w) { return uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32); }
uint32_t vsharp_stride(const uint32_t* w) { return (w[1] >> 16) & 0x3FFFu; }
uint64_t tsharp_base(const uint32_t* w) { return (uint64_t(w[0]) | (uint64_t(w[1] & 0xFFu) << 32)) << 8; }

} // namespace

double wall_ms() noexcept {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

namespace {
std::mutex g_gfx_mu;
std::unordered_map<uint64_t, uint64_t> g_gfx_map;
} // namespace
namespace {
thread_local uint64_t t_scope[3] = {};
std::unordered_map<uint64_t, uint64_t> g_lib_map; // under g_gfx_mu
} // namespace
GfxScope::GfxScope(uint64_t ms, uint64_t vs, uint64_t ps) noexcept {
    for (int i = 0; i < 3; ++i)
        saved[i] = t_scope[i];
    t_scope[0] = ms;
    t_scope[1] = vs;
    t_scope[2] = ps;
}
GfxScope::~GfxScope() {
    for (int i = 0; i < 3; ++i)
        t_scope[i] = saved[i];
}
bool gfx_scope_wanted() noexcept {
    return gfx_wants(t_scope[0]) || gfx_wants(t_scope[1]) || gfx_wants(t_scope[2]);
}
void lib_register(uint64_t lib, uint64_t census_lib) {
    std::lock_guard lk(g_gfx_mu);
    g_lib_map[lib] = census_lib;
}
uint64_t lib_lookup(uint64_t lib) noexcept {
    std::lock_guard lk(g_gfx_mu);
    const auto it = g_lib_map.find(lib);
    return it == g_lib_map.end() ? 0 : it->second;
}
void gfx_register(uint64_t pipeline, uint64_t census_pipeline) {
    std::lock_guard lk(g_gfx_mu);
    g_gfx_map[pipeline] = census_pipeline;
}
uint64_t gfx_lookup(uint64_t pipeline) noexcept {
    std::lock_guard lk(g_gfx_mu);
    const auto it = g_gfx_map.find(pipeline);
    return it == g_gfx_map.end() ? 0 : it->second;
}
bool gfx_wants(uint64_t program_hash) noexcept {
    static const std::unordered_set<uint64_t> set = [] {
        std::unordered_set<uint64_t> out;
        const char* p = std::getenv("GFX_CENSUS_GFX");
        if (!p || !*p)
            return out;
        if (FILE* f = std::fopen(p, "r")) {
            char line[64];
            while (std::fgets(line, sizeof line, f))
                if (const uint64_t h = std::strtoull(line, nullptr, 16))
                    out.insert(h);
            std::fclose(f);
        }
        std::fprintf(stderr, "[gfx] census: %zu graphics program hashes to instrument\n", out.size());
        return out;
    }();
    return program_hash && set.count(program_hash) != 0;
}
bool enabled() noexcept {
    parse_once();
    return st().on;
}

bool active(VkDeviceContext& ctx, uint64_t frame) noexcept {
    if (!enabled() || frame == UINT64_MAX)
        return false;
    uint64_t present = 0, busy = diag::FrameSpec::kNoBusy;
    ctx.frame_capture().present_progress(present, busy);
    if (busy == UINT64_MAX || busy == 0)
        busy = diag::FrameSpec::kNoBusy;
    return st().spec.has_frame(frame, busy);
}

bool gpu_frame(VkDeviceContext& ctx, uint64_t frame) noexcept {
    if (st().gpu_all)
        return true;
    uint64_t present = 0, busy = diag::FrameSpec::kNoBusy;
    ctx.frame_capture().present_progress(present, busy);
    if (busy == UINT64_MAX || busy == 0)
        busy = diag::FrameSpec::kNoBusy;
    return st().gpu_spec.has_frame(frame, busy);
}

bool prebuild(VkDeviceContext& ctx, uint64_t frame) noexcept {
    if (!enabled() || frame == UINT64_MAX || st().spec.busy.empty())
        return false;
    uint64_t present = 0, busy = 0;
    ctx.frame_capture().present_progress(present, busy);
    if (busy == UINT64_MAX || busy == 0 || frame < busy)
        return false;
    static const uint64_t lead = [] {
        const char* e = std::getenv("GFX_CENSUS_LEAD");
        const long n = e ? std::strtol(e, nullptr, 10) : 0;
        return uint64_t(n >= 60 && n <= 100000 ? n : 2400);
    }();
    const uint64_t first = st().spec.busy.front().a;
    const uint64_t rel = frame - busy;
    return rel + lead >= first && rel <= st().spec.busy.back().b;
}

bool alloc_bitmaps(VkDeviceContext& ctx, uint64_t heap_final_va, uint64_t heap_bytes, uint64_t& gpu_va,
                   uint8_t*& cpu) noexcept {
    State& s = st();
    constexpr uint64_t kBytes = (xlat::CensusLayout::kBytes + 255u) & ~uint64_t(255u);
    uint64_t off = 0;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.arena_tried) {
            s.arena_tried = true;
            s.arena_bytes = census_mb();
            if (!ctx.census_arena(s.arena_bytes, s.arena_va, s.arena_map)) {
                std::fprintf(stderr, "[gfx] census: no host-visible device-local arena of %llu MiB: census off\n",
                             static_cast<unsigned long long>(s.arena_bytes >> 20));
                s.arena_va = 0;
            } else {
                std::fprintf(stderr, "[gfx] census: arena %llu MiB, %llu granules\n",
                             static_cast<unsigned long long>(s.arena_bytes >> 20),
                             static_cast<unsigned long long>(s.arena_bytes / kBytes));
            }
        }
        if (!s.arena_va || s.arena_used + kBytes > s.arena_bytes) {
            ++s.dropped;
            return false;
        }
        off = s.arena_used;
        s.arena_used += kBytes;
    }
    cpu = s.arena_map + off;
    gpu_va = s.arena_va + off;
    std::memset(cpu, 0, xlat::CensusLayout::kBytes);
    const xlat::HeapTraceHeader h{heap_final_va, std::min<uint64_t>(heap_bytes, uint64_t(xlat::CensusLayout::kSlotBits) * 32u),
                                  0, 0};
    std::memcpy(cpu, &h, sizeof h);
    return true;
}

void note_key(std::vector<std::string>& v, const std::string& key) {
    if (std::find(v.begin(), v.end(), key) == v.end())
        v.push_back(key);
}
std::string image_key(uint64_t guest_va, uint32_t width, uint32_t height, uint32_t format) {
    char b[64];
    std::snprintf(b, sizeof b, "I%llx:%ux%u:%u", static_cast<unsigned long long>(guest_va), width, height, format);
    return b;
}
std::string range_key(uint64_t va, uint64_t bytes) {
    char b[48];
    std::snprintf(b, sizeof b, "B%llx+%llx", static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    return b;
}

namespace {
void decode_and_write(const RecCensus& rc, uint32_t vk_queue, uint64_t vk_serial, uint64_t exec_ticket) noexcept;
struct FinishQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::tuple<std::shared_ptr<RecCensus>, uint32_t, uint64_t, uint64_t>> jobs;
    bool worker = false;
};
FinishQueue& fq() {
    static FinishQueue* q = new FinishQueue();
    return *q;
}
void finish_worker() {
    FinishQueue& q = fq();
    for (;;) {
        std::tuple<std::shared_ptr<RecCensus>, uint32_t, uint64_t, uint64_t> job;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&] { return !q.jobs.empty(); });
            job = std::move(q.jobs.front());
            q.jobs.pop_front();
        }
        decode_and_write(*std::get<0>(job), std::get<1>(job), std::get<2>(job), std::get<3>(job));
    }
}
} // namespace

void finish(const std::shared_ptr<RecCensus>& rc, uint32_t vk_queue, uint64_t vk_serial, uint64_t exec_ticket) noexcept {
    {
        std::lock_guard<std::mutex> lk(rc->written_mu);
        if (rc->written)
            return;
        rc->written = true;
    }
    std::fprintf(stderr, "[gfx] census: gpu_done rec %u frame %llu queue %u serial %llu t %.1f ms (%zu granules)\n",
                 rc->rec_id, static_cast<unsigned long long>(rc->frame), vk_queue,
                 static_cast<unsigned long long>(vk_serial), wall_ms(), rc->granules.size());
    std::fflush(stderr);
    FinishQueue& q = fq();
    std::lock_guard<std::mutex> lk(q.mu);
    q.jobs.emplace_back(rc, vk_queue, vk_serial, exec_ticket);
    if (!q.worker) {
        q.worker = true;
        std::thread(finish_worker).detach();
    }
    q.cv.notify_one();
}

namespace {
void decode_and_write(const RecCensus& rc, uint32_t vk_queue, uint64_t vk_serial, uint64_t exec_ticket) noexcept {
    using L = xlat::CensusLayout;
    State& s = st();
    std::string text;
    text.reserve(4096);
    char b[256];
    uint32_t gi = 0;
    std::vector<uint8_t> cached;
    // gate 67c: the whole heap's native indices (SSBO, texel, storage image) -> resource keys, for indices a program reached
    // without a traced slot (direct heap indexing); built once per heap per recording, on first need
    struct IndexMaps {
        std::unordered_map<uint32_t, std::string> ssbo, img, tex;
    };
    // cached across recordings (one worker thread): the heap's indices are stable within a frame
    static std::map<std::pair<uint64_t, uint64_t>, IndexMaps> heap_maps;
    auto heap_index = [&](const Granule& g) -> const IndexMaps* {
        if (!g.heap_game_va || !g.heap_bytes)
            return nullptr;
        if (heap_maps.size() > 8)
            heap_maps.erase(heap_maps.begin());
        auto [it, fresh] = heap_maps.try_emplace(std::make_pair(rc.frame, g.heap_game_va));
        if (fresh) {
            const uint64_t n = std::min<uint64_t>(g.heap_bytes / 32u, uint64_t(L::kSlotBits));
            for (uint64_t sl = 0; sl < n; ++sl) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(g.heap_game_va + sl * 32u);
                if (native_abi::slot_is_image(w)) {
                    if (const uint32_t ii = w[7] & native_abi::kImageIndexMask) {
                        const uint32_t width = ((w[1] >> 30) | (w[2] << 2)) & 0x3FFFu, height = (w[2] >> 14) & 0x3FFFu;
                        it->second.img.try_emplace(ii, image_key(tsharp_base(w), width + 1, height + 1,
                                                                 (w[1] >> 20) & 0x1FFu));
                    }
                } else if (native_abi::is_native_tagged(w)) {
                    const uint64_t base = vsharp_base(w);
                    if (!base)
                        continue;
                    const std::string key = range_key(base, uint64_t(w[native_abi::kWordBytes]));
                    it->second.ssbo.try_emplace(w[4], key);
                    if (w[5])
                        it->second.tex.try_emplace(w[5], key);
                }
            }
        }
        return &it->second;
    };
    auto resolve = [&](const std::unordered_map<uint32_t, std::string>& local, uint32_t i, const Granule& g, int which,
                       const char* prefix) -> std::string {
        if (const auto it = local.find(i); it != local.end())
            return it->second;
        if (const IndexMaps* m = heap_index(g)) {
            const auto& mm = which == 0 ? m->ssbo : which == 1 ? m->img : m->tex;
            if (const auto it = mm.find(i); it != mm.end())
                return it->second;
        }
        char k[24];
        std::snprintf(k, sizeof k, "%s%u", prefix, i);
        return k;
    };
    for (const Granule& g0 : rc.granules) {
        Granule g = g0; // shallow fields; bitmaps from a cached copy of the arena (one bulk read)
        if (g0.gpu_cpu) {
            cached.resize(L::kBytes);
            std::memcpy(cached.data(), g0.gpu_cpu, L::kBytes);
            g.gpu_cpu = cached.data();
        }
        std::vector<std::string> reads = g.reads, writes = g.writes;
        uint32_t flags = g.flags;
        // descriptor slots: GPU-traced plus the host's static table slots
        std::vector<uint32_t> slots = g.table_slots;
        uint32_t heap_written = 0, gflags = 0;
        auto bit = [&](uint32_t off, uint32_t i) {
            return (g.gpu_cpu[off + (i >> 3)] >> (i & 7)) & 1u;
        };
        if (g.gpu_cpu) {
            std::memcpy(&heap_written, g.gpu_cpu + offsetof(xlat::HeapTraceHeader, heap_written), 4);
            std::memcpy(&gflags, g.gpu_cpu + offsetof(xlat::HeapTraceHeader, reserved), 4);
            if (gflags & 1u)
                flags |= 8u; // an unattributed store
            const uint32_t nslots = uint32_t(std::min<uint64_t>(g.heap_bytes / 32u, L::kSlotBits));
            for (uint32_t w = 0; w < nslots / 32u; ++w) {
                uint32_t word;
                std::memcpy(&word, g.gpu_cpu + L::kSlots + w * 4u, 4);
                while (word) {
                    const uint32_t k = uint32_t(__builtin_ctz(word));
                    word &= word - 1u;
                    slots.push_back(w * 32u + k);
                }
            }
        }
        std::sort(slots.begin(), slots.end());
        slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
        // decode slots against the heap as it stands now (host copy)
        std::unordered_map<uint32_t, std::string> ssbo_key, img_key, tex_key;
        for (uint32_t sl : slots) {
            if (!g.heap_game_va || uint64_t(sl) * 32u + 32u > g.heap_bytes)
                continue;
            const uint32_t* w = reinterpret_cast<const uint32_t*>(g.heap_game_va + uint64_t(sl) * 32u);
            if (native_abi::slot_is_image(w)) {
                const uint64_t base = tsharp_base(w);
                const uint32_t width = ((w[1] >> 30) | (w[2] << 2)) & 0x3FFFu, height = (w[2] >> 14) & 0x3FFFu;
                const std::string key = image_key(base, width + 1, height + 1, (w[1] >> 20) & 0x1FFu);
                const bool uav = (w[7] & native_abi::kImageIndexMask) != 0u;
                // gate 69: a UAV image named by a slot is a possible write ("?"); the storage-image write bitmap
                // (kImgW, resolved below) names the ones actually written
                note_key(reads, key);
                if (uav)
                    note_key(writes, key + "?");
                if (uav)
                    img_key[w[7] & native_abi::kImageIndexMask] = key;
            } else {
                const uint64_t base = vsharp_base(w);
                if (!base)
                    continue; // null
                const uint32_t stride = vsharp_stride(w);
                const uint64_t bytes = native_abi::is_native_tagged(w) ? uint64_t(w[native_abi::kWordBytes])
                                                                         : uint64_t(w[2]) * std::max(1u, stride);
                const std::string key = range_key(base, bytes);
                const bool writable = native_abi::is_native_tagged(w) && (w[7] & native_abi::kFlagWritable) != 0u;
                note_key(reads, key);
                if (writable)
                    note_key(writes, key + "?"); // a UAV the program may write (see the GPU write bitmaps)
                if (native_abi::is_native_tagged(w)) {
                    ssbo_key[w[4]] = key;
                    if (w[5])
                        tex_key[w[5]] = key;
                }
            }
        }
        if (g.gpu_cpu) {
            for (uint32_t i = 0; i < L::kSsboBits; ++i) {
                if (!(g.gpu_cpu[L::kSsboW + (i >> 3)] | g.gpu_cpu[L::kSsboR + (i >> 3)]))
                    { i |= 7u; continue; }
                const bool w_ = bit(L::kSsboW, i), r_ = bit(L::kSsboR, i);
                if (!w_ && !r_)
                    continue;
                const std::string key = resolve(ssbo_key, i, g, 0, "S");
                if (r_)
                    note_key(reads, key);
                if (w_)
                    note_key(writes, key);
            }
            for (uint32_t i = 0; i < L::kImgBits; ++i) {
                if (!g.gpu_cpu[L::kImgW + (i >> 3)]) { i |= 7u; continue; }
                if (!bit(L::kImgW, i))
                    continue;
                note_key(writes, resolve(img_key, i, g, 1, "SI"));
            }
            for (uint32_t i = 0; i < L::kTexBits; ++i) {
                if (!bit(L::kTexW, i))
                    continue;
                note_key(writes, resolve(tex_key, i, g, 2, "ST"));
            }
            for (uint32_t i = 0; i < L::kPageBits; ++i) {
                const uint8_t rw = g.gpu_cpu[L::kPageR + (i >> 3)] | g.gpu_cpu[L::kPageW + (i >> 3)];
                if (!rw) { i |= 7u; continue; }
                char k[24];
                std::snprintf(k, sizeof k, "P%x", i);
                if (bit(L::kPageR, i))
                    note_key(reads, k);
                if (bit(L::kPageW, i))
                    note_key(writes, k);
            }
        }
        for (const auto& [va, type] : g.root_views) {
            char k[32];
            std::snprintf(k, sizeof k, "R%llx", static_cast<unsigned long long>(va));
            note_key(reads, k);
            if (type == 4)
                note_key(writes, k);
        }
        std::string progs;
        for (uint64_t p : g.programs) {
            std::snprintf(b, sizeof b, "%s%016llx", progs.empty() ? "" : ",", static_cast<unsigned long long>(p));
            progs += b;
        }
        std::snprintf(b, sizeof b, "%llu\t%u\t%u\t%u\t%llu\t%llu\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t",
                      static_cast<unsigned long long>(rc.frame), rc.rec_id, rc.compute_family ? 1u : 0u, vk_queue,
                      static_cast<unsigned long long>(vk_serial), static_cast<unsigned long long>(exec_ticket), gi,
                      g.pass, g.op_lo, g.op_hi, g.dispatches, g.draws, g.traced, g.untraced, flags);
        text += b;
        auto join = [&](const std::vector<std::string>& v) {
            std::string o;
            for (const std::string& k : v) {
                if (!o.empty())
                    o += ',';
                o += k;
            }
            return o.empty() ? std::string("-") : o;
        };
        text += join(reads);
        text += '\t';
        text += join(writes);
        text += '\t';
        text += progs.empty() ? "-" : progs;
        text += '\n';
        ++gi;
    }
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.out) {
        const std::string path = std::string(out_dir()) + "/census_granules.tsv";
        s.out = std::fopen(path.c_str(), "w");
        if (s.out)
            std::fputs("frame\trec\tcompute_list\tvk_queue\tvk_serial\tticket\tgranule\tpass\top_lo\top_hi\tdispatches\t"
                       "draws\ttraced\tuntraced\tflags\treads\twrites\tprograms\n",
                       s.out);
    }
    if (s.out) {
        std::fputs(text.c_str(), s.out);
        std::fflush(s.out); // a bench run ends by _exit
        s.granules_written += rc.granules.size();
    }
}

} // namespace
} // namespace host::gfx::census
