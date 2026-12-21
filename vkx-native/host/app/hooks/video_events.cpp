// The video decoder's cached-CPU-decode & upload-on-commit boundary (Bink2Scarlett.dll): see video_events.h.

#include "video_events.h"
#include "diag/diag.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include "game_events.h"
#include "gfx/d3d12_xs.h"
#include "loader/import_registry.h"
#include "loader/pe_image.h"

extern "C" {
uint64_t video_events_bink_reg_resume = 0;
uint64_t video_events_bink_create_resume = 0;
uint64_t video_events_bink_create_deferred_resume = 0;
uint64_t video_events_bink_create_streamed_resume = 0;
void __attribute__((ms_abi)) video_events_bink_reg_invoke_stock(void* movie);
uint64_t __attribute__((ms_abi)) video_events_bink_create_invoke_stock(uint64_t pool_kind, void* plane_layout,
                                                                       void* out_planes, uint64_t pool_slot,
                                                                       uint64_t pool_param,
                                                                       uint64_t defer_registration);
uint64_t __attribute__((ms_abi)) video_events_bink_create_deferred_invoke_stock(void* pending_slots, void* plane_layout,
                                                                                void* out_planes);
uint64_t __attribute__((ms_abi)) video_events_bink_create_streamed_invoke_stock(uint64_t movie_hash,
                                                                                void* out_planes_ptr, void* extra);

void __attribute__((ms_abi)) video_events_bink_register_planes_entry(void* movie) {
    host::gfx::bink_enter_register_scope();
    video_events_bink_reg_invoke_stock(movie);
    host::gfx::bink_leave_register_scope();
}

uint64_t __attribute__((ms_abi)) video_events_bink_create_planes_entry(uint64_t pool_kind, void* plane_layout,
                                                                       void* out_planes, uint64_t pool_slot,
                                                                       uint64_t pool_param,
                                                                       uint64_t defer_registration) {
    host::gfx::bink_enter_register_scope();
    const uint64_t r = video_events_bink_create_invoke_stock(pool_kind, plane_layout, out_planes, pool_slot, pool_param,
                                                             defer_registration);
    host::gfx::bink_leave_register_scope();
    return r;
}

uint64_t __attribute__((ms_abi)) video_events_bink_create_deferred_entry(void* pending_slots, void* plane_layout,
                                                                         void* out_planes) {
    host::gfx::bink_enter_register_scope();
    const uint64_t r = video_events_bink_create_deferred_invoke_stock(pending_slots, plane_layout, out_planes);
    host::gfx::bink_leave_register_scope();
    return r;
}

uint64_t __attribute__((ms_abi)) video_events_bink_create_streamed_entry(uint64_t movie_hash, void* out_planes_ptr,
                                                                         void* extra) {
    host::gfx::bink_enter_register_scope();
    const uint64_t r = video_events_bink_create_streamed_invoke_stock(movie_hash, out_planes_ptr, extra);
    host::gfx::bink_leave_register_scope();
    return r;
}
}

namespace host::app {
namespace {

#define MS __attribute__((ms_abi))

using Plane = VideoPlane;
using FrameBuffers = VideoFrameBuffers;

using FnRegister = void MS (*)(void* bink, FrameBuffers* fb);
using FnDoFrame = int32_t MS (*)(void* bink);
using FnAsyncMulti = int32_t MS (*)(void* bink, uint32_t* threads, int32_t thread_count);
using FnAsyncWait = int32_t MS (*)(void* bink, int32_t us);
using FnNextFrame = void MS (*)(void* bink);
using FnGoto = void MS (*)(void* bink, uint32_t frame, int32_t flags);
using FnClose = void MS (*)(void* bink);

FnRegister g_real_register = nullptr;
FnDoFrame g_real_do_frame = nullptr;
FnAsyncMulti g_real_async_multi = nullptr;
FnAsyncWait g_real_async_wait = nullptr;
FnNextFrame g_real_next_frame = nullptr;
FnGoto g_real_goto = nullptr;
FnClose g_real_close = nullptr;

constexpr int32_t kMaxFrameSets = 3;
constexpr int kPlanesPerSet = 5;
constexpr uint32_t kNoFrameCommitted = UINT32_MAX;
constexpr size_t kPlaneAlign = 64;
constexpr size_t kPlaneTailPad = 64;

struct AlignedFree {
    void operator()(uint8_t* p) const noexcept {
        if (!p)
            return;
        ::operator delete(p, std::align_val_t{kPlaneAlign});
    }
};
using AlignedBuffer = std::unique_ptr<uint8_t[], AlignedFree>;

AlignedBuffer alloc_cached_plane_buffer(uint64_t bytes) {
    if (!bytes)
        return nullptr;
    const uint64_t padded = ((bytes + kPlaneAlign - 1) & ~(uint64_t(kPlaneAlign) - 1)) + kPlaneTailPad;
    void* p = ::operator new(static_cast<size_t>(padded), std::align_val_t{kPlaneAlign}, std::nothrow);
    if (!p)
        return nullptr;
    std::memset(p, 0, static_cast<size_t>(padded));
    return AlignedBuffer(static_cast<uint8_t*>(p));
}

struct PlaneBinding {
    uint64_t guest_va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pitch = 0;
    uint64_t bytes = 0;
    AlignedBuffer cpu_buf;
};

struct Registered {
    FrameBuffers* game_record = nullptr; // game's own binkMovie+0x58 record (alive while decoder is)
    FrameBuffers bink_fb{};              // host-owned shadow record handed to BinkRegisterFrameBuffers
    int32_t total_frames = 0;
    PlaneBinding sets[kMaxFrameSets][kPlanesPerSet]{};
    bool async_in_flight = false;
    uint32_t last_committed_frame_num = kNoFrameCommitted;
};

std::mutex g_mu;
VideoEventSink g_sink{};
std::unordered_map<void*, std::shared_ptr<Registered>> g_registered; // by HBINK

VideoEventSink current_sink() {
    std::lock_guard lk(g_mu);
    return g_sink;
}

bool sink_has_callbacks(const VideoEventSink& sink) {
    return sink.on_plane_registered || sink.on_frame_upload || sink.on_plane_unregistered || sink.on_invalid_record;
}

bool sink_available(const VideoEventSink& sink) {
    return sink_has_callbacks(sink) || host::gfx::active_device() != nullptr;
}

// grcTexture_MapCpu (0x14512183a..0x14512185c) translates arena GPU-alias Map pointers to `mem_arena_cpu_base`
// (`arena_cpu_view`) before Bink_RegisterTexturePlanes stores them, while CreatePlacedResourceX keys the owning
// VkImage by its GPU VA (`arena_alias`, or the unchanged VA outside the arena).
uint64_t to_gpu_plane_va(uint64_t guest_va) noexcept {
    return guest_va ? game_events_translate_cpu_to_gpu_arena_va(guest_va) : 0;
}

void emit_registered(const VideoEventSink& sink, uint64_t guest_va, uint64_t bytes) {
    if (sink.on_plane_registered) {
        sink.on_plane_registered(sink.ctx, guest_va, bytes);
    } else if (!sink_has_callbacks(sink)) {
        host::gfx::bink_register_plane(to_gpu_plane_va(guest_va), bytes);
    }
}

bool emit_frame_upload(const VideoEventSink& sink, const VideoPlaneUpload* planes, size_t count) {
    if (!planes || !count)
        return true;
    if (sink.on_frame_upload)
        return sink.on_frame_upload(sink.ctx, planes, count);
    if (!sink_has_callbacks(sink)) {
        host::gfx::BinkPlaneUpload batch[kPlanesPerSet]{};
        for (size_t i = 0; i < count; ++i) {
            batch[i] = host::gfx::BinkPlaneUpload{to_gpu_plane_va(planes[i].guest_va),
                                                  planes[i].data,
                                                  planes[i].width,
                                                  planes[i].height,
                                                  planes[i].pitch,
                                                  planes[i].bytes};
        }
        return host::gfx::bink_upload_planes(batch, count);
    }
    return true;
}

void emit_unregistered(const VideoEventSink& sink, uint64_t guest_va, uint64_t bytes) {
    if (sink.on_plane_unregistered) {
        sink.on_plane_unregistered(sink.ctx, guest_va, bytes);
    } else if (!sink_has_callbacks(sink)) {
        host::gfx::bink_unregister_plane(to_gpu_plane_va(guest_va), bytes);
    }
}

bool has_any_plane(const FrameBuffers& fb) {
    for (int f = 0; f < kMaxFrameSets; ++f)
        for (int p = 0; p < kPlanesPerSet; ++p)
            if (fb.frames[f][p].buffer)
                return true;
    return false;
}

// Single validated frame-set count helper (S23): accepts 1..3; treats an empty zero-count record as a quiet no-op;
// rejects out-of-range counts (or zero count with populated planes) with an error reason rather than clamping.
bool validate_frame_count(const FrameBuffers& fb, int32_t& out_n, const char*& err) {
    if (fb.total_frames >= 1 && fb.total_frames <= kMaxFrameSets) {
        out_n = fb.total_frames;
        err = nullptr;
        return true;
    }
    out_n = 0;
    if (fb.total_frames == 0 && !has_any_plane(fb)) {
        err = nullptr;
        return false;
    }
    err = "total_frames out of range (expected 1..3)";
    return false;
}

// Single validated decoded frame-set selector (S23): validates total_frames and requires 0 <= frame_num < total_frames
// without modulo folding into another frame set.
bool select_frame_set(const FrameBuffers& fb, int32_t& out_n, int& out_set, const char*& err) {
    if (!validate_frame_count(fb, out_n, err))
        return false;
    if (fb.frame_num >= static_cast<uint32_t>(out_n)) {
        err = "frame_num out of range for total_frames";
        return false;
    }
    out_set = static_cast<int>(fb.frame_num);
    return true;
}

void emit_invalid(const VideoEventSink& sink, const char* reason, const FrameBuffers& fb) {
    if (sink.on_invalid_record) {
        sink.on_invalid_record(sink.ctx, reason, fb.total_frames, fb.frame_num);
    } else {
        DIAG(video_invalid_record, "why=%s total_frames=%d frame_num=%u", reason ? reason : "unknown", fb.total_frames,
             fb.frame_num);
    }
}

void collect_registered_planes(const Registered& reg, std::vector<std::pair<uint64_t, uint64_t>>& out) {
    for (int32_t f = 0; f < reg.total_frames && f < kMaxFrameSets; ++f) {
        for (int p = 0; p < kPlanesPerSet; ++p) {
            const PlaneBinding& pb = reg.sets[f][p];
            if (pb.guest_va && pb.bytes)
                out.emplace_back(pb.guest_va, pb.bytes);
        }
    }
}

std::shared_ptr<Registered> build_registered_record(FrameBuffers* game_fb, int32_t n, const char*& err) {
    auto reg = std::make_shared<Registered>();
    reg->game_record = game_fb;
    reg->bink_fb = *game_fb;
    reg->total_frames = n;
    for (int f = 0; f < kMaxFrameSets; ++f) {
        for (int p = 0; p < kPlanesPerSet; ++p)
            reg->bink_fb.frames[f][p].buffer = nullptr;
    }
    for (int32_t f = 0; f < n; ++f) {
        for (int p = 0; p < kPlanesPerSet; ++p) {
            const Plane& pl = game_fb->frames[f][p];
            const uint32_t width = (p == 1 || p == 2) ? game_fb->crcb_width : game_fb->ya_width;
            const uint32_t height = (p == 1 || p == 2) ? game_fb->crcb_height : game_fb->ya_height;
            if (!pl.buffer || !pl.pitch || !height)
                continue;
            const uint64_t bytes = uint64_t(pl.pitch) * height;
            AlignedBuffer buf = alloc_cached_plane_buffer(bytes);
            if (!buf) {
                err = "failed to allocate host cached CPU buffer for Bink plane";
                return nullptr;
            }
            PlaneBinding& dst = reg->sets[f][p];
            dst.guest_va = reinterpret_cast<uint64_t>(pl.buffer);
            dst.width = width;
            dst.height = height;
            dst.pitch = pl.pitch;
            dst.bytes = bytes;
            dst.cpu_buf = std::move(buf);
            reg->bink_fb.frames[f][p].buffer = dst.cpu_buf.get();
        }
    }
    return reg;
}

// Prepares registration, swaps `g_registered[bink]`, and returns both the new and previous state so `wrap_register`
// can call `g_real_register(bink, &new_reg->bink_fb)` before releasing `old_reg`'s cached CPU buffers.
struct RegisterTransition {
    VideoEventSink sink{};
    std::shared_ptr<Registered> new_reg;
    std::shared_ptr<Registered> old_reg;
    const char* err = nullptr;
    FrameBuffers bad_fb{};
};

RegisterTransition begin_register(void* bink, FrameBuffers* game_fb) {
    RegisterTransition tr{};
    tr.sink = current_sink();
    if (!sink_available(tr.sink) || !game_fb)
        return tr;
    int32_t n = 0;
    const bool valid = validate_frame_count(*game_fb, n, tr.err);
    if (valid) {
        tr.new_reg = build_registered_record(game_fb, n, tr.err);
        if (!tr.new_reg)
            tr.bad_fb = *game_fb;
    } else if (tr.err) {
        tr.bad_fb = *game_fb;
    }
    {
        std::lock_guard lk(g_mu);
        if (tr.new_reg) {
            auto& slot = g_registered[bink];
            tr.old_reg = std::move(slot);
            slot = tr.new_reg;
        } else if (auto it = g_registered.find(bink); it != g_registered.end()) {
            tr.old_reg = std::move(it->second);
            g_registered.erase(it);
        }
    }
    return tr;
}

void finish_register(RegisterTransition& tr) {
    if (tr.old_reg) {
        std::vector<std::pair<uint64_t, uint64_t>> old_planes;
        collect_registered_planes(*tr.old_reg, old_planes);
        for (const auto& [va, bytes] : old_planes)
            emit_unregistered(tr.sink, va, bytes);
        tr.old_reg.reset();
    }
    if (!tr.new_reg) {
        if (tr.err)
            emit_invalid(tr.sink, tr.err, tr.bad_fb);
        return;
    }
    std::vector<std::pair<uint64_t, uint64_t>> new_planes;
    collect_registered_planes(*tr.new_reg, new_planes);
    for (const auto& [va, bytes] : new_planes)
        emit_registered(tr.sink, va, bytes);
}

enum class CommitMode : uint8_t { Always, AsyncWait, NextFrameIfAdvanced };

void commit_active_frame_set(void* bink, CommitMode mode) {
    const VideoEventSink sink = current_sink();
    if (!sink_available(sink))
        return;

    std::shared_ptr<Registered> reg;
    int set = 0;
    const char* err = nullptr;
    FrameBuffers bad_fb{};
    {
        std::lock_guard lk(g_mu);
        const auto it = g_registered.find(bink);
        if (it == g_registered.end() || !it->second)
            return;
        reg = it->second;
        const bool was_async = reg->async_in_flight;
        if (mode == CommitMode::AsyncWait)
            reg->async_in_flight = false;
        const uint32_t cur_frame_num = reg->bink_fb.frame_num;
        if (mode == CommitMode::AsyncWait && !was_async && reg->last_committed_frame_num == cur_frame_num)
            return;
        if (mode == CommitMode::NextFrameIfAdvanced &&
            (reg->last_committed_frame_num == kNoFrameCommitted || reg->last_committed_frame_num == cur_frame_num))
            return;

        int32_t n = 0;
        if (!select_frame_set(reg->bink_fb, n, set, err)) {
            if (err)
                bad_fb = reg->bink_fb;
            reg.reset();
        }
    }

    if (err) {
        emit_invalid(sink, err, bad_fb);
        return;
    }
    if (!reg)
        return;

    // Upload all populated planes of the completed frame set atomically as one batch while `reg` is pinned by our
    // local shared_ptr (safe even against a concurrent close/re-register). Either every plane is staged and enqueued
    // together or none are, and the slot is published ONLY on full batch success (S12).
    VideoPlaneUpload batch[kPlanesPerSet]{};
    size_t batch_count = 0;
    for (int p = 0; p < kPlanesPerSet; ++p) {
        const PlaneBinding& pb = reg->sets[set][p];
        if (!pb.guest_va || !pb.bytes || !pb.cpu_buf)
            continue;
        VideoPlaneUpload& up = batch[batch_count++];
        up.guest_va = pb.guest_va;
        up.data = pb.cpu_buf.get();
        up.width = pb.width;
        up.height = pb.height;
        up.pitch = pb.pitch;
        up.bytes = pb.bytes;
        up.frame_set = static_cast<uint32_t>(set);
        up.plane_index = static_cast<uint32_t>(p);
    }
    if (batch_count > 0 && !emit_frame_upload(sink, batch, batch_count))
        return;

    {
        std::lock_guard lk(g_mu);
        if (auto it = g_registered.find(bink); it != g_registered.end() && it->second == reg)
            reg->last_committed_frame_num = static_cast<uint32_t>(set);
    }
    // Publish the completed slot index to the game's binkMovie+0x6c ONLY AFTER all planes of this set are uploaded,
    // so the render thread (Bink_GetMovieDrawData) never samples an un-uploaded slot.
    if (reg->game_record)
        __atomic_store_n(&reg->game_record->frame_num, static_cast<uint32_t>(set), __ATOMIC_RELEASE);
}

void MS wrap_register(void* bink, FrameBuffers* game_fb) {
    if (!bink || !game_fb) {
        g_real_register(bink, game_fb);
        return;
    }
    RegisterTransition tr = begin_register(bink, game_fb);
    if (tr.new_reg) {
        g_real_register(bink, &tr.new_reg->bink_fb);
    } else if (!tr.err || tr.old_reg) {
        // Empty zero-frame record, no active graphics sink, or replacing a prior registration on an invalid
        // record: repoint Bink away from `tr.old_reg->bink_fb` before `finish_register` frees its buffers.
        g_real_register(bink, game_fb);
    }
    finish_register(tr);
}

// NATIV64_SKIP_INTRO=1 (a benchmark run, which the launcher alone sets) skips the intro movie: the first movie
// the process opens. Without the switch no additional export is wrapped. The boot splash and its pipeline
// compiles are not a movie and run as before (boot_pipeline_drain.h).
// The method follows skuza-oss/vodka pull request 2291 (original by C-GDev); this code is written anew.
// The title ends a movie when its frame number reaches its frame count. The skip sets that state.
// The first frame is decoded before the skip. Without it the title shows its zeroed planes as a green image.
struct BinkHead { // the start of the structure that HBINK points at
    uint32_t width, height, frames;
    uint32_t frame_num; // the current frame, from 1
    uint32_t last_frame_num;
};
enum class IntroState { Unknown, FirstFrame, Skipped, Done };

using FnAny = uint64_t MS (*)(void* bink, uint64_t a, uint64_t b, uint64_t c);
FnAny g_real_wait = nullptr;
FnAny g_real_should_skip = nullptr;
FnAny g_real_do_frame_async = nullptr;
FnAny g_real_pause = nullptr;
FnAny g_real_set_volume = nullptr;

std::mutex g_intro_mu;
IntroState g_intro_state = IntroState::Unknown;
void* g_intro_movie = nullptr;
std::vector<uint64_t> g_intro_tracks; // sound tracks whose volume the title set

bool skip_intro_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NATIV64_SKIP_INTRO");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// Returns true when `bink` is the intro movie and its first frame is decoded. Keeps that movie on its last frame.
bool intro_skipped(void* bink) {
    if (!skip_intro_on() || !bink)
        return false;
    std::lock_guard lk(g_intro_mu);
    auto* const head = static_cast<BinkHead*>(bink);
    if (g_intro_state == IntroState::Unknown) { // the first movie of the process is the intro
        g_intro_state = IntroState::FirstFrame;
        g_intro_movie = bink;
    }
    if (g_intro_state != IntroState::Skipped || bink != g_intro_movie)
        return false;
    head->frame_num = head->frames;
    head->last_frame_num = head->frames;
    return true;
}

// Call this after a frame of `bink` is decoded and uploaded.
void intro_frame_decoded(void* bink) {
    if (!skip_intro_on())
        return;
    std::vector<uint64_t> tracks;
    {
        std::lock_guard lk(g_intro_mu);
        if (g_intro_state != IntroState::FirstFrame || bink != g_intro_movie)
            return;
        g_intro_state = IntroState::Skipped;
        tracks = g_intro_tracks;
    }
    if (g_real_pause)
        g_real_pause(bink, 1, 0, 0);
    if (g_real_set_volume) {
        g_real_set_volume(bink, 0, 0, 0);
        for (const uint64_t track : tracks)
            g_real_set_volume(bink, track, 0, 0);
    }
    DIAG(video_intro_skipped, "frames=%u", static_cast<BinkHead*>(bink)->frames);
}

void intro_closed(void* bink) {
    if (!skip_intro_on())
        return;
    std::lock_guard lk(g_intro_mu);
    if (bink == g_intro_movie) {
        g_intro_state = IntroState::Done;
        g_intro_movie = nullptr;
    }
}

uint64_t MS wrap_wait(void* bink, uint64_t a, uint64_t b, uint64_t c) {
    return intro_skipped(bink) ? 0 : g_real_wait(bink, a, b, c);
}

uint64_t MS wrap_should_skip(void* bink, uint64_t a, uint64_t b, uint64_t c) {
    return intro_skipped(bink) ? 0 : g_real_should_skip(bink, a, b, c);
}

uint64_t MS wrap_do_frame_async(void* bink, uint64_t a, uint64_t b, uint64_t c) {
    return intro_skipped(bink) ? 1 : g_real_do_frame_async(bink, a, b, c);
}

uint64_t MS wrap_pause(void* bink, uint64_t a, uint64_t b, uint64_t c) {
    return intro_skipped(bink) ? 1 : g_real_pause(bink, a, b, c);
}

// The title can set a volume before the first frame, so record the tracks. A skipped movie stays silent.
uint64_t MS wrap_set_volume(void* bink, uint64_t track, uint64_t volume, uint64_t c) {
    const bool skipped = intro_skipped(bink);
    if (!skipped) {
        std::lock_guard lk(g_intro_mu);
        if (g_intro_state == IntroState::FirstFrame && bink == g_intro_movie)
            g_intro_tracks.push_back(track);
    }
    return g_real_set_volume(bink, track, skipped ? 0 : volume, c);
}

int32_t MS wrap_do_frame(void* bink) {
    if (intro_skipped(bink))
        return 0;
    const int32_t r = g_real_do_frame(bink);
    video_events_on_decoded(bink, /*require_async_pending=*/false);
    intro_frame_decoded(bink);
    return r;
}

int32_t MS wrap_async_multi(void* bink, uint32_t* threads, int32_t thread_count) {
    if (intro_skipped(bink))
        return 1;
    const int32_t started = g_real_async_multi(bink, threads, thread_count);
    video_events_on_async_begin(bink, started != 0);
    return started;
}

int32_t MS wrap_async_wait(void* bink, int32_t us) {
    if (intro_skipped(bink))
        return 1;
    const int32_t done = g_real_async_wait(bink, us);
    if (done) {
        video_events_on_decoded(bink, /*require_async_pending=*/g_real_async_multi != nullptr);
        intro_frame_decoded(bink);
    }
    return done;
}

void MS wrap_next_frame(void* bink) {
    if (intro_skipped(bink))
        return;
    g_real_next_frame(bink);
    video_events_on_next_frame(bink);
}

void MS wrap_goto(void* bink, uint32_t frame, int32_t flags) {
    if (intro_skipped(bink))
        return;
    g_real_goto(bink, frame, flags);
    video_events_on_goto(bink);
}

void MS wrap_close(void* bink) {
    // BinkClose (Bink2Scarlett.dll +0x2400 -> sub_18000ab50) joins and stops all in-flight async decode worker
    // threads before returning; call it FIRST so no worker can access our cached CPU plane buffers while we free them.
    intro_closed(bink);
    g_real_close(bink);
    video_events_on_close(bink);
}

} // namespace

void video_events_set_sink(const VideoEventSink& sink) {
    std::lock_guard lk(g_mu);
    g_sink = sink;
}

void video_events_clear_sink() {
    std::unordered_map<void*, std::shared_ptr<Registered>> old;
    {
        std::lock_guard lk(g_mu);
        g_sink = {};
        old.swap(g_registered);
    }
    old.clear();
}

VideoFrameBuffers* video_events_on_register(void* bink, VideoFrameBuffers* game_fb) {
    RegisterTransition tr = begin_register(bink, game_fb);
    FrameBuffers* shadow = tr.new_reg ? &tr.new_reg->bink_fb : nullptr;
    finish_register(tr);
    return shadow;
}

void video_events_on_async_begin(void* bink, bool started) {
    if (!started)
        return;
    std::lock_guard lk(g_mu);
    if (const auto it = g_registered.find(bink); it != g_registered.end() && it->second)
        it->second->async_in_flight = true;
}

void video_events_on_decoded(void* bink, bool require_async_pending) {
    commit_active_frame_set(bink, require_async_pending ? CommitMode::AsyncWait : CommitMode::Always);
}

void video_events_on_next_frame(void* bink) {
    commit_active_frame_set(bink, CommitMode::NextFrameIfAdvanced);
}

void video_events_on_goto(void* bink) {
    commit_active_frame_set(bink, CommitMode::Always);
}

void video_events_on_close(void* bink) {
    const VideoEventSink sink = current_sink();
    std::shared_ptr<Registered> old_reg;
    {
        std::lock_guard lk(g_mu);
        if (const auto it = g_registered.find(bink); it != g_registered.end()) {
            old_reg = std::move(it->second);
            g_registered.erase(it);
        }
    }
    if (!old_reg)
        return;
    std::vector<std::pair<uint64_t, uint64_t>> planes;
    collect_registered_planes(*old_reg, planes);
    for (const auto& [va, bytes] : planes)
        emit_unregistered(sink, va, bytes);
}

const VideoFrameBuffers* video_events_shadow_record_for_test(void* bink) {
    std::lock_guard lk(g_mu);
    const auto it = g_registered.find(bink);
    return (it != g_registered.end() && it->second) ? &it->second->bink_fb : nullptr;
}

VideoCachedBufferStats video_events_stats_for_test() {
    VideoCachedBufferStats st{};
    std::lock_guard lk(g_mu);
    st.active_decoders = g_registered.size();
    for (const auto& [_, reg] : g_registered) {
        if (!reg)
            continue;
        for (int32_t f = 0; f < reg->total_frames && f < kMaxFrameSets; ++f) {
            for (int p = 0; p < kPlanesPerSet; ++p) {
                const PlaneBinding& pb = reg->sets[f][p];
                if (pb.cpu_buf && pb.bytes) {
                    ++st.active_planes;
                    st.active_bytes += pb.bytes;
                }
            }
        }
    }
    return st;
}

void install_video_events(host::PeLoader& loader, const host::PeImage& bink_dll, host::ImportRegistry& registry) {
    g_real_register = reinterpret_cast<FnRegister>(loader.find_export(bink_dll, "BinkRegisterFrameBuffers"));
    g_real_do_frame = reinterpret_cast<FnDoFrame>(loader.find_export(bink_dll, "BinkDoFrame"));
    g_real_async_multi = reinterpret_cast<FnAsyncMulti>(loader.find_export(bink_dll, "BinkDoFrameAsyncMulti"));
    g_real_async_wait = reinterpret_cast<FnAsyncWait>(loader.find_export(bink_dll, "BinkDoFrameAsyncWait"));
    g_real_next_frame = reinterpret_cast<FnNextFrame>(loader.find_export(bink_dll, "BinkNextFrame"));
    g_real_goto = reinterpret_cast<FnGoto>(loader.find_export(bink_dll, "BinkGoto"));
    g_real_close = reinterpret_cast<FnClose>(loader.find_export(bink_dll, "BinkClose"));
    if (!g_real_register || !g_real_do_frame || !g_real_async_wait || !g_real_goto || !g_real_close) {
        DIAG(video_hooks_unavailable, "register=%p do_frame=%p wait=%p goto=%p close=%p",
             reinterpret_cast<void*>(g_real_register), reinterpret_cast<void*>(g_real_do_frame),
             reinterpret_cast<void*>(g_real_async_wait), reinterpret_cast<void*>(g_real_goto),
             reinterpret_cast<void*>(g_real_close));
        return;
    }
    registry.bind("Bink2Scarlett.dll", "BinkRegisterFrameBuffers", reinterpret_cast<void*>(&wrap_register));
    registry.bind("Bink2Scarlett.dll", "BinkDoFrame", reinterpret_cast<void*>(&wrap_do_frame));
    if (g_real_async_multi)
        registry.bind("Bink2Scarlett.dll", "BinkDoFrameAsyncMulti", reinterpret_cast<void*>(&wrap_async_multi));
    registry.bind("Bink2Scarlett.dll", "BinkDoFrameAsyncWait", reinterpret_cast<void*>(&wrap_async_wait));
    if (g_real_next_frame)
        registry.bind("Bink2Scarlett.dll", "BinkNextFrame", reinterpret_cast<void*>(&wrap_next_frame));
    registry.bind("Bink2Scarlett.dll", "BinkGoto", reinterpret_cast<void*>(&wrap_goto));
    registry.bind("Bink2Scarlett.dll", "BinkClose", reinterpret_cast<void*>(&wrap_close));
}

void* video_events_register_scope_entry() noexcept {
    return reinterpret_cast<void*>(&video_events_bink_register_planes_entry);
}

bool video_events_on_register_scope_applied(const PatchSite& p, std::string&) {
    video_events_bink_reg_resume = p.resume;
    return true;
}

void* video_events_create_scope_entry() noexcept {
    return reinterpret_cast<void*>(&video_events_bink_create_planes_entry);
}

bool video_events_on_create_scope_applied(const PatchSite& p, std::string&) {
    video_events_bink_create_resume = p.resume;
    return true;
}

void* video_events_create_deferred_scope_entry() noexcept {
    return reinterpret_cast<void*>(&video_events_bink_create_deferred_entry);
}

bool video_events_on_create_deferred_scope_applied(const PatchSite& p, std::string&) {
    video_events_bink_create_deferred_resume = p.resume;
    return true;
}

void* video_events_create_streamed_scope_entry() noexcept {
    return reinterpret_cast<void*>(&video_events_bink_create_streamed_entry);
}

bool video_events_on_create_streamed_scope_applied(const PatchSite& p, std::string&) {
    video_events_bink_create_streamed_resume = p.resume;
    return true;
}

// vkx (tools/port_handler_sources.py): install_video_events one import at a time, for a host that binds the title's
// imports itself. Takes Bink2Scarlett.dll's export `name`; returns the wrapper to bind in its place, or nullptr (bind
// the export as is).
void* video_events_wrap_import(const char* name, void* real) noexcept {
    const std::string_view n = name ? name : "";
    if (!real)
        return nullptr;
    if (n == "BinkRegisterFrameBuffers")
        return g_real_register = reinterpret_cast<FnRegister>(real), reinterpret_cast<void*>(&wrap_register);
    if (n == "BinkDoFrame")
        return g_real_do_frame = reinterpret_cast<FnDoFrame>(real), reinterpret_cast<void*>(&wrap_do_frame);
    if (n == "BinkDoFrameAsyncMulti")
        return g_real_async_multi = reinterpret_cast<FnAsyncMulti>(real), reinterpret_cast<void*>(&wrap_async_multi);
    if (n == "BinkDoFrameAsyncWait")
        return g_real_async_wait = reinterpret_cast<FnAsyncWait>(real), reinterpret_cast<void*>(&wrap_async_wait);
    if (n == "BinkNextFrame")
        return g_real_next_frame = reinterpret_cast<FnNextFrame>(real), reinterpret_cast<void*>(&wrap_next_frame);
    if (n == "BinkGoto")
        return g_real_goto = reinterpret_cast<FnGoto>(real), reinterpret_cast<void*>(&wrap_goto);
    if (n == "BinkClose")
        return g_real_close = reinterpret_cast<FnClose>(real), reinterpret_cast<void*>(&wrap_close);
    if (!skip_intro_on())
        return nullptr;
    if (n == "BinkWait")
        return g_real_wait = reinterpret_cast<FnAny>(real), reinterpret_cast<void*>(&wrap_wait);
    if (n == "BinkShouldSkip")
        return g_real_should_skip = reinterpret_cast<FnAny>(real), reinterpret_cast<void*>(&wrap_should_skip);
    if (n == "BinkDoFrameAsync")
        return g_real_do_frame_async = reinterpret_cast<FnAny>(real), reinterpret_cast<void*>(&wrap_do_frame_async);
    if (n == "BinkPause")
        return g_real_pause = reinterpret_cast<FnAny>(real), reinterpret_cast<void*>(&wrap_pause);
    if (n == "BinkSetVolume")
        return g_real_set_volume = reinterpret_cast<FnAny>(real), reinterpret_cast<void*>(&wrap_set_volume);
    return nullptr;
}
// The exports install_video_events requires (it wraps nothing without them).
bool video_events_wrapped_complete() noexcept {
    return g_real_register && g_real_do_frame && g_real_async_wait && g_real_goto && g_real_close;
}

} // namespace host::app
