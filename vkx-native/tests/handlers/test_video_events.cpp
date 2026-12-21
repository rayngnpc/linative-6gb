// Regression & behavioral tests for Bink2Scarlett cached-CPU-buffer plane decoding & upload-on-commit
// (video_events, S23 validation, B02 shared sequence ordering, multi-frame-set rotation, BinkGoto seek, and teardown).

#include "test_support/check.h"

#include "game_events.h"
#include "gfx/memory/event_types.h"
#include "video_events.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using host::test::report;

struct UploadedPlane {
    uint64_t guest_va = 0;
    const uint8_t* src_ptr = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pitch = 0;
    uint64_t bytes = 0;
    uint32_t frame_set = 0;
    uint32_t plane_index = 0;
    std::vector<uint8_t> payload;
};

struct RecordedEvents {
    std::vector<std::pair<uint64_t, uint64_t>> registered;
    std::vector<UploadedPlane> uploads;
    std::vector<std::pair<uint64_t, uint64_t>> unregistered;
    // Optional game-record pointer checked inside on_plane_upload to verify `game_fb->frame_num` is NOT
    // published until AFTER all planes of the decoded frame set have finished uploading.
    const host::app::VideoFrameBuffers* observed_game_fb = nullptr;
    std::vector<uint32_t> game_frame_num_during_upload;
    // Optional plane index that fails upload (S12 test).
    int fail_plane_index = -1;
    struct Invalid {
        std::string reason;
        int32_t total_frames = 0;
        uint32_t frame_num = 0;
    };
    std::vector<Invalid> invalid;
};

host::app::VideoEventSink make_sink(RecordedEvents& rec) {
    host::app::VideoEventSink s{};
    s.ctx = &rec;
    s.on_plane_registered = [](void* ctx, uint64_t guest_va, uint64_t bytes) {
        static_cast<RecordedEvents*>(ctx)->registered.emplace_back(guest_va, bytes);
    };
    s.on_frame_upload = [](void* ctx, const host::app::VideoPlaneUpload* planes, size_t count) -> bool {
        auto* r = static_cast<RecordedEvents*>(ctx);
        for (size_t i = 0; i < count; ++i) {
            if (r->fail_plane_index >= 0 && static_cast<int>(planes[i].plane_index) == r->fail_plane_index)
                return false;
        }
        for (size_t i = 0; i < count; ++i) {
            const host::app::VideoPlaneUpload& plane = planes[i];
            if (r->observed_game_fb)
                r->game_frame_num_during_upload.push_back(r->observed_game_fb->frame_num);
            UploadedPlane u{};
            u.guest_va = plane.guest_va;
            u.src_ptr = plane.data;
            u.width = plane.width;
            u.height = plane.height;
            u.pitch = plane.pitch;
            u.bytes = plane.bytes;
            u.frame_set = plane.frame_set;
            u.plane_index = plane.plane_index;
            if (plane.data && plane.bytes) {
                u.payload.resize(static_cast<size_t>(plane.bytes));
                std::memcpy(u.payload.data(), plane.data, static_cast<size_t>(plane.bytes));
            }
            r->uploads.push_back(std::move(u));
        }
        return true;
    };
    s.on_plane_unregistered = [](void* ctx, uint64_t guest_va, uint64_t bytes) {
        static_cast<RecordedEvents*>(ctx)->unregistered.emplace_back(guest_va, bytes);
    };
    s.on_invalid_record = [](void* ctx, const char* reason, int32_t total_frames, uint32_t frame_num) {
        static_cast<RecordedEvents*>(ctx)->invalid.push_back({reason ? reason : "", total_frames, frame_num});
    };
    return s;
}

void fill_plane_pattern(uint8_t* buf, uint32_t pitch, uint32_t height, uint8_t seed) {
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < pitch; ++x)
            buf[uint64_t(y) * pitch + x] = static_cast<uint8_t>((seed + y * 13u + x * 5u) & 0xffu);
}

bool verify_plane_pattern(const std::vector<uint8_t>& buf, uint32_t pitch, uint32_t height, uint8_t seed) {
    if (buf.size() != uint64_t(pitch) * height)
        return false;
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < pitch; ++x)
            if (buf[uint64_t(y) * pitch + x] != static_cast<uint8_t>((seed + y * 13u + x * 5u) & 0xffu))
                return false;
    return true;
}

} // namespace

extern "C" __attribute__((ms_abi)) void host_ge_on_release_subpages(uint64_t cpu_va, uint64_t pages_4k,
                                                                    uint64_t caller_pc) noexcept;

int main() {
    using namespace host::app;

    // 1. Multi-frame-set cached CPU decode & ring rotation (fixes Hazard #1: Bink2Scarlett +0x17ffe/+0x8913
    //    decodes into next_slot = (frame_num + 1) % total_frames and advances frame_num at completion).
    //    Verifies:
    //    - Bink receives host-owned 64-byte-aligned cached CPU buffers (never raw GPU/guest VAs)
    //    - Full 3-slot rotation (0 -> 1 -> 2 -> 0) across all 5 planes (Y/Cr/Cb/A/HDR) uploads the exact slot
    //      Bink decoded into with exact bytes, pitch, width, height, and guest VA
    //    - `game_fb.frame_num` stays on the prior slot until AFTER all planes of the new slot finish uploading
    //    - Idle `BinkDoFrameAsyncWait` (require_async_pending=true when no async decode started) is a clean no-op
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        VideoFrameBuffers game_fb{};
        game_fb.total_frames = 3;
        game_fb.ya_width = 64;
        game_fb.ya_height = 16;
        game_fb.crcb_width = 32;
        game_fb.crcb_height = 8;
        game_fb.frame_num = 0;

        for (int f = 0; f < 3; ++f) {
            const uint64_t base = 0x10001000000ull + uint64_t(f) * 0x00100000ull;
            game_fb.frames[f][0] = {reinterpret_cast<uint8_t*>(base + 0x00000), 1, static_cast<uint32_t>(256 + f * 64)};
            game_fb.frames[f][1] = {reinterpret_cast<uint8_t*>(base + 0x20000), 1, static_cast<uint32_t>(128 + f * 32)};
            game_fb.frames[f][2] = {reinterpret_cast<uint8_t*>(base + 0x40000), 1, static_cast<uint32_t>(128 + f * 32)};
            game_fb.frames[f][3] = {reinterpret_cast<uint8_t*>(base + 0x60000), 1, static_cast<uint32_t>(256 + f * 64)};
            game_fb.frames[f][4] = {reinterpret_cast<uint8_t*>(base + 0x80000), 1, static_cast<uint32_t>(256 + f * 64)};
        }

        rec.observed_game_fb = &game_fb;
        void* bink = reinterpret_cast<void*>(0x12340000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &game_fb);

        bool shadow_ok = shadow != nullptr && shadow != &game_fb && shadow->total_frames == 3 &&
                         shadow->ya_width == 64 && shadow->ya_height == 16 && shadow->crcb_width == 32 &&
                         shadow->crcb_height == 8 && shadow->frame_num == 0;
        for (int f = 0; f < 3 && shadow_ok; ++f) {
            for (int p = 0; p < 5 && shadow_ok; ++p) {
                const uint8_t* cpu_ptr = shadow->frames[f][p].buffer;
                const uint8_t* guest_ptr = game_fb.frames[f][p].buffer;
                shadow_ok &=
                    (cpu_ptr != nullptr && cpu_ptr != guest_ptr && (reinterpret_cast<uintptr_t>(cpu_ptr) & 63u) == 0 &&
                     shadow->frames[f][p].pitch == game_fb.frames[f][p].pitch && shadow->frames[f][p].allocate == 1);
            }
        }

        // Simulate 3 consecutive async decodes rotating slots 0 -> 1 -> 2 -> 0 (exact Bink2Scarlett behavior).
        bool steps_ok = shadow_ok && rec.registered.size() == 15;
        uint32_t prev_game_slot = 0;
        for (int step = 0; step < 3 && steps_ok; ++step) {
            const uint32_t next_slot = (shadow->frame_num + 1u) % 3u;
            const uint8_t step_seed = static_cast<uint8_t>(0x21 + step * 0x33);

            rec.uploads.clear();
            rec.game_frame_num_during_upload.clear();

            // Async begin (no GPU pre-write slot lock).
            video_events_on_async_begin(bink, true);

            // Bink workers write into shadow->frames[next_slot][0..4] (cached CPU buffers) and advance
            // shadow->frame_num.
            for (int p = 0; p < 5; ++p) {
                const uint32_t h = (p == 1 || p == 2) ? game_fb.crcb_height : game_fb.ya_height;
                fill_plane_pattern(shadow->frames[next_slot][p].buffer, shadow->frames[next_slot][p].pitch, h,
                                   static_cast<uint8_t>(step_seed + p * 7u));
            }
            shadow->frame_num = next_slot;

            // Game still observes the previous completed slot until host commit finishes!
            steps_ok &= (game_fb.frame_num == prev_game_slot);

            // BinkDoFrameAsyncWait returns 1 -> host uploads ONLY `next_slot`, then publishes `game_fb.frame_num`.
            video_events_on_decoded(bink, /*require_async_pending=*/true);

            steps_ok &= (rec.uploads.size() == 5);
            steps_ok &= (rec.game_frame_num_during_upload.size() == 5);
            for (uint32_t observed : rec.game_frame_num_during_upload)
                steps_ok &= (observed == prev_game_slot);
            steps_ok &= (game_fb.frame_num == next_slot);

            for (int p = 0; p < 5 && steps_ok; ++p) {
                const UploadedPlane& u = rec.uploads[p];
                const uint32_t w = (p == 1 || p == 2) ? game_fb.crcb_width : game_fb.ya_width;
                const uint32_t h = (p == 1 || p == 2) ? game_fb.crcb_height : game_fb.ya_height;
                const uint32_t pitch = game_fb.frames[next_slot][p].pitch;
                steps_ok &= (u.guest_va == reinterpret_cast<uint64_t>(game_fb.frames[next_slot][p].buffer) &&
                             u.src_ptr == shadow->frames[next_slot][p].buffer && u.frame_set == next_slot &&
                             u.plane_index == static_cast<uint32_t>(p) && u.width == w && u.height == h &&
                             u.pitch == pitch && u.bytes == uint64_t(pitch) * h &&
                             verify_plane_pattern(u.payload, pitch, h, static_cast<uint8_t>(step_seed + p * 7u)));
            }

            // Redundant idle BinkDoFrameAsyncWait poll without a new BinkDoFrameAsyncMulti must NOT re-upload.
            rec.uploads.clear();
            video_events_on_decoded(bink, /*require_async_pending=*/true);
            steps_ok &= rec.uploads.empty();

            // BinkNextFrame without advancing frame_num must NOT re-upload.
            video_events_on_next_frame(bink);
            steps_ok &= rec.uploads.empty();

            prev_game_slot = next_slot;
        }

        video_events_on_close(bink);
        const bool end_ok = rec.unregistered == rec.registered && rec.invalid.empty();
        video_events_clear_sink();

        char d[192];
        std::snprintf(d, sizeof d, "shadow_ok=%d steps_ok=%d reg=%zu unreg=%zu invalid=%zu", int(shadow_ok),
                      int(steps_ok), rec.registered.size(), rec.unregistered.size(), rec.invalid.size());
        report("video_events_three_frame_cached_decode_and_advance", shadow_ok && steps_ok && end_ok, d);
    }

    // 2. Single-frame (total_frames == 1) movie: frame_num stays 0 across consecutive decodes, yet both async
    //    (BinkDoFrameAsyncMulti + Wait) and synchronous (BinkDoFrame) commits upload fresh slot-0 data every time.
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        VideoFrameBuffers game_fb{};
        game_fb.total_frames = 1;
        game_fb.ya_width = 32;
        game_fb.ya_height = 8;
        game_fb.crcb_width = 16;
        game_fb.crcb_height = 4;
        game_fb.frame_num = 0;
        game_fb.frames[0][0] = {reinterpret_cast<uint8_t*>(0x10001800000ull), 1, 256};
        game_fb.frames[0][1] = {reinterpret_cast<uint8_t*>(0x10001810000ull), 1, 128};
        game_fb.frames[0][2] = {reinterpret_cast<uint8_t*>(0x10001820000ull), 1, 128};

        void* bink = reinterpret_cast<void*>(0x18880000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &game_fb);
        bool ok = shadow != nullptr;

        if (ok) {
            // Decode 1 (async): frame_num stays 0.
            video_events_on_async_begin(bink, true);
            fill_plane_pattern(shadow->frames[0][0].buffer, 256, 8, 0x11);
            fill_plane_pattern(shadow->frames[0][1].buffer, 128, 4, 0x22);
            fill_plane_pattern(shadow->frames[0][2].buffer, 128, 4, 0x33);
            video_events_on_decoded(bink, /*require_async_pending=*/true);
            ok &= (rec.uploads.size() == 3 && verify_plane_pattern(rec.uploads[0].payload, 256, 8, 0x11));

            // Decode 2 (async again on slot 0): must still upload fresh bytes!
            rec.uploads.clear();
            video_events_on_async_begin(bink, true);
            fill_plane_pattern(shadow->frames[0][0].buffer, 256, 8, 0x44);
            video_events_on_decoded(bink, /*require_async_pending=*/true);
            ok &= (rec.uploads.size() == 3 && verify_plane_pattern(rec.uploads[0].payload, 256, 8, 0x44));

            // Decode 3 (sync BinkDoFrame on slot 0): must also upload fresh bytes!
            rec.uploads.clear();
            fill_plane_pattern(shadow->frames[0][0].buffer, 256, 8, 0x77);
            video_events_on_decoded(bink, /*require_async_pending=*/false);
            ok &= (rec.uploads.size() == 3 && verify_plane_pattern(rec.uploads[0].payload, 256, 8, 0x77));
        }
        video_events_on_close(bink);
        video_events_clear_sink();
        report("video_events_single_frame_decode_commits_slot0", ok);
    }

    // 3. BinkGoto seek (fixes Hazard #2: Bink2Scarlett +0x3e9b/+0x3f27 internally decodes multiple intermediate
    //    keyframe-to-target seek frames straight into registered planes without host decode-begin callbacks).
    //    Verifies intermediate decodes stay in cached CPU buffers, game_fb.frame_num stays unchanged during seek,
    //    and video_events_on_goto commits the exact final seek slot once and publishes game_fb.frame_num.
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        VideoFrameBuffers game_fb{};
        game_fb.total_frames = 3;
        game_fb.ya_width = 64;
        game_fb.ya_height = 8;
        game_fb.crcb_width = 32;
        game_fb.crcb_height = 4;
        game_fb.frame_num = 0;
        for (int f = 0; f < 3; ++f) {
            const uint64_t base = 0x10002000000ull + uint64_t(f) * 0x40000ull;
            game_fb.frames[f][0] = {reinterpret_cast<uint8_t*>(base + 0x0000), 1, 256};
            game_fb.frames[f][1] = {reinterpret_cast<uint8_t*>(base + 0x4000), 1, 128};
            game_fb.frames[f][2] = {reinterpret_cast<uint8_t*>(base + 0x6000), 1, 128};
        }

        rec.observed_game_fb = &game_fb;
        void* bink = reinterpret_cast<void*>(0x22220000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &game_fb);
        bool ok = shadow != nullptr;

        if (ok) {
            // Simulate BinkGoto internally decoding 2 intermediate frames: slot 0 -> slot 1 (keyframe), then
            // slot 1 -> slot 2 (intermediate before target), with zero host callbacks in between.
            fill_plane_pattern(shadow->frames[1][0].buffer, 256, 8, 0x51);
            fill_plane_pattern(shadow->frames[1][1].buffer, 128, 4, 0x52);
            fill_plane_pattern(shadow->frames[1][2].buffer, 128, 4, 0x53);
            shadow->frame_num = 1;

            fill_plane_pattern(shadow->frames[2][0].buffer, 256, 8, 0x91);
            fill_plane_pattern(shadow->frames[2][1].buffer, 128, 4, 0x92);
            fill_plane_pattern(shadow->frames[2][2].buffer, 128, 4, 0x93);
            shadow->frame_num = 2;

            // Neither intermediate decode touched the upload sink or published game_fb.frame_num early.
            ok &= rec.uploads.empty() && game_fb.frame_num == 0;

            // BinkGoto completes -> host commits slot 2 once and publishes game_fb.frame_num == 2.
            video_events_on_goto(bink);

            ok &= (rec.uploads.size() == 3 && game_fb.frame_num == 2 && rec.game_frame_num_during_upload.size() == 3 &&
                   rec.game_frame_num_during_upload[0] == 0 && rec.game_frame_num_during_upload[2] == 0);
            if (ok) {
                const uint64_t slot2_base = 0x10002080000ull;
                ok &= (rec.uploads[0].guest_va == slot2_base + 0x0000 && rec.uploads[0].frame_set == 2 &&
                       verify_plane_pattern(rec.uploads[0].payload, 256, 8, 0x91));
                ok &= (rec.uploads[1].guest_va == slot2_base + 0x4000 && rec.uploads[1].frame_set == 2 &&
                       verify_plane_pattern(rec.uploads[1].payload, 128, 4, 0x92));
                ok &= (rec.uploads[2].guest_va == slot2_base + 0x6000 && rec.uploads[2].frame_set == 2 &&
                       verify_plane_pattern(rec.uploads[2].payload, 128, 4, 0x93));
            }
        }

        video_events_on_close(bink);
        video_events_clear_sink();
        report("video_events_goto_seek_commits_decoded_planes", ok);
    }

    // 4. Re-registration and BinkClose teardown: frees cached CPU plane buffers cleanly with zero leaks and zero
    //    dangling references.
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        VideoFrameBuffers fb1{};
        fb1.total_frames = 2;
        fb1.ya_width = 64;
        fb1.ya_height = 16;
        fb1.crcb_width = 32;
        fb1.crcb_height = 8;
        for (int f = 0; f < 2; ++f) {
            const uint64_t base = 0x10003000000ull + uint64_t(f) * 0x20000ull;
            fb1.frames[f][0] = {reinterpret_cast<uint8_t*>(base + 0x0000), 1, 256};
            fb1.frames[f][1] = {reinterpret_cast<uint8_t*>(base + 0x4000), 1, 128};
            fb1.frames[f][2] = {reinterpret_cast<uint8_t*>(base + 0x6000), 1, 128};
        }

        void* bink = reinterpret_cast<void*>(0x33330000ull);
        VideoFrameBuffers* s1 = video_events_on_register(bink, &fb1);
        const VideoCachedBufferStats st1 = video_events_stats_for_test();
        const uint64_t want_bytes1 = 2ull * (256ull * 16 + 128ull * 8 + 128ull * 8);

        // Re-register the same decoder with 3 frame sets (simulating needs_plane_reregister == 1).
        VideoFrameBuffers fb2{};
        fb2.total_frames = 3;
        fb2.ya_width = 128;
        fb2.ya_height = 16;
        fb2.crcb_width = 64;
        fb2.crcb_height = 8;
        for (int f = 0; f < 3; ++f) {
            const uint64_t base = 0x10003400000ull + uint64_t(f) * 0x20000ull;
            fb2.frames[f][0] = {reinterpret_cast<uint8_t*>(base + 0x0000), 1, 256};
        }
        VideoFrameBuffers* s2 = video_events_on_register(bink, &fb2);
        const VideoCachedBufferStats st2 = video_events_stats_for_test();
        const uint64_t want_bytes2 = 3ull * (256ull * 16);

        // Close decoder -> frees all cached CPU buffers and drops shadow record.
        video_events_on_close(bink);
        const VideoCachedBufferStats st3 = video_events_stats_for_test();
        const VideoFrameBuffers* s_after = video_events_shadow_record_for_test(bink);

        // Post-close calls must be safe no-ops with zero uploads or crashes.
        rec.uploads.clear();
        video_events_on_async_begin(bink, true);
        video_events_on_decoded(bink);
        video_events_on_next_frame(bink);
        video_events_on_goto(bink);
        video_events_on_close(bink);

        const bool ok =
            (s1 != nullptr && st1.active_decoders == 1 && st1.active_planes == 6 && st1.active_bytes == want_bytes1) &&
            (s2 != nullptr && s2 != s1 && st2.active_decoders == 1 && st2.active_planes == 3 &&
             st2.active_bytes == want_bytes2 && rec.unregistered.size() == 9) &&
            (st3.active_decoders == 0 && st3.active_planes == 0 && st3.active_bytes == 0 && s_after == nullptr &&
             rec.uploads.empty() && rec.invalid.empty());

        video_events_clear_sink();
        char d[192];
        std::snprintf(d, sizeof d, "st1=(%zu,%zu,%llu) st2=(%zu,%zu,%llu) st3=(%zu,%zu,%llu) unreg=%zu",
                      st1.active_decoders, st1.active_planes, static_cast<unsigned long long>(st1.active_bytes),
                      st2.active_decoders, st2.active_planes, static_cast<unsigned long long>(st2.active_bytes),
                      st3.active_decoders, st3.active_planes, static_cast<unsigned long long>(st3.active_bytes),
                      rec.unregistered.size());
        report("video_events_reregister_and_close_teardown_frees_cached_buffers", ok, d);
    }

    // 5. S23: Out-of-range frame_num (frame_num >= total_frames) MUST be rejected and reported, never folded via modulo
    //    into an upload for another frame set, and must not corrupt game_fb.frame_num!
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        VideoFrameBuffers fb{};
        fb.total_frames = 3;
        fb.ya_width = 256;
        fb.ya_height = 64;
        fb.crcb_width = 128;
        fb.crcb_height = 32;
        fb.frame_num = 1;
        for (int f = 0; f < 3; ++f) {
            const uint64_t base = 0x10004000000ull + uint64_t(f) * 0x40000ull;
            fb.frames[f][0] = {reinterpret_cast<uint8_t*>(base), 1, 256};
        }

        void* bink = reinterpret_cast<void*>(0x23450000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &fb);
        if (shadow)
            shadow->frame_num = 3; // out of range for total_frames == 3 (modulo would wrongly upload set 0!)
        video_events_on_decoded(bink);
        video_events_on_close(bink);
        video_events_clear_sink();

        const bool ok = shadow != nullptr && rec.registered.size() == 3 && rec.uploads.empty() &&
                        rec.invalid.size() == 1 && rec.invalid[0].total_frames == 3 && rec.invalid[0].frame_num == 3 &&
                        fb.frame_num == 1 && rec.unregistered.size() == 3;
        char d[160];
        std::snprintf(d, sizeof d, "uploads=%zu invalid=%zu unreg=%zu game_frame_num=%u", rec.uploads.size(),
                      rec.invalid.size(), rec.unregistered.size(), fb.frame_num);
        report("video_events_rejects_out_of_range_frame_num_without_modulo", ok, d);
    }

    // 6. S23: Invalid total_frames > 3 on a nonempty record MUST be rejected and reported (never silently clamped),
    //    allocating zero cached buffers.
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        VideoFrameBuffers fb{};
        fb.total_frames = 4;
        fb.ya_width = 256;
        fb.ya_height = 64;
        fb.frames[0][0] = {reinterpret_cast<uint8_t*>(0x10005000000ull), 1, 256};

        void* bink = reinterpret_cast<void*>(0x34560000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &fb);
        const VideoCachedBufferStats st = video_events_stats_for_test();
        video_events_on_decoded(bink);
        video_events_on_close(bink);
        video_events_clear_sink();

        const bool ok = shadow == nullptr && st.active_decoders == 0 && st.active_planes == 0 && st.active_bytes == 0 &&
                        rec.registered.empty() && rec.uploads.empty() && rec.invalid.size() == 1 &&
                        rec.invalid[0].total_frames == 4;
        char d[160];
        std::snprintf(d, sizeof d, "reg=%zu uploads=%zu invalid=%zu active_bytes=%llu", rec.registered.size(),
                      rec.uploads.size(), rec.invalid.size(), static_cast<unsigned long long>(st.active_bytes));
        report("video_events_rejects_invalid_total_frames_on_nonempty_record", ok, d);
    }

    // 7. B02: Skew game_events retirement history through its real callback, then publish a short unaligned video row
    //    through video_events -> verify exact row delivery and strictly monotonic shared sequence ordering.
    {
        struct SharedSeqCheck {
            uint64_t last_retire_seq = 0;
            uint64_t video_seq = 0;
            uint64_t video_va = 0;
            uint64_t video_bytes = 0;
            uint8_t first_byte = 0;
        } state{};

        GameEventSink gs{};
        gs.ctx = &state;
        gs.retire_subpages = [](void* ctx, uint64_t, uint64_t, uint64_t seq) noexcept {
            static_cast<SharedSeqCheck*>(ctx)->last_retire_seq = seq;
        };
        game_events_set_sink(gs);

        VideoEventSink vs{};
        vs.ctx = &state;
        vs.on_frame_upload = [](void* ctx, const VideoPlaneUpload* planes, size_t count) -> bool {
            auto* st = static_cast<SharedSeqCheck*>(ctx);
            if (!planes || count == 0)
                return false;
            const VideoPlaneUpload& plane = planes[0];
            st->video_va = plane.guest_va;
            st->video_bytes = plane.bytes;
            st->first_byte = (plane.data && plane.bytes) ? plane.data[0] : 0;
            st->video_seq = host::gfx::memory::next_event_seq();
            return true;
        };
        video_events_set_sink(vs);

        // Drive 200 retirements through game_events's real C++ callback (skewing its history).
        const uint64_t subpage_va = 0x10006000000ull;
        for (int i = 0; i < 200; ++i)
            host_ge_on_release_subpages(subpage_va, 1, 0x140001234ull);

        // Now reuse the same subpage for a short unaligned 384-byte video plane via video_events.
        VideoFrameBuffers fb{};
        fb.total_frames = 1;
        fb.ya_width = 384;
        fb.ya_height = 1;
        fb.frame_num = 0;
        fb.frames[0][0] = {reinterpret_cast<uint8_t*>(subpage_va + 0x200), 1, 384};
        void* bink = reinterpret_cast<void*>(0x45670000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &fb);
        if (shadow && shadow->frames[0][0].buffer)
            shadow->frames[0][0].buffer[0] = 0xAB;
        video_events_on_decoded(bink);
        video_events_on_close(bink);

        video_events_clear_sink();
        game_events_clear_sink();

        const bool ok = state.last_retire_seq >= 200 && state.video_seq > state.last_retire_seq &&
                        state.video_va == subpage_va + 0x200 && state.video_bytes == 384 && state.first_byte == 0xAB;
        char d[160];
        std::snprintf(d, sizeof d, "retire_seq=%llu video_seq=%llu va=0x%llx bytes=%llu b0=0x%02x",
                      static_cast<unsigned long long>(state.last_retire_seq),
                      static_cast<unsigned long long>(state.video_seq), static_cast<unsigned long long>(state.video_va),
                      static_cast<unsigned long long>(state.video_bytes), unsigned(state.first_byte));
        report("video_events_after_skewed_game_events_retire_uses_shared_seq", ok, d);
    }

    // 8. S3 Option 1: Real guest Map backing buffers remain 100% untouched across register, decode, commit, seek, and
    //    close while uploads deliver exact host-cached CPU bytes + geometry (width/height/pitch).
    {
        RecordedEvents rec;
        video_events_set_sink(make_sink(rec));

        constexpr uint8_t kSentinel = 0xA5;
        std::vector<uint8_t> guest_y(512 * 16, kSentinel);
        std::vector<uint8_t> guest_cr(256 * 8, kSentinel);
        std::vector<uint8_t> guest_cb(256 * 8, kSentinel);

        VideoFrameBuffers fb{};
        fb.total_frames = 1;
        fb.ya_width = 320;
        fb.ya_height = 16;
        fb.crcb_width = 160;
        fb.crcb_height = 8;
        fb.frame_num = 0;
        fb.frames[0][0] = {guest_y.data(), 1, 512};
        fb.frames[0][1] = {guest_cr.data(), 1, 256};
        fb.frames[0][2] = {guest_cb.data(), 1, 256};

        void* bink = reinterpret_cast<void*>(0x56780000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &fb);
        bool ok = shadow != nullptr && shadow->frames[0][0].buffer != guest_y.data() &&
                  shadow->frames[0][1].buffer != guest_cr.data() && shadow->frames[0][2].buffer != guest_cb.data();
        if (ok) {
            fill_plane_pattern(shadow->frames[0][0].buffer, 512, 16, 0x31);
            fill_plane_pattern(shadow->frames[0][1].buffer, 256, 8, 0x52);
            fill_plane_pattern(shadow->frames[0][2].buffer, 256, 8, 0x73);
            video_events_on_decoded(bink);
            ok &= rec.uploads.size() == 3 && rec.uploads[0].width == 320 && rec.uploads[0].height == 16 &&
                  rec.uploads[0].pitch == 512 && verify_plane_pattern(rec.uploads[0].payload, 512, 16, 0x31) &&
                  rec.uploads[1].width == 160 && rec.uploads[1].height == 8 && rec.uploads[1].pitch == 256 &&
                  verify_plane_pattern(rec.uploads[1].payload, 256, 8, 0x52) && rec.uploads[2].width == 160 &&
                  rec.uploads[2].height == 8 && rec.uploads[2].pitch == 256 &&
                  verify_plane_pattern(rec.uploads[2].payload, 256, 8, 0x73);
        }
        video_events_on_close(bink);
        video_events_clear_sink();

        bool untouched = true;
        for (uint8_t b : guest_y)
            untouched &= (b == kSentinel);
        for (uint8_t b : guest_cr)
            untouched &= (b == kSentinel);
        for (uint8_t b : guest_cb)
            untouched &= (b == kSentinel);
        report("video_events_leaves_guest_map_backing_untouched", ok && untouched);
    }

    // 9. S12: if any plane upload fails, game_fb->frame_num must NOT advance until every required plane succeeds.
    {
        RecordedEvents rec{};
        rec.fail_plane_index = 1;
        video_events_set_sink(make_sink(rec));

        std::vector<uint8_t> g0(512 * 16, 0x11), g1(256 * 8, 0x22), g2(512 * 16, 0x33), g3(256 * 8, 0x44);
        VideoFrameBuffers fb{};
        fb.total_frames = 2;
        fb.ya_width = 320;
        fb.ya_height = 16;
        fb.crcb_width = 160;
        fb.crcb_height = 8;
        fb.frame_num = 0;
        fb.frames[0][0] = {g0.data(), 1, 512};
        fb.frames[0][1] = {g1.data(), 1, 256};
        fb.frames[1][0] = {g2.data(), 1, 512};
        fb.frames[1][1] = {g3.data(), 1, 256};

        void* bink = reinterpret_cast<void*>(0x67890000ull);
        VideoFrameBuffers* shadow = video_events_on_register(bink, &fb);
        bool ok = shadow != nullptr;
        if (ok) {
            shadow->frame_num = 1;
            video_events_on_decoded(bink);
            // Plane 1 failed -> atomic batch rejected (0 uploads recorded) and slot 1 NOT published to game_fb.
            ok &= (fb.frame_num == 0 && rec.uploads.empty());
            // Retry with upload succeeding -> now all 2 planes upload together and slot 1 publishes cleanly.
            rec.fail_plane_index = -1;
            video_events_on_decoded(bink);
            ok &= (fb.frame_num == 1 && rec.uploads.size() == 2);
        }
        video_events_on_close(bink);
        video_events_clear_sink();
        report("video_events_upload_failure_blocks_slot_publication", ok);
    }

    return host::test::failures() ? 1 : 0;
}
