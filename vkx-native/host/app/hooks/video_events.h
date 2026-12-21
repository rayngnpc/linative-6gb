#pragma once

#include <cstddef>
#include <cstdint>

#include "patch_site.h"

namespace host {
class ImportRegistry;
struct PeImage;
class PeLoader;
} // namespace host

namespace host::app {

// The decoder's frame-buffer record as the game fills it (Bink_RegisterTexturePlanes, 0x14442f760: the
// record is the game object's +0x58; plane pointers at +0x70 + frame * 0x50 + plane * 0x10, their pitches 0xc
// after, five planes a frame set; up to 3 frame sets 0x70..0x160 = 0xf0 bytes, matching
// Bink2Scarlett.dll!BinkGetFrameBuffersInfo+0x9c..a8 which returns total_frames in {1, 2, 3}).
struct VideoPlane {
    uint8_t* buffer = nullptr;
    int32_t allocate = 0;
    uint32_t pitch = 0;
};
struct VideoFrameBuffers {
    int32_t total_frames = 0;
    uint32_t ya_width = 0, ya_height = 0, crcb_width = 0, crcb_height = 0;
    uint32_t frame_num = 0;
    VideoPlane frames[3][5]{}; // luma, two chroma, alpha, HDR (triple-buffered when total_frames == 3)
};
static_assert(sizeof(VideoPlane) == 0x10);
static_assert(offsetof(VideoFrameBuffers, frame_num) == 0x14);
static_assert(offsetof(VideoFrameBuffers, frames) == 0x18);
static_assert(sizeof(VideoFrameBuffers) == 0x108);

// One decoded Bink plane committed from its host-owned cached CPU buffer into the owning GPU texture.
struct VideoPlaneUpload {
    uint64_t guest_va = 0;         // game's plane texture backing VA (from Bink_RegisterTexturePlanes)
    const uint8_t* data = nullptr; // host-owned 64-byte-aligned cached CPU plane buffer
    uint32_t width = 0;            // pixel width (ya_width for Y/A/HDR, crcb_width for Cr/Cb)
    uint32_t height = 0;           // pixel height (ya_height for Y/A/HDR, crcb_height for Cr/Cb)
    uint32_t pitch = 0;            // row pitch in bytes
    uint64_t bytes = 0;            // uint64_t(pitch) * height
    uint32_t frame_set = 0;        // validated ring slot [0..total_frames-1] that Bink decoded into
    uint32_t plane_index = 0;      // 0=Y, 1=Cr, 2=Cb, 3=A, 4=HDR
};

// Optional downstream upload sink for Bink plane lifecycle (defaults to host::gfx Bink plane upload in
// d3d12_xs_resources.cpp).
struct VideoEventSink {
    void* ctx = nullptr;
    void (*on_plane_registered)(void* ctx, uint64_t guest_va, uint64_t bytes) = nullptr;
    // Atomic multi-plane frame upload: must stage and enqueue all `count` planes together or none (S12).
    bool (*on_frame_upload)(void* ctx, const VideoPlaneUpload* planes, size_t count) = nullptr;
    void (*on_plane_unregistered)(void* ctx, uint64_t guest_va, uint64_t bytes) = nullptr;
    void (*on_invalid_record)(void* ctx, const char* reason, int32_t total_frames, uint32_t frame_num) = nullptr;
};

struct VideoCachedBufferStats {
    size_t active_decoders = 0;
    size_t active_planes = 0;
    uint64_t active_bytes = 0;
};

void video_events_set_sink(const VideoEventSink& sink);
void video_events_clear_sink();

// Adapter entry points invoked by the Bink2Scarlett export wrappers and unit tests.
//
// `video_events_on_register` allocates host-owned cached CPU buffers for every populated plane in `game_fb` and
// returns the host-owned shadow VideoFrameBuffers* to hand to BinkRegisterFrameBuffers (or nullptr on an empty or
// invalid record). Bink decodes exclusively into those cached CPU buffers (never touching GPU/texture backing
// pointers), and each commit point uploads the completed frame set once before publishing `game_fb->frame_num`.
VideoFrameBuffers* video_events_on_register(void* bink, VideoFrameBuffers* game_fb);
void video_events_on_async_begin(void* bink, bool started);
void video_events_on_decoded(void* bink, bool require_async_pending = false);
void video_events_on_next_frame(void* bink);
void video_events_on_goto(void* bink);
void video_events_on_close(void* bink);

// Test inspection helpers (live shadow record for `bink` and cached buffer allocation accounting).
const VideoFrameBuffers* video_events_shadow_record_for_test(void* bink);
VideoCachedBufferStats video_events_stats_for_test();

// The title's video decoder (Bink2Scarlett.dll) normally retains raw Map pointers to Y/Cr/Cb/A/HDR textures after
// an immediate Unmap (Bink_RegisterTexturePlanes 0x14442f760) and decodes directly into them from CPU threads.
// Standing on the decoder's exports, the host instead gives Bink host-owned cached CPU plane buffers and uploads
// the completed frame set cleanly once at frame commit (BinkDoFrame / BinkDoFrameAsyncWait / BinkNextFrame /
// BinkGoto), freeing the cached buffers after BinkClose stops worker threads.
void install_video_events(host::PeLoader& loader, const host::PeImage& bink_dll, host::ImportRegistry& registry);

// Patch callbacks for graphics.bink-register-scope (0x14442f760 Bink_RegisterTexturePlanes) and the three Bink
// plane texture constructors: graphics.bink-create-scope (0x141bc2de0 Bink_CreatePlaneTextures),
// graphics.bink-create-deferred-scope (0x143a16b40 Bink_FinalizeDeferredPlaneTextures), and
// graphics.bink-create-streamed-scope (0x141850650 Bink_ResolveStreamedPlaneTextures).
void* video_events_register_scope_entry() noexcept;
bool video_events_on_register_scope_applied(const PatchSite& p, std::string& err);
void* video_events_create_scope_entry() noexcept;
bool video_events_on_create_scope_applied(const PatchSite& p, std::string& err);
void* video_events_create_deferred_scope_entry() noexcept;
bool video_events_on_create_deferred_scope_applied(const PatchSite& p, std::string& err);
void* video_events_create_streamed_scope_entry() noexcept;
bool video_events_on_create_streamed_scope_applied(const PatchSite& p, std::string& err);

// vkx: install_video_events per import (video_events.cpp).
void* video_events_wrap_import(const char* name, void* real) noexcept;
bool video_events_wrapped_complete() noexcept;

} // namespace host::app
