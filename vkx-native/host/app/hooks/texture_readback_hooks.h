#pragma once

// Host hooks for RAGE `gfxTextureReadback` raw-backing GPU->cached-host readbacks
// (native/host/gfx/textures/texture_readback.h):
//   - graphics.texture-readback-copy    (gfxTextureReadback_Copy 0x140979650): when rb->cpu_buffer == NULL
//                                       (PedShot, Savegame, HDR, StudioShot, non-streamed CreateAndWait),
//                                       schedules a Vulkan image->cached-host transfer on the context's command list
//                                       and redirects rb->sample_data (+0x18) to the host-owned cached buffer.
//   - graphics.texture-readback-detile  (gfxTextureReadback_DetileInto 0x140979d80): waits for readback visibility
//                                       before grcLinearImageCopy_CopyPixels / transfer detiling reads sample_data.
//   - graphics.texture-readback-jpeg    (sub_14249c220 0x14249c220): waits before Savegame/HDR JPEG pixel reads.
//   - graphics.texture-readback-png     (grcImage_WritePng 0x14249ab60): waits before StudioShot PNG pixel reads.
//   - graphics.texture-readback-destroy (~gfxTextureReadback 0x1418ef6d0): releases the host-owned buffer entry.

#include "patch_site.h"

#include <cstdint>
#include <string>

namespace host::app {

void* texture_readback_copy_entry() noexcept;
void* texture_readback_detile_entry() noexcept;
void* texture_readback_jpeg_entry() noexcept;
void* texture_readback_png_entry() noexcept;
void* texture_readback_destroy_entry() noexcept;

bool texture_readback_on_copy_applied(const PatchSite& p, std::string& err);
bool texture_readback_on_detile_applied(const PatchSite& p, std::string& err);
bool texture_readback_on_jpeg_applied(const PatchSite& p, std::string& err);
bool texture_readback_on_png_applied(const PatchSite& p, std::string& err);
bool texture_readback_on_destroy_applied(const PatchSite& p, std::string& err);

struct TextureReadbackHooksTestBindings {
    uint64_t copy_stock_resume = 0;
    uint64_t cmd_ctx_begin_fn = 0;
    uint64_t detile_resume = 0;
    uint64_t jpeg_resume = 0;
    uint64_t png_resume = 0;
    uint64_t destroy_resume = 0;
    uint64_t destroy_vtable = 0;
    void* (*record_fn)(void* com_list, uint64_t guest_readback, void* com_resource, uint64_t src_va, uint64_t byte_size,
                       uint32_t mip, uint64_t caller) = nullptr;
    bool (*wait_fn)(uint64_t guest_readback) = nullptr;
    void (*release_fn)(uint64_t guest_readback) = nullptr;
};

void texture_readback_hooks_bind_for_test(const TextureReadbackHooksTestBindings& b) noexcept;

} // namespace host::app
