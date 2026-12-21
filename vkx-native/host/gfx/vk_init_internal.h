#pragma once

#include <cstdint>

namespace host::gfx {

class Image;
class VkDeviceContext;

Image* find_slot70_image_at_va(VkDeviceContext* ctx, uint64_t guest_va);
void on_slot70_map_tiles_replaced(VkDeviceContext* ctx, const std::pair<uint64_t, uint64_t>* runs, size_t run_count);

namespace vk_init_detail {

inline uint32_t depth_held_format(uint32_t dxgi, uint32_t flags) noexcept {
    if (!(flags & 2u))
        return dxgi;
    switch (dxgi) {
    case 53:       // R16_TYPELESS
        return 55; // D16_UNORM
    case 39:       // R32_TYPELESS
        return 40; // D32_FLOAT
    default:
        return dxgi;
    }
}
} // namespace vk_init_detail

} // namespace host::gfx
