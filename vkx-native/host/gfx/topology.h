#pragma once

// List topologies (list slot 20, IASetPrimitiveTopology) as the layer draws them. The console adds rect lists (0x11:
// three vertices name a rectangle, q22), which Vulkan lacks: they are drawn as a triangle list through the generated
// geometry stage the translator makes per vertex-output signature (the settled contract: one enlarged triangle
// v0, v0 + 2·e1, v0 + 2·e2 cut back to the rectangle by two clip distances). A pipeline of topology type 0x13 must be
// drawn with 0x11 and the reverse; anything else stops loudly at the draw.

#include <vulkan/vulkan.h>

#include <cstdint>

namespace host::gfx {

inline constexpr uint32_t kConsoleRectList = 0x11;     // list topology
inline constexpr uint32_t kConsoleRectListType = 0x13; // pipeline topology type

struct DrawTopology {
    bool ok = false;
    bool rect_list = false; // drawn through the rect-list geometry stage
    uint32_t type = 0;      // the pipeline topology type it needs (1 point, 2 line, 3 triangle, 4 patch, 0x13)
    VkPrimitiveTopology vk = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    uint32_t patch_control_points = 0;
};

constexpr DrawTopology draw_topology(uint32_t t) {
    switch (t) {
    case 1:
        return {true, false, 1, VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 0};
    case 2:
        return {true, false, 2, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, 0};
    case 3:
        return {true, false, 2, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, 0};
    case 4:
        return {true, false, 3, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
    case 5:
        return {true, false, 3, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, 0};
    case 10:
        return {true, false, 2, VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY, 0};
    case 11:
        return {true, false, 2, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, 0};
    case 12:
        return {true, false, 3, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, 0};
    case 13:
        return {true, false, 3, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY, 0};
    case kConsoleRectList:
        return {true, true, kConsoleRectListType, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
    default:
        if (t >= 33 && t <= 64) // D3D_PRIMITIVE_TOPOLOGY_n_CONTROL_POINT_PATCHLIST
            return {true, false, 4, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, t - 32};
        return {}; // 0 (undefined), and 6 and 0x13, which the game sends as 4 (q22), never reach a list
    }
}

} // namespace host::gfx
