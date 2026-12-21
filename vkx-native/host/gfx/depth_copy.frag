#version 460
// Direct single-pass depth-plane copy between D32_SFLOAT_S8_UINT and D32_SFLOAT (vk_translate_ops.cpp,
// copy_depth_through_buffer). Vulkan forbids vkCmdCopyImage2 / vkCmdBlitImage2 between two distinct depth formats,
// and copying through even a DEVICE_LOCAL linear buffer costs ~228 us at 2560x1440 on RTX 5080 (vs ~25 us here,
// keeping Z-compression intact and touching 0 bytes of scratch VRAM or PCIe).
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_nonuniform_qualifier : require
layout(push_constant) uniform Push {
    uint index;
    int dx;
    int dy;
} pc;
#ifdef MSAA
layout(set = 0, binding = 0) uniform texture2DMS views[];
void main() {
    gl_FragDepth =
        texelFetch(views[nonuniformEXT(pc.index)], ivec2(gl_FragCoord.xy) + ivec2(pc.dx, pc.dy), gl_SampleID).r;
}
#else
layout(set = 0, binding = 0) uniform texture2D views[];
void main() {
    gl_FragDepth = texelFetch(views[nonuniformEXT(pc.index)], ivec2(gl_FragCoord.xy) + ivec2(pc.dx, pc.dy), 0).r;
}
#endif
