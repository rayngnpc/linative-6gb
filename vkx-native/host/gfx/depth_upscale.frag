#version 460
// Direct single-pass fullscreen depth upscale for postfx:CS_DepthUpscale (shader 23219, hash 0x5d0974796c6d4a74).
// Reads live GPU CBV b7 = {uint dst_w, uint dst_h} via BDA, discards pixels outside [0, dst_w) x [0, dst_h),
// gathers the 2x2 depth footprint via Gather4 (CLAMP_TO_EDGE, NEAREST), and writes max(g.x, g.y, g.z, g.w) directly
// into the depth attachment via Z-ROP with unrestricted float depth and stencil preservation.
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_ARB_gpu_shader_int64 : require

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer DepthUpscaleCbv {
    uvec2 dims;
};

layout(push_constant, scalar) uniform Push {
    uint64_t cbv_va;
    uint image_index;
    uint sampler_index;
} pc;

layout(set = 0, binding = 0) uniform texture2D views[];
layout(set = 0, binding = 1) uniform sampler samps[];

void main() {
    const uvec2 dims = DepthUpscaleCbv(pc.cbv_va).dims;
    const uvec2 px = uvec2(gl_FragCoord.xy);
    if (px.x >= dims.x || px.y >= dims.y)
        discard;
    const vec2 uv = gl_FragCoord.xy * (1.0 / vec2(dims));
    const vec4 g =
        textureGather(sampler2D(views[nonuniformEXT(pc.image_index)], samps[nonuniformEXT(pc.sampler_index)]), uv, 0);
    gl_FragDepth = max(max(g.x, g.y), max(g.z, g.w));
}
