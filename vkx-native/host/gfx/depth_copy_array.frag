#version 460
// Direct single-pass layered Z-ROP depth copy for shadowSmartBlit:CS_DepthCopy (shader 23554, hash 0xe111bb0e6b75de59).
// Matches RDNA2 Gather4LZ_2DArray (CLAMP_TO_EDGE, NEAREST) at even 2x2 block base ((px & ~1) + 0.5) * b5.xy and
// selects the exact gather component (.w/.z/.x/.y) for each (px & 1, py & 1) quadrant, writing gl_FragDepth through
// Z-ROP with unrestricted float depth and stencil preservation.
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_ARB_gpu_shader_int64 : require

layout(push_constant, scalar) uniform Push {
    uint64_t cbv_va;
    uint image_index;
    uint sampler_index;
    uint dst_layer_count;
} pc;

layout(set = 0, binding = 0) uniform texture2DArray views[];
layout(set = 0, binding = 1) uniform sampler samps[];

layout(location = 0) flat in vec2 in_inv;
layout(location = 1) flat in float in_src_layer;

void main() {
    const uvec2 px = uvec2(gl_FragCoord.xy);
    const uvec2 base = px & ~1u;
    const vec2 uv = in_inv * (vec2(base) + 0.5);
    const vec4 g = textureGather(
        sampler2DArray(views[nonuniformEXT(pc.image_index)], samps[nonuniformEXT(pc.sampler_index)]),
        vec3(uv, in_src_layer), 0);
    gl_FragDepth = ((px.y & 1u) == 0u) ? (((px.x & 1u) == 0u) ? g.w : g.z)
                                       : (((px.x & 1u) == 0u) ? g.x : g.y);
}
