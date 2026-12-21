#version 460
// Host-owned fullscreen Z-ROP depth copy & checkerboard min/max downsample shaders for im:CS_DepthCopy*
// (shaders 26690..26693). Reads live GPU CBV b27 = {float inv_w, float inv_h} via BDA and samples t260 with
// Gather4 (CLAMP_TO_EDGE, NEAREST), writing gl_FragDepth through Z-ROP with unrestricted float depth and
// stencil preservation (zero storage_twin traffic).
//
// MODE 0 (u51, 26690..26693): 2x2 Gather4 copy, selecting .w/.z/.x/.y by (px & 1, py & 1).
// MODE 1 (u53, 26691..26693): 2x2 checkerboard min/max downsample (((x ^ y) & 1) == 0 ? min4 : max4).
// MODE 2 (u54, 26692):        4x4 double checkerboard downsample over 2x2 M1 tiles.
// MODE 3 (u54, 26693):        2x4 half-width double checkerboard downsample with lx==15 workgroup right-edge clamp.
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_ARB_gpu_shader_int64 : require

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ImDepthCopyCbv {
    vec2 inv;
};

layout(push_constant, scalar) uniform Push {
    uint64_t cbv_va;
    uint image_index;
    uint sampler_index;
} pc;

layout(set = 0, binding = 0) uniform texture2D views[];
layout(set = 0, binding = 1) uniform sampler samps[];

vec4 gather_block(uvec2 h, vec2 inv) {
    const vec2 uv = inv * (vec2(h << 1u) + 0.5);
    return textureGather(sampler2D(views[nonuniformEXT(pc.image_index)], samps[nonuniformEXT(pc.sampler_index)]), uv,
                         0);
}

float reduce_m1(uvec2 h, vec2 inv) {
    const vec4 g = gather_block(h, inv);
    return (((h.x ^ h.y) & 1u) == 0u) ? min(min(g.x, g.y), min(g.z, g.w)) : max(max(g.x, g.y), max(g.z, g.w));
}

void main() {
    const vec2 inv = ImDepthCopyCbv(pc.cbv_va).inv;
    const uvec2 px = uvec2(gl_FragCoord.xy);
#if MODE == 0
    const vec4 g = gather_block(px >> 1u, inv);
    gl_FragDepth = ((px.y & 1u) == 0u) ? (((px.x & 1u) == 0u) ? g.w : g.z)
                                       : (((px.x & 1u) == 0u) ? g.x : g.y);
#elif MODE == 1
    gl_FragDepth = reduce_m1(px, inv);
#elif MODE == 2
    const uvec2 h00 = px << 1u;
    const float m00 = reduce_m1(h00, inv);
    const float m10 = reduce_m1(h00 + uvec2(1u, 0u), inv);
    const float m01 = reduce_m1(h00 + uvec2(0u, 1u), inv);
    const float m11 = reduce_m1(h00 + uvec2(1u, 1u), inv);
    gl_FragDepth = (((px.x ^ px.y) & 1u) == 0u) ? min(min(m00, m10), min(m01, m11))
                                                : max(max(m00, m10), max(m01, m11));
#elif MODE == 3
    const uint hx = px.x;
    const uint hy = px.y << 1u;
    const float m00 = reduce_m1(uvec2(hx, hy), inv);
    const float m01 = reduce_m1(uvec2(hx, hy + 1u), inv);
    float r;
    if ((hx & 15u) != 15u) {
        const float m10 = reduce_m1(uvec2(hx + 1u, hy), inv);
        const float m11 = reduce_m1(uvec2(hx + 1u, hy + 1u), inv);
        r = (((px.x ^ px.y) & 1u) == 0u) ? min(min(m00, m10), min(m01, m11))
                                         : max(max(m00, m10), max(m01, m11));
    } else {
        r = (((px.x ^ px.y) & 1u) == 0u) ? min(m00, m01) : max(m00, m01);
    }
    gl_FragDepth = r;
#else
#error "Unsupported MODE for im_depth_downsample.frag"
#endif
}
