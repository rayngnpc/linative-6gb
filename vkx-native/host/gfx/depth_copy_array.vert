#version 460
// Fullscreen layered triangle for shadowSmartBlit:CS_DepthCopy (shader 23554, hash 0xe111bb0e6b75de59).
// Reads live GPU CBV b5 = {float inv_w, float inv_h, uint src_base, uint dst_base} via BDA, routes each instance
// (gl_InstanceIndex in 0..gz-1) to gl_Layer = dst_base + gl_InstanceIndex, and clips out-of-range destination layers
// (matching RDNA2 OOB image_store drop while guaranteeing gl_Layer stays within VkRenderingInfo::layerCount).
#extension GL_ARB_shader_viewport_layer_array : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_ARB_gpu_shader_int64 : require

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer DepthCopyArrayCbv {
    float inv_w;
    float inv_h;
    uint src_base;
    uint dst_base;
};

layout(push_constant, scalar) uniform Push {
    uint64_t cbv_va;
    uint image_index;
    uint sampler_index;
    uint dst_layer_count;
} pc;

layout(location = 0) flat out vec2 out_inv;
layout(location = 1) flat out float out_src_layer;

void main() {
    DepthCopyArrayCbv cbv = DepthCopyArrayCbv(pc.cbv_va);
    const uint dst_layer = uint(gl_InstanceIndex) + cbv.dst_base;
    if (dst_layer >= pc.dst_layer_count) {
        gl_Layer = 0;
        out_inv = vec2(0.0);
        out_src_layer = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    gl_Layer = int(dst_layer);
    out_inv = vec2(cbv.inv_w, cbv.inv_h);
    out_src_layer = float(uint(gl_InstanceIndex) + cbv.src_base);
    gl_Position = vec4(vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0, 0.0, 1.0);
}
