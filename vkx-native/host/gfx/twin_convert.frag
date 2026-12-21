#version 460
// One-way converting pass from the 16-bit colour twin (R16_UNORM read as R16_UINT) into the depth plane of a
// D16_UNORM_S8_UINT tiled-lighting target held in a stand-in depth format (D24_UNORM_S8_UINT, storage_twin.cpp).
// The source view is the resource heap's at the index pushed at byte 0.
//
// Each 16-bit integer step is multiplied by the float nearest 1/65535 (0x37800080) rather than read as a normalised
// float: on the console the plane has 16 bits, so a draw with the depth test EQUAL matches a stored step whatever
// float in that step's range it computes. A 24-bit plane matches one float only, and the title's tiled lighting draws
// each class at depth = class * 0x37800080 (vs_classfied_fullScreen_*, corpus 227 and 240: v_mul_legacy_f32 with that
// constant). The normalised float differs from the product for 512 of the 65,536 steps and lands in another 24-bit
// step for 127 of them (385 the first).
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_nonuniform_qualifier : require
layout(push_constant) uniform Push {
    uint index;
} pc;
layout(set = 0, binding = 0) uniform utexture2D steps[];
void main() {
    precise float depth =
        float(texelFetch(steps[nonuniformEXT(pc.index)], ivec2(gl_FragCoord.xy), 0).r) * uintBitsToFloat(0x37800080u);
    gl_FragDepth = depth;
}
