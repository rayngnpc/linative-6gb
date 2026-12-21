#version 460
// The performance HUD's rectangles (perf_hud_draw.cpp): a glyph's coverage copied texel for pixel from the atlas, or
// a filled rectangle, in the HUD's sRGB colour turned into what the target holds.
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D atlas;
layout(set = 0, binding = 1) uniform texture2D picture; // the host's (vkx_set_host_picture): sRGB, straight alpha
layout(push_constant) uniform Push {
    vec2 to_clip;
    uint encoding; // PerfHudEncoding: 0 sRGB values as they are, 1 BT.2020 PQ (HDR10), 2 linear
    float white;   // what 1.0 becomes: paper white over 10,000 nits for PQ, a linear scale otherwise
} pc;
layout(location = 0) in vec2 in_pixel;
layout(location = 1) flat in ivec2 in_texel;
layout(location = 2) flat in vec4 in_colour;
layout(location = 3) flat in vec2 in_size;
layout(location = 0) out vec4 out_colour;

vec3 srgb_to_linear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
// SMPTE ST 2084: luminance over 10,000 nits to its code value.
vec3 pq(vec3 y) {
    const float m1 = 2610.0 / 16384.0, m2 = 2523.0 / 4096.0 * 128.0;
    const float c1 = 3424.0 / 4096.0, c2 = 2413.0 / 4096.0 * 32.0, c3 = 2392.0 / 4096.0 * 32.0;
    const vec3 p = pow(clamp(y, 0.0, 1.0), vec3(m1));
    return pow((c1 + c2 * p) / (1.0 + c3 * p), vec3(m2));
}
void main() {
    float cover;
    vec3 c = in_colour.rgb;
    if (in_texel.x == -2) {
        // The picture's texel under this pixel, scaled to the rectangle without filtering.
        const ivec2 size = textureSize(picture, 0);
        const ivec2 at = clamp(ivec2(in_pixel / in_size * vec2(size)), ivec2(0), size - 1);
        const vec4 p = texelFetch(picture, at, 0);
        c = p.rgb;
        cover = p.a;
    } else {
        cover = in_texel.x < 0 ? 1.0 : texelFetch(atlas, in_texel + ivec2(in_pixel), 0).r;
    }
    if (pc.encoding == 1u) {
        // BT.709 primaries to BT.2020 (columns: where a 709 red, green and blue land).
        const mat3 to_2020 = mat3(0.6274040, 0.0690970, 0.0163916, 0.3292820, 0.9195400, 0.0880132, 0.0433136,
                                  0.0113612, 0.8955950);
        c = pq(to_2020 * srgb_to_linear(c) * pc.white);
    } else if (pc.encoding == 2u) {
        c = srgb_to_linear(c) * pc.white;
    }
    out_colour = vec4(c, in_colour.a * cover);
}
