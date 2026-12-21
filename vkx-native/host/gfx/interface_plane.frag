#version 460
// The interface plane over a picture (interface_plane_draw.cpp). The plane holds sRGB values with its colours
// weighted by its alpha (blending the interface into a cleared target leaves that); it is blended one, one minus
// alpha. Shrunk (3840x2160 into a 1440-line picture is 1.5 texels a pixel), four bilinear taps a quarter of a pixel
// from its centre average the texels the pixel covers. For an HDR10 or linear target the colours are taken out of
// their alpha, turned into what the target holds as perf_hud.frag turns the performance HUD's, and weighted again.
layout(set = 0, binding = 0) uniform sampler2D plane;
layout(push_constant) uniform Push {
    vec4 area;
    vec4 uv;
    vec2 tap;
    uint encoding; // PerfHudEncoding: 0 sRGB values as they are, 1 BT.2020 PQ (HDR10), 2 linear
    float white;   // what 1.0 becomes: paper white over 10,000 nits for PQ, a linear scale otherwise
    uint generating;
} pc;
layout(location = 0) in vec2 in_uv;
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
    vec4 c;
    if (pc.tap == vec2(0.0))
        c = texture(plane, in_uv);
    else
        c = 0.25 * (texture(plane, in_uv - pc.tap) + texture(plane, in_uv + vec2(pc.tap.x, -pc.tap.y)) +
                    texture(plane, in_uv + vec2(-pc.tap.x, pc.tap.y)) + texture(plane, in_uv + pc.tap));
    // Hide residual RGB in the last RGBA8 step of a HUD fade. Menus without
    // motion data still support additive artwork at zero coverage.
    if (pc.generating != 0u && c.a < 1.5 / 255.0) {
        out_colour = vec4(0.0);
        return;
    }
    if (pc.encoding != 0u) {
        if (c == vec4(0.0)) {
            out_colour = c;
            return;
        }
        float weight = c.a > 0.0 ? c.a : 1.0;
        vec3 s = srgb_to_linear(clamp(c.rgb / weight, 0.0, 1.0));
        if (pc.encoding == 1u) {
            // BT.709 primaries to BT.2020 (columns: where a 709 red, green and blue land).
            const mat3 to_2020 = mat3(0.6274040, 0.0690970, 0.0163916, 0.3292820, 0.9195400, 0.0880132, 0.0433136,
                                      0.0113612, 0.8955950);
            s = pq(to_2020 * s * pc.white);
        } else {
            s *= pc.white;
        }
        c.rgb = s * weight;
    }
    out_colour = c;
}
