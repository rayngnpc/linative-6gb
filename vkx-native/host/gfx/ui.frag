#version 460
// The host's interface (ui_draw.cpp): the vertex colour times the texture's, in sRGB, turned into what the target
// holds (as perf_hud.frag does).
layout(set = 0, binding = 0) uniform sampler2D tex; // RGBA8, sRGB, straight alpha
layout(push_constant) uniform Push {
    vec2 to_clip;
    uint encoding; // PerfHudEncoding: 0 sRGB values as they are, 1 BT.2020 PQ (HDR10), 2 linear
    float white;
} pc;
layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec4 in_colour;
layout(location = 0) out vec4 out_colour;

vec3 srgb_to_linear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
vec3 pq(vec3 y) {
    const float m1 = 2610.0 / 16384.0, m2 = 2523.0 / 4096.0 * 128.0;
    const float c1 = 3424.0 / 4096.0, c2 = 2413.0 / 4096.0 * 32.0, c3 = 2392.0 / 4096.0 * 32.0;
    const vec3 p = pow(clamp(y, 0.0, 1.0), vec3(m1));
    return pow((c1 + c2 * p) / (1.0 + c3 * p), vec3(m2));
}
void main() {
    const vec4 t = texture(tex, in_uv);
    vec3 c = in_colour.rgb * t.rgb;
    if (pc.encoding == 1u) {
        const mat3 to_2020 = mat3(0.6274040, 0.0690970, 0.0163916, 0.3292820, 0.9195400, 0.0880132, 0.0433136,
                                  0.0113612, 0.8955950);
        c = pq(to_2020 * srgb_to_linear(c) * pc.white);
    } else if (pc.encoding == 2u) {
        c = srgb_to_linear(c) * pc.white;
    }
    out_colour = vec4(c, in_colour.a * t.a);
}
