#version 460
// The host's interface (ui_draw.cpp): Dear ImGui's vertices in the output's pixels.
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec4 in_colour; // sRGB, straight alpha
layout(push_constant) uniform Push {
    vec2 to_clip; // 2 / the target's size
    uint encoding;
    float white;
} pc;
layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec4 out_colour;
void main() {
    out_uv = in_uv;
    out_colour = in_colour;
    gl_Position = vec4(in_pos * pc.to_clip - 1.0, 0.0, 1.0);
}
