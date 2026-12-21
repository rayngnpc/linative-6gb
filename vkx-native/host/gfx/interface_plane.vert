#version 460
// The interface plane over a picture (interface_plane_draw.cpp): one quad, a strip of four vertices, over the area
// the plane goes to, carrying the plane's source rectangle.
layout(push_constant) uniform Push {
    vec4 area;     // where it goes, in clip space: x0, y0, x1, y1
    vec4 uv;       // the plane's source rectangle: u0, v0, u1, v1
    vec2 tap;      // a quarter of a target pixel in the plane's uv, when it is shrunk; else 0
    uint encoding; // PerfHudEncoding
    float white;
    uint generating;
} pc;
layout(location = 0) out vec2 out_uv;
void main() {
    const vec2 t = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    out_uv = mix(pc.uv.xy, pc.uv.zw, t);
    gl_Position = vec4(mix(pc.area.xy, pc.area.zw, t), 0.0, 1.0);
}
