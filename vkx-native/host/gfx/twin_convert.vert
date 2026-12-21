#version 460
// One triangle over the whole target (storage_twin.cpp: the converting pass between a depth plane and its twin).
void main() {
    gl_Position = vec4(vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0, 0.0, 1.0);
}
