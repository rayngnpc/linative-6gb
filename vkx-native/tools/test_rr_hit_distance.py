"""Compare the RR shader's tiled search with a direct scalar search, counting fetches, not timings.

Compile the GLSL tile load, seeded origin, search and call site as C++20. Model normal
agreement as a scalar and run all loads before evaluating any lane of a workgroup.
"""

import os
from pathlib import Path
import subprocess
import tempfile

SHADER = Path(__file__).resolve().parents[1] / 'host/gfx/dlss_rr_unpack.comp'

HARNESS = r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
using uint = unsigned;
using std::abs, std::isinf, std::max;
struct ivec2 {
    int x, y;
    explicit ivec2(int n = 0) : x(n), y(n) {}
    ivec2(int x, int y) : x(x), y(y) {}
    bool operator==(const ivec2&) const = default;
    ivec2 operator+(ivec2 b) const { return {x + b.x, y + b.y}; }
    ivec2 operator-(ivec2 b) const { return {x - b.x, y - b.y}; }
    ivec2 operator*(int n) const { return {x * n, y * n}; }
    ivec2 operator>>(int n) const { return {x >> n, y >> n}; }
};
using uvec2 = ivec2;
ivec2 min(ivec2 a, ivec2 b) { return {std::min(a.x, b.x), std::min(a.y, b.y)}; }
float clamp(float x, float a, float b) { return std::clamp(x, a, b); }
using vec3 = float;
float decode_octahedral24(float n) { return n; }
float dot(float a, float b) { return a * b; }
struct { ivec2 render_size{32}, hit_size{16}; uint flags = 2; } pc;
struct { ivec2 xy; } gl_WorkGroupID, gl_LocalInvocationID;
int gl_LocalInvocationIndex;
struct Pixel { float r = 0, a = 0, yzw = 1; };
struct Image { Pixel data[32][32]; int reads = 0; } in_spec_hit, in_depth, in_gbuf0, in_gbuf1;
Pixel texelFetch(Image& image, ivec2 p, int) {
    auto size = &image == &in_spec_hit ? pc.hit_size : pc.render_size;
    assert(p.x >= 0 && p.y >= 0 && p.x < size.x && p.y < size.y);
    ++image.reads;
    return image.data[p.y][p.x];
}
'''

CASES = r'''
// Independent, uncached reference: check every cell of each square in raster order.
int direct_reads, direct_normals;
float direct(ivec2 pix) {
    if (!(pc.flags & 2)) return 0;
    if (pc.hit_size == pc.render_size) return abs(in_spec_hit.data[pix.y][pix.x].r);
    ivec2 seed((pc.flags >> 3) & 1, (pc.flags >> 4) & 1);
    ivec2 h = min(pix >> 1, pc.hit_size - ivec2(1));
    if (pix == sr_ray_origin_pixel(h, seed)) {
        ++direct_reads;
        float m = abs(in_spec_hit.data[h.y][h.x].r);
        return m > 0 ? std::min(m, 65504.f) : 0;
    }
    for (int r : {1, 2}) {
        float best = 0, result = 0;
        for (int y = h.y - r; y <= h.y + r; ++y) for (int x = h.x - r; x <= h.x + r; ++x) {
            if (r == 2 && max(abs(x - h.x), abs(y - h.y)) < 2) continue;
            if (x < 0 || y < 0 || x >= pc.hit_size.x || y >= pc.hit_size.y) continue;
            ++direct_reads;
            float m = abs(in_spec_hit.data[y][x].r);
            if (!std::isfinite(m) || m == 0) continue;
            auto q = sr_ray_origin_pixel({x, y}, seed);
            float z = in_depth.data[q.y][q.x].r;
            if (!std::isfinite(z) || z <= 1e-7) continue;
            float delta = abs(z - .5f) / max(z, .5f);
            if (delta > (r == 1 ? .05 : .02)) continue;
            ++direct_normals;
            float n = in_gbuf1.data[q.y][q.x].yzw;
            if (n < (r == 1 ? .85 : .95)) continue;
            if (r == 2 && (uint(in_gbuf0.data[q.y][q.x].a * 255.f + .5f) & 31)) continue;
            auto d = q - pix;
            float score = n * (1.0 - delta * 10.0) / (1.0 + .25 * (d.x*d.x + d.y*d.y));
            if (ivec2(x, y) == h) score *= 1.5;
            if (score > best) { best = score; result = std::min(m, 65504.f); }
        }
        if (result > 0) return result;
    }
    return 0;
}
void compare(const char* label = nullptr) {
    direct_reads = direct_normals = in_spec_hit.reads = in_gbuf1.reads = 0;
    for (int y = 0; y < pc.render_size.y; y += 8) for (int x = 0; x < pc.render_size.x; x += 8) {
        gl_WorkGroupID.xy = {x/8, y/8};
        for (int i = 0; i < 64; ++i) {
            gl_LocalInvocationID.xy = {i%8, i/8};
            gl_LocalInvocationIndex = i;
            load();
        }
        for (int j = y; j < std::min(y+8,pc.render_size.y); ++j)
            for (int i = x; i < std::min(x+8,pc.render_size.x); ++i)
                assert(query({i,j}) == direct({i,j}));
    }
    assert(in_gbuf1.reads <= direct_normals);
    if (label) {
        assert(in_spec_hit.reads < direct_reads);
        std::printf("%s: hit fetches %d -> %d, normal decodes %d -> %d\n", label, direct_reads,
                    in_spec_hit.reads, direct_normals, in_gbuf1.reads);
    }
}
int main() {
    for (auto& row : in_depth.data) for (auto& p : row) p.r = .5f;
    compare("empty");
    // Every outer offset, a competing inner hit, and a mismatched material on the outer ring.
    for (int y = 5; y <= 9; ++y) for (int x = 5; x <= 9; ++x) {
        if (max(abs(y-7),abs(x-7)) != 2) continue;
        auto orig = sr_ray_origin_pixel({x,y},ivec2(0));
        auto& m = in_spec_hit.data[y][x].r;
        m = -12; compare();
        in_spec_hit.data[7][7].r = 4; compare(); in_spec_hit.data[7][7].r = 0;
        in_gbuf0.data[orig.y][orig.x].a = 1.f/255; compare();
        assert(in_gbuf1.reads < direct_normals);
        in_gbuf0.data[orig.y][orig.x].a = 0; m = 0;
    }
    std::mt19937 rng(12);
    for (auto& row : in_spec_hit.data) for (auto& p : row) p.r = rng()%10 == 0 ? rng()%99 + 1 : 0;
    compare("sparse");
    for (auto& row : in_gbuf0.data) for (auto& p : row) p.a = (rng()%2 ? 32.f : 1.f)/255;
    compare("sparse mixed materials");
    for (auto& row : in_spec_hit.data) for (auto& p : row) p.r = 3;
    compare("dense mixed materials");
    pc.render_size = {29, 23};
    for (ivec2 size : {ivec2(15,12), ivec2(14,11), ivec2(4,3), ivec2(1)}) {
        pc.hit_size = size;
        for (int i = 0; i < 32; ++i) {
            pc.flags = 2 | ((i%4) << 3);
            for (int y=0;y<32;++y) for (int x=0;x<32;++x) {
                const float hits[] = {0, 0, -4, 17, 1e5f, NAN, INFINITY};
                const float depths[] = {0, .5f, .5f, .48f, .495f, NAN, INFINITY};
                in_spec_hit.data[y][x].r = hits[rng()%7];
                in_depth.data[y][x].r = depths[rng()%7];
                in_gbuf1.data[y][x].yzw = 1.f - .04f * (rng()%6);
            }
            compare();
        }
    }
    pc.flags = 0; compare(); assert(in_spec_hit.reads == 0);
    pc.flags = 2; pc.hit_size = pc.render_size;
    for (auto& row : in_spec_hit.data) for (auto& p : row) p.r = -37;
    compare(); assert(in_spec_hit.reads == 29*23);
}
'''

if __name__ == '__main__':
    src = SHADER.read_text()
    helpers = src[src.index('ivec2 sr_ray_origin_pixel('):src.index('void main()')].replace('shared float', 'float')
    setup = src[src.index('    bool has_hit ='):src.index('    if (half_res)')]
    loads = src[src.index('    if (half_res)'):src.index('    uvec2 gid =')].replace('barrier();', '')
    query = src[src.index('    float hit_dist ='):src.rindex('    imageStore(out_specular_hit_dist')]
    code = (HARNESS + helpers + 'void load() {\n' + setup + loads + '}\n'
            + 'float query(ivec2 pix) { float depth = .5f, normal = 1; uint material_id = 0;\n'
            + setup + query + 'return hit_dist; }\n' + CASES)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'rr_hit'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-x', 'c++', '-', '-o', exe],
                       input=code, text=True, check=True)
        subprocess.run([exe], check=True)
