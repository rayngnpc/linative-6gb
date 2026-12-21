"""Run the tile scan's scalar GLSL as C++20 with checked worklist writes, without a GPU."""

import os
from pathlib import Path
import subprocess
import tempfile

SHADER = Path(__file__).resolve().parents[1] / 'host/gfx/rt_local_shadow_tile_scan.comp'

HARNESS = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <utility>
using uint = unsigned;
using std::min;
struct uvec2 { uint x, y; };
struct uvec4 { uint r, g, b, a; };
using ivec2 = uvec2;
struct { uvec2 xy; } gl_GlobalInvocationID{};
struct { uint tile_w = 1, tile_h = 1, max_slots = 8; } pc;
struct { uint dispatch_x; } counters{};
struct { std::array<uvec4, 8> items; } worklist{};
uvec4 u_prim_tilemap, u_sec_tilemap;
uvec4 texelFetch(uvec4 v, ivec2, int) { return v; }
uvec4 imageLoad(uvec4 v, ivec2) { return v; }
void imageStore(uvec4& dst, ivec2, uvec4 v) { dst = v; }
uint atomicAdd(uint& v, uint n) { return std::exchange(v, v + n); }
uint atomicMin(uint& v, uint n) { return std::exchange(v, min(v, n)); }
'''

CASES = r'''
uint scan(uint primary, uint secondary) {
    u_prim_tilemap.r = primary;
    u_sec_tilemap.r = secondary;
    invoke();
    assert(u_prim_tilemap.r == primary && counters.dispatch_x <= pc.max_slots);
    return u_sec_tilemap.r;
}
int main() {
    constexpr uint invalid = ~0u;
    assert(scan(invalid, 256) == invalid && scan(127, invalid) == 127);
    assert(scan(128, 83) == 83 && scan(0, 257) == 0 && scan(258, 0) == 0);
    assert(counters.dispatch_x == 0);
    for (bool reverse : {false, true}) {
        counters = {};
        uint a = reverse ? scan(123, 256) : scan(263, invalid);
        uint b = reverse ? scan(263, invalid) : scan(123, 256);
        if (reverse) std::swap(a, b);
        assert(a != b && counters.dispatch_x == 2);
        auto p = worklist.items.at(a - 256), s = worklist.items.at(b - 256);
        assert(p.r == 7 && p.g == 255 && p.b == 255 && p.a == a - 256);
        assert(s.r == invalid && s.g == 123 && s.b == 256 && s.a == b - 256);
        // Repeated primary slots, different contact shadows. Fill the atlas, then overflow it.
        for (uint i = 2; i < 8; ++i) {
            assert(scan(263, 256 + i) == 256 + i);
            auto item = worklist.items.at(i);
            assert(item.r == 7 && item.b == 256 + i && item.a == i);
        }
        assert(scan(130, 256) == 130 && scan(263, 99) == 99 && scan(263, 257) == 255);
        assert(scan(263, invalid) == 255 && counters.dispatch_x == 8);
    }
}
'''

if __name__ == '__main__':
    shader = SHADER.read_text()
    entry = shader[shader.index('void main()'):].replace('void main()', 'void invoke()', 1)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'scan'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-D_GLIBCXX_ASSERTIONS',
                        '-x', 'c++', '-', '-o', exe], input=HARNESS + entry + CASES, text=True, check=True)
        subprocess.run([exe], check=True)
