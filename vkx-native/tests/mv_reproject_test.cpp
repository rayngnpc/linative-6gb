// mv_reproject.h on synthetic pairs: a textured square that moved by a known vector over a still background, the
// same with the vectors negated (the check must call them wrong), with mv_scale in UV units, and a still scene
// sampled with two different jitters (the documented jitter sign must match, the others must not).
#include "gfx/mv_reproject.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace mr = host::gfx::mv_reproject;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

const mr::Variant& var(const mr::Result& r, const char* name) {
    for (const auto& v : r.variants)
        if (v.name == name)
            return v;
    std::fprintf(stderr, "no variant %s\n", name);
    std::abort();
}

constexpr uint32_t W = 64, H = 48;
// the moving object's texture and the background, smooth enough for bilinear lookups
float obj(float x, float y, int c) { return 0.5f + 0.2f * std::sin(0.5f * x + c) + 0.2f * std::cos(0.45f * y - c); }
float bg(float x, float y, int c) { return 0.3f + 0.15f * std::sin(0.35f * y + 2 * c) * std::cos(0.3f * x); }
bool in_r(float x, float y) { return x >= 16 && x < 40 && y >= 12 && y < 36; }

// cur: the object in R, textured at its old position + mv; prev: the object in R + mv. Vectors (cur's) = `stored`
// inside R, zero outside; mv_scale converts them.
void moving_pair(mr::Frame& prev, mr::Frame& cur, float mvx, float mvy, float stored_x, float stored_y, float sx,
                 float sy) {
    for (mr::Frame* f : {&prev, &cur}) {
        f->width = f->mv_width = W, f->height = f->mv_height = H, f->hdr = false;
        f->rgb.assign(size_t(W) * H * 3, 0.0f);
        f->mv.assign(size_t(W) * H * 2, 0.0f);
        f->mv_scale_x = sx, f->mv_scale_y = sy;
    }
    prev.frame = 100, cur.frame = 101;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            const float fx = float(x), fy = float(y);
            const bool was = in_r(fx - mvx, fy - mvy); // prev: object at R + mv
            const bool is = in_r(fx, fy);
            for (int c = 0; c < 3; ++c) {
                prev.rgb[i * 3 + c] = was ? obj(fx, fy, c) : bg(fx, fy, c);
                cur.rgb[i * 3 + c] = is ? obj(fx + mvx, fy + mvy, c) : bg(fx, fy, c);
            }
            if (is)
                cur.mv[i * 2] = stored_x, cur.mv[i * 2 + 1] = stored_y;
        }
}

} // namespace

int main() {
    const float mx = 1.5f, my = -0.75f;
    {
        mr::Frame prev, cur;
        moving_pair(prev, cur, mx, my, mx, my, 1.0f, 1.0f);
        const mr::Result r = mr::reproject(prev, cur);
        std::fputs(mr::report(r, prev, cur).c_str(), stdout);
        expect(r.ok, "correct: ok");
        expect(r.moving == 24u * 24u, "correct: moving pixel count");
        const auto& mv = var(r, "mv");
        expect(mv.moving.p50 < 0.01, "correct: mv median error ~0");
        expect(var(r, "zero").moving.p50 > 5 * mv.moving.p50 + 0.03, "correct: zero motion clearly worse");
        expect(var(r, "negated").moving.p50 > 5 * mv.moving.p50 + 0.03, "correct: wrong sign clearly worse");
        expect(var(r, "flip_y").moving.p50 > mv.moving.p50 + 0.01, "correct: flipped y worse");
        expect(var(r, "flip_x").moving.p50 > mv.moving.p50 + 0.03, "correct: flipped x worse");
        expect(mv.still.p50 < 1e-6, "correct: still pixels match exactly");
        expect(r.best == "mv", "correct: best is mv");
        expect(r.verdict.rfind("vectors help", 0) == 0, "correct: verdict says the vectors help");
        expect(r.error_rgba.size() == size_t(W) * H * 4 && r.better_rgba.size() == size_t(W) * H * 4,
               "correct: pictures sized");
        // a moving pixel in the middle of R is green in the better picture
        const size_t mid = (size_t(24) * W + 28) * 4;
        expect(r.better_rgba[mid + 1] == 200 && r.better_rgba[mid] == 0, "correct: better picture green");
    }
    {
        // the vectors stored with the wrong sign: the check must say they are wrong and that "negated" fits
        mr::Frame prev, cur;
        moving_pair(prev, cur, mx, my, -mx, -my, 1.0f, 1.0f);
        const mr::Result r = mr::reproject(prev, cur);
        expect(r.verdict.rfind("VECTORS WRONG", 0) == 0, "wrong sign: verdict says wrong");
        expect(r.best == "negated", "wrong sign: best is negated");
        expect(r.verdict.find("'negated' fits better") != std::string::npos, "wrong sign: verdict names negated");
    }
    {
        // vectors in UV units with mv_scale = render size (the FidelityFX habit): the same answer
        mr::Frame prev, cur;
        moving_pair(prev, cur, mx, my, mx / W, my / H, float(W), float(H));
        const mr::Result r = mr::reproject(prev, cur);
        expect(var(r, "mv").moving.p50 < 0.01, "uv scale: mv median error ~0");
        expect(r.best == "mv", "uv scale: best is mv");
    }
    {
        // a still scene, two jitters: pixel p samples the scene at p - J (dispatch jitter, mv_jittered=0)
        mr::Frame prev, cur;
        const float j0x = 0.3f, j0y = -0.2f, j1x = -0.25f, j1y = 0.1f;
        auto scene = [](float x, float y, int c) {
            return 0.5f + 0.2f * std::sin(0.8f * x + c) + 0.2f * std::cos(0.7f * y - c);
        };
        for (mr::Frame* f : {&prev, &cur}) {
            f->width = f->mv_width = W, f->height = f->mv_height = H, f->hdr = true;
            f->rgb.assign(size_t(W) * H * 3, 0.0f);
            f->mv.assign(size_t(W) * H * 2, 0.0f);
        }
        prev.jitter_x = j0x, prev.jitter_y = j0y, cur.jitter_x = j1x, cur.jitter_y = j1y;
        prev.frame = 7, cur.frame = 8;
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t i = (size_t(y) * W + x) * 3 + c;
                    prev.rgb[i] = scene(float(x) - j0x, float(y) - j0y, c);
                    cur.rgb[i] = scene(float(x) - j1x, float(y) - j1y, c);
                }
        const mr::Result r = mr::reproject(prev, cur);
        expect(r.moving == 0 && r.still == size_t(W) * H, "jitter: all still");
        const double ok = var(r, "mv").still.p50, none = var(r, "mv_no_jitter").still.p50,
                     rev = var(r, "mv_jitter_reversed").still.p50;
        std::printf("jitter: still p50 documented %.5f, ignored %.5f, reversed %.5f\n", ok, none, rev);
        expect(ok < 0.5 * none && ok < 0.3 * rev, "jitter: the documented sign matches best");
        expect(r.verdict.rfind("too few moving", 0) == 0, "jitter: no verdict without motion");
        // with vectors that include jitter the difference is not applied
        cur.mv_jittered = true;
        const mr::Result r2 = mr::reproject(prev, cur);
        expect(std::fabs(var(r2, "mv").still.p50 - none) < 1e-9, "jitter: mv_jittered=1 ignores jitter");
    }
    {
        const std::string t = "what=motion_vectors\nformat=83\nwidth=1712\njitter=0.25,-0.5\npair=3\n";
        expect(mr::kv(t, "width") == "1712", "kv: width");
        expect(mr::kv(t, "jitter") == "0.25,-0.5", "kv: jitter");
        expect(mr::kv(t, "pair") == "3", "kv: last line");
        expect(mr::kv(t, "height", "x") == "x", "kv: fallback");
        expect(mr::kv(t, "format") == "83" && mr::kv(t, "what") == "motion_vectors", "kv: first line");
    }
    {
        // frames that are not back to back get no verdict
        mr::Frame prev, cur;
        moving_pair(prev, cur, mx, my, mx, my, 1, 1);
        cur.frame = prev.frame + 5;
        expect(mr::reproject(prev, cur).verdict.rfind("NOT CONSECUTIVE", 0) == 0, "gap: no verdict");
    }
    {
        // mismatched sizes are refused
        mr::Frame a, b;
        moving_pair(a, b, mx, my, mx, my, 1, 1);
        a.width = 32;
        expect(!mr::reproject(a, b).ok, "sizes: refused");
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("mv_reproject_test: all passed");
    return 0;
}
