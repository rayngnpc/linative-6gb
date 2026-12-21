// Motion vector check on an F7 pair (mv_reproject.h).
#include "mv_reproject.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace host::gfx::mv_reproject {
namespace {

std::vector<float> toned(const Frame& f) {
    std::vector<float> t(f.rgb.size());
    for (size_t i = 0; i < f.rgb.size(); ++i) {
        float v = std::isfinite(f.rgb[i]) ? std::max(0.0f, f.rgb[i]) : 0.0f;
        t[i] = f.hdr ? v / (1.0f + v) : std::min(v, 1.0f);
    }
    return t;
}

Stats stats_of(std::vector<float>& v) {
    Stats s;
    s.n = v.size();
    if (v.empty())
        return s;
    double sum = 0;
    for (float x : v)
        sum += x;
    s.mean = sum / double(v.size());
    auto pct = [&](double q) {
        const size_t k = std::min(v.size() - 1, size_t(double(v.size() - 1) * q));
        std::nth_element(v.begin(), v.begin() + ptrdiff_t(k), v.end());
        return double(v[k]);
    };
    s.p50 = pct(0.50);
    s.p90 = pct(0.90);
    s.p99 = pct(0.99);
    return s;
}

void put(std::vector<uint8_t>& out, size_t i, uint8_t r, uint8_t g, uint8_t b) {
    out[i * 4 + 0] = r, out[i * 4 + 1] = g, out[i * 4 + 2] = b, out[i * 4 + 3] = 255;
}

uint8_t u8(float v) { return uint8_t(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); }

constexpr float kOff = -1.0f; // error marker: lookup left the previous frame

} // namespace

std::vector<Variant> standard_variants() {
    auto v = [](const char* name, float k, bool fx, bool fy, int js) {
        Variant r;
        r.name = name, r.k = k, r.flip_x = fx, r.flip_y = fy, r.jitter_sign = js;
        return r;
    };
    return {v("mv", 1, false, false, 1),           v("mv_no_jitter", 1, false, false, 0),
            v("mv_jitter_reversed", 1, false, false, -1), v("zero", 0, false, false, 1),
            v("negated", -1, false, false, 1),     v("flip_x", 1, true, false, 1),
            v("flip_y", 1, false, true, 1),        v("half", 0.5f, false, false, 1),
            v("x1.5", 1.5f, false, false, 1),      v("double", 2, false, false, 1)};
}

static Result reproject_impl(const Frame& prev, const Frame& cur, float moving_px) {
    Result r;
    r.moving_px = moving_px;
    const uint32_t w = cur.width, h = cur.height;
    const size_t n = size_t(w) * h;
    if (n == 0 || prev.width != w || prev.height != h) {
        r.error = "the two frames' colour sizes differ or are empty";
        return r;
    }
    if (prev.rgb.size() < n * 3 || cur.rgb.size() < n * 3) {
        r.error = "colour missing";
        return r;
    }
    if (cur.mv_width == 0 || cur.mv_height == 0 || cur.mv.size() < size_t(cur.mv_width) * cur.mv_height * 2) {
        r.error = "motion vectors missing";
        return r;
    }
    r.width = w, r.height = h;
    const std::vector<float> tp = toned(prev), tc = toned(cur);

    // per-pixel motion in render pixels (cur's vectors, nearest when the vector image has another size)
    std::vector<float> mvx(n), mvy(n);
    std::vector<uint8_t> moving(n);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t my = uint32_t(uint64_t(y) * cur.mv_height / h);
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t mx = uint32_t(uint64_t(x) * cur.mv_width / w);
            const size_t mi = size_t(my) * cur.mv_width + mx;
            float a = cur.mv[mi * 2] * cur.mv_scale_x, b = cur.mv[mi * 2 + 1] * cur.mv_scale_y;
            if (!std::isfinite(a) || !std::isfinite(b))
                a = b = 0.0f;
            const size_t i = size_t(y) * w + x;
            mvx[i] = a, mvy[i] = b;
            moving[i] = std::hypot(a, b) > moving_px;
            (moving[i] ? r.moving : r.still)++;
        }
    }
    // jitter difference applied when the vectors leave jitter out
    const float djx = cur.mv_jittered ? 0.0f : prev.jitter_x - cur.jitter_x;
    const float djy = cur.mv_jittered ? 0.0f : prev.jitter_y - cur.jitter_y;

    auto sample_prev = [&](float qx, float qy, float out[3]) -> bool {
        if (!(qx >= -0.5f && qx <= float(w) - 0.5f && qy >= -0.5f && qy <= float(h) - 0.5f))
            return false;
        qx = std::clamp(qx, 0.0f, float(w - 1));
        qy = std::clamp(qy, 0.0f, float(h - 1));
        const uint32_t x0 = uint32_t(qx), y0 = uint32_t(qy);
        const uint32_t x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        const float fx = qx - float(x0), fy = qy - float(y0);
        for (int c = 0; c < 3; ++c) {
            const float a = tp[(size_t(y0) * w + x0) * 3 + c], b = tp[(size_t(y0) * w + x1) * 3 + c];
            const float d = tp[(size_t(y1) * w + x0) * 3 + c], e = tp[(size_t(y1) * w + x1) * 3 + c];
            out[c] = (a + (b - a) * fx) + ((d + (e - d) * fx) - (a + (b - a) * fx)) * fy;
        }
        return true;
    };

    r.variants = standard_variants();
    std::vector<float> err_mv, err_zero;
    for (size_t vi = 0; vi < r.variants.size(); ++vi) {
        Variant& v = r.variants[vi];
        std::vector<float> e(n, kOff);
        std::vector<float> all, mov, still;
        all.reserve(n);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                const float ax = (v.flip_x ? -mvx[i] : mvx[i]) * v.k, ay = (v.flip_y ? -mvy[i] : mvy[i]) * v.k;
                const float qx = float(x) + ax + float(v.jitter_sign) * djx;
                const float qy = float(y) + ay + float(v.jitter_sign) * djy;
                float s[3];
                if (!sample_prev(qx, qy, s)) {
                    if (moving[i])
                        ++v.offscreen;
                    continue;
                }
                const float* c = &tc[i * 3];
                const float err = (std::fabs(c[0] - s[0]) + std::fabs(c[1] - s[1]) + std::fabs(c[2] - s[2])) / 3.0f;
                e[i] = err;
                all.push_back(err);
                (moving[i] ? mov : still).push_back(err);
            }
        }
        v.all = stats_of(all);
        v.moving = stats_of(mov);
        v.still = stats_of(still);
        if (v.name == "mv")
            err_mv = std::move(e);
        else if (v.name == "zero")
            err_zero = std::move(e);
    }

    // pictures
    const float scale = r.variants[0].all.p99 > 0 ? float(r.variants[0].all.p99) : 1.0f;
    r.error_rgba.assign(n * 4, 0);
    r.better_rgba.assign(n * 4, 0);
    for (size_t i = 0; i < n; ++i) {
        const float e = err_mv[i];
        if (e == kOff) {
            put(r.error_rgba, i, 0, 0, 255);
        } else {
            const float t = std::min(1.0f, e / scale); // black -> red -> yellow -> white
            put(r.error_rgba, i, u8(t * 3.0f), u8(t * 3.0f - 1.0f), u8(t * 3.0f - 2.0f));
        }
        if (!moving[i]) {
            put(r.better_rgba, i, 0, 0, 0);
        } else if (e == kOff || err_zero[i] == kOff) {
            put(r.better_rgba, i, 0, 0, 255);
        } else if (e < err_zero[i] - 0.01f) {
            put(r.better_rgba, i, 0, 200, 0);
        } else if (e > err_zero[i] + 0.01f) {
            put(r.better_rgba, i, 230, 0, 0);
        } else {
            put(r.better_rgba, i, 110, 110, 110);
        }
    }

    // verdict
    const Variant* best = nullptr;
    for (const Variant& v : r.variants)
        if (v.moving.n > 0 && (!best || v.moving.p50 < best->moving.p50))
            best = &v;
    r.best = best ? best->name : "-";
    const Variant& mv = r.variants[0];
    const Variant* zero = nullptr;
    for (const Variant& v : r.variants)
        if (v.name == "zero")
            zero = &v;
    char buf[512];
    if (mv.moving.n < 100 || !zero || zero->moving.n == 0) {
        std::snprintf(buf, sizeof buf, "too few moving pixels (%llu) to judge the vectors",
                      static_cast<unsigned long long>(mv.moving.n));
    } else {
        const double ratio = zero->moving.p50 > 0 ? mv.moving.p50 / zero->moving.p50 : 1.0;
        if (ratio < 0.7)
            std::snprintf(buf, sizeof buf,
                          "vectors help: moving pixels' median error with mv is %.2fx that with zero motion", ratio);
        else
            std::snprintf(buf, sizeof buf,
                          "VECTORS WRONG OR MISSING: moving pixels' median error with mv is %.2fx that with zero "
                          "motion (should be well below 1)",
                          ratio);
        std::string s = buf;
        if (best && best != &mv && best->moving.p50 < 0.8 * mv.moving.p50) {
            std::snprintf(buf, sizeof buf, "; '%s' fits better (median %.4f vs %.4f)", best->name.c_str(),
                          best->moving.p50, mv.moving.p50);
            s += buf;
        }
        r.verdict = s;
        r.ok = true;
        return r;
    }
    r.verdict = buf;
    r.ok = true;
    return r;
}

// Frames that are not back to back (both numbered): the comparison says nothing about the vectors.
static std::string consecutive_note(const Frame& prev, const Frame& cur) {
    if (prev.frame == 0 || cur.frame == 0 || cur.frame == prev.frame + 1)
        return {};
    char buf[160];
    std::snprintf(buf, sizeof buf, "NOT CONSECUTIVE (frames %llu and %llu): no verdict on the vectors; ",
                  static_cast<unsigned long long>(prev.frame), static_cast<unsigned long long>(cur.frame));
    return buf;
}

Result reproject(const Frame& prev, const Frame& cur, float moving_px) {
    Result r = reproject_impl(prev, cur, moving_px);
    if (r.ok) {
        const std::string note = consecutive_note(prev, cur);
        if (!note.empty())
            r.verdict = note + "(" + r.verdict + ")";
    }
    return r;
}

std::string report(const Result& r, const Frame& prev, const Frame& cur) {
    std::string s;
    char buf[512];
    if (!r.ok) {
        return "error: " + r.error + "\n";
    }
    std::snprintf(buf, sizeof buf,
                  "frames=%llu,%llu consecutive=%d render=%ux%u mv=%ux%u mv_scale=%.4f,%.4f mv_jittered=%d\n"
                  "jitter_prev=%.4f,%.4f jitter_cur=%.4f,%.4f moving_px=%.2f moving=%llu still=%llu\n",
                  static_cast<unsigned long long>(prev.frame), static_cast<unsigned long long>(cur.frame),
                  int(cur.frame == prev.frame + 1), r.width, r.height, cur.mv_width, cur.mv_height,
                  double(cur.mv_scale_x), double(cur.mv_scale_y), int(cur.mv_jittered), double(prev.jitter_x),
                  double(prev.jitter_y), double(cur.jitter_x), double(cur.jitter_y), double(r.moving_px),
                  static_cast<unsigned long long>(r.moving), static_cast<unsigned long long>(r.still));
    s += buf;
    s += "colour error per pixel: mean |difference| over RGB after x/(1+x) (0..1)\n";
    std::snprintf(buf, sizeof buf, "%-20s %9s %8s %8s %8s %8s %9s %8s %8s %9s\n", "variant", "moving_n", "mean",
                  "p50", "p90", "p99", "still_n", "s_p50", "s_p90", "offscreen");
    s += buf;
    for (const Variant& v : r.variants) {
        std::snprintf(buf, sizeof buf, "%-20s %9llu %8.4f %8.4f %8.4f %8.4f %9llu %8.4f %8.4f %9llu\n",
                      v.name.c_str(), static_cast<unsigned long long>(v.moving.n), v.moving.mean, v.moving.p50,
                      v.moving.p90, v.moving.p99, static_cast<unsigned long long>(v.still.n), v.still.p50,
                      v.still.p90, static_cast<unsigned long long>(v.offscreen));
        s += buf;
    }
    s += "best on moving pixels: " + r.best + "\n";
    s += "verdict: " + r.verdict + "\n";
    return s;
}

std::string kv(const std::string& text, const char* key, const std::string& fallback) {
    const std::string k = std::string(key) + "=";
    size_t at = 0;
    while (at < text.size()) {
        size_t eol = text.find('\n', at);
        if (eol == std::string::npos)
            eol = text.size();
        if (text.compare(at, k.size(), k) == 0)
            return text.substr(at + k.size(), eol - at - k.size());
        at = eol + 1;
    }
    return fallback;
}

} // namespace host::gfx::mv_reproject
