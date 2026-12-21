// The F7 developer capture of DLSS inputs: decoding and pictures (dlss_input_dump.h).
#include "dlss_input_dump.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace host::gfx::dlss_dump {
namespace {

float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { // subnormal: normalise
            uint32_t m = mant;
            int e = -1;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            bits = sign | (uint32_t(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float read_f32(const uint8_t* p) noexcept {
    float f;
    std::memcpy(&f, p, 4);
    return f;
}
float read_f16(const uint8_t* p) noexcept {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return half_to_float(h);
}

void put_rgba(std::vector<uint8_t>& out, size_t i, uint8_t r, uint8_t g, uint8_t b) {
    out[i * 4 + 0] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = 255;
}

uint8_t to8(float v) noexcept {
    if (!(v > 0.0f))
        return 0;
    if (v >= 1.0f)
        return 255;
    return uint8_t(v * 255.0f + 0.5f);
}

void hsv(float h, float v, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    // full saturation; h in [0, 1)
    const float h6 = (h - std::floor(h)) * 6.0f;
    const int i = int(h6) % 6;
    const float f = h6 - float(int(h6));
    const float q = v * (1.0f - f), t = v * f;
    float rf = 0, gf = 0, bf = 0;
    switch (i) {
    case 0: rf = v, gf = t, bf = 0; break;
    case 1: rf = q, gf = v, bf = 0; break;
    case 2: rf = 0, gf = v, bf = t; break;
    case 3: rf = 0, gf = q, bf = v; break;
    case 4: rf = t, gf = 0, bf = v; break;
    default: rf = v, gf = 0, bf = q; break;
    }
    r = to8(rf), g = to8(gf), b = to8(bf);
}

float srgb_encode(float c) noexcept {
    if (!(c > 0.0f))
        return 0.0f;
    if (c >= 1.0f)
        return 1.0f;
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

void be32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t(x >> 24));
    v.push_back(uint8_t(x >> 16));
    v.push_back(uint8_t(x >> 8));
    v.push_back(uint8_t(x));
}

void chunk(std::vector<uint8_t>& png, const char type[4], const uint8_t* data, size_t n) {
    be32(png, uint32_t(n));
    const size_t start = png.size();
    png.insert(png.end(), type, type + 4);
    if (n)
        png.insert(png.end(), data, data + n);
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, png.data() + start, uInt(png.size() - start));
    be32(png, uint32_t(crc));
}

} // namespace

bool decode_mv(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
               std::vector<float>& xy) {
    uint32_t bpp = 0;
    bool half = false;
    switch (fmt) {
    case VK_FORMAT_R16G16_SFLOAT: bpp = 4, half = true; break;
    case VK_FORMAT_R16G16B16A16_SFLOAT: bpp = 8, half = true; break;
    case VK_FORMAT_R32G32_SFLOAT: bpp = 8; break;
    case VK_FORMAT_R32G32B32A32_SFLOAT: bpp = 16; break;
    default: return false;
    }
    const size_t n = size_t(width) * height;
    if (!pixels || n == 0 || bytes < n * bpp)
        return false;
    xy.resize(n * 2);
    const auto* p = static_cast<const uint8_t*>(pixels);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* px = p + i * bpp;
        xy[i * 2 + 0] = half ? read_f16(px) : read_f32(px);
        xy[i * 2 + 1] = half ? read_f16(px + 2) : read_f32(px + 4);
    }
    return true;
}

MvPicture picture_mv(const std::vector<float>& xy, uint32_t width, uint32_t height, float mv_scale_x,
                     float mv_scale_y, float zero_eps) {
    MvPicture pic;
    pic.width = width;
    pic.height = height;
    const size_t n = size_t(width) * height;
    if (xy.size() < n * 2)
        return pic;
    pic.pixels = n;
    pic.heat_rgba.assign(n * 4, 0);
    pic.zero_rgba.assign(n * 4, 0);
    std::vector<float> lens;
    lens.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const float x = xy[i * 2], y = xy[i * 2 + 1];
        if (!std::isfinite(x) || !std::isfinite(y))
            continue;
        if (std::fabs(x) <= zero_eps && std::fabs(y) <= zero_eps)
            continue;
        const float len = std::hypot(x * mv_scale_x, y * mv_scale_y);
        lens.push_back(len);
        pic.max_len = std::max(pic.max_len, len);
    }
    if (!lens.empty()) {
        const size_t k = std::min(lens.size() - 1, size_t(double(lens.size() - 1) * 0.99));
        std::nth_element(lens.begin(), lens.begin() + ptrdiff_t(k), lens.end());
        pic.robust_max = lens[k];
    }
    const float scale = pic.robust_max > 0.0f ? pic.robust_max : 1.0f;
    for (size_t i = 0; i < n; ++i) {
        const float x = xy[i * 2], y = xy[i * 2 + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++pic.nonfinite;
            put_rgba(pic.heat_rgba, i, 255, 0, 255);
            put_rgba(pic.zero_rgba, i, 255, 0, 255);
            continue;
        }
        if (std::fabs(x) <= zero_eps && std::fabs(y) <= zero_eps) {
            ++pic.zero;
            put_rgba(pic.heat_rgba, i, 0, 0, 0);
            put_rgba(pic.zero_rgba, i, 255, 255, 255);
            continue;
        }
        ++pic.moving;
        const float sx = x * mv_scale_x, sy = y * mv_scale_y;
        const float len = std::hypot(sx, sy);
        const float hue = (std::atan2(sy, sx) + float(M_PI)) / float(2.0 * M_PI);
        // a floor of 0.2 so the smallest motion still shows against the black of zero motion
        const float v = 0.2f + 0.8f * std::min(1.0f, len / scale);
        uint8_t r, g, b;
        hsv(hue, v, r, g, b);
        put_rgba(pic.heat_rgba, i, r, g, b);
        put_rgba(pic.zero_rgba, i, 0, 0, 0);
    }
    return pic;
}

bool decode_color(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                  std::vector<float>& rgb, bool& hdr) {
    const size_t n = size_t(width) * height;
    uint32_t bpp = 0;
    switch (fmt) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: bpp = 4; break;
    case VK_FORMAT_R16G16B16A16_SFLOAT: bpp = 8; break;
    case VK_FORMAT_R32G32B32A32_SFLOAT: bpp = 16; break;
    default: return false;
    }
    if (!pixels || n == 0 || bytes < n * bpp)
        return false;
    hdr = fmt == VK_FORMAT_R16G16B16A16_SFLOAT || fmt == VK_FORMAT_R32G32B32A32_SFLOAT ||
          fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    rgb.resize(n * 3);
    const auto* p = static_cast<const uint8_t*>(pixels);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* px = p + i * bpp;
        float* o = &rgb[i * 3];
        switch (fmt) {
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            for (int c = 0; c < 3; ++c)
                o[c] = read_f16(px + c * 2);
            break;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            for (int c = 0; c < 3; ++c)
                o[c] = read_f32(px + c * 4);
            break;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
            uint32_t w;
            std::memcpy(&w, px, 4);
            auto uf = [](uint32_t m, uint32_t e, int mbits) -> float {
                if (e == 0)
                    return std::ldexp(float(m), -14 - mbits);
                if (e == 31)
                    return 65504.0f;
                return std::ldexp(1.0f + float(m) / float(1u << mbits), int(e) - 15);
            };
            o[0] = uf(w & 0x3fu, (w >> 6) & 0x1fu, 6);
            o[1] = uf((w >> 11) & 0x3fu, (w >> 17) & 0x1fu, 6);
            o[2] = uf((w >> 22) & 0x1fu, (w >> 27) & 0x1fu, 5);
            break;
        }
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: {
            uint32_t w;
            std::memcpy(&w, px, 4);
            const float c0 = float(w & 0x3ffu) / 1023.0f, c1 = float((w >> 10) & 0x3ffu) / 1023.0f,
                        c2 = float((w >> 20) & 0x3ffu) / 1023.0f;
            const bool bgr = fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
            o[0] = bgr ? c2 : c0, o[1] = c1, o[2] = bgr ? c0 : c2;
            break;
        }
        default: {
            const bool bgra = fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
            o[0] = float(px[bgra ? 2 : 0]) / 255.0f, o[1] = float(px[1]) / 255.0f,
            o[2] = float(px[bgra ? 0 : 2]) / 255.0f;
            break;
        }
        }
    }
    return true;
}

std::vector<uint8_t> picture_color(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes) {
    std::vector<float> rgb;
    bool hdr = false;
    if (!decode_color(fmt, width, height, pixels, bytes, rgb, hdr))
        return {};
    const size_t n = size_t(width) * height;
    std::vector<uint8_t> out(n * 4, 0);
    for (size_t i = 0; i < n; ++i) {
        uint8_t o[3];
        for (int c = 0; c < 3; ++c) {
            float v = std::isfinite(rgb[i * 3 + c]) ? std::max(0.0f, rgb[i * 3 + c]) : 0.0f;
            if (hdr)
                v = srgb_encode(v / (1.0f + v));
            o[c] = to8(v);
        }
        put_rgba(out, i, o[0], o[1], o[2]);
    }
    return out;
}

std::vector<uint8_t> picture_depth(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                                   bool inverted) {
    const size_t n = size_t(width) * height;
    uint32_t bpp = 0;
    switch (fmt) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SFLOAT: bpp = 2; break;
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_X8_D24_UNORM_PACK32: bpp = 4; break;
    default: return {};
    }
    if (!pixels || n == 0 || bytes < n * bpp)
        return {};
    const auto* p = static_cast<const uint8_t*>(pixels);
    std::vector<float> d(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* px = p + i * bpp;
        switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_R16_UNORM: {
            uint16_t v;
            std::memcpy(&v, px, 2);
            d[i] = float(v) / 65535.0f;
            break;
        }
        case VK_FORMAT_R16_SFLOAT: d[i] = read_f16(px); break;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32: {
            uint32_t v;
            std::memcpy(&v, px, 4);
            d[i] = float(v & 0xffffffu) / 16777215.0f;
            break;
        }
        default: d[i] = read_f32(px); break;
        }
    }
    float lo = INFINITY, hi = -INFINITY;
    for (float v : d)
        if (std::isfinite(v))
            lo = std::min(lo, v), hi = std::max(hi, v);
    std::vector<uint8_t> out(n * 4, 0);
    const float span = (hi > lo) ? hi - lo : 1.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(d[i])) {
            put_rgba(out, i, 255, 0, 255);
            continue;
        }
        float t = (d[i] - lo) / span;
        if (!inverted)
            t = 1.0f - t;
        const uint8_t g = to8(t);
        put_rgba(out, i, g, g, g);
    }
    return out;
}

std::vector<uint8_t> encode_png_rgba(uint32_t width, uint32_t height, const uint8_t* rgba) {
    if (!rgba || width == 0 || height == 0)
        return {};
    const size_t row = size_t(width) * 4;
    std::vector<uint8_t> raw((row + 1) * height);
    for (uint32_t y = 0; y < height; ++y) {
        raw[y * (row + 1)] = 0; // filter: none
        std::memcpy(&raw[y * (row + 1) + 1], rgba + y * row, row);
    }
    uLongf zlen = compressBound(uLong(raw.size()));
    std::vector<uint8_t> z(zlen);
    if (compress2(z.data(), &zlen, raw.data(), uLong(raw.size()), 3) != Z_OK)
        return {};
    z.resize(zlen);
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    uint8_t ihdr[13];
    const uint32_t w = width, h = height;
    ihdr[0] = uint8_t(w >> 24), ihdr[1] = uint8_t(w >> 16), ihdr[2] = uint8_t(w >> 8), ihdr[3] = uint8_t(w);
    ihdr[4] = uint8_t(h >> 24), ihdr[5] = uint8_t(h >> 16), ihdr[6] = uint8_t(h >> 8), ihdr[7] = uint8_t(h);
    ihdr[8] = 8;  // bit depth
    ihdr[9] = 6;  // RGBA
    ihdr[10] = 0, ihdr[11] = 0, ihdr[12] = 0;
    chunk(png, "IHDR", ihdr, sizeof ihdr);
    chunk(png, "IDAT", z.data(), z.size());
    chunk(png, "IEND", nullptr, 0);
    return png;
}

std::string describe(const char* what, VkFormat fmt, uint32_t width, uint32_t height, uint32_t bpp, const Meta& m,
                     const MvPicture* mv) {
    char buf[1024];
    int n = std::snprintf(buf, sizeof buf,
                          "what=%s\nformat=%d\nwidth=%u\nheight=%u\nbytes_per_pixel=%u\nrow_pitch=%u\nframe=%llu\n"
                          "upscaler=%s\nrender=%ux%u\noutput=%ux%u\njitter=%.6f,%.6f\nmv_scale=%.6f,%.6f\n"
                          "low_res_mv=%d\nmv_jittered=%d\ninverted_depth=%d\nreset=%d\npair=%llu\npair_index=%u\n"
                          "pair_first_frame=%llu\n",
                          what, int(fmt), width, height, bpp, width * bpp, static_cast<unsigned long long>(m.frame),
                          m.rr ? "dlss_rr" : "dlss_sr", m.render_w, m.render_h, m.output_w, m.output_h,
                          double(m.jitter_x), double(m.jitter_y), double(m.mv_scale_x), double(m.mv_scale_y),
                          int(m.low_res_mv), int(m.mv_jittered), int(m.inverted_depth), int(m.reset),
                          static_cast<unsigned long long>(m.pair_id), m.pair_index,
                          static_cast<unsigned long long>(m.pair_first_frame));
    std::string s(buf, size_t(std::max(0, std::min(n, int(sizeof buf) - 1))));
    if (mv) {
        n = std::snprintf(buf, sizeof buf,
                          "pixels=%llu\nzero=%llu\nmoving=%llu\nnonfinite=%llu\nmax_len_px=%.4f\np99_len_px=%.4f\n",
                          static_cast<unsigned long long>(mv->pixels), static_cast<unsigned long long>(mv->zero),
                          static_cast<unsigned long long>(mv->moving), static_cast<unsigned long long>(mv->nonfinite),
                          double(mv->max_len), double(mv->robust_max));
        s.append(buf, size_t(std::max(0, std::min(n, int(sizeof buf) - 1))));
    }
    return s;
}

} // namespace host::gfx::dlss_dump
