// dlss_input_dump.h: motion vector decoding (R16G16_SFLOAT, R32G32_SFLOAT and the RGBA float forms), the zero-motion
// mask, the heat map's scale, non-finite handling and the PNG encoding, on synthetic buffers.
#include "gfx/dlss_input_dump.h"

#include <zlib.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace dd = host::gfx::dlss_dump;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

uint16_t f2h(float f) {
    // enough for the values used here (normal range, zero, inf, nan)
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int exp = int((b >> 23) & 0xff);
    uint32_t mant = b & 0x7fffffu;
    if (exp == 255)
        return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
    if (exp == 0 && mant == 0)
        return uint16_t(sign);
    const int e = exp - 127 + 15;
    return uint16_t(sign | (uint32_t(e) << 10) | (mant >> 13));
}

// a 4x2 field: zero, zero, +x 2.0, -y 0.5 / nan, +x 0.25, zero(-0), inf
const float kX[8] = {0, 0, 2.0f, 0, std::numeric_limits<float>::quiet_NaN(), 0.25f, -0.0f, 0};
const float kY[8] = {0, 0, 0, -0.5f, 0, 0, 0, std::numeric_limits<float>::infinity()};

void check_picture(const std::vector<float>& xy, const char* fmt_name) {
    const dd::MvPicture pic = dd::picture_mv(xy, 4, 2, 1.0f, 1.0f);
    std::string tag = fmt_name;
    expect(pic.pixels == 8, (tag + ": pixels").c_str());
    expect(pic.zero == 3, (tag + ": zero count (including -0)").c_str());
    expect(pic.moving == 3, (tag + ": moving count").c_str());
    expect(pic.nonfinite == 2, (tag + ": non-finite count").c_str());
    expect(std::fabs(pic.max_len - 2.0f) < 1e-3f, (tag + ": max length").c_str());
    // zero mask: white for 0,1,6; black for 2,3,5; magenta for 4,7
    auto px = [&](const std::vector<uint8_t>& v, int i, uint8_t r, uint8_t g, uint8_t b) {
        return v[i * 4] == r && v[i * 4 + 1] == g && v[i * 4 + 2] == b && v[i * 4 + 3] == 255;
    };
    expect(px(pic.zero_rgba, 0, 255, 255, 255) && px(pic.zero_rgba, 1, 255, 255, 255) &&
               px(pic.zero_rgba, 6, 255, 255, 255),
           (tag + ": zero mask white where still").c_str());
    expect(px(pic.zero_rgba, 2, 0, 0, 0) && px(pic.zero_rgba, 3, 0, 0, 0) && px(pic.zero_rgba, 5, 0, 0, 0),
           (tag + ": zero mask black where moving").c_str());
    expect(px(pic.zero_rgba, 4, 255, 0, 255) && px(pic.zero_rgba, 7, 255, 0, 255),
           (tag + ": non-finite magenta").c_str());
    // heat map: still pixels black, moving ones lit, the longest at full brightness
    expect(px(pic.heat_rgba, 0, 0, 0, 0), (tag + ": heat black where still").c_str());
    const auto lum = [&](int i) { return int(pic.heat_rgba[i * 4]) + pic.heat_rgba[i * 4 + 1] + pic.heat_rgba[i * 4 + 2]; };
    expect(lum(2) > 0 && lum(3) > 0 && lum(5) > 0, (tag + ": heat lit where moving").c_str());
    expect(lum(2) >= lum(5), (tag + ": longer is brighter").c_str());
}
} // namespace

int main() {
    // R32G32_SFLOAT
    {
        std::vector<uint8_t> buf(8 * 8);
        for (int i = 0; i < 8; ++i) {
            std::memcpy(&buf[i * 8], &kX[i], 4);
            std::memcpy(&buf[i * 8 + 4], &kY[i], 4);
        }
        std::vector<float> xy;
        expect(dd::decode_mv(VK_FORMAT_R32G32_SFLOAT, 4, 2, buf.data(), buf.size(), xy), "r32g32: decodes");
        check_picture(xy, "r32g32");
        expect(!dd::decode_mv(VK_FORMAT_R32G32_SFLOAT, 4, 2, buf.data(), buf.size() - 1, xy), "r32g32: short buffer");
    }
    // R16G16_SFLOAT
    {
        std::vector<uint8_t> buf(8 * 4);
        for (int i = 0; i < 8; ++i) {
            const uint16_t hx = f2h(kX[i]), hy = f2h(kY[i]);
            std::memcpy(&buf[i * 4], &hx, 2);
            std::memcpy(&buf[i * 4 + 2], &hy, 2);
        }
        std::vector<float> xy;
        expect(dd::decode_mv(VK_FORMAT_R16G16_SFLOAT, 4, 2, buf.data(), buf.size(), xy), "r16g16: decodes");
        expect(std::fabs(xy[2 * 2] - 2.0f) < 1e-3f && std::fabs(xy[3 * 2 + 1] + 0.5f) < 1e-3f &&
                   std::fabs(xy[5 * 2] - 0.25f) < 1e-3f,
               "r16g16: values");
        check_picture(xy, "r16g16");
    }
    // R16G16B16A16_SFLOAT: first two channels
    {
        std::vector<uint8_t> buf(8 * 8, 0x3c); // the extra channels hold 1.0-ish garbage
        for (int i = 0; i < 8; ++i) {
            const uint16_t hx = f2h(kX[i]), hy = f2h(kY[i]);
            std::memcpy(&buf[i * 8], &hx, 2);
            std::memcpy(&buf[i * 8 + 2], &hy, 2);
        }
        std::vector<float> xy;
        expect(dd::decode_mv(VK_FORMAT_R16G16B16A16_SFLOAT, 4, 2, buf.data(), buf.size(), xy), "rgba16: decodes");
        check_picture(xy, "rgba16");
    }
    {
        std::vector<float> xy;
        expect(!dd::decode_mv(VK_FORMAT_R8G8_UNORM, 1, 1, "ab", 2, xy), "unknown format refused");
    }

    // mv_scale converts to pixels: 0.5 units at scale 960 -> 480 px
    {
        std::vector<float> xy = {0.5f, 0.0f};
        const dd::MvPicture pic = dd::picture_mv(xy, 1, 1, 960.0f, 540.0f);
        expect(std::fabs(pic.max_len - 480.0f) < 1e-2f && std::fabs(pic.robust_max - 480.0f) < 1e-2f, "mv_scale");
    }
    // robust max ignores a single outlier among many small vectors
    {
        std::vector<float> xy;
        for (int i = 0; i < 999; ++i)
            xy.push_back(1.0f), xy.push_back(0.0f);
        xy.push_back(1000.0f), xy.push_back(0.0f);
        const dd::MvPicture pic = dd::picture_mv(xy, 1000, 1, 1.0f, 1.0f);
        expect(pic.robust_max < 2.0f && pic.max_len > 999.0f, "robust max");
    }

    // PNG: signature, IHDR size, and the IDAT inflates back to the filtered rows
    {
        const uint8_t rgba[2 * 2 * 4] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
        const std::vector<uint8_t> png = dd::encode_png_rgba(2, 2, rgba);
        const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
        expect(png.size() > 8 + 25 && std::memcmp(png.data(), sig, 8) == 0, "png: signature");
        expect(std::memcmp(&png[12], "IHDR", 4) == 0 && png[16 + 3] == 2 && png[20 + 3] == 2 && png[24] == 8 &&
                   png[25] == 6,
               "png: IHDR");
        const size_t idat = 8 + 25;
        const uint32_t len = (uint32_t(png[idat]) << 24) | (uint32_t(png[idat + 1]) << 16) |
                             (uint32_t(png[idat + 2]) << 8) | png[idat + 3];
        expect(std::memcmp(&png[idat + 4], "IDAT", 4) == 0, "png: IDAT");
        std::vector<uint8_t> raw(2 * (1 + 8));
        uLongf rlen = uLongf(raw.size());
        expect(uncompress(raw.data(), &rlen, &png[idat + 8], len) == Z_OK && rlen == raw.size() && raw[0] == 0 &&
                   std::memcmp(&raw[1], rgba, 8) == 0 && raw[9] == 0 && std::memcmp(&raw[10], rgba + 8, 8) == 0,
               "png: rows");
    }

    // colour and depth previews
    {
        uint16_t px[4] = {f2h(1.0f), f2h(0.0f), f2h(1000.0f), f2h(1.0f)};
        const std::vector<uint8_t> c = dd::picture_color(VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, px, sizeof px);
        expect(c.size() == 4 && c[0] > 150 && c[0] < 220 && c[1] == 0 && c[2] > 250, "color: tone mapped");
        const float d[2] = {0.25f, 1.0f};
        const std::vector<uint8_t> dp = dd::picture_depth(VK_FORMAT_D32_SFLOAT, 2, 1, d, sizeof d, true);
        expect(dp.size() == 8 && dp[0] == 0 && dp[4] == 255, "depth: stretched, near white when inverted");
    }

    // header text names the essentials
    {
        dd::Meta m;
        m.frame = 42, m.render_w = 1712, m.render_h = 960, m.output_w = 2560, m.output_h = 1440;
        m.mv_scale_x = 1712, m.mv_scale_y = 960;
        const std::string t = dd::describe("motion_vectors", VK_FORMAT_R16G16_SFLOAT, 1712, 960, 4, m);
        expect(t.find("row_pitch=6848") != std::string::npos && t.find("render=1712x960") != std::string::npos &&
                   t.find("mv_scale=1712.000000,960.000000") != std::string::npos && t.find("frame=42") != std::string::npos,
               "describe");
    }

    if (failures)
        return 1;
    std::printf("dlss_input_dump_test: ok\n");
    return 0;
}
