#pragma once

#include "gfx/desc/hw_descriptors.h"

#include <cstdint>
#include <cstdio>

namespace host::gfx::hw_desc_detail {

[[noreturn]] inline void stop_hw_desc(const char* why, const char* what, uint64_t value, uint64_t caller_rip) {
    char buf[224];
    std::snprintf(buf, sizeof(buf), "hw_descriptors: %s (0x%llx / %llu)", what, static_cast<unsigned long long>(value),
                  static_cast<unsigned long long>(value));
    stop_loudly_reason("hw_descriptors", why, buf, caller_rip);
}

// ---------------------------------------------------------------- GFX10_FORMAT numeric values (Mesa gfx10-rsrc.json)
inline constexpr uint16_t kGfx10Fmt8Unorm = 1;
inline constexpr uint16_t kGfx10Fmt8Snorm = 2;
inline constexpr uint16_t kGfx10Fmt8Uint = 5;
inline constexpr uint16_t kGfx10Fmt8Sint = 6;
inline constexpr uint16_t kGfx10Fmt16Unorm = 7;
inline constexpr uint16_t kGfx10Fmt16Snorm = 8;
inline constexpr uint16_t kGfx10Fmt16Uint = 11;
inline constexpr uint16_t kGfx10Fmt16Sint = 12;
inline constexpr uint16_t kGfx10Fmt16Float = 13;
inline constexpr uint16_t kGfx10Fmt8_8Unorm = 14;
inline constexpr uint16_t kGfx10Fmt8_8Snorm = 15;
inline constexpr uint16_t kGfx10Fmt8_8Uint = 18;
inline constexpr uint16_t kGfx10Fmt8_8Sint = 19;
inline constexpr uint16_t kGfx10Fmt32Uint = 20;
inline constexpr uint16_t kGfx10Fmt32Sint = 21;
inline constexpr uint16_t kGfx10Fmt32Float = 22;
inline constexpr uint16_t kGfx10Fmt16_16Unorm = 23;
inline constexpr uint16_t kGfx10Fmt16_16Snorm = 24;
inline constexpr uint16_t kGfx10Fmt16_16Uint = 27;
inline constexpr uint16_t kGfx10Fmt16_16Sint = 28;
inline constexpr uint16_t kGfx10Fmt16_16Float = 29;
inline constexpr uint16_t kGfx10Fmt10_11_11Float = 36;
inline constexpr uint16_t kGfx10Fmt2_10_10_10Unorm = 50;
inline constexpr uint16_t kGfx10Fmt2_10_10_10Uint = 54;
inline constexpr uint16_t kGfx10Fmt8_8_8_8Unorm = 56;
inline constexpr uint16_t kGfx10Fmt8_8_8_8Snorm = 57;
inline constexpr uint16_t kGfx10Fmt8_8_8_8Uint = 60;
inline constexpr uint16_t kGfx10Fmt8_8_8_8Sint = 61;
inline constexpr uint16_t kGfx10Fmt32_32Uint = 62;
inline constexpr uint16_t kGfx10Fmt32_32Sint = 63;
inline constexpr uint16_t kGfx10Fmt32_32Float = 64;
inline constexpr uint16_t kGfx10Fmt16_16_16_16Unorm = 65;
inline constexpr uint16_t kGfx10Fmt16_16_16_16Snorm = 66;
inline constexpr uint16_t kGfx10Fmt16_16_16_16Uint = 69;
inline constexpr uint16_t kGfx10Fmt16_16_16_16Sint = 70;
inline constexpr uint16_t kGfx10Fmt16_16_16_16Float = 71;
inline constexpr uint16_t kGfx10Fmt32_32_32Uint = 72;
inline constexpr uint16_t kGfx10Fmt32_32_32Sint = 73;
inline constexpr uint16_t kGfx10Fmt32_32_32Float = 74;
inline constexpr uint16_t kGfx10Fmt32_32_32_32Uint = 75;
inline constexpr uint16_t kGfx10Fmt32_32_32_32Sint = 76;
inline constexpr uint16_t kGfx10Fmt32_32_32_32Float = 77;
inline constexpr uint16_t kGfx10Fmt8_8_8_8Srgb = 130;
inline constexpr uint16_t kGfx10Fmt5_9_9_9Float = 132;
inline constexpr uint16_t kGfx10Fmt5_6_5Unorm = 133;
inline constexpr uint16_t kGfx10Fmt1_5_5_5Unorm = 134;
inline constexpr uint16_t kGfx10Fmt4_4_4_4Unorm = 136;
inline constexpr uint16_t kGfx10Fmt8_24Unorm = 141;
inline constexpr uint16_t kGfx10Fmt8_24Uint = 142;
inline constexpr uint16_t kGfx10FmtX24_8_32Uint = 145;
inline constexpr uint16_t kGfx10FmtX24_8_32Float = 146;
inline constexpr uint16_t kGfx10FmtGbGrUnorm = 147;
inline constexpr uint16_t kGfx10FmtBgRgUnorm = 151;
inline constexpr uint16_t kGfx10FmtBc1Unorm = 169;
inline constexpr uint16_t kGfx10FmtBc1Srgb = 170;
inline constexpr uint16_t kGfx10FmtBc2Unorm = 171;
inline constexpr uint16_t kGfx10FmtBc2Srgb = 172;
inline constexpr uint16_t kGfx10FmtBc3Unorm = 173;
inline constexpr uint16_t kGfx10FmtBc3Srgb = 174;
inline constexpr uint16_t kGfx10FmtBc4Unorm = 175;
inline constexpr uint16_t kGfx10FmtBc4Snorm = 176;
inline constexpr uint16_t kGfx10FmtBc5Unorm = 177;
inline constexpr uint16_t kGfx10FmtBc5Snorm = 178;
inline constexpr uint16_t kGfx10FmtBc6Ufloat = 179;
inline constexpr uint16_t kGfx10FmtBc6Sfloat = 180;
inline constexpr uint16_t kGfx10FmtBc7Unorm = 181;
inline constexpr uint16_t kGfx10FmtBc7Srgb = 182;

} // namespace host::gfx::hw_desc_detail
