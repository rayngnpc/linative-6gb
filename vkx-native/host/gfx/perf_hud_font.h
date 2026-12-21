#pragma once

// The performance HUD's type (perf_hud.h): Inter, rendered ahead of time at the exact pixel sizes the HUD draws, as
// 8-bit coverage (tools/make_perf_hud_font.py writes perf_hud_font.bin, embedded here). One atlas per HUD scale, so a
// glyph is copied texel for pixel and never resampled; figures are tabular.

#include <cstdint>

namespace host::gfx {

// The HUD's five styles of type and its shapes (the generator's style ids). Sizes are at scale 1; Caps has no lower
// case, Figure and Display only what a number needs.
enum class HudFont : uint8_t {
    Label,   // 13 px medium: names and units
    Value,   // 13 px semibold: the numbers
    Caps,    // 11 px bold capitals: section heads and the footer
    Figure,  // 17 px semibold figures: the frame time beside the frame rate
    Display, // 42 px semibold figures: the frame rate
    // Not type: the masks rounded corners are cut from. 'a'..'e' are discs of radius 2, 3, 4, 6 and 10 units, 'B'..'E'
    // rings of the same outer radius and one hairline thick (none of radius 2). A disc's four quarters are the corners
    // of a filled rounded rectangle, a ring's those of its outline.
    Shape,
};
inline constexpr uint32_t kHudFonts = 6;

struct HudGlyph {
    uint16_t x = 0, y = 0;  // its top-left texel in the atlas
    uint8_t w = 0, h = 0;   // 0 by 0: nothing to draw (a space)
    int8_t left = 0;        // the bitmap's corner from the pen position on the baseline
    int16_t top = 0;        // (negative: above the baseline)
    int32_t advance_64 = 0; // the pen advance in 1/64 pixel
    bool present = false;
};

class HudAtlas {
  public:
    uint32_t scale_milli = 0; // 1000: one HUD unit is one pixel
    uint32_t width = 0, height = 0;
    const uint8_t* coverage = nullptr; // width * height, rows top down
    // The glyph of a code point in a style; one the style lacks gives its '?' (or a blank where it has none).
    const HudGlyph& glyph(HudFont font, uint32_t code_point) const;

  private:
    friend struct HudFontFile;
    static constexpr uint32_t kSlots = 128 + 8; // ASCII, then the few symbols beyond it
    HudGlyph glyphs_[kHudFonts][kSlots] = {};
};

// The atlas for a picture `rows` high: the largest scale at which a layout made for 1080 rows is no taller than the
// picture (1x below 1440 rows, 4/3x from 1440, 2x from 2160).
const HudAtlas& hud_atlas_for_rows(uint32_t rows);
// Every atlas, smallest scale first (tests).
uint32_t hud_atlas_count();
const HudAtlas& hud_atlas(uint32_t index);

} // namespace host::gfx
