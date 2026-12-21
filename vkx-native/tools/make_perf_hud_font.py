"""Writes perf_hud_font.bin: the glyphs of the performance HUD (gfx/perf_hud.h), rendered from Inter at the exact pixel
sizes the HUD draws them, as 8-bit coverage. One atlas per HUD scale (1x for 1080 rows, 4/3x for 1440, 2x for 2160),
so text is never resampled on the card.

    python3 -I tools/make_perf_hud_font.py /usr/share/fonts/inter/InterVariable.ttf host/gfx/perf_hud_font.bin

After the type, the shapes the HUD's rounded corners are cut from (style 5): discs and one-line rings of a few radii,
each a "glyph" whose four quarters are a rounded rectangle's corners.

Inter: Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter), SIL Open Font License 1.1, which
permits embedding and redistribution; the notice is kept beside the file's use (perf_hud_font.cpp).

Figures are tabular (one advance for every digit), so a changing number never moves its neighbours. Each glyph is
shaped alone: the HUD places glyphs one at a time with the advances stored here, without kerning.

File layout (little endian), read by perf_hud_font.cpp:
    "PHUD", u32 version (1), u32 scale_count
    scale_count x { u32 scale_milli, atlas_w, atlas_h, atlas_offset, glyph_offset, glyph_count }
    glyphs:  { u8 style, u8 w, u8 h, i8 left, i16 top, u16 codepoint, u16 x, u16 y, i32 advance_64 }  (16 bytes)
             left/top: the bitmap's corner from the pen position on the baseline (top is negative above it);
             advance_64: the pen advance in 1/64 pixel.
    atlases: atlas_w * atlas_h bytes of coverage, rows top down.
"""

import struct
import sys

from PIL import Image, ImageDraw, ImageFont

ASCII = [chr(c) for c in range(32, 127)]
EXTRA = ["×", "·", "µ", "°", "–"]  # multiplication sign, middle dot, micro, degree, en dash
UPPER = [c for c in ASCII if not c.islower()]
FIGURES = list("0123456789.,-+ ")

# style id, name, (pixel size at each scale), weight, optical size, OpenType features, characters.
# The ids are perf_hud_font.h's HudFont values.
STYLES = [
    (0, "label", (13, 17, 26), 500, 14, ["tnum", "ss01"], ASCII + EXTRA),
    (1, "value", (13, 17, 26), 600, 14, ["tnum", "ss01"], ASCII + EXTRA),
    (2, "caps", (11, 14, 21), 650, 14, ["tnum", "ss01", "case"], UPPER + EXTRA),
    (3, "figure", (17, 23, 34), 600, 20, ["tnum", "ss01"], FIGURES),
    (4, "display", (42, 56, 84), 600, 32, ["tnum", "ss01"], FIGURES),
]
SCALES_MILLI = (1000, 1333, 2000)
ATLAS_W = 512

# The shapes (style 5, perf_hud_font.h's HudFont::Shape): a disc per radius in HUD units under a lower-case letter,
# and a ring of the same outer radius, one hairline thick, under its capital. perf_hud.cpp names the letters.
SHAPE_STYLE = 5
SHAPE_RADII = {"a": 2, "b": 3, "c": 4, "d": 6, "e": 10}
SHAPE_OVERSAMPLE = 16


def shapes(scale):
    """(codepoint, image) of every shape at `scale`: coverage by area, from a drawing SHAPE_OVERSAMPLE times larger."""
    out = []
    hair = max(1, round(scale / 1000))
    for letter, units in SHAPE_RADII.items():
        r = max(1, round(units * scale / 1000))
        n = 2 * r * SHAPE_OVERSAMPLE
        disc = Image.new("L", (n, n), 0)
        ImageDraw.Draw(disc).ellipse((0, 0, n - 1, n - 1), fill=255)
        out.append((ord(letter), disc.resize((2 * r, 2 * r), Image.BOX)))
        if r > hair + 1:
            ring = disc.copy()
            inset = hair * SHAPE_OVERSAMPLE
            ImageDraw.Draw(ring).ellipse((inset, inset, n - 1 - inset, n - 1 - inset), fill=0)
            out.append((ord(letter.upper()), ring.resize((2 * r, 2 * r), Image.BOX)))
    return out


def render(font_path):
    scales = []
    for si, scale in enumerate(SCALES_MILLI):
        drawn = []  # (style, w, h, left, top, codepoint, advance, image or None)
        for style, _name, sizes, weight, opsz, features, chars in STYLES:
            font = ImageFont.truetype(font_path, sizes[si])
            font.set_variation_by_axes([opsz, weight])
            for ch in chars:
                left, top, right, bottom = font.getbbox(ch, anchor="ls", features=features)
                w, h = max(0, right - left), max(0, bottom - top)
                advance = round(font.getlength(ch, features=features) * 64)
                im = None
                if w and h:
                    im = Image.new("L", (w, h), 0)
                    ImageDraw.Draw(im).text((-left, -top), ch, font=font, fill=255, anchor="ls", features=features)
                    box = im.getbbox()
                    if box is None:
                        im, w, h = None, 0, 0
                    else:  # trim to the inked pixels
                        im = im.crop(box)
                        left, top = left + box[0], top + box[1]
                        w, h = im.size
                if not (w < 256 and h < 256 and -128 <= left < 128):
                    raise SystemExit(f"glyph {ch!r} of style {style} at {sizes[si]} px does not fit the record")
                drawn.append((style, w, h, left, top, ord(ch), advance, im))
        for code, im in shapes(scale):  # kept whole: the HUD takes their quarters by position
            drawn.append((SHAPE_STYLE, im.width, im.height, 0, 0, code, im.width * 64, im))
        # Shelves, tallest glyphs first, a clear pixel between neighbours (the HUD samples texel centres, unfiltered).
        glyphs, placed = [], []
        x = y = shelf_h = 0
        for style, w, h, left, top, code, advance, im in sorted(drawn, key=lambda g: (-g[2], g[0], g[5])):
            if x + w + 1 > ATLAS_W:
                x, y, shelf_h = 0, y + shelf_h + 1, 0
            glyphs.append((style, w, h, left, top, code, x, y, advance))
            if im is not None:
                placed.append((im, x, y))
            x += w + 1
            shelf_h = max(shelf_h, h)
        glyphs.sort(key=lambda g: (g[0], g[5]))
        atlas = Image.new("L", (ATLAS_W, y + shelf_h + 1), 0)
        for im, gx, gy in placed:
            atlas.paste(im, (gx, gy))
        scales.append((scale, atlas, glyphs))
    return scales


def check(scales):
    for scale, _atlas, glyphs in scales:
        for style, *_ in STYLES:
            widths = {g[8] for g in glyphs if g[0] == style and chr(g[5]).isdigit()}
            if len(widths) != 1:
                raise SystemExit(f"scale {scale}, style {style}: figures are not tabular ({sorted(widths)})")


def main():
    font_path, out_path = sys.argv[1], sys.argv[2]
    scales = render(font_path)
    check(scales)
    header_size = 12 + 24 * len(scales)
    glyph_blob, atlas_blob, records = b"", b"", []
    for scale, atlas, glyphs in scales:
        records.append([scale, atlas.width, atlas.height, len(atlas_blob), len(glyph_blob), len(glyphs)])
        for g in glyphs:
            glyph_blob += struct.pack("<BBBbhHHHi", *g)
        atlas_blob += atlas.tobytes()
    out = struct.pack("<4sII", b"PHUD", 1, len(scales))
    for scale, w, h, atlas_off, glyph_off, count in records:
        out += struct.pack("<6I", scale, w, h, header_size + len(glyph_blob) + atlas_off, header_size + glyph_off, count)
    out += glyph_blob + atlas_blob
    with open(out_path, "wb") as f:
        f.write(out)
    for scale, w, h, *_rest, count in records:
        print(f"scale {scale / 1000:.3f}: {count} glyphs, atlas {w}x{h}")
    print(f"{out_path}: {len(out)} bytes")


main()
