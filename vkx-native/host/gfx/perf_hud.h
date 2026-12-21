#pragma once

// The performance HUD: the host's on-screen statistics, as a list of rectangles and glyphs for the window's picture.
// Four layouts. Three are a panel in a corner: the frame rate alone; frame timing (a frame-time graph over the last
// seconds, its percentiles, and where the frame goes: game, render, RHI, GPU, pacing); and everything (display,
// memory, renderer, storage). The fourth is a bar: one thin strip across the top of the picture with the figures a
// player watches (frame rate, frame time, 1% low, a small graph, card memory, the upscaler), as many as its width
// holds.
//
// The words and units on screen are the ones engine and driver overlays use: FPS, ms, 1% low, draw calls, shaders,
// RHI for the layer between the renderer and the graphics API, GB and MB for binary gigabytes and megabytes.
//
// This file is the HUD's arithmetic and layout only: no Vulkan. PerfHud::frame takes what the host measured for one
// rendered frame; build() lays the HUD out for a picture size and gives the quads perf_hud_draw.h draws. Numbers are
// refreshed four times a second (a digit that changes every frame cannot be read); the graph and the frame number
// follow every frame.

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "perf_hud_font.h"

namespace host::gfx {

// The shared FFX path runs no provider during startup screens. Only the
// submitter knows whether a provider actually recorded or fell back to 3.1.
constexpr const char* sr_hud_label(uint32_t requested, uint32_t recorded) {
    switch (recorded ? recorded : requested) {
    case 3: return recorded ? "FSR 3.1" : "FSR 3.1 pending";
    case 4: return recorded ? "FSR 4" : "FSR 4 pending";
    case 5: return recorded ? "XeSS" : "XeSS pending";
    case 6: return recorded ? "Preset M" : "Preset M pending";
    default: return "";
    }
}

// Which frame generator makes the extra pictures, for the HUD's Frame Gen row. The checks follow the start
// configuration's precedence: ANR and Radeon DLSS-G ride the motion path, XeFG and AMD FSR are its variants.
constexpr const char* frame_gen_hud_label(bool anr, bool radeon_dlssg, bool xefg, bool amd_fsr, bool motion) {
    if (anr) return "ANR FG";
    if (radeon_dlssg) return "Radeon DLSS-G";
    if (xefg) return "Intel XeFG";
    if (amd_fsr) return "AMD FSR FG";
    if (motion) return "Motion";
    return "DLSS-G";
}

// The values are vkx.h's VKX_HUD_*: the bar came last (0.51) and keeps the older numbers as they were.
enum class PerfHudLevel : uint8_t { Off, Fps, Frame, Full, Bar };
inline constexpr uint32_t kPerfHudLevels = 5;
// "off", "fps", "frame", "full", "bar" (a setting's value) and back; an unknown name is Off.
PerfHudLevel perf_hud_level(std::string_view name);
const char* perf_hud_level_name(PerfHudLevel level);
// The level a key press moves to, by how much each shows: Off, Fps, Bar, Frame, Full, Off.
PerfHudLevel next_perf_hud_level(PerfHudLevel level);

// The corner of the picture the HUD's panel sits in, clear of what the game draws there. The bar is always at the top.
enum class PerfHudCorner : uint8_t { TopLeft, TopRight, BottomLeft, BottomRight };
// "top-left", "top-right", "bottom-left", "bottom-right" (a setting's value); an unknown name is TopLeft.
PerfHudCorner perf_hud_corner(std::string_view name);

// One rectangle of the HUD in the picture's pixels: filled, or a glyph's coverage from the atlas. It is the draw's
// instance, byte for byte (perf_hud.vert).
struct PerfHudQuad {
    static constexpr uint16_t kSolid = 0xffff;
    int16_t x = 0, y = 0;
    uint16_t w = 0, h = 0;
    uint16_t u = kSolid, v = 0;         // the atlas texel of its top-left; u == kSolid: filled
    uint8_t r = 0, g = 0, b = 0, a = 0; // sRGB, straight alpha
};
static_assert(sizeof(PerfHudQuad) == 16);

// What the host measured, handed over once per rendered frame. A negative time, a zero size or count, an empty
// string: not known, and the HUD leaves that part out.
struct PerfHudStats {
    uint64_t frame = 0;     // the number this frame's dump is named by
    uint32_t presented = 1; // pictures this frame put on screen: 1, plus the generated ones
    // Where the frame goes: means per rendered frame over the ledger's latest rows (diag/timeline.h), milliseconds.
    float game_ms = -1;   // the main thread's update
    float render_ms = -1; // the render thread recording its command lists
    float submit_ms = -1; // the host translating those lists and submitting them (shown as RHI)
    float gpu_ms = -1;    // the card busy
    float pacing_ms = -1; // presents held back for their cadence (a frame cap or the display)
    // Display.
    uint32_t output_w = 0, output_h = 0;
    float refresh_hz = 0;
    bool hdr = false, vrr = false;
    uint32_t render_w = 0, render_h = 0; // the game's own resolution, where it differs from the output
    char upscaler[24] = "";              // "DLSS Quality"
    uint32_t frame_gen = 1;              // presented pictures per rendered frame when frame generation is on
    char frame_gen_name[24] = "";        // "ANR FG", "DLSS-G": the generator (frame_gen_hud_label)
    // Memory, bytes.
    uint64_t vram_used = 0, vram_budget = 0; // the driver's count of this process on the card, and its budget
    // What the host holds on the card, by what it is for. They need not add up to vram_used: the driver counts what
    // it holds for itself, and leaves out what it has paged out.
    uint64_t vram_textures = 0;    // the game's textures, kept and streamed
    uint64_t vram_targets = 0;     // render targets, depth, and the pools they are placed in
    uint64_t vram_buffers = 0;     // the game's buffers: geometry, acceleration structures, constants
    uint64_t vram_host = 0;        // the host's own tables, heaps and staging (shown as RHI)
    uint64_t vram_paged_out = 0;   // of the host's, at least this much is no longer resident on the card (evicted)
    uint64_t vram_over_budget = 0; // how far past the budget the card's use is
    uint64_t ram_used = 0;
    // Renderer.
    uint32_t draws = 0, dispatches = 0, lists = 0; // this frame's: always known
    static constexpr uint64_t kUnknown = ~0ull;
    uint64_t pipelines = kUnknown;       // shader programs made ready (shown as Shaders)
    uint64_t pipelines_built = kUnknown; // of them, compiled by the driver while the game ran: a running count
    uint64_t io_bytes = kUnknown;        // bytes read from the package, a running count (the host's, vkx_hud_storage)
    // The host's read cache of unpacked file reads (vkx_hud_storage): its bound (0: no cache), what it holds, and
    // running counts of the reads it served, the ones it did not hold and the bytes it served.
    uint64_t cache_limit = 0, cache_used = 0, cache_hits = 0, cache_misses = 0, cache_hit_bytes = 0;
    uint32_t compiling = 0;              // driver pipeline compiles under way now (the full level names them)
    char adapter[40] = "";               // "RTX 5080"
    char driver[24] = "";                // "620.73"
    char version[24] = "";               // the nativ64 release the launcher runs ("1.7.1", "1.7.1+a7b3c9f")
};

// NATIV64_VERSION as the HUD shows it: letters, digits and . + - only, at most 23 of them; "" for none.
void perf_hud_version(const char* env, char (&out)[24]);

struct HudColour {
    uint8_t r, g, b, a;
};

// one row of a titled panel (the performance overlay and the settings menu).
struct HudRow {
    std::string label, value;
    uint8_t style = 0; // 0 a row, 1 the selected row, 2 a quiet note (label only), 3 a value in the warning colour
};

class PerfHud {
  public:
    PerfHud();
    // A rendered frame ended (was presented) at now_ns, any monotonic clock.
    void frame(uint64_t now_ns, const PerfHudStats& stats);
    // The HUD for a width x height picture, back to front; empty when the level is Off or the picture cannot hold it.
    // The quads index atlas(): the one for this picture's height. Valid until the next call. The full level flows
    // into a second column where the picture is too short for one; the bar leaves out what its width does not hold.
    // `transparency` is the background's, 0..100 percent: the type and the graph stay as they are.
    std::span<const PerfHudQuad> build(PerfHudLevel level, uint32_t width, uint32_t height,
                                       PerfHudCorner corner = PerfHudCorner::TopLeft, uint32_t transparency = 10);
    // Where the last build() drew, in the picture's pixels: the panel, or the bar. w 0: it drew nothing.
    struct Bounds {
        int x = 0, y = 0, w = 0, h = 0;
    };
    const Bounds& bounds() const { return bounds_; }
    // The background among the last build()'s quads: its first `fill` are the glass, the next `outline` its edge,
    // the next `line` the HUD's coloured line. Their alpha is the transparency setting's (at 100% none of them is
    // left); no other quad's is. For tests.
    struct Background {
        size_t fill = 0, outline = 0, line = 0;
    };
    Background background() const {
        return {chrome_fill_, chrome_hair_ - chrome_fill_, chrome_line_ - chrome_hair_};
    }
    // notice()'s `offset` for a line in `corner` that clears what the last build() drew: past the panel in that
    // corner, under the bar at the top; 0 when nothing was drawn or nothing is in the way.
    int notice_offset(PerfHudCorner corner, uint32_t height) const;
    std::span<const PerfHudQuad> menu(std::string_view lines, uint32_t width, uint32_t height);
    const HudAtlas& atlas() const { return *atlas_; }
    // Lines (newline between them) on their own small panel in `corner`, `offset` pixels further in from the corner's
    // edge (below a panel at the top, above one at the bottom); empty when the picture cannot hold it. The amber mark
    // is at the first line. The quads index atlas() and are valid until the next build() or notice().
    std::span<const PerfHudQuad> notice(std::string_view line, uint32_t width, uint32_t height, PerfHudCorner corner,
                                        int offset = 0);
    // a titled panel of rows (label at the left, value at the right) in `corner`, or centred when
    // `centred`; empty when the picture cannot hold it. `tabs`: the labels of a page strip under the title, the one
    // at `current_tab` on a filled background; none: no strip. The quads index atlas(), valid until the next call.
    std::span<const PerfHudQuad> panel(std::string_view title, std::span<const HudRow> rows, uint32_t width,
                                       uint32_t height, PerfHudCorner corner, bool centred = false,
                                       std::span<const std::string> tabs = {}, int current_tab = -1);

    // What the numbers on screen say (refreshed with them): for tests, and for anything that wants the HUD's figures.
    struct Shown {
        float fps = 0;          // pictures on screen per second, generated ones included
        float rendered_fps = 0; // rendered frames per second
        // A frame time here is the time a picture is on screen: with frame generation, a rendered frame's time
        // shared among the pictures made of it, so the header, the graph and the percentiles agree with `fps`.
        float frame_ms = 0;    // mean frame time over the last half second (1000 / fps)
        float rendered_ms = 0; // mean rendered frame time over it (1000 / rendered_fps): what the breakdown sums to
        float low_fps = 0;     // the 1% low: the rate of the window's 99th-percentile frame time
        float p50_ms = 0, p95_ms = 0, p99_ms = 0, max_ms = 0; // over the graph's window
        float ceiling_ms = 0;                                 // the graph's full height
        float render_scale = 0; // the game's resolution over the output's, per axis (0.67: 67%); 0: not known
        float draws = 0, dispatches = 0, lists = 0; // means per frame since the last refresh
        float pipelines_per_s = 0, io_mb_per_s = 0;
        // The read cache over the last rate sample: its hits as a percentage of its lookups (-1: no lookups), and the
        // megabytes per second it served instead of the files.
        float cache_hit_pct = -1, cache_mb_per_s = 0;
        enum class Bound : uint8_t { Unknown, Gpu, Game, Render, Paced } bound = Bound::Unknown;
        PerfHudStats stats;
    };
    const Shown& shown() const { return shown_; }
    // The footer's words as last built ("" at the FPS level and on the bar): the version, the card and the mode. For
    // tests.
    const std::string& footer() const { return footer_; }
    // The bar's names as last built, left to right, each followed by a space ("" at the other levels): "FPS FRAME
    // 1% LOW GRAPH VRAM ". For tests.
    const std::string& bar_items() const { return bar_items_; }
    // The GPU row's words as last built at the Full level ("" without a card name): the card and driver. For tests.
    const std::string& card_row() const { return card_row_; }

    static constexpr uint64_t kWindowNs = 6'000'000'000ull; // the graph's span and the percentiles' window
    static constexpr uint64_t kRefreshNs = 250'000'000ull;  // how often the numbers change

  private:
    struct Frame {
        uint64_t end_ns = 0;
        uint32_t ns = 0; // its duration (a frame longer than 4 s is held at that)
        uint32_t presented = 1;
    };
    static constexpr uint32_t kFrames = 4096; // 6 s at 680 frames a second
    enum class Align : uint8_t { Left, Right };

    void refresh(uint64_t now_ns);
    void reset();
    int px(float units) const;
    int caps_tracking() const; // the letter spacing of capitals (HudFont::Caps), in 1/64 pixel
    void rect(int x, int y, int w, int h, HudColour c);
    int text_width(HudFont font, std::string_view s, int tracking_64 = 0) const;
    int text(int x, int baseline, HudFont font, std::string_view s, HudColour c, Align align = Align::Left,
             int tracking_64 = 0);
    // A filled rectangle, and a one-line outline, with corners cut from a shape of the atlas (HudFont::Shape); and
    // a bar as high as a disc with that disc's halves as its ends.
    void mask(int x, int y, int w, int h, int u, int v, HudColour c);
    void round_rect(int x, int y, int w, int h, char disc, HudColour c);
    void round_frame(int x, int y, int w, int h, char ring, HudColour c);
    void pill(int x, int y, int w, int h, char disc, HudColour c);
    // The glass every panel is on: its fill and its outline; the first
    // quads of quads_ (see chrome_fill_).
    void glass(int x, int y, int w, int h, char disc, char ring);
    void layout(PerfHudLevel level, uint32_t width, uint32_t height);
    void layout_panel(PerfHudLevel level, uint32_t width, uint32_t height);
    void layout_bar(uint32_t width, uint32_t height);
    void graph();
    void frame_number();
    void columns_reset(size_t columns, uint64_t slice_ns);
    void columns_advance(uint64_t slice_index);
    void columns_add(const Frame& f);

    std::vector<Frame> frames_; // a ring: frames_[(head_ - 1 - i) % kFrames] is the i-th latest
    uint32_t head_ = 0, count_ = 0;
    uint64_t last_ns_ = 0, refreshed_ns_ = 0;
    PerfHudStats latest_;
    // Sums since the last refresh.
    uint64_t sum_draws_ = 0, sum_dispatches_ = 0, sum_lists_ = 0, sum_frames_ = 0;
    uint64_t rate_ns_ = 0, rate_pipelines_ = 0, rate_io_ = 0; // the running counts at the last rate sample
    uint64_t rate_hits_ = 0, rate_misses_ = 0, rate_hit_bytes_ = 0;
    Shown shown_;

    const HudAtlas* atlas_;
    std::vector<PerfHudQuad> quads_, content_;
    std::vector<float> scratch_;
    // The layout the static part of quads_ was made for: rebuilt when any of these changes or the numbers refresh.
    PerfHudLevel built_level_ = PerfHudLevel::Off;
    PerfHudCorner corner_ = PerfHudCorner::TopLeft;
    uint32_t built_w_ = 0, built_h_ = 0;
    uint64_t refreshes_ = 0, built_refresh_ = ~0ull;
    size_t static_quads_ = 0; // quads_ up to here change only with the numbers
    // The background, whose alpha is the transparency setting's: quads_[0, chrome_fill_) are its fill,
    // quads_[chrome_fill_, chrome_hair_) its outline; quads_[chrome_hair_, chrome_line_) is empty (no coloured line).
    size_t chrome_fill_ = 0, chrome_hair_ = 0, chrome_line_ = 0;
    Bounds bounds_;
    bool bar_ = false; // bounds_ is the bar's
    int graph_x_ = 0, graph_y_ = 0, graph_w_ = 0, graph_h_ = 0, graph_bar_ = 0; // 0 wide: this level has no graph
    int frame_right_ = 0, frame_baseline_ = 0; // where the frame number goes; 0: nowhere
    std::string footer_, card_row_, bar_items_;
    // The graph's columns, kept as frames come: a ring over slices of time, columns_[i % size] the longest frame (ns)
    // that overlaps slice i; column_newest_ is the latest slice a frame has reached. No slice length: no graph.
    std::vector<uint32_t> columns_;
    uint64_t column_slice_ns_ = 0, column_newest_ = 0;
    std::vector<PerfHudQuad> guides_; // the graph's scale lines and their names: drawn over the columns
};

} // namespace host::gfx
