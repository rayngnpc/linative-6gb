#include "perf_hud.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace host::gfx {
namespace {

// The palette: sRGB, straight alpha. One accent for data, amber and red for what is out of line, three greys for text
// (the faintest is 4.7:1 on the panel with a white scene behind it, 5.9:1 with a black one).
constexpr HudColour kPanel{9, 11, 16, 230}, kHair{255, 255, 255, 30}, kRule{255, 255, 255, 20},
    kTrack{255, 255, 255, 22}, kPlot{255, 255, 255, 10}, kGuide{255, 255, 255, 34}, kText{242, 245, 249, 255},
    kLabel{168, 176, 188, 255}, kDim{132, 141, 154, 255}, kAccent{96, 190, 255, 255}, kWarn{247, 187, 70, 255},
    kBad{244, 96, 96, 255};
// The fill of the chosen entry: the selected row of the host menu, the current tab of a page strip.
constexpr HudColour kChosen{26, 76, 122, 255};
// What a section is about, as the mark beside its name and the colour of its names on the bar: frame timing, where
// the frame goes, the display, memory, the renderer, storage. None is a warning colour.
constexpr HudColour kHueTiming = kAccent, kHueWork{74, 208, 178, 255}, kHueDisplay{167, 139, 250, 255},
    kHueMemory{240, 128, 190, 255}, kHueRenderer{122, 162, 255, 255}, kHueStorage{148, 163, 184, 255};
// The card's memory by what it is for: four hues that are none of the warning colours, and a grey for the rest.
constexpr HudColour kMemTextures{96, 190, 255, 255}, kMemTargets{167, 139, 250, 255}, kMemBuffers{74, 208, 178, 255},
    kMemHost{134, 144, 160, 255}, kMemOther{255, 255, 255, 56};
// Memory the driver has paged off the card is named once it is this much (less is the two counts' sampling apart).
constexpr uint64_t kPagedOutNamed = 16ull << 20;
constexpr uint8_t kBarBodyAlpha = 64; // a graph column under its bright cap

// A frame this many times the window's median is drawn amber (the pacer's own hitch line, frame_pacing.cpp), and red.
constexpr float kSlowFrame = 1.5f, kVerySlowFrame = 2.5f;
// The graph's full height, the first of these that holds the 95th percentile with room to spare; and the lines drawn
// across it: 144, 60, 30 and 15 frames a second, then round numbers.
constexpr float kCeilings[] = {8.33f, 16.67f, 33.33f, 50.0f, 66.67f, 100.0f, 200.0f, 500.0f, 1000.0f, 4000.0f};
constexpr float kGuides[] = {1000.0f, 500.0f, 200.0f, 100.0f, 66.67f, 33.33f, 16.67f, 6.94f};
// What bounds the frame, on the refresh's means (diag/perf.py gives the same verdicts per frame, after the run): the
// card busy this much of the frame, else a game thread working this much of it, else this much of it held back.
constexpr float kGpuBound = 0.90f, kCpuBound = 0.85f, kPacedBound = 0.25f;

float ceiling_for(float ms) {
    for (float c : kCeilings)
        if (c >= ms)
            return c;
    return kCeilings[std::size(kCeilings) - 1];
}

// The next code point of UTF-8 `s` from `i` (ASCII and the two- and three-byte forms the HUD's symbols use).
uint32_t next_code_point(std::string_view s, size_t& i) {
    const auto b0 = static_cast<unsigned char>(s[i++]);
    if (b0 < 0x80)
        return b0;
    auto cont = [&](uint32_t acc) {
        if (i < s.size() && (static_cast<unsigned char>(s[i]) & 0xc0) == 0x80)
            return (acc << 6) | (static_cast<unsigned char>(s[i++]) & 0x3fu);
        return 0xfffdu;
    };
    if ((b0 & 0xe0) == 0xc0)
        return cont(b0 & 0x1fu);
    if ((b0 & 0xf0) == 0xe0) {
        const uint32_t a = cont(b0 & 0x0fu);
        return a == 0xfffdu ? a : cont(a);
    }
    return 0xfffdu;
}

// 8412 -> "8,412".
std::string grouped(uint64_t v) {
    char digits[32];
    const int n = std::snprintf(digits, sizeof digits, "%llu", static_cast<unsigned long long>(v));
    std::string out;
    for (int i = 0; i < n; ++i) {
        if (i && (n - i) % 3 == 0)
            out += ',';
        out += digits[i];
    }
    return out;
}

// A time or a rate with the digits that matter: 9.7, 25.5, 174.
std::string short_number(float v) {
    char b[32];
    std::snprintf(b, sizeof b, v >= 99.95f ? "%.0f" : "%.1f", double(v));
    return b;
}

std::string upper(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'a' && c <= 'z')
            c = char(c - 'a' + 'A');
    return out;
}

} // namespace

void perf_hud_version(const char* env, char (&out)[24]) {
    size_t n = 0;
    for (const char* c = env; c && *c && n + 1 < sizeof out; ++c)
        if ((*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || *c == '.' ||
            *c == '+' || *c == '-')
            out[n++] = *c;
    out[n] = 0;
}

PerfHudLevel perf_hud_level(std::string_view name) {
    for (PerfHudLevel l : {PerfHudLevel::Fps, PerfHudLevel::Frame, PerfHudLevel::Full, PerfHudLevel::Bar})
        if (name == perf_hud_level_name(l))
            return l;
    return PerfHudLevel::Off;
}

const char* perf_hud_level_name(PerfHudLevel level) {
    switch (level) {
    case PerfHudLevel::Fps:
        return "fps";
    case PerfHudLevel::Frame:
        return "frame";
    case PerfHudLevel::Full:
        return "full";
    case PerfHudLevel::Bar:
        return "bar";
    case PerfHudLevel::Off:
        break;
    }
    return "off";
}

// The bar comes first, then each press shows more: the frame rate in a corner, the timing panel, everything. The
// bar's number is the highest (it came last), so the order is spelled out.
PerfHudLevel next_perf_hud_level(PerfHudLevel level) {
    switch (level) {
    case PerfHudLevel::Off:
        return PerfHudLevel::Bar;
    case PerfHudLevel::Bar:
        return PerfHudLevel::Fps;
    case PerfHudLevel::Fps:
        return PerfHudLevel::Frame;
    case PerfHudLevel::Frame:
        return PerfHudLevel::Full;
    case PerfHudLevel::Full:
        break;
    }
    return PerfHudLevel::Off;
}

PerfHudCorner perf_hud_corner(std::string_view name) {
    return name == "top-right"      ? PerfHudCorner::TopRight
           : name == "bottom-left"  ? PerfHudCorner::BottomLeft
           : name == "bottom-right" ? PerfHudCorner::BottomRight
                                    : PerfHudCorner::TopLeft;
}

PerfHud::PerfHud() : frames_(kFrames), atlas_(&hud_atlas(0)) {
    quads_.reserve(4096);
}

void PerfHud::frame(uint64_t now_ns, const PerfHudStats& stats) {
    latest_ = stats;
    if (last_ns_ && now_ns > last_ns_) {
        Frame& f = frames_[head_];
        f.end_ns = now_ns;
        f.ns = uint32_t(std::min<uint64_t>(now_ns - last_ns_, 4'000'000'000ull));
        f.presented = std::max(1u, stats.presented);
        head_ = (head_ + 1) % kFrames;
        count_ = std::min(count_ + 1, kFrames);
        sum_draws_ += stats.draws;
        sum_dispatches_ += stats.dispatches;
        sum_lists_ += stats.lists;
        ++sum_frames_;
        if (column_slice_ns_)
            columns_add(f);
    }
    last_ns_ = now_ns;
    if (!refreshed_ns_ || now_ns - refreshed_ns_ >= kRefreshNs)
        refresh(now_ns);
}

void PerfHud::refresh(uint64_t now_ns) {
    Shown s = shown_;
    s.stats = latest_;
    // The window's frame times, and the rates over the last half second (at least two frames). A frame time is the
    // time a picture is on screen: a rendered frame's, shared among the pictures frame generation made of it.
    scratch_.clear();
    uint64_t recent_ns = 0, recent_frames = 0, recent_presented = 0;
    for (uint32_t i = 0; i < count_; ++i) {
        const Frame& f = frames_[(head_ + kFrames - 1 - i) % kFrames];
        if (now_ns - f.end_ns >= kWindowNs)
            break;
        scratch_.push_back(float(f.ns) * 1e-6f / float(f.presented));
        if (recent_ns < 500'000'000ull || recent_frames < 2) {
            recent_ns += f.ns;
            ++recent_frames;
            recent_presented += f.presented;
        }
    }
    if (recent_ns) {
        s.rendered_fps = float(double(recent_frames) * 1e9 / double(recent_ns));
        s.fps = float(double(recent_presented) * 1e9 / double(recent_ns));
        s.frame_ms = float(double(recent_ns) * 1e-6 / double(recent_presented));
        s.rendered_ms = float(double(recent_ns) * 1e-6 / double(recent_frames));
    } else {
        s.rendered_fps = s.fps = s.frame_ms = s.rendered_ms = 0;
    }
    if (!scratch_.empty()) {
        std::sort(scratch_.begin(), scratch_.end());
        const size_t n = scratch_.size();
        auto at = [&](double q) { return scratch_[std::min(n - 1, size_t(q * double(n)))]; };
        s.p50_ms = at(0.50);
        s.p95_ms = at(0.95);
        s.p99_ms = at(0.99);
        s.max_ms = scratch_[n - 1];
        s.low_fps = s.p99_ms > 0 ? 1000.0f / s.p99_ms : 0;
        // The ceiling rises as soon as the frames need it and falls only once they are well clear of the lower one,
        // so a rate on the edge of two scales does not make the graph jump.
        const float rise = ceiling_for(s.p95_ms * 1.15f), fall = ceiling_for(s.p95_ms * 1.4f);
        s.ceiling_ms = (s.ceiling_ms <= 0 || rise > s.ceiling_ms) ? rise : std::min(s.ceiling_ms, fall);
    } else {
        s.p50_ms = s.p95_ms = s.p99_ms = s.max_ms = s.low_fps = 0;
        s.ceiling_ms = kCeilings[2];
    }
    if (sum_frames_) {
        s.draws = float(double(sum_draws_) / double(sum_frames_));
        s.dispatches = float(double(sum_dispatches_) / double(sum_frames_));
        s.lists = float(double(sum_lists_) / double(sum_frames_));
        sum_draws_ = sum_dispatches_ = sum_lists_ = sum_frames_ = 0;
    }
    // The running counts as rates, over a second or more.
    if (!rate_ns_) {
        rate_ns_ = now_ns;
        rate_pipelines_ = latest_.pipelines_built;
        rate_io_ = latest_.io_bytes;
        rate_hits_ = latest_.cache_hits;
        rate_misses_ = latest_.cache_misses;
        rate_hit_bytes_ = latest_.cache_hit_bytes;
    } else if (now_ns - rate_ns_ >= 1'000'000'000ull) {
        const double seconds = double(now_ns - rate_ns_) * 1e-9;
        auto rate = [&](uint64_t now, uint64_t before) {
            return (now == PerfHudStats::kUnknown || before == PerfHudStats::kUnknown || now < before)
                       ? 0.0
                       : double(now - before) / seconds;
        };
        s.pipelines_per_s = float(rate(latest_.pipelines_built, rate_pipelines_));
        s.io_mb_per_s = float(rate(latest_.io_bytes, rate_io_) / (1024.0 * 1024.0));
        s.cache_mb_per_s = float(rate(latest_.cache_hit_bytes, rate_hit_bytes_) / (1024.0 * 1024.0));
        const uint64_t hits = latest_.cache_hits >= rate_hits_ ? latest_.cache_hits - rate_hits_ : 0;
        const uint64_t misses = latest_.cache_misses >= rate_misses_ ? latest_.cache_misses - rate_misses_ : 0;
        s.cache_hit_pct = hits + misses ? float(100.0 * double(hits) / double(hits + misses)) : -1.0f;
        rate_ns_ = now_ns;
        rate_pipelines_ = latest_.pipelines_built;
        rate_io_ = latest_.io_bytes;
        rate_hits_ = latest_.cache_hits;
        rate_misses_ = latest_.cache_misses;
        rate_hit_bytes_ = latest_.cache_hit_bytes;
    }
    s.render_scale = 0;
    if (const PerfHudStats& t = s.stats; t.render_w && t.render_h && t.output_w && t.output_h)
        s.render_scale =
            float(std::sqrt(double(t.render_w) * double(t.render_h) / (double(t.output_w) * double(t.output_h))));
    s.bound = Shown::Bound::Unknown;
    if (const float interval = s.rendered_ms; interval > 0) {
        const PerfHudStats& t = s.stats;
        if (t.gpu_ms >= kGpuBound * interval)
            s.bound = Shown::Bound::Gpu;
        else if (std::max(t.game_ms, t.render_ms) >= kCpuBound * interval)
            s.bound = t.game_ms >= t.render_ms ? Shown::Bound::Game : Shown::Bound::Render;
        else if (t.pacing_ms >= kPacedBound * interval)
            s.bound = Shown::Bound::Paced;
    }
    shown_ = s;
    refreshed_ns_ = now_ns;
    ++refreshes_;
}

// ---------------------------------------------------------------- drawing

int PerfHud::px(float units) const {
    return int(std::lround(double(units) * double(atlas_->scale_milli) / 1000.0));
}

void PerfHud::rect(int x, int y, int w, int h, HudColour c) {
    if (w <= 0 || h <= 0)
        return;
    PerfHudQuad q;
    q.x = int16_t(x);
    q.y = int16_t(y);
    q.w = uint16_t(w);
    q.h = uint16_t(h);
    q.r = c.r, q.g = c.g, q.b = c.b, q.a = c.a;
    quads_.push_back(q);
}

// A part of the atlas as it is: w x h texels from (u, v), in a colour.
void PerfHud::mask(int x, int y, int w, int h, int u, int v, HudColour c) {
    if (w <= 0 || h <= 0)
        return;
    PerfHudQuad q;
    q.x = int16_t(x);
    q.y = int16_t(y);
    q.w = uint16_t(w);
    q.h = uint16_t(h);
    q.u = uint16_t(u);
    q.v = uint16_t(v);
    q.r = c.r, q.g = c.g, q.b = c.b, q.a = c.a;
    quads_.push_back(q);
}

// The corners are the disc's quarters. Square where the rectangle is smaller than the disc.
void PerfHud::round_rect(int x, int y, int w, int h, char disc, HudColour c) {
    const HudGlyph& g = atlas_->glyph(HudFont::Shape, uint32_t(disc));
    const int r = g.w / 2;
    if (!g.present || !r || w < 2 * r || h < 2 * r) {
        rect(x, y, w, h, c);
        return;
    }
    rect(x, y + r, w, h - 2 * r, c);
    rect(x + r, y, w - 2 * r, r, c);
    rect(x + r, y + h - r, w - 2 * r, r, c);
    for (int i = 0; i < 4; ++i)
        mask(x + (i & 1 ? w - r : 0), y + (i & 2 ? h - r : 0), r, r, g.x + (i & 1 ? r : 0), g.y + (i & 2 ? r : 0), c);
}

void PerfHud::round_frame(int x, int y, int w, int h, char ring, HudColour c) {
    const HudGlyph& g = atlas_->glyph(HudFont::Shape, uint32_t(ring));
    const int hair = std::max(1, px(1)), r = g.present && w >= g.w && h >= g.h ? g.w / 2 : 0, in = r ? r : hair;
    rect(x + r, y, w - 2 * r, hair, c);
    rect(x + r, y + h - hair, w - 2 * r, hair, c);
    rect(x, y + in, hair, h - 2 * in, c);
    rect(x + w - hair, y + in, hair, h - 2 * in, c);
    for (int i = 0; r && i < 4; ++i)
        mask(x + (i & 1 ? w - r : 0), y + (i & 2 ? h - r : 0), r, r, g.x + (i & 1 ? r : 0), g.y + (i & 2 ? r : 0), c);
}

// A bar h high (the disc's height) with the disc's halves as its ends; one shorter than the disc is its left part.
void PerfHud::pill(int x, int y, int w, int h, char disc, HudColour c) {
    const HudGlyph& g = atlas_->glyph(HudFont::Shape, uint32_t(disc));
    if (w <= 0)
        return;
    if (!g.present || g.h != h) {
        rect(x, y, w, h, c);
        return;
    }
    const int r = g.w / 2;
    if (w < 2 * r) {
        mask(x, y, w, h, g.x, g.y, c);
        return;
    }
    mask(x, y, r, h, g.x, g.y, c);
    rect(x + r, y, w - 2 * r, h, c);
    mask(x + w - r, y, r, h, g.x + r, g.y, c);
}

void PerfHud::glass(int x, int y, int w, int h, char disc, char ring) {
    round_rect(x, y, w, h, disc, kPanel);
    chrome_fill_ = quads_.size();
    round_frame(x, y, w, h, ring, kHair);
    chrome_hair_ = quads_.size();
    chrome_line_ = quads_.size();
}

int PerfHud::caps_tracking() const {
    return int(std::lround(11.0 * 0.09 * 64.0 * double(atlas_->scale_milli) / 1000.0));
}

int PerfHud::text_width(HudFont font, std::string_view s, int tracking_64) const {
    int pen = 0, glyphs = 0;
    for (size_t i = 0; i < s.size(); ++glyphs)
        pen += atlas_->glyph(font, next_code_point(s, i)).advance_64 + tracking_64;
    return glyphs ? (pen - tracking_64 + 32) >> 6 : 0;
}

// Each glyph alone, on a pen kept in 1/64 pixel and snapped to a pixel per glyph (the atlas is copied, not filtered).
int PerfHud::text(int x, int baseline, HudFont font, std::string_view s, HudColour c, Align align, int tracking_64) {
    const int width = text_width(font, s, tracking_64);
    int pen = (align == Align::Right ? x - width : x) * 64;
    for (size_t i = 0; i < s.size();) {
        const HudGlyph& g = atlas_->glyph(font, next_code_point(s, i));
        if (g.w && g.h) {
            PerfHudQuad q;
            q.x = int16_t(((pen + 32) >> 6) + g.left);
            q.y = int16_t(baseline + g.top);
            q.w = g.w;
            q.h = g.h;
            q.u = g.x;
            q.v = g.y;
            q.r = c.r, q.g = c.g, q.b = c.b, q.a = c.a;
            quads_.push_back(q);
        }
        pen += g.advance_64 + tracking_64;
    }
    return width;
}

std::span<const PerfHudQuad> PerfHud::build(PerfHudLevel level, uint32_t width, uint32_t height, PerfHudCorner corner,
                                            uint32_t transparency) {
    if (level == PerfHudLevel::Off) {
        bounds_ = {};
        built_level_ = PerfHudLevel::Off; // the next level is laid out afresh
        return {};
    }
    atlas_ = &hud_atlas_for_rows(height);
    if (level != built_level_ || width != built_w_ || height != built_h_ || refreshes_ != built_refresh_ ||
        corner != corner_) {
        corner_ = corner;
        quads_.clear();
        graph_w_ = frame_right_ = 0;
        layout(level, width, height);
        if (!graph_w_) {
            columns_.clear();
            column_slice_ns_ = 0;
        }
        static_quads_ = quads_.size();
        built_level_ = level;
        built_w_ = width;
        built_h_ = height;
        built_refresh_ = refreshes_;
    }
    quads_.resize(static_quads_);
    if (quads_.empty())
        return {};
    // The background's alpha is the setting's, set outright (the layout is kept between refreshes). The type, the
    // graph and the bars are left as they are.
    // The outline and the coloured line are whole up to the default 10% and go with the glass from there.
    const uint32_t opacity = 100 - std::min(transparency, 100u), edge = std::min(opacity, 90u);
    const auto fill = uint8_t((255 * opacity + 50) / 100), hairline = uint8_t((kHair.a * edge + 45) / 90),
               line = uint8_t((255 * edge + 45) / 90);
    for (size_t i = 0; i < chrome_fill_; ++i)
        quads_[i].a = fill;
    for (size_t i = chrome_fill_; i < chrome_hair_; ++i)
        quads_[i].a = hairline;
    for (size_t i = chrome_hair_; i < chrome_line_; ++i)
        quads_[i].a = line;
    if (graph_w_)
        graph();
    if (frame_right_)
        frame_number();
    return quads_;
}

int PerfHud::notice_offset(PerfHudCorner corner, uint32_t height) const {
    if (!bounds_.w)
        return 0;
    const int gap = int(std::max<uint32_t>(4, height / 135));
    if (!bar_)
        return bounds_.h + gap; // past the panel, which is in the notice's corner
    // The bar is flush with the top; the notice starts a margin in from its corner's edge.
    const bool at_bottom = corner == PerfHudCorner::BottomLeft || corner == PerfHudCorner::BottomRight;
    return at_bottom ? 0 : std::max(0, bounds_.h + gap - px(24));
}

// What every other picture of this PerfHud (the menu, the notice, a panel) starts from: build() lays out again after.
void PerfHud::reset() {
    built_level_ = PerfHudLevel::Off;
    quads_.clear();
    static_quads_ = chrome_fill_ = chrome_hair_ = chrome_line_ = 0;
    graph_w_ = frame_right_ = 0;
    bounds_ = {};
}

std::span<const PerfHudQuad> PerfHud::menu(std::string_view lines, uint32_t width, uint32_t height) {
    reset();
    if (lines.empty() || width < 320 || height < 240) return {};
    atlas_ = &hud_atlas_for_rows(height);
    const int pad = px(15), row = px(22);
    const int count = 1 + int(std::count(lines.begin(), lines.end(), '\n'));
    if (count > 32 || row * count + 2 * pad > int(height)) return {};
    const int w = std::min(px(610), int(width) - 2 * pad), h = row * count + 2 * pad;
    const int x = (int(width) - w) / 2, y = (int(height) - h) / 2;
    round_rect(x, y, w, h, 'e', HudColour{kPanel.r, kPanel.g, kPanel.b, 245});
    round_frame(x, y, w, h, 'E', kHair);
    for (int i = 0; i < count; ++i) {
        const auto end = lines.find('\n');
        auto line = lines.substr(0, end);
        if (end != std::string_view::npos) lines.remove_prefix(end + 1);
        const int top = y + pad + i * row;
        const bool selected = line.starts_with('>');
        if (selected) {
            line.remove_prefix(1);
            rect(x + pad / 2, top, w - pad, row, kChosen);
            rect(x + pad / 2, top, px(3), row, kAccent);
        }
        if (line.empty()) continue;
        const auto font = selected || !i ? HudFont::Value : HudFont::Label;
        // Fit complete glyphs even at small window sizes.
        int pen = 0;
        for (size_t pos = 0; pos < line.size();) {
            const size_t start = pos;
            pen += atlas_->glyph(font, next_code_point(line, pos)).advance_64;
            if (pen > (w - 2 * pad) * 64) { line = line.substr(0, start); break; }
        }
        text(x + pad, top + px(16), font, line, !i ? kAccent : i == count - 1 ? kLabel : kText);
    }
    return quads_;
}

std::span<const PerfHudQuad> PerfHud::notice(std::string_view line, uint32_t width, uint32_t height,
                                             PerfHudCorner corner, int offset) {
    atlas_ = &hud_atlas_for_rows(height);
    reset();
    const int margin = px(24), pad = px(10), line_h = px(20);
    int text_w = 0, lines = 0;
    for (std::string_view rest = line;; ++lines) {
        const size_t nl = rest.find('\n');
        text_w = std::max(text_w, text_width(HudFont::Label, rest.substr(0, nl)));
        if (nl == std::string_view::npos)
            break;
        rest.remove_prefix(nl + 1);
    }
    ++lines;
    const int w = text_w + 2 * pad + px(16), h = px(15) + (lines - 1) * line_h + 2 * pad;
    const bool at_right = corner == PerfHudCorner::TopRight || corner == PerfHudCorner::BottomRight,
               at_bottom = corner == PerfHudCorner::BottomLeft || corner == PerfHudCorner::BottomRight;
    const int x = at_right ? int(width) - w - margin : margin;
    const int y = at_bottom ? int(height) - h - margin - offset : margin + offset;
    if (x < 0 || y < 0 || x + w > int(width) || y + h > int(height))
        return {};
    glass(x, y, w, h, 'd', 'D');
    const int dot = atlas_->glyph(HudFont::Shape, 'b').h; // the amber mark of work under way, at the first line
    pill(x + pad + px(1), y + pad + (px(15) - dot) / 2, dot, dot, 'b', kWarn);
    int base = y + pad + px(12);
    for (std::string_view rest = line;; base += line_h) {
        const size_t nl = rest.find('\n');
        text(x + pad + px(16), base, HudFont::Label, rest.substr(0, nl), kText);
        if (nl == std::string_view::npos)
            break;
        rest.remove_prefix(nl + 1);
    }
    return quads_;
}

std::span<const PerfHudQuad> PerfHud::panel(std::string_view title, std::span<const HudRow> rows, uint32_t width,
                                            uint32_t height, PerfHudCorner corner, bool centred,
                                            std::span<const std::string> tabs, int current_tab) {
    atlas_ = &hud_atlas_for_rows(height);
    reset();
    const int margin = px(24), pad = px(16), hair = std::max(1, px(1)), row = px(22), gap = px(28);
    const int caps_track = caps_tracking();
    int label_w = 0, value_w = 0;
    for (const HudRow& r : rows) {
        label_w = std::max(label_w, text_width(HudFont::Label, r.label));
        if (r.style != 2)
            value_w = std::max(value_w, text_width(HudFont::Value, r.value));
    }
    const int title_w = px(9) + text_width(HudFont::Caps, title, caps_track);
    // The page strip: each label with room on both sides, a small gap between them. Its width does not depend on
    // the current tab, so the panel keeps its width when the page changes.
    const int tab_pad = px(8), tab_gap = px(4), tab_row = tabs.empty() ? 0 : row + px(8);
    int tabs_w = 0;
    for (const std::string& t : tabs)
        tabs_w += (tabs_w ? tab_gap : 0) + text_width(HudFont::Label, t) + 2 * tab_pad;
    const int inner = std::max({title_w, label_w + gap + value_w, tabs_w});
    const int w = inner + 2 * pad, h = 2 * pad + px(18) + px(10) + tab_row + int(rows.size()) * row;
    const bool at_right = corner == PerfHudCorner::TopRight || corner == PerfHudCorner::BottomRight,
               at_bottom = corner == PerfHudCorner::BottomLeft || corner == PerfHudCorner::BottomRight;
    const int x = centred ? (int(width) - w) / 2 : at_right ? int(width) - w - margin : margin;
    const int y = centred ? (int(height) - h) / 2 : at_bottom ? int(height) - h - margin : margin;
    if (x < 0 || y < 0 || x + w > int(width) || y + h > int(height))
        return {};
    glass(x, y, w, h, 'e', 'E');
    int yy = y + pad + px(12);
    rect(x + pad, yy - px(9), px(3), px(10), kAccent);
    text(x + pad + px(9), yy, HudFont::Caps, title, kText, Align::Left, caps_track);
    yy += px(8);
    rect(x + pad, yy, inner, hair, kRule);
    yy += px(10);
    if (!tabs.empty()) {
        int tx = x + pad;
        for (size_t i = 0; i < tabs.size(); ++i) {
            const int tw = text_width(HudFont::Label, tabs[i]) + 2 * tab_pad;
            const bool current = int(i) == current_tab;
            if (current)
                round_rect(tx, yy + px(1), tw, row - px(2), 'c', kChosen);
            text(tx + tab_pad, yy + px(15), HudFont::Label, tabs[i], current ? kText : kLabel);
            tx += tw + tab_gap;
        }
        yy += tab_row;
    }
    for (const HudRow& r : rows) {
        const int base = yy + px(15);
        if (r.style == 1) {
            round_rect(x + pad - px(8), yy + px(1), inner + px(16), row - px(2), 'c', kTrack);
            rect(x + pad - px(8), yy + px(5), px(3), row - px(10), kAccent);
        }
        const HudColour lc = r.style == 1 ? kText : r.style == 2 ? kDim : kLabel;
        text(x + pad, base, HudFont::Label, r.label, lc);
        if (r.style != 2)
            text(x + pad + inner, base, HudFont::Value, r.value, r.style == 3 ? kWarn : r.style == 1 ? kAccent : kText,
                 Align::Right);
        yy += row;
    }
    return quads_;
}

void PerfHud::layout(PerfHudLevel level, uint32_t width, uint32_t height) {
    bounds_ = {};
    bar_ = false;
    chrome_fill_ = chrome_hair_ = chrome_line_ = 0;
    guides_.clear();
    footer_.clear();
    card_row_.clear();
    bar_items_.clear();
    if (level == PerfHudLevel::Bar)
        layout_bar(width, height);
    else
        layout_panel(level, width, height);
    if (quads_.empty()) {
        bounds_ = {}; // the picture cannot hold this level
        chrome_fill_ = chrome_hair_ = chrome_line_ = 0;
        graph_w_ = frame_right_ = 0;
    }
}

// A panel in a corner: everything that changes only with the numbers. Lengths are in HUD units (a pixel at 1080
// rows), through px(). It is made of blocks (the head, then a section each), laid out down one column; where the
// picture is too short for that the blocks flow into as many columns as it takes, of even heights.
void PerfHud::layout_panel(PerfHudLevel level, uint32_t width, uint32_t height) {
    const Shown& s = shown_;
    const PerfHudStats& st = s.stats;
    const bool small = level == PerfHudLevel::Fps, full = level == PerfHudLevel::Full;
    const int margin = px(24), pad = px(16), pad_top = px(15), pad_bottom = px(13), hair = std::max(1, px(1));
    const int caps_track = caps_tracking();
    const int row = px(20), label_w = px(86), block_gap = px(13), column_gap = px(29);
    using enum HudFont;
    const Align R = Align::Right;
    char buf[96];

    // The head's width: the frame rate on screen (three figures; a fourth widens it), then tiles at the right, each as
    // wide as the widest it shows: under frame generation the rendered rate (always, at every level), the frame time
    // and the 1% low. The small panel is as wide as that.
    std::snprintf(buf, sizeof buf, "%.0f", double(s.fps));
    const std::string fps = buf;
    const int digit = (atlas_->glyph(Display, '0').advance_64 + 32) >> 6;
    const int fps_room = std::max(text_width(Display, fps), 3 * digit) + px(8) + text_width(Caps, "FPS", caps_track);
    auto tile_width = [&](std::string_view caption, std::string_view unit) {
        return std::max(text_width(Caps, caption, caps_track), text_width(Figure, "00.0") + text_width(Label, unit));
    };
    const int frame_tile = tile_width("FRAME", " ms"), low_tile = tile_width("1% LOW", " FPS"), tile_gap = px(18);
    const bool generating = st.frame_gen > 1 && s.rendered_fps > 0;
    const int rendered_tile = generating ? tile_width("RENDERED", " FPS") : 0;
    const int head_w = fps_room + px(20) + frame_tile + tile_gap + low_tile + (generating ? tile_gap + rendered_tile : 0);
    const int iw = small ? head_w : std::max(px(368), head_w);
    const int x0 = margin, y0 = margin, ix = x0 + pad, right = ix + iw;
    const int bar_h = std::max<int>(2, atlas_->glyph(Shape, 'b').h);
    const int bar_x = ix + label_w, bar_w = iw - label_w - px(128);
    int y = y0 + pad_top;

    struct Block {
        size_t first = 0;
        int top = 0, bottom = 0;
    };
    Block blocks[8];
    int block_count = 0;
    auto begin_block = [&] { blocks[block_count] = {quads_.size(), y, y}; };
    auto end_block = [&] {
        blocks[block_count++].bottom = y;
        y += block_gap;
    };

    // A section's head: its mark and name, a rule to the right edge, and a warning there as a tag.
    auto section = [&](std::string_view title, HudColour hue, std::string_view tag = {}, HudColour tag_colour = kWarn) {
        const int base = y + px(12);
        rect(ix, base - px(9), px(3), px(10), hue);
        const int from = ix + px(9) + text(ix + px(9), base, Caps, title, kText, Align::Left, caps_track) + px(9);
        int to = right;
        if (!tag.empty()) {
            const int tag_w = text_width(Caps, tag, caps_track) + px(14);
            round_rect(right - tag_w, base - px(12), tag_w, px(16), 'c',
                       HudColour{tag_colour.r, tag_colour.g, tag_colour.b, 46});
            text(right - px(7), base, Caps, tag, tag_colour, R, caps_track);
            to = right - tag_w - px(9);
        }
        rect(from, base - px(4), to - from, hair, kRule);
        y += px(23);
    };
    // A name, its number (and unit) at a fixed column, and a quieter note at the right edge.
    auto line = [&](std::string_view name, std::string_view value, std::string_view note = {},
                    HudColour note_colour = kDim, std::string_view unit = {}) {
        const int base = y + px(14);
        text(ix, base, Label, name, kLabel);
        const int value_w = text(ix + label_w, base, Value, value, kText);
        text(ix + label_w + value_w, base, Label, unit, kDim);
        if (!note.empty())
            text(right, base, Label, note, note_colour, R);
        y += row;
    };
    // A number and its unit ending at `at`, the unit quieter: every measured amount on the panel reads this way.
    auto amount = [&](int at, int base, std::string_view value, std::string_view unit, HudColour colour = kText) {
        const int unit_w = text(at, base, Label, unit, kDim, R);
        return unit_w + text(at - unit_w, base, Value, value, colour, R);
    };
    // A name, a bar filled to `fraction`, and its number and unit at the right edge (`at` units in from it).
    auto bar = [&](std::string_view name, float fraction, HudColour colour, std::string_view value,
                   std::string_view unit, HudColour value_colour = kText, float at = 0) {
        const int base = y + px(14), by = y + (row - bar_h + 1) / 2;
        pill(bar_x, by, bar_w, bar_h, 'b', kTrack);
        pill(bar_x, by, int(std::lround(double(bar_w) * std::clamp(double(fraction), 0.0, 1.0))), bar_h, 'b', colour);
        text(ix, base, Label, name, kLabel);
        amount(right - px(at), base, value, unit, value_colour);
        y += row;
    };
    // A tile: a name in capitals over a larger number and its unit, from `x` or ending there.
    auto tile = [&](int x, int top, Align align, std::string_view caption, std::string_view value,
                    std::string_view unit, HudColour colour = kText) {
        text(x, top + px(9), Caps, caption, kDim, align, caps_track);
        if (align == Align::Right) {
            const int unit_w = text(x, top + px(30), Label, unit, kDim, R);
            text(x - unit_w, top + px(30), Figure, value, colour, R);
        } else {
            const int value_w = text(x, top + px(30), Figure, value, colour);
            text(x + value_w, top + px(30), Label, unit, kDim);
        }
    };

    // The head: the frame rate, and its tiles.
    begin_block();
    {
        const int head = y + px(30);
        const int fps_w = text(ix - px(2), head, Display, fps, kText);
        text(ix - px(2) + fps_w + px(8), head, Caps, "FPS", kAccent, Align::Left, caps_track);
        tile(right, y, R, "1% LOW", short_number(s.low_fps), " FPS");
        tile(right - low_tile - tile_gap, y, R, "FRAME", short_number(s.frame_ms), " ms");
        if (generating) // the rate before frame generation, beside the rate on screen
            tile(right - low_tile - frame_tile - 2 * tile_gap, y, R, "RENDERED", short_number(s.rendered_fps), " FPS");
        y = head + px(2);
    }
    if (!small) {
        // The graph (its columns are drawn every frame: graph()), a gutter for its scale, then the window's
        // percentiles.
        y += px(14);
        graph_bar_ = std::max(2, int(std::lround(1.5 * double(atlas_->scale_milli) / 1000.0)));
        graph_x_ = ix;
        graph_y_ = y;
        graph_h_ = px(64);
        graph_w_ = (iw - px(30)) / graph_bar_ * graph_bar_;
        if (const size_t columns = size_t(graph_w_ / graph_bar_);
            columns != columns_.size() || column_slice_ns_ != kWindowNs / columns)
            columns_reset(columns, kWindowNs / columns);
        rect(graph_x_, graph_y_, graph_w_, graph_h_, kPlot);
        rect(graph_x_, graph_y_ + graph_h_, graph_w_, hair, kGuide);
        // Up to three lines of the scale, from the top, each named in the gutter (kept apart: over the columns).
        {
            const size_t at = quads_.size();
            const float ceiling = s.ceiling_ms > 0 ? s.ceiling_ms : kCeilings[2];
            int lines = 0;
            for (float g : kGuides) {
                if (g > ceiling * 1.001f || g <= ceiling * 0.2f || lines == 3)
                    continue;
                ++lines;
                const int ly =
                    std::max(graph_y_, graph_y_ + graph_h_ - int(std::lround(double(graph_h_) * double(g / ceiling))));
                rect(graph_x_, ly, graph_w_ + px(4), hair, kGuide);
                text(right, ly + px(4), Caps, short_number(g), kDim, R);
            }
            guides_.assign(quads_.begin() + std::ptrdiff_t(at), quads_.end());
            quads_.resize(at);
        }
        y += graph_h_ + px(9);
        const std::pair<const char*, float> stats[] = {
            {"P50", s.p50_ms}, {"P95", s.p95_ms}, {"P99", s.p99_ms}, {"MAX", s.max_ms}};
        for (int i = 0; i < 4; ++i) {
            const int cx = ix + int(std::lround(double(i) * double(iw) / 4.0));
            const int name_w = text(cx, y + px(11), Caps, stats[i].first, kDim, Align::Left, caps_track);
            text(cx + name_w + px(6), y + px(11), Value, short_number(stats[i].second), kText);
        }
        y += px(15);
    }
    end_block();

    if (!small && (st.game_ms >= 0 || st.render_ms >= 0 || st.submit_ms >= 0 || st.gpu_ms >= 0 || st.pacing_ms >= 0)) {
        begin_block();
        using Bound = Shown::Bound;
        const char* tag = s.bound == Bound::Gpu      ? "GPU BOUND"
                          : s.bound == Bound::Game   ? "CPU BOUND \xc2\xb7 GAME THREAD"
                          : s.bound == Bound::Render ? "CPU BOUND \xc2\xb7 RENDER THREAD"
                          : s.bound == Bound::Paced  ? "FRAME LIMITED"
                                                     : "";
        section("FRAME BREAKDOWN", kHueWork, tag, s.bound == Bound::Paced ? kLabel : kWarn);
        // The work of a rendered frame, on the graph's scale times the pictures made of each frame; and each part as
        // a share of the rendered frame's time.
        const float scale = (s.ceiling_ms > 0 ? s.ceiling_ms : 1.0f) *
                            (s.rendered_fps > 0 ? std::max(1.0f, std::round(s.fps / s.rendered_fps)) : 1.0f);
        auto time_row = [&](const char* name, float ms, bool bounds, HudColour colour = kHueWork) {
            if (ms < 0)
                return;
            if (s.rendered_ms > 0) {
                std::snprintf(buf, sizeof buf, "%.0f%%", double(std::min(999.0f, 100.0f * ms / s.rendered_ms)));
                text(right, y + px(14), Label, buf, kDim, R);
            }
            bar(name, ms / scale, bounds ? kWarn : colour, short_number(ms), " ms", bounds ? kWarn : kText, 44);
        };
        time_row("Game", st.game_ms, s.bound == Bound::Game);
        time_row("Render", st.render_ms, s.bound == Bound::Render);
        // The host between the game's renderer and Vulkan is what an engine calls its RHI.
        time_row("RHI", st.submit_ms, false);
        time_row("GPU", st.gpu_ms, s.bound == Bound::Gpu);
        // Presents held back for their cadence: time nothing worked in.
        time_row("Pacing", st.pacing_ms, false, kHueStorage);
        end_block();
    }

    if (full) {
        if ((st.output_w && st.output_h) || st.adapter[0]) {
            begin_block();
            section("DISPLAY", kHueDisplay);
            if (st.output_w && st.output_h) {
                std::string note;
                auto add = [&](const std::string& part) { note += (note.empty() ? "" : " \xc2\xb7 ") + part; };
                if (st.refresh_hz > 0) {
                    std::snprintf(buf, sizeof buf, "%.0f Hz", double(st.refresh_hz));
                    add(buf);
                }
                add(st.hdr ? "HDR" : "SDR");
                if (st.vrr)
                    add("VRR");
                std::snprintf(buf, sizeof buf, "%u \xc3\x97 %u", st.output_w, st.output_h);
                line("Output", buf, note);
                if (st.render_w && st.render_h) {
                    // The game's resolution, the upscaler, and the scale per axis (the screen percentage).
                    std::string how = st.upscaler;
                    if (s.render_scale > 0) {
                        std::snprintf(buf, sizeof buf, "%.0f%%", double(s.render_scale) * 100.0);
                        how += (how.empty() ? "" : " \xc2\xb7 ") + std::string(buf);
                    }
                    std::snprintf(buf, sizeof buf, "%u \xc3\x97 %u", st.render_w, st.render_h);
                    line("Render", buf, how);
                } else if (st.upscaler[0]) {
                    line("Upscaler", st.upscaler);
                }
                if (st.frame_gen > 1) {
                    // The technique and its factor; the rates are in the head.
                    std::snprintf(buf, sizeof buf, "%u\xc3\x97", st.frame_gen);
                    line("Frame Gen", buf, st.frame_gen_name);
                }
            }
            if (st.adapter[0]) {
                // The card and its driver, so a screenshot of the HUD says what it ran on. A driver given as a bare
                // number (NVIDIA's) is named; Mesa's starts with "Mesa". On its own row when both do not fit on one.
                const std::string driver = !st.driver[0] ? std::string()
                                           : (st.driver[0] >= '0' && st.driver[0] <= '9')
                                               ? "Driver " + std::string(st.driver)
                                               : std::string(st.driver);
                const bool one_row =
                    driver.empty() || text_width(Value, st.adapter) + px(12) + text_width(Label, driver) <= iw - label_w;
                line("GPU", st.adapter, one_row ? driver : std::string());
                if (!one_row)
                    line("Driver", st.driver);
                card_row_ = driver.empty() ? std::string(st.adapter) : std::string(st.adapter) + " \xc2\xb7 " + driver;
            }
            end_block();
        }
        if (st.vram_used || st.ram_used) {
            begin_block();
            // The warning a memory row is there for: the driver has paged the host's memory off the card (a stall
            // when it is next touched), or the card's use is past its budget (paging is next).
            const bool paged_out = st.vram_paged_out >= kPagedOutNamed, over = st.vram_over_budget > 0;
            section("MEMORY", kHueMemory, paged_out ? "EVICTED" : over ? "OVER BUDGET" : "");
            // GB and MB on screen are the binary ones (1024s), as games and drivers print them.
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0, kMiB = 1024.0 * 1024.0;
            const std::pair<uint64_t, HudColour> parts[] = {{st.vram_textures, kMemTextures},
                                                            {st.vram_targets, kMemTargets},
                                                            {st.vram_buffers, kMemBuffers},
                                                            {st.vram_host, kMemHost}};
            const uint64_t held = st.vram_textures + st.vram_targets + st.vram_buffers + st.vram_host;
            if (st.vram_used && st.vram_budget) {
                // One bar against the budget: the host's memory by what it is for, then what else the driver counts.
                // Its ends are round: the first and the last part take the track's.
                const int base = y + px(14), by = y + (row - bar_h + 1) / 2, r = bar_h / 2;
                pill(bar_x, by, bar_w, bar_h, 'b', kTrack);
                auto to_px = [&](uint64_t bytes) {
                    return int(std::lround(double(bar_w) * std::min(1.0, double(bytes) / double(st.vram_budget))));
                };
                const HudGlyph& disc = atlas_->glyph(Shape, 'b');
                // [from, to) of the bar in `colour`: square inside, the disc's halves at the track's ends.
                auto part = [&](int from, int to, HudColour colour) {
                    if (to <= from)
                        return;
                    if (!disc.present || disc.h != bar_h) {
                        rect(bar_x + from, by, to - from, bar_h, colour);
                        return;
                    }
                    if (from < r) {
                        mask(bar_x + from, by, std::min(to, r) - from, bar_h, disc.x + from, disc.y, colour);
                        from = std::min(to, r);
                    }
                    const int square_to = std::min(to, bar_w - r);
                    rect(bar_x + from, by, square_to - from, bar_h, colour);
                    from = std::max(from, square_to);
                    if (to > from)
                        mask(bar_x + from, by, to - from, bar_h, disc.x + r + (from - (bar_w - r)), disc.y, colour);
                };
                uint64_t upto = 0;
                for (const auto& [bytes, colour] : parts) {
                    part(to_px(upto), to_px(upto + bytes), colour);
                    upto += bytes;
                }
                if (st.vram_used > upto)
                    part(to_px(upto), to_px(st.vram_used), held ? kMemOther : kAccent);
                text(ix, base, Label, "VRAM", kLabel);
                std::snprintf(buf, sizeof buf, "%.2f / %.1f", double(st.vram_used) / kGiB,
                              double(st.vram_budget) / kGiB);
                amount(right, base, buf, " GB", over ? kWarn : kText);
                y += row;
            } else if (st.vram_used) {
                std::snprintf(buf, sizeof buf, "%.2f", double(st.vram_used) / kGiB);
                text(ix, y + px(14), Label, "VRAM", kLabel);
                amount(right, y + px(14), buf, " GB");
                y += row;
            }
            if (held) {
                // The bar's key, two to a row: a chip of the colour, the name, and gibibytes.
                const char* names[] = {"Textures", "Render Targets", "Buffers", "RHI"};
                const int cell = (iw - px(24)) / 2, chip = px(8), key_row = px(19);
                y += px(2);
                for (int i = 0; i < 4; ++i) {
                    const int cx = ix + (i % 2) * (cell + px(24)), base = y + (i / 2) * key_row + px(13);
                    round_rect(cx, base - chip - px(1), chip, chip, 'a', parts[i].second);
                    text(cx + chip + px(8), base, Label, names[i], kLabel);
                    std::snprintf(buf, sizeof buf, "%.2f", double(parts[i].first) / kGiB);
                    text(cx + cell, base, Value, buf, kText, R);
                }
                y += 2 * key_row + px(3);
            }
            auto sized = [&](std::string_view name, std::string_view value, std::string_view unit,
                             HudColour colour = kText) {
                text(ix, y + px(14), Label, name, kLabel);
                amount(right, y + px(14), value, unit, colour);
                y += row;
            };
            if (paged_out) {
                std::snprintf(buf, sizeof buf, "%.0f", double(st.vram_paged_out) / kMiB);
                sized("Evicted", buf, " MB", kWarn);
            } else if (over) {
                std::snprintf(buf, sizeof buf, "%.0f", double(st.vram_over_budget) / kMiB);
                sized("Over budget", buf, " MB", kWarn);
            }
            if (st.ram_used) {
                std::snprintf(buf, sizeof buf, "%.1f", double(st.ram_used) / kGiB);
                sized("RAM", buf, " GB");
            }
            end_block();
        }
        {
            begin_block();
            // A shader compiled while the game runs is a hitch: the section says so while any is.
            const uint64_t fresh = uint64_t(std::lround(s.pipelines_per_s));
            const bool shaders = st.pipelines != PerfHudStats::kUnknown;
            section("RENDERER", kHueRenderer, st.compiling || fresh ? "COMPILING" : "");
            const int cells = shaders ? 4 : 3;
            auto cell_x = [&](int i) { return ix + int(std::lround(double(i) * double(iw) / cells)); };
            tile(cell_x(0), y, Align::Left, "DRAW CALLS", grouped(uint64_t(std::lround(s.draws))), {});
            tile(cell_x(1), y, Align::Left, "DISPATCHES", grouped(uint64_t(std::lround(s.dispatches))), {});
            tile(cell_x(2), y, Align::Left, "CMD LISTS", grouped(uint64_t(std::lround(s.lists))), {});
            if (shaders)
                tile(cell_x(3), y, Align::Left, "SHADERS", grouped(st.pipelines), {});
            y += px(36);
            if (st.compiling || fresh) {
                std::snprintf(buf, sizeof buf, "%u", st.compiling);
                line("Building", buf, fresh ? grouped(fresh) + " compiled/s" : std::string(), kWarn, " shaders in progress");
            }
            end_block();
        }
        if (st.io_bytes != PerfHudStats::kUnknown) {
            // The host's file reads (vkx_hud_storage): what came off the disk, and what its read cache served.
            begin_block();
            section("STORAGE", kHueStorage);
            const bool hits = st.cache_limit && s.cache_hit_pct >= 0;
            const int cells = 3;
            auto cell_x = [&](int i) { return ix + int(std::lround(double(i) * double(iw) / cells)); };
            std::snprintf(buf, sizeof buf, "%.1f", double(s.io_mb_per_s));
            tile(cell_x(0), y, Align::Left, "DISK READS", buf, " MB/s");
            if (hits) {
                std::snprintf(buf, sizeof buf, "%.0f", double(s.cache_hit_pct));
                tile(cell_x(1), y, Align::Left, "CACHE HITS", buf, " %");
                std::snprintf(buf, sizeof buf, "%.1f", double(s.cache_mb_per_s));
                tile(cell_x(2), y, Align::Left, "CACHE SERVED", buf, " MB/s");
            }
            y += px(36);
            if (st.cache_limit) {
                const float fill = float(double(std::min(st.cache_used, st.cache_limit)) / double(st.cache_limit));
                std::snprintf(buf, sizeof buf, "%.1f / %.1f", double(st.cache_used) / (1u << 30),
                              double(st.cache_limit) / (1u << 30));
                bar("Read Cache", fill, kHueStorage, buf, " GB");
            }
            end_block();
        }
    }

    // The columns: as few as hold the blocks in the picture's height, then the lowest height that still takes that
    // many, so two columns end near each other. The head stays where it was laid out (first, at the top).
    const int content_top = y0 + pad_top, footer_h = small ? 0 : px(27);
    const int room = int(height) - margin - px(10) - pad_top - pad_bottom - footer_h;
    auto flow = [&](int limit, bool place) {
        int column = 0, cy = 0, tallest = 0;
        for (int i = 0; i < block_count; ++i) {
            const int h = blocks[i].bottom - blocks[i].top;
            if (cy && cy + block_gap + h > limit)
                ++column, cy = 0;
            if (cy)
                cy += block_gap;
            if (place) {
                const int dx = column * (iw + column_gap), dy = content_top + cy - blocks[i].top;
                const size_t end = i + 1 < block_count ? blocks[i + 1].first : quads_.size();
                for (size_t q = blocks[i].first; (dx || dy) && q < end; ++q)
                    quads_[q].x = int16_t(quads_[q].x + dx), quads_[q].y = int16_t(quads_[q].y + dy);
            }
            cy += h;
            tallest = std::max(tallest, cy);
        }
        return std::pair{column + 1, tallest};
    };
    int limit = room;
    const int columns = flow(room, false).first;
    if (columns > 1) {
        int total = 0;
        for (int i = 0; i < block_count; ++i)
            total += blocks[i].bottom - blocks[i].top + block_gap;
        for (limit = total / columns; limit < room && flow(limit, false).first > columns;)
            limit += px(4);
        limit = std::min(limit, room);
    }
    const int tallest = flow(limit, true).second;
    const int inner_w = columns * iw + (columns - 1) * column_gap, panel_w = inner_w + 2 * pad;
    for (int c = 1; c < columns; ++c)
        rect(ix + c * (iw + column_gap) - column_gap / 2 - hair, content_top, hair, tallest, kRule);
    y = content_top + tallest;

    if (!small) {
        // The footer: what machine and mode this is (a screenshot of the HUD should say), as far as it fits beside
        // the frame number (drawn every frame: frame_number()).
        std::string id;
        const int id_room = inner_w - text_width(Caps, "FRAME 000000", caps_track) - px(16);
        auto add = [&](std::string_view part) {
            if (part.empty())
                return;
            const std::string longer = id + (id.empty() ? "" : " \xc2\xb7 ") + upper(part);
            if (text_width(Caps, longer, caps_track) <= id_room)
                id = longer;
        };
        // The nativ64 release first, so a screenshot of the HUD says which build it is.
        if (st.version[0])
            add(std::string("v") + st.version);
        // At the Full level the DISPLAY section has the card and driver on a row of their own.
        if (!full) {
            add(st.adapter);
            add(st.upscaler);
            if (st.output_w && st.output_h) {
                std::snprintf(buf, sizeof buf, "%u \xc3\x97 %u", st.output_w, st.output_h);
                add(buf);
            }
        }
        y += px(11);
        rect(ix, y, inner_w, hair, kRule);
        text(ix, y + px(17), Caps, id, kDim, Align::Left, caps_track);
        footer_ = id;
        frame_right_ = ix + inner_w;
        frame_baseline_ = y + px(17);
        y += px(16);
    }

    const int panel_h = y + pad_bottom - y0;
    if (tallest > room || x0 + panel_w + px(8) > int(width) || y0 + panel_h + px(8) > int(height)) {
        quads_.clear(); // the picture cannot hold this level
        return;
    }
    // The glass goes under everything laid out so far.
    content_.swap(quads_);
    quads_.clear();
    glass(x0, y0, panel_w, panel_h, 'e', 'E');
    quads_.insert(quads_.end(), content_.begin(), content_.end());
    bounds_ = {x0, y0, panel_w, panel_h};

    // Laid out from the top left; another corner is that moved, with the places of what is drawn every frame.
    const bool at_right = corner_ == PerfHudCorner::TopRight || corner_ == PerfHudCorner::BottomRight,
               at_bottom = corner_ == PerfHudCorner::BottomLeft || corner_ == PerfHudCorner::BottomRight;
    const int dx = at_right ? int(width) - panel_w - 2 * x0 : 0, dy = at_bottom ? int(height) - panel_h - 2 * y0 : 0;
    if (dx || dy) {
        auto move = [&](PerfHudQuad& q) { q.x = int16_t(q.x + dx), q.y = int16_t(q.y + dy); };
        std::for_each(quads_.begin(), quads_.end(), move);
        std::for_each(guides_.begin(), guides_.end(), move);
        graph_x_ += dx, graph_y_ += dy;
        bounds_.x += dx, bounds_.y += dy;
        if (frame_right_)
            frame_right_ += dx, frame_baseline_ += dy;
    }
}

// The bar: one strip across the top of the picture, whatever the corner. Its items are a name in capitals and a
// value, spread evenly over the width; each keeps the width of the widest value it shows, so nothing moves as the
// numbers change. Where the picture is too narrow for them all, the ones a player watches least go first.
void PerfHud::layout_bar(uint32_t width, uint32_t height) {
    const Shown& s = shown_;
    const PerfHudStats& st = s.stats;
    using enum HudFont;
    const int bar_h = px(30), edge = px(18), hair = std::max(1, px(1)), base = px(20), min_gap = px(30);
    const int caps_track = caps_tracking();
    if (int(width) < 2 * edge + px(200) || int(height) < 4 * bar_h)
        return;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char buf[96];

    struct Item {
        enum Kind : uint8_t { Pair, Lead, Graph } kind = Pair;
        int rank = 0;            // the highest goes first when the bar is too narrow
        const char* label = "";  // capitals: before the value, or after it (Lead)
        std::string value, unit; // the value, and quieter words after it
        const char* sample = ""; // the widest value it shows: the item's width
        HudColour hue = kDim, colour = kText;
        int w = 0, label_w = 0, value_w = 0;
    };
    Item items[20];
    int count = 0;
    auto add = [&](int rank, const char* label, std::string value, std::string unit, const char* sample, HudColour hue,
                   HudColour colour = kText) -> Item& {
        Item& it = items[count++];
        it.rank = rank, it.label = label, it.value = std::move(value), it.unit = std::move(unit), it.sample = sample;
        it.hue = hue, it.colour = colour;
        return it;
    };
    using Bound = Shown::Bound;
    const bool paged_out = st.vram_paged_out >= kPagedOutNamed, over = st.vram_over_budget > 0;

    std::snprintf(buf, sizeof buf, "%.0f", double(s.fps));
    add(0, "FPS", buf, {}, "000", kHueTiming).kind = Item::Lead;
    if (st.frame_gen > 1 && s.rendered_fps > 0) // the rate before frame generation, beside the rate on screen
        add(1, "RENDERED", short_number(s.rendered_fps), {}, "00.0", kHueTiming);
    add(1, "FRAME", short_number(s.frame_ms), " ms", "00.0", kHueTiming);
    add(2, "1% LOW", short_number(s.low_fps), {}, "00.0", kHueTiming);
    add(5, "GRAPH", {}, {}, "", kHueTiming).kind = Item::Graph;
    if (st.gpu_ms >= 0)
        add(4, "GPU", short_number(st.gpu_ms), " ms", "00.0", kHueWork, s.bound == Bound::Gpu ? kWarn : kText);
    if (st.game_ms >= 0)
        add(9, "GAME", short_number(st.game_ms), " ms", "00.0", kHueWork, s.bound == Bound::Game ? kWarn : kText);
    if (st.render_ms >= 0)
        add(10, "RENDER", short_number(st.render_ms), " ms", "00.0", kHueWork,
            s.bound == Bound::Render ? kWarn : kText);
    if (st.vram_used) {
        if (st.vram_budget)
            std::snprintf(buf, sizeof buf, "%.2f / %.1f", double(st.vram_used) / kGiB, double(st.vram_budget) / kGiB);
        else
            std::snprintf(buf, sizeof buf, "%.2f", double(st.vram_used) / kGiB);
        add(3, "VRAM", buf, " GB", st.vram_budget ? "00.00 / 00.0" : "00.00", kHueMemory,
            paged_out || over ? kWarn : kText);
    }
    if (st.ram_used) {
        std::snprintf(buf, sizeof buf, "%.1f", double(st.ram_used) / kGiB);
        add(6, "RAM", buf, " GB", "00.0", kHueMemory);
    }
    if (st.upscaler[0] || s.render_scale > 0) {
        std::string scale;
        if (s.render_scale > 0) {
            std::snprintf(buf, sizeof buf, "%s%.0f%%", st.upscaler[0] ? " " : "", double(s.render_scale) * 100.0);
            scale = buf;
        }
        if (st.upscaler[0])
            add(7, "UPSCALER", st.upscaler, scale, "", kHueDisplay);
        else
            add(7, "RENDER SCALE", scale, {}, "000%", kHueDisplay);
    }
    if (st.frame_gen > 1) {
        std::snprintf(buf, sizeof buf, "%u\xc3\x97", st.frame_gen);
        add(8, "FRAME GEN", buf, st.frame_gen_name[0] ? " " + std::string(st.frame_gen_name) : std::string(), "",
            kHueDisplay);
    }
    if (st.output_w && st.output_h) {
        std::snprintf(buf, sizeof buf, "%u \xc3\x97 %u", st.output_w, st.output_h);
        std::string mode;
        if (st.refresh_hz > 0) {
            char hz[24];
            std::snprintf(hz, sizeof hz, " %.0f Hz", double(st.refresh_hz));
            mode = hz;
        }
        mode += st.hdr ? " HDR" : " SDR";
        if (st.vrr)
            mode += " VRR";
        add(11, "OUTPUT", buf, mode, "", kHueDisplay);
    }
    if (st.adapter[0])
        add(15, "CARD", st.adapter, {}, "", kHueDisplay);
    add(12, "DRAWS", grouped(uint64_t(std::lround(s.draws))), {}, "00,000", kHueRenderer);
    if (st.pipelines != PerfHudStats::kUnknown)
        add(14, "SHADERS", grouped(st.pipelines), {}, "000,000", kHueRenderer,
            st.compiling || s.pipelines_per_s >= 0.5f ? kWarn : kText);
    if (st.io_bytes != PerfHudStats::kUnknown) {
        std::snprintf(buf, sizeof buf, "%.1f", double(s.io_mb_per_s));
        add(13, "DISK", buf, " MB/s", "000.0", kHueStorage);
    }
    std::string version;
    if (st.version[0])
        version = upper(std::string("v") + st.version);

    // Widths, and what the bar holds: its width less the edges, with at least min_gap between neighbours.
    const int graph_bar = std::max(2, int(std::lround(1.5 * double(atlas_->scale_milli) / 1000.0)));
    for (int i = 0; i < count; ++i) {
        Item& it = items[i];
        if (it.kind == Item::Graph) {
            it.w = px(126) / graph_bar * graph_bar;
            continue;
        }
        const HudFont font = it.kind == Item::Lead ? Figure : Value;
        it.label_w = text_width(Caps, it.label, caps_track);
        it.value_w = std::max(text_width(font, it.value), text_width(font, it.sample));
        it.w = it.label_w + px(it.kind == Item::Lead ? 6 : 8) + it.value_w + text_width(Label, it.unit);
    }
    const int version_w = version.empty() ? 0 : text_width(Caps, version, caps_track);
    const int room = int(width) - 2 * edge;
    bool with_version = version_w > 0;
    auto needed = [&] {
        int w = with_version ? version_w + min_gap : 0;
        for (int i = 0; i < count; ++i)
            w += items[i].w + (i ? min_gap : 0);
        return w;
    };
    while (needed() > room) {
        if (with_version) { // the release's name is the first to go
            with_version = false;
            continue;
        }
        if (count <= 1)
            return;
        int worst = 0;
        for (int i = 1; i < count; ++i)
            if (items[i].rank > items[worst].rank)
                worst = i;
        for (int i = worst; i + 1 < count; ++i)
            items[i] = std::move(items[i + 1]);
        --count;
    }

    // The strip (its alpha is the transparency setting's) and a hairline along its lower edge, like the panels' outline.
    rect(0, 0, int(width), bar_h, kPanel);
    chrome_fill_ = quads_.size();
    rect(0, bar_h - 1, int(width), 1, kHair);
    chrome_hair_ = chrome_line_ = quads_.size();
    bounds_ = {0, 0, int(width), bar_h};
    bar_ = true;

    // Spread: the free width shared between the gaps, a rule in the middle of each.
    const int slots = count + (with_version ? 1 : 0), free = room - (needed() - (slots - 1) * min_gap);
    int x = edge;
    for (int i = 0; i < slots; ++i) {
        if (i) {
            const int gap = int(int64_t(free) * i / (slots - 1)) - int(int64_t(free) * (i - 1) / (slots - 1));
            rect(x + gap / 2, px(9), hair, px(12), kHair);
            x += gap;
        }
        if (i == count) { // the release's name, at the right edge
            text(x, base, Caps, version, kDim, Align::Left, caps_track);
            break;
        }
        const Item& it = items[i];
        bar_items_ += it.label;
        bar_items_ += ' ';
        switch (it.kind) {
        case Item::Graph:
            graph_bar_ = graph_bar;
            graph_x_ = x;
            graph_y_ = px(7);
            graph_h_ = px(17);
            graph_w_ = it.w;
            if (const size_t columns = size_t(graph_w_ / graph_bar_);
                columns != columns_.size() || column_slice_ns_ != kWindowNs / columns)
                columns_reset(columns, kWindowNs / columns);
            rect(graph_x_, graph_y_, graph_w_, graph_h_, kPlot);
            break;
        case Item::Lead:
            text(x + it.value_w, base, Figure, it.value, it.colour, Align::Right);
            text(x + it.value_w + px(6), base, Caps, it.label, it.hue, Align::Left, caps_track);
            break;
        case Item::Pair: {
            text(x, base, Caps, it.label, it.hue, Align::Left, caps_track);
            const int vx = x + it.label_w + px(8);
            text(vx + text(vx, base, Value, it.value, it.colour), base, Label, it.unit, kDim);
            break;
        }
        }
        x += it.w;
    }
}

// The frame-time graph: time runs along x over kWindowNs, and each column is the longest frame that overlaps its
// slice of time, so a stall is as wide as it lasted. Slices are fixed in time (slice i covers [i, i + 1) slice
// lengths of the clock): the graph scrolls by whole columns and none of them shimmers. The columns are kept as frames
// come (columns_add), so a frame costs the columns it covers and drawing costs the columns shown, whatever the rate.
void PerfHud::columns_advance(uint64_t slice_index) {
    const uint64_t n = columns_.size();
    if (slice_index <= column_newest_)
        return;
    if (slice_index - column_newest_ >= n)
        std::fill(columns_.begin(), columns_.end(), 0u);
    else
        for (uint64_t i = column_newest_ + 1; i <= slice_index; ++i)
            columns_[i % n] = 0;
    column_newest_ = slice_index;
}

void PerfHud::columns_add(const Frame& f) {
    const uint64_t n = columns_.size(), last = (f.end_ns - 1) / column_slice_ns_;
    columns_advance(last);
    if (last < column_newest_ + 1 - std::min(n, column_newest_ + 1))
        return; // older than the ring holds
    const uint64_t oldest = column_newest_ + 1 - std::min(n, column_newest_ + 1);
    for (uint64_t i = std::max((f.end_ns - f.ns) / column_slice_ns_, oldest); i <= last; ++i)
        columns_[i % n] = std::max(columns_[i % n], f.ns / f.presented);
}

// The ring for a new layout, from the frames the window still holds.
void PerfHud::columns_reset(size_t columns, uint64_t slice_ns) {
    columns_.assign(columns, 0);
    column_slice_ns_ = slice_ns;
    column_newest_ = last_ns_ ? (last_ns_ - 1) / slice_ns : 0;
    for (uint32_t i = 0; i < count_; ++i) {
        const Frame& f = frames_[(head_ + kFrames - 1 - i) % kFrames];
        if (last_ns_ - f.end_ns >= kWindowNs)
            break;
        columns_add(f);
    }
}

// The graph's columns, over the plot the layout drew (the panel's, or the bar's small one).
void PerfHud::graph() {
    const size_t n = columns_.size();
    const uint64_t full_ns = uint64_t(double(shown_.ceiling_ms > 0 ? shown_.ceiling_ms : kCeilings[2]) * 1e6);
    // Rows per nanosecond in 32.32 fixed point (at most 4.3 s times 2^32 rows over a third of a frame: 64 bits hold
    // it).
    const uint64_t rows_q32 = (uint64_t(graph_h_) << 32) / std::max<uint64_t>(full_ns, 1);
    // A frame this long is drawn amber, and red (kSlowFrame, kVerySlowFrame of the window's median).
    const double median_ns = double(shown_.p50_ms) * 1e6;
    const uint32_t slow = median_ns > 0 ? uint32_t(std::min(median_ns * kSlowFrame, 4.2e9)) : UINT32_MAX,
                   very_slow = median_ns > 0 ? uint32_t(std::min(median_ns * kVerySlowFrame, 4.2e9)) : UINT32_MAX;
    const int bottom = graph_y_ + graph_h_, cap = std::max(1, px(1.5f));
    // Two rectangles a column, the translucent body under its bright cap, written in place: this runs every frame.
    const size_t base = quads_.size();
    quads_.resize(base + 2 * n);
    PerfHudQuad* out = quads_.data() + base;
    const size_t shown = size_t(std::min<uint64_t>(n, column_newest_ + 1));
    size_t slot = size_t(column_newest_ % n);
    int x = graph_x_ + int(n - 1) * graph_bar_;
    for (size_t i = 0; i < shown;
         ++i, x -= graph_bar_, slot = slot ? slot - 1 : n - 1) { // from the newest, at the right
        const uint32_t ns = columns_[slot];
        if (!ns)
            continue;
        const int h = std::clamp(int((uint64_t(ns) * rows_q32 + (1ull << 31)) >> 32), 1, graph_h_);
        const HudColour c = ns > very_slow ? kBad : ns > slow ? kWarn : kAccent;
        PerfHudQuad q;
        q.x = int16_t(x);
        q.y = int16_t(bottom - h);
        q.w = uint16_t(graph_bar_);
        q.h = uint16_t(h);
        q.r = c.r, q.g = c.g, q.b = c.b, q.a = kBarBodyAlpha;
        out[0] = q;
        q.h = uint16_t(std::min(cap, h));
        q.a = c.a;
        out[1] = q;
        out += 2;
    }
    quads_.resize(size_t(out - quads_.data()));
    quads_.insert(quads_.end(), guides_.begin(), guides_.end());
}

void PerfHud::frame_number() {
    // "FRAME 021650": six figures, more when the run is that long.
    char buf[40] = "FRAME ";
    char digits[24];
    int n = 0;
    for (uint64_t v = latest_.frame; v || n < 6; v /= 10)
        digits[n++] = char('0' + v % 10);
    size_t at = 6;
    while (n)
        buf[at++] = digits[--n];
    text(frame_right_, frame_baseline_, HudFont::Caps, std::string_view(buf, at), kDim, Align::Right, caps_tracking());
}

} // namespace host::gfx
