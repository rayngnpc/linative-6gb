// The host's interface over the game (vkx.h 0.55, vkx_ui_*): a Dear ImGui context of vkx's, a frame of it at each
// present on the presenting thread, built by the host's frame callback through a draw table laid out as VISE's
// vise_luau_ui_bridge_v1, and drawn on the card by host/gfx/ui_draw.cpp. The table's functions follow VISE's own
// ImGui bridge (core/src/dx12_imgui_overlay.cpp, MIT); its theme is VISE's.

#include "vkx_ui.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "imgui.h"

// stb_image 2.30 (third_party/stb, public domain), for draw_image's pictures: four formats, from memory, private here.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS 4096
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#include "../third_party/stb/stb_image.h"
#pragma GCC diagnostic pop
#include "runlog.h"
#include "vkx.h"

namespace vkx_ui {
void assert_failed(const char* expr, const char* file, int line) {
    static std::atomic<int> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) < 8) {
        const char* base = std::strrchr(file, '/');
        host::app::runlog_line(true, "vkx: interface: ImGui check failed: %s (%s:%d)", expr, base ? base + 1 : file,
                               line);
    }
}
} // namespace vkx_ui

namespace {

constexpr uint32_t kFontTexture = 1; // the font atlas; canvases count up from 2
constexpr uint32_t kMaxCanvases = 64;
constexpr uint32_t kMaxCanvasSide = 4096;
constexpr size_t kMaxEvents = 4096;

// Any thread.
std::mutex g_mu;
VkxUiFrameFn g_frame = nullptr;
void* g_user = nullptr;
std::vector<VkxUiEvent> g_events;
std::atomic<int32_t> g_capture{0};
std::string g_asset_root; // absolute, or empty

// The presenting thread only.
ImGuiContext* g_ctx = nullptr;
bool g_in_frame = false;
uint64_t g_last_ns = 0;
float g_width = 0.0f, g_height = 0.0f;
float g_scale = 0.0f; // the font and style scale the atlas was built for
bool g_fonts_dirty = true;
std::vector<uint8_t> g_font_rgba;
uint32_t g_font_w = 0, g_font_h = 0;
uint64_t g_font_generation = 0;
struct FontWanted {
    uint32_t id;
    std::string path;
    float size;
    ImFont* font = nullptr;
};
std::vector<FontWanted> g_fonts;
uint32_t g_next_font = 1;
struct Canvas {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgba;
    uint64_t generation = 1;
};
std::unordered_map<uint32_t, Canvas> g_canvases;
uint32_t g_next_canvas = 2;
// Pictures from files (draw_image): by their full path, a texture among the canvases (0: could not be read, asked
// again after a while). Their ids are not canvases a script can update or destroy.
struct Picture {
    uint32_t id = 0;
    uint64_t retry_ns = 0;
};
std::unordered_map<std::string, Picture> g_pictures;
std::unordered_set<uint32_t> g_picture_ids;
constexpr size_t kMaxPictures = 32;
constexpr uint32_t kMaxPictureSide = 4096;
constexpr uint64_t kMaxPictureFileBytes = 64ull * 1024 * 1024;
constexpr uint64_t kPictureRetryNs = 2'000'000'000ull;
// All pictures together, kept on the card: 128 MiB of RGBA.
constexpr uint64_t kMaxPicturePixels = 32ull * 1024 * 1024;
uint64_t g_picture_pixels = 0;
int g_colour_depth = 0, g_font_depth = 0, g_clip_depth = 0;
host::gfx::UiFrame g_out;

uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

ImTextureID texture_id(uint32_t id) {
    return ImTextureID(id);
}

void apply_theme(float scale) {
    ImGuiStyle& style = ImGui::GetStyle();
    style = ImGuiStyle();
    ImGui::StyleColorsDark(&style);
    style.WindowRounding = 6.0f;
    style.ChildRounding = 4.0f;
    style.FrameRounding = 4.0f;
    style.PopupRounding = 4.0f;
    style.ScrollbarRounding = 4.0f;
    style.GrabRounding = 3.0f;
    style.TabRounding = 4.0f;
    style.WindowBorderSize = 1.0f;
    style.FrameBorderSize = 0.0f;
    style.WindowPadding = ImVec2(12.0f, 10.0f);
    style.FramePadding = ImVec2(8.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);
    ImVec4* c = style.Colors;
    c[ImGuiCol_Text] = ImVec4(0.93f, 0.95f, 0.98f, 1.00f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.52f, 0.56f, 0.64f, 1.00f);
    c[ImGuiCol_WindowBg] = ImVec4(0.08f, 0.09f, 0.12f, 0.94f);
    c[ImGuiCol_ChildBg] = ImVec4(0.10f, 0.12f, 0.16f, 0.88f);
    c[ImGuiCol_PopupBg] = ImVec4(0.09f, 0.10f, 0.14f, 0.96f);
    c[ImGuiCol_Border] = ImVec4(0.22f, 0.27f, 0.36f, 0.72f);
    c[ImGuiCol_FrameBg] = ImVec4(0.14f, 0.17f, 0.23f, 1.00f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.20f, 0.25f, 0.34f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.24f, 0.32f, 0.45f, 1.00f);
    c[ImGuiCol_TitleBg] = ImVec4(0.07f, 0.08f, 0.11f, 1.00f);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.11f, 0.15f, 0.22f, 1.00f);
    c[ImGuiCol_TitleBgCollapsed] = ImVec4(0.07f, 0.08f, 0.11f, 0.85f);
    c[ImGuiCol_Header] = ImVec4(0.18f, 0.29f, 0.46f, 0.75f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.24f, 0.41f, 0.66f, 0.88f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.28f, 0.48f, 0.78f, 1.00f);
    c[ImGuiCol_Button] = ImVec4(0.18f, 0.28f, 0.44f, 0.90f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.25f, 0.42f, 0.68f, 1.00f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.30f, 0.51f, 0.82f, 1.00f);
    c[ImGuiCol_Tab] = ImVec4(0.11f, 0.14f, 0.20f, 0.90f);
    c[ImGuiCol_TabHovered] = ImVec4(0.25f, 0.42f, 0.68f, 0.90f);
    c[ImGuiCol_TabSelected] = ImVec4(0.20f, 0.35f, 0.58f, 1.00f);
    c[ImGuiCol_TabDimmed] = ImVec4(0.09f, 0.11f, 0.16f, 0.85f);
    c[ImGuiCol_TabDimmedSelected] = ImVec4(0.15f, 0.24f, 0.38f, 0.95f);
    c[ImGuiCol_Separator] = ImVec4(0.22f, 0.27f, 0.36f, 0.65f);
    c[ImGuiCol_CheckMark] = ImVec4(0.38f, 0.68f, 1.00f, 1.00f);
    c[ImGuiCol_SliderGrab] = ImVec4(0.32f, 0.56f, 0.90f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.42f, 0.68f, 1.00f, 1.00f);
    style.ScaleAllSizes(scale);
}

// A font file a script names: a regular file of a sane size.
bool font_file_ok(const std::string& path) {
    struct stat st{};
    return !path.empty() && path.size() < 4096 && ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
           st.st_size > 0 && st.st_size <= 32 * 1024 * 1024;
}

// A file the host's folder holds: `rel` relative, inside `root` once links are followed. Empty when it is not.
std::string contained(const std::string& root, const char* rel) {
    namespace fs = std::filesystem;
    if (root.empty() || !rel || !*rel || std::strlen(rel) > 1024)
        return {};
    const fs::path r(rel);
    if (r.is_absolute() || r.has_root_name() || r.has_root_directory())
        return {};
    std::error_code ec;
    const fs::path base = fs::weakly_canonical(fs::path(root), ec);
    if (ec || base.empty())
        return {};
    const fs::path target = fs::weakly_canonical(base / r, ec);
    if (ec || target.empty())
        return {};
    // Inside: the target's path starts with every part of the folder's.
    auto t = target.begin();
    for (auto b = base.begin(); b != base.end(); ++b, ++t) {
        if (b->empty())
            continue; // a trailing separator
        if (t == target.end() || *t != *b)
            return {};
    }
    return target.string();
}

std::string asset_root() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_asset_root;
}

bool picture_extension_ok(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (char& c : ext)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".gif";
}

// A picture file read into RGBA, or false.
bool read_picture(const std::string& path, Canvas& out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        uint64_t(st.st_size) > kMaxPictureFileBytes)
        return false;
    std::vector<unsigned char> bytes(size_t(st.st_size));
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f)
        return false;
    const size_t got = std::fread(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    if (got != bytes.size())
        return false;
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &comp) || w <= 0 || h <= 0 ||
        uint32_t(w) > kMaxPictureSide || uint32_t(h) > kMaxPictureSide)
        return false;
    unsigned char* px = stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &comp, 4);
    if (!px)
        return false;
    out.width = uint32_t(w);
    out.height = uint32_t(h);
    out.rgba.assign(px, px + size_t(w) * size_t(h) * 4);
    stbi_image_free(px);
    return true;
}

// The atlas again: the default font at the output's scale, then every font a script asked for.
void build_fonts() {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();
    ImFontConfig base;
    base.SizePixels = std::round(13.0f * g_scale);
    io.Fonts->AddFontDefault(&base);
    for (FontWanted& f : g_fonts) {
        f.font = font_file_ok(f.path) ? io.Fonts->AddFontFromFileTTF(f.path.c_str(), f.size) : nullptr;
        if (!f.font)
            host::app::runlog_line(true, "vkx: interface: the font %s (%.0f px) could not be loaded", f.path.c_str(),
                                   double(f.size));
    }
    unsigned char* pixels = nullptr;
    int w = 0, h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    g_font_w = uint32_t(w);
    g_font_h = uint32_t(h);
    g_font_rgba.assign(pixels, pixels + size_t(w) * size_t(h) * 4);
    ++g_font_generation;
    io.Fonts->SetTexID(texture_id(kFontTexture));
    g_fonts_dirty = false;
}

bool ensure_context(uint32_t height) {
    // Sized for the output: 13 px at 1080 lines, never smaller.
    const float scale = std::max(1.0f, std::round(float(height) / 1080.0f * 4.0f) / 4.0f);
    if (!g_ctx) {
        IMGUI_CHECKVERSION();
        g_ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(g_ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendRendererName = "vkx";
        io.BackendPlatformName = "vkx";
        io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
        io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;
        host::app::runlog_line(false, "vkx: interface: Dear ImGui %s for the host", IMGUI_VERSION);
    }
    ImGui::SetCurrentContext(g_ctx);
    if (scale != g_scale) {
        g_scale = scale;
        apply_theme(scale);
        g_fonts_dirty = true;
    }
    if (g_fonts_dirty)
        build_fonts();
    return true;
}

ImGuiKey key_of_usage(int32_t u) {
    if (u >= 0x04 && u <= 0x1d)
        return ImGuiKey(ImGuiKey_A + (u - 0x04));
    if (u >= 0x1e && u <= 0x26)
        return ImGuiKey(ImGuiKey_1 + (u - 0x1e));
    if (u >= 0x3a && u <= 0x45)
        return ImGuiKey(ImGuiKey_F1 + (u - 0x3a));
    if (u >= 0x59 && u <= 0x61)
        return ImGuiKey(ImGuiKey_Keypad1 + (u - 0x59));
    switch (u) {
    case 0x27: return ImGuiKey_0;
    case 0x28: return ImGuiKey_Enter;
    case 0x29: return ImGuiKey_Escape;
    case 0x2a: return ImGuiKey_Backspace;
    case 0x2b: return ImGuiKey_Tab;
    case 0x2c: return ImGuiKey_Space;
    case 0x2d: return ImGuiKey_Minus;
    case 0x2e: return ImGuiKey_Equal;
    case 0x2f: return ImGuiKey_LeftBracket;
    case 0x30: return ImGuiKey_RightBracket;
    case 0x31: return ImGuiKey_Backslash;
    case 0x33: return ImGuiKey_Semicolon;
    case 0x34: return ImGuiKey_Apostrophe;
    case 0x35: return ImGuiKey_GraveAccent;
    case 0x36: return ImGuiKey_Comma;
    case 0x37: return ImGuiKey_Period;
    case 0x38: return ImGuiKey_Slash;
    case 0x39: return ImGuiKey_CapsLock;
    case 0x49: return ImGuiKey_Insert;
    case 0x4a: return ImGuiKey_Home;
    case 0x4b: return ImGuiKey_PageUp;
    case 0x4c: return ImGuiKey_Delete;
    case 0x4d: return ImGuiKey_End;
    case 0x4e: return ImGuiKey_PageDown;
    case 0x4f: return ImGuiKey_RightArrow;
    case 0x50: return ImGuiKey_LeftArrow;
    case 0x51: return ImGuiKey_DownArrow;
    case 0x52: return ImGuiKey_UpArrow;
    case 0x54: return ImGuiKey_KeypadDivide;
    case 0x55: return ImGuiKey_KeypadMultiply;
    case 0x56: return ImGuiKey_KeypadSubtract;
    case 0x57: return ImGuiKey_KeypadAdd;
    case 0x58: return ImGuiKey_KeypadEnter;
    case 0x62: return ImGuiKey_Keypad0;
    case 0x63: return ImGuiKey_KeypadDecimal;
    case 0xe0: return ImGuiKey_LeftCtrl;
    case 0xe1: return ImGuiKey_LeftShift;
    case 0xe2: return ImGuiKey_LeftAlt;
    case 0xe3: return ImGuiKey_LeftSuper;
    case 0xe4: return ImGuiKey_RightCtrl;
    case 0xe5: return ImGuiKey_RightShift;
    case 0xe6: return ImGuiKey_RightAlt;
    case 0xe7: return ImGuiKey_RightSuper;
    default: return ImGuiKey_None;
    }
}

void apply_events(const std::vector<VkxUiEvent>& events) {
    static uint32_t mods_down = 0; // bit per ctrl, shift, alt, super usage 0xe0..0xe7
    ImGuiIO& io = ImGui::GetIO();
    for (const VkxUiEvent& e : events) {
        switch (e.kind) {
        case 1: io.AddMousePosEvent(e.x, e.y); break;
        case 2:
            if (e.code >= 0 && e.code < 3)
                io.AddMouseButtonEvent(e.code, e.down != 0);
            break;
        case 3: io.AddMouseWheelEvent(e.x, e.y); break;
        case 4: {
            if (e.code >= 0xe0 && e.code <= 0xe7) {
                const uint32_t bit = 1u << (e.code - 0xe0);
                mods_down = e.down ? (mods_down | bit) : (mods_down & ~bit);
                io.AddKeyEvent(ImGuiMod_Ctrl, (mods_down & 0x11u) != 0);
                io.AddKeyEvent(ImGuiMod_Shift, (mods_down & 0x22u) != 0);
                io.AddKeyEvent(ImGuiMod_Alt, (mods_down & 0x44u) != 0);
                io.AddKeyEvent(ImGuiMod_Super, (mods_down & 0x88u) != 0);
            }
            const ImGuiKey k = key_of_usage(e.code);
            if (k != ImGuiKey_None)
                io.AddKeyEvent(k, e.down != 0);
            break;
        }
        case 5:
            if (e.code > 0 && e.code < 0x110000)
                io.AddInputCharacter(unsigned(e.code));
            break;
        case 6:
            io.AddFocusEvent(e.down != 0);
            if (!e.down)
                mods_down = 0;
            break;
        default: break;
        }
    }
}

ImU32 colour(float r, float g, float b, float a) {
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
}
const char* or_empty(const char* s) {
    return s ? s : "";
}
ImFont* font_by_id(uint32_t id) {
    for (const FontWanted& f : g_fonts)
        if (f.id == id && f.font && f.font->IsLoaded())
            return f.font;
    return nullptr;
}
ImGuiCol colour_target(uint32_t target) {
    switch (target) {
    case 0: return ImGuiCol_WindowBg;
    case 1: return ImGuiCol_Text;
    case 2: return ImGuiCol_Button;
    case 3: return ImGuiCol_ButtonHovered;
    case 4: return ImGuiCol_Border;
    case 5: return ImGuiCol_TitleBgActive;
    default: return ImGuiCol_Text;
    }
}

// The draw table (VkxUiBridge). Outside a frame every one does nothing.
int begin_window(void*, const char* title, float x, float y, float w, float h, uint32_t flags) {
    if (!g_in_frame)
        return 0;
    if (x >= 0.0f && y >= 0.0f)
        ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_FirstUseEver);
    if (w > 0.0f && h > 0.0f)
        ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_FirstUseEver);
    ImGuiWindowFlags f = ImGuiWindowFlags_None;
    if (flags & 0x01u)
        f |= ImGuiWindowFlags_NoTitleBar;
    if (flags & 0x02u)
        f |= ImGuiWindowFlags_NoResize;
    if (flags & 0x04u)
        f |= ImGuiWindowFlags_NoMove;
    if (flags & 0x08u)
        f |= ImGuiWindowFlags_NoBackground;
    if (flags & 0x10u)
        f |= ImGuiWindowFlags_AlwaysAutoResize;
    return ImGui::Begin(title && *title ? title : "VISE", nullptr, f) ? 1 : 0;
}
void end_window(void*) {
    if (g_in_frame)
        ImGui::End();
}
void text(void*, const char* t) {
    if (g_in_frame)
        ImGui::TextUnformatted(or_empty(t));
}
int button(void*, const char* label) {
    return g_in_frame && ImGui::Button(or_empty(label)) ? 1 : 0;
}
int checkbox(void*, const char* label, int* io) {
    if (!g_in_frame || !io)
        return 0;
    bool v = *io != 0;
    const bool changed = ImGui::Checkbox(or_empty(label), &v);
    *io = v ? 1 : 0;
    return changed ? 1 : 0;
}
int slider_float(void*, const char* label, float* io, float lo, float hi) {
    return g_in_frame && io && ImGui::SliderFloat(or_empty(label), io, lo, hi) ? 1 : 0;
}
int slider_int(void*, const char* label, int* io, int lo, int hi) {
    return g_in_frame && io && ImGui::SliderInt(or_empty(label), io, lo, hi) ? 1 : 0;
}
void separator(void*) {
    if (g_in_frame)
        ImGui::Separator();
}
void same_line(void*) {
    if (g_in_frame)
        ImGui::SameLine();
}
void push_color(void*, uint32_t target, float r, float g, float b, float a) {
    if (!g_in_frame)
        return;
    ImGui::PushStyleColor(colour_target(target), ImVec4(r, g, b, a));
    ++g_colour_depth;
}
void pop_color(void*, int count) {
    if (!g_in_frame || count <= 0 || g_colour_depth <= 0)
        return;
    const int n = std::min(count, g_colour_depth);
    ImGui::PopStyleColor(n);
    g_colour_depth -= n;
}
void draw_rect(void*, float x, float y, float w, float h, float r, float g, float b, float a, float rounding) {
    if (g_in_frame)
        ImGui::GetForegroundDrawList()->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), colour(r, g, b, a),
                                                      rounding);
}
void draw_text(void*, float x, float y, const char* t, float r, float g, float b, float a) {
    if (g_in_frame && t)
        ImGui::GetForegroundDrawList()->AddText(ImVec2(x, y), colour(r, g, b, a), t);
}
void draw_line(void*, float x1, float y1, float x2, float y2, float r, float g, float b, float a, float thickness) {
    if (g_in_frame)
        ImGui::GetForegroundDrawList()->AddLine(ImVec2(x1, y1), ImVec2(x2, y2), colour(r, g, b, a), thickness);
}
int draw_image(void*, const char* path, float x, float y, float w, float h, float r, float g, float b, float a) {
    if (!g_in_frame || !path || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || !std::isfinite(h) ||
        w <= 0.0f || h <= 0.0f)
        return 0;
    const std::string full = contained(asset_root(), path);
    if (full.empty() || !picture_extension_ok(full))
        return 0;
    auto it = g_pictures.find(full);
    if (it == g_pictures.end()) {
        if (g_pictures.size() >= kMaxPictures)
            return 0;
        it = g_pictures.emplace(full, Picture{}).first;
    }
    Picture& p = it->second;
    if (!p.id) {
        const uint64_t now = now_ns();
        if (p.retry_ns && now < p.retry_ns)
            return 0;
        Canvas c;
        if (!read_picture(full, c) || g_picture_pixels + uint64_t(c.width) * c.height > kMaxPicturePixels) {
            if (!p.retry_ns)
                host::app::runlog_line(true, "vkx: interface: the picture %s could not be read (or the pictures fill their room)", full.c_str());
            p.retry_ns = now + kPictureRetryNs;
            return 0;
        }
        p.id = g_next_canvas++;
        g_picture_pixels += uint64_t(c.width) * c.height;
        g_picture_ids.insert(p.id);
        g_canvases[p.id] = std::move(c);
    }
    ImGui::GetForegroundDrawList()->AddImage(texture_id(p.id), ImVec2(x, y), ImVec2(x + w, y + h), ImVec2(0, 0),
                                             ImVec2(1, 1), colour(r, g, b, a));
    return 1;
}
uint32_t load_font(void*, const char* path_in, float size_px) {
    if (!g_in_frame || !path_in || !(size_px >= 6.0f && size_px <= 256.0f) || g_fonts.size() >= 32)
        return 0;
    // Relative to the host's folder, as VISE's overlay takes them; an absolute path as it is.
    const std::string resolved = path_in[0] == '/' ? std::string(path_in) : contained(asset_root(), path_in);
    if (resolved.empty())
        return 0;
    const char* path = resolved.c_str();
    for (const FontWanted& f : g_fonts)
        if (f.path == path && f.size == size_px)
            return f.id;
    g_fonts.push_back({g_next_font++, path, size_px});
    g_fonts_dirty = true; // built before the next frame
    return g_fonts.back().id;
}
int push_font(void*, uint32_t id) {
    ImFont* f = g_in_frame ? font_by_id(id) : nullptr;
    if (!f)
        return 0;
    ImGui::PushFont(f);
    ++g_font_depth;
    return 1;
}
void pop_font(void*) {
    if (g_in_frame && g_font_depth > 0) {
        ImGui::PopFont();
        --g_font_depth;
    }
}
void measure_text(void*, const char* t, uint32_t id, float* out_w, float* out_h) {
    float w = 0.0f, h = 0.0f;
    if (g_in_frame && t) {
        ImFont* f = id ? font_by_id(id) : nullptr;
        if (!f)
            f = ImGui::GetFont();
        const ImVec2 s = f->CalcTextSizeA(f->FontSize, FLT_MAX, 0.0f, t);
        w = s.x;
        h = s.y;
    }
    if (out_w)
        *out_w = w;
    if (out_h)
        *out_h = h;
}
void draw_text_ex(void*, float x, float y, const char* t, float r, float g, float b, float a, uint32_t id) {
    if (!g_in_frame || !t)
        return;
    ImFont* f = id ? font_by_id(id) : nullptr;
    if (!f)
        f = ImGui::GetFont();
    ImGui::GetForegroundDrawList()->AddText(f, f->FontSize, ImVec2(x, y), colour(r, g, b, a), t);
}
uint32_t create_canvas(void*, uint32_t w, uint32_t h) {
    if (!g_in_frame || !w || !h || w > kMaxCanvasSide || h > kMaxCanvasSide ||
        g_canvases.size() - g_picture_ids.size() >= kMaxCanvases)
        return 0;
    const uint32_t id = g_next_canvas++;
    Canvas& c = g_canvases[id];
    c.width = w;
    c.height = h;
    c.rgba.assign(size_t(w) * h * 4, 0);
    return id;
}
int update_canvas(void*, uint32_t id, const uint8_t* rgba, size_t len, uint32_t stride) {
    auto it = g_in_frame && rgba && !g_picture_ids.count(id) ? g_canvases.find(id) : g_canvases.end();
    if (it == g_canvases.end())
        return 0;
    Canvas& c = it->second;
    const size_t row = size_t(c.width) * 4;
    if (stride == 0)
        stride = uint32_t(row);
    if (stride < row || len < size_t(stride) * (c.height - 1) + row)
        return 0;
    for (uint32_t y = 0; y < c.height; ++y)
        std::memcpy(c.rgba.data() + y * row, rgba + size_t(y) * stride, row);
    ++c.generation;
    return 1;
}
int draw_canvas(void*, uint32_t id, float x, float y, float w, float h, float r, float g, float b, float a) {
    if (!g_in_frame || !g_canvases.count(id))
        return 0;
    ImGui::GetForegroundDrawList()->AddImage(texture_id(id), ImVec2(x, y), ImVec2(x + w, y + h), ImVec2(0, 0),
                                             ImVec2(1, 1), colour(r, g, b, a));
    return 1;
}
void destroy_canvas(void*, uint32_t id) {
    if (g_in_frame && !g_picture_ids.count(id))
        g_canvases.erase(id);
}
void get_viewport_size(void*, float* out_w, float* out_h) {
    if (out_w)
        *out_w = g_in_frame ? g_width : 0.0f;
    if (out_h)
        *out_h = g_in_frame ? g_height : 0.0f;
}
void push_clip_rect(void*, float x, float y, float w, float h) {
    if (!g_in_frame)
        return;
    ImGui::GetForegroundDrawList()->PushClipRect(ImVec2(x, y), ImVec2(x + w, y + h), true);
    ++g_clip_depth;
}
void pop_clip_rect(void*) {
    if (g_in_frame && g_clip_depth > 0) {
        ImGui::GetForegroundDrawList()->PopClipRect();
        --g_clip_depth;
    }
}
void draw_rect_outline(void*, float x, float y, float w, float h, float r, float g, float b, float a, float rounding,
                       float thickness) {
    if (g_in_frame)
        ImGui::GetForegroundDrawList()->AddRect(ImVec2(x, y), ImVec2(x + w, y + h), colour(r, g, b, a), rounding, 0,
                                                thickness);
}

// A caller's own triangles (draw_lists), kept until copy_out puts them over ImGui's.
std::vector<host::gfx::UiVertex> g_ext_vertices;
std::vector<uint32_t> g_ext_indices;
std::vector<host::gfx::UiDrawCmd> g_ext_cmds;
constexpr size_t kMaxExt = 4u * 1024 * 1024;

int draw_lists(void*, const VkxUiVertex* vertices, uint32_t vertex_count, const uint16_t* indices,
               uint32_t index_count, const VkxUiDrawCmd* cmds, uint32_t cmd_count) {
    if (!g_in_frame || (cmd_count && (!vertices || !indices || !cmds)))
        return 0;
    if (g_ext_vertices.size() + vertex_count > kMaxExt || g_ext_indices.size() + index_count > kMaxExt)
        return 0;
    for (uint32_t i = 0; i < cmd_count; ++i) {
        const VkxUiDrawCmd& c = cmds[i];
        if (!g_canvases.count(c.canvas_id) || c.first_index > index_count ||
            c.index_count > index_count - c.first_index || c.vertex_offset > vertex_count)
            return 0;
        for (uint32_t k = 0; k < c.index_count; ++k)
            if (uint64_t(c.vertex_offset) + indices[c.first_index + k] >= vertex_count)
                return 0;
    }
    const uint32_t vbase = uint32_t(g_ext_vertices.size());
    const uint32_t ibase = uint32_t(g_ext_indices.size());
    for (uint32_t i = 0; i < vertex_count; ++i) {
        const VkxUiVertex& v = vertices[i];
        g_ext_vertices.push_back({v.x, v.y, v.u, v.v, v.rgba});
    }
    g_ext_indices.insert(g_ext_indices.end(), indices, indices + index_count);
    for (uint32_t i = 0; i < cmd_count; ++i) {
        const VkxUiDrawCmd& c = cmds[i];
        if (!c.index_count)
            continue;
        host::gfx::UiDrawCmd d;
        d.texture = c.canvas_id;
        d.first_index = ibase + c.first_index;
        d.index_count = c.index_count;
        d.vertex_offset = int32_t(vbase + c.vertex_offset);
        std::memcpy(d.clip, c.clip, sizeof d.clip);
        g_ext_cmds.push_back(d);
    }
    return 1;
}

const VkxUiBridge kBridge = {
    sizeof(VkxUiBridge), nullptr,   begin_window,  end_window,     text,           button,
    checkbox,            slider_float, slider_int, separator,      same_line,      push_color,
    pop_color,           draw_rect, draw_text,     draw_line,      draw_image,     load_font,
    push_font,           pop_font,  measure_text,  draw_text_ex,   create_canvas,  update_canvas,
    draw_canvas,         destroy_canvas, get_viewport_size, push_clip_rect, pop_clip_rect, draw_rect_outline,
    draw_lists,
};

// What the frame left open, closed: its pushes, so the next frame starts clean.
void unwind() {
    while (g_clip_depth > 0) {
        ImGui::GetForegroundDrawList()->PopClipRect();
        --g_clip_depth;
    }
    while (g_font_depth > 0) {
        ImGui::PopFont();
        --g_font_depth;
    }
    if (g_colour_depth > 0)
        ImGui::PopStyleColor(g_colour_depth);
    g_colour_depth = 0;
}

void copy_out(uint32_t width, uint32_t height) {
    host::gfx::UiFrame& o = g_out;
    o.width = width;
    o.height = height;
    o.vertices.clear();
    o.indices.clear();
    o.cmds.clear();
    o.textures.clear();
    const ImDrawData* dd = ImGui::GetDrawData();
    if (dd && dd->Valid) {
        for (const ImDrawList* list : dd->CmdLists) {
            const uint32_t vbase = uint32_t(o.vertices.size());
            const uint32_t ibase = uint32_t(o.indices.size());
            for (const ImDrawVert& v : list->VtxBuffer)
                o.vertices.push_back({v.pos.x, v.pos.y, v.uv.x, v.uv.y, v.col});
            o.indices.insert(o.indices.end(), list->IdxBuffer.begin(), list->IdxBuffer.end());
            for (const ImDrawCmd& c : list->CmdBuffer) {
                if (c.UserCallback || !c.ElemCount)
                    continue;
                host::gfx::UiDrawCmd d;
                d.texture = uint32_t(c.GetTexID());
                d.first_index = ibase + c.IdxOffset;
                d.index_count = c.ElemCount;
                d.vertex_offset = int32_t(vbase + c.VtxOffset);
                d.clip[0] = c.ClipRect.x - dd->DisplayPos.x;
                d.clip[1] = c.ClipRect.y - dd->DisplayPos.y;
                d.clip[2] = c.ClipRect.z - dd->DisplayPos.x;
                d.clip[3] = c.ClipRect.w - dd->DisplayPos.y;
                o.cmds.push_back(d);
            }
        }
    }
    // A caller's own triangles, over ImGui's.
    if (!g_ext_cmds.empty()) {
        const uint32_t vbase = uint32_t(o.vertices.size());
        const uint32_t ibase = uint32_t(o.indices.size());
        o.vertices.insert(o.vertices.end(), g_ext_vertices.begin(), g_ext_vertices.end());
        o.indices.insert(o.indices.end(), g_ext_indices.begin(), g_ext_indices.end());
        for (host::gfx::UiDrawCmd d : g_ext_cmds) {
            d.first_index += ibase;
            d.vertex_offset += int32_t(vbase);
            o.cmds.push_back(d);
        }
    }
    g_ext_vertices.clear();
    g_ext_indices.clear();
    g_ext_cmds.clear();
    o.textures.push_back({kFontTexture, g_font_w, g_font_h, g_font_generation, g_font_rgba.data()});
    for (const auto& [id, c] : g_canvases)
        o.textures.push_back({id, c.width, c.height, c.generation, c.rgba.data()});
}

} // namespace

namespace vkx {

const host::gfx::UiFrame* host_ui(uint32_t width, uint32_t height) {
    VkxUiFrameFn frame;
    void* user;
    std::vector<VkxUiEvent> events;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        frame = g_frame;
        user = g_user;
        events.swap(g_events);
    }
    if (!frame || !width || !height || width > 16384 || height > 16384) {
        g_capture.store(0, std::memory_order_release);
        return nullptr;
    }
    ensure_context(height);
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(width), float(height));
    const uint64_t now = now_ns();
    io.DeltaTime = g_last_ns ? std::clamp(float(double(now - g_last_ns) / 1e9), 1e-4f, 0.25f) : 1.0f / 60.0f;
    g_last_ns = now;
    apply_events(events);
    ImGui::NewFrame();
    g_width = float(width);
    g_height = float(height);
    g_in_frame = true;
    frame(user, width, height);
    unwind();
    g_in_frame = false;
    ImGui::Render();
    g_capture.store((io.WantCaptureMouse ? 1 : 0) | (io.WantCaptureKeyboard ? 2 : 0), std::memory_order_release);
    copy_out(width, height);
    return g_out.cmds.empty() ? nullptr : &g_out;
}

} // namespace vkx

extern "C" int32_t vkx_ui_set_frame(VkxUiFrameFn frame, void* user) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_frame = frame;
    g_user = user;
    return 0;
}

extern "C" uint32_t vkx_ui_bridge(VkxUiBridge* out, uint32_t size) {
    if (!out || size < sizeof(uint32_t))
        return 0;
    const uint32_t n = std::min<uint32_t>(size, sizeof kBridge);
    std::memcpy(out, &kBridge, n);
    out->size = n;
    return n;
}

extern "C" int32_t vkx_ui_event(const VkxUiEvent* event) {
    if (!event || event->kind < 1 || event->kind > 6)
        return -1;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_frame)
        return 0; // nobody draws: nothing to keep
    if (g_events.size() >= kMaxEvents)
        g_events.erase(g_events.begin(), g_events.begin() + kMaxEvents / 2);
    g_events.push_back(*event);
    return 0;
}

extern "C" int32_t vkx_ui_capture(void) {
    return g_capture.load(std::memory_order_acquire);
}

extern "C" int32_t vkx_ui_set_asset_root(const char* dir) {
    if (dir && *dir && dir[0] != '/')
        return -1;
    std::lock_guard<std::mutex> lk(g_mu);
    g_asset_root = dir ? dir : "";
    return 0;
}
