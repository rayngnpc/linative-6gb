// The host's interface (abi/vkx_ui.cpp, vkx_ui_*): a frame through the draw table gives triangles and textures, the
// pointer and a button press reach ImGui, a forgotten end_window does not stop the game, canvases are textures, and
// the table does nothing outside a frame, and pictures come only from the host's folder. No device: the frame is what host/gfx/ui_draw.cpp would draw. With
// VKX_UI_TEST_OUT=file.pam the last frame is also drawn on the CPU to that file, to look at.
#include "vkx_ui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "vkx.h"

static int failed = 0;
static void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failed += ok ? 0 : 1;
}

namespace {

VkxUiBridge ui{};

struct Script {
    int clicks = 0;
    int ticked = 0;
    float slider = 0.25f;
    bool forget_end = false;
    uint32_t canvas = 0;
    int outside_button = -1;
} script;

void frame(void*, uint32_t, uint32_t) {
    // A menu as a VISE script draws one: a window at the top left without a title, a button, a checkbox, a slider.
    if (ui.begin_window(ui.ctx, "Test menu", 0.0f, 0.0f, 360.0f, 200.0f, 0x01u | 0x02u | 0x04u)) {
        ui.text(ui.ctx, "Hello from the host");
        if (ui.button(ui.ctx, "Press me"))
            ++script.clicks;
        ui.checkbox(ui.ctx, "Tick", &script.ticked);
        ui.slider_float(ui.ctx, "Speed", &script.slider, 0.0f, 1.0f);
    }
    if (!script.forget_end)
        ui.end_window(ui.ctx);
    // A HUD line and a canvas, drawn outside any window.
    ui.draw_rect(ui.ctx, 500.0f, 40.0f, 200.0f, 30.0f, 0.1f, 0.6f, 0.3f, 0.8f, 4.0f);
    ui.draw_text(ui.ctx, 510.0f, 46.0f, "HUD text", 1.0f, 1.0f, 1.0f, 1.0f);
    if (!script.canvas)
        script.canvas = ui.create_canvas(ui.ctx, 4, 4);
    std::vector<uint8_t> px(4 * 4 * 4, 0);
    for (size_t i = 0; i < px.size(); i += 4)
        px[i] = 255, px[i + 3] = 255; // red
    ui.update_canvas(ui.ctx, script.canvas, px.data(), px.size(), 16);
    ui.draw_canvas(ui.ctx, script.canvas, 500.0f, 100.0f, 64.0f, 64.0f, 1.0f, 1.0f, 1.0f, 1.0f);
}

// A 2x1 PNG: a red pixel, a green one.
const unsigned char kPng[] = {
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00,
    0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0xf4, 0x22, 0x7f, 0x8a, 0x00, 0x00, 0x00,
    0x0e, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x04, 0x01, 0x10, 0xf8, 0x03,
    0xfd, 0x4e, 0x95, 0xc1, 0x6f, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};

// Pictures: each path asked once in a frame, the answers kept.
struct Pictures {
    std::vector<std::string> paths;
    std::vector<int> drawn;
    uint32_t destroy = 0;
} pictures;

void picture_frame(void*, uint32_t, uint32_t) {
    pictures.drawn.clear();
    for (const auto& p : pictures.paths)
        pictures.drawn.push_back(ui.draw_image(ui.ctx, p.c_str(), 10.0f, 10.0f, 32.0f, 16.0f, 1, 1, 1, 1));
    if (pictures.destroy) {
        ui.destroy_canvas(ui.ctx, pictures.destroy);
        uint8_t px[8] = {};
        pictures.drawn.push_back(ui.update_canvas(ui.ctx, pictures.destroy, px, sizeof px, 0));
    }
}

void picture_tests() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vkx-ui-test-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir / "scripts" / "img");
    auto write = [](const fs::path& p, const void* data, size_t n) {
        std::ofstream(p, std::ios::binary).write(static_cast<const char*>(data), std::streamsize(n));
    };
    write(dir / "scripts" / "img" / "a.png", kPng, sizeof kPng);
    write(dir / "outside.png", kPng, sizeof kPng);
    write(dir / "scripts" / "note.txt", "x", 1);
    write(dir / "scripts" / "broken.png", "not a picture", 13);
    fs::create_symlink(dir / "outside.png", dir / "scripts" / "link.png");

    vkx_ui_set_frame(picture_frame, nullptr);
    pictures.paths = {"img/a.png"};
    vkx::host_ui(1280, 720);
    check("no_picture_without_a_folder", pictures.drawn == std::vector<int>{0});
    check("the_folder_must_be_absolute", vkx_ui_set_asset_root("relative/scripts") == -1);
    check("a_folder_is_taken", vkx_ui_set_asset_root((dir / "scripts").c_str()) == 0);

    pictures.paths = {"img/a.png", "../outside.png", (dir / "outside.png").string(), "note.txt", "missing.png",
                      "broken.png", "link.png", "img/../img/a.png"};
    const host::gfx::UiFrame* f = vkx::host_ui(1280, 720);
    check("a_picture_in_the_folder_is_drawn", pictures.drawn.size() == 8 && pictures.drawn[0] == 1);
    check("outside_the_folder_is_refused", pictures.drawn[1] == 0 && pictures.drawn[2] == 0 && pictures.drawn[6] == 0);
    check("not_a_picture_is_refused", pictures.drawn[3] == 0 && pictures.drawn[4] == 0 && pictures.drawn[5] == 0);
    check("the_same_file_by_another_path_is_drawn", pictures.drawn[7] == 1);
    uint32_t id = 0;
    int textures = 0;
    for (const auto& t : f ? f->textures : decltype(f->textures){}) {
        if (t.width == 2 && t.height == 1 && t.rgba && t.rgba[0] == 255 && t.rgba[1] == 0 && t.rgba[5] == 255 &&
            t.rgba[7] == 255) {
            id = t.id;
            ++textures;
        }
    }
    check("the_picture_is_one_texture_of_its_pixels", id >= 2 && textures == 1);

    // A script cannot change or remove a picture through the canvas functions.
    pictures.paths = {"img/a.png"};
    pictures.destroy = id;
    f = vkx::host_ui(1280, 720);
    bool still = false;
    for (const auto& t : f ? f->textures : decltype(f->textures){})
        still = still || t.id == id;
    check("a_picture_is_not_a_canvas", pictures.drawn.size() == 2 && pictures.drawn[1] == 0 && still);
    pictures.destroy = 0;

    vkx_ui_set_asset_root(nullptr);
    vkx::host_ui(1280, 720);
    check("no_folder_no_picture", pictures.drawn == std::vector<int>{0});
    fs::remove_all(dir);
}

void event(uint32_t kind, int32_t code, int32_t down, float x = 0.0f, float y = 0.0f) {
    VkxUiEvent e{kind, code, down, x, y};
    vkx_ui_event(&e);
}

// The frame on the CPU, as ui.frag draws it on an sRGB target: colour times texture, straight alpha over.
void draw_to_file(const host::gfx::UiFrame& f, const char* path) {
    std::vector<float> rgb(size_t(f.width) * f.height * 3, 0.2f);
    auto tex = [&](uint32_t id) -> const host::gfx::UiTexture* {
        for (const auto& t : f.textures)
            if (t.id == id)
                return &t;
        return nullptr;
    };
    for (const auto& c : f.cmds) {
        const auto* t = tex(c.texture);
        if (!t)
            continue;
        for (uint32_t i = 0; i + 2 < c.index_count; i += 3) {
            const host::gfx::UiVertex* v[3];
            for (int k = 0; k < 3; ++k)
                v[k] = &f.vertices[size_t(c.vertex_offset) + f.indices[c.first_index + i + k]];
            const float area = (v[1]->x - v[0]->x) * (v[2]->y - v[0]->y) - (v[2]->x - v[0]->x) * (v[1]->y - v[0]->y);
            if (std::fabs(area) < 1e-6f)
                continue;
            const int x0 = std::max(int(std::floor(std::min({v[0]->x, v[1]->x, v[2]->x, c.clip[0]}))), int(c.clip[0]));
            const int x1 = std::min(int(std::ceil(std::max({v[0]->x, v[1]->x, v[2]->x}))), int(c.clip[2]));
            const int y0 = std::max(int(std::floor(std::min({v[0]->y, v[1]->y, v[2]->y}))), int(c.clip[1]));
            const int y1 = std::min(int(std::ceil(std::max({v[0]->y, v[1]->y, v[2]->y}))), int(c.clip[3]));
            for (int y = std::max(y0, 0); y < std::min(y1, int(f.height)); ++y)
                for (int x = std::max(x0, 0); x < std::min(x1, int(f.width)); ++x) {
                    const float px = x + 0.5f, py = y + 0.5f;
                    float w[3];
                    for (int k = 0; k < 3; ++k) {
                        const auto* a = v[(k + 1) % 3];
                        const auto* b = v[(k + 2) % 3];
                        w[k] = ((b->x - a->x) * (py - a->y) - (b->y - a->y) * (px - a->x)) / area;
                    }
                    if (w[0] < 0 || w[1] < 0 || w[2] < 0)
                        continue;
                    float u = 0, vv = 0, col[4] = {};
                    for (int k = 0; k < 3; ++k) {
                        u += w[k] * v[k]->u;
                        vv += w[k] * v[k]->v;
                        for (int ch = 0; ch < 4; ++ch)
                            col[ch] += w[k] * float((v[k]->colour >> (8 * ch)) & 0xff) / 255.0f;
                    }
                    const uint32_t tx = std::min(uint32_t(std::max(u, 0.0f) * t->width), t->width - 1);
                    const uint32_t ty = std::min(uint32_t(std::max(vv, 0.0f) * t->height), t->height - 1);
                    const uint8_t* tp = t->rgba + (size_t(ty) * t->width + tx) * 4;
                    const float a = col[3] * tp[3] / 255.0f;
                    float* d = &rgb[(size_t(y) * f.width + x) * 3];
                    for (int ch = 0; ch < 3; ++ch)
                        d[ch] = d[ch] * (1 - a) + col[ch] * tp[ch] / 255.0f * a;
                }
        }
    }
    FILE* out = std::fopen(path, "wb");
    if (!out)
        return;
    std::fprintf(out, "P6\n%u %u\n255\n", f.width, f.height);
    for (float c : rgb)
        std::fputc(int(std::clamp(c, 0.0f, 1.0f) * 255.0f + 0.5f), out);
    std::fclose(out);
}

} // namespace

// A plugin's own triangles (draw_lists): a quad on a canvas, drawn over ImGui's.
struct Lists {
    uint32_t canvas = 0;
    int bad_canvas = -1, bad_index = -1, good = -1;
} lists;

void lists_frame(void*, uint32_t, uint32_t) {
    ui.text(ui.ctx, "under");
    if (!lists.canvas)
        lists.canvas = ui.create_canvas(ui.ctx, 2, 2);
    const VkxUiVertex v[4] = {{10, 10, 0, 0, 0xffffffffu}, {50, 10, 1, 0, 0xffffffffu},
                              {50, 50, 1, 1, 0xffffffffu}, {10, 50, 0, 1, 0xffffffffu}};
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    VkxUiDrawCmd cmd{{0, 0, 100, 100}, lists.canvas, 0, 6, 0};
    lists.good = ui.draw_lists(ui.ctx, v, 4, idx, 6, &cmd, 1);
    VkxUiDrawCmd wrong = cmd;
    wrong.canvas_id = 9999;
    lists.bad_canvas = ui.draw_lists(ui.ctx, v, 4, idx, 6, &wrong, 1);
    const uint16_t far[6] = {0, 1, 2, 0, 2, 7};
    lists.bad_index = ui.draw_lists(ui.ctx, v, 4, far, 6, &cmd, 1);
}

void lists_tests() {
    vkx_ui_set_frame(lists_frame, nullptr);
    const host::gfx::UiFrame* f = vkx::host_ui(1280, 720);
    check("draw_lists_takes_a_quad", lists.good == 1);
    check("draw_lists_refuses_an_unknown_canvas", lists.bad_canvas == 0);
    check("draw_lists_refuses_an_index_past_the_vertices", lists.bad_index == 0);
    bool last_is_quad = false;
    if (f && !f->cmds.empty()) {
        const auto& c = f->cmds.back();
        last_is_quad = c.texture == lists.canvas && c.index_count == 6 && c.clip[2] == 100.0f &&
                       f->vertices[size_t(c.vertex_offset) + f->indices[c.first_index + 2]].x == 50.0f;
    }
    check("the_quad_is_drawn_last_over_imgui", f && f->cmds.size() >= 2 && last_is_quad);
    f = vkx::host_ui(1280, 720);
    size_t quads = 0;
    for (const auto& c : f ? f->cmds : decltype(f->cmds){})
        quads += c.texture == lists.canvas ? 1 : 0;
    check("draw_lists_lasts_one_frame", quads == 1);
    check("outside_a_frame_draw_lists_does_nothing", ui.draw_lists(ui.ctx, nullptr, 0, nullptr, 0, nullptr, 0) == 0);
}

int main() {
    check("no_frame_without_a_callback", vkx::host_ui(1280, 720) == nullptr);
    check("the_table_is_whole", vkx_ui_bridge(&ui, sizeof ui) == sizeof ui && ui.size == sizeof ui &&
                                    ui.draw_rect_outline != nullptr && ui.draw_lists != nullptr);
    check("outside_a_frame_the_table_does_nothing",
          ui.button(ui.ctx, "x") == 0 && ui.begin_window(ui.ctx, "x", 0, 0, 1, 1, 0) == 0 &&
              ui.create_canvas(ui.ctx, 4, 4) == 0);
    vkx_ui_set_frame(frame, nullptr);

    const host::gfx::UiFrame* f = vkx::host_ui(1280, 720);
    check("a_frame_has_triangles", f && !f->cmds.empty() && !f->vertices.empty() && !f->indices.empty());
    bool font = false, canvas = false;
    for (const auto& t : f->textures) {
        font = font || (t.id == 1 && t.width > 0 && t.height > 0 && t.rgba);
        canvas = canvas || (t.id == script.canvas && t.width == 4 && t.height == 4 && t.rgba && t.rgba[0] == 255);
    }
    check("the_font_atlas_is_a_texture", font);
    check("a_canvas_is_a_texture", script.canvas >= 2 && canvas);
    bool indices_ok = true;
    for (const auto& c : f->cmds)
        for (uint32_t i = 0; i < c.index_count; ++i)
            indices_ok = indices_ok && size_t(c.vertex_offset) + f->indices[c.first_index + i] < f->vertices.size();
    check("indices_stay_in_the_vertices", indices_ok);
    check("nothing_captured_with_the_pointer_away", (vkx_ui_capture() & 1) == 0);

    // The pointer over the button (first row under the text: padding 12, 10 at this size), pressed and released.
    event(1, 0, 0, 30.0f, 40.0f);
    vkx::host_ui(1280, 720);
    check("the_menu_wants_the_mouse_under_the_pointer", (vkx_ui_capture() & 1) != 0);
    event(2, 0, 1);
    vkx::host_ui(1280, 720);
    event(2, 0, 0);
    vkx::host_ui(1280, 720);
    check("a_click_presses_the_button_once", script.clicks == 1);
    vkx::host_ui(1280, 720);
    check("and_only_once", script.clicks == 1);

    // A window left open: logged, recovered, and the next frame is whole.
    script.forget_end = true;
    vkx::host_ui(1280, 720);
    script.forget_end = false;
    f = vkx::host_ui(1280, 720);
    check("a_forgotten_end_window_is_recovered", f && !f->cmds.empty());

    // Another output size: the frame is laid out for it.
    f = vkx::host_ui(3840, 2160);
    check("laid_out_for_the_output", f && f->width == 3840 && f->height == 2160);
    if (const char* out = std::getenv("VKX_UI_TEST_OUT"))
        draw_to_file(*vkx::host_ui(1280, 720), out);

    picture_tests();
    lists_tests();

    vkx_ui_set_frame(nullptr, nullptr);
    check("no_frame_once_removed", vkx::host_ui(1280, 720) == nullptr && vkx_ui_capture() == 0);

    std::printf("%s: %d failed\n", failed ? "FAIL" : "PASS", failed);
    return failed ? 1 : 0;
}
