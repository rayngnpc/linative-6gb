// Inside the library: the performance HUD's feed (abi/vkx_hud.cpp).
#pragma once
#include <cstdint>

namespace host::gfx {
class VkDeviceContext;
}

namespace vkx {
// The level (VKX_HUD_*) and corner (VKX_HUD_TOP_LEFT..) the HUD starts at, and whether the compile notice shows.
void hud_configure(uint32_t level, uint32_t corner, bool compile_notice, uint32_t transparency = 10);
// F9 on vkx's window: off, the frame rate, the bar, frame timing, everything, off.
void hud_next_level();
// F10's settings menu takes the window's input while open (VkBackendConfig::on_menu_input); F9 still steps the level
// and F11, the host's mouse release, goes on.
int settings_menu_input(int kind, uint32_t scancode, bool down, bool repeat);
// Whether the host's page is shown and its host asked for typed text (vkx_menu_text_input).
bool settings_menu_text_wanted();
// Typed text for the host's page: true when it went there (VkBackendConfig::on_menu_text).
bool settings_menu_text(const char* text);
// Puts the HUD on `dev`'s presents.
void hud_attach(host::gfx::VkDeviceContext& dev);
} // namespace vkx
