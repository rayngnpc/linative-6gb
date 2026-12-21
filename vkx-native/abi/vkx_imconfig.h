#pragma once
// Dear ImGui's settings for vkx's host interface (abi/vkx_ui.cpp), through IMGUI_USER_CONFIG.

#define IMGUI_DISABLE_OBSOLETE_FUNCTIONS
#define IMGUI_DISABLE_WIN32_FUNCTIONS
#define IMGUI_DISABLE_DEFAULT_SHELL_FUNCTIONS
#define IMGUI_DISABLE_DEBUG_TOOLS
#define ImDrawIdx unsigned int

// A broken rule in a host's calls (an unpaired window, say) is logged once and ImGui recovers; it never stops the
// game.
namespace vkx_ui {
void assert_failed(const char* expr, const char* file, int line);
}
#define IM_ASSERT(expr) ((expr) ? (void)0 : vkx_ui::assert_failed(#expr, __FILE__, __LINE__))
