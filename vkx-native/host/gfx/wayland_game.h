#pragma once
struct SDL_Window;
namespace host::gfx {
// Return the surface-specific protocol object, or nullptr if unsupported.
void* tag_wayland_game(SDL_Window*);
void untag_wayland_game(void*);
}
