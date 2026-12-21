#pragma once
// vkx's stand-in for the shared port's Luau mod runtime (mod_runtime.h): vkx has no mod runtime, so the camera the
// player hooks publish for mod scripts goes nowhere.
namespace host::app {
inline void mod_runtime_publish_camera_view_proj(const float*) noexcept {}
} // namespace host::app
