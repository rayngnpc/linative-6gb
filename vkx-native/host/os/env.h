// The process's environment, for what reads it after start-up (tests that set a variable the code under test reads,
// the guest C runtime's _putenv_s). Reading one variable stays std::getenv.
#pragma once

namespace host::os {

// Sets (overwrites) the environment variable `name`; false with errno set when the C library refuses.
bool set_env(const char* name, const char* value);
// Removes the environment variable `name`; false with errno set when the C library refuses.
bool unset_env(const char* name);
// The C library's narrow environment block ("NAME=value" strings, null-terminated), or null when it has none.
char** environment();
// Whether this OS session can host interactive windows (Linux checks DISPLAY/WAYLAND_DISPLAY; Windows always has a
// Win32 desktop session unless the caller explicitly requests headless/offscreen).
bool has_display_session();

} // namespace host::os
