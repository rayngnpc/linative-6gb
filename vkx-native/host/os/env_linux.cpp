#include "os/env.h"

#include <cstdlib>
#include <unistd.h>

namespace host::os {

bool set_env(const char* name, const char* value) {
    return setenv(name, value, 1) == 0;
}

bool unset_env(const char* name) {
    return unsetenv(name) == 0;
}

char** environment() {
    return environ;
}

bool has_display_session() {
    const char* d = std::getenv("DISPLAY");
    const char* w = std::getenv("WAYLAND_DISPLAY");
    return (d && *d) || (w && *w);
}

} // namespace host::os
