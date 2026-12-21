#include "runlog.h"
#include "vkx_host.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace host::app {
void runlog_line(bool, const char* fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    const VkxHostCallbacks* h = vkx::host();
    if (h && h->log_line)
        h->log_line(line);
    else
        std::fprintf(stderr, "%s\n", line);
}

void loud_stop(int exit_code, const std::string& what, const GuestContext*, bool) {
    runlog_line(true, "STOP: %s", what.c_str());
    std::fflush(stderr);
    std::_Exit(exit_code);
}
} // namespace host::app
