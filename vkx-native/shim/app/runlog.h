#pragma once
// vkx: the shared port's run log is not part of vkx. runlog_line goes to the host's log_line callback (vkx.h), or to
// stderr without one; also_stderr is then the same thing.

#include <string>

namespace host::app {
struct GuestContext;
void runlog_line(bool also_stderr, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
// Their loud stop, without their stop report (vkx has no run folder): the line, then exit with the code.
[[noreturn]] void loud_stop(int exit_code, const std::string& what, const GuestContext* ctx, bool exact_first);
} // namespace host::app
