// The shared pieces of a host-side test program: one PASS or FAIL line per check, and a child process for anything
// that is expected to stop the process.
//
//     using namespace host::test;
//     report("frames_alias", a == b, "both views read the same page");
//     expect_stop_event("unmapped_free_stops", run_child([] { free_unmapped(); }), "host.stop", {"why=unmapped"});
//     return failures() ? 1 : 0;
#pragma once

#include "os/process.h"

#include <cstdio>
#include <initializer_list>
#include <map>
#include <mutex>
#include <source_location>
#include <string>
#include <string_view>

namespace host::test {

inline int g_failures = 0;

// "PASS  name (detail)" or "FAIL  name (detail)", flushed so a crash after it cannot lose it.
inline void report(const char* name, bool ok, const std::string& detail = "") {
    if (!ok)
        ++g_failures;
    if (detail.empty())
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
    else
        std::printf("%s  %-46s (%s)\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    std::fflush(stdout);
}
inline int failures() {
    return g_failures;
}

struct Child {
    int code = -1;   // its exit code, or 128 + the signal that ended it
    std::string err; // everything it wrote to stderr
};

// Runs `fn` in a child process and waits for it (os::run_child: Linux forks; Windows starts the program again and
// replays it to this call, so a test program reaches its run_child calls in the same order every run). A child that
// returns from `fn` exits 0. `limit_seconds` ends a child stuck on a lock it inherited across the fork, instead of
// hanging the suite. The call is named by its source line and how many times that line ran before.
inline std::string child_key(const std::source_location& at) {
    static std::mutex lock;
    static std::map<std::string, unsigned> runs; // per call site, whichever lambda it passes
    std::string key = std::string(at.file_name()) + ":" + std::to_string(at.line()) + ":" + std::to_string(at.column());
    const std::lock_guard<std::mutex> hold(lock);
    return key + "#" + std::to_string(runs[key]++);
}
template <typename F>
Child run_child(F fn, unsigned limit_seconds = 60, std::source_location at = std::source_location::current()) {
    const std::string key = child_key(at);
    Child c;
    c.code = os::run_child(key, [](void* f) { (*static_cast<F*>(f))(); }, &fn, limit_seconds, c.err);
    return c;
}

// Something worth seeing that is not a verdict (a measurement printed but not judged here).
inline void info(const char* name, const std::string& detail) {
    std::printf("INFO  %-46s (%s)\n", name, detail.c_str());
    std::fflush(stdout);
}

// A check that cannot run here (no performance counters, a device that is absent): said, and not counted as a failure.
inline void skip(const char* name, const std::string& why) {
    std::printf("SKIP  %-46s (%s)\n", name, why.c_str());
    std::fflush(stdout);
}

// True if `log` contains a structured diagnostic event line (`[FEWID] ... <event_id> ...`) carrying every
// `key=value` token in `fields` on that same event line.
inline bool has_diag_event(const std::string& log, const char* event_id,
                           std::initializer_list<const char*> fields = {}) {
    if (!event_id || !event_id[0])
        return false;
    const std::string needle = std::string(" ") + event_id;
    size_t pos = 0;
    while (pos < log.size()) {
        const size_t eol = log.find('\n', pos);
        const size_t end = (eol == std::string::npos) ? log.size() : eol;
        if (end - pos >= 2 && log[pos + 1] == ' ' &&
            (log[pos] == 'F' || log[pos] == 'E' || log[pos] == 'W' || log[pos] == 'I' || log[pos] == 'D')) {
            const std::string_view line(log.data() + pos, end - pos);
            const size_t at = line.find(needle);
            if (at != std::string_view::npos) {
                const size_t after = at + needle.size();
                if (after == line.size() || line[after] == ' ' || line[after] == '\r') {
                    bool all = true;
                    for (const char* f : fields) {
                        if (f && f[0] && line.find(f, after) == std::string_view::npos) {
                            all = false;
                            break;
                        }
                    }
                    if (all)
                        return true;
                }
            }
        }
        if (eol == std::string::npos)
            break;
        pos = eol + 1;
    }
    return false;
}

// Structured loud-stop check: the child exited with `code` and emitted the registered diagnostic event `event_id`
// carrying every structured field token in `fields`.
inline void expect_stop_event(const char* name, const Child& c, const char* event_id,
                              std::initializer_list<const char*> fields = {}, int code = 125) {
    const bool ok = c.code == code && has_diag_event(c.err, event_id, fields);
    report(name, ok,
           ok ? std::string(event_id) + " (exit " + std::to_string(c.code) + ")"
              : "exit " + std::to_string(c.code) + " (expected " + std::to_string(code) + " + " + event_id +
                    "): " + c.err.substr(0, 300));
}

} // namespace host::test
