// Internal printf-formatted diagnostic trace helper backed by xlat::TraceSink.
// Never touches stdio streams; when disabled or unbound, checks short-circuit with zero formatting work.
#pragma once

#include <xlat/translator.h>

#include <cstdarg>
#include <cstdio>
#include <string>
#include <string_view>

namespace xlat::ir {

struct TraceLog {
    TraceSink sink;

    TraceLog() = default;
    TraceLog(bool enabled, TraceSink s) noexcept : sink(enabled ? s : TraceSink{}) {}

    explicit operator bool() const noexcept { return static_cast<bool>(sink); }

    void write(std::string_view text) const { sink.emit(text); }

#if defined(__clang__) || defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    void printf(const char* fmt, ...) const {
        if (!sink)
            return;
        char stack_buf[512];
        va_list ap;
        va_start(ap, fmt);
        va_list ap2;
        va_copy(ap2, ap);
        const int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
        va_end(ap);
        if (n <= 0) {
            va_end(ap2);
            return;
        }
        if (size_t(n) < sizeof(stack_buf)) {
            va_end(ap2);
            sink.emit(std::string_view(stack_buf, size_t(n)));
            return;
        }
        std::string heap_buf(size_t(n) + 1, '\0');
        std::vsnprintf(heap_buf.data(), heap_buf.size(), fmt, ap2);
        va_end(ap2);
        sink.emit(std::string_view(heap_buf.data(), size_t(n)));
    }
};

// Appends printf-formatted text to `dst` so multi-part trace lines can be emitted atomically via TraceLog::write.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
inline void appendf(std::string& dst, const char* fmt, ...) {
    char stack_buf[256];
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
    va_end(ap);
    if (n <= 0) {
        va_end(ap2);
        return;
    }
    if (size_t(n) < sizeof(stack_buf)) {
        va_end(ap2);
        dst.append(stack_buf, size_t(n));
        return;
    }
    const size_t old_sz = dst.size();
    dst.resize(old_sz + size_t(n) + 1);
    std::vsnprintf(dst.data() + old_sz, size_t(n) + 1, fmt, ap2);
    va_end(ap2);
    dst.resize(old_sz + size_t(n));
}

} // namespace xlat::ir
