#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace host::gfx::memory {

// One entry per streaming alias page, only with GPU resource history enabled.
// Protected by state_mu. The sequence numbers are FIFO MapTiles submissions,
// not Vulkan completion values. Zero means no queued operation was involved.
struct AliasPageHistory {
    enum class Event : uint8_t { Never, Bind, Replace, Unbind, Rollback, Release };
    uint64_t bind_submit = 0;
    uint64_t clear_submit = 0;
    uint32_t last_frame = 0;
    Event last = Event::Never;

    void record(uint32_t old, uint32_t frame, uint64_t submit, Event clear = Event::Unbind) noexcept {
        if (old == frame) return;
        if (old) clear_submit = submit;
        if (frame) {
            bind_submit = submit;
            last_frame = frame;
            last = old ? Event::Replace : Event::Bind;
        } else {
            last_frame = old;
            last = clear;
        }
    }

    const char* event() const noexcept {
        switch (last) {
        case Event::Never: return "never_bound";
        case Event::Bind: return "bind";
        case Event::Replace: return "replace";
        case Event::Unbind: return "unbind";
        case Event::Rollback: return "rollback";
        case Event::Release: return "release";
        }
        return "unknown";
    }
};

inline std::string alias_page_details(uint64_t page_va, uint32_t generation, uint32_t current_frame,
                                      uint64_t unmap_seq, const AliasPageHistory* history) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "page=0x%llx bind_gen=%u current_frame=%u unmap_seq=%llu history=%s",
                  static_cast<unsigned long long>(page_va), generation, current_frame,
                  static_cast<unsigned long long>(unmap_seq), history ? history->event() : "off");
    std::string text(buf);
    if (history) {
        std::snprintf(buf, sizeof buf, " last_frame=%u bind_submit_seq=%llu clear_submit_seq=%llu", history->last_frame,
                      static_cast<unsigned long long>(history->bind_submit),
                      static_cast<unsigned long long>(history->clear_submit));
        text += buf;
    }
    return text;
}
} // namespace host::gfx::memory
