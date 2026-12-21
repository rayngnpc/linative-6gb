#pragma once

#include <cstdint>
#include <cstring>

namespace host::gfx::xlat_detail {

struct ChangedPushRange {
    uint32_t begin, end;
};

// Only the first comparable bytes have a known prior value. An unknown suffix must be written.
// Return offsets relative to the caller's span, not the entire push block.
//
// The range moves in whole 8-byte words. Every span starts on an 8-byte push offset (0, 64 or 80), so
// a returned range never covers only half of a 64-bit PUSH_ADDRESS table slot. NVIDIA 620/621 drivers
// on RTX 30/40 cards fault when vkCmdPushDataEXT rewrites only the low or high dword of such a slot
// (reported on the public tracker, issue 18). The 5090 never showed it. Writing whole words costs at
// most 4 extra bytes per side.
inline ChangedPushRange changed_push_range(const uint8_t* data, const uint8_t* prior, uint32_t bytes,
                                           uint32_t comparable) {
    uint32_t begin = 0, end = bytes;
    while (begin + 8u <= comparable && std::memcmp(data + begin, prior + begin, 8) == 0)
        begin += 8u;
    // Trimming from the end keeps 8-byte alignment only when the span is a whole number of words.
    if (end == comparable && end % 8u == 0) {
        while (end >= begin + 8u && std::memcmp(data + end - 8u, prior + end - 8u, 8) == 0)
            end -= 8u;
    }
    return {begin, end};
}

} // namespace host::gfx::xlat_detail
