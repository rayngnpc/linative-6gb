#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xlat {

// The trace buffer starts with this header, followed by one bit per 32-byte resource-heap slot.
struct HeapTraceHeader {
    uint64_t heap_address;
    uint64_t heap_bytes;
    uint32_t heap_written;
    uint32_t reserved;
};

constexpr uint32_t kHeapTraceSlotBytes = 32;
constexpr uint32_t kHeapTracePushOffset = 168;

// Instrument final single-entry-point SPIR-V. Leave the original module intact on failure.
bool instrument_heap_trace(std::vector<uint32_t>& words, uint32_t push_offset, std::string& why);

} // namespace xlat
