#pragma once

// Shader-facing push-constant and diagnostic fault-ring layout constants shared with `host/gfx/translator/`.
//
// The host's runtime `RangeTable`, `RangeRegistry`, and the translator's `range_lookup`/`split_span` codegen have
// been deleted (DESIGN.md §4): zero game programs look up guest addresses at runtime. Push bytes 120–127
// (`kRangeTablePushOffset`) and the 64 KiB safe page they point at are owned by `SafePage` (`gfx/safe_page.h`), which
// provides:
//   - guarded-load safe-readable bytes (`kSafeReadableBytes` at offset 0), and
//   - a static 32-byte diagnostic header (`DiagHeader`, set 2 binding 5) carrying `fault_buffer` at byte offset 24
//     for `--loop-guard` (`kFaultLoopTrip`) and `--sampler-faults` (`kFaultUnwrittenSampler`).

#include <cstddef>
#include <cstdint>

namespace host::gfx {

inline constexpr uint32_t kRangeHeaderBytes = 32;
inline constexpr uint32_t kRangeTablePushOffset = 120; // SafePage address (push bytes 120-127)
inline constexpr uint32_t kSafeReadableBytes = 16;     // guarded-load readable span at SafePage + 0
inline constexpr uint32_t kRangeTableSet = 2;
inline constexpr uint32_t kRangeTableBinding = 5;  // set kRangeTableSet
inline constexpr uint32_t kRangeHeaderMembers = 5; // count, reserved, read_sink, write_sink, fault_buffer
struct DiagHeader {
    uint32_t count = 0;
    uint32_t reserved = 0;
    uint64_t read_sink = 0;
    uint64_t write_sink = 0;
    uint64_t fault_buffer = 0;
};
static_assert(sizeof(DiagHeader) == kRangeHeaderBytes);
static_assert(offsetof(DiagHeader, fault_buffer) == 24);

struct AddressFault {
    uint64_t address = 0; // kFaultLoopTrip / kFaultUnwrittenSampler: instruction byte offset in the program
    uint32_t program = 0;
    uint32_t flags = 0;
};
inline constexpr uint32_t kFaultStore = 1, kFaultLoopTrip = 2, kFaultUnwrittenSampler = 4, kFaultWritten = 0x80000000u;
inline constexpr uint32_t kFaultCapacity = 256;
inline constexpr uint32_t kFaultHistoryCap = 256;
struct FaultBufferHeader {
    uint32_t count = 0, capacity = kFaultCapacity;
    uint64_t reserved = 0;
};
inline constexpr uint64_t kSinkBytes = 64 * 1024;

} // namespace host::gfx
