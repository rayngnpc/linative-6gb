// Linux only: the TEB the gate allocates for each guest thread (Windows uses the thread's real one).
#pragma once

#include "threads/teb.h"

namespace host {

struct alignas(64) LinuxTeb : Teb {
    void* tls_slots[kMaxStaticTlsSlots]; // what tls_array points at
    // Host field (no Windows offset; the game reads none past +0x68):
    // The stack-overflow reserve, [stack_reserve, stack_limit): no access until a fault in it is delivered as
    // STATUS_STACK_OVERFLOW (platform_linux/seh), which opens it for the dispatch, moves stack_limit down to it and
    // sets this to 0 (Windows' guaranteed stack below its guard page). 0: none, or used.
    uint64_t stack_reserve;
};

namespace detail {
// Zeroed heap memory aligned to max(align, 16) (a TEB, a TLS block). Throws when the heap refuses.
void* alloc_zeroed_aligned(size_t align, size_t bytes);
} // namespace detail

} // namespace host
