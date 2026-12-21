#pragma once

// Commit-contract write guard (--checking ONLY; never installed in production).
// Arms committed 4 KiB pages of FrameArena's cached suffix and ArenaChunk CPU views ReadOnly; on SIGSEGV/access fault
// the handler records {address, writer}, promotes the page ReadWrite, and lets the store proceed so GpuMemory can
// verify that every CPU mutation is followed by an explicit commit (writes_without_commit == 0).

#include <cstddef>
#include <cstdint>

namespace host::gfx::memory::guard {

enum class Level : uint8_t { ReadWrite, ReadOnly };

// Reserves the bitmaps (no memory until touched) and installs the fault handler, chaining to the previous one.
void install();
bool installed();
// Restores previous handlers and releases the bitmaps (after every writer has stopped).
void uninstall();
// Lock-free frame lookup used by the handler to record which frame a fault hit (optional).
void set_frame_lookup(uint64_t (*fn)(uint64_t va));
uint64_t protect_failures();
// Test hook called between promotion's mprotect and level-bit clear (must be async-signal-safe).
void set_promotion_hook_for_test(void (*fn)());
uint64_t mprotect_calls();

// Sets the level of [va, va + n*4K) (one mprotect).
void set_level(uint64_t va, uint64_t n, Level level);
// The CPU side replaced or removed the mapping: forget the pages, no mprotect.
void forget_pages(uint64_t va, uint64_t n);
Level level_of(uint64_t va);
bool any_guarded(uint64_t va, uint64_t n);

struct Fault {
    uint64_t address;
    uint64_t writer;
    uint32_t frame;
    uint32_t gen;
};
// Completed writes to ReadOnly-guarded pages, oldest first. Returns how many were drained.
size_t take_faults(Fault* out, size_t max);
uint64_t dropped_faults();
uint64_t total_faults();

} // namespace host::gfx::memory::guard
