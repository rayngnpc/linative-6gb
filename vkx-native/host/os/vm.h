// Virtual memory the host maps for itself, and the fixed address windows the game's memory lives in.
#pragma once

#include "os/file.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace host::os {

// `bytes` of zeroed read-write memory, given physical pages only as they are touched; null when the OS refuses.
void* map_zeroed(size_t bytes);
// As map_zeroed, placed in the low 2 GiB (Linux MAP_32BIT; Windows VirtualAlloc2 HighestEndingAddress < 2 GiB).
void* map_zeroed_low32(size_t bytes);
// As map_zeroed, placed within [min_addr, max_addr) and aligned to `align` (0 or a power of two).
// Returned memory is released with unmap().
void* map_zeroed_in_range(uint64_t min_addr, uint64_t max_addr, size_t bytes, size_t align);
void unmap(void* p, size_t bytes);
// `bytes` of address space no access reaches and no memory backs: at `at` when it is nonzero (null when anything is
// there; nothing is replaced), else where the OS chooses. Null when the OS refuses. unmap() gives it back.
void* reserve_inaccessible(uint64_t at, size_t bytes);
// As reserve_inaccessible, placed within [min_addr, max_addr) and aligned to `align` (0 or a power of two).
// Null when the OS refuses (vm_error() has errno / GetLastError()). Returned memory is released with unmap().
void* reserve_inaccessible_in_range(uint64_t min_addr, uint64_t max_addr, size_t bytes, size_t align);
// Copies `bytes` of this process's memory at `addr` into `out` if all of it is readable; false (nothing faults) when
// part of it is not mapped or not readable (Linux process_vm_readv; Windows ReadProcessMemory).
bool read_memory(uint64_t addr, void* out, size_t bytes);

// ---------------------------------------------------------------- fixed windows
// A window is address space at a fixed place that this process holds for the whole run (the game image's base,
// mem/'s three windows): reserved and inaccessible until a piece of it is committed or mapped, and never handed to
// anything else in the process. Pieces go back to reserved with release().
//
// Every address and size of a window operation is a multiple of kVmGranularity (Windows' allocation granularity,
// mem/'s page), except protect()'s (kVmPage). commit(), map_view() and release() replace whatever is in their range,
// as mmap(MAP_FIXED) does, but only whole pieces: a range that cuts through a piece an earlier commit() or map_view()
// made is busy on Windows, which can give back only whole views and allocations (Linux does not check). Code that
// replaces part of a run later maps the run in pieces of the size it replaces (mem/: one view per frame, or per run
// that is always replaced whole).
//
// Linux reserves a window with mmap(PROT_NONE, MAP_FIXED_NOREPLACE). Windows holds it as placeholders: the launcher
// (platform_windows/launch) reserves the windows in the suspended process before it runs and names them in
// kWindowsEnvVar, so nothing the process does at start-up (its stack, heaps, DLLs, ASLR) can take them first;
// claim_window() adopts such a window, or reserves it itself when no launcher named it. Commits and views replace
// placeholder pieces, split off as needed; release() turns them back into one placeholder. A commit or view over
// something is a release and then the commit or view: two calls or more on Windows, one mmap on Linux.
//
// Window operations are thread-safe; operations on overlapping ranges race as mmap calls would.

inline constexpr uint64_t kVmGranularity = 0x10000;
inline constexpr uint64_t kVmPage = 0x1000;

enum class Access : uint8_t { none, read, read_write, execute, read_execute, read_write_execute };

enum class VmResult : uint8_t {
    ok,
    taken,      // claim_window: part of the window is already in use (or the launcher's reservation is not whole)
    not_window, // the range is not inside one claimed window
    misaligned, // an address or size is not a multiple of the granularity, or the size is 0
    busy,       // (Windows) the range cuts through a commit or view (see above); nothing was changed
    refused,    // the OS refused: vm_error() has errno or GetLastError()
};
const char* to_string(VmResult r);
// The errno (Linux) or GetLastError() (Windows) of this thread's last window operation that returned refused or taken,
// or of its last commit_private or reserve_inaccessible_in_range that failed.
int vm_error();

// Takes [base, base + size) as a window of this process. claimed twice: ok (the same window).
VmResult claim_window(uint64_t base, uint64_t size);
// Gives the whole window back to the OS (tests; the host keeps its windows for the run).
VmResult release_window(uint64_t base);
// Zeroed private memory at [addr, addr + bytes), in place of what was there.
VmResult commit(uint64_t addr, uint64_t bytes, Access access);
// `bytes` of `section` from `offset` (a multiple of kVmGranularity) shared at [addr, addr + bytes), in place of what
// was there. The view keeps the section's pages alive when the section's handle is closed. A refused commit or view
// may leave the range released.
VmResult map_view(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access);
// map_view, but any kVmGranularity sub-range may later be replaced or released alone (mem/ remaps single pages of
// earlier runs), and protect() may later give any page any access up to read-write (or read-write-execute when
// `access` includes execute). Linux: one mmap, as map_view. Windows: maps the whole contiguous range as one splittable
// view (read-write or read-write-execute, lowered to `access` when narrower) and lazily splits it into surviving
// sub-views only if a later operation partially replaces or releases a sub-range.
VmResult map_view_granules(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access);
// Back to reserved and inaccessible: every commit and view inside [addr, addr + bytes) goes, and the range becomes
// one reserved piece (Windows: one placeholder).
VmResult release(uint64_t addr, uint64_t bytes);
// The access of committed or mapped memory, anywhere in the process (not only in windows); kVmPage units.
VmResult protect(uint64_t addr, uint64_t bytes, Access access);

// Memory that views share: a memfd on Linux, a pagefile-backed section on Windows, `bytes` long, zero-filled.
// kNoFd when the OS refuses (vm_error()). Close it with os::close().
Fd create_section(const char* name, uint64_t bytes);

// A view of `section` where the OS chooses, outside every window (the import stubs' execute and write views, gfx's
// aliases of frames); null when the OS refuses (vm_error()). unmap_view gives it back whole.
void* map_view_anywhere(Fd section, uint64_t offset, uint64_t bytes, Access access);
void unmap_view(void* view, uint64_t bytes);
// Leaves [p, p + bytes) out of the process's core dumps (Linux MADV_DONTDUMP): views of a whole sparse section, which a
// dump would otherwise fault in. False when the OS refuses. Windows: true, nothing to do (what a dump holds is chosen
// where the dump is written).
bool exclude_from_dumps(void* p, uint64_t bytes);

// Gives the memory behind [offset, offset + bytes) of `section` back to the system; the range reads zero after
// (Linux fallocate PUNCH_HOLE). False when the OS cannot: Windows cannot take pages back from a section that views
// map, so there the range keeps its pages and contents.
bool punch_hole(Fd section, uint64_t offset, uint64_t bytes);
// Whether punch_hole can take a mapped section's pages back.
#if defined(_WIN32)
inline constexpr bool kPunchesMappedSections = false;
// Whether replacing a sub-range of a multi-granule map_view_granules view lazily splits the OS view (Windows: true;
// Linux: false, mmap(MAP_FIXED) splits VMAs atomically in the kernel).
inline constexpr bool kSplitsViewsOnPartialReplace = true;
#else
inline constexpr bool kPunchesMappedSections = true;
inline constexpr bool kSplitsViewsOnPartialReplace = false;
#endif

// One run of a section: `bytes` from byte `offset`.
struct SectionRun {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};
// The runs of `section` one after another at one address the OS chooses, then zeroed private read-write memory up to
// `bytes` (so a device that imports host memory in sizes of its own finds all of it mapped); the base a multiple of
// `align` (a power of two; at least the page). Read-write. No runs: aligned zeroed memory. Null when the OS refuses
// (vm_error()). unmap_runs gives back all of it. Windows maps whole granules only: every offset, run and the base
// are multiples of kVmGranularity there, or it refuses (misaligned).
void* map_runs_anywhere(Fd section, std::span<const SectionRun> runs, uint64_t bytes, uint64_t align);
void unmap_runs(void* base, uint64_t bytes);

// ---------------------------------------------------------------- frame sections
// mem/'s frame file: a section that window views share, given memory only where it is committed, with one read-write
// view of all of it for the host (storage writes frames through it). Offsets and sizes are kVmGranularity multiples.
// Linux: a memfd sealed at its size (/dev/udmabuf takes only such a file), which needs no commit; zeroing punches
// holes, so the memory goes back to the system. Windows: a SEC_RESERVE pagefile section, committed through the host
// view, so commit charge follows the frames in use; zeroing writes zeros through the host view, and the pages stay
// committed (P3: 14x cheaper than a punch, and nothing to do on the next allocation).
struct FrameSection {
    Fd fd = kNoFd;
    uint8_t* host = nullptr; // [0, bytes)
    uint64_t bytes = 0;
};
// False (vm_error()) when the OS refuses; nothing is left open then.
bool create_frame_section(const char* name, uint64_t bytes, FrameSection& out);
// Gives [offset, offset + bytes) memory before frames there are used. False (vm_error()) at the commit limit.
bool commit_frames(const FrameSection& section, uint64_t offset, uint64_t bytes);
// Makes [offset, offset + bytes) read zero in every view. False (vm_error()) when the OS refuses.
bool zero_frames(const FrameSection& section, uint64_t offset, uint64_t bytes);
// Discards the physical RAM backing [offset, offset + bytes) of `section` when no reader depends on its contents
// (dead pool frames whose next allocation writes before reading). When `bytes != 0`, both `offset` and `bytes` must
// be multiples of `kVmGranularity` (otherwise returns false with EINVAL / ERROR_INVALID_PARAMETER). Contents after
// discard are unspecified (Linux: fallocate PUNCH_HOLE zeroes on next fault; Windows: DiscardVirtualMemory on
// section.host evicts working-set pages and releases physical frames while keeping the pages committed and mapped).
// False (vm_error()) when the OS refuses.
bool discard_frames(const FrameSection& section, uint64_t offset, uint64_t bytes);
// Whether discard_frames can release physical RAM from a mapped frame section.
inline constexpr bool kDiscardsFrames = true;

enum class VmState : uint8_t { free, reserved, committed, mapped };
struct VmRegion {
    uint64_t base = 0;       // the run of pages around the address with the same state and access (Windows: inside one
                             // allocation, and a free run from the address's page)
    uint64_t alloc_base = 0; // base of the enclosing allocation (Linux: same as base; Windows: AllocationBase)
    uint64_t size = 0;
    VmState state = VmState::free;
    Access access = Access::none; // reserved and free: none
    bool is_image = false;
};
// What is at `addr` (Linux reads /proc/self/maps: tests and diagnostics, not hot paths).
VmRegion query(uint64_t addr);
// Summarises the largest non-free mappings occupying [min_addr, max_addr) for diagnostics (e.g. when a near-image
// stub reservation is refused), naming the owning module or mapped file when known (Windows: VirtualQuery +
// GetModuleFileNameW / K32GetMappedFileNameW; Linux: /proc/self/maps). Returns "none" when the range is free.
std::string describe_va_occupants(uint64_t min_addr, uint64_t max_addr, size_t max_entries = 6);

// ---------------------------------------------------------------- private VirtualAlloc-style allocations
struct VmRange {
    uint64_t base = 0;
    uint64_t size = 0;
    bool operator==(const VmRange&) const = default;
};
// Whether [start, start + size) meets any of `ranges` (a range that wraps past 2^64 meets everything).
bool overlaps_any(uint64_t start, uint64_t size, std::span<const VmRange> ranges);
// 64 KiB-aligned anonymous private memory outside `avoid` ranges (for Win32 VirtualAlloc/VirtualFree).
void* alloc_private_64k(void* hint, size_t size, Access access, bool commit, std::span<const VmRange> avoid);
bool commit_private(void* addr, size_t size, Access access);
bool decommit_private(void* addr, size_t size);
void free_private(void* base, size_t size);
// Commits private memory at exact address `at` without replacing any existing mapping; null on collision or refusal.
void* alloc_private_at(uint64_t at, size_t bytes, Access access);

// Contiguous [code_exec (RX) | data (RW)] block with a separate writable alias `code_write` (RW) of `code_exec`, so
// generated thunks can reach `data` via RIP-relative offsets while keeping code W^X.
struct CodeDataBlock {
    uint8_t* code_exec = nullptr;
    uint8_t* code_write = nullptr;
    size_t code_size = 0;
    uint8_t* data = nullptr;
    size_t data_size = 0;
};
bool allocate_code_data_block(size_t min_code_bytes, size_t min_data_bytes, CodeDataBlock& out);

// ---------------------------------------------------------------- the launcher's hand-off
// The launcher names the windows it reserved in this variable: "base+size" pairs in hex, comma-separated
// ("0x140000000+0xb070000,0xe0000000+0x20000000"). The process reads it once, at its first claim_window, and clears it
// so that its own children do not believe they hold the windows.
inline constexpr const char* kWindowsEnvVar = "VKX_VA_WINDOWS";
std::string format_windows(std::span<const VmRange> windows);
// False (and `out` unchanged) on any malformed entry.
bool parse_windows(std::string_view text, std::vector<VmRange>& out);

} // namespace host::os
