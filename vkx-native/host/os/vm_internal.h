// What vm.cpp (the window table, argument checks, the launcher's hand-off) asks of vm_linux.cpp / vm_windows.cpp. The
// shared part has checked that every range is aligned, non-empty and inside one claimed window (reserve_window and
// free_window take the window itself).
#pragma once

#include "os/vm.h"

namespace host::os::vm_os {

// The window as this process's reservation: `named` when the launcher said it reserved it (Windows adopts it).
VmResult reserve_window(uint64_t base, uint64_t size, bool named);
VmResult free_window(uint64_t base, uint64_t size);
VmResult commit(uint64_t addr, uint64_t bytes, Access access);
VmResult map_view(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access);
VmResult map_view_granules(uint64_t addr, uint64_t bytes, Fd section, uint64_t offset, Access access);
VmResult release(uint64_t addr, uint64_t bytes);
// Not limited to windows; `addr` and `bytes` are kVmPage multiples.
VmResult protect(uint64_t addr, uint64_t bytes, Access access);

// Records errno / GetLastError() for vm_error() and returns `r` (each OS's file).
VmResult fail(VmResult r);
// What fail() records.
void set_error(int error);

// One coalesced non-free span overlapping a queried VA window (for describe_va_occupants).
struct VaOccupant {
    uint64_t base = 0;
    uint64_t bytes = 0;
    std::string owner; // module/file basename, or "private" / "mapped"
    const char* kind = "private";
};
// Formats the largest `max_entries` occupants plus `max_free` into a concise single-line summary.
std::string format_va_occupants(std::vector<VaOccupant> items, uint64_t max_free, size_t max_entries);

#if defined(_WIN32)
// Installs fault_windows.cpp's vectored exception handler if not already installed, so concurrent readers touching
// surviving sibling pages during a lazy Windows view split are caught and retried seamlessly.
void ensure_fault_dispatcher() noexcept;
// Called at the very front of fault_windows.cpp's access-violation dispatcher. If `addr` lies in the surviving sibling
// range of an active or just-completed lazy view split and is now accessible for `access_type` (0=read, 1=write,
// 8=execute), waits for any in-progress split to finish and returns true so the faulting instruction is retried.
bool wait_if_splitting_view(uint64_t addr, uint8_t access_type) noexcept;
#endif

} // namespace host::os::vm_os
