// Linux implementation of os/unwind.h: no-op, because platform_linux/seh queries PeLoader's own AddrSpan snapshots.
#include "os/unwind.h"

namespace host::os {

UnwindTable register_unwind_table(const void*, uint32_t, const void*, uint32_t, const char*, uint32_t* ntstatus_out) {
    if (ntstatus_out)
        *ntstatus_out = 0;
    return nullptr;
}

void unregister_unwind_table(UnwindTable) noexcept {}

void* find_guest_image_base(const void*) noexcept {
    return nullptr;
}

bool locate_guest_pc(uint64_t, const char**, uint32_t*) noexcept {
    return false;
}

void* pc_to_file_header(const void*, void** base_of_image) noexcept {
    if (base_of_image)
        *base_of_image = nullptr;
    return nullptr;
}

} // namespace host::os
