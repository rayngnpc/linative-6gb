#pragma once

#include "os/vm.h"

#include <cstddef>
#include <cstdint>

namespace host::app {
inline bool safe_read_bytes(uint64_t addr, void* out, size_t n) {
    return host::os::read_memory(addr, out, n);
}
} // namespace host::app
