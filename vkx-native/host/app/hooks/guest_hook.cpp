#include "guest_hook.h"

#include <algorithm>
#include <cpuid.h>
#include <immintrin.h>

extern "C" {
uint64_t guest_hook_xsave_size = 0;
uint32_t guest_hook_xsave_mask = 0;
}

namespace host::app {
void guest_hook_configure() noexcept {
    // The legacy area and header (576 bytes), then each enabled component at its CPUID.(EAX=0xd, ECX=bit) offset.
    guest_hook_xsave_mask = uint32_t(_xgetbv(0) & 0xe7u);
    uint64_t size = 576;
    for (unsigned bit = 2; bit <= 7; ++bit)
        if (guest_hook_xsave_mask & (1u << bit)) {
            unsigned a = 0, b = 0, c = 0, d = 0;
            __cpuid_count(0xd, bit, a, b, c, d);
            size = std::max(size, uint64_t(b) + a);
        }
    guest_hook_xsave_size = size;
}
} // namespace host::app
