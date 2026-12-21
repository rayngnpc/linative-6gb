#include "gfx/root_args.h"

#include <cstdio>
#include <cstring>

#include "gfx/gfx_abi.h"

namespace host::gfx {

namespace {
[[noreturn]] void stop_args(const char* what, uint64_t a) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "root arguments: %s (0x%llx)", what, static_cast<unsigned long long>(a));
    stop_loudly(buf, 0);
}
[[noreturn, gnu::noinline]] void stop_noncanonical_address(uint64_t a, const char* what) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "%s: final address not canonical in 48 bits (bits 63:47 differ)", what);
    stop_args(buf, a);
}
} // namespace

uint64_t program_address(uint64_t a, const char* what) {
    // Canonical in 48 bits: bits 63:47 all equal. Translations sign-extend the 48-bit
    // value, and drivers may hand out upper-half addresses (RADV does).
    const uint64_t top = a >> 47;
    if (__builtin_expect(top != 0 && top != 0x1FFFF, 0))
        stop_noncanonical_address(a, what);
    return a;
}

uint32_t root_argument_dwords(const RootLayout& layout) {
    uint32_t n = 0;
    for (const RootParameterLayout& p : layout.parameters)
        n += p.parameter_type == 0 ? 1 : p.parameter_type == 1 ? p.constants.num_32bit_values : 2;
    n += (layout.flags & kRootHeapDirectlyIndexed) ? 1 : 0;
    n += (layout.flags & kSamplerHeapDirectlyIndexed) ? 1 : 0;
    return n;
}

uint32_t pack_root_arguments(const RootLayout& layout, const RootValues& values, uint64_t resource_heap_va,
                             uint64_t sampler_heap_va, const std::function<uint64_t(uint64_t)>& resolve, uint32_t* out,
                             uint32_t max_dwords) {
    return pack_root_arguments(layout, values.value, values.constants, resource_heap_va, sampler_heap_va, resolve, out,
                               max_dwords);
}

uint32_t pack_root_arguments(const RootLayout& layout, const uint64_t* value,
                             const uint32_t (*constants)[kMaxRootConstants], uint64_t resource_heap_va,
                             uint64_t sampler_heap_va, const std::function<uint64_t(uint64_t)>& resolve, uint32_t* out,
                             uint32_t max_dwords) {
    if (layout.parameters.size() > RootValues::kMaxParameters)
        stop_args("more root parameters than the layer tracks", layout.parameters.size());
    if (root_argument_dwords(layout) > max_dwords)
        stop_args("arguments larger than the parameter block", root_argument_dwords(layout));
    uint32_t n = 0;
    for (size_t i = 0; i < layout.parameters.size(); ++i) {
        const RootParameterLayout& p = layout.parameters[i];
        switch (p.parameter_type) {
        case 0: { // table: the code uses the dword as the low half of a load base whose high half is 0
            const uint64_t h = value[i] & RootValues::kValueMask;
            if (h >> 32)
                stop_args("a descriptor table outside the low 4 GiB", h);
            out[n++] = uint32_t(h);
            break;
        }
        case 1:
            if (p.constants.num_32bit_values > kMaxRootConstants)
                stop_args("more than 64 root constants in one parameter", p.constants.num_32bit_values);
            for (uint32_t k = 0; k < p.constants.num_32bit_values; ++k)
                out[n++] = constants[i][k];
            break;
        case 2:
        case 3:
        case 4: { // a root view: its 48-bit final address (root_view_address)
            const uint64_t v = value[i] & RootValues::kValueMask;
            const uint64_t a = v ? root_view_address(resolve(v), "a root view") : 0;
            out[n++] = uint32_t(a);
            out[n++] = uint32_t(a >> 32);
            break;
        }
        default:
            stop_args("root parameter type", p.parameter_type);
        }
    }
    if (layout.flags & kRootHeapDirectlyIndexed) {
        if (resource_heap_va >> 32)
            stop_args("a resource heap outside the low 4 GiB", resource_heap_va);
        out[n++] = uint32_t(resource_heap_va);
    }
    if (layout.flags & kSamplerHeapDirectlyIndexed) {
        if (sampler_heap_va >> 32)
            stop_args("a sampler heap outside the low 4 GiB", sampler_heap_va);
        out[n++] = uint32_t(sampler_heap_va);
    }
    return n;
}

uint32_t pack_root_table(const RootLayout& layout, const uint64_t* value,
                         const uint32_t (*constants)[kMaxRootConstants], uint8_t* out) {
    if (layout.flags & (kRootHeapDirectlyIndexed | kSamplerHeapDirectlyIndexed))
        stop_args("a root table for a signature that indexes the heaps directly", layout.flags);
    if (layout.parameters.size() > RootValues::kMaxParameters)
        stop_args("more root parameters than the layer tracks", layout.parameters.size());
    uint32_t n = 0;
    auto put = [&](const void* p, uint32_t bytes) {
        if (n + bytes > kMaxRootTableBytes)
            stop_args("a root table larger than 256 bytes", n + bytes);
        std::memcpy(out + n, p, bytes);
        n += bytes;
    };
    for (size_t i = 0; i < layout.parameters.size(); ++i) {
        const RootParameterLayout& p = layout.parameters[i];
        switch (p.parameter_type) {
        case 1:
            if (p.constants.num_32bit_values > kMaxRootConstants)
                stop_args("more than 64 root constants in one parameter", p.constants.num_32bit_values);
            put(constants[i], p.constants.num_32bit_values * 4);
            break;
        case 2:
        case 3:
        case 4: {
            // `value[i]` is already resolved (an upper-half RADV address is canonical, not tagged: no kValueMask).
            // Bits 63:48 zero as in registers: stock #26715 reads its store stride from bits 61:48 of the entry.
            const uint64_t a = root_view_address(value[i], "a root view in a root table");
            put(&a, 8);
            break;
        }
        default:
            stop_args("a root table with a descriptor-table parameter (type)", p.parameter_type);
        }
    }
    return n;
}

} // namespace host::gfx
