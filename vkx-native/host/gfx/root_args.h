#pragma once

// The parameter block every translated program receives as push constants (translator.md section 5): two 64-bit
// descriptor bases, then the root arguments packed exactly as the game's programs expect them in their launch
// registers (q41):
//   a descriptor table   one dword: the 32-bit game address of its first descriptor (the low window)
//   32-bit constants     one dword per value
//   a root SRV/UAV/CBV   two dwords: its final 64-bit device address
//   then, with flag 0x400, the resource-heap base and, with flag 0x800, the sampler-heap base (32 bits each).
// The shell copies dword k of the arguments to register base + k (s8 pixel and vertex, s4 compute, s16 mesh).

#include <cstddef>
#include <cstdint>
#include <functional>

#include "gfx/desc/root_signature.h"

namespace host::gfx {

inline constexpr uint32_t kRootHeapDirectlyIndexed = 0x400;    // CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
inline constexpr uint32_t kSamplerHeapDirectlyIndexed = 0x800; // SAMPLER_HEAP_DIRECTLY_INDEXED
inline constexpr uint32_t kMaxRootConstants = 64;      // D3D12's root signature limit (the builder uses 19 in one)
inline constexpr uint32_t kMaxRootArgumentDwords = 12; // the settled 64-byte block less the two bases

// Every 64-bit address the layer hands a program (a root view, a buffer descriptor's payload, a heap base) must be
// canonical in 48 bits: program code keeps 48 bits and ORs packed fields above them (VS_Clear: s1 = s9 | 0x10000, a
// stride), and translations sign-extend bit 47. Stops loudly otherwise; returns `a`.
uint64_t program_address(uint64_t a, const char* what);

// A root view as programs receive it, in registers or in a root table: bits 47:0 of its canonical final address, bits
// 63:48 zero. Program code ORs descriptor fields into the high dword (VS_Clear's stride; the builder's #26715 reads its
// store stride from bits 61:48 of a table entry), and translations sign-extend bit 47 back to canonical 64-bit, so an
// upper-half address (RADV) must not reach a program with bits 63:48 set. 0 (a null view) stays 0.
inline constexpr uint64_t kRootViewAddressMask = 0xFFFFFFFFFFFFull;
inline uint64_t root_view_address(uint64_t a, const char* what) {
    return a ? program_address(a, what) & kRootViewAddressMask : 0;
}

inline constexpr uint32_t kParameterBlockBytes = 64; // the settled block; the dispatch block follows at 64

struct ParameterBlock {
    uint64_t res_base = 0; // final(resource heap start) - its game address
    uint64_t smp_base = 0; // the same for the sampler heap
    uint32_t args[kMaxRootArgumentDwords] = {};
    uint32_t arg_dwords = 0;
    uint32_t bytes() const noexcept { return 16 + 4 * arg_dwords; }
};
static_assert(offsetof(ParameterBlock, args) == 16 && offsetof(ParameterBlock, arg_dwords) == kParameterBlockBytes,
              "the pushed block is the first 64 bytes of ParameterBlock");

// The values the list has set for one bind point (graphics or compute), indexed by root parameter.
struct RootValues {
    static constexpr uint32_t kMaxParameters = 64;
    static constexpr uint64_t kValueMask = (1ull << 56) - 1; // bits 63:56 are the binder's tag (root_binding.h)
    uint64_t value[kMaxParameters] = {};                     // table: GPU handle; root view: game address
    uint32_t constants[kMaxParameters][kMaxRootConstants] = {};
};

// Packs the arguments of `layout` in q41's order. `resolve(address)` gives the final device address of a root view
// (the memory component, after note_address_view). Stops loudly on a table handle above 4 GiB, more constants or
// dwords than the block holds, or a parameter type the format cannot express.
uint32_t pack_root_arguments(const RootLayout& layout, const RootValues& values, uint64_t resource_heap_va,
                             uint64_t sampler_heap_va, const std::function<uint64_t(uint64_t)>& resolve, uint32_t* out,
                             uint32_t max_dwords);

// The same from arrays: value[i] as RootValues::value, constants[i] as RootValues::constants.
uint32_t pack_root_arguments(const RootLayout& layout, const uint64_t* value,
                             const uint32_t (*constants)[kMaxRootConstants], uint64_t resource_heap_va,
                             uint64_t sampler_heap_va, const std::function<uint64_t(uint64_t)>& resolve, uint32_t* out,
                             uint32_t max_dwords);

inline constexpr uint32_t kMaxRootTableBytes = 256;

// Packs a root table: the parameters in order, a 32-bit constant one dword, a root view 8 bytes, no padding. `value`
// holds each root view's resolved final address (the binder resolves them); it is written as root_view_address keeps
// it (bits 63:48 zero, as in registers). Returns its bytes. Stops loudly on a descriptor table or heap flags (neither
// is in the builder's signatures, and the format has no place for them) or on more than kMaxRootTableBytes.
uint32_t pack_root_table(const RootLayout& layout, const uint64_t* value,
                         const uint32_t (*constants)[kMaxRootConstants], uint8_t* out);

// The dword count a layout's arguments take (q41 rule 4: the FSSM header's user-SGPR count less the driver block).
uint32_t root_argument_dwords(const RootLayout& layout);

} // namespace host::gfx
