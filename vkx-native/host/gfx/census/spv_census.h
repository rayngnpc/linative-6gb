#pragma once
// The access census's SPIR-V pass (diagnostic, opt-in), kept outside host/gfx/translator so census edits leave the
// translator's digest (HOST_TRANSLATOR_DIGEST, the pipeline store's alias key) unchanged. Built into vkx_translator.
#include <xlat/heap_trace.h>

#include <cstdint>
#include <string>
#include <vector>

namespace xlat {

// perf-frametime gate 67 (access census, diagnostic, opt-in): the census buffer a census variant writes, at the 64-bit
// device address in push bytes kPushOffset..+7. Header (HeapTraceHeader layout: heap_address, heap_bytes, heap_written,
// flags) then bitmaps, one bit an entry, OR-ed by atomics:
//   slots  resource-heap descriptor slots read (translated: physical loads inside [heap_address, +heap_bytes);
//          native-v1: loads from the heap-words SSBO, set 3 binding 4, word index / 8)
//   pageR/pageW  64 KiB pages ((address >> 16) & mask) a translated shader's physical loads / stores outside the heap
//          touched
//   ssboR/ssboW  native-v1 SSBO partition indices (set 3 binding 0) loaded from / stored or atomically updated through
//   imgW/texW  storage image / storage texel buffer array indices written (OpImageWrite, OpImageTexelPointer)
// Header flags: bit 0 a store, atomic or image write the census could not attribute (the granule is incomplete).
struct CensusLayout {
    static constexpr uint32_t kPushOffset = 184;
    static constexpr uint32_t kSlots = 64, kSlotBits = 1u << 20;
    static constexpr uint32_t kPageR = kSlots + kSlotBits / 8, kPageBits = 1u << 20;
    static constexpr uint32_t kPageW = kPageR + kPageBits / 8;
    static constexpr uint32_t kSsboR = kPageW + kPageBits / 8, kSsboBits = 1u << 19;
    static constexpr uint32_t kSsboW = kSsboR + kSsboBits / 8;
    static constexpr uint32_t kImgW = kSsboW + kSsboBits / 8, kImgBits = 1u << 20;
    static constexpr uint32_t kTexW = kImgW + kImgBits / 8, kTexBits = 1u << 16;
    static constexpr uint32_t kBytes = kTexW + kTexBits / 8;
};
bool instrument_census(std::vector<uint32_t>& words, std::string& why);

} // namespace xlat
