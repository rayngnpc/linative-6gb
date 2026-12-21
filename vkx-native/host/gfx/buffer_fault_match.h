// Where a device-fault address lands relative to a buffer descriptor (V#) an in-flight operation has bound: the byte
// offset and element a shader's index would have to reach for its access to touch the faulting page.
//
// A V# access forms `base + index * stride + offset` from a 32-bit index (or, with stride 0, a 32-bit byte offset), so
// a buffer view can reach at most 4 Gi elements past its base. A fault page past the view's end that a descriptor can
// reach names an out-of-range access through it as a candidate; the same descriptor at the same offset across runs
// (different bases) names the faulting access (the 2026-12-02 ScreenProbes_ActivateRays loss: u43 at +0x7fff0000 in
// two runs).
#pragma once

#include <cstdint>

namespace host::gfx {

struct BufferFaultMatch {
    bool hit = false;      // the faulting page is within the descriptor's reach
    uint64_t offset = 0;   // fault page's start past the base (0 when the page begins below the base)
    uint64_t element = 0;  // offset / stride (the byte offset where stride is 0)
    bool past_end = false; // past the view's `bytes` (num_records * stride, or num_records where stride is 0)
};

// `fault` and `precision` as VK_EXT_device_fault reports them (the page holding the faulting address and its size; 0
// precision means one byte).
constexpr BufferFaultMatch match_buffer_fault(uint64_t fault, uint64_t precision, uint64_t base, uint64_t bytes,
                                              uint32_t stride) noexcept {
    BufferFaultMatch m{};
    if (!base)
        return m;
    const uint64_t page_end = fault + (precision ? precision : 1);
    const uint64_t reach = (uint64_t(1) << 32) * (stride ? stride : 1u);
    if (page_end <= base || (fault > base && fault - base >= reach))
        return m;
    m.hit = true;
    m.offset = fault > base ? fault - base : 0;
    m.element = stride ? m.offset / stride : m.offset;
    m.past_end = m.offset >= bytes;
    return m;
}

} // namespace host::gfx
