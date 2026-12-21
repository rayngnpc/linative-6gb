#pragma once

// A recorded dispatch as the layer carries it to the pipeline's dispatch. List slot 14 counts thread groups. List
// slot 80 (the ray-tracing builder's) adds the console's DISPATCH_INITIATOR word (native/shader/hw/README.md,
// "Rehydration"): bit 0x20 USE_THREAD_DIMENSIONS makes x, y, z thread counts, so the last group in each dimension
// runs partial (lanes past the count do not exist; a program may count its work with s_bcnt1 of that group's exec
// mask); bit 0x8000 CS_W32_EN says the program runs 32-wide.
//
// How a partial last group reaches a translated program: the layer dispatches
// ceil(count / console group size) groups and pushes the thread counts in the dispatch block that follows the parameter
// block (push bytes 64-75; zero when the dispatch counts groups). The program's shell starts each lane whose global
// id is at or past the count with its exec bit clear, so the lane takes part in barriers and group-shared memory but
// is outside exec, as on the console. CS_W32_EN must agree with the translation's wave width (checked at pipeline
// binding once wave width is wired).

#include <cstdint>

namespace host::gfx {

inline constexpr uint32_t kInitiatorComputeShaderEn = 0x1;
inline constexpr uint32_t kInitiatorPartialTgEn = 0x2;
inline constexpr uint32_t kInitiatorUseThreadDimensions = 0x20;
inline constexpr uint32_t kInitiatorCsW32En = 0x8000;
inline constexpr uint32_t kInitiatorKnown =
    kInitiatorComputeShaderEn | kInitiatorPartialTgEn | kInitiatorUseThreadDimensions | kInitiatorCsW32En;

struct DispatchShape {
    bool ok = false;
    uint32_t count[3] = {}; // thread groups, or threads when by_threads
    bool by_threads = false;
    bool wave32 = false; // only meaningful when the initiator word was given (slot 80)
    uint32_t unknown_bits = 0;

    // Thread groups to launch for the console's group shape (the translation's description gives it; not the
    // workgroup a translation declares, which may be linearised and rounded up to whole waves); the threads block to
    // push (zeros when counting groups).
    void groups(const uint32_t console_group[3], uint32_t out[3]) const {
        for (int i = 0; i < 3; ++i)
            out[i] = by_threads ? (count[i] + console_group[i] - 1) / console_group[i] : count[i];
    }
    void thread_block(uint32_t out[3]) const {
        for (int i = 0; i < 3; ++i)
            out[i] = by_threads ? count[i] : 0;
    }
};

// slot: 14 (Dispatch) or 80 (extended); initiator: slot 80's word.
constexpr DispatchShape dispatch_shape(uint32_t slot, uint32_t x, uint32_t y, uint32_t z, uint32_t initiator) {
    DispatchShape s{};
    s.count[0] = x, s.count[1] = y, s.count[2] = z;
    if (slot == 80) {
        s.unknown_bits = initiator & ~kInitiatorKnown;
        s.by_threads = (initiator & kInitiatorUseThreadDimensions) != 0;
        s.wave32 = (initiator & kInitiatorCsW32En) != 0;
    }
    s.ok = s.unknown_bits == 0;
    return s;
}

} // namespace host::gfx
