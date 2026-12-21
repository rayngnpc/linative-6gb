// What kind of FrameArena ring hazard the checking-mode verifier found when the title rotated a ring into a slot
// that a GPU reader has not finished with.
//
// The title keeps one frame in flight: grcGpuSubmit_RetireOlderFrame (0x142474740) returns once frame N-1 has
// retired, and gfxRangePool_RotateRings (0x1426784b0) then hands frame N+1 the slot frame N-1 used. A reader that was
// queued while that slot was current belongs to frame N-1, which the title waited for: if it is still running, the
// title's wait returned early (a fence published before its work finished), a reuse race. A reader queued while
// another slot was current belongs to frame N reading frame N-1's slot. The title does not wait for frame N before
// writing the slot again, so this one is the title's own cross-frame read; a slow GPU makes it overlap the writes.
// Bench 3060 and player 3090/9070 XT runs only show the cross-frame kind (descriptor at table offset 0x840, read by
// the next frame's pixel shaders).

#pragma once

#include <cstdint>

namespace host::gfx::memory {

enum class RingHazardKind : uint8_t {
    reuse = 0,      // the reader is from the frame that last owned the slot (the title waited for it)
    cross_slot = 1, // the reader is from a later frame reading this slot while another slot was current
};

// `slot`: the slot the ring rotated into. `reader_cur_slot`: the ring's current slot when the slot's last reader was
// queued. `reader_gen`/`rot_gen`: the ring's rotation count then and now (0 when the reader predates the first
// rotation the verifier saw: unknown, treated as reuse).
inline RingHazardKind ring_hazard_kind(uint32_t slot, uint32_t reader_cur_slot, uint64_t reader_gen,
                                       uint64_t rot_gen) noexcept {
    if (reader_gen == 0 || reader_gen >= rot_gen)
        return RingHazardKind::reuse;
    return reader_cur_slot == slot ? RingHazardKind::reuse : RingHazardKind::cross_slot;
}

inline const char* ring_hazard_kind_name(RingHazardKind k) noexcept {
    return k == RingHazardKind::cross_slot ? "cross_slot" : "reuse";
}

} // namespace host::gfx::memory
