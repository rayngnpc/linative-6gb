// The checking-mode ring verifier tells the title's cross-frame reads from reuse races.
//
// Bench 3060 (and player 3090 / 9070 XT) runs logged hundreds of mem.frame_arena_ring_hazard errors on pool 1, all
// from a reader queued in the frame just before the rotation while the other slot was current: the next frame reading
// the previous frame's slot, which the title's one-frame retire wait does not cover. They now go to
// mem.frame_arena_ring_cross_read (a warning, counted in Stats::frame_suffix_ring_cross_reads); a reader from the
// frame that owned the slot stays an error.
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/ring_hazard_kind.h"

#include <cstdio>

using namespace host::gfx::memory;

static int failures = 0;
static void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++failures;
}

int main() {
    // The rule itself.
    expect(ring_hazard_kind(1, 0, 374, 375) == RingHazardKind::cross_slot, "reader from the next frame, other slot");
    expect(ring_hazard_kind(1, 1, 373, 375) == RingHazardKind::reuse, "reader from the frame that owned the slot");
    expect(ring_hazard_kind(1, 0, 0, 375) == RingHazardKind::reuse, "reader before the first rotation: unknown");
    expect(ring_hazard_kind(1, 0, 375, 375) == RingHazardKind::reuse, "reader stamped at this rotation: unknown");

    // Through the verifier: pool 1, two 1 MiB slots, readers queued at ExecuteCommandLists (pending, so no device
    // is needed for the check).
    GpuMemory gm;
    gm.set_frame_arena_suffix_check_for_test(true);
    constexpr uint64_t base = 0xe5500000ull, stride = 0x100000ull;
    gm.register_frame_arena_check_ring(FrameArenaCheckRingId::RangeEPool1, base, stride, 2);
    const uint32_t slot0 = gm.frame_arena_ring_slot_bit(base + 0x3ac0, 12);
    const uint32_t slot1 = gm.frame_arena_ring_slot_bit(base + stride + 0x110, 12);
    expect(slot0 && slot1 && slot0 != slot1, "slot bits for both slots");

    gm.check_frame_arena_ring_rotate(FrameArenaCheckRingId::RangeEPool1, 0, 0x1426786c9); // frame N works in slot 0
    gm.note_frame_arena_ring_reader_queued(slot1); // ...and reads frame N-1's slot 1
    gm.check_frame_arena_ring_rotate(FrameArenaCheckRingId::RangeEPool1, 1, 0x1426786c9); // frame N+1 takes slot 1
    Stats s = gm.stats();
    expect(s.frame_suffix_ring_wrap_hazards == 1, "the next frame's read of slot 1 is a hazard");
    expect(s.frame_suffix_ring_cross_reads == 1, "...of the cross-frame kind");

    gm.note_frame_arena_ring_reader_queued(slot1); // frame N+1 reads its own slot 1
    gm.check_frame_arena_ring_rotate(FrameArenaCheckRingId::RangeEPool1, 0, 0x1426786c9);
    gm.check_frame_arena_ring_rotate(FrameArenaCheckRingId::RangeEPool1, 1, 0x1426786c9); // N+3 takes slot 1 back
    s = gm.stats();
    expect(s.frame_suffix_ring_wrap_hazards == 2, "a reader from the slot's own frame still pending is a hazard");
    expect(s.frame_suffix_ring_cross_reads == 1, "...of the reuse kind, not counted as a cross-frame read");

    return failures ? 1 : 0;
}
