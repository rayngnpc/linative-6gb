// NATIV64_SKIP_INTRO=1: the first movie of the process is put on its last frame once its first frame is decoded,
// paused and silent; a later movie plays as before. Uses the import wrappers (video_events_wrap_import) with fake
// Bink exports, so no Bink library is loaded.

#include "test_support/check.h"

#include "video_events.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

using host::test::report;

#ifndef MS
#define MS __attribute__((ms_abi))
#endif

struct Head { // the start of the structure that HBINK points at
    uint32_t width, height, frames, frame_num, last_frame_num;
    uint32_t rest[64];
};

int g_decoded = 0, g_waits = 0, g_paused = 0;
std::vector<uint64_t> g_volumes; // (track << 32) | volume, as the real export got them

int32_t MS real_do_frame(void* bink) {
    ++g_decoded;
    ++static_cast<Head*>(bink)->frame_num;
    return 0;
}
uint64_t MS real_wait(void*, uint64_t, uint64_t, uint64_t) { return ++g_waits, 1; }
uint64_t MS real_pause(void*, uint64_t on, uint64_t, uint64_t) { return g_paused = int(on), 1; }
uint64_t MS real_set_volume(void*, uint64_t track, uint64_t volume, uint64_t) {
    g_volumes.push_back((track << 32) | volume);
    return 1;
}
void MS real_close(void*) {}

template <typename F> F wrap(const char* name, F real) {
    return reinterpret_cast<F>(host::app::video_events_wrap_import(name, reinterpret_cast<void*>(real)));
}

} // namespace

int main() {
    setenv("NATIV64_SKIP_INTRO", "1", 1);
    auto do_frame = wrap("BinkDoFrame", &real_do_frame);
    auto wait = wrap("BinkWait", &real_wait);
    auto pause = wrap("BinkPause", &real_pause);
    auto set_volume = wrap("BinkSetVolume", &real_set_volume);
    auto close = wrap("BinkClose", &real_close);
    bool ok = do_frame && wait && pause && set_volume && close;

    Head intro{1920, 1080, 300, 1, 0, {}};
    set_volume(&intro, 1, 32768, 0); // before the first frame: kept, and silenced at the skip
    ok &= wait(&intro, 0, 0, 0) == 1 && g_waits == 1; // not decoded yet: the real wait runs
    ok &= do_frame(&intro) == 0 && g_decoded == 1;     // the first frame is decoded (no green planes)
    ok &= g_paused == 1 && intro.frame_num == 2;
    ok &= wait(&intro, 0, 0, 0) == 0 && g_waits == 1; // skipped: no more waiting
    ok &= intro.frame_num == intro.frames && intro.last_frame_num == intro.frames;
    ok &= do_frame(&intro) == 0 && g_decoded == 1; // no further frame is decoded
    ok &= g_volumes.size() == 3 && g_volumes[1] == 0 && g_volumes[2] == (1ull << 32); // all tracks at 0
    set_volume(&intro, 2, 32768, 0);
    ok &= g_volumes.back() == (2ull << 32); // stays silent
    close(&intro);

    Head later{1920, 1080, 100, 1, 0, {}};
    ok &= do_frame(&later) == 0 && g_decoded == 2 && wait(&later, 0, 0, 0) == 1; // a later movie plays
    ok &= later.frame_num == 2;
    report("video_intro_skip_first_movie_only", ok);
    return host::test::failures() ? 1 : 0;
}
