// Keys already down when the window gets the keyboard belong to whatever had it before (the Alt of Alt+Tab, the Enter
// that started the game from the launcher). SDL reports such modifiers as fresh presses after the focus change, so the
// game would see them go down with no press of the player's. They are kept from the game until released.
#pragma once

#include <bitset>
#include <cstddef>

namespace vkx {

class HeldAtFocus {
public:
    static constexpr std::size_t kKeys = 512; // SDL_SCANCODE_COUNT

    // The window got (`gained`) or lost the keyboard; `keys` is SDL's keyboard state at that moment.
    void focus(bool gained, const bool* keys, int count) {
        stale_.reset();
        if (!gained || !keys)
            return;
        for (int sc = 0; sc < count && std::size_t(sc) < kKeys; ++sc)
            if (keys[sc])
                stale_.set(std::size_t(sc));
    }

    // Whether a key event reaches the game. A stale key's presses and its release are dropped; the release clears it.
    bool pass(unsigned scancode, bool down) {
        if (scancode >= kKeys || !stale_.test(scancode))
            return true;
        if (!down)
            stale_.reset(scancode);
        return false;
    }

    bool any() const { return stale_.any(); }

private:
    std::bitset<kKeys> stale_;
};

} // namespace vkx
