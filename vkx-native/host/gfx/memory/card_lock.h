// The Radeon is shared by every checkout and by the hardware oracle, which take its lock only while they have work on
// it: the graphics layer and the GPU memory tests through their submitter's lease, xlat_vk around each submission,
// the oracle around each exchange. Other devices take nothing.
#pragma once

#include <vulkan/vulkan.h>

#include "os/file.h"

#include "os/file.h"

#include <string>

namespace host::gfx::memory {

// The Radeon's lock file, opened (not locked) for the submitter's lease (submitter.h), or kNoFd when `device` is not
// the Radeon or no lock applies. In run.sh's sandbox it is the file GFX_RADEON_PREBUILD_LOCK names (a prebuild; a game
// run's script holds the lock outside); elsewhere local/native/radeon.lock beside this program's checkout
// (<checkout>/native/host/...), the same file from every checkout.
os::Fd open_card_lock(VkPhysicalDevice device);

// Names the Radeon's lock file explicitly (the host's configuration), ahead of GFX_RADEON_PREBUILD_LOCK and the
// checkout default; an empty path returns to them.
void set_card_lock_path(std::string path);

// No Radeon lock in this process unless set_card_lock_path names one: neither GFX_RADEON_PREBUILD_LOCK nor the checkout
// default applies. For a host that reads no environment (nativ64 runs the game on the card alone, and the lock would
// cut it to one queue).
void set_card_lock_off();

} // namespace host::gfx::memory
