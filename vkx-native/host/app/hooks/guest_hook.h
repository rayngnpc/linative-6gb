#pragma once
// The state the guest-hook save (guest_hook.inc) needs: the XSAVE mask and area size of this CPU's enabled state.

#include <cstdint>

extern "C" {
extern uint64_t guest_hook_xsave_size;
extern uint32_t guest_hook_xsave_mask;
}

namespace host::app {
// Sizes the XSAVE area for the enabled x87/SSE/AVX/AVX-512 state (XCR0 & 0xe7). Call before a stub that uses
// GUEST_HOOK_ENTER_ALL can run; idempotent.
void guest_hook_configure() noexcept;
} // namespace host::app
