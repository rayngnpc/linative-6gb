// Internal to threads/ on Windows: a gated thread's state the gate's two Windows files share.
#pragma once

#include "threads/guest_thread.h"

#include <windows.h>

#include <cstdint>

// The non-unwinding jump exit_current takes (exit_jump_windows.S).
struct alignas(16) HostExitJump {
    uint8_t state[0x100];
};
extern "C" __attribute__((returns_twice)) int host_exit_jump_set(HostExitJump* j);
extern "C" [[noreturn]] void host_exit_jump_go(HostExitJump* j, int value);

namespace host {

struct GuestThread::Os {
    // This thread, for other threads to suspend and read (stop_others_for_exit).
    HANDLE handle = nullptr;
    // The boundary exit_current returns to: a jump that abandons the frames between, as Linux's siglongjmp does.
    HostExitJump exit_jump{};
    int saved_boundary_depth = 0;
    // The thread's ExitParkPoint depth and exit veto (its thread_locals), read while it is suspended.
    const int* park_point = nullptr;
    const int* exit_veto = nullptr;
    // The thread's ntdll-allocated static TLS block for each TLS index the gate hands out, read once at entry: ntdll
    // may move the array when a DLL with static TLS loads later, but never the blocks (p1-tls prototype).
    void* tls_blocks[kMaxStaticTlsSlots] = {};
};

} // namespace host
