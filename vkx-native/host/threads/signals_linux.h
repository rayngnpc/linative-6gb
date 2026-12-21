// Linux only: the real-time signals the gate and the CPU sampler use (Windows suspends threads instead).
#pragma once

#include <csignal>

namespace host {

// The signal stop_others_for_exit uses (SIGUSR2 belongs to the Windows layer's SuspendThread).
inline int exit_stop_signal() noexcept {
    return SIGRTMIN + 4;
}
// The signal GuestThread::visit_others asks each thread with.
inline int report_signal() noexcept {
    return SIGRTMIN + 5;
}
// The signal the CPU sampler's per-thread timers raise (app/src/sampler.h).
inline int sample_signal() noexcept {
    return SIGRTMIN + 6;
}

} // namespace host
