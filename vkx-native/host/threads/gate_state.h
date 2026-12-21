// Internal to threads/: the state the gate's shared part (guest_thread.cpp) and its OS halves (guest_thread_<os>.cpp,
// static_tls_<os>.cpp) share.
#pragma once

#include "threads/guest_thread.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace host::detail {

// --- Module list state (guarded by loader_lock()) ---

struct ModuleRec {
    bool used = false;
    ModuleDesc desc;
    uint32_t slot = kInvalidTlsSlot;
    bool attached = false;
    bool thread_calls = true;
};

struct ModuleState {
    std::vector<ModuleRec> mods;      // indexed by ModuleId; entries are never moved to another id
    std::vector<ModuleId> init_order; // attached modules, in process-attach completion order
    std::vector<GuestThread*> live;   // every thread inside the gate
    std::array<bool, kMaxStaticTlsSlots> slot_used{};
    std::array<ModuleId, kMaxStaticTlsSlots> slot_owner{};
};
ModuleState& mstate();

// The calling thread's gate while it is inside it. Only GuestThread::begin writes a non-null pointer here.
extern constinit thread_local GuestThread* t_active_gate;
// ExitParkPoint depth and host locks held across a return to guest code, per thread (read by the exit stop).
extern constinit thread_local int t_park_point;
extern constinit thread_local int t_exit_veto;

// Stops the run loudly (host.stop, exit kGateViolationExitCode) naming the calling thread.
[[noreturn]] void fatal(const char* what, const char* why = nullptr) noexcept;

// --- Process exit (stop_others_for_exit) ---

// Publishes every registered module's image range (under loader_lock()), for in_guest_code.
void publish_guest_ranges();
bool in_guest_code(uint64_t pc) noexcept;
// Raised once the exit stop has begun.
extern std::atomic<bool> g_stopping;
// Records the stop's outcome for was_stopped_for_exit (once).
void publish_stop_result(const ExitStopResult& r);

// --- visit_others ---

// Tries the loader lock for the walk (it is never waited for: the stopping thread may hold it, or a stalled one).
bool try_lock_for_visit() noexcept;

} // namespace host::detail
