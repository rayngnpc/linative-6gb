#pragma once

// The guest-thread gate and the process's list of initialised modules.
//
// Thread lifetime (Microsoft DllMain, ExitThread, ExitProcess, _endthreadex, DisableThreadLibraryCalls, PE TLS
// directory; where Microsoft does not specify order, Wine's LdrShutdownThread/thread_attach):
//   Start: (1) pthread_create; (2) TEB, 256 KiB alternate signal stack (with guard page), copy of every registered
//     module's static TLS template, %gs = TEB, join live list; (3) prepare hook (Win32 identity; holds suspended
//     threads before any guest code); (4) DLL_THREAD_ATTACH under loader_lock() in init order (TLS callbacks, then
//     DllMain; lpReserved = null); (5) body.
//   Dynamic load while threads exist: ModuleList::add installs the TLS template on every live guest thread under
//     loader_lock(); existing threads get no DLL_THREAD_ATTACH from it, only DLL_THREAD_DETACH on exit; threads
//     started afterwards get both.
//   Exit (body return, or ExitThread/_endthreadex via exit_current which abandons guest frames without unwinding):
//     (1) exiting hook (FLS callbacks, still inside gate); (2) DLL_THREAD_DETACH under loader_lock() in reverse
//     init order; (3) leave live list, free TLS blocks and TEB, %gs = 0; (4) completed hook (abandon mutexes, retire
//     TID, signal handle); (5) pthread ends and pooled alt stack returns on join. pthread_exit or cancellation inside
//     the gate stops loudly (exit 126).
//
// That is the Linux gate (guest_thread_linux.cpp, static_tls_linux.cpp). On Windows (guest_thread_windows.cpp,
// static_tls_windows.cpp) a guest thread is an ordinary Windows thread (CreateThread, or any thread that enters) and
// its TEB, %gs, stack and static TLS array are the real ones: the gate copies each registered template into the block
// ntdll allocated for the module's TLS index on that thread (the host executable is a stub whose only TLS is the
// game's slot-0 reserve, and two reserve DLLs give the indices for package DLLs with static TLS: os/host_program.cmake,
// platform_windows/tls/), ntdll frees the blocks at thread exit, there is no alternate signal stack, and other threads
// are stopped and visited with SuspendThread instead of signals.

#include "diag/timeline.h"
#include "os/unwind.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "threads/teb.h"

namespace host {

inline constexpr size_t kDefaultGuestStackBytes = 8u * 1024u * 1024u;
inline constexpr int kGateViolationExitCode = 126;
// How long stop_others_for_exit waits for every other gated thread to reach a safe point.
inline constexpr int kExitStopGraceMs = 200;
// How long visit_others waits for one thread to answer before it visits it from outside.
inline constexpr int kReportAnswerMs = 20;

// What a gated thread is blocked on, named by the host code that blocks it (a wait on the guest's behalf, or long work
// the guest waits through): the stop report prints it for every guest thread, so a stall names its cause.
struct WaitNote {
    const char* what = nullptr; // static text: "WaitForSingleObject (event)", "building a graphics pipeline"
    uint64_t object = 0;        // the handle or address waited on, or the work's identity
    uint64_t since_ns = 0;      // CLOCK_MONOTONIC
};

// The host API choke point a gated thread is currently inside (set on entry, cleared on return via CallScope).
// Unlike the run log's "last call" (which persists after return), this is non-null only while the call is still
// in flight, so stop.txt names calls that never returned (e.g. wedged inside a driver or blocking host path).
struct CallNote {
    const char* call = nullptr; // static text: "Queue#32 PresentX", "vkQueuePresentKHR"
    uint64_t since_ns = 0;      // CLOCK_MONOTONIC
};

// What stop_others_for_exit did: threads stopped at a safe point, and threads that did not reach one in time
// (still running; the caller must then end the process without process detach).
struct ExitStopResult {
    size_t stopped = 0;
    size_t unstopped = 0;
    std::vector<uint64_t> stopped_kernel_tids;
    // The loader lock was not free within kExitStopGraceMs (a thread is held inside a DLL notification): no
    // thread was asked to stop, and process detach must be skipped.
    bool loader_busy = false;
};

// A host lock the guest can hold across a return to guest code (the C runtime's _lock_file): while a thread's
// count is above zero, process exit never stops it, even in guest code or a park point. Signal-safe to read.
void exit_veto_enter() noexcept;
void exit_veto_leave() noexcept;

// Bytes of every alternate signal stack the gate installs (from a pool, each with a guard page below it). A
// spawned guest thread's is taken by its creator and returned when the thread is joined, after the kernel thread
// is gone, so the thread itself makes a single sigaltstack call. A thread entering with enter_current keeps a
// stack it already has when that is at least kMinAltStackBytes.
inline constexpr size_t kAltStackBytes = 256u * 1024u;
inline constexpr size_t kMinAltStackBytes = 64u * 1024u;

enum class TlsReason : uint32_t {
    ProcessDetach = 0,
    ProcessAttach = 1,
    ThreadAttach = 2,
    ThreadDetach = 3,
};

using TlsCallbackRaw = void(__attribute__((ms_abi)) *)(void* module_base, uint32_t reason, void* reserved);

// The process-wide loader lock: module loading, initialisation (process attach and detach) and every thread's
// attach and detach notifications are serialised by it, as Windows serialises entry points under its loader
// lock. Recursive, because an entry point may load another module.
std::recursive_timed_mutex& loader_lock();

// What the loader tells the thread gate about a mapped module.
struct ModuleDesc {
    std::string name;
    void* base = nullptr;
    // Static TLS (IMAGE_TLS_DIRECTORY64); has_tls is false for a module without a TLS directory.
    bool has_tls = false;
    bool reserve_slot_zero = false; // the main executable: slot 0
    const uint8_t* raw_template = nullptr;
    uint32_t raw_size = 0;
    uint32_t zero_fill = 0;
    uint32_t alignment = 16;
    std::vector<TlsCallbackRaw> tls_callbacks;
    // DllMain for a DLL with an entry point; null for the executable (its entry point is not an initialiser).
    void* dll_entry = nullptr;
    // Bytes mapped at `base` (SizeOfImage): code in [base, base + image_size) is guest code.
    uint64_t image_size = 0;
};

using ModuleId = uint32_t;
inline constexpr ModuleId kInvalidModule = 0xFFFFFFFFu;

// The modules the thread gate notifies, in the order their process attach completed (Windows' initialisation
// order: dependencies before their importers, the executable after the DLLs it imports).
class ModuleList {
  public:
    static ModuleList& global();

    // Registers a mapped module. Its static TLS slot (if any) is allocated and a fresh copy of its template is
    // installed on every live guest thread before this returns; threads started later copy it themselves.
    // The module receives no notification until process_attach.
    ModuleId add(const ModuleDesc& desc);
    uint32_t tls_slot(ModuleId id) const;

    // On the calling gated thread: TLS callbacks then the entry point with DLL_PROCESS_ATTACH and `static_load`
    // as lpReserved's meaning (non-null for a module loaded with the process, null for LoadLibrary). On success the
    // module joins the initialisation order (threads started from now on receive DLL_THREAD_ATTACH from it; every
    // thread that exits receives DLL_THREAD_DETACH from it). An entry point returning FALSE is answered with
    // DLL_PROCESS_DETACH with a null lpReserved ("the DLL load failed"), and false is returned.
    bool process_attach(ModuleId id, bool static_load);
    // TLS callbacks then the entry point with DLL_PROCESS_DETACH (lpReserved non-null when the process is ending,
    // null for FreeLibrary), and the module leaves the initialisation order. A module that never attached is left
    // alone. Thread notifications always pass a null lpReserved.
    void process_detach(ModuleId id, bool process_terminating);
    // Releases the module's static TLS slot (freeing its block on every live thread). It must not be attached,
    // unless `drop_attached` (the loader is going away without delivering process detach): then it simply leaves
    // the initialisation order without a notification.
    void remove(ModuleId id, bool drop_attached = false);

    bool attached(ModuleId id) const;
    // DisableThreadLibraryCalls: the module's entry point stops receiving DLL_THREAD_ATTACH/DETACH (its TLS
    // callbacks still do, as on Windows). Returns false when no module starts at `base`.
    bool disable_thread_calls(const void* base);

    // Counts for tests and diagnostics.
    size_t live_threads() const;
    size_t used_tls_slots() const;
};

namespace detail {
// The calling thread's TEB address while it is inside the gate, else 0. Read by the inline gate check.
extern __thread uint64_t t_gate_teb;
extern bool g_have_fsgsbase;
[[noreturn]] void gate_violation(const void* target_address) noexcept;

inline uint64_t current_gs_base() noexcept {
    if (__builtin_expect(g_have_fsgsbase, 1)) {
        uint64_t v;
        __asm__ volatile("rdgsbase %0" : "=r"(v));
        return v;
    }
    return read_gs_base();
}
} // namespace detail

// Verifies the calling thread entered through the gate and its hardware %gs base is its TEB.
// Terminates immediately with a diagnostic if not.
#if defined(VKX_NATIV64_THREADS)
// vkx under nativ64 (shim/threads/guest_thread_nativ64.cpp): nativ64 makes the title's threads and sets each one's
// %gs base to its TEB, so a thread may call guest code when its %gs base is not 0.
inline void verify_guest_entry_gate(const void* target_address) noexcept {
    if (__builtin_expect(target_address == nullptr || detail::current_gs_base() == 0, 0)) {
        detail::gate_violation(target_address);
    }
}
#else
inline void verify_guest_entry_gate(const void* target_address) noexcept {
    const uint64_t teb = detail::t_gate_teb;
    if (__builtin_expect(teb == 0 || target_address == nullptr || detail::current_gs_base() != teb, 0)) {
        detail::gate_violation(target_address);
    }
}
#endif

// Typed callable for every Win64 guest function pointer (entry point, DllMain, TLS callback, guest callback).
// Makes calling guest code without passing the gate fail immediately.
template <typename Signature> class GuestFn;

template <typename R, typename... Args> class GuestFn<R(Args...)> {
  public:
    using TargetPtr = R(__attribute__((ms_abi)) *)(Args...);

    constexpr GuestFn() noexcept = default;
    explicit constexpr GuestFn(void* addr) noexcept : ptr_(reinterpret_cast<TargetPtr>(addr)) {}
    explicit constexpr GuestFn(TargetPtr ptr) noexcept : ptr_(ptr) {}

    explicit constexpr operator bool() const noexcept { return ptr_ != nullptr; }
    void* address() const noexcept { return reinterpret_cast<void*>(ptr_); }

    R operator()(Args... args) const {
        verify_guest_entry_gate(reinterpret_cast<const void*>(ptr_));
        return os::with_guest_boundary([&]() -> R { return ptr_(std::forward<Args>(args)...); });
    }

    R invoke(Args... args) const { return (*this)(std::forward<Args>(args)...); }

  private:
    TargetPtr ptr_ = nullptr;
};

// A joinable thread: its pthread_t on Linux, its HANDLE on Windows.
class ThreadHandle {
  public:
    ThreadHandle() noexcept = default;
    explicit ThreadHandle(uint64_t raw_tid, void* alt_stack = nullptr) noexcept : raw_(raw_tid), alt_(alt_stack) {}
    ThreadHandle(const ThreadHandle&) = delete;
    ThreadHandle& operator=(const ThreadHandle&) = delete;
    ThreadHandle(ThreadHandle&& other) noexcept : raw_(other.raw_), alt_(other.alt_) {
        other.raw_ = 0;
        other.alt_ = nullptr;
    }
    ThreadHandle& operator=(ThreadHandle&& other) noexcept;
    ~ThreadHandle();

    bool joinable() const noexcept { return raw_ != 0; }
    void join();
    // Non-blocking join: returns true if joined (or already empty), false if still finishing.
    bool try_join();
    uint64_t native_id() const noexcept { return raw_; }

  private:
    uint64_t raw_ = 0;
    void* alt_ = nullptr; // Linux: the thread's pooled alternate signal stack, returned to the pool at join
};

// Spawns a plain host thread, outside the gate (on Linux with %gs explicitly cleared to 0 on entry: clone() would
// inherit a parent guest thread's %gs base).
class HostThread {
  public:
    static ThreadHandle spawn(std::function<void()> fn, size_t stack_bytes = kDefaultGuestStackBytes);
};

class GuestThread;
struct GuestThreadHooks;
uint32_t gate_run_thread(GuestThreadHooks& hooks, void* alt_block); // internal: a spawned thread's start

// The stages of a guest thread that its creator (the Windows thread layer) takes part in, in the order they run.
struct GuestThreadHooks {
    // On the new thread, inside the gate (TEB, TLS and %gs in place), before any guest code and before
    // DLL_THREAD_ATTACH: install the thread's Windows identity, hold it while it is created suspended, apply the
    // priority and affinity set meanwhile. May block.
    std::function<void(GuestThread&)> prepare;
    // The thread's guest work. Its return value is the exit code, unless the thread exits explicitly.
    std::function<uint32_t()> body;
    // Still inside the gate, after the body returned or the thread exited explicitly, before DLL_THREAD_DETACH:
    // fibre-local storage callbacks.
    std::function<void(uint32_t exit_code)> exiting;
    // After DLL_THREAD_DETACH, with the TLS and TEB released and %gs cleared: publish completion (the thread
    // handle becomes signalled). Nothing of the thread runs as guest after this.
    std::function<void(uint32_t exit_code)> completed;
};

// The single gate through which any thread may execute guest PE code.
class GuestThread {
  public:
    static GuestThread* current() noexcept;

    // Kept for callers written before TLS was installed on live threads: a module's static TLS is now installed
    // on every live guest thread when it is added (ModuleList::add), so there is nothing to refresh.
    static void refresh_current_tls() noexcept {}

    // Starts a guest thread that runs the stages of `hooks` in order (see GuestThreadHooks above).
    static ThreadHandle spawn(GuestThreadHooks hooks, size_t stack_bytes = kDefaultGuestStackBytes);
    // A guest thread whose body is `fn` (exit code 0).
    static ThreadHandle spawn(std::function<void()> fn, size_t stack_bytes = kDefaultGuestStackBytes);

    // Enters the gate on the calling thread for the duration of `fn` (just runs `fn` if already inside).
    // `run_thread_callbacks`: false on the process main thread (process attach covers it, and it receives no
    // DLL_THREAD_DETACH when it leaves: the process ends), true when a host thread enters to run guest work.
    static void enter_current(std::function<void()> fn, bool run_thread_callbacks = false);

    // ExitThread / _endthreadex: ends the calling guest thread with `exit_code` from any depth. The guest frames
    // are abandoned, not unwound (Windows runs no destructors in them either); the thread then goes through the
    // same exit sequence as a return from its body. On a thread that entered with enter_current, enter_current
    // returns to its host caller after that sequence. Stops loudly outside the gate or during the exit sequence.
    [[noreturn]] static void exit_current(uint32_t exit_code);

    // ExitProcess's first step: every other thread inside the gate stops for good, without DLL_THREAD_DETACH,
    // whether or not it ever made a Windows call. The calling thread takes the loader lock first and keeps it until
    // the process ends (as Windows' process exit does), so no thread is stopped inside the loader and nothing can
    // load, initialise, start or end a thread afterwards; process_detach on this thread still runs (the lock is
    // recursive). A thread is stopped (Linux: exit_stop_signal(); Windows: left suspended) only at a safe point, where
    // it holds no host lock that
    // process detach could need: in guest code, or inside an ExitParkPoint. One that reaches neither within
    // kExitStopGraceMs is left running and counted as unstopped: the caller must then end the process without
    // DLL_PROCESS_DETACH (end_process in pe_image.h does). Call once; the result is final.
    static ExitStopResult stop_others_for_exit();
    // Whether stop_others_for_exit stopped the thread with this kernel id (the Windows layer skips those).
    static bool was_stopped_for_exit(uint64_t kernel_tid) noexcept;

    // A host region where the thread may be stopped for process exit: it holds no host lock that DLL_PROCESS_DETACH
    // or the exit path could take (a wait on behalf of the guest, outside the waited object's own lock). Nests.
    class ExitParkPoint {
      public:
        ExitParkPoint() noexcept;
        ~ExitParkPoint();
        ExitParkPoint(const ExitParkPoint&) = delete;
        ExitParkPoint& operator=(const ExitParkPoint&) = delete;
    };

    // The stop report's walk over every other gated thread: on Linux each in turn is asked with report_signal() to run
    // `visit` on itself, in a signal handler, with its registers at that moment (`ucontext`, a ucontext_t). One that
    // does not answer within kReportAnswerMs (signals blocked), and every thread on Windows, is visited from the
    // calling thread with `ucontext` null. Waits for no lock and allocates nothing (safe in a fault handler); false
    // when the thread list stayed busy.
    using Visit = void (*)(GuestThread& g, const void* ucontext, void* arg);
    static bool visit_others(Visit visit, void* arg) noexcept;
    // Reuses the same report signal handler to capture a non-guest host worker thread by kernel tid (`ucontext` null
    // if it did not answer in time; no-op if the tid has already exited). Returns false if a claimed handler timed
    // out (caller should stop walking).
    using HostVisit = void (*)(uint32_t tid, const void* ucontext, void* arg);
    static bool visit_host_thread(uint32_t tid, HostVisit visit, void* arg) noexcept;
    // What this thread is blocked on now (`what` null: nothing named). Readable from any thread.
    WaitNote wait_note() const noexcept {
        return {note_what_.load(std::memory_order_acquire), note_object_.load(std::memory_order_relaxed),
                note_since_.load(std::memory_order_relaxed)};
    }
    // The blocking/heavyweight host call this thread is currently inside (`call` null: none). Readable from any thread.
    CallNote call_note() const noexcept {
        const char* c = call_what_.load(std::memory_order_acquire);
        return {c, c ? call_since_.load(std::memory_order_relaxed) : 0};
    }
    // Best-effort lookup of another live gated thread's active CallNote by kernel TID (uses try_lock; never blocks).
    static bool call_note_for_tid(uint64_t kernel_tid, CallNote& out) noexcept;

    // Zero-overhead RAII stamp for blocking/heavyweight host API choke points (no locks, no allocations, no timeline
    // records; no-op outside the guest gate). Nests: the inner call shows while active, the outer returns on exit.
    class CallScope {
      public:
        explicit CallScope(const char* call) noexcept;
        ~CallScope() noexcept;
        CallScope(const CallScope&) = delete;
        CallScope& operator=(const CallScope&) = delete;

      private:
        GuestThread* g_;
        CallNote outer_;
    };

    // Names what the calling gated thread is blocked on, for its lifetime (no-op outside the gate). Nests: the inner
    // note shows, the outer returns when the inner ends. Put it only where the thread really blocks (a slow path).
    // On any thread, gated or not, it is also a timeline zone (channel wait, named by `what`, a string that lives for
    // the run; arg = object) whose exclusive time feeds ledger `bucket`. A null `what` is no wait: no zone.
    class WaitScope {
      public:
        WaitScope(const char* what, uint64_t object, diag::tl::Bucket bucket = diag::tl::Bucket::wait_game) noexcept;
        ~WaitScope();
        WaitScope(const WaitScope&) = delete;
        WaitScope& operator=(const WaitScope&) = delete;

      private:
        GuestThread* g_;
        WaitNote outer_;
        diag::tl::Zone zone_;
    };

    // For a thread that entered with enter_current (an adopted thread): stages to run when it leaves the gate, in
    // the same places as GuestThreadHooks::exiting (before DLL_THREAD_DETACH) and ::completed (after the TEB is
    // released). Replaces any set before. Only on the calling thread, inside the gate.
    static void set_exit_hooks(std::function<void(uint32_t)> exiting, std::function<void(uint32_t)> completed);

    Teb* teb() noexcept { return teb_; }
    const Teb* teb() const noexcept { return teb_; }
    uint64_t kernel_tid() const noexcept { return tid_; }
    // The alternate signal stack in use on this thread while it is in the gate (Linux; 0 on Windows).
    uint64_t alt_stack_low() const noexcept { return alt_lo_; }
    uint64_t alt_stack_high() const noexcept { return alt_hi_; }

  private:
    friend class ModuleList;
    friend uint32_t gate_run_thread(GuestThreadHooks& hooks, void* alt_block);
    enum class Stage : uint8_t { Starting, Running, Exiting };

    GuestThread() = default;
    ~GuestThread() = default;

    static uint32_t run(GuestThreadHooks& hooks, bool thread_notifications, void* own_alt_block);
    uint32_t stages(GuestThreadHooks& hooks, bool thread_notifications);
    void notify_threads(TlsReason reason);
    // The OS half (guest_thread_<os>.cpp): enter and leave the gate on the calling thread, run the body with the
    // boundary exit_current returns to, and the per-thread state behind them.
    struct Os;
    void begin(void* own_alt_block);
    void end();
    uint32_t guarded_stages(GuestThreadHooks& hooks, bool thread_notifications);
    uint32_t run_body(GuestThreadHooks& hooks);
    // The static TLS half (static_tls_<os>.cpp), under loader_lock(): a free slot for a module, and its block on
    // threads.
    static uint32_t tls_pick_slot(const ModuleDesc& desc);
    static void tls_install_live(uint32_t slot, const ModuleDesc& desc);
    void tls_install_all();
    static void tls_release_live(uint32_t slot);
    void tls_release_all();

  public:
    static void mark_stopped(GuestThread* g) noexcept; // internal: the exit-stop signal handler

  private:
    Teb* teb_ = nullptr;
    uint64_t tid_ = 0;
    Os* os_ = nullptr;                            // while in the gate
    std::atomic<bool> stopped_{false};            // parked by stop_others_for_exit
    std::atomic<const char*> note_what_{nullptr}; // WaitScope: written by the thread itself
    std::atomic<uint64_t> note_object_{0}, note_since_{0};
    std::atomic<const char*> call_what_{nullptr}; // CallScope: written by the thread itself
    std::atomic<uint64_t> call_since_{0};
    std::function<void(uint32_t)> extra_exiting_, extra_completed_; // set_exit_hooks
    Stage stage_ = Stage::Starting;
    uint32_t exit_code_ = 0;
    uint64_t alt_lo_ = 0;
    uint64_t alt_hi_ = 0;
};

// A condition variable whose sleep is an exit park point taken with the caller's lock released: a thread idle in
// wait() can be stopped for process exit, and is never stopped holding that lock (a park point around
// std::condition_variable::wait would cover the lock's re-acquisition). Use it in place of std::condition_variable
// for any host wait a gated thread makes on the guest's behalf. Same protocol: change the state under the lock,
// then notify.
class ExitParkableCondition {
  public:
    template <typename Lock, typename Pred> void wait(Lock& lk, Pred pred) {
        while (!pred())
            sleep_once(lk, -1);
    }
    // Returns pred() at the end; false means the deadline passed first.
    template <typename Lock, typename Pred>
    bool wait_until(Lock& lk, std::chrono::steady_clock::time_point deadline, Pred pred) {
        while (!pred()) {
            const auto left = deadline - std::chrono::steady_clock::now();
            if (left <= std::chrono::steady_clock::duration::zero())
                return pred();
            sleep_once(lk, std::chrono::duration_cast<std::chrono::nanoseconds>(left).count());
        }
        return true;
    }
    void notify_one() noexcept { wake(1); }
    void notify_all() noexcept { wake(0x7FFFFFFF); }

  private:
    template <typename Lock> void sleep_once(Lock& lk, int64_t timeout_ns) {
        const uint32_t seen = seq_.load(std::memory_order_acquire); // under the lock: a later notify changes it
        lk.unlock();
        {
            GuestThread::ExitParkPoint park;
            sleep_while(seen, timeout_ns);
        }
        lk.lock();
    }
    void sleep_while(uint32_t seen, int64_t timeout_ns) noexcept; // os::wait_u32; returns early on change or signal
    void wake(int count) noexcept;
    std::atomic<uint32_t> seq_{0};
};

} // namespace host
