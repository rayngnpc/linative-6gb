// The gate's shared part: the module list and its notifications, a thread's stages, exit and wait bookkeeping. The OS
// halves are guest_thread_<os>.cpp (threads, TEB, %gs, stopping and visiting threads) and static_tls_<os>.cpp.
#include "threads/guest_thread.h"
#include "diag/diag.h"
#include "os/clock.h"
#include "os/thread.h"
#include "os/wait.h"
#include "threads/gate_state.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace host {

namespace detail {

constinit thread_local GuestThread* t_active_gate = nullptr;
constinit thread_local int t_park_point = 0;
constinit thread_local int t_exit_veto = 0;

void fatal(const char* what, const char* why) noexcept {
    char q[400];
    if (why && why[0]) {
        DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=%s tid=%llu text=%s", why,
                  static_cast<unsigned long long>(os::thread_id()), diag::quote(q, sizeof q, what));
    }
    DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads tid=%llu text=%s",
              static_cast<unsigned long long>(os::thread_id()), diag::quote(q, sizeof q, what));
}

ModuleState& mstate() {
    static auto* s = new ModuleState;
    return *s;
}

void gate_violation(const void* target) noexcept {
    const uint64_t tid = os::thread_id();
    GuestThread* gate = t_active_gate;
    const uint64_t gs = read_gs_base();
    // A thread entering game code without the gate: every guest call must pass it (threads/README.md).
    if (!target)
        DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=gate tid=%llu target=0 text=%s",
                  static_cast<unsigned long long>(tid), "\"a call to a null guest pointer\"");
    if (!gate)
        DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=gate tid=%llu target=%p gs=%#llx text=%s",
                  static_cast<unsigned long long>(tid), target, static_cast<unsigned long long>(gs),
                  "\"entered guest code without passing the GuestThread gate\"");
    DIAG_STOP(host_stop, kGateViolationExitCode,
              "component=threads why=gate tid=%llu target=%p gs=%#llx teb=%p text=%s",
              static_cast<unsigned long long>(tid), target, static_cast<unsigned long long>(gs),
              static_cast<void*>(gate->teb()), "\"called with a gs that is not its thread's TEB\"");
}

} // namespace detail

using detail::ModuleRec;
using detail::mstate;
using detail::t_active_gate;

namespace {

// What one notification needs, copied out of the list so guest code may change the list meanwhile.
struct NotifyTarget {
    void* base = nullptr;
    std::vector<TlsCallbackRaw> callbacks;
    void* entry = nullptr;
};

uint32_t deliver(const NotifyTarget& t, TlsReason reason, void* reserved) {
    for (TlsCallbackRaw raw : t.callbacks) {
        GuestFn<void(void*, uint32_t, void*)> cb(raw);
        cb(t.base, static_cast<uint32_t>(reason), reserved);
    }
    if (!t.entry)
        return 1;
    GuestFn<uint32_t(void*, uint32_t, void*)> entry(t.entry);
    return entry(t.base, static_cast<uint32_t>(reason), reserved);
}

} // namespace

std::recursive_timed_mutex& loader_lock() {
    static auto* m = new std::recursive_timed_mutex;
    return *m;
}

// --- ModuleList ---

ModuleList& ModuleList::global() {
    static ModuleList inst;
    return inst;
}

ModuleId ModuleList::add(const ModuleDesc& desc) {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    const uint32_t slot = desc.has_tls ? GuestThread::tls_pick_slot(desc) : kInvalidTlsSlot;
    ModuleId id = kInvalidModule;
    for (ModuleId i = 0; i < s.mods.size(); ++i) {
        if (!s.mods[i].used) {
            id = i;
            break;
        }
    }
    if (id == kInvalidModule) {
        id = static_cast<ModuleId>(s.mods.size());
        s.mods.emplace_back();
    }
    // Install the template on every live thread before the module is reachable by anyone.
    if (slot != kInvalidTlsSlot) {
        GuestThread::tls_install_live(slot, desc);
        s.slot_used[slot] = true;
        s.slot_owner[slot] = id;
    }
    ModuleRec& r = s.mods[id];
    r = ModuleRec{};
    r.used = true;
    r.desc = desc;
    r.slot = slot;
    return id;
}

uint32_t ModuleList::tls_slot(ModuleId id) const {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    return id < s.mods.size() && s.mods[id].used ? s.mods[id].slot : kInvalidTlsSlot;
}

bool ModuleList::process_attach(ModuleId id, bool static_load) {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    if (id >= s.mods.size() || !s.mods[id].used)
        throw std::runtime_error("process attach of an unknown module");
    if (s.mods[id].attached)
        return true;
    NotifyTarget t{s.mods[id].desc.base, s.mods[id].desc.tls_callbacks, s.mods[id].desc.dll_entry};
    // DllMain: lpvReserved is non-null for static loads and null for dynamic ones on attach; on detach it is null
    // when the load failed.
    if (deliver(t, TlsReason::ProcessAttach, static_load ? reinterpret_cast<void*>(1) : nullptr) == 0) {
        deliver(t, TlsReason::ProcessDetach, nullptr);
        return false;
    }
    s.mods[id].attached = true;
    s.init_order.push_back(id);
    return true;
}

void ModuleList::process_detach(ModuleId id, bool process_terminating) {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    if (id >= s.mods.size() || !s.mods[id].used || !s.mods[id].attached)
        return;
    s.mods[id].attached = false;
    s.init_order.erase(std::remove(s.init_order.begin(), s.init_order.end(), id), s.init_order.end());
    NotifyTarget t{s.mods[id].desc.base, s.mods[id].desc.tls_callbacks, s.mods[id].desc.dll_entry};
    deliver(t, TlsReason::ProcessDetach, process_terminating ? reinterpret_cast<void*>(1) : nullptr);
}

void ModuleList::remove(ModuleId id, bool drop_attached) {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    if (id >= s.mods.size() || !s.mods[id].used)
        return;
    if (s.mods[id].attached) {
        if (!drop_attached)
            throw std::runtime_error("module removed while still attached: " + s.mods[id].desc.name);
        s.init_order.erase(std::remove(s.init_order.begin(), s.init_order.end(), id), s.init_order.end());
    }
    const uint32_t slot = s.mods[id].slot;
    if (slot != kInvalidTlsSlot) {
        GuestThread::tls_release_live(slot);
        s.slot_used[slot] = false;
        s.slot_owner[slot] = kInvalidModule;
    }
    s.mods[id] = ModuleRec{};
}

bool ModuleList::attached(ModuleId id) const {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    return id < s.mods.size() && s.mods[id].used && s.mods[id].attached;
}

bool ModuleList::disable_thread_calls(const void* base) {
    std::lock_guard lk(loader_lock());
    for (ModuleRec& r : mstate().mods) {
        if (r.used && r.desc.base == base) {
            // "This function does not perform any optimizations if static Thread Local Storage (TLS) is enabled."
            // XboxBvhBuilder.dll and amd_fidelityfx_upscaler_xbox.dll have static TLS and call it, so they keep
            // receiving thread notifications.
            if (!r.desc.has_tls)
                r.thread_calls = false;
            return true;
        }
    }
    return false;
}

size_t ModuleList::live_threads() const {
    std::lock_guard lk(loader_lock());
    return mstate().live.size();
}

size_t ModuleList::used_tls_slots() const {
    std::lock_guard lk(loader_lock());
    const auto& u = mstate().slot_used;
    return static_cast<size_t>(std::count(u.begin(), u.end(), true));
}

// --- ThreadHandle ---

ThreadHandle& ThreadHandle::operator=(ThreadHandle&& other) noexcept {
    if (this != &other) {
        if (raw_ != 0) {
            DIAG_STOP(host_stop, 134, "component=threads why=handle text=%s",
                      "\"overwriting a joinable ThreadHandle\"");
        }
        raw_ = other.raw_;
        alt_ = other.alt_;
        other.raw_ = 0;
        other.alt_ = nullptr;
    }
    return *this;
}

ThreadHandle::~ThreadHandle() {
    if (raw_ != 0) {
        join();
    }
}

// --- GuestThread ---

GuestThread* GuestThread::current() noexcept {
    return t_active_gate;
}

ThreadHandle GuestThread::spawn(std::function<void()> fn, size_t stack_bytes) {
    GuestThreadHooks h;
    h.body = [fn = std::move(fn)]() -> uint32_t {
        fn();
        return 0;
    };
    return spawn(std::move(h), stack_bytes);
}

uint32_t gate_run_thread(GuestThreadHooks& hooks, void* alt_block) {
    return GuestThread::run(hooks, /*thread_notifications=*/true, alt_block);
}

void GuestThread::enter_current(std::function<void()> fn, bool run_thread_callbacks) {
    if (t_active_gate != nullptr) {
        fn();
        return;
    }
    GuestThreadHooks h;
    h.body = [&fn]() -> uint32_t {
        fn();
        return 0;
    };
    run(h, run_thread_callbacks, nullptr);
}

void GuestThread::notify_threads(TlsReason reason) {
    std::lock_guard lk(loader_lock());
    auto& s = mstate();
    auto target = [&](size_t i, NotifyTarget& t) -> bool {
        const ModuleRec& r = s.mods[s.init_order[i]];
        if (!r.attached || !r.thread_calls)
            return false;
        t.base = r.desc.base;
        t.callbacks = r.desc.tls_callbacks;
        t.entry = r.desc.dll_entry;
        return true;
    };
    NotifyTarget t;
    if (reason == TlsReason::ThreadAttach) {
        // Only the modules initialised when the walk starts: one an attach callback loads gets this thread's
        // DLL_PROCESS_ATTACH instead.
        const size_t present = s.init_order.size();
        for (size_t i = 0; i < present && i < s.init_order.size(); ++i)
            if (target(i, t))
                deliver(t, reason, nullptr);
    } else {
        for (size_t i = s.init_order.size(); i-- > 0;) {
            if (i >= s.init_order.size())
                continue;
            if (target(i, t))
                deliver(t, reason, nullptr);
        }
    }
}

// The stages inside the gate, from the prepare hook to DLL_THREAD_DETACH (guarded_stages wraps them with what the OS
// needs caught).
uint32_t GuestThread::stages(GuestThreadHooks& hooks, bool thread_notifications) {
    if (hooks.prepare)
        hooks.prepare(*this);
    if (thread_notifications)
        notify_threads(TlsReason::ThreadAttach);
    stage_ = Stage::Running;
    // The boundary an explicit exit returns to is in run_body. Nothing below it is unwound on the way.
    const uint32_t rc = run_body(hooks);
    stage_ = Stage::Exiting;
    if (hooks.exiting)
        hooks.exiting(rc);
    if (extra_exiting_)
        extra_exiting_(rc);
    if (thread_notifications)
        notify_threads(TlsReason::ThreadDetach);
    return rc;
}

uint32_t GuestThread::run(GuestThreadHooks& hooks, bool thread_notifications, void* own_alt_block) {
    auto* g = new GuestThread;
    try {
        g->begin(own_alt_block);
    } catch (...) {
        delete g;
        throw;
    }
    uint32_t rc = 0;
    try {
        rc = g->guarded_stages(hooks, thread_notifications);
    } catch (...) {
        g->end();
        delete g;
        throw;
    }
    auto extra_completed = std::move(g->extra_completed_);
    g->end();
    delete g;
    if (hooks.completed)
        hooks.completed(rc);
    if (extra_completed)
        extra_completed(rc);
    return rc;
}

// --- Stopping every other guest thread at process exit: the bookkeeping both OSes share ---

namespace {

struct GuestRange {
    uint64_t lo, hi;
};
constexpr size_t kMaxRanges = 256;
GuestRange g_ranges[kMaxRanges];
std::atomic<size_t> g_range_count{0};
std::atomic<bool> g_stop_result_ready{false};
std::vector<uint64_t> g_stopped_tids; // written once by the stopping thread, under the loader lock

} // namespace

namespace detail {

std::atomic<bool> g_stopping{false};

void publish_guest_ranges() {
    size_t n = 0;
    for (const ModuleRec& r : mstate().mods)
        if (r.used && r.desc.image_size && n < kMaxRanges)
            g_ranges[n++] = {reinterpret_cast<uint64_t>(r.desc.base),
                             reinterpret_cast<uint64_t>(r.desc.base) + r.desc.image_size};
    g_range_count.store(n, std::memory_order_release);
}

bool in_guest_code(uint64_t pc) noexcept {
    const size_t n = g_range_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i)
        if (pc >= g_ranges[i].lo && pc < g_ranges[i].hi)
            return true;
    return false;
}

void publish_stop_result(const ExitStopResult& r) {
    g_stopped_tids = r.stopped_kernel_tids;
    g_stop_result_ready.store(true, std::memory_order_release);
}

bool try_lock_for_visit() noexcept {
    for (int i = 0; i < 50; ++i) {
        if (loader_lock().try_lock())
            return true;
        os::sleep_ns(2'000'000);
    }
    return false;
}

} // namespace detail

void GuestThread::mark_stopped(GuestThread* g) noexcept {
    g->stopped_.store(true, std::memory_order_release);
}

GuestThread::ExitParkPoint::ExitParkPoint() noexcept {
    ++detail::t_park_point;
    std::atomic_signal_fence(std::memory_order_seq_cst);
}

GuestThread::ExitParkPoint::~ExitParkPoint() {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    --detail::t_park_point;
}

void GuestThread::set_exit_hooks(std::function<void(uint32_t)> exiting, std::function<void(uint32_t)> completed) {
    GuestThread* g = t_active_gate;
    if (!g)
        detail::fatal("set_exit_hooks outside the guest gate");
    g->extra_exiting_ = std::move(exiting);
    g->extra_completed_ = std::move(completed);
}

void exit_veto_enter() noexcept {
    ++detail::t_exit_veto;
    std::atomic_signal_fence(std::memory_order_seq_cst);
}

void exit_veto_leave() noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    --detail::t_exit_veto;
}

bool GuestThread::was_stopped_for_exit(uint64_t kernel_tid) noexcept {
    // No lock: the list is written once, before g_stop_result_ready, and never changes after.
    if (!g_stop_result_ready.load(std::memory_order_acquire))
        return false;
    return std::find(g_stopped_tids.begin(), g_stopped_tids.end(), kernel_tid) != g_stopped_tids.end();
}

// --- What each thread is blocked on, for the stop report ---

GuestThread::WaitScope::WaitScope(const char* what, uint64_t object, diag::tl::Bucket bucket) noexcept
    : g_(t_active_gate),
      zone_(what ? &diag::tl::text_site(what, diag::tl::Ch::wait, bucket) : nullptr, diag::tl::Ch::wait, bucket) {
    zone_.set_arg(object);
    if (!g_)
        return;
    outer_ = g_->wait_note();
    g_->note_object_.store(object, std::memory_order_relaxed);
    g_->note_since_.store(os::mono_ns(), std::memory_order_relaxed);
    g_->note_what_.store(what, std::memory_order_release);
}

GuestThread::WaitScope::~WaitScope() {
    if (!g_)
        return;
    // The outermost wait of 2 ms or more goes to the slow spans, so a long frame (gfx.hitch) names what it waited on.
    if (!outer_.what) {
        const uint64_t waited_us = (os::mono_ns() - g_->note_since_.load(std::memory_order_relaxed)) / 1000;
        if (waited_us >= diag::kSpanMinUs) {
            const uint64_t end_us = diag::now_us();
            diag::span_record('w', g_->note_what_.load(std::memory_order_relaxed),
                              g_->note_object_.load(std::memory_order_relaxed), diag::call_site(),
                              end_us > waited_us ? end_us - waited_us : 0, end_us);
        }
        diag::set_span_waker(0, 0); // a short wait's waker must not reach the next span
    }
    g_->note_object_.store(outer_.object, std::memory_order_relaxed);
    g_->note_since_.store(outer_.since_ns, std::memory_order_relaxed);
    g_->note_what_.store(outer_.what, std::memory_order_release);
}

GuestThread::CallScope::CallScope(const char* call) noexcept : g_(t_active_gate) {
    if (!g_ || !call) {
        g_ = nullptr;
        return;
    }
    outer_ = g_->call_note();
    g_->call_since_.store(os::mono_ns(), std::memory_order_relaxed);
    g_->call_what_.store(call, std::memory_order_release);
}

GuestThread::CallScope::~CallScope() noexcept {
    if (!g_)
        return;
    g_->call_since_.store(outer_.since_ns, std::memory_order_relaxed);
    g_->call_what_.store(outer_.call, std::memory_order_release);
}

bool GuestThread::call_note_for_tid(uint64_t kernel_tid, CallNote& out) noexcept {
    out = {};
    if (!detail::try_lock_for_visit())
        return false;
    bool found = false;
    for (GuestThread* g : mstate().live) {
        if (g && g->tid_ == kernel_tid) {
            out = g->call_note();
            found = out.call != nullptr;
            break;
        }
    }
    loader_lock().unlock();
    return found;
}

// --- ExitParkableCondition ---

void ExitParkableCondition::sleep_while(uint32_t seen, int64_t timeout_ns) noexcept {
    // os::wait_u32 reads 0 as no limit; a deadline already passed never reaches here (wait_until returns first).
    os::wait_u32(seq_, seen, timeout_ns >= 0 ? std::max<uint64_t>(uint64_t(timeout_ns), 1) : 0);
}

void ExitParkableCondition::wake(int count) noexcept {
    seq_.fetch_add(1, std::memory_order_release);
    if (count == 1)
        os::wake_one(seq_);
    else
        os::wake_all(seq_);
}

} // namespace host
