// The guest-thread layer when nativ64 hosts vkx (VKX_NATIV64_THREADS). It replaces host/threads/guest_thread.cpp,
// guest_thread_linux.cpp and static_tls_linux.cpp, whose gate makes the title's threads, TEBs and static TLS: under
// nativ64 those are nativ64's (crates/nativ64-loader teb.rs, threads). What the renderer and the memory manager use is
// kept: the per-thread wait and call notes, park points, host threads, and enter_current through the host's
// adopt_thread callback. The module list belongs to the shared tree's PE loader, which nativ64 does not use: its
// entry points stop loudly.
#include "threads/guest_thread.h"
#include "diag/diag.h"
#include "os/clock.h"
#include "os/thread.h"
#include "os/wait.h"
#include "vkx_host.h"

#include <asm/prctl.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <pthread.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace host {

namespace {
constexpr unsigned long kHwcap2FsgsbaseBit = 1ul << 1;

constinit thread_local GuestThread* t_record = nullptr; // this title thread's notes, made on first use
[[maybe_unused]] constinit thread_local int t_park_point = 0; // park points nest; nativ64 parks no thread for exit

[[noreturn]] void unavailable(const char* what) {
    char q[200];
    DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=nativ64 text=%s",
              diag::quote(q, sizeof q, what));
}

pthread_key_t g_key;
pthread_once_t g_key_once = PTHREAD_ONCE_INIT;
} // namespace

namespace detail {
__thread uint64_t t_gate_teb = 0; // unused under nativ64: the gate check reads %gs (guest_thread.h)
bool g_have_fsgsbase = (getauxval(AT_HWCAP2) & kHwcap2FsgsbaseBit) != 0;

void gate_violation(const void* target) noexcept {
    const uint64_t gs = read_gs_base();
    if (!target)
        DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=gate tid=%llu target=0 text=%s",
                  static_cast<unsigned long long>(os::thread_id()), "\"a call to a null guest pointer\"");
    DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=gate tid=%llu target=%p gs=%#llx text=%s",
              static_cast<unsigned long long>(os::thread_id()), target, static_cast<unsigned long long>(gs),
              "\"title code called from a thread nativ64 did not give a TEB\"");
}
} // namespace detail

uint64_t read_gs_base() noexcept {
    if (detail::g_have_fsgsbase) {
        uint64_t v;
        __asm__ volatile("rdgsbase %0" : "=r"(v));
        return v;
    }
    unsigned long base = 0;
    if (syscall(SYS_arch_prctl, ARCH_GET_GS, &base) != 0)
        return 0;
    return base;
}

std::recursive_timed_mutex& loader_lock() {
    static auto* m = new std::recursive_timed_mutex;
    return *m;
}

// ---------------------------------------------------------------- the module list: nativ64's loader owns modules

ModuleList& ModuleList::global() {
    static ModuleList list;
    return list;
}
ModuleId ModuleList::add(const ModuleDesc&) {
    unavailable("ModuleList::add: modules are nativ64's under nativ64 (the shared PE loader is not used)");
}
bool ModuleList::process_attach(ModuleId, bool) {
    unavailable("ModuleList::process_attach under nativ64");
}
void ModuleList::process_detach(ModuleId, bool) {
    unavailable("ModuleList::process_detach under nativ64");
}
void ModuleList::remove(ModuleId, bool) {
    unavailable("ModuleList::remove under nativ64");
}
uint32_t ModuleList::tls_slot(ModuleId) const {
    unavailable("ModuleList::tls_slot under nativ64");
}

// ---------------------------------------------------------------- ThreadHandle (a pthread)

ThreadHandle& ThreadHandle::operator=(ThreadHandle&& other) noexcept {
    if (this != &other) {
        if (raw_ != 0)
            DIAG_STOP(host_stop, 134, "component=threads why=handle text=%s",
                      "\"overwriting a joinable ThreadHandle\"");
        raw_ = other.raw_;
        alt_ = other.alt_;
        other.raw_ = 0;
        other.alt_ = nullptr;
    }
    return *this;
}

ThreadHandle::~ThreadHandle() {
    if (raw_ != 0)
        join();
}

void ThreadHandle::join() {
    if (raw_ == 0)
        return;
    const pthread_t pt = static_cast<pthread_t>(raw_);
    raw_ = 0;
    alt_ = nullptr;
    if (const int rc = pthread_join(pt, nullptr); rc != 0)
        DIAG_STOP(host_stop, 134, "component=threads why=join os_error=%d", rc);
}

bool ThreadHandle::try_join() {
    if (raw_ == 0)
        return true;
    const int rc = pthread_tryjoin_np(static_cast<pthread_t>(raw_), nullptr);
    if (rc == EBUSY)
        return false;
    raw_ = 0;
    alt_ = nullptr;
    return true;
}

// ---------------------------------------------------------------- host threads

namespace {
struct HostStart {
    std::function<void()> fn;
};

void* host_thread_main(void* p) {
    // clone() keeps the creating thread's %gs base: a host thread must not look like a title thread.
    if (read_gs_base() != 0)
        syscall(SYS_arch_prctl, ARCH_SET_GS, 0ul);
    auto* start = static_cast<HostStart*>(p);
    start->fn();
    delete start;
    return nullptr;
}
} // namespace

ThreadHandle HostThread::spawn(std::function<void()> fn, size_t stack_bytes) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack_bytes);
    auto* start = new HostStart{std::move(fn)};
    pthread_t pt;
    const int rc = pthread_create(&pt, &attr, host_thread_main, start);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        delete start;
        DIAG_STOP(host_stop, 134, "component=threads why=spawn os_error=%d", rc);
    }
    return ThreadHandle(static_cast<uint64_t>(pt));
}

// ---------------------------------------------------------------- title threads

GuestThread* GuestThread::current() noexcept {
    if (t_record)
        return t_record;
    const uint64_t gs = read_gs_base();
    if (gs == 0)
        return nullptr;
    pthread_once(&g_key_once, [] {
        pthread_key_create(&g_key, [](void* p) { delete static_cast<GuestThread*>(p); });
    });
    auto* g = new GuestThread;
    g->teb_ = reinterpret_cast<Teb*>(gs);
    g->tid_ = os::thread_id();
    pthread_setspecific(g_key, g);
    t_record = g;
    return g;
}

ThreadHandle GuestThread::spawn(GuestThreadHooks, size_t) {
    unavailable("GuestThread::spawn: title threads are nativ64's under nativ64");
}

ThreadHandle GuestThread::spawn(std::function<void()>, size_t) {
    unavailable("GuestThread::spawn: title threads are nativ64's under nativ64");
}

void GuestThread::enter_current(std::function<void()> fn, bool) {
    if (read_gs_base() != 0) {
        fn();
        return;
    }
    const VkxHostCallbacks* h = vkx::host();
    if (!h || !h->adopt_thread)
        unavailable("enter_current: the host gave no adopt_thread callback");
    struct Ctx {
        std::function<void()>* fn;
    } ctx{&fn};
    const int32_t rc = h->adopt_thread([](void* p) { (*static_cast<Ctx*>(p)->fn)(); }, &ctx);
    if (rc != 0)
        DIAG_STOP(host_stop, kGateViolationExitCode, "component=threads why=adopt rc=%d", rc);
    // The record made while adopted named the TEB nativ64 has now taken back.
    t_record = nullptr;
}

void GuestThread::exit_current(uint32_t) {
    unavailable("GuestThread::exit_current: ExitThread is nativ64's under nativ64");
}

ExitStopResult GuestThread::stop_others_for_exit() {
    unavailable("GuestThread::stop_others_for_exit: process exit is nativ64's under nativ64");
}

bool GuestThread::was_stopped_for_exit(uint64_t) noexcept {
    return false;
}

bool GuestThread::visit_others(Visit, void*) noexcept {
    return false;
}

bool GuestThread::visit_host_thread(uint32_t, HostVisit, void*) noexcept {
    return false;
}

bool GuestThread::call_note_for_tid(uint64_t, CallNote& out) noexcept {
    out = {};
    return false;
}

void GuestThread::set_exit_hooks(std::function<void(uint32_t)>, std::function<void(uint32_t)>) {
    unavailable("GuestThread::set_exit_hooks under nativ64");
}

void GuestThread::mark_stopped(GuestThread* g) noexcept {
    g->stopped_.store(true, std::memory_order_release);
}

GuestThread::ExitParkPoint::ExitParkPoint() noexcept {
    ++t_park_point;
    std::atomic_signal_fence(std::memory_order_seq_cst);
}

GuestThread::ExitParkPoint::~ExitParkPoint() {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    --t_park_point;
}

// ---------------------------------------------------------------- what each thread is blocked on

GuestThread::WaitScope::WaitScope(const char* what, uint64_t object, diag::tl::Bucket bucket) noexcept
    : g_(GuestThread::current()),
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
    g_->note_object_.store(outer_.object, std::memory_order_relaxed);
    g_->note_since_.store(outer_.since_ns, std::memory_order_relaxed);
    g_->note_what_.store(outer_.what, std::memory_order_release);
}

GuestThread::CallScope::CallScope(const char* call) noexcept : g_(GuestThread::current()) {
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

// ---------------------------------------------------------------- ExitParkableCondition

void ExitParkableCondition::sleep_while(uint32_t seen, int64_t timeout_ns) noexcept {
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
