#include "os/thread.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace host::os {

uint32_t thread_id() {
    return uint32_t(syscall(SYS_gettid));
}

void thread_name(char* out, size_t size) {
    if (!size)
        return;
    char comm[17] = {};
    prctl(PR_GET_NAME, comm, 0, 0, 0);
    std::strncpy(out, comm, size - 1);
    out[size - 1] = 0;
}

uint32_t process_id() {
    return uint32_t(getpid());
}

bool thread_is_waiting(uint32_t tid) {
    char path[64];
    std::snprintf(path, sizeof path, "/proc/self/task/%u/stat", tid);
    FILE* f = std::fopen(path, "r");
    if (!f)
        return false;
    char buf[256]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    const char* rparen = n > 0 ? std::strrchr(buf, ')') : nullptr; // the state follows the command's closing paren
    return rparen && rparen[1] == ' ' && (rparen[2] == 'S' || rparen[2] == 'D');
}

int64_t thread_voluntary_switches(uint32_t tid) noexcept {
    char path[64];
    std::snprintf(path, sizeof path, "/proc/self/task/%u/status", tid);
    FILE* f = std::fopen(path, "r");
    if (!f)
        return -1;
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "voluntary_ctxt_switches: %ld", &v) == 1)
            break;
    }
    std::fclose(f);
    return v;
}

namespace {
struct Start {
    void (*fn)(void*);
    void* arg;
};
void* trampoline(void* p) {
    const Start s = *static_cast<Start*>(p);
    delete static_cast<Start*>(p);
    s.fn(s.arg);
    return nullptr;
}
} // namespace

int start_detached_thread(void (*fn)(void*), void* arg) {
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old); // the new thread inherits the mask
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t t;
    auto* start = new Start{fn, arg};
    const int rc = pthread_create(&t, &attr, trampoline, start);
    pthread_attr_destroy(&attr);
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    if (rc != 0)
        delete start;
    return rc;
}

int start_joinable_thread(JoinableThread& out, void (*fn)(void*), void* arg, size_t stack_bytes) {
    pthread_t t;
    auto* start = new Start{fn, arg};
    pthread_attr_t attr;
    const pthread_attr_t* attr_ptr = nullptr;
    if (stack_bytes != 0) {
        pthread_attr_init(&attr);
        const size_t min_stack = static_cast<size_t>(PTHREAD_STACK_MIN);
        pthread_attr_setstacksize(&attr, std::max(stack_bytes, min_stack));
        attr_ptr = &attr;
    }
    const int rc = pthread_create(&t, attr_ptr, trampoline, start);
    if (attr_ptr)
        pthread_attr_destroy(&attr);
    if (rc != 0) {
        delete start;
        return rc;
    }
    out.handle = static_cast<uintptr_t>(t);
    return 0;
}

void join_thread(JoinableThread& t) {
    if (!t)
        return;
    pthread_join(static_cast<pthread_t>(t.handle), nullptr);
    t.handle = 0;
}

AudioThreadPriority elevate_audio_thread(int desired_rt, int desired_nice) noexcept {
    int cur_policy = SCHED_OTHER;
    sched_param cur_param{};
    if (pthread_getschedparam(pthread_self(), &cur_policy, &cur_param) == 0 &&
        (cur_policy == SCHED_FIFO || cur_policy == SCHED_RR)) {
        return {AudioThreadPriorityKind::Unchanged, cur_param.sched_priority};
    }

    rlimit rt_rl{0, 0};
    if (getrlimit(RLIMIT_RTPRIO, &rt_rl) != 0) {
        rt_rl.rlim_cur = 0;
    }
    const int sched_min = sched_get_priority_min(SCHED_RR);
    const int sched_max = sched_get_priority_max(SCHED_RR);

    rlimit nice_rl{0, 0};
    if (getrlimit(RLIMIT_NICE, &nice_rl) != 0) {
        nice_rl.rlim_cur = 0;
    }
    errno = 0;
    int cur_nice = getpriority(PRIO_PROCESS, 0);
    if (cur_nice == -1 && errno != 0) {
        cur_nice = 0;
    }

    const uint64_t rt_cur =
        (rt_rl.rlim_cur == RLIM_INFINITY) ? kUnlimitedRlimit : static_cast<uint64_t>(rt_rl.rlim_cur);
    const uint64_t nice_cur =
        (nice_rl.rlim_cur == RLIM_INFINITY) ? kUnlimitedRlimit : static_cast<uint64_t>(nice_rl.rlim_cur);
    AudioThreadPriority plan =
        compute_linux_audio_priority_plan(rt_cur, sched_min, sched_max, nice_cur, cur_nice, desired_rt, desired_nice);
    if (plan.kind == AudioThreadPriorityKind::RealtimeRR) {
        sched_param sp{};
        sp.sched_priority = plan.value;
        if (pthread_setschedparam(pthread_self(), SCHED_RR, &sp) == 0) {
            return plan;
        }
        // Fallback to RLIMIT_NICE if SCHED_RR was denied (e.g. cgroup rt_runtime_us = 0).
        plan = compute_linux_audio_priority_plan(0, sched_min, sched_max, nice_cur, cur_nice, desired_rt, desired_nice);
    }

    if (plan.kind == AudioThreadPriorityKind::Nice) {
        if (setpriority(PRIO_PROCESS, 0, plan.value) == 0) {
            return plan;
        }
    }

    return {AudioThreadPriorityKind::Unchanged, cur_nice};
}

void exit_now(int code) {
    syscall(SYS_exit_group, code); // not _exit: the host wraps _exit to diagnose otherwise unreported exits
    __builtin_unreachable();
}

void yield_thread() noexcept {
    ::sched_yield();
}

uint32_t online_cpu_count() noexcept {
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0 || n > 64)
        return 64;
    return static_cast<uint32_t>(n);
}

bool get_process_affinity(CpuSet& out) noexcept {
    CPU_ZERO(&out);
    if (::sched_getaffinity(0, sizeof(out), &out) != 0) {
        CPU_ZERO(&out);
        return false;
    }
    return true;
}

bool get_current_thread_affinity(CpuSet& out) noexcept {
    return get_process_affinity(out);
}

bool set_current_thread_affinity(const CpuSet& set) noexcept {
    return ::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) == 0;
}

std::vector<L3CacheDomain> detect_l3_cache_domains(const CpuSet& allowed) {
    return detect_l3_cache_domains_sysfs("/sys/devices/system/cpu", allowed);
}

void set_low_timer_slack() noexcept {
    static thread_local bool applied = false;
    if (applied)
        return;
    applied = true;
    const int saved = errno;
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
    errno = saved;
}

bool get_thread_nice(uint32_t tid, int& out_nice) noexcept {
    errno = 0;
    const int v = ::getpriority(PRIO_PROCESS, static_cast<id_t>(tid));
    if (errno != 0)
        return false;
    out_nice = v;
    return true;
}

int set_thread_nice(uint32_t tid, int nice_val) noexcept {
    return ::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_val);
}

void current_thread_stack_limits(uintptr_t& low, uintptr_t& high) noexcept {
    low = 0;
    high = 0;
    pthread_attr_t attr;
    if (::pthread_getattr_np(::pthread_self(), &attr) == 0) {
        void* base = nullptr;
        size_t sz = 0;
        if (::pthread_attr_getstack(&attr, &base, &sz) == 0) {
            low = reinterpret_cast<uintptr_t>(base);
            high = low + sz;
        }
        ::pthread_attr_destroy(&attr);
    }
}

bool os_owns_teb_client_id() noexcept {
    return false;
}

struct OsThread::Impl {
    pthread_t pt{};
    std::atomic<bool> sig_suspended{false};
    sem_t sig_ack_sem{};
    sem_t sig_resume_sem{};
    bool sems_inited = false;
};

namespace {
thread_local OsThread::Impl* t_sig_impl = nullptr;
std::once_flag g_sigusr2_once;

void sigusr2_handler(int) {
    OsThread::Impl* self = t_sig_impl;
    if (!self || !self->sems_inited)
        return;
    ::sem_post(&self->sig_ack_sem);
    while (self->sig_suspended.load(std::memory_order_acquire)) {
        if (::sem_wait(&self->sig_resume_sem) == 0)
            continue;
        if (errno == EINTR)
            continue;
        break;
    }
}

void install_sigusr2() {
    std::call_once(g_sigusr2_once, [] {
        struct sigaction sa{};
        sa.sa_handler = &sigusr2_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        ::sigaction(SIGUSR2, &sa, nullptr);
    });
}
} // namespace

OsThread::~OsThread() {
    if (impl_) {
        if (impl_->sems_inited) {
            ::sem_destroy(&impl_->sig_ack_sem);
            ::sem_destroy(&impl_->sig_resume_sem);
        }
        delete impl_;
        impl_ = nullptr;
    }
}

void OsThread::capture_current() noexcept {
    install_sigusr2();
    if (!impl_)
        impl_ = new Impl();
    impl_->pt = ::pthread_self();
    t_sig_impl = impl_;
    ktid_.store(thread_id(), std::memory_order_release);
    captured_.store(true, std::memory_order_release);
}

void OsThread::clear_current() noexcept {
    if (t_sig_impl == impl_)
        t_sig_impl = nullptr;
}

bool OsThread::is_current() const noexcept {
    return is_captured() && impl_ && ::pthread_equal(::pthread_self(), impl_->pt) != 0;
}

bool OsThread::is_alive() const noexcept {
    return is_captured() && impl_ && ::pthread_kill(impl_->pt, 0) != ESRCH;
}

void set_current_thread_name(const char* name) noexcept {
    char short_name[16]{};
    std::strncpy(short_name, name, 15);
    (void)::pthread_setname_np(::pthread_self(), short_name);
}

void lower_current_thread_priority() noexcept {
    (void)::setpriority(PRIO_PROCESS, 0, 10);
}

void OsThread::set_name(const char* name) noexcept {
    if (!is_captured() || !impl_ || !name)
        return;
    char short_name[16]{};
    std::strncpy(short_name, name, 15);
    (void)::pthread_setname_np(impl_->pt, short_name);
}

bool OsThread::set_affinity(const CpuSet& set) noexcept {
    if (!is_captured() || !impl_)
        return false;
    return ::pthread_setaffinity_np(impl_->pt, sizeof(set), &set) == 0;
}

void OsThread::suspend_live() noexcept {
    if (!is_captured() || !impl_ || is_current())
        return;
    install_sigusr2();
    if (!impl_->sems_inited) {
        if (::sem_init(&impl_->sig_ack_sem, 0, 0) == 0 && ::sem_init(&impl_->sig_resume_sem, 0, 0) == 0) {
            impl_->sems_inited = true;
        }
    }
    if (impl_->sems_inited) {
        impl_->sig_suspended.store(true, std::memory_order_release);
        if (::pthread_kill(impl_->pt, SIGUSR2) == 0) {
            while (::sem_wait(&impl_->sig_ack_sem) == -1 && errno == EINTR) {
            }
        }
    }
}

void OsThread::resume_live() noexcept {
    if (!is_captured() || !impl_ || !impl_->sems_inited)
        return;
    if (impl_->sig_suspended.load(std::memory_order_acquire)) {
        impl_->sig_suspended.store(false, std::memory_order_release);
        ::sem_post(&impl_->sig_resume_sem);
    }
}

int64_t process_voluntary_switches() noexcept {
    rusage ru{};
    return getrusage(RUSAGE_SELF, &ru) == 0 ? int64_t(ru.ru_nvcsw) : -1;
}

} // namespace host::os
