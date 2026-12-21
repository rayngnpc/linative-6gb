// Compile-time thread-safety annotations (Clang -Wthread-safety) and thin zero-overhead capability wrappers over
// std::mutex / std::shared_mutex. Standard library mutexes do not carry Clang capability attributes on libstdc++ or
// MSVC STL, so CheckedMutex / CheckedSharedMutex expose the same runtime storage and behaviour while allowing
// HOST_GUARDED_BY / HOST_REQUIRES / HOST_EXCLUDES to be verified statically on every build.
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>

#if defined(__clang__) && (!defined(SWIG))
#define HOST_THREAD_ANNOTATION_ATTRIBUTE_(x) __attribute__((x))
#else
#define HOST_THREAD_ANNOTATION_ATTRIBUTE_(x)
#endif

#define HOST_CAPABILITY(x) HOST_THREAD_ANNOTATION_ATTRIBUTE_(capability(x))
#define HOST_SCOPED_CAPABILITY HOST_THREAD_ANNOTATION_ATTRIBUTE_(scoped_lockable)
#define HOST_GUARDED_BY(x) HOST_THREAD_ANNOTATION_ATTRIBUTE_(guarded_by(x))
#define HOST_PT_GUARDED_BY(x) HOST_THREAD_ANNOTATION_ATTRIBUTE_(pt_guarded_by(x))
#define HOST_REQUIRES(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(requires_capability(__VA_ARGS__))
#define HOST_REQUIRES_SHARED(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(requires_shared_capability(__VA_ARGS__))
#define HOST_ACQUIRE(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(acquire_capability(__VA_ARGS__))
#define HOST_ACQUIRE_SHARED(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(acquire_shared_capability(__VA_ARGS__))
#define HOST_TRY_ACQUIRE(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(try_acquire_capability(__VA_ARGS__))
#define HOST_TRY_ACQUIRE_SHARED(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(try_acquire_shared_capability(__VA_ARGS__))
#define HOST_RELEASE(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(release_capability(__VA_ARGS__))
#define HOST_RELEASE_SHARED(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(release_shared_capability(__VA_ARGS__))
#define HOST_RELEASE_GENERIC(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(release_generic_capability(__VA_ARGS__))
#define HOST_EXCLUDES(...) HOST_THREAD_ANNOTATION_ATTRIBUTE_(locks_excluded(__VA_ARGS__))
#define HOST_ASSERT_CAPABILITY(x) HOST_THREAD_ANNOTATION_ATTRIBUTE_(assert_capability(x))
#define HOST_ASSERT_SHARED_CAPABILITY(x) HOST_THREAD_ANNOTATION_ATTRIBUTE_(assert_shared_capability(x))
#define HOST_RETURN_CAPABILITY(x) HOST_THREAD_ANNOTATION_ATTRIBUTE_(lock_returned(x))
#define HOST_NO_THREAD_SAFETY_ANALYSIS HOST_THREAD_ANNOTATION_ATTRIBUTE_(no_thread_safety_analysis)

namespace host::os {

class HOST_CAPABILITY("mutex") CheckedMutex {
  public:
    constexpr CheckedMutex() noexcept = default;
    CheckedMutex(const CheckedMutex&) = delete;
    CheckedMutex& operator=(const CheckedMutex&) = delete;

    void lock() HOST_ACQUIRE() { mu_.lock(); }
    bool try_lock() HOST_TRY_ACQUIRE(true) { return mu_.try_lock(); }
    void unlock() HOST_RELEASE() { mu_.unlock(); }

    std::mutex& native() noexcept { return mu_; }
    const CheckedMutex& operator!() const noexcept { return *this; }

  private:
    std::mutex mu_;
};

class HOST_CAPABILITY("mutex") CheckedSharedMutex {
  public:
    CheckedSharedMutex() = default;
    CheckedSharedMutex(const CheckedSharedMutex&) = delete;
    CheckedSharedMutex& operator=(const CheckedSharedMutex&) = delete;

    void lock() HOST_ACQUIRE() { mu_.lock(); }
    bool try_lock() HOST_TRY_ACQUIRE(true) { return mu_.try_lock(); }
    void unlock() HOST_RELEASE() { mu_.unlock(); }

    void lock_shared() HOST_ACQUIRE_SHARED() { mu_.lock_shared(); }
    bool try_lock_shared() HOST_TRY_ACQUIRE_SHARED(true) { return mu_.try_lock_shared(); }
    void unlock_shared() HOST_RELEASE_SHARED() { mu_.unlock_shared(); }

    std::shared_mutex& native() noexcept { return mu_; }
    const CheckedSharedMutex& operator!() const noexcept { return *this; }

  private:
    std::shared_mutex mu_;
};

class HOST_SCOPED_CAPABILITY CheckedLockGuard {
  public:
    explicit CheckedLockGuard(CheckedMutex& mu) HOST_ACQUIRE(mu) : mu_(mu) { mu_.lock(); }
    ~CheckedLockGuard() HOST_RELEASE() { mu_.unlock(); }

    CheckedLockGuard(const CheckedLockGuard&) = delete;
    CheckedLockGuard& operator=(const CheckedLockGuard&) = delete;

  private:
    CheckedMutex& mu_;
};

class HOST_SCOPED_CAPABILITY CheckedUniqueLock {
  public:
    explicit CheckedUniqueLock(CheckedMutex& mu) HOST_ACQUIRE(mu) : lock_(mu.native()) {}
    CheckedUniqueLock(CheckedMutex& mu, std::adopt_lock_t) HOST_REQUIRES(mu) : lock_(mu.native(), std::adopt_lock) {}
    ~CheckedUniqueLock() HOST_RELEASE() {
        if (lock_.owns_lock())
            lock_.unlock();
    }

    CheckedUniqueLock(const CheckedUniqueLock&) = delete;
    CheckedUniqueLock& operator=(const CheckedUniqueLock&) = delete;

    void lock() HOST_ACQUIRE() { lock_.lock(); }
    bool try_lock() HOST_TRY_ACQUIRE(true) { return lock_.try_lock(); }
    void unlock() HOST_RELEASE() { lock_.unlock(); }
    bool owns_lock() const noexcept { return lock_.owns_lock(); }

    void wait(std::condition_variable& cv) { cv.wait(lock_); }
    template <typename Pred> void wait(std::condition_variable& cv, Pred&& pred) {
        cv.wait(lock_, std::forward<Pred>(pred));
    }
    template <typename Rep, typename Period>
    std::cv_status wait_for(std::condition_variable& cv, const std::chrono::duration<Rep, Period>& rel_time) {
        return cv.wait_for(lock_, rel_time);
    }
    template <typename Rep, typename Period, typename Pred>
    bool wait_for(std::condition_variable& cv, const std::chrono::duration<Rep, Period>& rel_time, Pred&& pred) {
        return cv.wait_for(lock_, rel_time, std::forward<Pred>(pred));
    }
    template <typename Clock, typename Duration>
    std::cv_status wait_until(std::condition_variable& cv, const std::chrono::time_point<Clock, Duration>& abs_time) {
        return cv.wait_until(lock_, abs_time);
    }
    template <typename Clock, typename Duration, typename Pred>
    bool wait_until(std::condition_variable& cv, const std::chrono::time_point<Clock, Duration>& abs_time,
                    Pred&& pred) {
        return cv.wait_until(lock_, abs_time, std::forward<Pred>(pred));
    }

    std::unique_lock<std::mutex>& native() noexcept { return lock_; }

  private:
    std::unique_lock<std::mutex> lock_;
};

class HOST_SCOPED_CAPABILITY CheckedSharedLock {
  public:
    explicit CheckedSharedLock(CheckedSharedMutex& mu) HOST_ACQUIRE_SHARED(mu) : mu_(mu) { mu_.lock_shared(); }
    ~CheckedSharedLock() HOST_RELEASE() { mu_.unlock_shared(); }

    CheckedSharedLock(const CheckedSharedLock&) = delete;
    CheckedSharedLock& operator=(const CheckedSharedLock&) = delete;

  private:
    CheckedSharedMutex& mu_;
};

class HOST_SCOPED_CAPABILITY CheckedExclusiveLock {
  public:
    explicit CheckedExclusiveLock(CheckedSharedMutex& mu) HOST_ACQUIRE(mu) : mu_(mu) { mu_.lock(); }
    ~CheckedExclusiveLock() HOST_RELEASE() { mu_.unlock(); }

    CheckedExclusiveLock(const CheckedExclusiveLock&) = delete;
    CheckedExclusiveLock& operator=(const CheckedExclusiveLock&) = delete;

  private:
    CheckedSharedMutex& mu_;
};

} // namespace host::os
