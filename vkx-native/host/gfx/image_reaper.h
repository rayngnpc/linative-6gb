#pragma once
// The gfx_reaper thread: destroys images, and runs deferred last releases, off the completion and render threads.
//
// Image::~Image() frees views, heap indices and VRAM (vkDestroyImage, vkFreeMemory):
// tens of milliseconds for a batch of large images. Run on gfx_completion it held back every later retirement and the
// game fences they publish, so the card sat idle waiting for work the game could not yet submit (late_submit gaps).
// Run on renderThread_Entry when the GPU had drained (completed_serial() >= submitted), it amplified streaming bursts
// into synchronous destruction storms. Callers hand dead images here and return immediately.
//
// Nothing is held while an image is destroyed or released, so either may re-enter the device (a twin's last release
// or a deferred release landing back in VkDeviceContext::retire_image on this thread is destroyed inline so flush()
// waits for the entire chain, or deferred to its own ticket if new GPU work is in flight).

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "os/thread_safety.h"

namespace host::gfx {

class Image;

class ImageReaper {
  public:
    ImageReaper() = default;
    ImageReaper(const ImageReaper&) = delete;
    ImageReaper& operator=(const ImageReaper&) = delete;
    ~ImageReaper() { stop(); }

    void start();
    // Does everything already posted, then joins. Later posts are refused (their callers do the work inline).
    void stop();

    // Hand images to the reaper: deleted (their last reference already gone and their GPU work retired) or released
    // (a reference the caller may not drop under its own locks). False when the reaper does not run in this process
    // (not started, stopped, or a forked child, which has no threads): the caller does the work itself.
    bool post_destroy(Image* img);
    bool post_destroy(std::vector<Image*>& imgs); // emptied when accepted
    bool post_release(std::vector<Image*>& imgs); // emptied when accepted

    // Returns once everything posted before the call is done (at once on the reaper thread itself, or where the reaper
    // does not run). The device's wait_idle() calls it after the completion thread has settled.
    void flush();

    // Destroys/releases images in bounded slices with a brief interruptible yield between slices so large eviction
    // bursts never monopolize the Vulkan driver's internal destroy mutex for tens of ms. `flush()` and `stop()` wake
    // any pacing sleep immediately and drain remaining work unpaced.
    static constexpr size_t kDefaultSliceSize = 8;
    static constexpr uint32_t kDefaultSlicePauseUs = 150;
    // Emergency VRAM-pressure high-water mark: when pending destructions+releases reach this threshold, submit-priority
    // yielding is bypassed until backlog drops below it so memory reclamation can never starve. Kept well above normal
    // streaming eviction bursts (~500-2000 images) so gfx_reaper never battles the queue owner for NVIDIA's driver
    // allocator mutex during active frame submission.
    static constexpr size_t kDefaultSubmitYieldHighWater = 4096;

    // Submit-priority yield gate: while gfx_submit is inside a critical section (memory flush, prepare_fixup_detiles,
    // fixup recording, or batch submission), ImageReaper yields before starting a slice and preempts mid-slice after
    // at most 1 image so vkDestroyImage/vkDestroyImageView never contend on NVIDIA's driver allocator mutex.
    // Fast path is lock-free (atomic refcount); end_submit_critical() locks mutex_ only when the reaper is parked.
    // Lock ordering invariant: gfx_submit must NEVER call flush() while holding SubmitBusyGuard (and flush() always
    // bypasses yielding unconditionally as defense in depth).
    void begin_submit_critical() noexcept;
    void end_submit_critical() noexcept;

    class SubmitBusyGuard {
      public:
        explicit SubmitBusyGuard(ImageReaper& reaper) noexcept : reaper_(&reaper) { reaper_->begin_submit_critical(); }
        SubmitBusyGuard(const SubmitBusyGuard&) = delete;
        SubmitBusyGuard& operator=(const SubmitBusyGuard&) = delete;
        ~SubmitBusyGuard() noexcept { release(); }

        void release() noexcept {
            if (reaper_) {
                reaper_->end_submit_critical();
                reaper_ = nullptr;
            }
        }

      private:
        ImageReaper* reaper_;
    };

    void set_pacing_for_test(size_t slice_size, uint32_t pause_us) noexcept {
        slice_size_.store(slice_size, std::memory_order_relaxed);
        slice_pause_us_.store(pause_us, std::memory_order_relaxed);
    }
    void set_submit_yield_high_water_for_test(size_t high_water) noexcept {
        submit_yield_high_water_.store(high_water, std::memory_order_relaxed);
    }
    size_t submit_yield_high_water() const noexcept { return submit_yield_high_water_.load(std::memory_order_relaxed); }
    bool is_submit_critical() const noexcept { return submit_busy_.load(std::memory_order_acquire) != 0; }

    uint64_t destroyed() const noexcept { return destroyed_.load(std::memory_order_relaxed); }
    uint64_t max_slice_count() const noexcept { return max_slice_count_.load(std::memory_order_relaxed); }
    double max_slice_ms() const noexcept { return double(max_slice_ns_.load(std::memory_order_relaxed)) * 1e-6; }
    uint64_t pacing_pauses() const noexcept { return pacing_pauses_.load(std::memory_order_relaxed); }
    uint64_t submit_yields() const noexcept { return submit_yields_.load(std::memory_order_relaxed); }
    uint64_t submit_mid_slice_preempts() const noexcept {
        return submit_mid_slice_preempts_.load(std::memory_order_relaxed);
    }

  private:
    void loop();
    bool runs_here() const noexcept;

    host::os::CheckedMutex mutex_; // a leaf: nothing else is taken under it
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<Image*> to_destroy_ HOST_GUARDED_BY(mutex_);
    std::vector<Image*> to_release_ HOST_GUARDED_BY(mutex_);
    uint64_t posted_ HOST_GUARDED_BY(mutex_) = 0;        // posts accepted
    uint64_t done_ HOST_GUARDED_BY(mutex_) = 0;          // posts done
    uint32_t flush_waiters_ HOST_GUARDED_BY(mutex_) = 0; // threads blocked in flush() (bypasses pacing/yield)
    bool running_ HOST_GUARDED_BY(mutex_) = false;
    std::atomic<uint32_t> pid_{0}; // the process the thread runs in (0: none)
    std::thread thread_;
    std::atomic<size_t> slice_size_{kDefaultSliceSize};
    std::atomic<uint32_t> slice_pause_us_{kDefaultSlicePauseUs};
    std::atomic<size_t> submit_yield_high_water_{kDefaultSubmitYieldHighWater};
    std::atomic<uint32_t> submit_busy_{0};          // active SubmitBusyGuard nesting count
    std::atomic<bool> submit_yield_waiting_{false}; // true while loop() is parked waiting for submit_busy_ == 0
    std::atomic<uint64_t> destroyed_{0};
    std::atomic<uint64_t> max_slice_count_{0};
    std::atomic<uint64_t> max_slice_ns_{0};
    std::atomic<uint64_t> pacing_pauses_{0};
    std::atomic<uint64_t> submit_yields_{0};
    std::atomic<uint64_t> submit_mid_slice_preempts_{0};
};

} // namespace host::gfx
