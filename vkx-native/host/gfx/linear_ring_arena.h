#pragma once

// Timeline-retired FIFO byte-slice ring suballocator (VM-10).
//
// Manages aligned contiguous byte ranges [offset, offset + aligned_bytes) inside a caller-owned fixed-capacity buffer
// without knowing anything about Vulkan, mutexes, or queue handles. Each arena belongs to one independent ordering
// domain (for example, GpuDetiler's q0 coherent Jobs Arena and q0 DEVICE_LOCAL Linear Output Arena): the caller passes
// its own timeline completion queries to `acquire_reclaiming`, so unrelated queues never couple progress or trim ages.
//
// Why TexStagingSlab (vk_submit.cpp) and RtManager::TransientSlab (rt_manager.cpp) stay independent:
//   - TexStagingSlab serves both CPU-detile fixups and Recording::on_reset transfers across arbitrary queues with
//     per-slab growth and recording-lifetime refcounting (2 allocs / 4,629 reuses in Run 468); it is NOT a single-queue
//     FIFO timeline domain.
//   - RtManager::TransientSlab serves AS build/unpack/patch transients across q0..q4 with per-batch touched-slab
//     refcounts and separate host/device slab pools.
// Force-fitting multi-queue refcounted slab pools onto a single-timeline FIFO ring would couple unrelated queue
// progress, violating VM-10's ordering-domain isolation principle.

#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>

namespace host::gfx {

struct LinearRingSlice {
    uint64_t id = 0; // non-zero for arena slices; 0 is reserved by callers for standalone overflow buffers
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

class LinearRingArena {
  public:
    LinearRingArena() = default;

    void reset(uint64_t capacity, uint64_t align = 256) {
        capacity_ = capacity;
        align_ = normalize_align(align);
        head_ = 0;
        active_.clear();
    }

    void clear() noexcept {
        head_ = 0;
        active_.clear();
    }

    uint64_t capacity() const noexcept { return capacity_; }
    uint64_t align() const noexcept { return align_; }
    uint64_t head() const noexcept { return head_; }
    size_t active_count() const noexcept { return active_.size(); }
    bool empty() const noexcept { return active_.empty(); }

    // Reclaims all contiguous FIFO-head slices that have either been explicitly released or whose committed timeline
    // serial is <= `completed_serial`. Resets the ring head to 0 whenever the arena becomes empty.
    uint64_t reclaim(uint64_t completed_serial) noexcept {
        uint64_t reclaimed = 0;
        while (!active_.empty()) {
            const Entry& front = active_.front();
            if (!front.released && front.serial > completed_serial)
                break;
            active_.pop_front();
            ++reclaimed;
        }
        if (active_.empty())
            head_ = 0;
        return reclaimed;
    }

    // Attempts to suballocate `bytes` (aligned up to `align()`) from the ring without polling any timeline.
    // Returns false if `capacity() == 0`, `bytes == 0`, or no contiguous span of `aligned_bytes` fits.
    bool acquire(uint64_t bytes, LinearRingSlice& out) {
        out = {};
        if (!capacity_ || !bytes || bytes > capacity_)
            return false;
        const uint64_t aligned_need = align_up(bytes, align_);
        if (aligned_need < bytes || aligned_need > capacity_)
            return false;

        uint64_t start = UINT64_MAX;
        if (active_.empty()) {
            head_ = 0;
            start = 0;
        } else {
            const uint64_t tail = active_.front().start;
            const uint64_t off = align_up(head_, align_);
            if (head_ > tail) {
                if (off >= head_ && off <= capacity_ && capacity_ - off >= aligned_need) {
                    start = off;
                } else if (aligned_need <= tail) {
                    start = 0;
                }
            } else {
                if (off >= head_ && off <= tail && tail - off >= aligned_need)
                    start = off;
            }
        }
        if (start == UINT64_MAX)
            return false;

        uint64_t id = next_id_++;
        if (id == 0)
            id = next_id_++;
        head_ = start + aligned_need;
        active_.push_back(Entry{id, start, head_, UINT64_MAX, false});
        out = LinearRingSlice{id, start, bytes};
        return true;
    }

    // Reclaims against the cheap cached timeline value first, attempts `acquire`, and only if the ring is full falls
    // back to polling the hardware timeline callback so completion-thread lag never forces unnecessary overflow.
    template <typename FastCompletedFn, typename HwCompletedFn>
    bool acquire_reclaiming(uint64_t bytes, LinearRingSlice& out, FastCompletedFn&& fast_completed,
                            HwCompletedFn&& hw_completed, uint64_t* out_reclaimed = nullptr) {
        out = {};
        if (out_reclaimed)
            *out_reclaimed = 0;
        if (!capacity_ || !bytes || bytes > capacity_)
            return false;
        const uint64_t completed = fast_completed();
        uint64_t reclaimed = reclaim(completed);
        if (acquire(bytes, out)) {
            if (out_reclaimed)
                *out_reclaimed = reclaimed;
            return true;
        }
        const uint64_t hw = hw_completed();
        if (hw > completed) {
            const uint64_t extra = reclaim(hw);
            reclaimed += extra;
            if (extra > 0 && acquire(bytes, out)) {
                if (out_reclaimed)
                    *out_reclaimed = reclaimed;
                return true;
            }
        }
        if (out_reclaimed)
            *out_reclaimed = reclaimed;
        return false;
    }

    // Stamps the submission timeline serial onto a previously acquired slice. Scans from the back because commit
    // normally follows acquire closely in FIFO order.
    bool commit(uint64_t slice_id, uint64_t serial) noexcept {
        if (!slice_id)
            return false;
        for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
            if (it->id == slice_id) {
                it->serial = serial;
                return true;
            }
        }
        return false;
    }

    // Marks `slice_id` released (e.g., from a retirement callback or early error cleanup) and reclaims any ready
    // prefix up through `completed_serial`.
    uint64_t release(uint64_t slice_id, uint64_t completed_serial) noexcept {
        if (!slice_id)
            return 0;
        for (Entry& e : active_) {
            if (e.id == slice_id) {
                e.released = true;
                break;
            }
        }
        return reclaim(completed_serial);
    }

  private:
    struct Entry {
        uint64_t id = 0;
        uint64_t start = 0;
        uint64_t end = 0;
        uint64_t serial = UINT64_MAX;
        bool released = false;
    };

    static uint64_t normalize_align(uint64_t align) noexcept {
        uint64_t a = std::max<uint64_t>(1, align);
        if ((a & (a - 1)) == 0)
            return a;
        uint64_t p = 1;
        while (p < a && p < (1ull << 62))
            p <<= 1;
        return p;
    }

    static uint64_t align_up(uint64_t v, uint64_t align) noexcept { return (v + align - 1) & ~(align - 1); }

    uint64_t capacity_ = 0;
    uint64_t align_ = 256;
    uint64_t head_ = 0;
    uint64_t next_id_ = 1;
    std::deque<Entry> active_;
};

} // namespace host::gfx
