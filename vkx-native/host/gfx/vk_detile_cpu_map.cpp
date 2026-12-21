// CPU-mapped card-written texture tracking, HostHeap direct-VA read/write synchronization, and unmap disarm.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "gfx/memory/unmap_ranges.h"
#include "gfx/vk_backend.h"
#include "os/clock.h"
#include "os/thread.h"

namespace host::gfx {

namespace {

uint64_t detile_mono_ns() noexcept {
    return os::mono_ns();
}

const char* cpu_read_forget_reason_name(uint8_t raw) noexcept {
    switch (Image::CpuReadForgetReason(raw)) {
    case Image::CpuReadForgetReason::None:
        return "fresh";
    case Image::CpuReadForgetReason::UnmapHanded:
        return "forgotten_unmap_handed";
    case Image::CpuReadForgetReason::UnmapGuest:
        return "forgotten_unmap_guest";
    case Image::CpuReadForgetReason::Release:
        return "forgotten_release";
    case Image::CpuReadForgetReason::Other:
        return "forgotten_other";
    }
    return "fresh";
}

void disarm_cpu_read_locked(vk_detail::CpuRead& c) noexcept {
    c.write_to_guest_va = false;
    c.host_heap_direct = false;
    c.staging_promote_on_map = false;
    c.va = 0;
    if (c.image) {
        c.image->direct_host_heap_read.store(false, std::memory_order_release);
        c.image->direct_host_heap_published.store(false, std::memory_order_release);
    }
}

} // namespace

bool VkDeviceContext::try_lock_cpu_read_for_test() {
    if (cpu_read_.mutex.try_lock()) {
        cpu_read_.mutex.unlock();
        return true;
    }
    return false;
}

void* VkDeviceContext::map_card_written(Image* img, uint64_t va, uint64_t bytes, uint64_t caller_rip) {
    const bool track = __builtin_expect(stutter_log_active(), 0);
    struct Timed {
        VkDeviceContext& c;
        Image* img;
        uint64_t va;
        uint64_t bytes;
        uint64_t caller_rip;
        bool track;
        uint64_t mono0;
        uint64_t ticket;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        bool first = false;
        bool read_back = false;
        bool raced = false;
        const char* reason = "fast";
        const char* wait_mode = "fast";
        uint64_t drain_ns = 0;
        uint64_t gpu_wait_ns = 0;
        uint64_t readback_ns = 0;
        uint64_t retile_ns = 0;
        uint64_t lock_ns = 0;
        uint64_t host_copy_ns = 0;
        ~Timed() {
            const uint64_t elapsed = uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            {
                std::lock_guard<std::mutex> sl(c.stats_mutex_);
                ++c.stats_.texture_maps;
                c.stats_.texture_map_readbacks += read_back;
                c.stats_.texture_map_wait_ns += elapsed;
                if (first) {
                    ++c.stats_.texture_first_maps;
                    c.stats_.texture_first_map_ns += elapsed;
                }
            }
            if (__builtin_expect(track, 0)) {
                const uint64_t total_ns = detile_mono_ns() - mono0;
                if (__builtin_expect(total_ns >= c.profile_.stutter_threshold_ns.load(std::memory_order_relaxed), 0)) {
                    const uint64_t tid = static_cast<uint64_t>(os::thread_id());
                    char detail[416];
                    std::snprintf(
                        detail, sizeof detail,
                        "tid=%llu ticket=%llu rip=0x%llx va=0x%llx bytes=%llu dims=%ux%ux%u fmt=%u mips=%u first=%u "
                        "raced=%u init=%u reason=%s worker_drain=%llu gpu_wait=%llu readback=%llu retile=%llu "
                        "lock=%llu host_copy=%llu wait_mode=%s",
                        static_cast<unsigned long long>(tid), static_cast<unsigned long long>(ticket),
                        static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(va),
                        static_cast<unsigned long long>(bytes), img->width, img->height, img->depth, img->dxgi_format,
                        img->mips, unsigned(first), unsigned(raced),
                        unsigned(img->initialized.load(std::memory_order_relaxed)), reason,
                        static_cast<unsigned long long>(drain_ns / 1000),
                        static_cast<unsigned long long>(gpu_wait_ns / 1000),
                        static_cast<unsigned long long>(readback_ns / 1000),
                        static_cast<unsigned long long>(retile_ns / 1000),
                        static_cast<unsigned long long>(lock_ns / 1000),
                        static_cast<unsigned long long>(host_copy_ns / 1000), wait_mode);
                    c.log_stutter_event("MAP", total_ns, detail);
                }
            }
        }
    } timed{*this,
            img,
            va,
            bytes,
            caller_rip,
            track,
            track ? detile_mono_ns() : 0,
            track ? enqueued_serial_.load(std::memory_order_relaxed) : 0};
    // Synchronize strictly against this image's true writer frontier (queued ticket + per-queue submitted serial across
    // direct writes, fixups/detiles, UAV storage slots, overlapping aliases, and unknown-write fallback) instead of
    // draining unrelated submit-worker work or calling `run_now()` on q0.
    auto sync_writer_frontier = [&](uint64_t (&need_q)[kMaxQueues], bool& was_initialized) {
        const uint64_t td0 = track ? detile_mono_ns() : 0;
        std::vector<uint32_t> storage_slots;
        auto collect_storage_slots = [&](Image* target) {
            std::lock_guard<std::mutex> vl(target->views_mutex);
            for (const ImageView* v : target->views) {
                if (const uint32_t h = v->heap_storage.load(std::memory_order_acquire))
                    storage_slots.push_back(h);
                for (uint32_t eh : v->extra_heap_storage)
                    if (eh)
                        storage_slots.push_back(eh);
            }
        };
        collect_storage_slots(img);

        const bool is_aliased = img->has_aliased_backing();
        std::vector<Image*> overlap_aliases;
        if (is_aliased) {
            if (img->rt_pool_backing) {
                img->rt_pool_backing->for_each_overlapping_member(img, [&](Image* other) {
                    if (other && other != img && other->try_retain())
                        overlap_aliases.push_back(other);
                });
            } else if (img->guest_bytes > 0) {
                std::lock_guard<std::mutex> alock(alias_.mutex);
                uint64_t visits = 0;
                const uint64_t im_end =
                    (img->guest_va <= UINT64_MAX - img->guest_bytes) ? (img->guest_va + img->guest_bytes) : UINT64_MAX;
                alias_.placed_intervals.query_overlap(
                    img->guest_va, im_end,
                    [&](Image* other) {
                        if (other && other != img && other->try_retain())
                            overlap_aliases.push_back(other);
                    },
                    visits);
            }
            for (Image* other : overlap_aliases)
                collect_storage_slots(other);
        }
        if (!storage_slots.empty()) {
            std::sort(storage_slots.begin(), storage_slots.end());
            storage_slots.erase(std::unique(storage_slots.begin(), storage_slots.end()), storage_slots.end());
        }

        uint64_t need_seq = img->last_writer_ticket.load(std::memory_order_acquire);
        for (Image* other : overlap_aliases)
            need_seq = std::max(need_seq, other->last_writer_ticket.load(std::memory_order_acquire));

        bool has_pending_fixup = false;
        {
            std::lock_guard<std::mutex> sl(stale_mutex_);
            auto matches_target = [&](const Image* cand) noexcept -> bool {
                if (cand == img)
                    return true;
                for (const Image* other : overlap_aliases)
                    if (cand == other)
                        return true;
                return false;
            };
            for (const Image* p : stale_) {
                if (matches_target(p)) {
                    has_pending_fixup = true;
                    break;
                }
            }
            if (!has_pending_fixup) {
                for (const Image* p : pending_init_) {
                    if (matches_target(p)) {
                        has_pending_fixup = true;
                        break;
                    }
                }
            }
            if (!has_pending_fixup) {
                for (const PendingDescriptorRebind& rb : pending_rebinds_) {
                    if (rb.image && matches_target(rb.image) &&
                        !rb.image->initialized.load(std::memory_order_acquire)) {
                        has_pending_fixup = true;
                        break;
                    }
                }
            }
            if (!has_pending_fixup) {
                for (const PendingDirectImageUpload& up : pending_direct_uploads_) {
                    if (up.image && matches_target(up.image)) {
                        has_pending_fixup = true;
                        break;
                    }
                }
            }
            if (has_pending_fixup)
                need_seq = std::max(need_seq, submit_q_.seq_enqueued.load(std::memory_order_acquire));
        }
        // Re-read after releasing stale_mutex_ in case flush_and_prepare_fixups just popped the pending fixup.
        const uint64_t direct_img_seq = img->last_writer_ticket.load(std::memory_order_acquire);
        need_seq = std::max(need_seq, direct_img_seq);
        std::vector<PendingWriterTarget> direct_targets;
        direct_targets.reserve(1 + overlap_aliases.size());
        direct_targets.push_back({img, direct_img_seq});
        for (Image* other : overlap_aliases) {
            const uint64_t os = other->last_writer_ticket.load(std::memory_order_acquire);
            direct_targets.push_back({other, os});
            need_seq = std::max(need_seq, os);
        }

        const uint64_t need_uav_seq =
            !storage_slots.empty() ? pending_writers_.uav_enqueued_seq.load(std::memory_order_acquire) : 0;
        const uint64_t need_aliased_seq =
            is_aliased ? pending_writers_.aliased_writer_enqueued_seq.load(std::memory_order_acquire) : 0;
        need_seq = std::max(need_seq, need_uav_seq);
        need_seq = std::max(need_seq, need_aliased_seq);

        // RT-only images (never created with ALLOW_UNORDERED_ACCESS and never bound as storage views, nor aliasing a
        // UAV-capable image) cannot be written by unbounded/bindless UAV dispatches, so
        // pending_writers_.unknown_writer_q_serial must not force a whole-GPU fallback_full drain on them.
        bool can_be_uav_written = ((img->xg_desc.flags & 4u) != 0) || !storage_slots.empty();
        for (Image* other : overlap_aliases)
            if ((other->xg_desc.flags & 4u) != 0)
                can_be_uav_written = true;

        const uint64_t unk_seq =
            can_be_uav_written ? pending_writers_.unknown_writer_enqueued_seq.load(std::memory_order_acquire) : 0;
        bool used_unknown = false;
        if (unk_seq > submit_q_.seq_processed.load(std::memory_order_acquire)) {
            need_seq = std::max(need_seq, unk_seq);
            used_unknown = true;
        }

        bool did_worker_wait = false;
        if (need_seq > submit_q_.seq_processed.load(std::memory_order_acquire)) {
            did_worker_wait = true;
            wait_submit_seq(need_seq);
        }
        // MAP-2 + S2/S3/S4: Wait on the unified loss-aware pending-writer CV until every relevant parked or split
        // writer (matching direct image, matching bounded UAV storage slot, aliased, or unknown) up to the captured
        // watermarks has posted its final relevant segment's GPU serial (or been cancelled on device loss).
        if (wait_pending_writers(direct_targets.data(), direct_targets.size(), storage_slots, need_uav_seq,
                                 need_aliased_seq, unk_seq, used_unknown))
            did_worker_wait = true;
        if (img->writer_submit_active.load(std::memory_order_acquire) != 0) {
            did_worker_wait = true;
            wait_image_active_writers(img);
        }
        for (Image* other : overlap_aliases) {
            if (other->writer_submit_active.load(std::memory_order_acquire) != 0) {
                did_worker_wait = true;
                wait_image_active_writers(other);
            }
        }
        const uint64_t tg0 = track ? detile_mono_ns() : 0;
        if (track && did_worker_wait)
            timed.drain_ns += tg0 - td0;

        // S5: Acquire `initialized` BEFORE collecting per-queue writer serials so PresentX's q0 transition (which
        // stamps `last_writer_q_serial[0]` before releasing `initialized = true`) cannot slip between serial capture
        // and the readback decision.
        was_initialized = img->initialized.load(std::memory_order_acquire);
        for (uint32_t q = 0; q < vk_queue_count_; ++q) {
            uint64_t s = img->last_writer_q_serial[q].load(std::memory_order_acquire);
            for (uint32_t h : storage_slots)
                s = std::max(s, pending_writers_.uav_slot_writer_serial[h & kUavSlotHashMask][q].load(
                                    std::memory_order_acquire));
            if (is_aliased) {
                s = std::max(s, pending_writers_.aliased_writer_q_serial[q].load(std::memory_order_acquire));
                for (Image* other : overlap_aliases)
                    s = std::max(s, other->last_writer_q_serial[q].load(std::memory_order_acquire));
            }
            if (can_be_uav_written) {
                const uint64_t unk_s = pending_writers_.unknown_writer_q_serial[q].load(std::memory_order_acquire);
                if (unk_s > q_completed_[q].load(std::memory_order_acquire))
                    used_unknown = true;
                s = std::max(s, unk_s);
            }
            need_q[q] = s;
        }
        for (Image* other : overlap_aliases)
            other->release();
        overlap_aliases.clear();

        bool did_gpu_wait = false;
        for (uint32_t q = 0; q < vk_queue_count_; ++q) {
            if (need_q[q] > q_completed_[q].load(std::memory_order_acquire)) {
                did_gpu_wait = true;
                wait_queue_serial(q, need_q[q]);
            }
        }
        if (track && did_gpu_wait)
            timed.gpu_wait_ns += detile_mono_ns() - tg0;

        if (used_unknown) {
            submit_q_.texture_map_fallback_full.fetch_add(1, std::memory_order_relaxed);
            timed.wait_mode = "full";
        } else if (did_worker_wait || did_gpu_wait) {
            submit_q_.texture_map_narrow_wait.fetch_add(1, std::memory_order_relaxed);
            timed.wait_mode = "narrow";
        } else {
            submit_q_.texture_map_narrow_skip.fetch_add(1, std::memory_order_relaxed);
            timed.wait_mode = "skip";
        }
    };

    // DiagConfig::map_sync: synchronous read-back at each Map for diagnostic comparison, using the same narrow
    // writer-frontier sync + `run_now_readback()` (avoiding whole-worker drains and `run_now()` q0 stalls).
    if (config_.diag.map_sync && img->cpu_read.load(std::memory_order_acquire)) {
        timed.reason = "sync_cmp";
        uint64_t need_q[kMaxQueues]{};
        bool was_initialized = false;
        sync_writer_frontier(need_q, was_initialized);
        RetileReadback rb{};
        if (was_initialized) {
            const uint64_t tr0 = track ? detile_mono_ns() : 0;
            if (!run_now_readback(img, need_q, rb))
                stop_loudly("ID3D12Resource::Map: GPU readback submission failed", 0);
            if (track)
                timed.readback_ns += detile_mono_ns() - tr0;
        }
        std::shared_ptr<CpuRead> target;
        std::vector<uint8_t> retiled;
        {
            const uint64_t tl0 = track ? detile_mono_ns() : 0;
            std::lock_guard<std::mutex> cl(cpu_read_.mutex);
            if (track)
                timed.lock_ns += detile_mono_ns() - tl0;
            for (auto& c : cpu_read_.entries)
                if (c->image == img && !c->dead) {
                    target = c;
                    if (was_initialized)
                        retiled = c->handed;
                    break;
                }
        }
        if (target) {
            if (was_initialized) {
                const uint64_t t_rt0 = track ? detile_mono_ns() : 0;
                finish_retile_into(rb, reinterpret_cast<uint64_t>(retiled.data()), target->bytes);
                release_retile(rb);
                if (track)
                    timed.retile_ns += detile_mono_ns() - t_rt0;
                const uint64_t tl1 = track ? detile_mono_ns() : 0;
                std::lock_guard<std::mutex> cl(cpu_read_.mutex);
                if (track)
                    timed.lock_ns += detile_mono_ns() - tl1;
                if (!target->dead && target->image == img) {
                    const size_t n = std::min(target->handed.size(), retiled.size());
                    std::memcpy(target->handed.data(), retiled.data(), n);
                    if (target->pristine.size() != target->handed.size())
                        target->pristine.resize(target->handed.size());
                    std::memcpy(target->pristine.data(), target->handed.data(), target->handed.size());
                    target->newest.clear();
                    target->published_seq = target->next_submit_seq;
                    timed.read_back = true;
                    return target->handed.data();
                }
            } else {
                release_retile(rb);
                std::lock_guard<std::mutex> cl(cpu_read_.mutex);
                if (!target->dead && target->image == img)
                    return target->handed.data();
            }
        } else {
            release_retile(rb);
        }
    }
    if (img->cpu_read.load(std::memory_order_acquire)) {
        const uint64_t tl0 = track ? detile_mono_ns() : 0;
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        if (track)
            timed.lock_ns += detile_mono_ns() - tl0;
        for (auto& c : cpu_read_.entries)
            if (c->image == img && !c->dead) {
                if (c->host_heap_direct && c->va) {
                    if (c->published_seq == 0 && img->initialized.load(std::memory_order_acquire))
                        break;
                    return reinterpret_cast<void*>(c->va);
                }
                if (!c->newest.empty()) {
                    std::memcpy(c->handed.data(), c->newest.data(), std::min(c->handed.size(), c->newest.size()));
                    c->pristine = c->handed;
                    c->newest.clear();
                    timed.read_back = true;
                    return c->handed.data();
                }
                if (c->write_to_guest_va && c->published_seq == 0 && img->initialized.load(std::memory_order_acquire))
                    break; // registered eagerly at creation before any async readback published: sync once now
                return c->handed.data();
            }
    }
    timed.first = true;
    timed.reason = cpu_read_forget_reason_name(img->last_cpu_read_forget.load(std::memory_order_acquire));
    uint64_t need_q[kMaxQueues]{};
    bool was_initialized = false;
    sync_writer_frontier(need_q, was_initialized);
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.texture_map_waits;
    }
    auto c = std::make_shared<CpuRead>();
    c->image = img;
    c->va = va;
    c->bytes = bytes;
    c->handed.assign(bytes, 0);
    {
        const uint64_t th0 = track ? detile_mono_ns() : 0;
        // What the game's memory holds there now (the card never touched the image, or it holds fewer bytes).
        // Read-only copy: skip host_write_begin/end on coherent or non-mirrored rows (Row::Shared / CpuHeap /
        // NotGpu) where pages are always CPU-readable and bracketing only contends on GpuMemory::state_mu.
        if (needs_host_write_bracket(va)) {
            const uint64_t tok = gpu_memory_.host_write_begin(va, bytes);
            std::memcpy(c->handed.data(), reinterpret_cast<const void*>(va), bytes);
            gpu_memory_.host_write_end(tok, false);
        } else {
            std::memcpy(c->handed.data(), reinterpret_cast<const void*>(va), bytes);
        }
        if (track)
            timed.host_copy_ns += detile_mono_ns() - th0;
    }
    if (was_initialized) {
        const uint64_t tr0 = track ? detile_mono_ns() : 0;
        RetileReadback rb{};
        const bool rb_ok = run_now_readback(img, need_q, rb);
        if (!rb_ok)
            stop_loudly("ID3D12Resource::Map: GPU readback submission failed", 0);
        const uint64_t t_rt0 = track ? detile_mono_ns() : 0;
        if (track)
            timed.readback_ns += t_rt0 - tr0;
        finish_retile_into(rb, reinterpret_cast<uint64_t>(c->handed.data()), bytes);
        release_retile(rb);
        if (track)
            timed.retile_ns += detile_mono_ns() - t_rt0;
        timed.read_back = true;
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.retile_readbacks;
    }
    c->pristine = c->handed;
    const uint64_t tl0 = track ? detile_mono_ns() : 0;
    std::lock_guard<std::mutex> cl(cpu_read_.mutex);
    if (track)
        timed.lock_ns += detile_mono_ns() - tl0;
    if (img->cpu_read.exchange(
            true,
            std::memory_order_acq_rel)) { // another thread's first Map or eager direct-VA registration got here first
        timed.raced = true;
        for (auto& o : cpu_read_.entries)
            if (o->image == img && !o->dead) {
                if (o->host_heap_direct && o->va) {
                    if (o->published_seq == 0 && was_initialized && c->handed.size() >= o->bytes) {
                        std::memcpy(reinterpret_cast<void*>(o->va), c->handed.data(), o->bytes);
                        o->published_seq = std::max<uint64_t>(1, o->next_submit_seq);
                        img->direct_host_heap_published.store(true, std::memory_order_release);
                    }
                    return reinterpret_cast<void*>(o->va);
                }
                if (o->write_to_guest_va && o->published_seq == 0 && was_initialized) {
                    const size_t n = std::min(o->handed.size(), c->handed.size());
                    std::memcpy(o->handed.data(), c->handed.data(), n);
                    o->pristine = o->handed;
                    if (o->va && n >= o->bytes)
                        std::memcpy(reinterpret_cast<void*>(o->va), o->handed.data(), o->bytes);
                }
                return o->handed.data();
            }
    }
    img->retain();
    cpu_read_.entries.push_back(c);
    cpu_read_.count.fetch_add(1, std::memory_order_release);
    return c->handed.data();
}

void VkDeviceContext::refresh_direct_cpu_read_bounds_locked() noexcept {
    uint32_t direct_count = 0;
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    for (const auto& c : cpu_read_.entries) {
        if (c->dead || !c->write_to_guest_va || !c->va || !c->bytes)
            continue;
        ++direct_count;
        const uint64_t c_hi = memory::unmap_inclusive_end(c->va, c->bytes);
        if (c->va < lo)
            lo = c->va;
        if (c_hi > hi)
            hi = c_hi;
    }
    const uint64_t s = cpu_read_.direct_bounds.seq.load(std::memory_order_relaxed);
    cpu_read_.direct_bounds.seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    cpu_read_.direct_bounds.count.store(direct_count, std::memory_order_relaxed);
    cpu_read_.direct_bounds.va_lo.store(lo, std::memory_order_relaxed);
    cpu_read_.direct_bounds.va_hi.store(hi, std::memory_order_relaxed);
    // seq_cst publish completes the seqlock write and forms the WRITE half of the Dekker handshake
    // with GpuMemory::unmap_seq() (READ) and disarm_direct_cpu_reads_in_ranges/index (seq_cst READ).
    cpu_read_.direct_bounds.seq.store(s + 2u, std::memory_order_seq_cst);
}

bool VkDeviceContext::read_direct_cpu_read_bounds_lockfree(uint32_t& out_count, uint64_t& out_lo,
                                                           uint64_t& out_hi) const noexcept {
    const uint64_t s1 = cpu_read_.direct_bounds.seq.load(std::memory_order_seq_cst);
    if ((s1 & 1u) != 0u)
        return false;
    const uint32_t cnt = cpu_read_.direct_bounds.count.load(std::memory_order_relaxed);
    const uint64_t lo = cpu_read_.direct_bounds.va_lo.load(std::memory_order_relaxed);
    const uint64_t hi = cpu_read_.direct_bounds.va_hi.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (cpu_read_.direct_bounds.seq.load(std::memory_order_relaxed) != s1)
        return false;
    out_count = cnt;
    out_lo = lo;
    out_hi = hi;
    return true;
}

void VkDeviceContext::register_direct_cpu_read(Image* img, uint64_t va, uint64_t bytes) {
    if (!img || !va || !bytes)
        return;
    // Snapshot `unmap_seq` BEFORE locking or copying so any concurrent unmap that occurs while this call is in
    // flight has `range.seq > pre_seq` and can never be falsely spared.
    const uint64_t pre_seq = gpu_memory_.unmap_seq();
    const bool is_host_heap = gpu_memory_.host_heap_contains(reinterpret_cast<const void*>(va));
    const bool promote_on_map = is_host_heap && img->cpu_readback_staging;

    // Pre-allocate and populate the CpuRead object and shadow vectors (`handed` and `pristine`) OUTSIDE
    // `cpu_read_.mutex` so multi-MB guest-VA copies never stall `gfx_submit` unmaps (`disarm_direct_cpu_reads_*`)
    // or `ensure_mapped_storage()`. Using `assign` + vector copy also avoids redundant zero-initialization.
    // The Dekker `unmap_seq` handshake (`pre_seq` captured before allocation/copy,
    // `refresh_direct_cpu_read_bounds_locked` seq_cst publish before `post_seq` check) and concurrent-insert
    // deduplication remain intact under `cpu_read_.mutex`; any unused `fresh` is destroyed after releasing
    // `cpu_read_.mutex`.
    uint64_t pre_rb_seq = 0;
    auto alloc_fresh = [&]() -> std::shared_ptr<CpuRead> {
        auto c = std::make_shared<CpuRead>();
        c->image = img;
        c->va = va;
        c->bytes = bytes;
        c->write_to_guest_va = true;
        c->host_heap_direct = is_host_heap;
        c->staging_promote_on_map = promote_on_map;
        c->created_unmap_seq = pre_seq;
        if (!is_host_heap) {
            pre_rb_seq = cpu_read_.readback_publish_seq.load(std::memory_order_acquire);
            if ((pre_rb_seq & 1ull) == 0ull) {
                const auto* src = reinterpret_cast<const uint8_t*>(va);
                c->handed.assign(src, src + bytes);
                c->pristine = c->handed;
            }
        }
        return c;
    };

    std::shared_ptr<CpuRead> fresh;
    if (!img->cpu_read.load(std::memory_order_acquire))
        fresh = alloc_fresh();

    std::shared_ptr<CpuRead> target;
    uint64_t post_seq = pre_seq;
    while (true) {
        std::unique_lock<std::mutex> cl(cpu_read_.mutex);
        if (img->cpu_read.load(std::memory_order_acquire)) {
            for (auto& o : cpu_read_.entries)
                if (o->image == img && !o->dead) {
                    o->va = va;
                    o->bytes = bytes;
                    o->write_to_guest_va = true;
                    o->host_heap_direct = is_host_heap;
                    o->staging_promote_on_map = promote_on_map;
                    o->created_unmap_seq = pre_seq;
                    img->direct_host_heap_read.store(is_host_heap, std::memory_order_release);
                    // Dekker handshake: publish bounds (seq_cst) BEFORE re-checking `unmap_seq` (seq_cst).
                    refresh_direct_cpu_read_bounds_locked();
                    post_seq = gpu_memory_.unmap_seq();
                    target = o;
                    break;
                }
            if (target)
                break;
        }
        if (!fresh) {
            cl.unlock();
            fresh = alloc_fresh();
            continue;
        }
        if (!is_host_heap && ((pre_rb_seq & 1ull) != 0ull ||
                              cpu_read_.readback_publish_seq.load(std::memory_order_acquire) != pre_rb_seq)) {
            // A concurrent GPU readback published into guest VA while we copied off-lock (possible on aliased
            // `shared_placed` images): refresh `handed`/`pristine` cleanly under `cpu_read_.mutex`.
            const auto* src = reinterpret_cast<const uint8_t*>(va);
            fresh->handed.assign(src, src + bytes);
            fresh->pristine = fresh->handed;
        }
        target = fresh;
        img->direct_host_heap_published.store(false, std::memory_order_release);
        img->direct_host_heap_read.store(is_host_heap, std::memory_order_release);
        img->cpu_read.store(true, std::memory_order_release);
        img->retain();
        cpu_read_.entries.push_back(std::move(fresh));
        cpu_read_.count.fetch_add(1, std::memory_order_release);
        // Dekker handshake: publish bounds (seq_cst) BEFORE re-checking `unmap_seq` (seq_cst).
        refresh_direct_cpu_read_bounds_locked();
        post_seq = gpu_memory_.unmap_seq();
        break;
    }

    // Slow path: an unmap advanced `unmap_seq` between entry (`pre_seq`) and bounds publication (`post_seq`).
    // Any pending unmap not yet flushed will still disarm `target` because `created_unmap_seq == pre_seq < range.seq`.
    // If an unmap of `va` already flushed before our bounds became visible, `still_mapped` is false (checked off-lock
    // to preserve `cpu_read_.mutex` / `GpuMemory::state_mu` lock ordering), so disarm `target` here.
    if (__builtin_expect(post_seq != pre_seq, 0) && target) {
        const bool still_mapped = gpu_memory_.host_heap_contains(reinterpret_cast<const void*>(va)) ||
                                  gpu_memory_.is_backing_mapped(va, bytes);
        if (!still_mapped) {
            bool disarmed = false;
            {
                std::lock_guard<std::mutex> cl(cpu_read_.mutex);
                if (!target->dead && target->write_to_guest_va && target->va == va &&
                    target->created_unmap_seq == pre_seq) {
                    disarm_cpu_read_locked(*target);
                    refresh_direct_cpu_read_bounds_locked();
                    disarmed = true;
                }
            }
            if (disarmed)
                cpu_read_.cv.notify_all();
        }
    }
}

bool VkDeviceContext::begin_host_heap_direct_map(Image* img, uint64_t va, uint64_t bytes, bool cpu_reads) {
    if (!img || !va || !bytes)
        return false;
    auto cpu_owns_va = [](const Image* im) noexcept {
        return im->cpu_write_gen.load(std::memory_order_acquire) >
               im->cpu_upload_done_gen.load(std::memory_order_acquire);
    };
    std::shared_ptr<CpuRead> target;
    bool need_sync = false;
    uint64_t snap_cpu_write_gen = 0;
    {
        std::unique_lock<std::mutex> cl(cpu_read_.mutex);
        auto find_live = [&]() -> std::shared_ptr<CpuRead> {
            for (auto& c : cpu_read_.entries)
                if (c->image == img && !c->dead)
                    return c;
            return {};
        };
        while (true) {
            target = find_live();
            if (!target || !target->host_heap_direct || target->va != va)
                return false;
            if (!target->syncing)
                break;
            cpu_read_.cv.wait(cl);
        }
        if (target->active_maps > 0 || !cpu_reads) {
            // Either another Map already holds `va` (never overwrite the snapshot in place), or this is a write-only
            // Map with empty read range (still refcounted so its Unmap cannot steal another Map's reference, S6).
            // Lazily capture pristine HostHeap bytes when a write-only Map({0,0}) opens so an untouched Map({0,0}) ->
            // Unmap(nullptr) never discards a deferred GPU frame or triggers a spurious upload.
            if (!cpu_reads && target->direct_write_pristine.empty() && target->bytes) {
                const auto* p = reinterpret_cast<const uint8_t*>(va);
                target->direct_write_pristine.assign(p, p + target->bytes);
            }
            ++target->active_maps;
            return true;
        }
        if (cpu_owns_va(img)) {
            // Uncommitted CPU writes live in `va` waiting for fixup (`refresh_guest_image_locked`) to upload them:
            // never overwrite `va` with older GPU pixels (including under `--map-sync`).
            ++target->active_maps;
            return true;
        }
        if (!config_.diag.map_sync) {
            if (target->staging_promote_on_map) {
                // Staging companion normal mode: promote the newest completed snapshot (if any) under the lock and
                // return immediately. Never wait on an uncompleted/parked first copy, which could deadlock if the
                // caller signals the producer's sync cell only after Map returns (S8).
                if (target->newest_valid && !target->newest.empty()) {
                    std::memcpy(reinterpret_cast<void*>(va), target->newest.data(),
                                std::min(bytes, target->newest.size()));
                    target->newest_valid = false;
                }
                ++target->active_maps;
                return true;
            }
            if (img->direct_host_heap_published.load(std::memory_order_acquire) ||
                (!img->initialized.load(std::memory_order_acquire) &&
                 img->last_writer_ticket.load(std::memory_order_acquire) == 0)) {
                if (target->newest_valid && !target->newest.empty()) {
                    std::memcpy(reinterpret_cast<void*>(va), target->newest.data(),
                                std::min(bytes, target->newest.size()));
                    target->newest_valid = false;
                }
                ++target->active_maps;
                return true;
            }
        }
        // First active Map needing synchronous GPU catch-up (`--map-sync` or first non-staging direct-VA read):
        // mark `syncing = true` with `active_maps == 0` so overlapping Maps wait until the new snapshot lands in `va`.
        snap_cpu_write_gen = img->cpu_write_gen.load(std::memory_order_acquire);
        target->syncing = true;
        need_sync = true;
    }
    if (!need_sync)
        return true;

    // Synchronize strictly against this image's writer frontier (never triggering fallback_full on RT-only images).
    std::vector<uint32_t> storage_slots;
    {
        std::lock_guard<std::mutex> vl(img->views_mutex);
        for (const ImageView* v : img->views) {
            if (const uint32_t h = v->heap_storage.load(std::memory_order_acquire))
                storage_slots.push_back(h);
            for (uint32_t eh : v->extra_heap_storage)
                if (eh)
                    storage_slots.push_back(eh);
        }
    }
    if (!storage_slots.empty()) {
        std::sort(storage_slots.begin(), storage_slots.end());
        storage_slots.erase(std::unique(storage_slots.begin(), storage_slots.end()), storage_slots.end());
    }
    const bool can_be_uav_written = ((img->xg_desc.flags & 4u) != 0) || !storage_slots.empty();
    const uint64_t direct_img_seq = img->last_writer_ticket.load(std::memory_order_acquire);
    const uint64_t need_uav_seq =
        !storage_slots.empty() ? pending_writers_.uav_enqueued_seq.load(std::memory_order_acquire) : 0;
    const uint64_t unk_seq =
        can_be_uav_written ? pending_writers_.unknown_writer_enqueued_seq.load(std::memory_order_acquire) : 0;
    uint64_t need_seq = std::max(direct_img_seq, need_uav_seq);
    bool used_unknown = false;
    if (unk_seq > submit_q_.seq_processed.load(std::memory_order_acquire)) {
        need_seq = std::max(need_seq, unk_seq);
        used_unknown = true;
    }
    if (need_seq > submit_q_.seq_processed.load(std::memory_order_acquire))
        wait_submit_seq(need_seq);
    const PendingWriterTarget direct_target{img, direct_img_seq};
    (void)wait_pending_writers(&direct_target, 1, storage_slots, need_uav_seq, 0, unk_seq, used_unknown);
    if (img->writer_submit_active.load(std::memory_order_acquire) != 0)
        wait_image_active_writers(img);
    const bool was_initialized = img->initialized.load(std::memory_order_acquire);
    uint64_t need_q[kMaxQueues]{};
    for (uint32_t q = 0; q < vk_queue_count_; ++q) {
        uint64_t s = img->last_writer_q_serial[q].load(std::memory_order_acquire);
        for (uint32_t h : storage_slots)
            s = std::max(
                s, pending_writers_.uav_slot_writer_serial[h & kUavSlotHashMask][q].load(std::memory_order_acquire));
        if (can_be_uav_written) {
            const uint64_t unk_s = pending_writers_.unknown_writer_q_serial[q].load(std::memory_order_acquire);
            if (unk_s > q_completed_[q].load(std::memory_order_acquire))
                used_unknown = true;
            s = std::max(s, unk_s);
        }
        need_q[q] = s;
    }
    for (uint32_t q = 0; q < vk_queue_count_; ++q)
        if (need_q[q] > q_completed_[q].load(std::memory_order_acquire))
            wait_queue_serial(q, need_q[q]);
    if (used_unknown)
        submit_q_.texture_map_fallback_full.fetch_add(1, std::memory_order_relaxed);

    bool do_readback = was_initialized;
    if (!config_.diag.map_sync && img->direct_host_heap_published.load(std::memory_order_acquire))
        do_readback = false;

    std::vector<uint8_t> synced_bytes;
    bool did_readback = false;
    if (do_readback) {
        RetileReadback rb{};
        if (!run_now_readback(img, need_q, rb))
            stop_loudly("ID3D12Resource::Map: GPU readback submission failed", 0);
        synced_bytes.assign(bytes, 0);
        finish_retile_into(rb, reinterpret_cast<uint64_t>(synced_bytes.data()), bytes, nullptr,
                           /*host_write_bracket=*/false);
        release_retile(rb);
        did_readback = true;
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        target->syncing = false;
        if (!target->dead && target->host_heap_direct && target->va == va) {
            const uint64_t cur_gen = img->cpu_write_gen.load(std::memory_order_acquire);
            const bool cpu_owns = (cur_gen != snap_cpu_write_gen) || cpu_owns_va(img);
            if (!cpu_owns) {
                if (did_readback) {
                    std::memcpy(reinterpret_cast<void*>(va), synced_bytes.data(), bytes);
                    target->newest_valid = false;
                    if (target->published_seq == 0)
                        target->published_seq = std::max<uint64_t>(1, target->next_submit_seq);
                    img->direct_host_heap_published.store(true, std::memory_order_release);
                } else if (target->staging_promote_on_map && target->newest_valid && !target->newest.empty()) {
                    std::memcpy(reinterpret_cast<void*>(va), target->newest.data(),
                                std::min(bytes, target->newest.size()));
                    target->newest_valid = false;
                }
            }
            ++target->active_maps;
            ok = true;
        }
    }
    cpu_read_.cv.notify_all();
    if (did_readback) {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.retile_readbacks;
    }
    return ok;
}

void VkDeviceContext::end_host_heap_direct_map(Image* img, uint32_t count, bool check_cpu_writes, bool force_cpu_wrote,
                                               bool* out_cpu_wrote) {
    if (out_cpu_wrote)
        *out_cpu_wrote = false;
    if (!img || !count)
        return;
    std::lock_guard<std::mutex> cl(cpu_read_.mutex);
    for (auto& c : cpu_read_.entries)
        if (c->image == img) {
            bool cpu_wrote = force_cpu_wrote;
            if (!cpu_wrote && check_cpu_writes && c->va && c->bytes) {
                if (c->direct_write_pristine.size() == c->bytes)
                    cpu_wrote = (std::memcmp(reinterpret_cast<const void*>(c->va), c->direct_write_pristine.data(),
                                             c->bytes) != 0);
                else
                    cpu_wrote = true;
            }
            c->active_maps = (c->active_maps > count) ? (c->active_maps - count) : 0u;
            if (cpu_wrote) {
                // CPU wrote new bytes into `va` and is about to redetile to GPU: advance publication generation and
                // `published_seq` so no older in-flight async or synchronous GPU readback can overwrite `va` before
                // fixup (`refresh_guest_image_locked`) captures the CPU bytes, and discard any older deferred snapshot.
                c->image->cpu_write_gen.fetch_add(1, std::memory_order_acq_rel);
                c->published_seq = ++c->next_submit_seq;
                c->newest_valid = false;
                if (c->active_maps > 0 && c->direct_write_pristine.size() == c->bytes && c->va && c->bytes)
                    std::memcpy(c->direct_write_pristine.data(), reinterpret_cast<const void*>(c->va), c->bytes);
            } else if (c->active_maps == 0 && c->host_heap_direct && !c->staging_promote_on_map && c->newest_valid &&
                       !c->newest.empty() &&
                       c->image->cpu_write_gen.load(std::memory_order_acquire) ==
                           c->image->cpu_upload_done_gen.load(std::memory_order_acquire) &&
                       c->va && c->bytes) {
                // Promote a GPU readback that completed while direct-VA Maps were active once the last Map closes.
                std::memcpy(reinterpret_cast<void*>(c->va), c->newest.data(), std::min(c->bytes, c->newest.size()));
                c->newest_valid = false;
            }
            if (c->active_maps == 0)
                c->direct_write_pristine.clear();
            if (out_cpu_wrote)
                *out_cpu_wrote = cpu_wrote;
            break;
        }
}

void VkDeviceContext::disarm_direct_cpu_reads_in_ranges(const memory::GpuMemory::UnmapRange* ranges, size_t count) {
    if (!ranges || !count)
        return;
    uint32_t direct_count = 0;
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    if (read_direct_cpu_read_bounds_lockfree(direct_count, lo, hi)) {
        if (direct_count == 0u || lo > hi)
            return;
        bool may_overlap = false;
        for (size_t i = 0; i < count; ++i) {
            if (!ranges[i].bytes)
                continue;
            const uint64_t u_lo = ranges[i].va;
            const uint64_t u_hi = memory::unmap_inclusive_end(u_lo, ranges[i].bytes);
            if (u_lo <= hi && lo <= u_hi) {
                may_overlap = true;
                break;
            }
        }
        if (!may_overlap)
            return;
    }
    bool disarmed_any = false;
    {
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        if (cpu_read_.direct_bounds.count.load(std::memory_order_relaxed) == 0u)
            return;
        for (auto& c : cpu_read_.entries) {
            if (c->dead || !c->write_to_guest_va || !c->va || !c->bytes)
                continue;
            const uint64_t c_lo = c->va;
            const uint64_t c_hi = memory::unmap_inclusive_end(c_lo, c->bytes);
            for (size_t i = 0; i < count; ++i) {
                if (!ranges[i].bytes)
                    continue;
                if (ranges[i].seq != UINT64_MAX && c->created_unmap_seq >= ranges[i].seq)
                    continue;
                const uint64_t u_lo = ranges[i].va;
                const uint64_t u_hi = memory::unmap_inclusive_end(u_lo, ranges[i].bytes);
                if (c_lo <= u_hi && u_lo <= c_hi) {
                    disarm_cpu_read_locked(*c);
                    disarmed_any = true;
                    break;
                }
            }
        }
        if (disarmed_any)
            refresh_direct_cpu_read_bounds_locked();
    }
    if (disarmed_any)
        cpu_read_.cv.notify_all();
}

void VkDeviceContext::disarm_direct_cpu_reads_in_index(const memory::UnmapIntervalIndex& index) {
    if (index.empty())
        return;
    uint32_t direct_count = 0;
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    if (read_direct_cpu_read_bounds_lockfree(direct_count, lo, hi)) {
        if (direct_count == 0u || lo > hi)
            return;
        if (index.spans.back().hi < lo || index.spans.front().va > hi)
            return;
        if (index.spans.size() > 1u) {
            auto it = std::lower_bound(
                index.spans.begin(), index.spans.end(), lo,
                [](const memory::CoalescedUnmapSpan& sp, uint64_t key) noexcept { return sp.hi < key; });
            if (it == index.spans.end() || it->va > hi)
                return;
        }
    }
    bool disarmed_any = false;
    {
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        if (cpu_read_.direct_bounds.count.load(std::memory_order_relaxed) == 0u)
            return;
        for (auto& c : cpu_read_.entries) {
            if (c->dead || !c->write_to_guest_va || !c->va || !c->bytes)
                continue;
            if (index.evicts_range(c->va, c->bytes, c->created_unmap_seq)) {
                disarm_cpu_read_locked(*c);
                disarmed_any = true;
            }
        }
        if (disarmed_any)
            refresh_direct_cpu_read_bounds_locked();
    }
    if (disarmed_any)
        cpu_read_.cv.notify_all();
}

bool VkDeviceContext::unmap_card_written(Image* img, const D3D12Range* written) {
    if (!img || !img->cpu_read.load(std::memory_order_acquire))
        return false;
    if (written && written->end <= written->begin)
        return false;
    // Snapshot modified bytes and advance published_seq under cpu_read_.mutex, then release the lock before
    // host_write_begin (which may wait for GPU work — a detile reading these pages — to retire, and retirement takes
    // cpu_read_.mutex in pre-fence callbacks). Keeping CpuRead alive ensures future GPU writes still publish async
    // pre-fence readbacks instead of forcing synchronous full-GPU-drain Maps on every frame.
    uint64_t va = 0, bytes = 0;
    std::vector<uint8_t> handed;
    {
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        for (auto& c : cpu_read_.entries)
            if (c->image == img && !c->dead) {
                if (c->handed == c->pristine)
                    return false;
                va = c->va;
                bytes = c->bytes;
                handed.assign(c->handed.begin(), c->handed.begin() + static_cast<ptrdiff_t>(bytes));
                c->pristine = c->handed;
                c->newest.clear();
                c->newest_valid = false;
                c->published_seq = ++c->next_submit_seq;
                break;
            }
    }
    if (!bytes)
        return false;
    if (needs_host_write_bracket(va)) {
        const uint64_t tok = gpu_memory_.host_write_begin(va, bytes);
        std::memcpy(reinterpret_cast<void*>(va), handed.data(), bytes);
        gpu_memory_.host_write_end(tok, true);
    } else {
        std::memcpy(reinterpret_cast<void*>(va), handed.data(), bytes);
    }
    return true;
}

void VkDeviceContext::free_cpu_read_locked(CpuRead& c) {
    for (auto& slot : c.slots)
        if (slot->busy)
            return; // its last read-back in flight frees it
    for (auto& slot : c.slots)
        release_retile(slot->rb);
    c.slots.clear();
}

void VkDeviceContext::detach_dead_cpu_read_slots_locked(CpuRead& c, std::vector<std::unique_ptr<CpuRead::Slot>>& out) {
    for (auto& slot : c.slots)
        if (slot->busy)
            return; // its last read-back in flight frees it
    for (auto& slot : c.slots)
        out.push_back(std::move(slot));
    c.slots.clear();
}

void VkDeviceContext::forget_cpu_read(Image* img, Image::CpuReadForgetReason reason) {
    if (!img || !img->cpu_read.load(std::memory_order_acquire))
        return;
    std::vector<std::unique_ptr<CpuRead::Slot>> dead_slots;
    Image* to_release = nullptr;
    {
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        img->cpu_read.store(false, std::memory_order_release);
        img->direct_host_heap_read.store(false, std::memory_order_release);
        img->direct_host_heap_published.store(false, std::memory_order_release);
        for (size_t i = 0; i < cpu_read_.entries.size(); ++i)
            if (cpu_read_.entries[i]->image == img) {
                std::shared_ptr<CpuRead> c = cpu_read_.entries[i];
                const bool was_direct = !c->dead && c->write_to_guest_va && c->va && c->bytes;
                cpu_read_.entries.erase(cpu_read_.entries.begin() + static_cast<ptrdiff_t>(i));
                cpu_read_.count.fetch_sub(1, std::memory_order_release);
                img->last_cpu_read_forget.store(uint8_t(reason), std::memory_order_release);
                c->dead = true;
                if (was_direct)
                    refresh_direct_cpu_read_bounds_locked();
                detach_dead_cpu_read_slots_locked(*c, dead_slots);
                to_release = img;
                break;
            }
    }
    cpu_read_.cv.notify_all();
    for (auto& slot : dead_slots)
        release_retile(slot->rb);
    if (to_release)
        to_release->release();
}

} // namespace host::gfx
