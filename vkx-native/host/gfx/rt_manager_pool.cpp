#include "gfx/rt_manager.h"
#include "gfx/rt_manager_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "gfx/gfx_abi.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/unmap_ranges.h"
#include "mem/xmem.h"
#include "os/thread.h"

namespace host::gfx {

using namespace rt_detail;

bool RtManager::alloc_buf(VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_visible, bool prefer_device_local,
                          GpuBuf& out, const char* label) {
    out = {};
    const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 256);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz;
    bci.usage = usage;
    card_->share_between_queues(bci);
    if (const VkResult r = vkCreateBuffer(device_, &bci, nullptr, &out.buffer); r != VK_SUCCESS) {
        DIAG(gpu_vk_error, "operation=vkCreateBuffer type=%s bytes=%llu code=%d", label,
             static_cast<unsigned long long>(sz), int(r));
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    const auto& mem = card_->properties();
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags prefs[2] = {
        host_visible ? (prefer_device_local ? (hv | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                                            : (hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
                     : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        host_visible ? hv : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    uint32_t mt = UINT32_MAX;
    for (VkMemoryPropertyFlags want : prefs) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want) {
                mt = i;
                break;
            }
        }
        if (mt != UINT32_MAX)
            break;
    }
    if (mt == UINT32_MAX) {
        vkDestroyBuffer(device_, out.buffer, nullptr);
        out = {};
        return false;
    }
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
        mai.pNext = &afi;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    // A host-visible buffer that would take video memory into the share kept free for the driver goes straight to
    // system RAM (issue 31), as it would after the driver refused it.
    const uint32_t sys = host_visible ? rt_detail::rt_sysmem_fallback_type(mem, req.memoryTypeBits, mt) : UINT32_MAX;
    const bool keep_reserve = sys != UINT32_MAX && card_->crosses_driver_reserve(mt, req.size);
    VkResult alloc_r =
        keep_reserve ? VK_ERROR_OUT_OF_DEVICE_MEMORY : card_->allocate(memory::MemClass::Internal, mai, &out.memory);
    if (alloc_r != VK_SUCCESS && sys != UINT32_MAX) {
        // Out of video memory: a host-visible buffer still works from system RAM, as ArenaHeap spills do.
        out.memory = VK_NULL_HANDLE;
        mai.memoryTypeIndex = sys;
        const VkResult first_r = keep_reserve ? VK_SUCCESS : alloc_r;
        alloc_r = card_->allocate(memory::MemClass::SysMem, mai, &out.memory);
        DIAG(gfx_vram_fallback, "va=0x0 bytes=%llu reason=%s label=%s type=%u vk_result=%d ok=%d",
             static_cast<unsigned long long>(req.size), keep_reserve ? "rt_buf_driver_reserve" : "rt_buf_sysmem",
             label, sys, int(first_r), int(alloc_r == VK_SUCCESS));
    }
    if (alloc_r != VK_SUCCESS || vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
        if (out.memory)
            card_->free(out.memory);
        vkDestroyBuffer(device_, out.buffer, nullptr);
        out = {};
        return false;
    }
    if (host_visible) {
        void* p = nullptr;
        if (vkMapMemory(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
            card_->free(out.memory);
            vkDestroyBuffer(device_, out.buffer, nullptr);
            out = {};
            return false;
        }
        out.map = static_cast<uint8_t*>(p);
    }
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        dai.buffer = out.buffer;
        out.address = vkGetBufferDeviceAddress(device_, &dai);
    }
    out.size = sz;
    stats_.vk_allocs.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void RtManager::destroy_buf_now(GpuBuf& b) {
    if (!device_)
        return;
    const bool had_mem = (b.memory != VK_NULL_HANDLE);
    if (b.memory) {
        if (b.map)
            vkUnmapMemory(device_, b.memory);
        card_->free_async(b.memory, b.buffer);
    } else if (b.buffer) {
        vkDestroyBuffer(device_, b.buffer, nullptr);
    }
    if (had_mem)
        stats_.vk_frees.fetch_add(1, std::memory_order_relaxed);
    b = {};
}

void RtManager::start_prewarm_worker() {
    std::lock_guard plk(prewarm_mu_);
    if (prewarm_thread_.joinable())
        return;
    prewarm_stop_ = false;
    prewarm_active_ = false;
    prewarm_want_as_ = false;
    prewarm_want_dev_ = false;
    prewarm_want_host_ = false;
    prewarm_pid_ = os::process_id();
    prewarm_thread_ = std::thread([this] { prewarm_worker_loop(); });
}

void RtManager::stop_prewarm_worker() {
    std::thread t;
    {
        std::lock_guard plk(prewarm_mu_);
        prewarm_stop_ = true;
        prewarm_want_as_ = false;
        prewarm_want_dev_ = false;
        prewarm_want_host_ = false;
        if (prewarm_pid_ == os::process_id() && prewarm_thread_.joinable())
            t = std::move(prewarm_thread_);
        else if (prewarm_thread_.joinable())
            prewarm_thread_.detach();
    }
    prewarm_cv_.notify_all();
    if (t.joinable())
        t.join();
}

void RtManager::request_prewarm_async(bool want_as, bool want_dev, bool want_host) {
    std::lock_guard plk(prewarm_mu_);
    if (prewarm_stop_ || prewarm_pid_ != os::process_id() || !prewarm_thread_.joinable())
        return;
    bool notify = false;
    if (want_as && spare_as_bufs_.size() < kTargetSpareAsSlabs && !prewarm_want_as_) {
        prewarm_want_as_ = true;
        notify = true;
    }
    if (want_dev && spare_dev_transient_bufs_.size() < kTargetSpareDevTransientSlabs && !prewarm_want_dev_) {
        prewarm_want_dev_ = true;
        notify = true;
    }
    if (want_host && !spare_host_transient_buf_.has_value() && !prewarm_want_host_) {
        prewarm_want_host_ = true;
        notify = true;
    }
    if (notify)
        prewarm_cv_.notify_one();
}

void RtManager::prewarm_worker_loop() {
    for (;;) {
        bool do_as = false, do_dev = false, do_host = false;
        std::function<void()> hook;
        {
            std::unique_lock plk(prewarm_mu_);
            prewarm_cv_.wait(
                plk, [&] { return prewarm_stop_ || prewarm_want_as_ || prewarm_want_dev_ || prewarm_want_host_; });
            if (prewarm_stop_)
                return;
            do_as = prewarm_want_as_ && spare_as_bufs_.size() < kTargetSpareAsSlabs;
            prewarm_want_as_ = false;
            do_dev = prewarm_want_dev_ && spare_dev_transient_bufs_.size() < kTargetSpareDevTransientSlabs;
            prewarm_want_dev_ = false;
            do_host = prewarm_want_host_ && !spare_host_transient_buf_.has_value();
            prewarm_want_host_ = false;
            prewarm_active_ = do_as || do_dev || do_host;
            hook = prewarm_hook_for_test_;
        }
        auto install_or_drop = [&](std::optional<GpuBuf>& dst, GpuBuf& b) {
            bool keep = false;
            {
                std::lock_guard plk(prewarm_mu_);
                if (!prewarm_stop_ && !dst.has_value()) {
                    dst = b;
                    keep = true;
                }
            }
            if (!keep)
                destroy_buf_now(b);
        };
        auto check_stop = [&]() {
            std::lock_guard plk(prewarm_mu_);
            return prewarm_stop_;
        };
        auto need_more_as = [&]() {
            std::lock_guard plk(prewarm_mu_);
            return !prewarm_stop_ && spare_as_bufs_.size() < kTargetSpareAsSlabs;
        };
        if (do_as) {
            while (need_more_as()) {
                if (hook)
                    hook();
                if (!need_more_as())
                    break;
                GpuBuf b{};
                if (!alloc_buf(kAsSlabBytes, kAsSlabUsage, false, true, b, "RT AS storage slab (prewarm)"))
                    break;
                bool keep = false;
                {
                    std::lock_guard plk(prewarm_mu_);
                    if (!prewarm_stop_ && spare_as_bufs_.size() < kTargetSpareAsSlabs) {
                        spare_as_bufs_.push_back(b);
                        spare_as_count_.store(spare_as_bufs_.size(), std::memory_order_release);
                        keep = true;
                    }
                }
                if (!keep)
                    destroy_buf_now(b);
            }
        }
        auto need_more_dev = [&]() {
            std::lock_guard plk(prewarm_mu_);
            return !prewarm_stop_ && spare_dev_transient_bufs_.size() < kTargetSpareDevTransientSlabs;
        };
        if (do_dev) {
            while (need_more_dev()) {
                if (hook)
                    hook();
                if (!need_more_dev())
                    break;
                GpuBuf b{};
                if (!alloc_buf(kDevTransientSlabBytes, kDevTransientUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false,
                               false, b, "RT dev transient slab (prewarm)"))
                    break;
                bool keep = false;
                {
                    std::lock_guard plk(prewarm_mu_);
                    if (!prewarm_stop_ && spare_dev_transient_bufs_.size() < kTargetSpareDevTransientSlabs) {
                        spare_dev_transient_bufs_.push_back(b);
                        spare_dev_transient_count_.store(spare_dev_transient_bufs_.size(), std::memory_order_release);
                        keep = true;
                    }
                }
                if (!keep)
                    destroy_buf_now(b);
            }
        }
        if (do_host && !check_stop()) {
            if (hook)
                hook();
            if (!check_stop()) {
                GpuBuf b{};
                if (alloc_buf(kHostTransientSlabBytes, kHostTransientUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
                              false, b, "RT host transient slab (prewarm)"))
                    install_or_drop(spare_host_transient_buf_, b);
            }
        }
        {
            std::lock_guard plk(prewarm_mu_);
            prewarm_active_ = false;
        }
        prewarm_cv_.notify_all();
    }
}

void RtManager::wait_prewarm_idle_for_test() {
    std::unique_lock plk(prewarm_mu_);
    prewarm_cv_.wait(plk, [&] {
        return prewarm_stop_ || (!prewarm_active_ && !prewarm_want_as_ && !prewarm_want_dev_ && !prewarm_want_host_);
    });
}

void RtManager::set_prewarm_hook_for_test(std::function<void()> hook) {
    std::lock_guard plk(prewarm_mu_);
    prewarm_hook_for_test_ = std::move(hook);
}

bool RtManager::alloc_as_slice_locked(VkDeviceSize bytes, AsSlice& out) {
    out = {};
    const VkDeviceSize need = align_up(std::max<VkDeviceSize>(bytes, kAsSliceAlign), kAsSliceAlign);
    auto search_best = [&](size_t& best_slab, size_t& best_span) {
        best_slab = SIZE_MAX;
        best_span = SIZE_MAX;
        VkDeviceSize best_size = UINT64_MAX;
        for (size_t si = 0; si < as_slabs_.size(); ++si) {
            const auto& s = as_slabs_[si];
            if (s.oversized && s.used_bytes > 0)
                continue;
            for (size_t fi = 0; fi < s.free_spans.size(); ++fi) {
                const auto& sp = s.free_spans[fi];
                if (sp.size >= need && sp.size < best_size) {
                    best_slab = si;
                    best_span = fi;
                    best_size = sp.size;
                    if (sp.size == need)
                        break;
                }
            }
            if (best_size == need)
                break;
        }
    };
    size_t best_slab = SIZE_MAX;
    size_t best_span = SIZE_MAX;
    search_best(best_slab, best_span);
    if (best_slab == SIZE_MAX && !retired_.empty() && completed_) {
        const size_t before = retired_.size();
        const uint64_t tr0 = active_admit_timings_ ? now_rt_ns() : 0;
        reap_locked(completed_());
        if (active_admit_timings_)
            active_admit_timings_->reap_ns += now_rt_ns() - tr0;
        if (retired_.size() < before)
            search_best(best_slab, best_span);
    }
    if (best_slab == SIZE_MAX && !reusable_tlas_pool_.empty()) {
        for (auto& re : reusable_tlas_pool_) {
            if (re.handle)
                fn_destroy_as_(device_, re.handle, nullptr);
            free_as_slice_locked(re.storage);
        }
        reusable_tlas_pool_.clear();
        reusable_tlas_pool_bytes_ = 0;
        search_best(best_slab, best_span);
    }
    if (best_slab == SIZE_MAX) {
        const bool oversized = (need > kAsSlabBytes);
        const VkDeviceSize slab_sz = oversized ? align_up(need, 65536ull) : kAsSlabBytes;
        AsSlab slab{};
        slab.id = next_slab_id_++;
        slab.oversized = oversized;
        bool from_spare = false;
        if (!oversized) {
            std::lock_guard plk(prewarm_mu_);
            if (!spare_as_bufs_.empty()) {
                slab.buf = spare_as_bufs_.back();
                spare_as_bufs_.pop_back();
                spare_as_count_.store(spare_as_bufs_.size(), std::memory_order_release);
                from_spare = true;
            }
        }
        if (from_spare) {
            stat_add_locked(stats_.spare_slab_hits, 1);
            if (active_admit_timings_)
                ++active_admit_timings_->spare_hits;
        } else {
            const uint64_t t0 = active_admit_timings_ ? now_rt_ns() : 0;
            if (!alloc_buf(slab_sz, kAsSlabUsage, false, true, slab.buf, "RT AS storage slab")) {
                return false;
            }
            stat_add_locked(stats_.sync_slab_allocs, 1);
            if (active_admit_timings_) {
                active_admit_timings_->slab_alloc_ns += now_rt_ns() - t0;
                ++active_admit_timings_->sync_allocs;
            }
        }
        const VkDeviceSize added_bytes = slab.buf.size;
        slab.free_spans.push_back({0, added_bytes});
        best_slab = as_slabs_.size();
        best_span = 0;
        as_slabs_.push_back(std::move(slab));
        stat_add_locked(stats_.as_slabs_live, 1);
        stat_add_locked(stats_.as_slab_bytes, added_bytes);
    }
    auto& slab = as_slabs_[best_slab];
    const VkDeviceSize off = slab.free_spans[best_span].offset;
    if (slab.free_spans[best_span].size == need) {
        slab.free_spans.erase(slab.free_spans.begin() + ptrdiff_t(best_span));
    } else {
        slab.free_spans[best_span].offset += need;
        slab.free_spans[best_span].size -= need;
    }
    slab.used_bytes += need;
    stat_add_locked(stats_.as_slab_used_bytes, need);
    out = {slab.id, slab.buf.buffer, off, need, slab.buf.address + off};

    // Only the spare count can trigger an AS prewarm. It decreases under mutex_ when admission takes a spare.
    if (spare_as_count_.load(std::memory_order_acquire) < kTargetSpareAsSlabs)
        request_prewarm_async(true, false, false);
    return true;
}

void RtManager::free_as_slice_locked(AsSlice& slice) {
    if (!slice.slab_id || !slice.size) {
        slice = {};
        return;
    }
    bool found = false;
    for (size_t si = 0; si < as_slabs_.size(); ++si) {
        auto& slab = as_slabs_[si];
        if (slab.id != slice.slab_id)
            continue;
        found = true;
        if (slab.used_bytes < slice.size) {
            char msg[192];
            std::snprintf(msg, sizeof msg,
                          "RtManager: AS slab %llu used_bytes underflow (used=%llu < free_size=%llu at off=%llu)",
                          static_cast<unsigned long long>(slab.id), static_cast<unsigned long long>(slab.used_bytes),
                          static_cast<unsigned long long>(slice.size), static_cast<unsigned long long>(slice.offset));
            stop_loudly(msg, 0);
        }
        auto& spans = slab.free_spans;
        auto it = std::lower_bound(spans.begin(), spans.end(), slice.offset,
                                   [](const FreeSpan& a, VkDeviceSize off) { return a.offset < off; });
        it = spans.insert(it, {slice.offset, slice.size});
        // Coalesce with next span.
        if (it + 1 != spans.end() && it->offset + it->size == (it + 1)->offset) {
            it->size += (it + 1)->size;
            spans.erase(it + 1);
        }
        // Coalesce with previous span.
        if (it != spans.begin() && (it - 1)->offset + (it - 1)->size == it->offset) {
            (it - 1)->size += it->size;
            spans.erase(it);
        }
        slab.used_bytes -= slice.size;
        stat_sub_locked(stats_.as_slab_used_bytes, slice.size);
        if (slab.used_bytes == 0) {
            // S1: Keep up to one empty regular slab and one empty oversized slab warm (retaining the largest empty
            // slab of that kind) so recurring large ASes do not re-allocate every frame.
            const bool is_over = slab.oversized;
            size_t empty_same_kind = 0;
            size_t smallest_empty = SIZE_MAX;
            for (size_t i = 0; i < as_slabs_.size(); ++i) {
                if (as_slabs_[i].oversized == is_over && as_slabs_[i].used_bytes == 0) {
                    ++empty_same_kind;
                    if (smallest_empty == SIZE_MAX || as_slabs_[i].buf.size < as_slabs_[smallest_empty].buf.size)
                        smallest_empty = i;
                }
            }
            const size_t keep_empty = 1;
            if (empty_same_kind > keep_empty && smallest_empty != SIZE_MAX) {
                GpuBuf trim_buf = as_slabs_[smallest_empty].buf;
                const VkDeviceSize trimmed_bytes = trim_buf.size;
                as_slabs_.erase(as_slabs_.begin() + ptrdiff_t(smallest_empty));
                stat_sub_locked(stats_.as_slabs_live, 1);
                stat_sub_locked(stats_.as_slab_bytes, trimmed_bytes);
                bool recycled = false;
                if (!is_over && trim_buf.size == kAsSlabBytes) {
                    std::lock_guard plk(prewarm_mu_);
                    if (!prewarm_stop_ && spare_as_bufs_.size() < kTargetSpareAsSlabs) {
                        spare_as_bufs_.push_back(trim_buf);
                        spare_as_count_.store(spare_as_bufs_.size(), std::memory_order_release);
                        recycled = true;
                    }
                }
                if (!recycled)
                    destroy_buf_now(trim_buf);
            }
        }
        break;
    }
    if (!found) {
        char msg[160];
        std::snprintf(msg, sizeof msg, "RtManager: free_as_slice_locked unknown slab_id=%llu (off=%llu size=%llu)",
                      static_cast<unsigned long long>(slice.slab_id), static_cast<unsigned long long>(slice.offset),
                      static_cast<unsigned long long>(slice.size));
        stop_loudly(msg, 0);
    }
    slice = {};
}

bool RtManager::alloc_transient_locked(VkDeviceSize bytes, VkDeviceSize align, bool host_visible,
                                       std::vector<TouchedTransient>& touched, TransientSlice& out, const char* label) {
    out = {};
    auto& pool = host_visible ? host_transient_slabs_ : dev_transient_slabs_;
    const VkDeviceSize default_sz = host_visible ? kHostTransientSlabBytes : kDevTransientSlabBytes;
    const VkDeviceSize a = std::max<VkDeviceSize>(align, 16);
    const VkDeviceSize need = std::max<VkDeviceSize>(bytes, 16);

    auto aligned_off = [&](const TransientSlab& s) -> VkDeviceSize {
        const VkDeviceAddress addr = align_up(s.buf.address + s.cursor, a);
        return VkDeviceSize(addr - s.buf.address);
    };

    size_t chosen = SIZE_MAX;
    size_t idle_hit = SIZE_MAX;
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& s = pool[i];
        const VkDeviceSize off = aligned_off(s);
        if (off + need > s.buf.size)
            continue;
        if (s.in_flight > 0) {
            chosen = i;
            break;
        }
        if (idle_hit == SIZE_MAX || s.buf.size < pool[idle_hit].buf.size)
            idle_hit = i;
    }
    if (chosen == SIZE_MAX)
        chosen = idle_hit;
    if (chosen == SIZE_MAX) {
        const bool oversized = (need + a > default_sz);
        const VkDeviceSize cap = oversized ? align_up(need + a, 65536ull) : default_sz;
        const VkBufferUsageFlags usage = host_visible ? (kHostTransientUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                                                      : (kDevTransientUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        TransientSlab slab{};
        slab.id = next_slab_id_++;
        slab.oversized = oversized;
        bool from_spare = false;
        if (!oversized) {
            std::lock_guard plk(prewarm_mu_);
            if (host_visible) {
                if (spare_host_transient_buf_.has_value()) {
                    slab.buf = *spare_host_transient_buf_;
                    spare_host_transient_buf_.reset();
                    from_spare = true;
                }
            } else if (!spare_dev_transient_bufs_.empty()) {
                slab.buf = spare_dev_transient_bufs_.back();
                spare_dev_transient_bufs_.pop_back();
                spare_dev_transient_count_.store(spare_dev_transient_bufs_.size(), std::memory_order_release);
                from_spare = true;
            }
        }
        if (from_spare) {
            stat_add_locked(stats_.spare_slab_hits, 1);
            if (active_admit_timings_)
                ++active_admit_timings_->spare_hits;
        } else {
            const uint64_t t0 = active_admit_timings_ ? now_rt_ns() : 0;
            if (!alloc_buf(cap, usage, host_visible, /*prefer_device_local=*/false, slab.buf, label))
                return false;
            stat_add_locked(stats_.sync_slab_allocs, 1);
            if (active_admit_timings_) {
                active_admit_timings_->slab_alloc_ns += now_rt_ns() - t0;
                ++active_admit_timings_->sync_allocs;
            }
        }
        chosen = pool.size();
        const VkDeviceSize added_bytes = slab.buf.size;
        pool.push_back(slab);
        if (host_visible) {
            stat_add_locked(stats_.transient_host_slabs_live, 1);
            stat_add_locked(stats_.transient_host_slab_bytes, added_bytes);
        } else {
            stat_add_locked(stats_.transient_dev_slabs_live, 1);
            stat_add_locked(stats_.transient_dev_slab_bytes, added_bytes);
        }
    }

    auto& slab = pool[chosen];
    const VkDeviceSize off = aligned_off(slab);
    slab.cursor = off + need;

    bool already_touched = false;
    for (const auto& t : touched) {
        if (t.host_visible == host_visible && t.slab_id == slab.id) {
            already_touched = true;
            break;
        }
    }
    if (!already_touched) {
        slab.in_flight++;
        stat_add_locked(stats_.transient_leases, 1);
        touched.push_back({host_visible, slab.id});
    }
    out = {slab.id, slab.buf.buffer, off, slab.buf.address + off, slab.buf.map ? slab.buf.map + off : nullptr, need};

    // If no idle regular slab remains in this pool and current active headroom is under half a slab, pre-warm a spare.
    bool has_idle_regular = false;
    for (const auto& s : pool)
        if (!s.oversized && s.in_flight == 0) {
            has_idle_regular = true;
            break;
        }
    const bool dev_spares_low =
        !host_visible && spare_dev_transient_count_.load(std::memory_order_acquire) < kTargetSpareDevTransientSlabs;
    if (dev_spares_low || (!has_idle_regular && (slab.oversized || slab.buf.size - slab.cursor < default_sz / 2)))
        request_prewarm_async(false, !host_visible, host_visible);
    return true;
}

uint64_t RtManager::resolve_or_stage_build_input_locked(memory::GpuMemory& gm, uint64_t va, uint64_t bytes,
                                                        VkDeviceSize align, std::vector<TouchedTransient>& touched,
                                                        const char* label) {
    if (!va || !bytes || bytes > UINT64_MAX - va)
        return 0;
    // Fast path: already backed by a GPU-owned storage object (HostHeap, FrameArena, Slot 2, Arena, VRAM) — zero copy.
    if (const uint64_t direct = gm.try_device_address(va, bytes))
        return direct;
    // Slow path (design.md §8 P2): readable Row::CpuHeap build input (e.g., 48-byte transform3x4 in CPU heap) is
    // copied into a host-visible coherent transient slab retired with this build batch, avoiding any CpuHeap import.
    if (!is_readable_cpu_heap_span(gm, va, bytes))
        return 0;
    TransientSlice slice{};
    if (!alloc_transient_locked(bytes, std::max<VkDeviceSize>(align, 16), /*host_visible=*/true, touched, slice,
                                label) ||
        !slice.map) {
        return 0;
    }
    if (!host::mem::copy_readable_span(va, slice.map, static_cast<size_t>(bytes)))
        return 0;
    return slice.address;
}

void RtManager::release_transient_slabs_locked(const std::vector<TouchedTransient>& touched) {
    auto trim_pool = [&](std::vector<TransientSlab>& pool, VkDeviceSize max_idle, bool host_visible) {
        // S1: Idle oversized slabs fall under the same idle budget as regular ones, and the single largest idle slab
        // is always retained so large per-frame requests (e.g. >4 MiB TLAS instance buffer or BLAS scratch) do not
        // allocate and free every frame. Excess idle slabs are trimmed smallest-first.
        VkDeviceSize idle_bytes = 0;
        size_t largest_idle = SIZE_MAX;
        for (size_t i = 0; i < pool.size(); ++i) {
            auto& s = pool[i];
            if (s.in_flight == 0) {
                s.cursor = 0;
                idle_bytes += s.buf.size;
                if (largest_idle == SIZE_MAX || s.buf.size > pool[largest_idle].buf.size)
                    largest_idle = i;
            }
        }
        if (idle_bytes <= max_idle || largest_idle == SIZE_MAX)
            return;
        const uint64_t keep_id = pool[largest_idle].id;
        while (idle_bytes > max_idle) {
            size_t victim = SIZE_MAX;
            for (size_t i = 0; i < pool.size(); ++i) {
                const auto& s = pool[i];
                if (s.in_flight == 0 && s.id != keep_id) {
                    if (victim == SIZE_MAX || s.buf.size < pool[victim].buf.size)
                        victim = i;
                }
            }
            if (victim == SIZE_MAX)
                break;
            const VkDeviceSize victim_bytes = pool[victim].buf.size;
            idle_bytes -= victim_bytes;
            destroy_buf_now(pool[victim].buf);
            pool.erase(pool.begin() + ptrdiff_t(victim));
            if (host_visible) {
                stat_sub_locked(stats_.transient_host_slabs_live, 1);
                stat_sub_locked(stats_.transient_host_slab_bytes, victim_bytes);
            } else {
                stat_sub_locked(stats_.transient_dev_slabs_live, 1);
                stat_sub_locked(stats_.transient_dev_slab_bytes, victim_bytes);
            }
        }
    };
    bool touched_dev = false;
    bool touched_host = false;
    for (const auto& t : touched) {
        auto& pool = t.host_visible ? host_transient_slabs_ : dev_transient_slabs_;
        if (t.host_visible)
            touched_host = true;
        else
            touched_dev = true;
        for (auto& s : pool) {
            if (s.id == t.slab_id) {
                if (s.in_flight > 0) {
                    s.in_flight--;
                    stat_sub_locked(stats_.transient_leases, 1);
                }
                if (s.in_flight == 0)
                    s.cursor = 0;
                break;
            }
        }
    }
    if (touched_dev)
        trim_pool(dev_transient_slabs_, kDevTransientMaxIdleBytes, false);
    if (touched_host)
        trim_pool(host_transient_slabs_, kHostTransientMaxIdleBytes, true);
}

size_t RtManager::blas_pool_evictions_to_fit(const VkDeviceSize* pooled_sizes, size_t pooled_count,
                                             VkDeviceSize pooled_bytes, VkDeviceSize incoming, size_t max_entries,
                                             VkDeviceSize max_bytes) noexcept {
    size_t evict = 0;
    while (evict < pooled_count && (pooled_count - evict >= max_entries || pooled_bytes + incoming > max_bytes))
        pooled_bytes -= pooled_sizes[evict++];
    return evict;
}

RtManager::PoolCaps RtManager::pool_caps() const noexcept {
    std::lock_guard lk(mutex_);
    return {blas_pool_max_entries_, blas_pool_max_bytes_, tlas_pool_max_entries_, tlas_pool_max_bytes_,
            ib_cache_max_bytes_};
}

void RtManager::set_blas_pool_caps_for_test(size_t max_entries, VkDeviceSize max_bytes) {
    std::lock_guard lk(mutex_);
    blas_pool_max_entries_ = max_entries;
    blas_pool_max_bytes_ = max_bytes;
}

void RtManager::unpool_blas_locked(const ReusableBlasEntry& re) {
    reusable_blas_pool_bytes_ -= re.storage.size;
    stat_sub_locked(stats_.blas_pool_entries, 1);
    stat_sub_locked(stats_.blas_pool_bytes, re.storage.size);
}

void RtManager::push_reusable_blas_locked(const ReusableBlasEntry& re) {
    reusable_blas_pool_.push_back(re);
    const auto it = std::prev(reusable_blas_pool_.end());
    reusable_blas_by_size_[re.as_size].push_back(it);
    reusable_blas_pool_bytes_ += re.storage.size;
    stat_add_locked(stats_.blas_pool_entries, 1);
    stat_add_locked(stats_.blas_pool_bytes, re.storage.size);
}

void RtManager::pop_oldest_reusable_blas_locked() {
    if (reusable_blas_pool_.empty())
        return;
    const auto it = reusable_blas_pool_.begin();
    if (auto bit = reusable_blas_by_size_.find(it->as_size); bit != reusable_blas_by_size_.end()) {
        auto& vec = bit->second;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i] == it) {
                vec.erase(vec.begin() + ptrdiff_t(i));
                break;
            }
        }
        if (vec.empty())
            reusable_blas_by_size_.erase(bit);
    }
    ReusableBlasEntry old = *it;
    reusable_blas_pool_.erase(it);
    unpool_blas_locked(old);
    if (old.handle)
        fn_destroy_as_(device_, old.handle, nullptr);
    free_as_slice_locked(old.storage);
}

bool RtManager::pop_matching_reusable_blas_locked(VkDeviceSize want_size, uint64_t cached_done, uint64_t dest_va,
                                                  ReusableBlasEntry& out) {
    const auto bit = reusable_blas_by_size_.find(want_size);
    if (bit == reusable_blas_by_size_.end())
        return false;
    auto& vec = bit->second;
    // Newest match first: oldest entries sit at the front of the LRU list and are the next to be evicted.
    for (size_t i = vec.size(); i-- > 0;) {
        const auto it = vec[i];
        const ReusableBlasEntry& re = *it;
        if (re.storage.size < want_size || cached_done < re.last_use_ticket)
            continue;
        if (__builtin_expect(check_invariants_, 0)) {
            stats_.inv_checks_run.fetch_add(1, std::memory_order_relaxed);
            if (const char* conflict = active_handle_conflict_locked(re.handle, /*include_blases_and_snapshot=*/true)) {
                const std::string detail = std::string("blas_pool_reuse conflict=") + conflict;
                report_invariant_violation(InvKind::EvictedBlasInTlas, dest_va, detail.c_str());
                continue;
            }
        }
        out = re;
        vec.erase(vec.begin() + ptrdiff_t(i));
        if (vec.empty())
            reusable_blas_by_size_.erase(bit);
        unpool_blas_locked(out);
        reusable_blas_pool_.erase(it);
        return true;
    }
    return false;
}

void RtManager::destroy_retired_now_locked(RetiredResource& r) {
    if (!device_)
        return;
    if (r.pool_on_reap && r.is_tlas && !shutting_down_ && r.as && r.slice.slab_id && r.as_size > 0 &&
        tlas_pool_max_entries_ > 0 && r.slice.size <= tlas_pool_max_bytes_) {
        scratch_pool_sizes_.clear();
        for (const ReusableBlasEntry& e : reusable_tlas_pool_)
            scratch_pool_sizes_.push_back(e.storage.size);
        const size_t evict = blas_pool_evictions_to_fit(scratch_pool_sizes_.data(), scratch_pool_sizes_.size(),
                                                        reusable_tlas_pool_bytes_, r.slice.size, tlas_pool_max_entries_,
                                                        tlas_pool_max_bytes_);
        for (size_t i = 0; i < evict; ++i) {
            ReusableBlasEntry& old = reusable_tlas_pool_[i];
            reusable_tlas_pool_bytes_ -= old.storage.size;
            fn_destroy_as_(device_, old.handle, nullptr);
            free_as_slice_locked(old.storage);
        }
        reusable_tlas_pool_.erase(reusable_tlas_pool_.begin(), reusable_tlas_pool_.begin() + ptrdiff_t(evict));
        ReusableBlasEntry re{};
        re.handle = r.as;
        re.storage = r.slice;
        re.device_addr = r.device_addr;
        re.as_size = r.as_size;
        re.last_use_ticket = r.retire_serial;
        reusable_tlas_pool_bytes_ += r.slice.size;
        reusable_tlas_pool_.push_back(re);
        r = {};
        return;
    }
    if (r.pool_on_reap && !r.is_tlas && !shutting_down_ && r.as && r.slice.slab_id && r.as_size > 0 &&
        blas_pool_max_entries_ > 0 && r.slice.size <= blas_pool_max_bytes_) {
        // Least recently retired out first: the oldest entries were offered to every refit since and taken by none.
        size_t evict = 0;
        while (!reusable_blas_pool_.empty() && (reusable_blas_pool_.size() >= blas_pool_max_entries_ ||
                                                reusable_blas_pool_bytes_ + r.slice.size > blas_pool_max_bytes_)) {
            pop_oldest_reusable_blas_locked();
            ++evict;
        }
        if (evict)
            stat_add_locked(stats_.blas_pool_evictions, evict);
        ReusableBlasEntry re{};
        re.handle = r.as;
        re.storage = r.slice;
        re.device_addr = r.device_addr;
        re.as_size = r.as_size;
        re.last_use_ticket = r.retire_serial;
        push_reusable_blas_locked(re);
        r = {};
        return;
    }
    if (r.as)
        fn_destroy_as_(device_, r.as, nullptr);
    free_as_slice_locked(r.slice);
    r = {};
}

void RtManager::schedule_retire_locked(VkAccelerationStructureKHR as, AsSlice slice, uint64_t serial, bool pool_on_reap,
                                       VkDeviceAddress device_addr, VkDeviceSize as_size, bool is_tlas) {
    if (!as && !slice.slab_id)
        return;
    const uint64_t done = completed_ ? completed_() : 0;
    if (serial <= done) {
        RetiredResource r{serial, as, slice, pool_on_reap, device_addr, as_size, is_tlas};
        destroy_retired_now_locked(r);
        stat_add_locked(stats_.retired_destroyed, 1);
        return;
    }
    retired_.push_back({serial, as, slice, pool_on_reap, device_addr, as_size, is_tlas});
    const uint64_t cur_min = min_retired_serial_.load(std::memory_order_relaxed);
    if (serial < cur_min)
        min_retired_serial_.store(serial, std::memory_order_release);
    stat_set_locked(stats_.retired_pending, retired_.size());
}

std::shared_ptr<RtManager::NativeAsObj> RtManager::make_as_obj_locked() {
    auto* raw = new NativeAsObj();
    raw->obj_id = next_as_obj_id_++;
    return std::shared_ptr<NativeAsObj>(raw, [this](NativeAsObj* p) {
        if (!p)
            return;
        retire_as_obj_on_last_ref(p);
        delete p;
    });
}

void RtManager::retire_as_obj_on_last_ref(NativeAsObj* obj) {
    if (!obj)
        return;
    std::shared_ptr<const BlasSnapshot> pinned_snap = std::move(obj->pinned_snapshot);
    std::vector<std::shared_ptr<NativeAsObj>> pinned = std::move(obj->pinned_blases);
    if (obj->handle || obj->storage.slab_id) {
        std::lock_guard lk(mutex_);
        if (ready_ && !shutting_down_ && device_) {
            const uint64_t sub = submitted_ ? submitted_() : 0;
            const uint64_t serial = std::max(obj->last_use_ticket, sub);
            const bool can_pool_blas = obj->allow_update && !obj->is_tlas && obj->build_sig && obj->handle &&
                                       obj->storage.slab_id && obj->as_create_size > 0 &&
                                       obj->as_create_size <= obj->storage.size;
            const bool can_pool_tlas = obj->is_tlas && obj->handle && obj->storage.slab_id && obj->as_create_size > 0 &&
                                       obj->as_create_size <= obj->storage.size;
            const bool can_pool = can_pool_blas || can_pool_tlas;
            const VkAccelerationStructureKHR h = obj->handle;
            AsSlice sl = obj->storage;
            const VkDeviceAddress addr = obj->device_addr;
            const VkDeviceSize as_sz = can_pool ? obj->as_create_size : 0;
            const bool is_tlas = obj->is_tlas;
            obj->handle = VK_NULL_HANDLE;
            obj->storage = {};
            obj->as_create_size = 0;
            schedule_retire_locked(h, sl, serial, can_pool, addr, as_sz, is_tlas);
        }
    }
    pinned.clear();
    pinned_snap.reset();
}

template <typename OnEvict>
bool RtManager::evict_overlapping_as_locked(std::map<uint64_t, std::shared_ptr<NativeAsObj>>& map, uint64_t dest_va,
                                            uint64_t dest_size, std::vector<std::shared_ptr<NativeAsObj>>& displaced,
                                            OnEvict&& on_evict) {
    auto [first, last] = overlapping_va_range(map, dest_va, dest_size);
    if (first == last)
        return false;
    for (auto it = first; it != last; ++it) {
        if (it->first != dest_va)
            stat_add_locked(stats_.overlap_evictions, 1);
        if (it->second) {
            on_evict(*it->second);
            displaced.push_back(std::move(it->second));
        }
    }
    map.erase(first, last);
    return true;
}

void RtManager::prune_or_detach_blas_snapshot_locked(std::span<const uint64_t> evicted_vas, bool bulk_evict,
                                                     std::vector<std::shared_ptr<NativeAsObj>>& dropped_out,
                                                     std::shared_ptr<const BlasSnapshot>& dropped_snap_out) noexcept {
    if (!blas_snapshot_)
        return;
    if (blas_snapshot_.use_count() == 1) {
        auto* snap = const_cast<BlasSnapshot*>(blas_snapshot_.get());
        auto& objs = snap->objs;
        if (!objs.empty()) {
            if (!bulk_evict && !evicted_vas.empty()) {
                // `snap->objs` is sorted ascending by `guest_va` (built from `blas_flat_ptrs_`). Move evicted refs
                // into `dropped_out` so they release outside `mutex_` and retire immediately, while surviving
                // `shared_ptr`s shift by move (zero atomic refcount traffic).
                for (uint64_t va : evicted_vas) {
                    auto it = std::lower_bound(objs.begin(), objs.end(), va,
                                               [](const std::shared_ptr<NativeAsObj>& obj, uint64_t key) noexcept {
                                                   return obj && obj->guest_va < key;
                                               });
                    if (it != objs.end() && *it && (*it)->guest_va == va) {
                        dropped_out.push_back(std::move(*it));
                        objs.erase(it);
                    }
                }
            } else {
                size_t write = 0;
                for (size_t i = 0; i < objs.size(); ++i) {
                    auto& obj = objs[i];
                    if (!obj || obj->evicted_from_map) {
                        if (obj)
                            dropped_out.push_back(std::move(obj));
                    } else {
                        if (write != i)
                            objs[write] = std::move(obj);
                        ++write;
                    }
                }
                objs.resize(write);
            }
        }
        blas_snapshot_dirty_ = true;
        return;
    }
    // Shared with an in-flight GPU TLAS patch: detach without mutating `map_buf` (dropping the detached shared_ptr
    // outside `mutex_` only decrements the control-block refcount from >=2 to >=1, O(1)).
    dropped_snap_out = std::move(blas_snapshot_);
    blas_snapshot_dirty_ = false;
}

void RtManager::evict_overlapping_blases_locked(uint64_t dest_va, uint64_t dest_size,
                                                std::vector<std::shared_ptr<NativeAsObj>>& displaced) {
    std::array<uint64_t, 16> evicted_vas{};
    size_t evicted_n = 0;
    bool bulk_evict = false;
    if (evict_overlapping_as_locked(blases_, dest_va, dest_size, displaced, [&](NativeAsObj& obj) {
            obj.evicted_from_map = true;
            erase_blas_flat_va_locked(obj.guest_va);
            if (evicted_n < evicted_vas.size())
                evicted_vas[evicted_n++] = obj.guest_va;
            else
                bulk_evict = true;
            if (obj.guest_va != dest_va) {
                obj.overlap_evicted = true;
                if (__builtin_expect(check_invariants_, 0))
                    record_evicted_blas_va_locked(obj.guest_va, EvictReason::OverlapEvicted);
            }
        })) {
        std::shared_ptr<const BlasSnapshot> detached_snap;
        prune_or_detach_blas_snapshot_locked(std::span<const uint64_t>(evicted_vas.data(), evicted_n), bulk_evict,
                                             displaced, detached_snap);
        if (detached_snap)
            deferred_dropped_snaps_.push_back(std::move(detached_snap));
    }
    stat_set_locked(stats_.live_blases, blases_.size());
}

void RtManager::evict_overlapping_tlases_locked(uint64_t dest_va, uint64_t dest_size,
                                                std::vector<std::shared_ptr<NativeAsObj>>& displaced) {
    evict_overlapping_as_locked(tlases_, dest_va, dest_size, displaced, [&](NativeAsObj& obj) {
        obj.in_tlases_map = false;
        stat_sub_locked(stats_.tlas_pinned_blases, obj.pinned_blases.size());
    });
    stat_set_locked(stats_.live_tlases, tlases_.size());
}

void RtManager::on_va_range_freed(uint64_t lo, uint64_t hi) {
    if (lo >= hi)
        return;
    const std::pair<uint64_t, uint64_t> one{lo, hi};
    on_va_ranges_freed_batch(std::span<const std::pair<uint64_t, uint64_t>>(&one, 1));
}

void RtManager::on_va_ranges_freed_batch(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
    if (ranges.empty() || !may_have_tracked_vas_lockfree())
        return;
    constexpr size_t kStackCap = 64;
    memory::GpuMemory::UnmapRange stack_raw[kStackCap];
    std::vector<memory::GpuMemory::UnmapRange> heap_raw;
    memory::GpuMemory::UnmapRange* dst = stack_raw;
    if (ranges.size() > kStackCap) {
        heap_raw.resize(ranges.size());
        dst = heap_raw.data();
    }
    size_t n = 0;
    for (const auto& r : ranges) {
        if (r.first < r.second)
            dst[n++] = {r.first, r.second - r.first, UINT64_MAX};
    }
    if (!n)
        return;
    memory::UnmapIntervalIndex index;
    index.build(dst, n);
    on_va_ranges_freed_index(index);
}

void RtManager::on_va_ranges_freed_index(const memory::UnmapIntervalIndex& index) {
    if (index.empty() || !may_have_tracked_vas_lockfree())
        return;

    // Lock-free VA bounding-box fast-reject: skip mutex_ and std::map lookups during non-RT unmap bursts whenever
    // every span in `index` is provably disjoint from [min_va, max_va] (including the empty state min_va > max_va).
    if (va_bounds_disjoint_index_lockfree(index))
        return;

    // Drop removed shared_ptrs (and any invalidated BlasSnapshot) strictly outside `mutex_` so custom deleters and
    // O(N) snapshot refcount drops never run or contend under `mutex_`.
    std::vector<std::shared_ptr<NativeAsObj>> dropped;
    std::shared_ptr<const BlasSnapshot> dropped_snap;
    {
        std::lock_guard lk(mutex_);
        if (!ready_)
            return;
        const uint64_t serial = submitted_ ? submitted_() : 0;
        const uint64_t cur_min = va_bounds_.min_va.load(std::memory_order_relaxed);
        const uint64_t cur_max = va_bounds_.max_va.load(std::memory_order_relaxed);
        bool touched_va_bound = false;
        auto note_evicted_span = [&](uint64_t lo, uint64_t span) noexcept {
            const uint64_t len = span ? span : 1ull;
            const uint64_t hi = (lo <= UINT64_MAX - len) ? (lo + len - 1ull) : UINT64_MAX;
            if (lo <= cur_min || hi >= cur_max)
                touched_va_bound = true;
        };

        auto evict_as_map = [&](std::map<uint64_t, std::shared_ptr<NativeAsObj>>& map, auto&& on_evict) -> bool {
            if (map.empty())
                return false;
            auto entry_span_of = [](const auto& it) noexcept -> uint64_t {
                return (it->second && it->second->guest_size) ? it->second->guest_size : 1ull;
            };
            const uint64_t map_min = map.begin()->first;
            const auto last_it = std::prev(map.end());
            const uint64_t last_span = entry_span_of(last_it);
            const uint64_t map_max =
                (last_it->first <= UINT64_MAX - last_span) ? (last_it->first + last_span - 1ull) : UINT64_MAX;
            auto sp_it = std::lower_bound(
                index.spans.begin(), index.spans.end(), map_min,
                [](const memory::CoalescedUnmapSpan& sp, uint64_t key) noexcept { return sp.hi < key; });
            if (sp_it == index.spans.end() || sp_it->va > map_max)
                return false;
            bool changed = false;
            for (; sp_it != index.spans.end() && !map.empty(); ++sp_it) {
                if (sp_it->va > map_max)
                    break;
                auto it = map.lower_bound(sp_it->va);
                if (it != map.begin()) {
                    auto prev = std::prev(it);
                    if (va_ranges_overlap(prev->first, entry_span_of(prev), sp_it->va, sp_it->bytes))
                        it = prev;
                }
                while (it != map.end() && it->first <= sp_it->hi) {
                    const uint64_t entry_span = entry_span_of(it);
                    const uint64_t entry_seq = it->second ? it->second->created_unmap_seq : 0ull;
                    if (index.span_evicts(*sp_it, it->first, entry_span, entry_seq)) {
                        note_evicted_span(it->first, entry_span);
                        on_evict(it->second);
                        it = map.erase(it);
                        changed = true;
                    } else {
                        ++it;
                    }
                }
            }
            return changed;
        };

        std::array<uint64_t, 16> blas_evicted_vas{};
        size_t blas_evicted_count = 0;
        const bool blas_changed = evict_as_map(blases_, [&](std::shared_ptr<NativeAsObj>& obj) {
            if (obj) {
                if (blas_evicted_count < blas_evicted_vas.size()) {
                    blas_evicted_vas[blas_evicted_count] = obj->guest_va;
                    erase_blas_flat_va_locked(obj->guest_va);
                } else {
                    blas_flat_dirty_ = true;
                }
                ++blas_evicted_count;
                obj->evicted_from_map = true;
                if (__builtin_expect(check_invariants_, 0))
                    record_evicted_blas_va_locked(obj->guest_va, EvictReason::Unmapped);
                obj->last_use_ticket = std::max(obj->last_use_ticket, serial);
                dropped.push_back(std::move(obj));
            }
        });
        if (blas_changed && blas_snapshot_) {
            const bool bulk_evict = blas_evicted_count > blas_evicted_vas.size();
            prune_or_detach_blas_snapshot_locked(
                std::span<const uint64_t>(blas_evicted_vas.data(),
                                          std::min(blas_evicted_count, blas_evicted_vas.size())),
                bulk_evict, dropped, dropped_snap);
        }

        // Invalidate IB cache entries whose guest VA range overlaps any newer unmap in O(log |ib_cache_| + k_evicted)
        // using the VA-ordered index, updating [ib_va_min_, ib_va_max_] in O(1) via begin()/rbegin().
        if (!ib_cache_.empty()) {
            const uint64_t cur_ib_min = ib_cache_.min_va();
            const uint64_t cur_ib_max = ib_cache_.max_va();
            auto ib_sp = std::lower_bound(
                index.spans.begin(), index.spans.end(), cur_ib_min,
                [](const memory::CoalescedUnmapSpan& sp, uint64_t key) noexcept { return sp.hi < key; });
            if (ib_sp != index.spans.end() && ib_sp->va <= cur_ib_max) {
                bool ib_changed = false;
                auto& by_va = ib_cache_.by_va();
                for (; ib_sp != index.spans.end() && !by_va.empty(); ++ib_sp) {
                    const uint64_t live_max = ib_cache_.max_va();
                    if (ib_sp->va > live_max)
                        break;
                    const uint64_t max_span = ib_cache_.max_span();
                    const uint64_t back = max_span > 1ull ? (max_span - 1ull) : 0ull;
                    const uint64_t search_lo = (ib_sp->va > back) ? (ib_sp->va - back) : 0ull;
                    auto it = by_va.lower_bound(search_lo);
                    while (it != by_va.end() && it->first <= ib_sp->hi) {
                        if (it->second.end_va >= ib_sp->va &&
                            index.span_evicts(*ib_sp, it->first, it->second.span, it->second.created_unmap_seq)) {
                            note_evicted_span(it->first, it->second.span);
                            it = ib_cache_.erase_va_iter(it);
                            ib_changed = true;
                        } else {
                            ++it;
                        }
                    }
                }
                if (ib_changed) {
                    ib_va_min_ = ib_cache_.min_va();
                    ib_va_max_ = ib_cache_.max_va();
                }
            }
        }

        std::vector<std::shared_ptr<NativeAsObj>> removed_tlases;
        const bool tlas_changed = evict_as_map(tlases_, [&](std::shared_ptr<NativeAsObj>& obj) {
            if (obj) {
                obj->in_tlases_map = false;
                stat_sub_locked(stats_.tlas_pinned_blases, obj->pinned_blases.size());
                obj->last_use_ticket = std::max(obj->last_use_ticket, serial);
                removed_tlases.push_back(std::move(obj));
            }
        });
        // Clear the GPU slot for every evicted TLAS even if a newer SRV already advanced the slot's created_unmap_seq
        // so shaders can never read a destroyed/recycled VkAccelerationStructureKHR address.
        for (const auto& obj : removed_tlases) {
            if (!obj)
                continue;
            if (auto it = tlas_va_to_slot_.find(obj->guest_va); it != tlas_va_to_slot_.end()) {
                const uint32_t sidx = it->second;
                if (sidx < kRtTlasMaxSlots && tlas_slots_[sidx].native_as_addr != 0) {
                    tlas_slots_[sidx].native_as_addr = 0;
                    if (std::find(pending_tlas_slot_clears_.begin(), pending_tlas_slot_clears_.end(), sidx) ==
                        pending_tlas_slot_clears_.end()) {
                        pending_tlas_slot_clears_.push_back(sidx);
                    }
                }
            }
        }

        // Also evict persistent native-address TLAS slots overlapping any newer unmap (including SRV-only slots
        // created before a build) and queue GPU-ordered vkCmdUpdateBuffer clears to 0.
        bool slots_changed = false;
        if (!tlas_va_to_slot_.empty()) {
            auto slot_span_of = [&](const auto& it) noexcept -> uint64_t {
                const uint32_t s = it->second;
                return (s < kRtTlasMaxSlots && tlas_slots_[s].guest_size) ? tlas_slots_[s].guest_size : 1ull;
            };
            const uint64_t map_min = tlas_va_to_slot_.begin()->first;
            const auto last_it = std::prev(tlas_va_to_slot_.end());
            const uint64_t last_span = slot_span_of(last_it);
            const uint64_t map_max =
                (last_it->first <= UINT64_MAX - last_span) ? (last_it->first + last_span - 1ull) : UINT64_MAX;
            auto sp_it = std::lower_bound(
                index.spans.begin(), index.spans.end(), map_min,
                [](const memory::CoalescedUnmapSpan& sp, uint64_t key) noexcept { return sp.hi < key; });
            for (; sp_it != index.spans.end() && !tlas_va_to_slot_.empty(); ++sp_it) {
                if (sp_it->va > map_max)
                    break;
                auto it = tlas_va_to_slot_.lower_bound(sp_it->va);
                if (it != tlas_va_to_slot_.begin()) {
                    auto prev = std::prev(it);
                    if (va_ranges_overlap(prev->first, slot_span_of(prev), sp_it->va, sp_it->bytes))
                        it = prev;
                }
                while (it != tlas_va_to_slot_.end() && it->first <= sp_it->hi) {
                    const uint32_t slot_idx = it->second;
                    const uint64_t entry_span = slot_span_of(it);
                    const uint64_t entry_seq = slot_idx < kRtTlasMaxSlots ? tlas_slots_[slot_idx].created_unmap_seq : 0;
                    if (index.span_evicts(*sp_it, it->first, entry_span, entry_seq)) {
                        if (slot_idx < kRtTlasMaxSlots) {
                            auto& meta = tlas_slots_[slot_idx];
                            meta.allocated = false;
                            meta.pending_clear = true;
                            meta.native_as_addr = 0;
                            meta.guest_va = 0;
                            meta.guest_size = 0;
                            if (std::find(pending_tlas_slot_clears_.begin(), pending_tlas_slot_clears_.end(),
                                          slot_idx) == pending_tlas_slot_clears_.end()) {
                                pending_tlas_slot_clears_.push_back(slot_idx);
                            }
                        }
                        it = tlas_va_to_slot_.erase(it);
                        slots_changed = true;
                    } else {
                        ++it;
                    }
                }
            }
        }

        if (blas_changed)
            stat_set_locked(stats_.live_blases, blases_.size());
        if (tlas_changed)
            stat_set_locked(stats_.live_tlases, tlases_.size());
        if (slots_changed)
            stat_set_locked(stats_.tlas_slots_live, tlas_va_to_slot_.size());
        if (touched_va_bound)
            refresh_va_bounds_locked();
        if (tlas_changed || slots_changed) {
            // Route runtime unmap slot clears through GPU-ordered vkCmdUpdateBuffer on the admission worker (never
            // host memcpy while GPU readers on any queue may be active). Keep unmapped TLASes pinned until the GPU
            // clear completes.
            pending_tlas_table_publish_ = true;
            pending_tlas_table_publish_atomic_.store(true, std::memory_order_release);
            for (auto& t : removed_tlases)
                pending_unmap_tlas_pins_.push_back(std::move(t));
        }
    }
    dropped_snap.reset();
    dropped.clear();
}

void RtManager::reap_locked(uint64_t completed_serial) {
    if (!ready_ || retired_.empty())
        return;
    bool reaped_any = false;
    uint64_t next_min = UINT64_MAX;
    auto keep = retired_.begin();
    for (auto& r : retired_) {
        if (r.retire_serial <= completed_serial) {
            destroy_retired_now_locked(r);
            stat_add_locked(stats_.retired_destroyed, 1);
            reaped_any = true;
        } else {
            if (r.retire_serial < next_min)
                next_min = r.retire_serial;
            *keep++ = r;
        }
    }
    retired_.erase(keep, retired_.end());
    min_retired_serial_.store(next_min, std::memory_order_release);
    if (reaped_any)
        stat_set_locked(stats_.retired_pending, retired_.size());
}

void RtManager::reap(uint64_t completed_serial) {
    if (min_retired_serial_.load(std::memory_order_acquire) > completed_serial)
        return;
    std::lock_guard lk(mutex_);
    reap_locked(completed_serial);
}

} // namespace host::gfx
