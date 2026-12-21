// Shared HOST_CACHED staging slabs for detile snapshots, the op=2 staging ring, copy-back and video snapshots.

#include "gfx/memory/host_staging_pool.h"

#include "diag/diag.h"
#include "os/clock.h"
#include "os/thread_safety.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <vector>

namespace host::gfx::memory {

namespace {

constexpr VkMemoryPropertyFlags kCoherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kCached = kCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

bool device_local(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type) noexcept {
    return (mp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
           (mp.memoryHeaps[mp.memoryTypes[type].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);
}

// System RAM the CPU caches: on a discrete card never a DEVICE_LOCAL (BAR) type, which would spend video memory and
// make every CPU snapshot a write-combined bus write. Unified-memory devices have nothing else.
uint32_t find_staging_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits, bool unified) noexcept {
    auto search = [&](VkMemoryPropertyFlags want, bool allow_device_local) -> uint32_t {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want &&
                (allow_device_local || !device_local(mp, i)))
                return i;
        return UINT32_MAX;
    };
    for (const VkMemoryPropertyFlags want : {kCached, kCoherent}) {
        if (const uint32_t t = search(want, /*allow_device_local=*/false); t != UINT32_MAX)
            return t;
        if (unified)
            if (const uint32_t t = search(want, /*allow_device_local=*/true); t != UINT32_MAX)
                return t;
    }
    return UINT32_MAX;
}

// First page of a run of `count` free (1) bits in a 128-bit map, or UINT32_MAX.
uint32_t find_free_run(const uint64_t (&w)[2], uint32_t count) noexcept {
    if (count == 0 || count > kStagingSlabPages)
        return UINT32_MAX;
    uint32_t run = 0, start = 0;
    for (uint32_t i = 0; i < kStagingSlabPages;) {
        const uint32_t avail = 64u - i % 64u;
        const uint64_t word = w[i / 64u] >> (i % 64u);
        if (!(word & 1u)) {
            run = 0;
            i += word ? std::min<uint32_t>(uint32_t(std::countr_zero(word)), avail) : avail;
            continue;
        }
        if (run == 0)
            start = i;
        const uint32_t ones = std::min<uint32_t>(uint32_t(std::countr_one(word)), avail);
        run += ones;
        i += ones;
        if (run >= count)
            return start;
    }
    return UINT32_MAX;
}

void set_range(uint64_t (&bits)[2], uint32_t first, uint32_t count, bool free) noexcept {
    for (uint32_t w = 0; w < 2; ++w) {
        const uint32_t lo = std::max(first, w * 64), hi = std::min(first + count, (w + 1) * 64);
        if (lo >= hi)
            continue;
        const uint32_t n = hi - lo;
        const uint64_t mask = (n == 64 ? ~0ull : ((1ull << n) - 1)) << (lo - w * 64);
        bits[w] = free ? (bits[w] | mask) : (bits[w] & ~mask);
    }
}

uint64_t monotonic_ns() noexcept {
    return os::mono_ns();
}

} // namespace

struct HostStagingSlabPool::State {
    VkDevice device = VK_NULL_HANDLE;
    CardMemory* card = nullptr;
    VkPhysicalDeviceMemoryProperties mem_props{};
    bool unified = false;
    uint32_t max_slabs = 0;

    struct Slab {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        VkDeviceAddress bda = 0;
        uint64_t free_bits[2] = {0, 0};
        uint16_t free_count = 0;
        bool alive = false;
        bool leased = false;
        uint64_t empty_since_ns = 0; // set when wholly free
        bool wholly_free() const { return alive && !leased && free_bits[0] == ~0ull && free_bits[1] == ~0ull; }
    };

    // Rank 4 leaf.
    mutable host::os::CheckedMutex slab_mu;
    std::condition_variable grown_cv;
    Limits limits HOST_GUARDED_BY(slab_mu);
    std::vector<Slab> slabs HOST_GUARDED_BY(slab_mu);
    uint32_t alive_slabs HOST_GUARDED_BY(slab_mu) = 0;
    uint32_t growing HOST_GUARDED_BY(slab_mu) = 0;
    uint32_t mem_type HOST_GUARDED_BY(slab_mu) = UINT32_MAX;
    bool shut HOST_GUARDED_BY(slab_mu) = false;
    std::array<bool, kStagingClientCount> force_zero_max HOST_GUARDED_BY(slab_mu){};
    Usage use HOST_GUARDED_BY(slab_mu);
    std::atomic<bool> verify_invariants{false};
    std::atomic<bool> verify_stop_on_error{false};
    std::atomic<uint64_t>* verify_checks HOST_GUARDED_BY(slab_mu) = nullptr;
    std::atomic<uint64_t>* verify_violations HOST_GUARDED_BY(slab_mu) = nullptr;

    void report_accounting_violation(const char* detail, uint32_t slab_idx) const HOST_REQUIRES(slab_mu) {
        if (verify_violations)
            verify_violations->fetch_add(1, std::memory_order_relaxed);
        DIAG(mem_invariant_violation, "inv=staging_pool_accounting va=0x0 f=%u detail=%s", slab_idx, detail);
        if (verify_stop_on_error.load(std::memory_order_relaxed)) {
            char q[256];
            DIAG_STOP(gpu_stop, 4, "component=staging_pool text=%s", diag::quote(q, sizeof q, detail));
        }
    }
    bool any_bit_free(const uint64_t (&bits)[2], uint32_t first, uint32_t count) const noexcept {
        for (uint32_t w = 0; w < 2; ++w) {
            const uint32_t lo = std::max(first, w * 64), hi = std::min(first + count, (w + 1) * 64);
            if (lo >= hi)
                continue;
            const uint32_t n = hi - lo;
            const uint64_t mask = (n == 64 ? ~0ull : ((1ull << n) - 1)) << (lo - w * 64);
            if ((bits[w] & mask) != 0)
                return true;
        }
        return false;
    }

    static constexpr uint64_t kMaxOverflowBytes = 64ull << 20;

    uint64_t borrowed_by_others_locked(StagingClient c) const HOST_REQUIRES(slab_mu) {
        uint64_t held_for_others = 0;
        for (size_t i = 0; i < kStagingClientCount; ++i)
            if (i != size_t(c) && limits.reserve_bytes[i] > use.client_bytes[i])
                held_for_others += limits.reserve_bytes[i] - use.client_bytes[i];
        return held_for_others;
    }
    uint64_t max_client_bytes_locked(StagingClient c, bool beyond_cap) const HOST_REQUIRES(slab_mu) {
        if (force_zero_max[size_t(c)])
            return 0;
        const uint64_t client_max = limits.max_bytes[size_t(c)] ? limits.max_bytes[size_t(c)] : limits.cap_bytes;
        if (!beyond_cap)
            return client_max;
        const uint64_t overflow_headroom =
            std::min<uint64_t>(kMaxOverflowBytes, std::max<uint64_t>(kStagingSlabBytes, client_max));
        return client_max + overflow_headroom;
    }
    uint64_t max_pool_bytes_locked(bool beyond_cap) const HOST_REQUIRES(slab_mu) {
        return beyond_cap ? (limits.cap_bytes + kMaxOverflowBytes) : limits.cap_bytes;
    }
    uint32_t max_slabs_for_pages_locked(bool beyond_cap) const HOST_REQUIRES(slab_mu) {
        return beyond_cap ? static_cast<uint32_t>(max_pool_bytes_locked(true) / kStagingSlabBytes) : max_slabs;
    }
    // Whether `bytes` more for `c` keep every other client's unused reservation intact (or fit the bounded over-cap
    // ceiling for page allocations when `bounded_overflow` is true).
    bool admit_locked(StagingClient c, uint64_t bytes, bool beyond_cap, bool bounded_overflow = false) const
        HOST_REQUIRES(slab_mu) {
        if (beyond_cap && !bounded_overflow)
            return true;
        const uint64_t c_limit = max_client_bytes_locked(c, beyond_cap);
        if (use.client_bytes[size_t(c)] + bytes > c_limit)
            return false;
        if (beyond_cap)
            return use.live_bytes + bytes <= max_pool_bytes_locked(true);
        return use.live_bytes + bytes + borrowed_by_others_locked(c) <= limits.cap_bytes;
    }
    void charge_locked(StagingClient c, uint64_t bytes) HOST_REQUIRES(slab_mu) {
        use.live_bytes += bytes;
        use.peak_live_bytes = std::max(use.peak_live_bytes, use.live_bytes);
        use.client_bytes[size_t(c)] += bytes;
        use.client_peak_bytes[size_t(c)] = std::max(use.client_peak_bytes[size_t(c)], use.client_bytes[size_t(c)]);
    }
    void credit_locked(StagingClient c, uint64_t bytes) HOST_REQUIRES(slab_mu) {
        use.live_bytes -= std::min(use.live_bytes, bytes);
        use.client_bytes[size_t(c)] -= std::min(use.client_bytes[size_t(c)], bytes);
    }
    StagingRun run_locked(uint32_t si, uint32_t first, uint32_t count) const HOST_REQUIRES(slab_mu) {
        const Slab& s = slabs[si];
        const uint64_t off = uint64_t(first) * kStagingPageBytes;
        return {s.buffer, off, s.bda + off, s.map + off, si, first, count};
    }
    void note_maybe_empty_locked(Slab& s, uint64_t now) HOST_REQUIRES(slab_mu) {
        if (s.wholly_free() && !s.empty_since_ns)
            s.empty_since_ns = now ? now : 1;
    }

    bool create_slab(Slab& out) HOST_EXCLUDES(slab_mu) {
        out = {};
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = kStagingSlabBytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        card->share_between_queues(bi);
        if (vkCreateBuffer(device, &bi, nullptr, &out.buffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out.buffer, &req);
        const uint32_t type = find_staging_type(mem_props, req.memoryTypeBits, unified);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        void* map = nullptr;
        if (type == UINT32_MAX || card->allocate_optional(MemClass::Internal, ai, &out.memory) != VK_SUCCESS ||
            vkBindBufferMemory(device, out.buffer, out.memory, 0) != VK_SUCCESS ||
            vkMapMemory(device, out.memory, 0, kStagingSlabBytes, 0, &map) != VK_SUCCESS || !map) {
            destroy_slab(out);
            return false;
        }
        out.map = static_cast<uint8_t*>(map);
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out.buffer};
        out.bda = vkGetBufferDeviceAddress(device, &da);
        if (!out.bda) {
            destroy_slab(out);
            return false;
        }
        out.free_bits[0] = out.free_bits[1] = ~0ull;
        out.free_count = static_cast<uint16_t>(kStagingSlabPages);
        out.alive = true;
        host::os::CheckedLockGuard lk(slab_mu);
        mem_type = type;
        return true;
    }
    void destroy_slab(Slab& s) HOST_EXCLUDES(slab_mu) {
        if (s.map)
            vkUnmapMemory(device, s.memory);
        if (s.buffer)
            vkDestroyBuffer(device, s.buffer, nullptr);
        if (s.memory)
            card->free(s.memory);
        s = {};
    }

    // Publishes a new slab (grown off-lock) into a free slot. Returns its index.
    uint32_t publish_locked(const Slab& fresh) HOST_REQUIRES(slab_mu) {
        uint32_t si = 0;
        while (si < slabs.size() && slabs[si].alive)
            ++si;
        if (si == slabs.size())
            slabs.push_back(fresh);
        else
            slabs[si] = fresh;
        ++alive_slabs;
        ++use.slabs_created;
        use.slab_bytes += kStagingSlabBytes;
        use.peak_slab_bytes = std::max(use.peak_slab_bytes, use.slab_bytes);
        return si;
    }

    // Begins/finishes growing one slab off slab_mu (`slab_cap` == 0 means unbounded for mandatory upload leases).
    bool begin_grow_locked(uint32_t slab_cap) HOST_REQUIRES(slab_mu) {
        if (shut || (slab_cap && alive_slabs + growing >= slab_cap))
            return false;
        ++growing;
        return true;
    }
    bool finish_grow_locked(bool ok, const Slab& fresh, uint32_t& out_si, bool& need_destroy) HOST_REQUIRES(slab_mu) {
        if (!ok) {
            --growing;
            grown_cv.notify_all();
            return false;
        }
        if (shut) {
            // Keep `growing` nonzero until the caller destroys `fresh` off-lock and calls
            // `finish_grow_destroy_locked()` so `shutdown()` / destructor never frees `State` mid-destroy.
            need_destroy = true;
            return false;
        }
        out_si = publish_locked(fresh);
        --growing;
        grown_cv.notify_all();
        return true;
    }
    void finish_grow_destroy_locked() HOST_REQUIRES(slab_mu) {
        --growing;
        grown_cv.notify_all();
    }
};

uint64_t HostStagingSlabPool::default_cap_bytes(uint64_t host_ram_bytes) noexcept {
    const uint64_t cap = std::clamp<uint64_t>(host_ram_bytes / 32, 256ull << 20, 1024ull << 20);
    return cap / kStagingSlabBytes * kStagingSlabBytes;
}

HostStagingSlabPool::Limits HostStagingSlabPool::default_limits(uint64_t cap_bytes) noexcept {
    Limits l;
    l.cap_bytes = std::max<uint64_t>(kStagingSlabBytes, cap_bytes / kStagingSlabBytes * kStagingSlabBytes);
    // Keep up to 256 MiB (25% of cap, min 64 MiB) persistently warm so steady-state Upload + Detile + Op2 bursts
    // never thrash vkAllocateMemory / vkFreeMemory and kernel minor page faults on the submit thread.
    const uint64_t quarter_cap = (l.cap_bytes / 4 / kStagingSlabBytes) * kStagingSlabBytes;
    l.warm_bytes =
        std::max(std::min<uint64_t>(64ull << 20, l.cap_bytes), std::min<uint64_t>(256ull << 20, quarter_cap));
    // Guaranteed per-client floors leave an unreserved shared remainder. Detile never falls back to 32 MiB
    // StagingChunks, so it gets a 64 MiB reserve and 256 MiB max (capped at cap/4 and cap/2).
    l.reserve_bytes[size_t(StagingClient::Upload)] =
        std::min(l.cap_bytes / 2, std::max<uint64_t>(l.cap_bytes / 8, 128ull << 20));
    const uint64_t detile_reserve =
        std::max<uint64_t>(kStagingSlabBytes, std::min<uint64_t>(64ull << 20, quarter_cap ? quarter_cap : l.cap_bytes));
    const uint64_t half_cap = (l.cap_bytes / 2 / kStagingSlabBytes) * kStagingSlabBytes;
    const uint64_t detile_max =
        std::max(detile_reserve, std::min<uint64_t>(256ull << 20, half_cap ? half_cap : l.cap_bytes));
    l.reserve_bytes[size_t(StagingClient::Detile)] = std::min(l.cap_bytes / 4, detile_reserve);
    l.max_bytes[size_t(StagingClient::Detile)] = detile_max;
    const uint64_t taken =
        l.reserve_bytes[size_t(StagingClient::Upload)] + l.reserve_bytes[size_t(StagingClient::Detile)];
    const uint64_t rem = l.cap_bytes > taken ? l.cap_bytes - taken : 0;
    const uint64_t streamed_tex_floor = std::min(rem / 2, std::max<uint64_t>(l.cap_bytes / 8, 128ull << 20));
    l.reserve_bytes[size_t(StagingClient::StreamedTexture)] =
        (streamed_tex_floor / kStagingSlabBytes) * kStagingSlabBytes;
    // CopyBack borrows strictly from the unreserved shared pool (0 fixed reservation, 0 hard ceiling; callers use
    // beyond_cap=false and fall back to direct_imports when full) so it never shrinks Upload/Detile/Op2 reservations.
    l.reserve_bytes[size_t(StagingClient::CopyBack)] = 0;
    l.max_bytes[size_t(StagingClient::CopyBack)] = 0;
    // Publish-time video snapshots get an isolated 64 MiB ceiling (bounded to cap/4, >= 1 slab) and 0 reserve so held
    // Bink frames never starve normal Detile, Upload, or Op2 clients.
    l.reserve_bytes[size_t(StagingClient::VideoSnapshot)] = 0;
    l.max_bytes[size_t(StagingClient::VideoSnapshot)] =
        std::min<uint64_t>(64ull << 20, std::max<uint64_t>(kStagingSlabBytes, l.cap_bytes / 4));
    return l;
}

HostStagingSlabPool::HostStagingSlabPool(VkDevice device, CardMemory& card,
                                         const VkPhysicalDeviceMemoryProperties& mem_props, bool unified_memory,
                                         const Limits& limits)
    : s_(std::make_unique<State>()) {
    s_->device = device;
    s_->card = &card;
    s_->mem_props = mem_props;
    s_->unified = unified_memory;
    const uint64_t cap =
        std::max<uint64_t>(kStagingSlabBytes, limits.cap_bytes / kStagingSlabBytes * kStagingSlabBytes);
    s_->max_slabs = static_cast<uint32_t>(cap / kStagingSlabBytes);
    host::os::CheckedLockGuard lk(s_->slab_mu);
    s_->limits = limits;
    s_->limits.cap_bytes = cap;
    s_->use.cap_bytes = cap;
}

HostStagingSlabPool::~HostStagingSlabPool() {
    std::vector<State::Slab> all;
    {
        host::os::CheckedUniqueLock lk(s_->slab_mu);
        s_->shut = true;
        lk.wait(s_->grown_cv, [&]() HOST_REQUIRES(s_->slab_mu) { return s_->growing == 0; });
        all.swap(s_->slabs);
    }
    for (State::Slab& s : all)
        if (s.alive)
            s_->destroy_slab(s);
}

StagingRun HostStagingSlabPool::alloc_pages(StagingClient client, uint32_t page_count, bool beyond_cap) {
    State& st = *s_;
    if (page_count == 0 || page_count > kStagingSlabPages)
        return {};
    const uint64_t bytes = uint64_t(page_count) * kStagingPageBytes;
    host::os::CheckedUniqueLock lk(st.slab_mu);
    for (;;) {
        if (st.shut)
            return {};
        if (!st.admit_locked(client, bytes, beyond_cap, /*bounded_overflow=*/true)) {
            ++st.use.denials;
            return {};
        }
        // Best fit among partly used slabs first, so wholly free slabs stay whole for leases and trimming.
        uint32_t best = UINT32_MAX, best_first = 0, best_free = UINT32_MAX;
        for (uint32_t si = 0; si < st.slabs.size(); ++si) {
            const State::Slab& s = st.slabs[si];
            if (!s.alive || s.leased || s.free_count < page_count || s.free_count >= best_free)
                continue;
            const uint32_t first = find_free_run(s.free_bits, page_count);
            if (first == UINT32_MAX)
                continue;
            best = si;
            best_first = first;
            best_free = s.free_count;
            if (best_free == page_count)
                break;
        }
        if (best != UINT32_MAX) {
            State::Slab& s = st.slabs[best];
            set_range(s.free_bits, best_first, page_count, false);
            s.free_count -= static_cast<uint16_t>(page_count);
            s.empty_since_ns = 0;
            st.charge_locked(client, bytes);
            return st.run_locked(best, best_first, page_count);
        }
        if (st.growing) { // another thread is adding a slab: use it rather than growing past need
            lk.wait(st.grown_cv);
            continue;
        }
        if (!st.begin_grow_locked(st.max_slabs_for_pages_locked(beyond_cap))) {
            ++st.use.denials;
            return {};
        }
        lk.unlock();
        State::Slab fresh;
        const bool ok = st.create_slab(fresh);
        lk.lock();
        uint32_t si = 0;
        bool need_destroy = false;
        const bool published = st.finish_grow_locked(ok, fresh, si, need_destroy);
        if (need_destroy) {
            lk.unlock();
            st.destroy_slab(fresh);
            lk.lock();
            st.finish_grow_destroy_locked();
        }
        if (!published) {
            ++st.use.denials;
            return {};
        }
        // Loop: the fresh slab is found (or a racing thread took it and we grow again).
    }
}

size_t HostStagingSlabPool::alloc_scattered_pages(StagingClient client, size_t count, std::vector<StagingRun>& out,
                                                  bool beyond_cap) {
    State& st = *s_;
    if (count == 0)
        return 0;
    out.reserve(out.size() + count);
    size_t got = 0;
    host::os::CheckedUniqueLock lk(st.slab_mu);
    while (got < count) {
        if (st.shut)
            break;
        const uint64_t c_limit = st.max_client_bytes_locked(client, beyond_cap);
        const uint64_t c_live = st.use.client_bytes[size_t(client)];
        const uint64_t c_avail = c_limit > c_live ? c_limit - c_live : 0;
        const uint64_t p_limit = st.max_pool_bytes_locked(beyond_cap);
        const uint64_t p_used =
            beyond_cap ? st.use.live_bytes : (st.use.live_bytes + st.borrowed_by_others_locked(client));
        const uint64_t p_avail = p_limit > p_used ? p_limit - p_used : 0;
        const size_t admissible = static_cast<size_t>(std::min(c_avail, p_avail) / kStagingPageBytes);
        if (admissible == 0) {
            ++st.use.denials;
            break;
        }
        size_t want_now = std::min(count - got, admissible);
        size_t grabbed = 0;
        // Pass 0: partly used slabs first so wholly free slabs remain whole for Upload leases and idle trim.
        // Pass 1: wholly free slabs.
        for (int pass = 0; pass < 2 && want_now > 0; ++pass) {
            for (uint32_t si = 0; si < st.slabs.size() && want_now > 0; ++si) {
                State::Slab& s = st.slabs[si];
                if (!s.alive || s.leased || s.free_count == 0)
                    continue;
                const bool whole = s.wholly_free();
                if ((pass == 0) == whole)
                    continue;
                uint16_t slab_grabbed = 0;
                for (uint32_t w = 0; w < 2 && want_now > 0; ++w) {
                    while (s.free_bits[w] && want_now > 0) {
                        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(s.free_bits[w]));
                        s.free_bits[w] &= ~(1ull << bit);
                        out.push_back(st.run_locked(si, w * 64u + bit, 1));
                        ++grabbed;
                        ++slab_grabbed;
                        --want_now;
                    }
                }
                if (slab_grabbed) {
                    s.free_count -= slab_grabbed;
                    s.empty_since_ns = 0;
                }
            }
        }
        if (grabbed > 0) {
            st.charge_locked(client, uint64_t(grabbed) * kStagingPageBytes);
            got += grabbed;
            continue;
        }
        if (st.growing) {
            lk.wait(st.grown_cv);
            continue;
        }
        if (!st.begin_grow_locked(st.max_slabs_for_pages_locked(beyond_cap))) {
            ++st.use.denials;
            break;
        }
        lk.unlock();
        State::Slab fresh;
        const bool ok = st.create_slab(fresh);
        lk.lock();
        uint32_t si = 0;
        bool need_destroy = false;
        const bool published = st.finish_grow_locked(ok, fresh, si, need_destroy);
        if (need_destroy) {
            lk.unlock();
            st.destroy_slab(fresh);
            lk.lock();
            st.finish_grow_destroy_locked();
        }
        if (!published) {
            ++st.use.denials;
            break;
        }
    }
    return got;
}

void HostStagingSlabPool::free_page(StagingClient client, uint32_t slab, uint32_t page) {
    State& st = *s_;
    host::os::CheckedLockGuard lk(st.slab_mu);
    if (slab >= st.slabs.size() || page >= kStagingSlabPages || !st.slabs[slab].alive) {
        if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
            if (st.verify_checks)
                st.verify_checks->fetch_add(1, std::memory_order_relaxed);
            st.report_accounting_violation("free_page_invalid_or_dead_slab", slab);
        }
        return;
    }
    State::Slab& s = st.slabs[slab];
    if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
        if (st.verify_checks)
            st.verify_checks->fetch_add(1, std::memory_order_relaxed);
        if (s.leased || st.any_bit_free(s.free_bits, page, 1)) {
            char det[96];
            std::snprintf(det, sizeof det, "free_page_double_free_or_leased page=%u leased=%d", page, int(s.leased));
            st.report_accounting_violation(det, slab);
            return;
        }
    }
    set_range(s.free_bits, page, 1, true);
    ++s.free_count;
    st.credit_locked(client, kStagingPageBytes);
    if (s.wholly_free())
        st.note_maybe_empty_locked(s, monotonic_ns());
}

void HostStagingSlabPool::free_pages_batch(StagingClient client,
                                           std::span<const std::pair<uint32_t, uint32_t>> slab_pages) {
    if (slab_pages.empty())
        return;
    State& st = *s_;
    host::os::CheckedLockGuard lk(st.slab_mu);
    const bool verify = __builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0);
    uint64_t freed_pages = 0;
    uint64_t now = 0;
    for (const auto& [slab, page] : slab_pages) {
        if (slab >= st.slabs.size() || page >= kStagingSlabPages || !st.slabs[slab].alive) {
            if (verify) {
                if (st.verify_checks)
                    st.verify_checks->fetch_add(1, std::memory_order_relaxed);
                st.report_accounting_violation("free_pages_batch_invalid_or_dead_slab", slab);
            }
            continue;
        }
        State::Slab& s = st.slabs[slab];
        if (verify) {
            if (st.verify_checks)
                st.verify_checks->fetch_add(1, std::memory_order_relaxed);
            if (s.leased || st.any_bit_free(s.free_bits, page, 1)) {
                char det[96];
                std::snprintf(det, sizeof det, "free_pages_batch_double_free_or_leased page=%u leased=%d", page,
                              int(s.leased));
                st.report_accounting_violation(det, slab);
                continue;
            }
        }
        set_range(s.free_bits, page, 1, true);
        ++s.free_count;
        ++freed_pages;
        if (s.wholly_free() && !s.empty_since_ns) {
            if (!now)
                now = monotonic_ns();
            st.note_maybe_empty_locked(s, now);
        }
    }
    if (freed_pages)
        st.credit_locked(client, freed_pages * kStagingPageBytes);
}

void HostStagingSlabPool::free_run(StagingClient client, const StagingRun& run) {
    if (!run)
        return;
    State& st = *s_;
    host::os::CheckedLockGuard lk(st.slab_mu);
    if (run.slab >= st.slabs.size() || !st.slabs[run.slab].alive) {
        if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
            if (st.verify_checks)
                st.verify_checks->fetch_add(1, std::memory_order_relaxed);
            st.report_accounting_violation("free_run_invalid_or_dead_slab", run.slab);
        }
        return;
    }
    State::Slab& s = st.slabs[run.slab];
    if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
        if (st.verify_checks)
            st.verify_checks->fetch_add(1, std::memory_order_relaxed);
        if (s.leased || run.first_page + run.page_count > kStagingSlabPages ||
            st.any_bit_free(s.free_bits, run.first_page, run.page_count)) {
            char det[96];
            std::snprintf(det, sizeof det, "free_run_double_free first=%u count=%u leased=%d", run.first_page,
                          run.page_count, int(s.leased));
            st.report_accounting_violation(det, run.slab);
            return;
        }
    }
    set_range(s.free_bits, run.first_page, run.page_count, true);
    s.free_count += static_cast<uint16_t>(run.page_count);
    st.credit_locked(client, run.bytes());
    if (s.wholly_free())
        st.note_maybe_empty_locked(s, monotonic_ns());
}

StagingRun HostStagingSlabPool::lease_slab(StagingClient client, bool beyond_cap) {
    State& st = *s_;
    host::os::CheckedUniqueLock lk(st.slab_mu);
    for (;;) {
        if (st.shut)
            return {};
        if (!st.admit_locked(client, kStagingSlabBytes, beyond_cap)) {
            ++st.use.denials;
            return {};
        }
        // Most recently emptied slab first (warmest in cache and TLB).
        uint32_t best = UINT32_MAX;
        for (uint32_t si = 0; si < st.slabs.size(); ++si)
            if (st.slabs[si].wholly_free() &&
                (best == UINT32_MAX || st.slabs[si].empty_since_ns > st.slabs[best].empty_since_ns))
                best = si;
        if (best == UINT32_MAX) {
            if (st.growing) {
                lk.wait(st.grown_cv);
                continue;
            }
            if (!st.begin_grow_locked(beyond_cap ? 0u : st.max_slabs)) {
                ++st.use.denials;
                return {};
            }
            lk.unlock();
            State::Slab fresh;
            const bool ok = st.create_slab(fresh);
            lk.lock();
            bool need_destroy = false;
            const bool published = st.finish_grow_locked(ok, fresh, best, need_destroy);
            if (need_destroy) {
                lk.unlock();
                st.destroy_slab(fresh);
                lk.lock();
                st.finish_grow_destroy_locked();
            }
            if (!published) {
                ++st.use.denials;
                return {};
            }
            if (!st.slabs[best].wholly_free())
                continue;
        }
        State::Slab& s = st.slabs[best];
        s.leased = true;
        s.free_bits[0] = s.free_bits[1] = 0;
        s.free_count = 0;
        s.empty_since_ns = 0;
        st.charge_locked(client, kStagingSlabBytes);
        return st.run_locked(best, 0, kStagingSlabPages);
    }
}

void HostStagingSlabPool::return_slab(StagingClient client, const StagingRun& run) {
    if (!run)
        return;
    State& st = *s_;
    host::os::CheckedLockGuard lk(st.slab_mu);
    if (run.slab >= st.slabs.size() || !st.slabs[run.slab].alive || !st.slabs[run.slab].leased) {
        if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
            if (st.verify_checks)
                st.verify_checks->fetch_add(1, std::memory_order_relaxed);
            st.report_accounting_violation("return_slab_not_leased", run.slab);
        }
        return;
    }
    State::Slab& s = st.slabs[run.slab];
    if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
        if (st.verify_checks)
            st.verify_checks->fetch_add(1, std::memory_order_relaxed);
        if (s.free_bits[0] != 0 || s.free_bits[1] != 0)
            st.report_accounting_violation("return_slab_nonzero_free_bits", run.slab);
    }
    s.leased = false;
    s.free_bits[0] = s.free_bits[1] = ~0ull;
    s.free_count = static_cast<uint16_t>(kStagingSlabPages);
    st.credit_locked(client, kStagingSlabBytes);
    st.note_maybe_empty_locked(s, monotonic_ns());
}

size_t HostStagingSlabPool::trim_idle(uint64_t now, uint64_t idle_ns, bool keep_warm) {
    State& st = *s_;
    std::vector<State::Slab> doomed;
    {
        host::os::CheckedLockGuard lk(st.slab_mu);
        if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed), 0)) {
            if (st.verify_checks)
                st.verify_checks->fetch_add(1, std::memory_order_relaxed);
            uint64_t alloc_pages = 0;
            for (const State::Slab& s : st.slabs) {
                if (!s.alive)
                    continue;
                if (s.leased) {
                    alloc_pages += kStagingSlabPages;
                } else {
                    const uint32_t free_p =
                        static_cast<uint32_t>(std::popcount(s.free_bits[0]) + std::popcount(s.free_bits[1]));
                    if (free_p != s.free_count) {
                        char det[96];
                        std::snprintf(det, sizeof det, "trim_idle_free_count_drift cached=%u popcnt=%u", s.free_count,
                                      free_p);
                        st.report_accounting_violation(det, UINT32_MAX);
                    }
                    alloc_pages += kStagingSlabPages - free_p;
                }
            }
            uint64_t client_sum = 0;
            for (size_t c = 0; c < kStagingClientCount; ++c)
                client_sum += st.use.client_bytes[c];
            if (alloc_pages * kStagingPageBytes != st.use.live_bytes || client_sum != st.use.live_bytes) {
                char det[128];
                std::snprintf(det, sizeof det, "trim_idle_drift bitmap=%" PRIu64 " live=%" PRIu64 " clients=%" PRIu64,
                              alloc_pages * kStagingPageBytes, st.use.live_bytes, client_sum);
                st.report_accounting_violation(det, UINT32_MAX);
            }
        }
        uint64_t keep = keep_warm ? st.limits.warm_bytes : 0;
        // Keep the warmest slabs (most recently emptied, or holding live pages) up to the warm floor.
        std::vector<std::pair<uint32_t, uint64_t>> empty;
        uint64_t busy = 0;
        for (uint32_t si = 0; si < st.slabs.size(); ++si) {
            if (!st.slabs[si].alive)
                continue;
            if (st.slabs[si].wholly_free())
                empty.emplace_back(si, st.slabs[si].empty_since_ns);
            else
                busy += kStagingSlabBytes;
        }
        std::sort(empty.begin(), empty.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        uint64_t kept = busy;
        for (const auto& [si, _] : empty) {
            State::Slab& s = st.slabs[si];
            const bool idle = now >= s.empty_since_ns && now - s.empty_since_ns >= idle_ns;
            if (kept + kStagingSlabBytes <= keep || !idle) {
                kept += kStagingSlabBytes;
                continue;
            }
            if (__builtin_expect(st.verify_invariants.load(std::memory_order_relaxed) && !s.wholly_free(), 0))
                st.report_accounting_violation("trim_idle_live_slab", si);
            doomed.push_back(s);
            s = {};
            --st.alive_slabs;
            ++st.use.slabs_freed;
            st.use.slab_bytes -= kStagingSlabBytes;
        }
    }
    for (State::Slab& s : doomed)
        st.destroy_slab(s);
    return doomed.size();
}

void HostStagingSlabPool::shutdown() {
    {
        host::os::CheckedUniqueLock lk(s_->slab_mu);
        s_->shut = true;
        lk.wait(s_->grown_cv, [&]() HOST_REQUIRES(s_->slab_mu) { return s_->growing == 0; });
    }
    trim_idle(UINT64_MAX, 0, /*keep_warm=*/false);
}

HostStagingSlabPool::Usage HostStagingSlabPool::usage() const {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    return s_->use;
}

uint64_t HostStagingSlabPool::client_bytes(StagingClient client) const {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    return s_->use.client_bytes[size_t(client)];
}

HostStagingSlabPool::Limits HostStagingSlabPool::limits() const {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    return s_->limits;
}

void HostStagingSlabPool::set_client_limits(StagingClient client, uint64_t reserve_bytes, uint64_t max_bytes) {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    s_->limits.reserve_bytes[size_t(client)] = reserve_bytes;
    s_->limits.max_bytes[size_t(client)] = max_bytes;
}

uint64_t HostStagingSlabPool::set_client_max_for_test(StagingClient client, uint64_t max_bytes, bool zero_means_deny) {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    const uint64_t prev = s_->force_zero_max[size_t(client)] ? 0u : s_->limits.max_bytes[size_t(client)];
    s_->force_zero_max[size_t(client)] = (max_bytes == 0 && zero_means_deny);
    s_->limits.max_bytes[size_t(client)] = max_bytes;
    return prev;
}

uint32_t HostStagingSlabPool::memory_type() const noexcept {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    return s_->mem_type;
}

bool HostStagingSlabPool::memory_type_device_local() const noexcept {
    const uint32_t t = memory_type();
    return t != UINT32_MAX && device_local(s_->mem_props, t);
}

void HostStagingSlabPool::set_verify_invariants(bool on, std::atomic<uint64_t>* checks_counter,
                                                std::atomic<uint64_t>* violations_counter,
                                                bool stop_on_error) noexcept {
    host::os::CheckedLockGuard lk(s_->slab_mu);
    s_->verify_checks = checks_counter;
    s_->verify_violations = violations_counter;
    s_->verify_stop_on_error.store(stop_on_error, std::memory_order_relaxed);
    s_->verify_invariants.store(on, std::memory_order_release);
}

} // namespace host::gfx::memory
