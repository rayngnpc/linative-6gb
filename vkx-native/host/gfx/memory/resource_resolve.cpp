// GpuMemory address resolution, resource lifecycle, storage page fills, and arena GPU page mappings.

#include "diag/diag.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "os/self.h"

#include <cinttypes>

namespace host::gfx::memory {

[[gnu::noinline]] void check_arena_gpu_virtual_subpage_cold(const RegionState* rs, uint64_t va, uint64_t length,
                                                            const char* caller) noexcept {
    if (!rs || !rs->cls.arena_alias || va < rs->base)
        return;
    const uint64_t off = va - rs->base;
    if (off >= rs->size)
        return;
    const uint64_t len = length ? length : 1;
    const uint64_t clamped_end = std::min<uint64_t>(rs->size, off + std::min<uint64_t>(len, rs->size - off));
    const uint64_t p0 = off / kPage;
    const uint64_t p1 = (clamped_end - 1) / kPage;
    for (uint64_t p = p0; p <= p1; ++p) {
        uint64_t pte = 0;
        if (game_budgets_is_arena_page_cpu_only(p, &pte)) {
            DIAG(mem_gpu_virtual_subpage,
                 "caller=%s va=0x%" PRIx64 " bytes=0x%" PRIx64 " page=%" PRIu64 " pte=0x%" PRIx64, caller, va, length,
                 p, pte);
            break;
        }
    }
}

// Emits the structured `buffer.unowned_address` loud stop naming access kind, address span, caller, and reason.
[[noreturn, gnu::noinline]] static void stop_unowned_address(const GpuMemory::Impl& m, uint64_t va, uint64_t length,
                                                             AccessKind access, const char* why) {
    char caller_buf[256] = "host";
    if (host::GuestThread* gt = host::GuestThread::current()) {
        const host::CallNote cn = gt->call_note();
        if (cn.call && cn.call[0])
            diag::quote(caller_buf, sizeof caller_buf, cn.call);
    }
    if (std::strcmp(caller_buf, "host") == 0 && m.opt.describe_code) {
        std::string chain;
        void* frames[8]{};
        const int n = host::os::capture_backtrace(frames, 8);
        for (int i = 1; i < n && chain.size() < 180; ++i) {
            const std::string desc = m.opt.describe_code(reinterpret_cast<uint64_t>(frames[i]));
            if (desc.empty())
                continue;
            if (!chain.empty())
                chain += " <- ";
            chain += desc;
        }
        if (!chain.empty())
            diag::quote(caller_buf, sizeof caller_buf, chain.c_str());
    }
    char why_buf[128];
    diag::quote(why_buf, sizeof why_buf, why ? why : "unowned");
    if (why && std::strcmp(why, "cross_object_boundary") == 0) {
        StorageObject obj{};
        if (m.directory.lookup(va, 1, obj)) {
            uint64_t pte = 0;
            bool has_pte = false;
            if (obj.rs && obj.rs->cls.arena_alias && va >= obj.rs->base)
                has_pte = game_budgets_read_arena_page_pte((va - obj.rs->base) / kPage, pte);
            StorageObject next_obj{};
            const bool has_next = m.directory.lookup(obj.guest_va + obj.bytes, 1, next_obj);
            DIAG_STOP(buffer_unowned_address, host::kUnimplementedExitCode,
                      "access=%s va=0x%" PRIx64 " bytes=0x%" PRIx64 " caller=%s why=%s obj_va=0x%" PRIx64
                      " obj_bytes=0x%" PRIx64 " kind=%s placed=%d pte=0x%" PRIx64 " next_va=0x%" PRIx64
                      " next_bytes=0x%" PRIx64 " next_kind=%s next_placed=%d",
                      access_kind_name(access), va, length, caller_buf, why_buf, obj.guest_va, obj.bytes,
                      storage_kind_name(obj.kind), int(obj.is_placed_chunk), has_pte ? pte : uint64_t{0},
                      has_next ? next_obj.guest_va : uint64_t{0}, has_next ? next_obj.bytes : uint64_t{0},
                      has_next ? storage_kind_name(next_obj.kind) : "none",
                      has_next ? int(next_obj.is_placed_chunk) : 0);
        }
    }
    DIAG_STOP(buffer_unowned_address, host::kUnimplementedExitCode,
              "access=%s va=0x%" PRIx64 " bytes=0x%" PRIx64 " caller=%s why=%s", access_kind_name(access), va, length,
              caller_buf, why_buf);
}

// Cold per-object preparation: checking-mode virtual-subpage verification on streaming arena aliases.
[[gnu::noinline]] static void prepare_resolved_object_cold(GpuMemory::Impl& m, const StorageObject& obj, uint64_t va,
                                                           uint64_t length) {
    RegionState* rs = obj.rs;
    if (!rs)
        return;
    if (rs->cls.arena_alias && __builtin_expect(m.write_guard_atomic.load(std::memory_order_relaxed), 0))
        check_arena_gpu_virtual_subpage_cold(rs, va, length, "resolve");
}

template <bool AllowMiss = false>
[[gnu::noinline]] static GpuSpan resolve_miss_cold(GpuMemory::Impl& m, uint64_t va, uint64_t length, bool crossed) {
    if (crossed) {
        if constexpr (AllowMiss)
            return {};
        else
            stop_unowned_address(m, va, length, AccessKind::Generic, "cross_object_boundary");
    }

    struct DrainReclaim {
        GpuMemory::Impl& m;
        ~DrainReclaim() { m.drain_pending_offlock_reclaim_unlocked(); }
    } drain_reclaim{m};

    StateMuTagScope tag(StateMuHolder::Resolve);
    StateLock slk(m.state_mu);

    StorageObject obj{};
    bool recheck_crossed = false;
    if (m.directory.lookup(va, length, obj, &recheck_crossed)) {
        if (obj.storage_class == StorageClass::CpuOnly) {
            if constexpr (AllowMiss)
                return {};
            else
                stop_unowned_address(m, va, length, AccessKind::Generic, "cpu_only_storage");
        }
        slk.unlock();
        if (obj.row != Row::Shared)
            prepare_resolved_object_cold(m, obj, va, length);
        const uint64_t rel = va - obj.guest_va;
        const uint64_t span = obj.backing_bytes ? obj.backing_bytes : obj.bytes;
        return {obj.buffer, obj.buffer_offset + rel, obj.device_address + rel, span - rel, obj.row};
    }
    if (recheck_crossed) {
        if constexpr (AllowMiss)
            return {};
        else
            stop_unowned_address(m, va, length, AccessKind::Generic, "cross_object_boundary");
    }

    RegionState* rs = m.lookup(va);
    if (!rs) {
        if constexpr (AllowMiss)
            return {};
        else
            stop_unowned_address(m, va, length, AccessKind::Generic, "unmapped_address");
    }
    if (va - rs->base + length > rs->size) {
        if constexpr (AllowMiss)
            return {};
        else
            stop_unowned_address(m, va, length, AccessKind::Generic, "span_past_region_end");
    }

    // Lazy binding for partial A..E test setups and uncached_fence_block regions (Sync §4 skips eager binding so
    // CPU-only fence/flag blocks stay unbound unless a GPU shader/command explicitly resolves them).
    if (rs->cls.row == Row::Shared && (rs->ae_role || rs->cls.uncached_fence_block) &&
        !rs->placed.load(std::memory_order_acquire) && rs->mapped == rs->npages) {
        PlacedBuffer* pb = nullptr;
        if (m.unified_memory) {
            pb = m.bind_unified_host_buffer_locked(rs, &slk);
        } else if (m.place_region_locked(rs)) {
            pb = rs->placed.load(std::memory_order_acquire);
        } else if (!m.has_placed) {
            pb = m.bind_unified_host_buffer_locked(rs, &slk);
        } else {
            if constexpr (AllowMiss)
                return {};
            else
                stop_unowned_address(m, va, length, AccessKind::Generic, "discrete_shared_placement_failed");
        }
        if (pb) {
            const uint64_t off = va - pb->va;
            return {pb->buffer, off, pb->device_address + off, pb->size - off, Row::Shared};
        }
    }

    if constexpr (AllowMiss) {
        return {};
    } else {
        const char* why = "unowned_address";
        if (rs->cls.arena_cpu_view)
            why = "arena_cpu_view";
        else if (rs->cls.row == Row::FrameSource)
            why = "frame_source_page_pool";
        else if (rs->cls.row == Row::NotGpu)
            why = "not_gpu_region";
        else if (rs->cls.row == Row::CpuHeap)
            why = "cpu_heap_unowned";
        else if (rs->pool_demand)
            why = "slot2_demand_uncommitted";
        else if (rs->cls.arena_alias)
            why = "arena_alias_unmapped";
        else if (rs->cls.row == Row::Shared)
            why = "shared_region_unmapped";
        stop_unowned_address(m, va, length, AccessKind::Generic, why);
    }
}

template <bool AllowMiss> [[gnu::always_inline]] inline GpuSpan GpuMemory::resolve_impl(uint64_t va, uint64_t length) {
    Impl& m = *impl_;
    if (__builtin_expect(va >= m.ext_pool_min_va.load(std::memory_order_acquire) &&
                             va < m.ext_pool_max_va.load(std::memory_order_acquire),
                         0)) {
        GpuSpan ext{};
        const auto ext_res = m.lookup_external_pool_slow(va, length, ext);
        if (ext_res != Impl::ExtPoolLookup::Miss) {
            if (ext_res == Impl::ExtPoolLookup::HitBuffer)
                return ext;
            if constexpr (AllowMiss)
                return {};
            else
                Impl::stop_unplanned_pool_va("resolve", va, length);
        }
    }
    StorageObject obj{};
    bool crossed = false;
    if (__builtin_expect(m.directory.lookup(va, length, obj, &crossed), 1)) {
        if (__builtin_expect(obj.storage_class == StorageClass::CpuOnly, 0)) {
            if constexpr (AllowMiss)
                return {};
            else
                stop_unowned_address(m, va, length, AccessKind::Generic, "cpu_only_storage");
        }
        if (__builtin_expect(obj.row != Row::Shared, 0))
            prepare_resolved_object_cold(m, obj, va, length);
        const uint64_t rel = va - obj.guest_va;
        const uint64_t span = obj.backing_bytes ? obj.backing_bytes : obj.bytes;
        // Keep scalar 64-bit loads/adds for buffer_offset and device_address: SeqlockSlot::load() stores them as
        // separate 8-byte writes, so SLP-vectorizing a 16-byte `vpaddq` across both causes a Zen 5 STLF replay stall.
        uint64_t buf_off = obj.buffer_offset + rel;
        const uint64_t dev_addr = obj.device_address + rel;
#if defined(__x86_64__)
        __asm__("" : "+r"(buf_off));
#endif
        return {obj.buffer, buf_off, dev_addr, span - rel, obj.row};
    }
    return resolve_miss_cold<AllowMiss>(m, va, length, crossed);
}

GpuSpan GpuMemory::resolve(uint64_t va, uint64_t length) {
    return resolve_impl<false>(va, length);
}

GpuSpan GpuMemory::try_resolve(uint64_t va, uint64_t length) {
    return resolve_impl<true>(va, length);
}

void* GpuMemory::host_heap_alloc(uint64_t size, uint64_t align, uint64_t device_align) {
    return impl_->host_heap.alloc(size, align, device_align);
}

bool GpuMemory::host_heap_free(void* ptr) {
    return impl_->host_heap.free(ptr);
}

bool GpuMemory::host_heap_contains(const void* ptr) const noexcept {
    return impl_ && impl_->host_heap.contains(ptr);
}

void GpuMemory::Impl::free_committed_va_locked(uint64_t va, uint64_t stride) {
    if (!va || !stride)
        return;
    auto next = committed_va_free.lower_bound(va);
    if (next != committed_va_free.end() && va + stride == next->first) {
        stride += next->second;
        next = committed_va_free.erase(next);
    }
    if (next != committed_va_free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == va) {
            va = prev->first;
            stride += prev->second;
            committed_va_free.erase(prev);
        }
    }
    committed_va_free.emplace(va, stride);
}

uint64_t GpuMemory::Impl::alloc_committed_va_locked(uint64_t stride) {
    if (!stride || stride > kCommittedVaEnd - kCommittedVaBase)
        return 0;
    if (retired_committed_vas) {
        std::vector<std::pair<uint64_t, uint64_t>> done;
        {
            host::os::CheckedLockGuard rlk(retired_committed_vas->mu);
            done.swap(retired_committed_vas->spans);
        }
        for (auto [rva, rlen] : done)
            free_committed_va_locked(rva, rlen);
    }
    for (auto it = committed_va_free.begin(); it != committed_va_free.end(); ++it) {
        if (it->second < stride)
            continue;
        const uint64_t va = it->first;
        const uint64_t rem = it->second - stride;
        committed_va_free.erase(it);
        if (rem > 0)
            committed_va_free.emplace(va + stride, rem);
        return va;
    }
    return 0;
}

GpuMemory::CommittedBufferInfo GpuMemory::create_committed_buffer(uint64_t bytes, CommittedBufferHeap heap) {
    Impl& m = *impl_;
    if (bytes > UINT64_MAX - kPage)
        return {};
    const uint64_t aligned = (std::max<uint64_t>(bytes, 256) + 255ull) & ~255ull;
    if (heap == CommittedBufferHeap::Readback) {
        void* ptr = m.host_heap.alloc(aligned, 256);
        if (!ptr)
            return {};
        auto* cb = new CommittedBufferObj;
        cb->bytes = aligned;
        cb->heap = heap;
        cb->from_host_heap = true;
        cb->cpu_ptr = ptr;
        cb->gpu_va = reinterpret_cast<uint64_t>(ptr);
        {
            host::os::CheckedLockGuard clk(m.committed_mu);
            m.committed_buffers.insert(cb);
        }
        return {cb, cb->gpu_va, cb->cpu_ptr, cb->bytes, false};
    }

    auto* cb = new CommittedBufferObj;
    cb->bytes = aligned;
    cb->heap = heap;
    auto unwind = [&]() -> CommittedBufferInfo {
        if (cb->cpu_ptr && cb->memory)
            vkUnmapMemory(m.ctx.device, cb->memory);
        if (cb->buffer)
            vkDestroyBuffer(m.ctx.device, cb->buffer, nullptr);
        if (cb->memory)
            m.card.free(cb->memory);
        delete cb;
        return {};
    };

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = aligned;
    bi.usage = mirror_usage_for(m.opt);
    m.card.share_between_queues(bi);
    if (vkCreateBuffer(m.ctx.device, &bi, nullptr, &cb->buffer) != VK_SUCCESS)
        return unwind();
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(m.ctx.device, cb->buffer, &req);

    uint32_t mem_type = UINT32_MAX;
    MemClass mem_class = MemClass::Target;
    StorageClass sc = StorageClass::DeviceOnly;
    if (heap == CommittedBufferHeap::Default) {
        if (m.device_local_type != UINT32_MAX && (req.memoryTypeBits & (1u << m.device_local_type)))
            mem_type = m.device_local_type;
        else
            mem_type = m.host_cached_type;
        mem_class = MemClass::Target;
        sc = StorageClass::DeviceOnly;
    } else {
        // Upload: mapped device-local BAR memory when available on discrete GPUs, else host-visible coherent.
        if (!m.small_bar_host && !m.unified_memory && m.rebar_type != UINT32_MAX && (req.memoryTypeBits & (1u << m.rebar_type))) {
            mem_type = m.rebar_type;
            mem_class = MemClass::Shared;
        } else {
            mem_type = m.host_cached_type;
            mem_class = MemClass::Internal;
        }
        sc = m.small_bar_host ? StorageClass::HostHeap : StorageClass::MappedCard;
    }
    if (mem_type == UINT32_MAX || !(req.memoryTypeBits & (1u << mem_type))) {
        const VkMemoryPropertyFlags want =
            heap == CommittedBufferHeap::Default
                ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        for (uint32_t t = 0; t < m.mem_props.memoryTypeCount; ++t) {
            if ((req.memoryTypeBits & (1u << t)) && (m.mem_props.memoryTypes[t].propertyFlags & want) == want) {
                mem_type = t;
                break;
            }
        }
    }
    if (mem_type == UINT32_MAX)
        return unwind();

    VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &af;
    ai.allocationSize = std::max(req.size, aligned);
    ai.memoryTypeIndex = mem_type;
    if (m.card.allocate(mem_class, ai, &cb->memory) != VK_SUCCESS)
        return unwind();
    if (vkBindBufferMemory(m.ctx.device, cb->buffer, cb->memory, 0) != VK_SUCCESS)
        return unwind();
    VkBufferDeviceAddressInfo bda_i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda_i.buffer = cb->buffer;
    cb->device_address = vkGetBufferDeviceAddress(m.ctx.device, &bda_i);

    if (heap == CommittedBufferHeap::Upload) {
        if (vkMapMemory(m.ctx.device, cb->memory, 0, VK_WHOLE_SIZE, 0, &cb->cpu_ptr) != VK_SUCCESS || !cb->cpu_ptr)
            return unwind();
    }

    // Synthetic GPU VA in [kCommittedVaBase, kCommittedVaEnd): strictly < 2^40 and disjoint from XMem.
    const uint64_t va_stride = (aligned + kPage - 1) & ~(kPage - 1);
    {
        host::os::CheckedLockGuard clk(m.committed_mu);
        cb->gpu_va = m.alloc_committed_va_locked(va_stride);
        if (!cb->gpu_va)
            return unwind();
        cb->va_stride = va_stride;
        m.committed_buffers.insert(cb);
        m.note_device_span_change();
    }

    StorageObject obj{};
    obj.guest_va = cb->gpu_va;
    obj.bytes = cb->bytes;
    obj.buffer = cb->buffer;
    obj.buffer_offset = 0;
    obj.device_address = cb->device_address;
    obj.storage_class = sc;
    obj.kind = StorageKind::CommittedBuffer;
    obj.row = Row::Shared;
    m.directory.upsert_general(obj);

    {
        StateLockGuard lk(m.state_mu);
        m.diag_map(cb->gpu_va, cb->bytes, cb->device_address,
                   heap == CommittedBufferHeap::Default ? "committed_default" : "committed_upload");
    }
    return {cb, cb->gpu_va, cb->cpu_ptr, cb->bytes, heap == CommittedBufferHeap::Default};
}

void GpuMemory::destroy_committed_buffer(void* handle) {
    if (!handle)
        return;
    Impl& m = *impl_;
    auto* cb = static_cast<CommittedBufferObj*>(handle);
    std::shared_ptr<Impl::RetiredVaQueue> retired_vas;
    {
        host::os::CheckedLockGuard clk(m.committed_mu);
        m.committed_buffers.erase(cb);
        m.note_device_span_change();
        retired_vas = m.retired_committed_vas;
    }
    if (cb->from_host_heap) {
        m.host_heap.free(cb->cpu_ptr);
        delete cb;
        return;
    }
    m.directory.remove_general(cb->gpu_va, cb->bytes);
    const VkBuffer buf = cb->buffer;
    const VkDeviceMemory mem = cb->memory;
    const uint64_t gpu_va = cb->gpu_va;
    const uint64_t va_stride = cb->va_stride;
    const uint64_t dev_addr = cb->device_address;
    const uint64_t sz = cb->bytes;
    const bool mapped = cb->cpu_ptr != nullptr;
    {
        StateLockGuard lk(m.state_mu);
        m.diag_unmap_guest(gpu_va, sz, dev_addr);
        m.pending_destroy.push_back(
            [&m, buf, mem, gpu_va, va_stride, dev_addr, sz, mapped, retired_vas = std::move(retired_vas)] {
                m.diag_unmap_device(dev_addr, sz, gpu_va);
                if (mapped && mem)
                    vkUnmapMemory(m.ctx.device, mem);
                if (buf)
                    vkDestroyBuffer(m.ctx.device, buf, nullptr);
                if (mem)
                    m.card.free(mem);
                if (retired_vas && gpu_va && va_stride) {
                    host::os::CheckedLockGuard rlk(retired_vas->mu);
                    if (retired_vas->alive.load(std::memory_order_acquire))
                        retired_vas->spans.emplace_back(gpu_va, va_stride);
                }
            });
    }
    delete cb;
}

void GpuMemory::arena_chunk_placed(uint64_t va, uint64_t bytes) {
    Impl& m = *impl_;
    if (__builtin_expect(m.write_guard_atomic.load(std::memory_order_relaxed) && guard::installed() && bytes, 0)) {
        StateLockGuard lk(m.state_mu);
        uint64_t cpu_va = va;
        if (RegionState* rs = m.lookup(va); rs && !rs->dead && rs->cls.arena_alias && rs->cpu_view)
            cpu_va = rs->cpu_view->base + (va - rs->base);
        m.disarm_guard_range_locked(cpu_va, bytes);
    }
    if (!m.arena_heap.place_chunk(va, bytes) && bytes) {
        DIAG(gpu_resource_failed, "what=arena_chunk_placed va=0x%" PRIx64 " bytes=0x%" PRIx64, va, bytes);
    }
}

void GpuMemory::arena_chunk_freed(uint64_t va, uint64_t bytes) {
    Impl& m = *impl_;
    if (__builtin_expect(m.write_guard_atomic.load(std::memory_order_relaxed) && guard::installed() && bytes, 0)) {
        StateLockGuard lk(m.state_mu);
        uint64_t cpu_va = va;
        if (RegionState* rs = m.lookup(va); rs && !rs->dead && rs->cls.arena_alias && rs->cpu_view)
            cpu_va = rs->cpu_view->base + (va - rs->base);
        const uint64_t lo = cpu_va & ~(kSub - 1);
        const uint64_t hi = (cpu_va + bytes + kSub - 1) & ~(kSub - 1);
        m.check_guard_uncommitted_locked(lo, hi, "arena chunk");
        m.disarm_guard_range_locked(lo, hi - lo);
    }
    m.arena_heap.free_range(va, bytes);
}

const AddressDirectory& GpuMemory::address_directory() const noexcept {
    return impl_->directory;
}

void GpuMemory::register_external_buffers(std::span<const ExternalBufferBinding> bindings) {
    if (bindings.empty())
        return;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    for (const ExternalBufferBinding& b : bindings) {
        if (!b.va || !b.bytes || !b.buffer || !b.device_address)
            continue;
        if (auto old = m.external_buffers.find(b.va); old != m.external_buffers.end()) {
            m.diag_unmap_guest(old->second.va, old->second.bytes, old->second.device_address);
            m.diag_unmap_device(old->second.device_address, old->second.bytes, old->second.va);
        }
        m.external_buffers[b.va] = {b.va, b.bytes, b.buffer, b.device_address};
        m.diag_map(b.va, b.bytes, b.device_address, "external_buffer");
    }
    m.publish_ext_pool_snapshot_locked();
    m.note_device_span_change();
}

void GpuMemory::unregister_external_buffers(std::span<const uint64_t> vas) {
    if (vas.empty())
        return;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    for (uint64_t va : vas) {
        auto it = m.external_buffers.find(va);
        if (it == m.external_buffers.end())
            continue;
        m.diag_unmap_guest(it->second.va, it->second.bytes, it->second.device_address);
        m.diag_unmap_device(it->second.device_address, it->second.bytes, it->second.va);
        m.external_buffers.erase(it);
    }
    m.publish_ext_pool_snapshot_locked();
    m.note_device_span_change();
}

void GpuMemory::set_committed_pool_ranges(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    m.committed_pool_ranges.assign(ranges.begin(), ranges.end());
    std::sort(m.committed_pool_ranges.begin(), m.committed_pool_ranges.end());
    m.publish_ext_pool_snapshot_locked();
}

bool GpuMemory::is_committed_pool_va(uint64_t va) const noexcept {
    return impl_->is_committed_pool_va(va);
}

bool GpuMemory::has_external_buffer(uint64_t va, uint64_t bytes) const noexcept {
    GpuSpan ext{};
    return impl_->lookup_external_buffer(va, bytes, ext);
}

VkBufferUsageFlags GpuMemory::external_buffer_usage() const noexcept {
    return mirror_usage_for(impl_->opt);
}

GpuSpan GpuMemory::existing_capture_span(uint64_t guest, uint64_t device, uint64_t bytes, CaptureRange* backing,
                                         uint64_t* resolved_guest) {
    if (backing)
        *backing = {};
    Impl& m = *impl_;
    if (!bytes || !device)
        return {};
    auto lookup = [&](uint64_t va) -> GpuSpan {
        GpuSpan ext{};
        if (m.lookup_external_buffer(va, bytes, ext) && ext.buffer && device == ext.device_address) {
            if (backing)
                *backing = {ext.device_address - ext.offset, ext.offset + ext.bytes};
            return ext;
        }

        StateLockGuard lock(m.state_mu);
        StorageObject obj{};
        if (m.directory.lookup(va, bytes, obj) && obj.buffer && device == obj.device_address + (va - obj.guest_va)) {
            const uint64_t size = std::max(obj.bytes, obj.backing_bytes);
            const uint64_t rel = va - obj.guest_va;
            if (bytes <= size - rel) {
                if (backing)
                    *backing = {obj.device_address, size};
                return {obj.buffer, obj.buffer_offset + rel, device, size - rel, obj.row};
            }
        }

        RegionState* rs = m.lookup(va);
        if (!rs || rs->dead.load())
            return {};
        auto span = [&](VkBuffer buffer, uint64_t base, uint64_t size, uint64_t addr) -> GpuSpan {
            const uint64_t off = va - base;
            if (!buffer || off >= size || bytes > size - off || device != addr + off)
                return {};
            if (backing)
                *backing = {addr, size};
            return {buffer, off, device, size - off, rs->cls.row};
        };
        if (auto* pb = rs->placed_at(va))
            if (auto s = span(pb->buffer, pb->va, pb->size, pb->device_address); s.buffer)
                return s;
        return {};
    };
    if (guest) {
        if (auto span = lookup(guest); span.buffer) {
            if (resolved_guest)
                *resolved_guest = guest;
            return span;
        }
    }
    if (!resolved_guest)
        return {};

    // RT pool buffers with disjoint lifetimes can share a BDA. A cached guest view or the single reverse lookup
    // can name a shorter alias even when another live VkBuffer covers the entire encoded view.
    if (const auto pool = m.ext_pool_snapshot.load(std::memory_order_acquire)) {
        const Impl::ExternalBufferEntry* best = nullptr;
        for (const auto& entry : pool->buffers) {
            if (device < entry.device_address || device - entry.device_address >= entry.bytes ||
                bytes > entry.bytes - (device - entry.device_address))
                continue;
            if (!best || entry.device_address > best->device_address ||
                (entry.device_address == best->device_address && entry.bytes < best->bytes))
                best = &entry;
        }
        if (best) {
            const uint64_t off = device - best->device_address;
            *resolved_guest = best->va + off;
            if (backing)
                *backing = {best->device_address, best->bytes};
            return {best->buffer, off, device, best->bytes - off, Row::VideoOnly};
        }
    }

    // A heap descriptor carries a BDA, while the capture's view cache can be absent or stale after an arena alias
    // changes. Resolve it through the allocation owners, then revalidate the exact BDA and extent in the directory.
    uint64_t current_guest = 0;
    if (find_guest_for_device(device, device, current_guest) == DeviceLookupResult::Found && current_guest != guest)
        if (auto span = lookup(current_guest); span.buffer) {
            *resolved_guest = current_guest;
            return span;
        }
    return {};
}

void GpuMemory::resource_created(uint64_t va, uint64_t bytes, uint32_t access, uint64_t owner) {
    Impl& m = *impl_;
    m.card.assert_same_process("GpuMemory::resource_created", MemClass::SysMem, bytes);
    // Pool-0 (HostHeap) allocations are already GPU-owned in AddressDirectory with zero import or pinning needed.
    if (m.host_heap.contains(reinterpret_cast<const void*>(va)))
        return;
    struct DrainReclaim {
        Impl& m;
        ~DrainReclaim() { m.drain_pending_offlock_reclaim_unlocked(); }
    } drain_reclaim{m};
    {
        StateMuTagScope tag(StateMuHolder::Resolve);
        StateLock lk(m.state_mu);
        RegionState* rs = m.lookup(va);
        if (rs && bytes && va - rs->base + bytes > rs->size) {
            // One raw buffer over several adjacent shared ranges (A..C descriptor heap, C..E raw UAV 0x141e8684c).
            // If unified Tier 2 A-E already backs the whole span in one contiguous buffer, reuse it with zero import!
            if (PlacedBuffer* pb = rs->placed_at(va); pb && va >= pb->va && va + bytes <= pb->va + pb->size) {
                Resource res;
                res.owner = owner;
                res.span = true;
                res.bytes = bytes;
                res.access = access;
                res.state = rs;
                res.placed = pb;
                m.live.emplace(va, std::move(res));
                return;
            }
            uint64_t end = va + bytes;
            for (RegionState* cur = rs; cur->base + cur->size < end;) {
                RegionState* next = m.lookup(cur->base + cur->size);
                if (cur->cls.row != Row::Shared || cur->mapped != cur->npages || !next ||
                    next->base != cur->base + cur->size)
                    stop("resource at 0x%llx (+0x%llx) crosses from %s into memory that is not a mapped shared range",
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), cur->cls.pool);
                cur = next;
                if (cur->cls.row != Row::Shared || cur->mapped != cur->npages)
                    stop("resource at 0x%llx (+0x%llx) crosses into %s, which is not a mapped shared range",
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), cur->cls.pool);
            }
            if (rs->cls.row != Row::Shared || m.live.count(va))
                stop("resource at 0x%llx (+0x%llx) spans ranges from %s", static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(bytes), rs->cls.pool);
            if (!m.unified_memory && m.has_placed)
                stop_unowned_address(m, va, bytes, AccessKind::Generic, "discrete_spanning_resource_unplaced");
            uint64_t lo = va & ~(kSub - 1), hi = (end + kSub - 1) & ~(kSub - 1);
            PlacedBuffer* pb = m.bind_unified_host_span_locked(lo, hi - lo, StorageKind::FrameArena,
                                                               /*in_frame_arena=*/true, rs, &lk);
            if (!pb)
                stop("binding spanning resource at 0x%llx failed", static_cast<unsigned long long>(va));
            Resource res;
            res.owner = owner;
            res.span = true;
            res.bytes = bytes;
            res.access = access;
            res.state = rs;
            res.placed = pb;
            res.owns_placed = true;
            m.live.emplace(va, std::move(res));
            m.note_device_span_change();
            return;
        }
        if (!rs || bytes == 0 || va - rs->base + bytes > rs->size)
            stop("resource at 0x%llx (+0x%llx) is not inside one console memory range",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
        Resource res;
        res.owner = owner;
        res.bytes = bytes;
        res.access = access;
        res.state = rs;
        const Row row = rs->cls.row;
        switch (row) {
        case Row::VideoOnly:
            if (!(access & kImageBacked)) {
                {
                    GpuSpan ext{};
                    if (m.lookup_external_buffer(va, bytes, ext))
                        break;
                    if (__builtin_expect(m.is_committed_pool_va(va), 0))
                        Impl::stop_unplanned_pool_va("resource_created", va, bytes);
                }
                // Non-sparse device-local buffer for any non-RT-pool VideoOnly buffer resource.
                const uint64_t aligned = (std::max<uint64_t>(bytes, 256) + 255ull) & ~255ull;
                auto vb = std::make_unique<VideoOnlyBuffer>();
                vb->va = va;
                vb->bytes = aligned;
                VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bi.size = aligned;
                bi.usage = mirror_usage_for(m.opt);
                m.card.share_between_queues(bi);
                if (vkCreateBuffer(m.ctx.device, &bi, nullptr, &vb->buffer) != VK_SUCCESS)
                    stop("creating VideoOnly buffer at 0x%llx (+0x%llx) failed", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(bytes));
                VkMemoryRequirements req{};
                vkGetBufferMemoryRequirements(m.ctx.device, vb->buffer, &req);
                uint32_t mt = UINT32_MAX;
                if (m.device_local_type != UINT32_MAX && (req.memoryTypeBits & (1u << m.device_local_type)))
                    mt = m.device_local_type;
                else if (m.host_cached_type != UINT32_MAX && (req.memoryTypeBits & (1u << m.host_cached_type)))
                    mt = m.host_cached_type;
                else
                    mt = m.find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (mt == UINT32_MAX)
                    mt = m.find_type(req.memoryTypeBits, 0);
                VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
                af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ai.pNext = &af;
                ai.allocationSize = std::max(req.size, aligned);
                ai.memoryTypeIndex = mt;
                if (mt == UINT32_MAX || m.card.allocate(MemClass::Target, ai, &vb->memory) != VK_SUCCESS ||
                    vkBindBufferMemory(m.ctx.device, vb->buffer, vb->memory, 0) != VK_SUCCESS) {
                    vkDestroyBuffer(m.ctx.device, vb->buffer, nullptr);
                    if (vb->memory)
                        m.card.free(vb->memory);
                    stop("allocating VideoOnly buffer at 0x%llx (+0x%llx) failed", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(bytes));
                }
                VkBufferDeviceAddressInfo bda_i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                bda_i.buffer = vb->buffer;
                vb->device_address = vkGetBufferDeviceAddress(m.ctx.device, &bda_i);
                StorageObject obj{};
                obj.guest_va = va;
                obj.bytes = bytes;
                obj.backing_bytes = aligned;
                obj.buffer = vb->buffer;
                obj.buffer_offset = 0;
                obj.device_address = vb->device_address;
                obj.storage_class = StorageClass::DeviceOnly;
                obj.kind = StorageKind::CommittedBuffer;
                obj.row = Row::VideoOnly;
                obj.rs = rs;
                m.directory.upsert_general(obj);
                m.diag_map(va, bytes, vb->device_address, rs->cls.pool);
                res.video_only_buf = std::move(vb);
                m.note_device_span_change();
            }
            break;
        case Row::Shared:
            if (rs->cls.arena_alias) {
                if (__builtin_expect(m.opt.write_guard, 0))
                    check_arena_gpu_virtual_subpage_cold(rs, va, bytes, "resource_created");
                if (access & kImageBacked)
                    break;
                if (rs->reserved && (access & kTextureSource)) {
                    if (rs->tex_source_cover.empty())
                        rs->tex_source_cover.assign(rs->npages * kSubs, 0);
                    const uint64_t s0 = (va - rs->base) / kSub, s1 = (va - rs->base + bytes + kSub - 1) / kSub;
                    for (uint64_t s = s0; s < s1; ++s) {
                        if (rs->tex_source_cover[s] == 0xffff)
                            stop("more than 65535 live texture-source resources over one 4 KiB page at 0x%llx",
                                 static_cast<unsigned long long>(rs->base + s * kSub));
                        ++rs->tex_source_cover[s];
                    }
                    break;
                }
                if (rs->cover.empty())
                    rs->cover.assign(rs->npages * kSubs, 0);
                const uint64_t s0 = (va - rs->base) / kSub, s1 = (va - rs->base + bytes + kSub - 1) / kSub;
                for (uint64_t s = s0; s < s1; ++s) {
                    if (rs->cover[s] == 0xffff)
                        stop("more than 65535 live resources over one 4 KiB page at 0x%llx",
                             static_cast<unsigned long long>(rs->base + s * kSub));
                    ++rs->cover[s];
                }
                break;
            }
            // M15: If an A..E region was not unified (e.g., partial/non-adjacent layout), ensure it is backed
            // before a resource is created over it; stop loudly if pages are not yet mapped.
            if (rs->pool_demand) {
                // Every resource lies in one span its allocation committed (app/slot2_demand.h): either a GPU-visible
                // PlacedBuffer span or a CPU-only anonymous-RAM span (placed textures / shadow cache / BVH sub-heap).
                const PlacedBuffer* pb = rs->placed_at(va);
                if (!pb || va + bytes > pb->va + pb->size) {
                    bool in_cpu_only = true;
                    const uint64_t c0 = (va - rs->base) / kDemandChunkBytes;
                    const uint64_t c1 = (va + bytes - 1 - rs->base) / kDemandChunkBytes;
                    for (uint64_t c = c0; c <= c1; ++c) {
                        if (c >= rs->demand_cpu_only.size() || rs->demand_cpu_only[c] != 1) {
                            in_cpu_only = false;
                            break;
                        }
                    }
                    if (!in_cpu_only)
                        stop("resource created at 0x%llx (+0x%llx) in %s outside one committed demand span",
                             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), rs->cls.pool);
                }
            } else if (!rs->placed.load(std::memory_order_acquire)) {
                if (rs->mapped != rs->npages)
                    stop("resource created at 0x%llx in %s with only %llu of %llu pages mapped (M15)",
                         static_cast<unsigned long long>(va), rs->cls.pool, static_cast<unsigned long long>(rs->mapped),
                         static_cast<unsigned long long>(rs->npages));
                if (m.unified_memory) {
                    m.bind_unified_host_buffer_locked(rs, &lk);
                } else if (!m.place_region_locked(rs)) {
                    if (!m.has_placed)
                        m.bind_unified_host_buffer_locked(rs, &lk);
                    else
                        stop_unowned_address(m, va, bytes, AccessKind::Generic, "discrete_shared_placement_failed");
                }
            }
            break;
        case Row::CpuHeap:
            stop_unowned_address(m, va, bytes, AccessKind::Generic, "cpu_heap_resource_unowned");
        case Row::FrameSource:
        case Row::NotGpu:
            stop_why("resource_in_non_gpu_region",
                     "resource created at 0x%llx in %s (%s), which the GPU does not address",
                     static_cast<unsigned long long>(va), rs->cls.pool, row_name(rs->cls.row));
        }
        m.live.emplace(va, std::move(res));
    }
}

bool GpuMemory::Impl::lookup_copy_back_source_locked(uint64_t va, uint64_t bytes, VkBuffer& out_buf,
                                                     uint64_t& out_off) const noexcept {
    StorageObject obj{};
    if (!directory.lookup(va, bytes, obj) || !obj.buffer || obj.storage_class == StorageClass::CpuOnly)
        return false;
    out_buf = obj.buffer;
    out_off = obj.buffer_offset + (va - obj.guest_va);
    return true;
}

void GpuMemory::Impl::teardown_resource_locked(uint64_t va, Resource&& res) {
    RegionState* rs = res.state;
    if (res.span) {
        if (res.owns_placed && res.placed) {
            directory.remove_frame_entry(res.placed->va, res.placed->size);
            destroy_placed_later(res.placed);
            note_device_span_change();
        }
        return;
    }
    if (res.video_only_buf) {
        note_device_span_change();
        directory.remove_general(va, res.bytes);
        const VkBuffer buf = res.video_only_buf->buffer;
        const VkDeviceMemory mem = res.video_only_buf->memory;
        const uint64_t bda = res.video_only_buf->device_address;
        const uint64_t sz = res.bytes;
        diag_unmap_guest(va, sz, bda);
        defer_destroy_locked([this, buf, mem, va, sz, bda] {
            diag_unmap_device(bda, sz, va);
            if (buf)
                vkDestroyBuffer(ctx.device, buf, nullptr);
            if (mem)
                card.free(mem);
        });
    }
    if (!rs || rs->dead)
        return;
    if (rs->cls.arena_alias && rs->reserved && (res.access & kTextureSource) && !(res.access & kImageBacked) &&
        !rs->tex_source_cover.empty()) {
        const uint64_t s0 = (va - rs->base) / kSub, s1 = (va - rs->base + res.bytes + kSub - 1) / kSub;
        for (uint64_t s = s0; s < s1; ++s)
            if (rs->tex_source_cover[s] > 0)
                --rs->tex_source_cover[s];
    } else if (rs->cls.arena_alias && !(res.access & kImageBacked) &&
               !(rs->reserved && (res.access & kTextureSource)) && !rs->cover.empty()) {
        const uint64_t s0 = (va - rs->base) / kSub, s1 = (va - rs->base + res.bytes + kSub - 1) / kSub;
        for (uint64_t s = s0; s < s1; ++s)
            if (rs->cover[s] > 0)
                --rs->cover[s];
    }
}

void GpuMemory::resource_destroyed(uint64_t va, uint64_t owner) {
    Impl& m = *impl_;
    if (m.host_heap.contains(reinterpret_cast<const void*>(va)))
        return;
    {
        StateMuTagScope tag(StateMuHolder::Resolve);
        StateLock lk(m.state_mu);
        auto [lo, hi] = m.live.equal_range(va);
        auto it = lo;
        while (it != hi && it->second.owner != owner)
            ++it;
        if (it == hi)
            stop_why("resource_destroy_unknown_owner", "resource at 0x%llx (owner 0x%llx) destroyed but never created",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(owner));
        Resource res = std::move(it->second);
        m.live.erase(it);
        m.teardown_resource_locked(va, std::move(res));
    }
}

void GpuMemory::resource_destroyed_if_live(uint64_t va, uint64_t owner) {
    Impl& m = *impl_;
    if (m.host_heap.contains(reinterpret_cast<const void*>(va)))
        return;
    {
        StateMuTagScope tag(StateMuHolder::Resolve);
        StateLock lk(m.state_mu);
        auto [lo, hi] = m.live.equal_range(va);
        auto it = lo;
        while (it != hi && it->second.owner != owner)
            ++it;
        if (it == hi)
            return;
        Resource res = std::move(it->second);
        m.live.erase(it);
        m.teardown_resource_locked(va, std::move(res));
    }
}

bool GpuMemory::pages_filled(const host::storage::FilledPageSpan* spans, size_t count) {
    Impl& m = *impl_;
    bool current = true;
    std::vector<uint64_t> unpin_ids;
    struct CommitJob {
        uint32_t frame = 0;
        uint32_t off = 0;
        ArenaHeap::CommitPin pin;
    };
    std::vector<CommitJob> commits;
    if (m.opt.log_address_views && count) {
        uint64_t total = 0;
        for (size_t i = 0; i < count; ++i)
            total += spans[i].length;
        DIAG(mem_address_view_fill, "frame=%u off=%#x bytes=%#llx spans=%zu",
             static_cast<uint32_t>(host::mem::frame_index(spans[0].page_number)), spans[0].offset_in_page,
             static_cast<unsigned long long>(total), count);
    }
    bool notify_snapshot = false;
    {
        StateMuTagScope tag(StateMuHolder::Resolve);
        StateLock lk(m.state_mu);
        for (size_t i = 0; i < count; ++i) {
            const auto& sp = spans[i];
            if (!host::mem::frame_id_well_formed(sp.page_number) || sp.offset_in_page + sp.length > kPage)
                stop("storage filled frame 0x%llx bytes [0x%x, +0x%x): not a frame",
                     static_cast<unsigned long long>(sp.page_number), sp.offset_in_page, sp.length);
            const uint32_t f = static_cast<uint32_t>(host::mem::frame_index(sp.page_number));
            FrameInfo& fi = m.frames[f];
            const bool pinned = fi.pins > 0;
            if (pinned) {
                unpin_ids.push_back(sp.page_number);
                if (--fi.pins == 0)
                    notify_snapshot = true;
            } else {
                if (fi.map_count == 0)
                    stop_why("unmapped_frame_fill",
                             "storage filled frame 0x%llx, which is mapped nowhere and was not resolved through this "
                             "component's resolver: the host cannot follow its lifetime",
                             static_cast<unsigned long long>(sp.page_number));
            }
            ++m.st.fills;
            __atomic_store_n(&fi.fill_ns, now_ns(), __ATOMIC_RELEASE);
            fi.fill_origin |= 1u;
            const char* fate = "bound";
            if (pinned && fi.gen != fi.pin_gen) {
                ++m.st.fills_into_reused_frame;
                fate = "reused";
                current = false;
            } else if (fi.map_count == 0) {
                ++m.st.fills_after_unmap;
                fate = "unmapped";
            } else if (fi.video == 0) {
                ++m.st.fills_unbound;
                fate = "unbound";
            }
            if (!fi.pool_maps)
                ++m.st.fills_outside_pool;
            m.trace("fill frame=0x%llx off=0x%x len=0x%x %s pool=%d", static_cast<unsigned long long>(sp.page_number),
                    sp.offset_in_page, sp.length, fate, fi.pool_maps ? 1 : 0);
            if (sp.length == 0 || (pinned && fi.gen != fi.pin_gen))
                continue;
            m.record_filled_span_locked(f, sp.offset_in_page, sp.length, fi.gen);
            if (fi.frame_file_busy())
                m.snapshot_cv.wait(lk, [&] { return !m.frames[f].frame_file_busy(); });
            m.note_frame_live_locked(f);
            m.erase_video_snapshot_locked(f);
            if (!fi.video) {
                for (uint32_t s = sp.offset_in_page / kSub; s <= (sp.offset_in_page + sp.length - 1) / kSub; ++s) {
                    fi.filled_unbacked |= static_cast<uint16_t>(1u << s);
                    fi.valid &= static_cast<uint16_t>(~(1u << s));
                }
                continue;
            }
            // Frame is already bound in arena_alias: pin each validated ArenaHeap destination BEFORE dropping
            // state_mu so a concurrent remap cannot redirect this fill into a new allocation.
            auto [blo, bhi] = m.binds_of.equal_range(f);
            for (auto bit = blo; bit != bhi; ++bit) {
                RegionState* ms = bit->second.first;
                const uint32_t page = bit->second.second;
                if (!ms || ms->dead)
                    continue;
                const uint64_t pva = ms->base + uint64_t(page) * kPage + sp.offset_in_page;
                ArenaHeap::CommitPin pin = m.arena_heap.prepare_commit_pin(pva, sp.length);
                commits.push_back({f, sp.offset_in_page, std::move(pin)});
            }
        }
        if (notify_snapshot)
            m.snapshot_cv.notify_all();
    }
    if (m.view) {
        for (CommitJob& cj : commits) {
            if (!cj.pin.empty())
                m.arena_heap.execute_commit_pin(cj.pin, m.view + static_cast<uint64_t>(cj.frame) * kPage + cj.off);
        }
    }
    if (!unpin_ids.empty()) {
        {
            StateLockGuard lk(m.state_mu);
            m.st.leases_released += unpin_ids.size();
        }
        host::mem::unpin_frames(unpin_ids.data(), unpin_ids.size());
    }
    m.drain_pending_offlock_reclaim_unlocked();
    return current;
}

void GpuMemory::pages_abandoned(const host::storage::FilledPageSpan* spans, size_t count) {
    Impl& m = *impl_;
    std::vector<uint64_t> unpin;
    {
        StateMuTagScope tag(StateMuHolder::Resolve);
        StateLock lk(m.state_mu);
        bool notify_snapshot = false;
        for (size_t i = 0; i < count; ++i) {
            uint32_t f = static_cast<uint32_t>(host::mem::frame_index(spans[i].page_number));
            if (!host::mem::frame_id_well_formed(spans[i].page_number) || m.frames[f].pins == 0)
                stop("storage abandoned frame 0x%llx, which it never resolved",
                     static_cast<unsigned long long>(spans[i].page_number));
            FrameInfo& fi = m.frames[f];
            if (--fi.pins == 0)
                notify_snapshot = true;
            unpin.push_back(spans[i].page_number);
            ++m.st.fills_abandoned;
            m.trace("abandon frame=0x%llx", static_cast<unsigned long long>(spans[i].page_number));
        }
        if (notify_snapshot)
            m.snapshot_cv.notify_all();
    }
    host::mem::unpin_frames(unpin.data(), unpin.size());
}

bool GpuMemory::pages_filled(const uint64_t* frame_ids, size_t count, uint32_t first_page_offset, uint64_t bytes) {
    std::vector<host::storage::FilledPageSpan> spans;
    spans.reserve(count);
    uint64_t pos = first_page_offset, end = first_page_offset + bytes;
    for (size_t i = 0; i < count && pos < end; ++i) {
        uint64_t lo = std::max<uint64_t>(pos, i * kPage), hi = std::min<uint64_t>(end, (i + 1) * kPage);
        if (lo >= hi)
            continue;
        spans.push_back({frame_ids[i], nullptr, static_cast<uint32_t>(lo - i * kPage), static_cast<uint32_t>(hi - lo)});
        pos = hi;
    }
    if (pos < end)
        stop("storage request of 0x%llx bytes at offset 0x%x needs more than its %zu frames",
             static_cast<unsigned long long>(bytes), first_page_offset, count);
    return pages_filled(spans.data(), spans.size());
}

uint64_t GpuMemory::unmap_seq() const noexcept {
    // seq_cst participates in the Dekker handshake with direct-VA CpuRead bounds publication.
    return impl_->unmap_seq.load(std::memory_order_seq_cst);
}

uint64_t GpuMemory::advance_unmap_seq() noexcept {
    return impl_->unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
}

uint64_t GpuMemory::unmap_drained_seq() const noexcept {
    return impl_->unmap_drained_seq.load(std::memory_order_acquire);
}

void GpuMemory::set_async_unmap_pending_count(uint32_t count) noexcept {
    impl_->async_unmap_pending_count.store(count, std::memory_order_seq_cst);
}

bool GpuMemory::gpu_pages_mapped(uint64_t alias_va, const uint64_t* frame_ids, size_t count, uint64_t unmap_seq,
                                 std::vector<std::pair<uint64_t, uint64_t>>* out_changed_mapped_runs,
                                 uint64_t submit_seq) {
    std::vector<uint64_t> vas(count);
    for (size_t i = 0; i < count; ++i)
        vas[i] = alias_va + i * kPage;
    return gpu_pages_mapped_scatter(vas.data(), frame_ids, count, unmap_seq, out_changed_mapped_runs, submit_seq);
}

bool GpuMemory::gpu_pages_mapped_scatter(const uint64_t* alias_vas, const uint64_t* frame_ids, size_t count,
                                         uint64_t unmap_seq,
                                         std::vector<std::pair<uint64_t, uint64_t>>* out_changed_mapped_runs,
                                         uint64_t submit_seq) {
    if (out_changed_mapped_runs)
        out_changed_mapped_runs->clear();
    Impl& m = *impl_;
    bool any_replaced = false;
    struct Op2MapRun {
        uint64_t va = 0;
        size_t start_idx = 0;
        std::vector<uint32_t> frames;
    };
    struct Op2UnmapRun {
        uint64_t va = 0;
        size_t pages = 0;
    };
    struct PlacedSeed {
        uint64_t va = 0;
        uint32_t frame = 0;
    };
    std::vector<Op2MapRun> map_runs;
    std::vector<Op2UnmapRun> unmap_runs;
    std::vector<PlacedSeed> placed_seeds;
    std::vector<uint8_t> changed(count, 0);
    std::vector<uint8_t> skip_op2_tex(count, 0);
    std::vector<uint32_t> old_frames(count, 0);
    {
        StateMuTagScope tag(StateMuHolder::Resolve);
        StateLock lk(m.state_mu);
        uint64_t seq = unmap_seq;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t va = alias_vas[i];
            const uint64_t id = frame_ids ? frame_ids[i] : 0;
            if (id && !host::mem::frame_id_well_formed(id))
                stop("GPU page mapping at 0x%llx: 0x%llx is not a frame id", static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(id));
            const uint32_t f = static_cast<uint32_t>(host::mem::frame_index(id));
            if (f && m.frames[f].snapshot_readers > 0)
                m.snapshot_cv.wait(lk, [&] { return m.frames[f].snapshot_readers == 0; });
            RegionState* rs = m.lookup(va);
            if (!rs || !rs->cls.arena_alias || va % kPage)
                stop("GPU page mapping at 0x%llx is not a page of the arena's GPU alias",
                     static_cast<unsigned long long>(va));
            if (f && m.frames[f].tier2_placed)
                stop_why(
                    "m18_tier2_placed_frame_alias",
                    "GPU page mapping at 0x%llx aliases frame 0x%llx which backs a live Tier 2 placed mapping (M9/M18)",
                    static_cast<unsigned long long>(va), static_cast<unsigned long long>(id));
            if (f && m.frames[f].map_count == 0)
                stop("GPU page mapping of frame 0x%llx, which is mapped nowhere (pool frames stay mapped at the page "
                     "pool, 0x141e6c295)",
                     static_cast<unsigned long long>(id));

            const uint64_t page = (va - rs->base) / kPage;
            const uint32_t old = rs->bound[page];
            old_frames[i] = old;
            // Op-2 GPU-only streamed texture pages live in StreamedTextureManager's VkImages and detile directly
            // from host RAM (m.view): never allocate ArenaHeap GPU buffers or copy tiled texels into ReBAR VRAM.
            if (f && game_budgets_is_arena_page_op2(page))
                skip_op2_tex[i] = 1;
            if (old != f) {
                changed[i] = 1;
                if (old) {
                    FrameInfo& fo = m.frames[old];
                    --fo.alias_binds;
                    auto [blo, bhi] = m.binds_of.equal_range(old);
                    for (auto bit = blo; bit != bhi; ++bit) {
                        if (bit->second.first == rs && bit->second.second == page) {
                            m.binds_of.erase(bit);
                            break;
                        }
                    }
                    if (--fo.video == 0) {
                        m.erase_video_snapshot_locked(old);
                        fo.valid = 0;
                        fo.grant = fo.grant_rw = 0;
                        if (!fo.cpu_view_maps) {
                            fo.fill_origin = 0;
                            fo.host_write_src = 0;
                        }
                    }
                    m.frame_check_dead(old);
                    m.note_arena_page_released_locked(page * kPage, old);
                    m.maybe_queue_dead_pool_frame_locked(old);
                }
                if (f) {
                    FrameInfo& fi = m.frames[f];
                    m.note_arena_page_mapped_locked(page * kPage);
                    m.note_frame_live_locked(f);
                    ++fi.video;
                    ++fi.alias_binds;
                    m.binds_of.emplace(f, std::make_pair(rs, static_cast<uint32_t>(page)));
                    if (fi.filled_unbacked) {
                        placed_seeds.push_back({va, f});
                        fi.filled_unbacked = 0;
                    }
                }
                if (old && f)
                    any_replaced = true;
                ++rs->mirror_bind_gen;
                m.set_bound_locked(rs, page, f, submit_seq);
            }
            if (!f && m.unmap_listener) {
                if (!seq)
                    seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
                m.pending_unmaps.push_back({va, kPage, seq});
            } else if (old != 0 && f != 0 && old != f) {
                // Direct A -> B binding replacement with no intervening null unmap: advance unmap_seq so any Slot-70
                // lookup or pending remap check re-validates the backing fingerprint instead of taking a stale hit.
                if (!seq)
                    seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
            }
        }
        // Group contiguous changed mapped/unmapped runs for ArenaHeap outside state_mu:
        // - Unchanged bindings (old == f) are skipped so we never recreate an unplaced run or clobber GPU writes.
        // - Op-2 streamed texture pages (skip_op2_tex[i] == 1) skip ArenaHeap GPU allocation completely.
        size_t idx = 0;
        while (idx < count) {
            if (!changed[idx]) {
                ++idx;
                continue;
            }
            const bool mapped = frame_ids && frame_ids[idx] != 0;
            if (mapped && skip_op2_tex[idx]) {
                ++idx;
                continue;
            }
            const uint64_t run_va = alias_vas[idx];
            size_t run_end = idx + 1;
            while (run_end < count && changed[run_end] && ((frame_ids && frame_ids[run_end] != 0) == mapped) &&
                   (!mapped || !skip_op2_tex[run_end]) && alias_vas[run_end] == run_va + (run_end - idx) * kPage)
                ++run_end;
            if (mapped) {
                Op2MapRun r;
                r.va = run_va;
                r.start_idx = idx;
                r.frames.reserve(run_end - idx);
                for (size_t j = idx; j < run_end; ++j)
                    r.frames.push_back(static_cast<uint32_t>(host::mem::frame_index(frame_ids[j])));
                map_runs.push_back(std::move(r));
            } else {
                unmap_runs.push_back({run_va, run_end - idx});
            }
            idx = run_end;
        }
    }
    std::vector<Op2MapRun> failed_runs;
    for (const Op2MapRun& r : map_runs) {
        if (!m.arena_heap.map_op2_run(r.va, r.frames.data(), r.frames.size(), m.view))
            failed_runs.push_back(r);
    }
    if (!failed_runs.empty()) {
        // Atomicity on op-2 allocation failure: roll back rs->bound and binds_of for failed pages so rs->bound
        // and AddressDirectory never disagree.
        StateLockGuard lk(m.state_mu);
        for (const Op2MapRun& r : failed_runs) {
            for (size_t k = 0; k < r.frames.size(); ++k) {
                changed[r.start_idx + k] = 0;
                const uint64_t va = r.va + k * kPage;
                const uint32_t f = r.frames[k];
                RegionState* rs = m.lookup(va);
                if (!rs || rs->dead || !rs->cls.arena_alias)
                    continue;
                const uint64_t page = (va - rs->base) / kPage;
                if (page >= rs->bound.size() || rs->bound[page] != f)
                    continue;
                if (f) {
                    FrameInfo& fi = m.frames[f];
                    if (fi.alias_binds > 0)
                        --fi.alias_binds;
                    auto [blo, bhi] = m.binds_of.equal_range(f);
                    for (auto bit = blo; bit != bhi; ++bit) {
                        if (bit->second.first == rs && bit->second.second == page) {
                            m.binds_of.erase(bit);
                            break;
                        }
                    }
                    if (fi.video > 0 && --fi.video == 0) {
                        m.erase_video_snapshot_locked(f);
                        fi.valid = 0;
                    }
                    m.frame_check_dead(f);
                    m.note_arena_page_released_locked(page * kPage, f);
                }
                ++rs->mirror_bind_gen;
                m.set_bound_locked(rs, page, 0, submit_seq, AliasPageHistory::Event::Rollback);
            }
        }
    }
    if (out_changed_mapped_runs && frame_ids) {
        size_t idx = 0;
        while (idx < count) {
            if (!changed[idx] || frame_ids[idx] == 0) {
                ++idx;
                continue;
            }
            const uint64_t run_va = alias_vas[idx];
            size_t run_end = idx + 1;
            while (run_end < count && changed[run_end] && frame_ids[run_end] != 0 &&
                   alias_vas[run_end] == run_va + (run_end - idx) * kPage) {
                ++run_end;
            }
            out_changed_mapped_runs->emplace_back(run_va, uint64_t(run_end - idx) * kPage);
            idx = run_end;
        }
    }
    if (m.view) {
        for (const PlacedSeed& ps : placed_seeds)
            m.arena_heap.commit_span(ps.va, m.view + static_cast<uint64_t>(ps.frame) * kPage, kPage,
                                     /*bvh_host_only=*/false);
    }
    for (const Op2UnmapRun& r : unmap_runs)
        m.arena_heap.unmap_op2_pages(r.va, r.pages);
    m.drain_pending_offlock_reclaim_unlocked();
    return any_replaced;
}

} // namespace host::gfx::memory
