#include "gfx/memory/address_directory.h"

#include "gfx/memory/gpu_memory.h"
#include "os/vm.h"

#include <algorithm>
#include <cstring>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace host::gfx::memory {

namespace {

inline bool span_inside(uint64_t va, uint64_t length, uint64_t obj_base, uint64_t obj_bytes, bool* out_cross) noexcept {
    if (!obj_bytes || va < obj_base)
        return false;
    const uint64_t off = va - obj_base;
    if (off >= obj_bytes)
        return false;
    if (length > obj_bytes - off) {
        if (out_cross)
            *out_cross = true;
        return false;
    }
    return true;
}

inline void cpu_pause() noexcept {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

} // namespace

const char* storage_class_name(StorageClass c) noexcept {
    switch (c) {
    case StorageClass::MappedCard:
        return "mapped_card";
    case StorageClass::Committed:
        return "committed";
    case StorageClass::HostHeap:
        return "host_heap";
    case StorageClass::DeviceOnly:
        return "device_only";
    case StorageClass::CpuOnly:
        return "cpu_only";
    }
    return "unknown";
}

const char* storage_kind_name(StorageKind k) noexcept {
    switch (k) {
    case StorageKind::FrameArena:
        return "frame_arena";
    case StorageKind::ArenaChunk:
        return "arena_chunk";
    case StorageKind::SubpagePage:
        return "subpage_page";
    case StorageKind::ArenaAliasRun:
        return "arena_alias_run";
    case StorageKind::ResourceHeap:
        return "resource_heap";
    case StorageKind::HostHeap:
        return "host_heap";
    case StorageKind::CommittedBuffer:
        return "committed_buffer";
    case StorageKind::DescriptorHeap:
        return "descriptor_heap";
    case StorageKind::VideoOnly:
        return "video_only";
    case StorageKind::UncachedBlock:
        return "uncached_block";
    case StorageKind::LegacyImport:
        return "legacy_import";
    }
    return "unknown";
}

const char* access_kind_name(AccessKind k) noexcept {
    switch (k) {
    case AccessKind::Generic:
        return "resolve";
    case AccessKind::ResourceCreate:
        return "resource_create";
    case AccessKind::DescriptorWrite:
        return "descriptor_write";
    case AccessKind::CommandOperand:
        return "command_operand";
    case AccessKind::SyncOrTimestamp:
        return "sync_or_timestamp";
    case AccessKind::AsBuildInput:
        return "as_build_input";
    case AccessKind::Diagnostic:
        return "diagnostic";
    }
    return "resolve";
}

AddressDirectory::AddressDirectory() {
    general_entries_ =
        static_cast<AtomicStorageObject*>(os::map_zeroed(kMaxGeneralEntries * sizeof(AtomicStorageObject)));
}

AddressDirectory::~AddressDirectory() {
    reset();
    for (uint32_t s = 0; s < kMaxSlabs; ++s) {
        if (Slot* p = slabs_[s].exchange(nullptr, std::memory_order_relaxed))
            delete[] p;
    }
    if (general_entries_) {
        os::unmap(general_entries_, kMaxGeneralEntries * sizeof(AtomicStorageObject));
        general_entries_ = nullptr;
    }
}

void AddressDirectory::reset() {
    host::os::CheckedLockGuard lk(write_mu_);
    // FrameArena
    frame_base_.store(0, std::memory_order_release);
    frame_end_.store(0, std::memory_order_release);
    frame_seq_.fetch_add(1, std::memory_order_acq_rel);
    frame_count_.store(0, std::memory_order_relaxed);
    frame_seq_.fetch_add(1, std::memory_order_release);
    // Slot 2
    slot2_base_.store(0, std::memory_order_release);
    slot2_end_.store(0, std::memory_order_release);
    slot2_demand_.store(false, std::memory_order_release);
    slot2_whole_slot_.store(0, std::memory_order_release);
    for (auto& c : slot2_chunks_)
        c.store(0, std::memory_order_release);
    // Arena aliases (quiescent reset: unmap and destroy both active and retired page tables)
    arena_active_mask_.store(0, std::memory_order_release);
    for (uint32_t i = 0; i < kMaxArenaAliases; ++i) {
        if (ArenaAlias* a = arena_slots_[i].exchange(nullptr, std::memory_order_acq_rel)) {
            if (a->pages && a->max_pages)
                os::unmap(a->pages, a->max_pages * sizeof(std::atomic<uint32_t>));
            delete a;
        }
    }
    for (ArenaAlias* a : retired_arenas_) {
        if (a->pages && a->max_pages)
            os::unmap(a->pages, a->max_pages * sizeof(std::atomic<uint32_t>));
        delete a;
    }
    retired_arenas_.clear();
    // HostHeap
    host_heap_base_.store(0, std::memory_order_release);
    host_heap_end_.store(0, std::memory_order_release);
    for (auto& b : host_heap_blocks_)
        b.store(0, std::memory_order_release);
    // General
    general_seq_.fetch_add(1, std::memory_order_acq_rel);
    general_count_.store(0, std::memory_order_relaxed);
    general_max_span_.store(0, std::memory_order_relaxed);
    general_seq_.fetch_add(1, std::memory_order_release);
    // Reset slot free-list without freeing slabs (slabs stay valid until destructor).
    free_slots_.clear();
    const StorageObject empty{};
    for (uint32_t s = 0; s < slab_count_; ++s) {
        if (Slot* p = slabs_[s].load(std::memory_order_relaxed)) {
            for (size_t i = 0; i < kSlotsPerSlab; ++i) {
                const uint64_t prev = p[i].seq.load(std::memory_order_relaxed);
                p[i].seq.store(prev + 1, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_release);
                p[i].obj.store(empty);
                p[i].seq.store(prev + 2, std::memory_order_release);
            }
        }
    }
    next_slot_ = 1;
}

uint32_t AddressDirectory::alloc_slot_locked(const StorageObject& obj) {
    uint32_t id = 0;
    if (!free_slots_.empty()) {
        id = free_slots_.back();
        free_slots_.pop_back();
    } else {
        id = next_slot_++;
        const uint32_t slab_idx = (id - 1) / static_cast<uint32_t>(kSlotsPerSlab);
        if (slab_idx >= kMaxSlabs)
            return 0;
        if (!slabs_[slab_idx].load(std::memory_order_relaxed)) {
            auto* slab = new Slot[kSlotsPerSlab]();
            slabs_[slab_idx].store(slab, std::memory_order_release);
            slab_count_ = std::max(slab_count_, slab_idx + 1);
        }
    }
    Slot* s = slot_ptr_mut(id);
    const uint64_t prev = s->seq.load(std::memory_order_relaxed);
    s->seq.store(prev + 1, std::memory_order_release); // odd: writer active
    std::atomic_thread_fence(std::memory_order_release);
    s->obj.store(obj);
    s->seq.store(prev + 2, std::memory_order_release); // even: published
    return id;
}

void AddressDirectory::free_slot_locked(uint32_t id) {
    if (!id)
        return;
    Slot* s = slot_ptr_mut(id);
    if (!s)
        return;
    const StorageObject empty{};
    const uint64_t prev = s->seq.load(std::memory_order_relaxed);
    s->seq.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    s->obj.store(empty);
    s->seq.store(prev + 2, std::memory_order_release);
    free_slots_.push_back(id);
}

const AddressDirectory::Slot* AddressDirectory::slot_ptr(uint32_t id) const noexcept {
    if (!id)
        return nullptr;
    const uint32_t idx = id - 1;
    const uint32_t slab = idx / static_cast<uint32_t>(kSlotsPerSlab);
    if (slab >= kMaxSlabs)
        return nullptr;
    const Slot* p = slabs_[slab].load(std::memory_order_acquire);
    return p ? &p[idx % static_cast<uint32_t>(kSlotsPerSlab)] : nullptr;
}

AddressDirectory::Slot* AddressDirectory::slot_ptr_mut(uint32_t id) noexcept {
    if (!id)
        return nullptr;
    const uint32_t idx = id - 1;
    const uint32_t slab = idx / static_cast<uint32_t>(kSlotsPerSlab);
    if (slab >= kMaxSlabs)
        return nullptr;
    Slot* p = slabs_[slab].load(std::memory_order_relaxed);
    return p ? &p[idx % static_cast<uint32_t>(kSlotsPerSlab)] : nullptr;
}

bool AddressDirectory::read_slot(uint32_t id, StorageObject& out) const noexcept {
    const Slot* s = slot_ptr(id);
    if (!s)
        return false;
    for (;;) {
        const uint64_t s0 = s->seq.load(std::memory_order_acquire);
        if (__builtin_expect(s0 & 1u, 0)) {
            cpu_pause();
            continue;
        }
        StorageObject tmp{};
        s->obj.load(tmp);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = s->seq.load(std::memory_order_relaxed);
        if (__builtin_expect(s0 == s1, 1)) {
            out = tmp;
            return tmp.bytes != 0;
        }
        cpu_pause();
    }
}

bool AddressDirectory::read_slot_locked(uint32_t id, StorageObject& out) const noexcept {
    const Slot* s = slot_ptr(id);
    if (!s)
        return false;
    s->obj.load(out);
    return out.bytes != 0;
}

// ---- FrameArena
void AddressDirectory::set_frame_arena_range(uint64_t base, uint64_t size) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t cur_lo = frame_base_.load(std::memory_order_relaxed);
    const uint64_t cur_hi = frame_end_.load(std::memory_order_relaxed);
    const uint64_t new_lo = cur_lo ? std::min(cur_lo, base) : base;
    const uint64_t new_hi = std::max(cur_hi, base + size);
    frame_end_.store(new_hi, std::memory_order_release);
    frame_base_.store(new_lo, std::memory_order_release);
}

void AddressDirectory::upsert_frame_entry(const StorageObject& obj) {
    host::os::CheckedLockGuard lk(write_mu_);
    if (!obj.bytes)
        return;
    const uint64_t cur_lo = frame_base_.load(std::memory_order_relaxed);
    const uint64_t cur_hi = frame_end_.load(std::memory_order_relaxed);
    const uint64_t new_lo = cur_lo ? std::min(cur_lo, obj.guest_va) : obj.guest_va;
    const uint64_t new_hi = std::max(cur_hi, obj.guest_va + obj.bytes);
    frame_end_.store(new_hi, std::memory_order_release);
    frame_base_.store(new_lo, std::memory_order_release);

    uint32_t n = std::min<uint32_t>(frame_count_.load(std::memory_order_relaxed), kMaxFrameEntries);
    StorageObject tmp[kMaxFrameEntries]{};
    bool updated = false;
    for (uint32_t i = 0; i < n; ++i) {
        frame_entries_[i].load(tmp[i]);
        if (!updated && tmp[i].guest_va == obj.guest_va && tmp[i].bytes == obj.bytes) {
            tmp[i] = obj;
            updated = true;
        }
    }
    if (!updated && n < kMaxFrameEntries) {
        tmp[n++] = obj;
        // Keep largest spans first so spanning entries (unified A..E, C..E raw buffer) win first.
        std::stable_sort(tmp, tmp + n, [](const StorageObject& a, const StorageObject& b) {
            if (a.bytes != b.bytes)
                return a.bytes > b.bytes;
            return a.guest_va < b.guest_va;
        });
    }

    const uint64_t prev = frame_seq_.load(std::memory_order_relaxed);
    frame_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    for (uint32_t i = 0; i < n; ++i)
        frame_entries_[i].store(tmp[i]);
    frame_count_.store(n, std::memory_order_relaxed);
    frame_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::replace_frame_entries(const StorageObject& obj) {
    host::os::CheckedLockGuard lk(write_mu_);
    if (!obj.bytes)
        return;
    const uint64_t cur_lo = frame_base_.load(std::memory_order_relaxed);
    const uint64_t cur_hi = frame_end_.load(std::memory_order_relaxed);
    const uint64_t new_lo = cur_lo ? std::min(cur_lo, obj.guest_va) : obj.guest_va;
    const uint64_t new_hi = std::max(cur_hi, obj.guest_va + obj.bytes);
    frame_end_.store(new_hi, std::memory_order_release);
    frame_base_.store(new_lo, std::memory_order_release);

    const uint64_t prev = frame_seq_.load(std::memory_order_relaxed);
    frame_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    frame_entries_[0].store(obj);
    frame_count_.store(1, std::memory_order_relaxed);
    frame_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::remove_frame_entry(uint64_t guest_va, uint64_t bytes) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = frame_seq_.load(std::memory_order_relaxed);
    frame_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t n = std::min<uint32_t>(frame_count_.load(std::memory_order_relaxed), kMaxFrameEntries);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        frame_entries_[i].load(e);
        const bool match = (e.guest_va == guest_va && (bytes == 0 || e.bytes == bytes));
        if (!match) {
            if (w != i)
                frame_entries_[w].copy_from(frame_entries_[i]);
            ++w;
        }
    }
    frame_count_.store(w, std::memory_order_relaxed);
    frame_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::remove_frame_entry_by_holder(void* holder) {
    if (!holder)
        return;
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = frame_seq_.load(std::memory_order_relaxed);
    frame_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t n = std::min<uint32_t>(frame_count_.load(std::memory_order_relaxed), kMaxFrameEntries);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        frame_entries_[i].load(e);
        if (e.holder != holder) {
            if (w != i)
                frame_entries_[w].copy_from(frame_entries_[i]);
            ++w;
        }
    }
    frame_count_.store(w, std::memory_order_relaxed);
    frame_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::clear_frame_entries() {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = frame_seq_.load(std::memory_order_relaxed);
    frame_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    frame_count_.store(0, std::memory_order_relaxed);
    frame_seq_.store(prev + 2, std::memory_order_release);
}

bool AddressDirectory::lookup_frame(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept {
    for (;;) {
        const uint64_t s0 = frame_seq_.load(std::memory_order_acquire);
        if (__builtin_expect(s0 & 1u, 0)) {
            cpu_pause();
            continue;
        }
        const uint32_t n = std::min<uint32_t>(frame_count_.load(std::memory_order_relaxed), kMaxFrameEntries);
        bool found = false;
        bool crossed = false;
        for (uint32_t i = 0; i < n; ++i) {
            uint64_t gva = 0, bytes = 0;
            frame_entries_[i].load_va_bytes_relaxed(gva, bytes);
            if (span_inside(va, length, gva, bytes, &crossed)) {
                StorageObject hit{};
                frame_entries_[i].load(hit);
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint64_t s1 = frame_seq_.load(std::memory_order_relaxed);
                if (__builtin_expect(s0 == s1, 1)) {
                    out = hit;
                    return true;
                }
                found = true;
                break;
            }
        }
        if (__builtin_expect(found, 0)) {
            cpu_pause();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = frame_seq_.load(std::memory_order_relaxed);
        if (__builtin_expect(s0 == s1, 1)) {
            if (crossed && out_cross)
                *out_cross = true;
            return false;
        }
        cpu_pause();
    }
}

// ---- Slot 2 ResourceHeap
void AddressDirectory::set_slot2_range(uint64_t base, uint64_t size, bool demand) {
    host::os::CheckedLockGuard lk(write_mu_);
    slot2_demand_.store(demand, std::memory_order_relaxed);
    slot2_end_.store(base + size, std::memory_order_relaxed);
    slot2_base_.store(base, std::memory_order_release);
}

void AddressDirectory::set_slot2_whole(const StorageObject& obj) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint32_t prev = slot2_whole_slot_.load(std::memory_order_relaxed);
    const uint32_t id = alloc_slot_locked(obj);
    slot2_end_.store(obj.guest_va + obj.bytes, std::memory_order_relaxed);
    slot2_base_.store(obj.guest_va, std::memory_order_relaxed);
    slot2_whole_slot_.store(id, std::memory_order_release);
    if (prev)
        free_slot_locked(prev);
}

void AddressDirectory::clear_slot2_whole() {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint32_t prev = slot2_whole_slot_.exchange(0, std::memory_order_acq_rel);
    if (prev)
        free_slot_locked(prev);
}

void AddressDirectory::set_slot2_chunk(const StorageObject& obj) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t base = slot2_base_.load(std::memory_order_relaxed);
    if (!base || obj.guest_va < base || !obj.bytes)
        return;
    const uint64_t c0 = (obj.guest_va - base) >> kSlot2ChunkShift;
    const uint64_t c1 = (obj.guest_va + obj.bytes - 1 - base) >> kSlot2ChunkShift;
    if (c1 >= kMaxSlot2Chunks)
        return;
    const uint32_t id = alloc_slot_locked(obj);
    for (uint64_t c = c0; c <= c1; ++c)
        slot2_chunks_[c].store(id, std::memory_order_release);
}

void AddressDirectory::clear_slot2_chunk(uint64_t guest_va, uint64_t bytes) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t base = slot2_base_.load(std::memory_order_relaxed);
    if (!base || guest_va < base || !bytes)
        return;
    const uint64_t c0 = (guest_va - base) >> kSlot2ChunkShift;
    const uint64_t c1 = std::min<uint64_t>(kMaxSlot2Chunks - 1, (guest_va + bytes - 1 - base) >> kSlot2ChunkShift);
    uint32_t freed_id = 0;
    for (uint64_t c = c0; c <= c1; ++c) {
        const uint32_t prev = slot2_chunks_[c].exchange(0, std::memory_order_acq_rel);
        if (prev && !freed_id)
            freed_id = prev;
    }
    if (freed_id)
        free_slot_locked(freed_id);
}

void AddressDirectory::clear_slot2_all() {
    host::os::CheckedLockGuard lk(write_mu_);
    slot2_base_.store(0, std::memory_order_release);
    slot2_end_.store(0, std::memory_order_release);
    slot2_demand_.store(false, std::memory_order_release);
    if (const uint32_t prev = slot2_whole_slot_.exchange(0, std::memory_order_acq_rel))
        free_slot_locked(prev);
    std::vector<uint32_t> unique_ids;
    for (auto& c : slot2_chunks_) {
        if (const uint32_t prev = c.exchange(0, std::memory_order_acq_rel)) {
            if (std::find(unique_ids.begin(), unique_ids.end(), prev) == unique_ids.end())
                unique_ids.push_back(prev);
        }
    }
    for (uint32_t id : unique_ids)
        free_slot_locked(id);
}

bool AddressDirectory::lookup_slot2(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept {
    if (const uint32_t wid = slot2_whole_slot_.load(std::memory_order_acquire)) {
        StorageObject tmp{};
        if (read_slot(wid, tmp) && span_inside(va, length, tmp.guest_va, tmp.bytes, out_cross)) {
            out = tmp;
            return true;
        }
        return false;
    }
    const uint64_t base = slot2_base_.load(std::memory_order_acquire);
    const uint64_t end = slot2_end_.load(std::memory_order_relaxed);
    if (!base || va < base || va >= end)
        return false;
    const uint64_t chunk = (va - base) >> kSlot2ChunkShift;
    if (chunk >= kMaxSlot2Chunks)
        return false;
    const uint32_t cid = slot2_chunks_[chunk].load(std::memory_order_acquire);
    if (!cid)
        return false;
    StorageObject tmp{};
    if (read_slot(cid, tmp) && span_inside(va, length, tmp.guest_va, tmp.bytes, out_cross)) {
        out = tmp;
        return true;
    }
    return false;
}

// ---- Streaming Arena GPU Alias
AddressDirectory::ArenaAlias* AddressDirectory::find_arena_locked(uint64_t& va) noexcept {
    for (uint32_t i = 0; i < kMaxArenaAliases; ++i) {
        ArenaAlias* a = arena_slots_[i].load(std::memory_order_relaxed);
        if (!a || !a->pages || !a->base)
            continue;
        if (va >= a->base && va < a->end)
            return a;
        if (a->cpu_base && va >= a->cpu_base && va < a->cpu_end) {
            va = a->base + (va - a->cpu_base);
            return a;
        }
    }
    return nullptr;
}

void AddressDirectory::retire_arena_locked(ArenaAlias* a) {
    if (!a)
        return;
    for (const auto& [id, _] : a->slot_refs)
        free_slot_locked(id);
    a->slot_refs.clear();
#if defined(__linux__)
    if (a->pages && a->max_pages) {
        const size_t bytes = a->max_pages * sizeof(std::atomic<uint32_t>);
        const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
        ::madvise(a->pages, aligned, MADV_DONTNEED);
    }
#endif
    retired_arenas_.push_back(a);
}

void AddressDirectory::replace_arena_pages_locked(ArenaAlias* a, uint64_t p0, uint64_t p1, uint32_t replacement_id) {
    if (!a || !a->pages || p0 >= p1 || p1 > a->max_pages)
        return;
    // Capture any surviving left/right extents of multi-page objects (both placed ArenaChunks and ArenaAliasRuns)
    // that straddle p0 or p1 BEFORE mutating any page slot.
    bool has_left = false;
    StorageObject left_obj{};
    uint64_t left_lo = 0, left_hi = 0;
    if (p0 > 0) {
        if (const uint32_t lid = a->pages[p0 - 1].load(std::memory_order_relaxed)) {
            if (read_slot_locked(lid, left_obj)) {
                const uint64_t lstart = (left_obj.guest_va - a->base) >> kPageShift;
                const uint64_t lend = (left_obj.guest_va + left_obj.bytes - a->base) >> kPageShift;
                if (lend > p0 && lstart < p0) {
                    has_left = true;
                    left_lo = lstart;
                    left_hi = p0;
                }
            }
        }
    }
    bool has_right = false;
    StorageObject right_obj{};
    uint64_t right_lo = 0, right_hi = 0;
    if (p1 < a->max_pages) {
        if (const uint32_t rid = a->pages[p1].load(std::memory_order_relaxed)) {
            if (read_slot_locked(rid, right_obj)) {
                const uint64_t rstart = (right_obj.guest_va - a->base) >> kPageShift;
                const uint64_t rend = (right_obj.guest_va + right_obj.bytes - a->base) >> kPageShift;
                if (rstart < p1 && rend > p1) {
                    has_right = true;
                    right_lo = p1;
                    right_hi = std::min(a->max_pages, rend);
                }
            }
        }
    }

    auto install_range = [&](uint64_t lo, uint64_t hi, uint32_t new_id) HOST_REQUIRES(write_mu_) {
        for (uint64_t p = lo; p < hi; ++p) {
            if (const uint32_t old = a->pages[p].exchange(new_id, std::memory_order_acq_rel)) {
                auto it = a->slot_refs.find(old);
                if (it != a->slot_refs.end() && --it->second == 0) {
                    a->slot_refs.erase(it);
                    free_slot_locked(old);
                }
            }
        }
        if (new_id)
            a->slot_refs[new_id] = static_cast<uint32_t>(hi - lo);
    };

    auto shrink_tail = [&](bool active, StorageObject tmpl, uint64_t lo, uint64_t hi) HOST_REQUIRES(write_mu_) {
        if (!active || lo >= hi)
            return;
        const uint64_t old_va = tmpl.guest_va;
        const uint64_t new_va = a->base + (lo << kPageShift);
        const uint64_t delta = new_va >= old_va ? (new_va - old_va) : 0;
        tmpl.guest_va = new_va;
        tmpl.bytes = (hi - lo) << kPageShift;
        tmpl.backing_bytes = 0;
        if (tmpl.buffer != VK_NULL_HANDLE)
            tmpl.buffer_offset += delta;
        if (tmpl.device_address)
            tmpl.device_address += delta;
        const uint32_t nid = alloc_slot_locked(tmpl);
        if (!nid)
            return;
        install_range(lo, hi, nid);
    };

    // Shrink surviving tails FIRST so no page outside [p0, p1) ever claims a cleared/replaced hole.
    shrink_tail(has_left, left_obj, left_lo, left_hi);
    shrink_tail(has_right, right_obj, right_lo, right_hi);
    install_range(p0, p1, replacement_id);
}

void AddressDirectory::add_arena_alias_range(uint64_t gpu_base, uint64_t size, uint64_t cpu_base, RegionState* rs) {
    host::os::CheckedLockGuard lk(write_mu_);
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0; i < kMaxArenaAliases; ++i) {
        ArenaAlias* cur = arena_slots_[i].load(std::memory_order_relaxed);
        if (cur && cur->base == gpu_base) {
            slot = i;
            break;
        }
        if (slot == UINT32_MAX && !cur)
            slot = i;
    }
    if (slot == UINT32_MAX)
        return;

    auto* fresh = new ArenaAlias{};
    fresh->base = gpu_base;
    fresh->end = gpu_base + size;
    fresh->cpu_base = cpu_base;
    fresh->cpu_end = cpu_base ? cpu_base + size : 0;
    const uint64_t npages = (size + kPageBytes - 1) >> kPageShift;
    if (npages) {
        fresh->pages = static_cast<std::atomic<uint32_t>*>(os::map_zeroed(npages * sizeof(std::atomic<uint32_t>)));
        fresh->max_pages = fresh->pages ? npages : 0;
    }
    fresh->rs = rs;

    ArenaAlias* old = arena_slots_[slot].exchange(fresh, std::memory_order_acq_rel);
    arena_active_mask_.fetch_or(1u << slot, std::memory_order_release);
    if (old)
        retire_arena_locked(old);
}

void AddressDirectory::remove_arena_alias_range(uint64_t gpu_base) {
    host::os::CheckedLockGuard lk(write_mu_);
    for (uint32_t i = 0; i < kMaxArenaAliases; ++i) {
        ArenaAlias* a = arena_slots_[i].load(std::memory_order_relaxed);
        if (!a || a->base != gpu_base)
            continue;
        arena_active_mask_.fetch_and(~(1u << i), std::memory_order_acq_rel);
        arena_slots_[i].store(nullptr, std::memory_order_release);
        retire_arena_locked(a);
        break;
    }
}

void AddressDirectory::register_arena_object(const StorageObject& in_obj) {
    host::os::CheckedLockGuard lk(write_mu_);
    if (!in_obj.bytes)
        return;
    uint64_t gpu_va = in_obj.guest_va;
    ArenaAlias* a = find_arena_locked(gpu_va);
    if (!a)
        return;
    const uint64_t base = a->base;
    const uint64_t end = a->end;
    const uint64_t obj_va = gpu_va & ~(kPageBytes - 1);
    const uint64_t obj_bytes = (in_obj.bytes + kPageBytes - 1) & ~(kPageBytes - 1);
    if (obj_va < base || obj_bytes > end - obj_va)
        return;
    const uint64_t p0 = (obj_va - base) >> kPageShift;
    const uint64_t p1 = p0 + (obj_bytes >> kPageShift);
    if (p1 > a->max_pages)
        return;

    StorageObject obj = in_obj;
    obj.guest_va = obj_va;
    obj.bytes = obj_bytes;
    if (obj.kind == StorageKind::ArenaChunk || obj.kind == StorageKind::SubpagePage)
        obj.is_placed_chunk = true;
    if (!obj.rs)
        obj.rs = a->rs;
    const uint32_t id = alloc_slot_locked(obj);
    if (!id)
        return;
    replace_arena_pages_locked(a, p0, p1, id);
}

void AddressDirectory::unregister_arena_range(uint64_t gpu_va, uint64_t bytes) {
    host::os::CheckedLockGuard lk(write_mu_);
    if (!bytes)
        return;
    ArenaAlias* a = find_arena_locked(gpu_va);
    if (!a)
        return;
    const uint64_t base = a->base;
    const uint64_t end = a->end;
    const uint64_t lo = gpu_va & ~(kPageBytes - 1);
    const uint64_t hi = std::min(end, (gpu_va + bytes + kPageBytes - 1) & ~(kPageBytes - 1));
    if (lo >= hi)
        return;
    const uint64_t p0 = (lo - base) >> kPageShift;
    const uint64_t p1 = std::min(a->max_pages, (hi - base) >> kPageShift);
    replace_arena_pages_locked(a, p0, p1, 0);
}

void AddressDirectory::unregister_arena_mapped_pages(uint64_t gpu_va, uint64_t pages) {
    host::os::CheckedLockGuard lk(write_mu_);
    if (!pages)
        return;
    ArenaAlias* a = find_arena_locked(gpu_va);
    if (!a)
        return;
    const uint64_t base = a->base;
    const uint64_t p0 = (gpu_va - base) >> kPageShift;
    const uint64_t p1 = std::min(a->max_pages, p0 + pages);
    // Symmetric with register_arena_mapped_run: placed ArenaChunks / SubpagePages are owned synchronously by
    // stream.place_resource / stream.pool_free_provenance (unregister_arena_range). A stale FIFO unmap arriving
    // later via memPageCommandQueue_Apply must never punch a hole in a re-placed chunk.
    uint64_t cur = p0;
    while (cur < p1) {
        while (cur < p1) {
            const uint32_t existing = a->pages[cur].load(std::memory_order_relaxed);
            if (!existing) {
                ++cur;
                continue;
            }
            StorageObject ex{};
            if (read_slot_locked(existing, ex) && ex.is_placed_chunk) {
                ++cur;
                continue;
            }
            break;
        }
        if (cur >= p1)
            break;
        uint64_t run_end = cur;
        while (run_end < p1) {
            const uint32_t existing = a->pages[run_end].load(std::memory_order_relaxed);
            if (!existing)
                break;
            StorageObject ex{};
            if (read_slot_locked(existing, ex) && ex.is_placed_chunk)
                break;
            ++run_end;
        }
        replace_arena_pages_locked(a, cur, run_end, 0);
        cur = run_end;
    }
}

bool AddressDirectory::lookup_arena(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept {
    uint32_t mask = arena_active_mask_.load(std::memory_order_acquire);
    while (mask) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= mask - 1;
        const ArenaAlias* a = arena_slots_[i].load(std::memory_order_acquire);
        if (!a || !a->pages || !a->base || va < a->base || va >= a->end)
            continue;
        const uint64_t page = (va - a->base) >> kPageShift;
        if (page >= a->max_pages)
            return false;
        const uint32_t id = a->pages[page].load(std::memory_order_acquire);
        if (!id)
            return false;
        StorageObject tmp{};
        if (read_slot(id, tmp) && span_inside(va, length, tmp.guest_va, tmp.bytes, out_cross)) {
            out = tmp;
            return true;
        }
        return false;
    }
    return false;
}

// ---- HostHeap block table
void AddressDirectory::set_host_heap_range(uint64_t base, uint64_t size, uint64_t block_shift) {
    host::os::CheckedLockGuard lk(write_mu_);
    host_heap_block_shift_.store(static_cast<uint32_t>(block_shift), std::memory_order_relaxed);
    host_heap_end_.store(base + size, std::memory_order_relaxed);
    host_heap_base_.store(base, std::memory_order_release);
}

void AddressDirectory::register_host_heap_block(const StorageObject& obj) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t base = host_heap_base_.load(std::memory_order_relaxed);
    const uint32_t shift = host_heap_block_shift_.load(std::memory_order_relaxed);
    if (!base || obj.guest_va < base || !obj.bytes)
        return;
    const uint64_t b0 = (obj.guest_va - base) >> shift;
    const uint64_t b1 = (obj.guest_va + obj.bytes - 1 - base) >> shift;
    if (b1 >= kMaxHostHeapBlocks)
        return;
    const uint32_t id = alloc_slot_locked(obj);
    for (uint64_t b = b0; b <= b1; ++b)
        host_heap_blocks_[b].store(id, std::memory_order_release);
}

void AddressDirectory::unregister_host_heap_block(uint64_t guest_va, uint64_t bytes) {
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t base = host_heap_base_.load(std::memory_order_relaxed);
    const uint32_t shift = host_heap_block_shift_.load(std::memory_order_relaxed);
    if (!base || guest_va < base || !bytes)
        return;
    const uint64_t b0 = (guest_va - base) >> shift;
    const uint64_t b1 = std::min<uint64_t>(kMaxHostHeapBlocks - 1, (guest_va + bytes - 1 - base) >> shift);
    uint32_t freed_id = 0;
    for (uint64_t b = b0; b <= b1; ++b) {
        const uint32_t prev = host_heap_blocks_[b].exchange(0, std::memory_order_acq_rel);
        if (prev && !freed_id)
            freed_id = prev;
    }
    if (freed_id)
        free_slot_locked(freed_id);
}

void AddressDirectory::clear_host_heap() {
    host::os::CheckedLockGuard lk(write_mu_);
    host_heap_base_.store(0, std::memory_order_release);
    host_heap_end_.store(0, std::memory_order_release);
    std::vector<uint32_t> unique_ids;
    for (auto& b : host_heap_blocks_) {
        if (const uint32_t prev = b.exchange(0, std::memory_order_acq_rel)) {
            if (std::find(unique_ids.begin(), unique_ids.end(), prev) == unique_ids.end())
                unique_ids.push_back(prev);
        }
    }
    for (uint32_t id : unique_ids)
        free_slot_locked(id);
}

bool AddressDirectory::lookup_host_heap(uint64_t va, uint64_t length, StorageObject& out,
                                        bool* out_cross) const noexcept {
    const uint64_t base = host_heap_base_.load(std::memory_order_acquire);
    const uint64_t end = host_heap_end_.load(std::memory_order_relaxed);
    if (!base || va < base || va >= end)
        return false;
    const uint32_t shift = host_heap_block_shift_.load(std::memory_order_relaxed);
    const uint64_t b = (va - base) >> shift;
    if (b >= kMaxHostHeapBlocks)
        return false;
    const uint32_t id = host_heap_blocks_[b].load(std::memory_order_acquire);
    if (!id)
        return false;
    StorageObject tmp{};
    if (read_slot(id, tmp) && span_inside(va, length, tmp.guest_va, tmp.bytes, out_cross)) {
        out = tmp;
        return true;
    }
    return false;
}

// ---- General sorted table
void AddressDirectory::upsert_general(const StorageObject& obj) {
    if (!general_entries_ || !obj.bytes)
        return;
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = general_seq_.load(std::memory_order_relaxed);
    general_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t n = std::min<uint32_t>(general_count_.load(std::memory_order_relaxed), kMaxGeneralEntries);
    // Find insertion point sorted by (guest_va asc, bytes desc).
    uint32_t pos = 0;
    bool exact = false;
    while (pos < n) {
        StorageObject e{};
        general_entries_[pos].load(e);
        if (e.guest_va == obj.guest_va && e.bytes == obj.bytes && e.buffer == obj.buffer &&
            e.device_address == obj.device_address && e.holder == obj.holder) {
            StorageObject updated = obj;
            updated.ref_count = e.ref_count + 1;
            general_entries_[pos].store(updated);
            exact = true;
            break;
        }
        if (e.guest_va == obj.guest_va && e.bytes == obj.bytes && e.kind == obj.kind && e.holder == obj.holder) {
            StorageObject updated = obj;
            updated.ref_count = 1;
            general_entries_[pos].store(updated);
            exact = true;
            break;
        }
        if (e.guest_va > obj.guest_va || (e.guest_va == obj.guest_va && e.bytes < obj.bytes))
            break;
        ++pos;
    }
    if (!exact && n < kMaxGeneralEntries) {
        for (uint32_t i = n; i > pos; --i)
            general_entries_[i].copy_from(general_entries_[i - 1]);
        StorageObject ins = obj;
        ins.ref_count = 1;
        general_entries_[pos].store(ins);
        general_count_.store(n + 1, std::memory_order_relaxed);
    }
    const uint64_t cur_max = general_max_span_.load(std::memory_order_relaxed);
    const uint64_t eff_bytes = obj.backing_bytes ? std::max(obj.bytes, obj.backing_bytes) : obj.bytes;
    if (eff_bytes > cur_max)
        general_max_span_.store(eff_bytes, std::memory_order_relaxed);

    general_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::remove_general(uint64_t guest_va, uint64_t bytes) {
    if (!general_entries_)
        return;
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = general_seq_.load(std::memory_order_relaxed);
    general_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t n = std::min<uint32_t>(general_count_.load(std::memory_order_relaxed), kMaxGeneralEntries);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        general_entries_[i].load(e);
        const bool match = (e.guest_va == guest_va && (bytes == 0 || e.bytes == bytes));
        if (match && bytes != 0 && e.ref_count > 1) {
            --e.ref_count;
            general_entries_[w].store(e);
            ++w;
        } else if (!match) {
            if (w != i)
                general_entries_[w].copy_from(general_entries_[i]);
            ++w;
        }
    }
    general_count_.store(w, std::memory_order_relaxed);
    general_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::remove_general_overlapping(uint64_t lo, uint64_t hi) {
    if (!general_entries_ || lo >= hi)
        return;
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = general_seq_.load(std::memory_order_relaxed);
    general_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t n = std::min<uint32_t>(general_count_.load(std::memory_order_relaxed), kMaxGeneralEntries);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        general_entries_[i].load(e);
        const uint64_t elo = e.guest_va;
        const uint64_t ehi = elo + e.bytes;
        if (!(elo < hi && lo < ehi)) {
            if (w != i)
                general_entries_[w].copy_from(general_entries_[i]);
            ++w;
        }
    }
    general_count_.store(w, std::memory_order_relaxed);
    general_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::remove_general_by_holder(void* holder) {
    if (!general_entries_ || !holder)
        return;
    host::os::CheckedLockGuard lk(write_mu_);
    const uint64_t prev = general_seq_.load(std::memory_order_relaxed);
    general_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    const uint32_t n = std::min<uint32_t>(general_count_.load(std::memory_order_relaxed), kMaxGeneralEntries);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        general_entries_[i].load(e);
        if (e.holder != holder) {
            if (w != i)
                general_entries_[w].copy_from(general_entries_[i]);
            ++w;
        }
    }
    general_count_.store(w, std::memory_order_relaxed);
    general_seq_.store(prev + 2, std::memory_order_release);
}

void AddressDirectory::carve_general_non_holder(uint64_t lo, uint64_t hi) {
    if (!general_entries_ || lo >= hi)
        return;
    host::os::CheckedLockGuard lk(write_mu_);
    const uint32_t n = std::min<uint32_t>(general_count_.load(std::memory_order_relaxed), kMaxGeneralEntries);
    bool any_overlap = false;
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        general_entries_[i].load(e);
        if (e.holder == nullptr && e.kind == StorageKind::ResourceHeap && e.guest_va < hi &&
            lo < e.guest_va + e.bytes) {
            any_overlap = true;
            break;
        }
    }
    if (!any_overlap)
        return;

    std::vector<StorageObject> rebuilt;
    rebuilt.reserve(n + 2);
    for (uint32_t i = 0; i < n; ++i) {
        StorageObject e{};
        general_entries_[i].load(e);
        const uint64_t elo = e.guest_va;
        const uint64_t ehi = elo + e.bytes;
        if (e.holder == nullptr && e.kind == StorageKind::ResourceHeap && elo < hi && lo < ehi) {
            if (elo < lo) {
                StorageObject left = e;
                left.bytes = lo - elo;
                left.backing_bytes = 0;
                left.ref_count = 1;
                rebuilt.push_back(left);
            }
            if (hi < ehi) {
                StorageObject right = e;
                const uint64_t shift = hi - elo;
                right.guest_va = hi;
                right.bytes = ehi - hi;
                right.backing_bytes = 0;
                right.buffer_offset = e.buffer_offset + shift;
                right.device_address = e.device_address + shift;
                right.ref_count = 1;
                rebuilt.push_back(right);
            }
        } else {
            rebuilt.push_back(e);
        }
    }
    std::stable_sort(rebuilt.begin(), rebuilt.end(), [](const StorageObject& a, const StorageObject& b) {
        if (a.guest_va != b.guest_va)
            return a.guest_va < b.guest_va;
        return a.bytes > b.bytes;
    });
    rebuilt.erase(std::unique(rebuilt.begin(), rebuilt.end(),
                              [](const StorageObject& a, const StorageObject& b) {
                                  return a.holder == nullptr && b.holder == nullptr &&
                                         a.kind == StorageKind::ResourceHeap && b.kind == StorageKind::ResourceHeap &&
                                         a.guest_va == b.guest_va && a.bytes == b.bytes && a.buffer == b.buffer;
                              }),
                  rebuilt.end());
    const uint32_t out_n = std::min<uint32_t>(static_cast<uint32_t>(rebuilt.size()), kMaxGeneralEntries);

    const uint64_t prev = general_seq_.load(std::memory_order_relaxed);
    general_seq_.store(prev + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    for (uint32_t i = 0; i < out_n; ++i)
        general_entries_[i].store(rebuilt[i]);
    general_count_.store(out_n, std::memory_order_relaxed);
    general_seq_.store(prev + 2, std::memory_order_release);
}

bool AddressDirectory::lookup_general(uint64_t va, uint64_t length, StorageObject& out,
                                      bool* out_cross) const noexcept {
    if (!general_entries_)
        return false;
    for (;;) {
        const uint64_t s0 = general_seq_.load(std::memory_order_acquire);
        if (__builtin_expect(s0 & 1u, 0)) {
            cpu_pause();
            continue;
        }
        const uint32_t n = std::min<uint32_t>(general_count_.load(std::memory_order_relaxed), kMaxGeneralEntries);
        bool found = false;
        bool crossed = false;
        StorageObject hit{};
        if (n > 0) {
            // Binary search for first entry with guest_va > va.
            uint32_t lo = 0, hi = n;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                if (general_entries_[mid].guest_va_relaxed() <= va)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            // Scan backwards from lo - 1 while entries can cover va (handles nested/overlapping entries, e.g.
            // per-resource imports over copy-tier Slot 2 or LegacyImport pieces).
            const uint64_t max_span = general_max_span_.load(std::memory_order_relaxed);
            for (uint32_t idx = lo; idx > 0;) {
                --idx;
                uint64_t gva = 0, bytes = 0, backing = 0;
                general_entries_[idx].load_va_bytes_backing_relaxed(gva, bytes, backing);
                const uint64_t cover_bytes = backing ? backing : bytes;
                const bool in_logical = va >= gva && va - gva < bytes;
                if (in_logical && span_inside(va, length, gva, cover_bytes, &crossed)) {
                    StorageObject e{};
                    general_entries_[idx].load(e);
                    // Prefer LegacyImport / ResourceImport (holder != nullptr) over mirror if both overlap on
                    // copy-tier Slot 2 (matches old shared_pages priority).
                    if (!found || (e.holder != nullptr && hit.holder == nullptr)) {
                        hit = e;
                        found = true;
                        if (hit.holder != nullptr)
                            break;
                    }
                }
                if (max_span && gva <= UINT64_MAX - max_span && gva + max_span < va)
                    break;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = general_seq_.load(std::memory_order_relaxed);
        if (__builtin_expect(s0 == s1, 1)) {
            if (found) {
                out = hit;
                return true;
            }
            if (crossed && out_cross)
                *out_cross = true;
            return false;
        }
        cpu_pause();
    }
}

// ---- Top-level lock-free lookup
bool AddressDirectory::lookup(uint64_t va, uint64_t length, StorageObject& out, bool* out_cross) const noexcept {
    if (out_cross)
        *out_cross = false;
    if (!va || length > UINT64_MAX - va)
        return false;

    // 1. FrameArena (A..E, Low4G)
    const uint64_t f_lo = frame_base_.load(std::memory_order_acquire);
    if (f_lo && va >= f_lo && va < frame_end_.load(std::memory_order_acquire)) {
        if (lookup_frame(va, length, out, out_cross))
            return true;
    }

    // 2. Slot 2 ResourceHeap (placed whole-pool or 64 MiB demand chunks)
    const uint64_t s2_lo = slot2_base_.load(std::memory_order_acquire);
    if (s2_lo && va >= s2_lo && va < slot2_end_.load(std::memory_order_relaxed)) {
        if (lookup_slot2(va, length, out, out_cross))
            return true;
        // If Slot 2 is placed whole or demand-backed, an uncommitted chunk is unowned (do not fall through).
        if (slot2_whole_slot_.load(std::memory_order_acquire) != 0 || slot2_demand_.load(std::memory_order_acquire))
            return false;
    }

    // 3. Streaming Arena GPU Alias (64 KiB page table)
    if (arena_active_mask_.load(std::memory_order_acquire) != 0) {
        if (lookup_arena(va, length, out, out_cross))
            return true;
        if (out_cross && *out_cross)
            return false;
    }

    // 4. HostHeap block table (P2)
    const uint64_t h_lo = host_heap_base_.load(std::memory_order_acquire);
    if (h_lo && va >= h_lo && va < host_heap_end_.load(std::memory_order_relaxed))
        return lookup_host_heap(va, length, out, out_cross);

    // 5. General sorted table (CommittedBuffer, DescriptorHeap, VideoOnly, UncachedBlock, copy-tier Slot 2, P1 Legacy)
    return lookup_general(va, length, out, out_cross);
}

uint64_t AddressDirectory::bytes_to_object_end(uint64_t va) const noexcept {
    StorageObject obj{};
    if (!lookup(va, 1, obj))
        return 0;
    return (obj.guest_va + obj.bytes) - va;
}

} // namespace host::gfx::memory
