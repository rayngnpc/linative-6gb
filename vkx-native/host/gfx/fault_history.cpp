#include "gfx/fault_history.h"

#include <algorithm>
#include <cstring>

#include "gfx/cmd_recorder.h"
#include "gfx/gfx_abi.h"

namespace host::gfx {

namespace {

const char* owner_kind_name(OwnerKind k) noexcept {
    switch (k) {
    case OwnerKind::Buffer:
        return "BUFFER";
    case OwnerKind::Image:
        return "IMAGE";
    case OwnerKind::HostFixed:
        return "HOST";
    case OwnerKind::DriverBind:
        return "DRIVER";
    }
    return "?";
}

const char* owner_state_name(OwnerState s) noexcept {
    switch (s) {
    case OwnerState::Live:
        return "LIVE";
    case OwnerState::GuestUnmapped:
        return "GUEST_UNMAPPED";
    case OwnerState::Retired:
        return "RETIRED";
    }
    return "?";
}

bool ranges_overlap(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) noexcept {
    return a_lo < b_hi && b_lo < a_hi;
}

template <typename T> void resize_ring(std::vector<T>& ring, size_t& cap, size_t& head, size_t& count, size_t new_cap) {
    if (cap == new_cap && ring.size() == new_cap)
        return;
    std::vector<T> next(new_cap);
    const size_t old_cap = cap;
    const size_t keep = std::min(count, new_cap);
    const size_t start = count < old_cap ? 0 : head;
    const size_t skip = count - keep;
    for (size_t i = 0; i < keep; ++i)
        next[i] = std::move(ring[(start + skip + i) % old_cap]);
    ring.swap(next);
    cap = new_cap;
    count = keep;
    head = keep % new_cap;
}

} // namespace

FaultHistory::FaultHistory() {
    retired_owners_cap_ = kCompactRetiredOwnersCap;
    retired_desc_cap_ = kCompactRetiredDescCap;
    bindings_cap_ = kCompactDriverBindingsCap;
    retired_owners_.resize(retired_owners_cap_);
    retired_desc_.resize(retired_desc_cap_);
    bindings_.resize(bindings_cap_);
}

void FaultHistory::configure(const FaultHistoryConfig& cfg) {
    configure_detailed(cfg.detailed());
    enabled_.store(cfg.enabled(), std::memory_order_release);
    stop_on_premature_retire_.store(cfg.stop_premature, std::memory_order_release);
}

void FaultHistory::configure_detailed(bool on) {
    std::lock_guard<std::mutex> lk(mutex_);
    detailed_.store(on, std::memory_order_release);
    if (on)
        enabled_.store(true, std::memory_order_release);
    resize_ring(retired_owners_, retired_owners_cap_, retired_owners_head_, retired_owners_count_,
                on ? kRetiredOwnersCap : kCompactRetiredOwnersCap);
    resize_ring(retired_desc_, retired_desc_cap_, retired_desc_head_, retired_desc_count_,
                on ? kRetiredDescCap : kCompactRetiredDescCap);
    resize_ring(bindings_, bindings_cap_, bindings_head_, bindings_count_,
                on ? kDriverBindingsCap : kCompactDriverBindingsCap);
    if (!on) {
        va_history_.clear();
        va_history_by_seq_.clear();
    }
}

size_t FaultHistory::ring_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mutex_);
    return retired_owners_cap_ * sizeof(RangeOwnerRecord) + retired_desc_cap_ * sizeof(DescriptorSlotRecord) +
           bindings_cap_ * sizeof(DriverBindingEvent);
}

void FaultHistory::set_purpose(char (&dst)[64], const char* src) noexcept {
    if (!src || !*src) {
        dst[0] = '\0';
        return;
    }
    std::snprintf(dst, sizeof dst, "%s", src);
}

void FaultHistory::update_last_use(RangeOwnerRecord& rec, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket,
                                   uint32_t rec_id, const char* op) noexcept {
    if (vk_queue < kFaultMaxQueues && vk_serial > rec.last_use_serial[vk_queue])
        rec.last_use_serial[vk_queue] = vk_serial;
    // Track the most recently submitted use for display; cross-queue serials live on independent clocks so compare
    // by global submission ticket first, falling back to vk_serial only within the same ticket/queue.
    LastUse& lu = rec.last_use;
    if (lu.vk_serial == 0 || ticket > lu.ticket ||
        (ticket == lu.ticket && (vk_queue != lu.vk_queue || vk_serial >= lu.vk_serial))) {
        lu.vk_queue = vk_queue;
        lu.vk_serial = vk_serial;
        lu.ticket = ticket;
        lu.rec_id = rec_id;
        lu.op = op;
    }
}

void FaultHistory::push_retired_owner_locked(RangeOwnerRecord&& rec) {
    retired_owners_[retired_owners_head_] = std::move(rec);
    retired_owners_head_ = (retired_owners_head_ + 1) % retired_owners_cap_;
    if (retired_owners_count_ < retired_owners_cap_)
        ++retired_owners_count_;
}

void FaultHistory::push_retired_desc_locked(DescriptorSlotRecord&& rec) {
    retired_desc_[retired_desc_head_] = std::move(rec);
    retired_desc_head_ = (retired_desc_head_ + 1) % retired_desc_cap_;
    if (retired_desc_count_ < retired_desc_cap_)
        ++retired_desc_count_;
}

void FaultHistory::push_driver_binding_locked(const DriverBindingEvent& ev) {
    bindings_[bindings_head_] = ev;
    bindings_head_ = (bindings_head_ + 1) % bindings_cap_;
    if (bindings_count_ < bindings_cap_)
        ++bindings_count_;
    if (detailed_.load(std::memory_order_relaxed))
        note_va_history_locked(ev);
}

void FaultHistory::note_va_history_locked(const DriverBindingEvent& ev) {
    const bool is_bind = ev.binding_type == uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
    const bool is_unbind = ev.binding_type == uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
    if (!is_bind && !is_unbind)
        return;
    const VaKey key{ev.base, ev.object_type};
    auto [it, inserted] = va_history_.try_emplace(key);
    VaRangeRecord& r = it->second;
    if (!inserted) {
        va_history_by_seq_.erase(std::max(r.bind.seq, r.unbind.seq));
    }
    if (is_bind || inserted) {
        // A new occupant of the range: forget the previous one's owner and unbind.
        const VaRangeRecord fresh{};
        r = fresh;
        r.base = ev.base;
        r.object_type = ev.object_type;
    }
    r.size = ev.size;
    r.handle = ev.handle;
    const BindingStamp stamp{ev.seq, ev.q0_submitted, ev.q0_completed, ev.enqueued_ticket, ev.completed_ticket};
    if (is_bind)
        r.bind = stamp;
    else
        r.unbind = stamp;
    va_history_by_seq_.emplace(ev.seq, key);
    while (va_history_.size() > kVaHistoryCap && !va_history_by_seq_.empty()) {
        const auto oldest = va_history_by_seq_.begin();
        va_history_.erase(oldest->second);
        va_history_by_seq_.erase(oldest);
        ++va_history_evicted_;
    }
}

void FaultHistory::note_va_owner_locked(uint64_t base, uint32_t object_type, const RangeOwnerRecord& owner) {
    auto it = va_history_.find(VaKey{base, object_type});
    if (it == va_history_.end())
        return;
    VaRangeRecord& r = it->second;
    r.owner_alloc_gen = owner.alloc_gen;
    r.image_id = owner.image_id;
    r.width = owner.width;
    r.height = owner.height;
    r.dxgi_format = owner.dxgi_format;
    r.rt_pool = owner.rt_pool;
    r.sparse = owner.sparse;
    std::memcpy(r.purpose, owner.purpose, sizeof r.purpose);
}

uint32_t FaultHistory::first_pending_use_queue(const RangeOwnerRecord& rec) noexcept {
    if (rec.state != OwnerState::Retired)
        return UINT32_MAX;
    const uint32_t n = std::min(rec.at_retire.queue_count, kFaultMaxQueues);
    for (uint32_t q = 0; q < n; ++q) {
        if (rec.last_use_serial[q] > 0 && rec.last_use_serial[q] > rec.at_retire.completed[q])
            return q;
    }
    return UINT32_MAX;
}

bool FaultHistory::is_premature_retire(const RangeOwnerRecord& rec) noexcept {
    return first_pending_use_queue(rec) != UINT32_MAX;
}

std::string FaultHistory::format_queues(const QueueSnapshot& q) {
    char buf[256];
    int pos = std::snprintf(buf, sizeof buf, "ticket=%llu/%llu", static_cast<unsigned long long>(q.completed_ticket),
                            static_cast<unsigned long long>(q.enqueued_ticket));
    const uint32_t n = std::min(q.queue_count, kFaultMaxQueues);
    for (uint32_t i = 0; i < n && pos > 0 && size_t(pos) < sizeof buf; ++i) {
        if (q.submitted[i] == 0 && q.completed[i] == 0 && i > 0)
            continue;
        pos += std::snprintf(buf + pos, sizeof buf - size_t(pos), " q%u=%llu/%llu", i,
                             static_cast<unsigned long long>(q.completed[i]),
                             static_cast<unsigned long long>(q.submitted[i]));
    }
    return buf;
}

void FaultHistory::check_premature_retire_and_report(const RangeOwnerRecord& rec, const QueueSnapshot& at_retire) {
    const uint32_t lq = first_pending_use_queue(rec);
    if (lq == UINT32_MAX)
        return;
    premature_retires_.fetch_add(1, std::memory_order_relaxed);
    if (!stop_on_premature_retire_.load(std::memory_order_acquire))
        return;
    char msg[512];
    const uint64_t pending_serial = rec.last_use_serial[lq];
    std::snprintf(
        msg, sizeof msg,
        "premature retirement of %s '%s' (gen=%llu dev=[0x%llx..0x%llx) guest=[0x%llx..0x%llx)): "
        "q%u vk_serial=%llu still pending at retire (q%u_completed=%llu, latest=q%u:%llu ticket=%llu rec=%u %s, %s)",
        owner_kind_name(rec.kind), rec.purpose[0] ? rec.purpose : "?", static_cast<unsigned long long>(rec.alloc_gen),
        static_cast<unsigned long long>(rec.dev_base), static_cast<unsigned long long>(rec.dev_base + rec.dev_size),
        static_cast<unsigned long long>(rec.guest_va), static_cast<unsigned long long>(rec.guest_va + rec.guest_bytes),
        lq, static_cast<unsigned long long>(pending_serial), lq,
        static_cast<unsigned long long>(at_retire.completed[lq]), rec.last_use.vk_queue,
        static_cast<unsigned long long>(rec.last_use.vk_serial), static_cast<unsigned long long>(rec.last_use.ticket),
        rec.last_use.rec_id, rec.last_use.op ? rec.last_use.op : "?", format_queues(at_retire).c_str());
    stop_loudly(msg, 0);
}

RangeOwnerRecord* FaultHistory::find_live_buffer_covering_dev_locked(uint64_t dev_va) {
    auto it = live_buffers_.upper_bound(dev_va);
    RangeOwnerRecord* best = nullptr;
    while (it != live_buffers_.begin()) {
        --it;
        RangeOwnerRecord& r = it->second;
        if (dev_va >= r.dev_base && dev_va < r.dev_base + r.dev_size) {
            if (!best || r.dev_size < best->dev_size || (r.dev_size == best->dev_size && r.alloc_gen > best->alloc_gen))
                best = &r;
        } else if (dev_va >= r.dev_base && (dev_va - r.dev_base) >= max_live_buffer_size_) {
            break;
        }
    }
    return best;
}

RangeOwnerRecord* FaultHistory::find_live_buffer_exact_dev_locked(uint64_t dev_base, uint64_t dev_size) {
    auto [lo, hi] = live_buffers_.equal_range(dev_base);
    RangeOwnerRecord* fallback = nullptr;
    for (auto it = lo; it != hi; ++it) {
        if (dev_size == 0 || it->second.dev_size == dev_size)
            return &it->second;
        fallback = &it->second;
    }
    return fallback;
}

uint64_t FaultHistory::on_map_device(uint64_t dev_base, uint64_t dev_size, uint64_t table_gen,
                                     const QueueSnapshot& queues, const char* purpose_hint) {
    if (__builtin_expect(!enabled(), 1) || !dev_base || !dev_size)
        return 0;
    std::lock_guard<std::mutex> lk(mutex_);
    RangeOwnerRecord rec{};
    rec.alloc_gen = next_alloc_gen_++;
    rec.dev_base = dev_base;
    rec.dev_size = dev_size;
    rec.table_gen_bind = table_gen;
    rec.kind = OwnerKind::Buffer;
    rec.state = OwnerState::Live;
    rec.at_bind = queues;
    set_purpose(rec.purpose, purpose_hint ? purpose_hint : "device_buffer");

    // Correlate with the most recent driver BIND event covering this exact range (if address binding report is on).
    const size_t n = std::min<size_t>(bindings_count_, 64);
    for (size_t k = 0; k < n; ++k) {
        const size_t idx = (bindings_head_ + bindings_cap_ - 1 - k) % bindings_cap_;
        DriverBindingEvent& ev = bindings_[idx];
        if (ev.binding_type != uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT))
            continue;
        if (ev.base == dev_base && ev.size == dev_size) {
            if (ev.object_type == uint32_t(VK_OBJECT_TYPE_BUFFER) && !rec.vk_handle) {
                rec.vk_handle = ev.handle;
                rec.bind_seq = ev.seq;
                ev.owner_alloc_gen = rec.alloc_gen;
            } else if (ev.object_type == uint32_t(VK_OBJECT_TYPE_DEVICE_MEMORY) && !rec.vk_memory) {
                rec.vk_memory = ev.handle;
                if (!rec.bind_seq)
                    rec.bind_seq = ev.seq;
                ev.owner_alloc_gen = rec.alloc_gen;
            }
            if (rec.vk_handle && rec.vk_memory)
                break;
        }
    }

    const uint64_t gen = rec.alloc_gen;
    max_live_buffer_size_ = std::max(max_live_buffer_size_, rec.dev_size);
    live_buffers_.emplace(dev_base, std::move(rec));
    return gen;
}

void FaultHistory::on_unmap_device(uint64_t dev_base, uint64_t dev_size, uint64_t table_gen,
                                   const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1) || !dev_base)
        return;
    RangeOwnerRecord retired{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto [lo, hi] = live_buffers_.equal_range(dev_base);
        auto match = hi;
        for (auto it = lo; it != hi; ++it) {
            if (dev_size == 0 || it->second.dev_size == dev_size) {
                match = it;
                break;
            }
        }
        if (match == hi && lo != hi)
            match = lo;
        if (match != hi) {
            retired = std::move(match->second);
            live_buffers_.erase(match);
            retired.state = OwnerState::Retired;
            retired.table_gen_retire = table_gen;
            retired.at_retire = queues;
            // Remove any leftover game pieces referencing this retired allocation generation.
            for (auto pit = live_game_pieces_.begin(); pit != live_game_pieces_.end();) {
                if (pit->second.alloc_gen == retired.alloc_gen)
                    pit = live_game_pieces_.erase(pit);
                else
                    ++pit;
            }
            RangeOwnerRecord copy = retired;
            push_retired_owner_locked(std::move(copy));
            found = true;
        }
    }
    if (found)
        check_premature_retire_and_report(retired, queues);
}

void FaultHistory::on_map_game(uint64_t game_va, uint64_t bytes, uint64_t dev_va, uint64_t table_gen,
                               const QueueSnapshot& queues, const char* purpose) {
    if (__builtin_expect(!enabled(), 1) || !game_va || !bytes || !dev_va)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    RangeOwnerRecord* owner = find_live_buffer_covering_dev_locked(dev_va);
    if (owner && owner->guest_va != 0 && owner->dev_base == dev_va && owner->dev_size != bytes)
        owner = nullptr; // identity-VA replacement allocation with a different size: track separately
    if (!owner) {
        // Device range wasn't mapped separately (e.g. direct map_game in unit tests): track it under dev_va.
        RangeOwnerRecord rec{};
        rec.alloc_gen = next_alloc_gen_++;
        rec.dev_base = dev_va;
        rec.dev_size = bytes;
        rec.guest_va = game_va;
        rec.guest_bytes = bytes;
        rec.table_gen_bind = table_gen;
        rec.kind = OwnerKind::Buffer;
        rec.state = OwnerState::Live;
        rec.at_bind = queues;
        set_purpose(rec.purpose, purpose ? purpose : "game_range");
        const uint64_t gen = rec.alloc_gen;
        max_live_buffer_size_ = std::max(max_live_buffer_size_, rec.dev_size);
        live_buffers_.emplace(dev_va, std::move(rec));
        live_game_pieces_[game_va] = {game_va + bytes, dev_va, gen, false};
        return;
    }
    const uint64_t dev_off = dev_va - owner->dev_base;
    if (owner->guest_va == 0) {
        owner->guest_va = game_va >= dev_off ? (game_va - dev_off) : game_va;
        owner->guest_bytes = owner->dev_size;
    }
    if (purpose && *purpose && (owner->purpose[0] == '\0' || std::strcmp(owner->purpose, "device_buffer") == 0))
        set_purpose(owner->purpose, purpose);
    owner->state = OwnerState::Live;
    live_game_pieces_[game_va] = {game_va + bytes, owner->dev_base, owner->alloc_gen, false};
}

void FaultHistory::on_unmap_game(uint64_t game_va, uint64_t bytes, uint64_t table_gen, const QueueSnapshot& queues,
                                 uint64_t dev_va) {
    if (__builtin_expect(!enabled(), 1) || !game_va)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto pit = live_game_pieces_.find(game_va);
    const bool piece_matches =
        pit != live_game_pieces_.end() &&
        (!dev_va || (pit->second.dev_base == dev_va && (!bytes || (pit->second.end - game_va) == bytes)));
    if (piece_matches) {
        const uint64_t dev_base = pit->second.dev_base;
        const uint64_t gen = pit->second.alloc_gen;
        pit->second.unmapped = true;

        // If no live game pieces remain on this owner, mark GuestUnmapped (keeping the piece until on_unmap_device so
        // late-submitted recordings touching it before VkBuffer destruction still attribute last_use).
        bool any_piece = false;
        for (const auto& [va, gp] : live_game_pieces_) {
            if (!gp.unmapped && gp.alloc_gen == gen) {
                any_piece = true;
                break;
            }
        }
        if (!any_piece) {
            auto [lo, hi] = live_buffers_.equal_range(dev_base);
            for (auto it = lo; it != hi; ++it) {
                if (it->second.alloc_gen == gen) {
                    it->second.state = OwnerState::GuestUnmapped;
                    it->second.table_gen_unmap = table_gen;
                    it->second.at_guest_unmap = queues;
                    break;
                }
            }
        }
        return;
    }
    if (!dev_va)
        return;
    // A replacement allocation already overwrote `live_game_pieces_[game_va]` (e.g. `import_shared(A)` before
    // `destroy_placed_later(ae_placed)`). Leave the replacement untouched and mark only the retiring owner
    // `GuestUnmapped`.
    const uint64_t active_gen = (pit != live_game_pieces_.end() && !pit->second.unmapped) ? pit->second.alloc_gen : 0;
    auto [lo, hi] = live_buffers_.equal_range(dev_va);
    for (auto it = lo; it != hi; ++it) {
        RangeOwnerRecord& rec = it->second;
        if (rec.state != OwnerState::Live || rec.alloc_gen == active_gen)
            continue;
        if (bytes && rec.dev_size != bytes && rec.guest_bytes != bytes)
            continue;
        rec.state = OwnerState::GuestUnmapped;
        rec.table_gen_unmap = table_gen;
        rec.at_guest_unmap = queues;
        break;
    }
}

uint64_t FaultHistory::on_host_fixed(uint64_t dev_base, uint64_t dev_size, uint64_t vk_handle, uint64_t vk_memory,
                                     const char* purpose, const QueueSnapshot& queues) {
    if (!dev_base || !dev_size)
        return 0;
    std::lock_guard<std::mutex> lk(mutex_);
    // Update existing entry if map_device already registered this exact range.
    if (RangeOwnerRecord* existing = find_live_buffer_exact_dev_locked(dev_base, dev_size)) {
        existing->kind = OwnerKind::HostFixed;
        if (vk_handle)
            existing->vk_handle = vk_handle;
        if (vk_memory)
            existing->vk_memory = vk_memory;
        set_purpose(existing->purpose, purpose);
        return existing->alloc_gen;
    }
    RangeOwnerRecord rec{};
    rec.alloc_gen = next_alloc_gen_++;
    rec.dev_base = dev_base;
    rec.dev_size = dev_size;
    rec.vk_handle = vk_handle;
    rec.vk_memory = vk_memory;
    rec.kind = OwnerKind::HostFixed;
    rec.state = OwnerState::Live;
    rec.at_bind = queues;
    set_purpose(rec.purpose, purpose);
    const uint64_t gen = rec.alloc_gen;
    max_live_buffer_size_ = std::max(max_live_buffer_size_, rec.dev_size);
    live_buffers_.emplace(dev_base, std::move(rec));
    return gen;
}

uint64_t FaultHistory::on_image_create(const ImageCreateInfo& info, uint64_t table_gen, const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1) || !info.image_id)
        return 0;
    std::lock_guard<std::mutex> lk(mutex_);
    RangeOwnerRecord rec{};
    rec.alloc_gen = next_alloc_gen_++;
    rec.image_id = info.image_id;
    rec.dev_size = info.memory_bytes;
    rec.guest_va = info.guest_va;
    rec.guest_bytes = info.guest_bytes;
    rec.vk_handle = info.vk_image;
    rec.vk_memory = info.vk_memory;
    rec.vk_memory_offset = info.vk_memory_offset;
    rec.table_gen_bind = table_gen;
    rec.width = info.width;
    rec.height = info.height;
    rec.depth = info.depth;
    rec.dxgi_format = info.dxgi_format;
    rec.vk_format = info.vk_format;
    rec.rt_pool = info.rt_pool;
    rec.sparse = info.sparse;
    rec.kind = OwnerKind::Image;
    rec.state = OwnerState::Live;
    rec.at_bind = queues;
    if (info.purpose && *info.purpose) {
        set_purpose(rec.purpose, info.purpose);
    } else {
        std::snprintf(rec.purpose, sizeof rec.purpose, "Image %ux%ux%u dxgi=%u%s", info.width, info.height, info.depth,
                      info.dxgi_format, info.rt_pool ? " rt_pool" : "");
    }

    // Correlate with any recent driver BIND event for this VkImage or VkDeviceMemory.
    if (info.vk_image || info.vk_memory) {
        const size_t n = std::min<size_t>(bindings_count_, 64);
        for (size_t k = 0; k < n; ++k) {
            const size_t idx = (bindings_head_ + bindings_cap_ - 1 - k) % bindings_cap_;
            DriverBindingEvent& ev = bindings_[idx];
            if (ev.binding_type != uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT))
                continue;
            const bool hit_img =
                info.vk_image && ev.object_type == uint32_t(VK_OBJECT_TYPE_IMAGE) && ev.handle == info.vk_image;
            const bool hit_mem = info.vk_memory && ev.object_type == uint32_t(VK_OBJECT_TYPE_DEVICE_MEMORY) &&
                                 ev.handle == info.vk_memory;
            if (hit_img) {
                rec.dev_base = ev.base;
                rec.dev_size = ev.size;
                rec.bind_seq = ev.seq;
                ev.owner_alloc_gen = rec.alloc_gen;
                break;
            }
            if (hit_mem && !rec.dev_base) {
                rec.dev_base = ev.base + info.vk_memory_offset;
                rec.dev_size = info.memory_bytes ? info.memory_bytes : ev.size;
                rec.bind_seq = ev.seq;
                ev.owner_alloc_gen = rec.alloc_gen;
            }
        }
    }

    if (rec.bind_seq && rec.dev_base && detailed_.load(std::memory_order_relaxed))
        note_va_owner_locked(rec.dev_base, uint32_t(VK_OBJECT_TYPE_IMAGE), rec);
    const uint64_t gen = rec.alloc_gen;
    if (info.vk_image)
        vk_image_to_id_[info.vk_image] = info.image_id;
    live_images_[info.image_id] = std::move(rec);
    return gen;
}

void FaultHistory::on_image_update_guest(uint64_t image_id, uint64_t guest_va, uint64_t guest_bytes,
                                         const char* purpose) {
    if (__builtin_expect(!enabled(), 1) || !image_id)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = live_images_.find(image_id);
    if (it == live_images_.end())
        return;
    if (guest_va)
        it->second.guest_va = guest_va;
    if (guest_bytes)
        it->second.guest_bytes = guest_bytes;
    if (purpose && *purpose)
        set_purpose(it->second.purpose, purpose);
}

void FaultHistory::on_image_retire(uint64_t image_id, uint64_t table_gen, const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1) || !image_id)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = live_images_.find(image_id);
    if (it == live_images_.end())
        return;
    it->second.state = OwnerState::GuestUnmapped;
    it->second.table_gen_unmap = table_gen;
    it->second.at_guest_unmap = queues;
}

void FaultHistory::on_image_destroy(uint64_t image_id, uint64_t table_gen, const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1) || !image_id)
        return;
    RangeOwnerRecord retired{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = live_images_.find(image_id);
        if (it != live_images_.end()) {
            retired = std::move(it->second);
            live_images_.erase(it);
            if (retired.vk_handle)
                vk_image_to_id_.erase(retired.vk_handle);
            retired.state = OwnerState::Retired;
            retired.table_gen_retire = table_gen;
            retired.at_retire = queues;
            RangeOwnerRecord copy = retired;
            push_retired_owner_locked(std::move(copy));
            found = true;
        }
    }
    if (found)
        check_premature_retire_and_report(retired, queues);
}

uint32_t FaultHistory::on_desc_add(uint32_t slot, uint64_t image_id, uint64_t guest_va, uint64_t guest_bytes,
                                   uint64_t vk_image, uint64_t vk_memory, bool storage, uint64_t table_gen,
                                   const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1) || !slot)
        return 0;
    std::lock_guard<std::mutex> lk(mutex_);
    const uint32_t gen = ++desc_gen_[slot];
    DescriptorSlotRecord dr{};
    dr.slot = slot;
    dr.slot_gen = gen;
    dr.image_id = image_id;
    dr.guest_va = guest_va;
    dr.guest_bytes = guest_bytes;
    dr.vk_image = vk_image;
    dr.vk_memory = vk_memory;
    dr.table_gen_bind = table_gen;
    dr.storage = storage;
    dr.live = true;
    dr.at_bind = queues;
    live_desc_[slot] = dr;

    if (image_id) {
        if (auto it = live_images_.find(image_id); it != live_images_.end()) {
            it->second.desc_slot = slot;
            it->second.desc_gen = gen;
            if (guest_va && !it->second.guest_va)
                it->second.guest_va = guest_va;
            if (guest_bytes && !it->second.guest_bytes)
                it->second.guest_bytes = guest_bytes;
        }
    }
    return gen;
}

void FaultHistory::on_desc_release(uint32_t slot, uint64_t after_serial, uint64_t table_gen,
                                   const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1) || !slot)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = live_desc_.find(slot);
    if (it == live_desc_.end())
        return;
    DescriptorSlotRecord dr = std::move(it->second);
    live_desc_.erase(it);
    dr.live = false;
    dr.released_after_serial = after_serial;
    dr.table_gen_release = table_gen;
    dr.at_release = queues;
    push_retired_desc_locked(std::move(dr));
}

void FaultHistory::on_driver_binding(uint64_t base, uint64_t size, uint32_t binding_type, uint32_t flags,
                                     uint32_t object_type, uint64_t handle, const QueueSnapshot& queues) {
    if (__builtin_expect(!enabled(), 1))
        return;
    DriverBindingEvent ev{};
    ev.seq = binding_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    ev.base = base;
    ev.size = size;
    ev.binding_type = binding_type;
    ev.flags = flags;
    ev.object_type = object_type;
    ev.handle = handle;
    ev.enqueued_ticket = queues.enqueued_ticket;
    ev.completed_ticket = queues.completed_ticket;
    ev.q0_submitted = queues.submitted[0];
    ev.q0_completed = queues.completed[0];

    const bool is_bind = binding_type == uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
    const bool is_unbind = binding_type == uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

    std::lock_guard<std::mutex> lk(mutex_);
    const RangeOwnerRecord* owner = nullptr; // what the per-range index names as this range's owner
    // Try to correlate with a live buffer or live image owner (or recently retired owner on UNBIND).
    if (object_type == uint32_t(VK_OBJECT_TYPE_BUFFER) || object_type == uint32_t(VK_OBJECT_TYPE_DEVICE_MEMORY)) {
        if (RangeOwnerRecord* buf = find_live_buffer_exact_dev_locked(base, size)) {
            owner = buf;
            ev.owner_alloc_gen = buf->alloc_gen;
            if (object_type == uint32_t(VK_OBJECT_TYPE_BUFFER))
                buf->vk_handle = handle;
            else
                buf->vk_memory = handle;
            if (is_bind && !buf->bind_seq)
                buf->bind_seq = ev.seq;
            if (is_unbind)
                buf->unbind_seq = ev.seq;
        } else if (is_unbind) {
            const size_t n = std::min<size_t>(retired_owners_count_, 128);
            for (size_t k = 0; k < n; ++k) {
                const size_t idx = (retired_owners_head_ + retired_owners_cap_ - 1 - k) % retired_owners_cap_;
                RangeOwnerRecord& r = retired_owners_[idx];
                if (r.dev_base == base && r.dev_size == size) {
                    owner = &r;
                    ev.owner_alloc_gen = r.alloc_gen;
                    if (object_type == uint32_t(VK_OBJECT_TYPE_BUFFER) && !r.vk_handle)
                        r.vk_handle = handle;
                    if (object_type == uint32_t(VK_OBJECT_TYPE_DEVICE_MEMORY) && !r.vk_memory)
                        r.vk_memory = handle;
                    r.unbind_seq = ev.seq;
                    break;
                }
            }
        }
    }
    if (!ev.owner_alloc_gen && object_type == uint32_t(VK_OBJECT_TYPE_IMAGE) && handle) {
        if (auto it = vk_image_to_id_.find(handle); it != vk_image_to_id_.end()) {
            if (auto iit = live_images_.find(it->second); iit != live_images_.end()) {
                RangeOwnerRecord& im = iit->second;
                owner = &im;
                ev.owner_alloc_gen = im.alloc_gen;
                if (is_bind) {
                    im.dev_base = base;
                    im.dev_size = size;
                    im.bind_seq = ev.seq;
                } else if (is_unbind) {
                    im.unbind_seq = ev.seq;
                }
            }
        } else if (is_unbind) {
            const size_t n = std::min<size_t>(retired_owners_count_, 128);
            for (size_t k = 0; k < n; ++k) {
                const size_t idx = (retired_owners_head_ + retired_owners_cap_ - 1 - k) % retired_owners_cap_;
                RangeOwnerRecord& r = retired_owners_[idx];
                if (r.kind == OwnerKind::Image && r.vk_handle == handle) {
                    owner = &r;
                    ev.owner_alloc_gen = r.alloc_gen;
                    if (!r.dev_base) {
                        r.dev_base = base;
                        r.dev_size = size;
                    }
                    r.unbind_seq = ev.seq;
                    break;
                }
            }
        }
    }

    push_driver_binding_locked(ev);
    if (owner && detailed_.load(std::memory_order_relaxed))
        note_va_owner_locked(base, object_type, *owner);
}

void FaultHistory::note_image_use(uint64_t image_id, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket,
                                  uint32_t rec_id, const char* op) {
    if (__builtin_expect(!enabled(), 1) || !image_id || !vk_serial)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    if (auto it = live_images_.find(image_id); it != live_images_.end())
        update_last_use(it->second, vk_queue, vk_serial, ticket, rec_id, op);
}

void FaultHistory::note_guest_use(uint64_t guest_va, uint64_t bytes, uint32_t vk_queue, uint64_t vk_serial,
                                  uint64_t ticket, uint32_t rec_id, const char* op) {
    if (__builtin_expect(!enabled(), 1) || !guest_va || !vk_serial)
        return;
    const uint64_t hi = guest_va + std::max<uint64_t>(bytes, 1);
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = live_game_pieces_.upper_bound(guest_va);
    if (it != live_game_pieces_.begin()) {
        --it;
        if (it->first < hi && it->second.end > guest_va) {
            auto [blo, bhi] = live_buffers_.equal_range(it->second.dev_base);
            for (auto bit = blo; bit != bhi; ++bit) {
                if (bit->second.alloc_gen == it->second.alloc_gen) {
                    update_last_use(bit->second, vk_queue, vk_serial, ticket, rec_id, op);
                    return;
                }
            }
        }
    }
}

void FaultHistory::note_device_use(uint64_t dev_va, uint64_t bytes, uint32_t vk_queue, uint64_t vk_serial,
                                   uint64_t ticket, uint32_t rec_id, const char* op) {
    if (__builtin_expect(!enabled(), 1) || !dev_va || !vk_serial)
        return;
    (void)bytes;
    std::lock_guard<std::mutex> lk(mutex_);
    if (RangeOwnerRecord* buf = find_live_buffer_covering_dev_locked(dev_va))
        update_last_use(*buf, vk_queue, vk_serial, ticket, rec_id, op);
}

void FaultHistory::note_device_uses(const DeviceUse* uses, size_t count, uint32_t vk_queue, uint64_t vk_serial,
                                    uint64_t ticket, uint32_t rec_id) {
    if (__builtin_expect(!enabled(), 1) || !uses || !count || !vk_serial)
        return;
    std::lock_guard<std::mutex> lk(mutex_);
    for (size_t i = 0; i < count; ++i) {
        if (!uses[i].dev_va)
            continue;
        if (RangeOwnerRecord* buf = find_live_buffer_covering_dev_locked(uses[i].dev_va))
            update_last_use(*buf, vk_queue, vk_serial, ticket, rec_id, uses[i].op ? uses[i].op : "buf");
    }
}

FaultQueryResult FaultHistory::query_va(uint64_t fault_va, uint64_t precision) const {
    FaultQueryResult out{};
    const uint64_t span = std::max<uint64_t>(precision, 1);
    out.query_lo = precision > 1 ? (fault_va & ~(precision - 1)) : fault_va;
    out.query_hi = out.query_lo + span;

    std::lock_guard<std::mutex> lk(mutex_);

    // 1. Live buffers covering [query_lo, query_hi).
    for (const auto& [base, r] : live_buffers_) {
        if (base >= out.query_hi)
            break;
        if (r.dev_size && ranges_overlap(r.dev_base, r.dev_base + r.dev_size, out.query_lo, out.query_hi))
            out.owners.push_back(r);
    }
    // 2. Live images with known GPU VA covering [query_lo, query_hi).
    for (const auto& [id, r] : live_images_) {
        if (r.dev_base && r.dev_size && ranges_overlap(r.dev_base, r.dev_base + r.dev_size, out.query_lo, out.query_hi))
            out.owners.push_back(r);
    }
    // 3. Retired owners covering [query_lo, query_hi).
    const size_t rstart = retired_owners_count_ < retired_owners_cap_ ? 0 : retired_owners_head_;
    for (size_t i = 0; i < retired_owners_count_; ++i) {
        const RangeOwnerRecord& r = retired_owners_[(rstart + i) % retired_owners_cap_];
        if (r.dev_base && r.dev_size && ranges_overlap(r.dev_base, r.dev_base + r.dev_size, out.query_lo, out.query_hi))
            out.owners.push_back(r);
    }
    std::sort(out.owners.begin(), out.owners.end(),
              [](const RangeOwnerRecord& a, const RangeOwnerRecord& b) { return a.alloc_gen < b.alloc_gen; });

    // 4. Driver address-binding events (chronological, up to newest 32 hits).
    out.total_binding_events = bindings_count_;
    const size_t bstart = bindings_count_ < bindings_cap_ ? 0 : bindings_head_;
    std::vector<DriverBindingEvent> all_hits;
    uint64_t best_prev_end = 0;
    uint64_t best_next_base = UINT64_MAX;
    for (size_t i = 0; i < bindings_count_; ++i) {
        const DriverBindingEvent& ev = bindings_[(bstart + i) % bindings_cap_];
        const uint64_t ev_end = ev.base + ev.size;
        if (ranges_overlap(ev.base, ev_end, out.query_lo, out.query_hi)) {
            all_hits.push_back(ev);
        } else if (ev_end <= out.query_lo && ev_end > best_prev_end) {
            best_prev_end = ev_end;
            out.prev_binding = ev;
            out.has_prev_binding = true;
        } else if (ev.base >= out.query_hi && ev.base < best_next_base) {
            best_next_base = ev.base;
            out.next_binding = ev;
            out.has_next_binding = true;
        }
    }
    out.total_binding_hits = all_hits.size();
    const size_t keep_from = all_hits.size() > 32 ? all_hits.size() - 32 : 0;
    out.bindings.assign(all_hits.begin() + ptrdiff_t(keep_from), all_hits.end());
    if (bindings_count_) {
        out.first_binding_seq = bindings_[bstart].seq;
        out.last_binding_seq = bindings_[(bstart + bindings_count_ - 1) % bindings_cap_].seq;
    }

    // 5. Every range the driver ever reported over the query (detailed mode), newest event first.
    out.va_history_entries = va_history_.size();
    out.va_history_evicted = va_history_evicted_;
    for (const auto& [key, r] : va_history_) {
        if (key.first >= out.query_hi)
            break;
        if (ranges_overlap(r.base, r.base + r.size, out.query_lo, out.query_hi))
            out.va_history.push_back(r);
    }
    const auto newest = [](const VaRangeRecord& r) { return std::max(r.bind.seq, r.unbind.seq); };
    std::sort(out.va_history.begin(), out.va_history.end(),
              [&](const VaRangeRecord& a, const VaRangeRecord& b) { return newest(a) > newest(b); });
    out.va_history_hits = out.va_history.size();
    if (out.va_history.size() > 8)
        out.va_history.resize(8);
    return out;
}

std::vector<RangeOwnerRecord> FaultHistory::query_guest_va(uint64_t guest_va, uint64_t bytes) const {
    std::vector<RangeOwnerRecord> out;
    if (!guest_va)
        return out;
    const uint64_t hi = guest_va + std::max<uint64_t>(bytes, 1);
    std::lock_guard<std::mutex> lk(mutex_);
    for (const auto& [base, r] : live_buffers_) {
        if (r.guest_va && r.guest_bytes && ranges_overlap(r.guest_va, r.guest_va + r.guest_bytes, guest_va, hi))
            out.push_back(r);
    }
    for (const auto& [id, r] : live_images_) {
        if (r.guest_va && r.guest_bytes && ranges_overlap(r.guest_va, r.guest_va + r.guest_bytes, guest_va, hi))
            out.push_back(r);
    }
    const size_t rstart = retired_owners_count_ < retired_owners_cap_ ? 0 : retired_owners_head_;
    for (size_t i = 0; i < retired_owners_count_; ++i) {
        const RangeOwnerRecord& r = retired_owners_[(rstart + i) % retired_owners_cap_];
        if (r.guest_va && r.guest_bytes && ranges_overlap(r.guest_va, r.guest_va + r.guest_bytes, guest_va, hi))
            out.push_back(r);
    }
    std::sort(out.begin(), out.end(),
              [](const RangeOwnerRecord& a, const RangeOwnerRecord& b) { return a.alloc_gen < b.alloc_gen; });
    return out;
}

std::vector<DescriptorSlotRecord> FaultHistory::query_desc_slot(uint32_t slot) const {
    std::vector<DescriptorSlotRecord> out;
    if (!slot)
        return out;
    std::lock_guard<std::mutex> lk(mutex_);
    const size_t dstart = retired_desc_count_ < retired_desc_cap_ ? 0 : retired_desc_head_;
    for (size_t i = 0; i < retired_desc_count_; ++i) {
        const DescriptorSlotRecord& dr = retired_desc_[(dstart + i) % retired_desc_cap_];
        if (dr.slot == slot)
            out.push_back(dr);
    }
    if (auto it = live_desc_.find(slot); it != live_desc_.end())
        out.push_back(it->second);
    std::sort(out.begin(), out.end(),
              [](const DescriptorSlotRecord& a, const DescriptorSlotRecord& b) { return a.slot_gen < b.slot_gen; });
    return out;
}

void FaultHistory::dump_for_va(uint64_t fault_va, uint64_t precision, const QueueSnapshot& current, FILE* out) const {
    if (!out)
        return;
    if (!enabled()) {
        std::fprintf(out, "      fault_history: disabled (set GFX_FAULT_HISTORY=1)\n");
        return;
    }
    const FaultQueryResult qr = query_va(fault_va, precision);
    std::fprintf(out, "      fault_history: current(%s) owners=%zu for [0x%llx..0x%llx)\n",
                 format_queues(current).c_str(), qr.owners.size(), static_cast<unsigned long long>(qr.query_lo),
                 static_cast<unsigned long long>(qr.query_hi));
    for (size_t i = 0; i < qr.owners.size(); ++i) {
        const RangeOwnerRecord& r = qr.owners[i];
        const uint64_t off = qr.query_lo >= r.dev_base ? (qr.query_lo - r.dev_base) : 0;
        const uint64_t fault_guest = r.guest_va ? (r.guest_va + off) : 0;
        std::fprintf(out, "        owner[%zu/%zu]: %s gen=%llu %s '%s' dev=[0x%llx..0x%llx) sz=0x%llx off=+0x%llx", i,
                     qr.owners.size(), owner_state_name(r.state), static_cast<unsigned long long>(r.alloc_gen),
                     owner_kind_name(r.kind), r.purpose[0] ? r.purpose : "?",
                     static_cast<unsigned long long>(r.dev_base),
                     static_cast<unsigned long long>(r.dev_base + r.dev_size),
                     static_cast<unsigned long long>(r.dev_size), static_cast<unsigned long long>(off));
        if (r.guest_va)
            std::fprintf(out, " guest=[0x%llx..0x%llx) fault_guest_va=0x%llx",
                         static_cast<unsigned long long>(r.guest_va),
                         static_cast<unsigned long long>(r.guest_va + r.guest_bytes),
                         static_cast<unsigned long long>(fault_guest));
        if (r.image_id)
            std::fprintf(out, " img_id=%llu %ux%ux%u dxgi=%u vkfmt=%d rt_pool=%u sparse=%u",
                         static_cast<unsigned long long>(r.image_id), r.width, r.height, r.depth, r.dxgi_format,
                         r.vk_format, unsigned(r.rt_pool), unsigned(r.sparse));
        std::fprintf(out, "\n");
        std::fprintf(out,
                     "          handles: obj=0x%llx mem=0x%llx+0x%llx seq=(bind=%llu,unbind=%llu) "
                     "table_gen=(bind=%llu,unmap=%llu,retire=%llu) desc=(slot=%u,gen=%u)\n",
                     static_cast<unsigned long long>(r.vk_handle), static_cast<unsigned long long>(r.vk_memory),
                     static_cast<unsigned long long>(r.vk_memory_offset), static_cast<unsigned long long>(r.bind_seq),
                     static_cast<unsigned long long>(r.unbind_seq), static_cast<unsigned long long>(r.table_gen_bind),
                     static_cast<unsigned long long>(r.table_gen_unmap),
                     static_cast<unsigned long long>(r.table_gen_retire), r.desc_slot, r.desc_gen);
        std::fprintf(out, "          queues: bind=(%s)", format_queues(r.at_bind).c_str());
        if (r.state != OwnerState::Live && (r.at_guest_unmap.enqueued_ticket || r.at_guest_unmap.queue_count))
            std::fprintf(out, " unmap=(%s)", format_queues(r.at_guest_unmap).c_str());
        if (r.state == OwnerState::Retired)
            std::fprintf(out, " retire=(%s)", format_queues(r.at_retire).c_str());
        std::fprintf(out, "\n");
        if (r.last_use.vk_serial) {
            std::fprintf(out, "          last_use: q%u vk_serial=%llu ticket=%llu rec=%u op=%s", r.last_use.vk_queue,
                         static_cast<unsigned long long>(r.last_use.vk_serial),
                         static_cast<unsigned long long>(r.last_use.ticket), r.last_use.rec_id,
                         r.last_use.op ? r.last_use.op : "?");
            bool printed_hdr = false;
            for (uint32_t q = 0; q < kFaultMaxQueues; ++q) {
                if (!r.last_use_serial[q])
                    continue;
                std::fprintf(out, "%sq%u=%llu", printed_hdr ? " " : " per_q=(", q,
                             static_cast<unsigned long long>(r.last_use_serial[q]));
                printed_hdr = true;
            }
            if (printed_hdr)
                std::fprintf(out, ")");
            std::fprintf(out, "%s\n", is_premature_retire(r) ? " *** RETIRED_WHILE_LAST_USE_PENDING ***" : "");
        }
    }

    if (detailed()) {
        std::fprintf(
            out,
            "      va_history: %zu ranges ever reported over [0x%llx..0x%llx) (index %zu ranges, %llu evicted; "
            "driver events seq 1..%llu)\n",
            qr.va_history_hits, static_cast<unsigned long long>(qr.query_lo),
            static_cast<unsigned long long>(qr.query_hi), qr.va_history_entries,
            static_cast<unsigned long long>(qr.va_history_evicted),
            static_cast<unsigned long long>(qr.last_binding_seq));
        for (const VaRangeRecord& r : qr.va_history) {
            std::fprintf(out, "        va_range: [0x%llx..0x%llx) objType=%u handle=0x%llx ",
                         static_cast<unsigned long long>(r.base), static_cast<unsigned long long>(r.base + r.size),
                         r.object_type, static_cast<unsigned long long>(r.handle));
            if (r.bind.seq)
                std::fprintf(out, "BIND seq=%llu q0=%llu/%llu ticket=%llu/%llu",
                             static_cast<unsigned long long>(r.bind.seq),
                             static_cast<unsigned long long>(r.bind.q0_completed),
                             static_cast<unsigned long long>(r.bind.q0_submitted),
                             static_cast<unsigned long long>(r.bind.completed_ticket),
                             static_cast<unsigned long long>(r.bind.enqueued_ticket));
            else
                std::fprintf(out, "BIND before tracking");
            if (r.unbind.seq)
                std::fprintf(out, " | UNBIND seq=%llu q0=%llu/%llu ticket=%llu/%llu",
                             static_cast<unsigned long long>(r.unbind.seq),
                             static_cast<unsigned long long>(r.unbind.q0_completed),
                             static_cast<unsigned long long>(r.unbind.q0_submitted),
                             static_cast<unsigned long long>(r.unbind.completed_ticket),
                             static_cast<unsigned long long>(r.unbind.enqueued_ticket));
            else
                std::fprintf(out, " | still bound");
            if (r.owner_alloc_gen)
                std::fprintf(out, " | owner gen=%llu '%s' img_id=%llu %ux%u dxgi=%u rt_pool=%u sparse=%u",
                             static_cast<unsigned long long>(r.owner_alloc_gen), r.purpose[0] ? r.purpose : "?",
                             static_cast<unsigned long long>(r.image_id), r.width, r.height, r.dxgi_format,
                             unsigned(r.rt_pool), unsigned(r.sparse));
            else
                std::fprintf(out, " | owner unknown to the host (not a tracked image or buffer)");
            std::fprintf(out, "\n");
        }
    }

    if (qr.total_binding_events == 0)
        return;
    if (qr.total_binding_hits == 0) {
        std::fprintf(out, "      addr_bindings: 0 hits in %zu events (seq %llu..%llu) for [0x%llx..0x%llx)",
                     qr.total_binding_events, static_cast<unsigned long long>(qr.first_binding_seq),
                     static_cast<unsigned long long>(qr.last_binding_seq), static_cast<unsigned long long>(qr.query_lo),
                     static_cast<unsigned long long>(qr.query_hi));
        if (qr.has_prev_binding)
            std::fprintf(out, " | prev=[0x%llx..0x%llx) objType=%u handle=0x%llx bt=%u",
                         static_cast<unsigned long long>(qr.prev_binding.base),
                         static_cast<unsigned long long>(qr.prev_binding.base + qr.prev_binding.size),
                         qr.prev_binding.object_type, static_cast<unsigned long long>(qr.prev_binding.handle),
                         qr.prev_binding.binding_type);
        if (qr.has_next_binding)
            std::fprintf(out, " | next=[0x%llx..0x%llx) objType=%u handle=0x%llx bt=%u",
                         static_cast<unsigned long long>(qr.next_binding.base),
                         static_cast<unsigned long long>(qr.next_binding.base + qr.next_binding.size),
                         qr.next_binding.object_type, static_cast<unsigned long long>(qr.next_binding.handle),
                         qr.next_binding.binding_type);
        std::fprintf(out, "\n");
        return;
    }
    const size_t base_idx = qr.total_binding_hits - qr.bindings.size();
    for (size_t i = 0; i < qr.bindings.size(); ++i) {
        const DriverBindingEvent& ev = qr.bindings[i];
        const char* bt = ev.binding_type == uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT)     ? "BIND"
                         : ev.binding_type == uint32_t(VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT) ? "UNBIND"
                                                                                                  : "OTHER";
        std::fprintf(out,
                     "      addr_binding[%zu/%zu]: seq=%llu %s [0x%llx..0x%llx) sz=0x%llx off=+0x%llx flags=0x%x "
                     "objType=%u handle=0x%llx gen=%llu q0=%llu/%llu ticket=%llu/%llu\n",
                     base_idx + i, qr.total_binding_hits, static_cast<unsigned long long>(ev.seq), bt,
                     static_cast<unsigned long long>(ev.base), static_cast<unsigned long long>(ev.base + ev.size),
                     static_cast<unsigned long long>(ev.size),
                     static_cast<unsigned long long>(qr.query_lo >= ev.base ? qr.query_lo - ev.base : 0), ev.flags,
                     ev.object_type, static_cast<unsigned long long>(ev.handle),
                     static_cast<unsigned long long>(ev.owner_alloc_gen),
                     static_cast<unsigned long long>(ev.q0_completed), static_cast<unsigned long long>(ev.q0_submitted),
                     static_cast<unsigned long long>(ev.completed_ticket),
                     static_cast<unsigned long long>(ev.enqueued_ticket));
    }
    if (qr.total_binding_hits > qr.bindings.size())
        std::fprintf(out, "      addr_bindings: (%zu total hits in %zu events)\n", qr.total_binding_hits,
                     qr.total_binding_events);
}

} // namespace host::gfx
