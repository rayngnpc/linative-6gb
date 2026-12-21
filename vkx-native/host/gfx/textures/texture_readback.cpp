#include "gfx/textures/texture_readback.h"

#include "diag/diag.h"
#include "gfx/vk_backend.h"

#include <chrono>
#include <cinttypes>

namespace host::gfx::textures {

TextureReadbackRegistry::Lease TextureReadbackRegistry::begin_copy(uint64_t guest_readback, uint64_t required_bytes) {
    if (!guest_readback || !required_bytes)
        return {};

    std::lock_guard<std::mutex> lk(mu_);
    auto& slot = entries_[guest_readback];
    // Reuse an existing host buffer only when it is already large enough AND has no earlier GPU copy still in
    // flight, so an in-flight completion callback can never race with a newer readback or buffer reallocation.
    const bool reusable = slot.buffer && slot.buffer->byte_size() >= required_bytes &&
                          slot.buffer->completed_gen.load(std::memory_order_acquire) >= slot.target_gen;
    if (!reusable) {
        slot.buffer = std::make_shared<TextureReadbackBuffer>(required_bytes);
        slot.target_gen = 0;
    } else {
        slot.buffer->failed.store(false, std::memory_order_relaxed);
    }

    const uint64_t gen = slot.buffer->pending_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
    slot.target_gen = gen;
    copies_recorded_.fetch_add(1, std::memory_order_relaxed);
    return {slot.buffer, gen};
}

bool TextureReadbackRegistry::wait_ready(uint64_t guest_readback, VkDeviceContext* ctx) {
    if (!guest_readback)
        return true;

    std::shared_ptr<TextureReadbackBuffer> buf;
    uint64_t target_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(guest_readback);
        if (it == entries_.end() || !it->second.buffer)
            return true;
        buf = it->second.buffer;
        target_gen = it->second.target_gen;
    }

    // Lock-free fast path: the readback submission (typically 2 frames earlier) already completed pre-fence.
    if (buf->completed_gen.load(std::memory_order_acquire) >= target_gen) {
        waits_fast_.fetch_add(1, std::memory_order_relaxed);
        return !buf->failed.load(std::memory_order_acquire);
    }

    waits_blocked_.fetch_add(1, std::memory_order_relaxed);
    if (ctx)
        ctx->drain_submissions_for_readback();

    if (buf->completed_gen.load(std::memory_order_acquire) >= target_gen)
        return !buf->failed.load(std::memory_order_acquire);

    // If the command list containing this readback was never submitted, refuse to deadlock and surface loudly.
    if (buf->submitted_gen.load(std::memory_order_acquire) < target_gen) {
        waits_unsubmitted_.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_texture_readback_fallback, "kind=wait_unsubmitted rb=0x%" PRIx64 " gen=%" PRIu64, guest_readback,
             target_gen);
        return false;
    }

    std::unique_lock<std::mutex> lk(buf->mu);
    while (buf->completed_gen.load(std::memory_order_acquire) < target_gen) {
        if (ctx && ctx->device_lost())
            return false;
        buf->cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
            return buf->completed_gen.load(std::memory_order_acquire) >= target_gen || (ctx && ctx->device_lost());
        });
    }
    return !buf->failed.load(std::memory_order_acquire);
}

void TextureReadbackRegistry::release(uint64_t guest_readback) {
    if (!guest_readback)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (entries_.erase(guest_readback) > 0)
        releases_.fetch_add(1, std::memory_order_relaxed);
}

void TextureReadbackRegistry::clear() {
    std::unordered_map<uint64_t, Entry> old;
    {
        std::lock_guard<std::mutex> lk(mu_);
        old.swap(entries_);
    }
    for (auto& [_, entry] : old) {
        if (entry.buffer)
            entry.buffer->mark_aborted(entry.target_gen);
    }
}

TextureReadbackRegistry::Stats TextureReadbackRegistry::stats() const noexcept {
    Stats s{};
    s.copies_recorded = copies_recorded_.load(std::memory_order_relaxed);
    s.waits_fast = waits_fast_.load(std::memory_order_relaxed);
    s.waits_blocked = waits_blocked_.load(std::memory_order_relaxed);
    s.waits_unsubmitted = waits_unsubmitted_.load(std::memory_order_relaxed);
    s.releases = releases_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        s.live_entries = static_cast<uint64_t>(entries_.size());
    }
    return s;
}

} // namespace host::gfx::textures
