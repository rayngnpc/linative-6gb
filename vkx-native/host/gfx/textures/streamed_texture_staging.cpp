#include "gfx/textures/streamed_texture_manager.h"

#include "diag/diag.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/vk_backend.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>

namespace host::gfx::textures {

// ---------------------------------------------------------------------------
// DirectTextureStagingProvider & FIFO HostStagingSlabPool back-pressure
// ---------------------------------------------------------------------------

StreamedTextureManager::ReadDecision
StreamedTextureManager::classify_read_locked(const host::storage::StreamedTextureRequestTag& tag, uint32_t dest_size,
                                             uint64_t& out_entry_gen) noexcept {
    out_entry_gen = 0;
    auto it = live_.find(tag.texture_ptr);
    if (it == live_.end()) {
        if (TextureRegistry::instance().was_recently_detached(tag.texture_ptr)) {
            ++stats_.skipped_dead_reqs;
            ++stats_.skipped_dead_detached;
            return ReadDecision::SkipDeadDetached;
        }
        return ReadDecision::Unregistered;
    }

    StreamedEntry& e = *it->second;
    if (tag.texture_generation != 0 && uint64_t(tag.texture_generation) != e.generation) {
        ++stats_.skipped_dead_reqs;
        ++stats_.skipped_dead_replaced;
        return ReadDecision::SkipDeadReplaced;
    }

    out_entry_gen = e.generation;
    uint32_t first_layer = 0, layer_count = 0;
    const uint32_t tag_mips = compute_tag_mip_mask(e.layout, *e.meta, tag, dest_size, first_layer, layer_count);
    if (tag_mips != 0) {
        uint32_t safe_resident = e.resident_mip_mask;
        if (layer_count == 1 && !e.per_slice_resident_mask.empty() && first_layer < e.per_slice_resident_mask.size())
            safe_resident = e.per_slice_resident_mask[first_layer];
        safe_resident &= ~e.pending_evict_mask();

        if ((tag_mips & safe_resident) == tag_mips) {
            ++stats_.skipped_redundant_reqs;
            stats_.skipped_redundant_bytes += dest_size ? uint64_t(dest_size) : uint64_t(tag.read_bytes);
            record_entry_event_locked(e, "skip", tag_mips, safe_resident);
            return ReadDecision::SkipAlreadyResident;
        }
    }
    return ReadDecision::Proceed;
}

bool StreamedTextureManager::alloc_staging_backing_unlocked(size_t byte_size, StagingChunk& out) {
    out = {};
    out.byte_size = static_cast<uint32_t>(byte_size);
    if (byte_size == 0)
        return false;

    const uint64_t pages = (uint64_t(byte_size) + memory::kStagingPageBytes - 1u) / memory::kStagingPageBytes;
    if (pages <= memory::kStagingSlabPages) {
        auto pool = ctx_.gpu_memory().staging_pool();
        if (!pool)
            return false;
        // Single cap: HostStagingSlabPool enforces the StreamedTexture ceiling (`beyond_cap=false`).
        memory::StagingRun run = pool->alloc_pages(memory::StagingClient::StreamedTexture, static_cast<uint32_t>(pages),
                                                   /*beyond_cap=*/false);
        if (!run)
            return false;
        out.run = run;
        out.host_ptr = run.host_ptr;
        out.bda = run.bda;
        out.is_standalone = false;
        return true;
    }

    // Rare oversize (> 8 MiB, e.g. 16 MiB 4096x4096 BC7 mip 0): pooled host-visible DetileBuffer.
    DetileBuffer db{};
    if (!ctx_.detiler().acquire_buffer(byte_size, /*host_visible=*/true, db))
        return false;
    out.standalone = db;
    out.host_ptr = db.map;
    out.bda = db.address;
    out.is_standalone = true;
    return true;
}

void StreamedTextureManager::release_staging_chunk_locked(const StagingChunk& c,
                                                          std::vector<DetileBuffer>& out_recycle_bufs) {
    if (c.is_standalone) {
        if (c.standalone.buffer)
            out_recycle_bufs.push_back(c.standalone);
        return;
    }
    if (c.run) {
        if (auto pool = ctx_.gpu_memory().staging_pool())
            pool->free_run(memory::StagingClient::StreamedTexture, c.run);
    }
}

bool StreamedTextureManager::can_skip_already_resident(const host::storage::StreamedTextureRequestTag& tag,
                                                       uint32_t dest_size) noexcept {
    if (!initialized_ || !tag.is_texel_upload())
        return false;

    std::lock_guard<std::mutex> lk(mu_);
    uint64_t gen = 0;
    const ReadDecision d = classify_read_locked(tag, dest_size, gen);
    // Do NOT skip Unregistered here; let try_acquire_staging emit gpu.streamed_tex_unregistered_read and stop loudly.
    return d == ReadDecision::SkipAlreadyResident || d == ReadDecision::SkipDeadDetached ||
           d == ReadDecision::SkipDeadReplaced;
}

host::storage::DirectTextureStagingStatus
StreamedTextureManager::try_acquire_staging(const host::storage::StreamedTextureRequestTag& tag, uint32_t dest_size,
                                            host::storage::DirectStagingLease& out) {
    out = {};
    if (!tag.is_texel_upload() || dest_size == 0)
        return host::storage::DirectTextureStagingStatus::Fallback;

    if (!initialized_) {
        DIAG(gpu_streamed_tex_unregistered_read, "why=manager_uninitialized tex=%#" PRIx64 " bytes=%u", tag.texture_ptr,
             dest_size);
        stop_loudly("StreamedTextureManager::try_acquire_staging called while uninitialized", 0);
    }

    auto stop_unregistered = [&]() {
        DIAG(gpu_streamed_tex_unregistered_read,
             "why=never_registered tex=%#" PRIx64 " handle=%#" PRIx64 " backing=%#" PRIx64 " bytes=%u", tag.texture_ptr,
             tag.handle_ptr, tag.backing_gpu_va, dest_size);
        char msg[240];
        std::snprintf(msg, sizeof msg,
                      "DirectStorage tagged texel read targeted unregistered grcTexture* "
                      "(tex=0x%" PRIx64 " handle=0x%" PRIx64 " backing=0x%" PRIx64 " bytes=%u)",
                      tag.texture_ptr, tag.handle_ptr, tag.backing_gpu_va, dest_size);
        stop_loudly(msg, 0);
    };

    // Fast-path skip/dead/unregistered check before taking a FIFO ticket, then claim a ticket so waiters are served in
    // strict arrival order (a large top-mip chunk can never be starved by a stream of small chunks).
    uint64_t my_ticket = 0;
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (!initialized_) {
            DIAG(gpu_streamed_tex_unregistered_read, "why=manager_shutdown tex=%#" PRIx64 " bytes=%u", tag.texture_ptr,
                 dest_size);
            stop_loudly("StreamedTextureManager::try_acquire_staging called during shutdown", 0);
        }
        uint64_t gen = 0;
        const ReadDecision d = classify_read_locked(tag, dest_size, gen);
        if (d == ReadDecision::SkipAlreadyResident || d == ReadDecision::SkipDeadDetached ||
            d == ReadDecision::SkipDeadReplaced) {
            return host::storage::DirectTextureStagingStatus::SkipAlreadyResident;
        }
        if (d == ReadDecision::Unregistered)
            stop_unregistered();
        my_ticket = staging_next_ticket_++;
    }

    auto release_ticket_locked = [&]() {
        if (my_ticket != 0 && staging_serving_ticket_ == my_ticket) {
            ++staging_serving_ticket_;
            my_ticket = 0;
        }
    };

    for (;;) {
        uint64_t entry_gen = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            staging_cv_.wait(lk, [&]() { return !initialized_ || staging_serving_ticket_ == my_ticket; });
            if (!initialized_) {
                release_ticket_locked();
                lk.unlock();
                staging_cv_.notify_all();
                DIAG(gpu_streamed_tex_unregistered_read, "why=manager_shutdown tex=%#" PRIx64 " bytes=%u",
                     tag.texture_ptr, dest_size);
                stop_loudly("StreamedTextureManager::try_acquire_staging called during shutdown", 0);
            }
            const ReadDecision d = classify_read_locked(tag, dest_size, entry_gen);
            if (d == ReadDecision::SkipAlreadyResident || d == ReadDecision::SkipDeadDetached ||
                d == ReadDecision::SkipDeadReplaced) {
                release_ticket_locked();
                lk.unlock();
                staging_cv_.notify_all();
                return host::storage::DirectTextureStagingStatus::SkipAlreadyResident;
            }
            if (d == ReadDecision::Unregistered) {
                release_ticket_locked();
                lk.unlock();
                staging_cv_.notify_all();
                stop_unregistered();
            }
        }

        // We hold the head of the FIFO ticket queue: allocate directly from HostStagingSlabPool (off mu_).
        StagingChunk chunk{};
        if (alloc_staging_backing_unlocked(dest_size, chunk)) {
            std::vector<DetileBuffer> recycle_bufs;
            bool dead = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                release_ticket_locked();
                auto it = live_.find(tag.texture_ptr);
                if (!initialized_ || it == live_.end() || it->second->generation != entry_gen) {
                    const bool replaced = (it != live_.end() && it->second->generation != entry_gen);
                    release_staging_chunk_locked(chunk, recycle_bufs);
                    ++stats_.skipped_dead_reqs;
                    if (replaced)
                        ++stats_.skipped_dead_replaced;
                    else
                        ++stats_.skipped_dead_detached;
                    dead = true;
                } else {
                    const uint64_t tok = next_staging_token_++;
                    active_staging_.emplace(tok, ActiveStaging{tag, entry_gen, chunk});
                    ++stats_.staging_chunks_acquired;
                    stats_.staging_bytes_acquired += dest_size;
                    record_entry_event_locked(*it->second, "acc", tag.target_rank, dest_size);
                    out.host_ptr = static_cast<uint8_t*>(chunk.host_ptr);
                    out.token = tok;
                }
            }
            staging_cv_.notify_all();
            for (DetileBuffer& db : recycle_bufs)
                ctx_.detiler().recycle_buffer(db);
            return dead ? host::storage::DirectTextureStagingStatus::SkipAlreadyResident
                        : host::storage::DirectTextureStagingStatus::Acquired;
        }

        // Pool temporarily full: keep our head-of-line ticket so smaller arrivals cannot jump ahead, and drive
        // reclaim/flush/wait if any GPU or decode work can free staging; otherwise stop loudly (never Fallback).
        bool need_flush = false;
        uint64_t wait_detile_serial = 0;
        bool has_active_decodes = false;
        bool can_make_room = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            need_flush = !pending_chunks_.empty();
            if (!need_flush && !inflight_uploads_.empty())
                wait_detile_serial = inflight_uploads_.front().signal_serial;
            has_active_decodes = !active_staging_.empty();
            can_make_room = need_flush || (wait_detile_serial != 0) || has_active_decodes;
            if (can_make_room) {
                ++stats_.staging_backpressure_waits;
            } else {
                release_ticket_locked();
            }
        }

        if (!can_make_room) {
            staging_cv_.notify_all();
            DIAG(gpu_streamed_tex_alloc_failed, "stage=staging_acquire tex=%#" PRIx64 " bytes=%u", tag.texture_ptr,
                 dest_size);
            char msg[240];
            std::snprintf(msg, sizeof msg,
                          "StreamedTextureManager staging allocation failed with zero in-flight work "
                          "(tex=0x%" PRIx64 " bytes=%u)",
                          tag.texture_ptr, dest_size);
            stop_loudly(msg, 0);
        }

        // Back-pressure progress step (always runs off mu_ so flush / reclaim / active decode workers never deadlock).
        reclaim_completed();
        if (need_flush) {
            flush_pending_uploads();
            reclaim_completed();
        } else if (wait_detile_serial != 0) {
            ctx_.submitter().run([](VkQueue) {});
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &detile_timeline_;
            wi.pValues = &wait_detile_serial;
            constexpr uint64_t kWaitTimeoutNs = 50ull * 1000ull * 1000ull; // 50 ms
            vkWaitSemaphores(ctx_.device(), &wi, kWaitTimeoutNs);
            reclaim_completed();
        } else if (has_active_decodes) {
            std::unique_lock<std::mutex> lk(mu_);
            if (!active_staging_.empty())
                staging_cv_.wait_for(lk, std::chrono::milliseconds(5));
        }
    }
}

void StreamedTextureManager::finish_staging(host::storage::DirectStagingLease& lease, bool succeeded) {
    const uint64_t token = lease.token;
    lease = {};
    if (!token)
        return;

    std::vector<DetileBuffer> recycle_bufs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = active_staging_.find(token);
        if (it == active_staging_.end())
            return;
        ActiveStaging act = std::move(it->second);
        active_staging_.erase(it);

        auto eit = live_.find(act.tag.texture_ptr);
        if (!succeeded || !initialized_ || eit == live_.end() || eit->second->generation != act.entry_generation) {
            if (succeeded && initialized_) {
                ++stats_.skipped_dead_reqs;
                if (eit != live_.end() && eit->second->generation != act.entry_generation)
                    ++stats_.skipped_dead_replaced;
                else
                    ++stats_.skipped_dead_detached;
            }
            release_staging_chunk_locked(act.chunk, recycle_bufs);
        } else {
            pending_chunks_.push_back(PendingChunk{act.entry_generation, act.tag, act.chunk, monotonic_ns()});
        }
    }
    staging_cv_.notify_all();
    for (DetileBuffer& db : recycle_bufs)
        ctx_.detiler().recycle_buffer(db);
}

} // namespace host::gfx::textures
