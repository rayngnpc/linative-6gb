// The C ABI's storage bridge (0.5): the host's DirectStorage (nativ64-gpu's xcrdapi) writes package reads into the
// memory manager's frames and the title's addresses through the GPU memory side's frame-lease contract
// (platform/storage/memory_interface.h; their app wires storage the same way, app/src/main.cpp "StorageConfig").
#include "vkx.h"
#include "vkx_host.h"

#include "gfx/d3d12_xs.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/textures/texture_registry.h"
#include "gfx/vk_backend.h"
#include "mem/xmem.h"
#include "platform/storage/dstorage.h"

#include <atomic>
#include <cstddef>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

static_assert(sizeof(VkxStreamTag) == 72, "VkxStreamTag is 72 bytes (nativ64-gpu carries 96)");

constexpr uint64_t kPage = host::storage::kPhysicalPageBytes;

struct Counters {
    std::atomic<uint64_t> page_writes{0}, pages_written{0}, bytes_written{0}, tagged_writes{0};
    std::atomic<uint64_t> lease_failures{0}, generation_failures{0};
    std::atomic<uint64_t> host_writes{0}, completions{0}, tagged_completions{0}, via_gpu_memory{0};
    std::atomic<uint64_t> staged_writes{0}, staged_skips{0}, staged_flushes{0};
    std::atomic<uint64_t> staged_declined{0}, address_staged{0}, address_skips{0}, address_declined{0};
} g_n;

// A texel read of this thread went to the texture manager's staging and its GPU detile is queued: flushed before the
// read's completion is reported (vkx_storage_completed), as their DirectStorage flushes before IsComplete.
thread_local bool t_staged_pending = false;

thread_local bool t_has_tag = false;
thread_local VkxStreamTag t_tag{};

host::storage::StreamedTextureRequestTag to_tag(const VkxStreamTag& v) {
    host::storage::StreamedTextureRequestTag t;
    t.texture_ptr = v.texture_ptr;
    t.handle_ptr = v.handle_ptr;
    t.backing_gpu_va = v.backing_gpu_va;
    t.backing_raw_va = v.backing_raw_va;
    t.first_dest_page_array = v.first_dest_page_array;
    t.dest_offset = v.dest_offset;
    t.read_bytes = v.read_bytes;
    t.chunk_offset = v.chunk_offset;
    t.texture_generation = v.texture_generation;
    t.layout_index = v.layout_index;
    t.slot_index = v.slot_index;
    t.slice_index = v.slice_index;
    t.group_first = v.group_first;
    t.group_last = v.group_last;
    t.target_rank = v.target_rank;
    t.is_block_path = v.is_block_path;
    t.is_catalog_read = v.is_catalog_read;
    return t;
}

host::gfx::memory::GpuMemory* gpu_memory() {
    host::gfx::VkDeviceContext* dev = host::gfx::started() ? host::gfx::active_device() : nullptr;
    return dev ? &dev->gpu_memory() : nullptr;
}

host::gfx::textures::StreamedTextureManager* streamed_textures() {
    host::gfx::VkDeviceContext* dev = host::gfx::started() ? host::gfx::active_device() : nullptr;
    return dev ? dev->streamed_textures() : nullptr;
}

// Their DirectStorage's direct texture path (platform/storage/dstorage_wave.cpp): a tagged texel read goes into a
// staging slice of the texture manager, which detiles it into the texture's image, instead of the title's pages.
// 1 staged, 2 already resident (nothing to write), 0: not done that way (the page path).
int write_staged(const VkxStreamTag& vtag, const void* data, uint64_t bytes) {
    const host::storage::StreamedTextureRequestTag tag = to_tag(vtag);
    host::gfx::textures::StreamedTextureManager* stm = tag.is_texel_upload() ? streamed_textures() : nullptr;
    if (!stm || bytes > UINT32_MAX)
        return 0;
    host::storage::DirectStagingLease lease{};
    switch (stm->try_acquire_staging(tag, uint32_t(bytes), lease)) {
    case host::storage::DirectTextureStagingStatus::SkipAlreadyResident:
        g_n.staged_skips.fetch_add(1, std::memory_order_relaxed);
        return 2;
    case host::storage::DirectTextureStagingStatus::Acquired:
        if (!lease.active())
            return 0;
        std::memcpy(lease.host_ptr, data, bytes);
        stm->finish_staging(lease, true);
        t_staged_pending = true;
        g_n.staged_writes.fetch_add(1, std::memory_order_relaxed);
        return 1;
    default:
        return 0;
    }
}

// The spans one write covers: one per frame, the first from `offset`.
std::vector<host::storage::FilledPageSpan> spans_of(const uint64_t* frames, uint64_t count, uint32_t offset,
                                                    uint64_t bytes) {
    std::vector<host::storage::FilledPageSpan> spans(count);
    uint64_t left = bytes;
    for (uint64_t i = 0; i < count; ++i) {
        const uint32_t in_page = i == 0 ? offset : 0;
        const uint64_t len = std::min<uint64_t>(left, kPage - in_page);
        spans[i] = {frames[i], nullptr, in_page, static_cast<uint32_t>(len)};
        left -= len;
    }
    return spans;
}

} // namespace

namespace host::storage {
// shim/platform/storage/dstorage.h: the streaming hooks' tag is vkx's thread tag.
StreamedTextureRequestTag current_thread_texture_request_tag() noexcept {
    if (!t_has_tag)
        return {};
    return to_tag(t_tag);
}
void clear_thread_texture_request_tag() noexcept {
    t_has_tag = false;
}
void set_thread_texture_request_tag(const StreamedTextureRequestTag& t) noexcept {
    if (!t.valid()) {
        t_has_tag = false;
        return;
    }
    VkxStreamTag v{};
    v.texture_ptr = t.texture_ptr;
    v.handle_ptr = t.handle_ptr;
    v.backing_gpu_va = t.backing_gpu_va;
    v.backing_raw_va = t.backing_raw_va;
    v.first_dest_page_array = t.first_dest_page_array;
    v.dest_offset = t.dest_offset;
    v.read_bytes = t.read_bytes;
    v.chunk_offset = t.chunk_offset;
    v.texture_generation = t.texture_generation;
    v.layout_index = t.layout_index;
    v.slot_index = t.slot_index;
    v.slice_index = t.slice_index;
    v.group_first = t.group_first;
    v.group_last = t.group_last;
    v.target_rank = t.target_rank;
    v.is_block_path = t.is_block_path;
    v.is_catalog_read = t.is_catalog_read;
    t_tag = v;
    t_has_tag = true;
}
} // namespace host::storage

extern "C" void vkx_storage_set_thread_tag(const VkxStreamTag* tag) {
    t_has_tag = tag != nullptr;
    if (tag)
        t_tag = *tag;
}

extern "C" int32_t vkx_storage_thread_tag(VkxStreamTag* out) {
    if (!t_has_tag || !out)
        return 0;
    *out = t_tag;
    return 1;
}

extern "C" int32_t vkx_storage_write_pages(const uint64_t* frames, uint64_t count, uint32_t offset, const void* data,
                                           uint64_t bytes, const VkxStreamTag* tag) {
    if (offset >= kPage || !frames || (bytes && !data) || count != (uint64_t(offset) + bytes + kPage - 1) / kPage)
        return VKX_STORAGE_BAD_SPAN;
    if (bytes == 0)
        return VKX_STORAGE_OK;
    if (tag && write_staged(*tag, data, bytes) != 0) {
        g_n.tagged_writes.fetch_add(1, std::memory_order_relaxed);
        return VKX_STORAGE_OK;
    }
    if (tag && to_tag(*tag).is_texel_upload())
        g_n.staged_declined.fetch_add(1, std::memory_order_relaxed);
    if (!host::mem::initialized()) {
        g_n.lease_failures.fetch_add(1, std::memory_order_relaxed);
        return VKX_STORAGE_BAD_FRAME;
    }
    std::vector<host::storage::FilledPageSpan> spans = spans_of(frames, count, offset, bytes);
    const auto* src = static_cast<const uint8_t*>(data);
    if (host::gfx::memory::GpuMemory* gm = gpu_memory()) {
        // The frame-lease contract: lease (waits for GPU copies of the slices), write, filled or abandoned.
        host::storage::PhysicalPageResolver& resolver = gm->storage_resolver();
        std::vector<host::storage::PageResolveReq> reqs(count);
        for (uint64_t i = 0; i < count; ++i)
            reqs[i] = {spans[i].page_number, spans[i].offset_in_page, spans[i].length};
        std::vector<uint8_t*> ptrs(count, nullptr);
        const size_t got = resolver.map_writable_pages_batch(reqs.data(), ptrs.data(), count);
        if (got != count) {
            std::vector<host::storage::FilledPageSpan> leased;
            for (uint64_t i = 0; i < count; ++i)
                if (ptrs[i]) {
                    spans[i].page_host_ptr = ptrs[i];
                    leased.push_back(spans[i]);
                }
            if (!leased.empty())
                gm->pages_abandoned(leased.data(), leased.size());
            g_n.lease_failures.fetch_add(1, std::memory_order_relaxed);
            return VKX_STORAGE_BAD_FRAME;
        }
        for (uint64_t i = 0; i < count; ++i) {
            spans[i].page_host_ptr = ptrs[i];
            std::memcpy(ptrs[i] + spans[i].offset_in_page, src, spans[i].length);
            src += spans[i].length;
        }
        g_n.via_gpu_memory.fetch_add(1, std::memory_order_relaxed);
        if (!gm->pages_filled(spans.data(), spans.size())) {
            g_n.generation_failures.fetch_add(1, std::memory_order_relaxed);
            return VKX_STORAGE_GENERATION;
        }
    } else {
        // No device yet: host::mem's pins keep the frames from reuse while the bytes land in the frame file.
        if (!host::mem::pin_frames(frames, count)) {
            g_n.lease_failures.fetch_add(1, std::memory_order_relaxed);
            return VKX_STORAGE_BAD_FRAME;
        }
        for (uint64_t i = 0; i < count; ++i) {
            std::memcpy(host::mem::frame_host(frames[i]) + spans[i].offset_in_page, src, spans[i].length);
            src += spans[i].length;
        }
        host::mem::unpin_frames(frames, count);
    }
    g_n.page_writes.fetch_add(1, std::memory_order_relaxed);
    g_n.pages_written.fetch_add(count, std::memory_order_relaxed);
    g_n.bytes_written.fetch_add(bytes, std::memory_order_relaxed);
    if (tag)
        g_n.tagged_writes.fetch_add(1, std::memory_order_relaxed);
    return VKX_STORAGE_OK;
}

extern "C" uint64_t vkx_storage_host_write_begin(uint64_t va, uint64_t bytes) {
    host::gfx::memory::GpuMemory* gm = gpu_memory();
    if (!gm || bytes == 0)
        return 0;
    g_n.host_writes.fetch_add(1, std::memory_order_relaxed);
    return gm->host_write_begin(va, bytes, host::gfx::memory::HostWriteSource::DStorage);
}

extern "C" void vkx_storage_host_write_end(uint64_t token, int32_t written) {
    if (token == 0)
        return;
    if (host::gfx::memory::GpuMemory* gm = gpu_memory())
        gm->host_write_end(token, written != 0);
}

extern "C" void vkx_storage_completed(const VkxStorageCompletion* c) {
    if (!c || c->struct_size < sizeof(VkxStorageCompletion))
        return;
    g_n.completions.fetch_add(1, std::memory_order_relaxed);
    if (t_staged_pending) {
        t_staged_pending = false;
        if (host::gfx::textures::StreamedTextureManager* stm = streamed_textures()) {
            stm->flush_pending_uploads();
            g_n.staged_flushes.fetch_add(1, std::memory_order_relaxed);
        }
    }
    auto& reg = host::gfx::textures::TextureRegistry::instance();
    const bool tagged = c->tag && to_tag(*c->tag).valid();
    if (tagged)
        g_n.tagged_completions.fetch_add(1, std::memory_order_relaxed);
    if (!tagged && !reg.checking_enabled())
        return;
    host::storage::StorageRequestCompletedInfo info;
    if (c->tag)
        info.tag = to_tag(*c->tag);
    info.file_path = c->file_path;
    info.file_offset = c->file_offset;
    info.dest_size = c->dest_size;
    info.dest_va = c->dest_va;
    info.frame_ids = c->frames;
    info.frame_count = c->frame_count;
    info.page_offset = c->page_offset;
    info.is_physical_pages = c->frames != nullptr && c->frame_count != 0;
    if (c->file_path) {
        const std::string_view p(c->file_path);
        info.is_ttpf = p.size() >= 5 && (p.substr(p.size() - 5) == ".ttpf" || p.substr(p.size() - 5) == ".TTPF");
    }
    info.hresult = c->hresult;
    reg.on_storage_completed(info);
}

extern "C" int32_t vkx_storage_stats(VkxStorageStats* out) {
    if (!out || out->struct_size < offsetof(VkxStorageStats, staged_writes))
        return -1;
    out->page_writes = g_n.page_writes.load();
    out->pages_written = g_n.pages_written.load();
    out->bytes_written = g_n.bytes_written.load();
    out->tagged_writes = g_n.tagged_writes.load();
    out->lease_failures = g_n.lease_failures.load();
    out->generation_failures = g_n.generation_failures.load();
    out->host_writes = g_n.host_writes.load();
    out->completions = g_n.completions.load();
    out->tagged_completions = g_n.tagged_completions.load();
    out->via_gpu_memory = g_n.via_gpu_memory.load();
    if (out->struct_size >= offsetof(VkxStorageStats, staged_flushes) + sizeof(uint64_t)) {
        out->staged_writes = g_n.staged_writes.load();
        out->staged_skips = g_n.staged_skips.load();
        out->staged_flushes = g_n.staged_flushes.load();
    }
    if (out->struct_size >= offsetof(VkxStorageStats, address_declined) + sizeof(out->address_declined)) {
        out->staged_declined = g_n.staged_declined.load();
        out->address_staged = g_n.address_staged.load();
        out->address_skips = g_n.address_skips.load();
        out->address_declined = g_n.address_declined.load();
    }
    return 0;
}

extern "C" int32_t vkx_storage_stage_texels(const void* data, uint64_t bytes, const VkxStreamTag* tag) {
    if (!data || bytes == 0 || !tag || !to_tag(*tag).is_texel_upload())
        return 0;
    const int done = write_staged(*tag, data, bytes);
    (done == 1 ? g_n.address_staged : done == 2 ? g_n.address_skips : g_n.address_declined)
        .fetch_add(1, std::memory_order_relaxed);
    return done;
}

extern "C" int32_t vkx_texture_stats(VkxTextureStats* out) {
    if (!out || out->struct_size < offsetof(VkxTextureStats, skipped_dead_detached))
        return -1;
    host::gfx::textures::StreamedTextureManager* stm = streamed_textures();
    if (!stm)
        return -1;
    const host::gfx::textures::StreamedTextureManagerStats st = stm->stats();
    out->live_textures = st.live_textures;
    out->populated_textures = st.populated_textures;
    out->staging_chunks = st.staging_chunks_acquired;
    out->staging_bytes = st.staging_bytes_acquired;
    out->staging_waits = st.staging_backpressure_waits;
    out->skipped_resident = st.skipped_redundant_reqs;
    out->skipped_dead = st.skipped_dead_reqs;
    out->upload_batches = st.upload_batches;
    out->detiled_subresources = st.detiled_subresources;
    out->detiled_bytes = st.detiled_bytes;
    out->multi_chunk_mips = st.multi_chunk_mips_assembled;
    out->rank_up_swaps = st.rank_up_swaps;
    out->rank_down_swaps = st.rank_down_swaps;
    out->publish_calls = st.publish_calls;
    out->publish_null = st.publish_null_unpopulated;
    out->deferred_upgrades = st.deferred_slot_upgrades;
    out->copies_into_streamed = st.copy_cpu_to_streamed + st.copy_other_to_streamed;
    if (out->struct_size >= sizeof(VkxTextureStats)) {
        out->skipped_dead_detached = st.skipped_dead_detached;
        out->skipped_dead_replaced = st.skipped_dead_replaced;
    }
    return 0;
}
