#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "gfx/gfx_auditor.h"
#include "gfx/gpu_detile.h"

namespace host::gfx {

class Image;

namespace memory {
class GpuMemory;
}

namespace detile_detail {

// Defined in gpu_detile.cpp: pre-bake job tables and dispatch chunks off q0_submit_mutex_.
void prepare_storage_jobs_off_lock(const DetilePlan& plan, std::span<const DetileSource> textures,
                                   std::span<const VkImageView> output_views, const DetileBuffer& jobs);
void prepare_storage_heap_jobs_off_lock(const DetilePlan& plan, std::span<const DetileSource> textures,
                                        std::span<const uint32_t> output_slots, const DetileBuffer& jobs);
void prepare_buffer_jobs_off_lock(const DetilePlan& plan, std::span<const DetileSource> textures,
                                  const DetileBuffer& jobs, VkDeviceAddress linear);
void invalidate_prepared_jobs_off_lock() noexcept;

// Defined in vk_detile_diag.cpp: cold checking-mode audit and invariant helpers.
DetileSourceKind classify_paged_detile_audit_source(const DetileSource& src,
                                                    std::span<const std::pair<uint32_t, uint32_t>> selected_pages,
                                                    bool is_arena_alias, bool has_card_written_source,
                                                    bool batch_has_host_chunk_reads, bool has_lease) noexcept;
void check_paged_detile_invariants(const Image* img, uint32_t mask, const DetileSource& src,
                                   std::span<const std::pair<uint32_t, uint32_t>> selected_pages) noexcept;
void audit_detiled_texture(memory::GpuMemory& gpu_memory, const Image* img, DetileSourceKind src_kind,
                           bool is_arena_alias, std::vector<uint8_t>& audit_page_buf);

} // namespace detile_detail
} // namespace host::gfx
