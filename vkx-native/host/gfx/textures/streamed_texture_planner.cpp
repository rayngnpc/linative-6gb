#include "gfx/textures/streamed_texture_planner.h"

#include <algorithm>
#include <cstring>

namespace host::gfx::textures {

uint32_t mips_from_min_mip(uint32_t min_mip, uint32_t total_mips) noexcept {
    if (total_mips == 0 || min_mip >= total_mips)
        return 0;
    const uint32_t count = total_mips - min_mip;
    if (count >= 32u)
        return ~0u << min_mip;
    return ((1u << count) - 1u) << min_mip;
}

D3D12ResourceDesc build_streamed_xg_desc(const GameTextureDesc& desc) noexcept {
    D3D12ResourceDesc out{};
    if (desc.dimension == 0) {
        out.dimension = 2; // TEXTURE1D
        out.height = 1;
        out.depth_or_array_size = std::max<uint16_t>(1u, desc.depth_or_array_size);
    } else if (desc.dimension == 3) {
        out.dimension = 4; // TEXTURE3D
        out.height = std::max<uint32_t>(1u, desc.height);
        out.depth_or_array_size = std::max<uint16_t>(1u, desc.depth_or_array_size);
    } else {
        out.dimension = 3; // TEXTURE2D (including cube)
        out.height = std::max<uint32_t>(1u, desc.height);
        out.depth_or_array_size = std::max<uint16_t>(1u, desc.depth_or_array_size);
    }
    out.alignment = 0;
    out.width = std::max<uint64_t>(1u, desc.width);
    if (format_metrics(desc.format).is_bc) {
        out.width = (out.width + 3u) & ~3ull;
        out.height = (out.height + 3u) & ~3u;
    }
    out.mip_levels = std::max<uint16_t>(1u, desc.mip_count);
    out.format = desc.format;
    out.sample_desc.count = 1;
    out.sample_desc.quality = 0;
    if ((desc.flags_c & 0x10u) != 0)
        out.layout = 0x10au; // XG_TEXTURE_LAYOUT_SWIZZLE_MODE_64KB_D
    else if (desc.swizzle_mode == 0)
        out.layout = 0x100u; // XG_TEXTURE_LAYOUT_SWIZZLE_MODE_LINEAR
    else
        out.layout = 0x100u | uint32_t(desc.swizzle_mode);
    out.flags = 0;
    return out;
}

bool is_shrunk_4kb_cube(const GameTextureDesc& desc, uint32_t min_mip) noexcept {
    return (desc.dimension == 2) && (desc.depth_or_array_size <= 6) && (static_cast<int8_t>(desc.flags_d) >= 0) &&
           ((desc.flags_c & 0x10u) == 0) && (desc.mip_count > 0 && min_mip != uint32_t(desc.mip_count - 1u));
}

D3D12ResourceDesc make_shrunk_xg_desc(const D3D12ResourceDesc& full, uint32_t min_mip) noexcept {
    D3D12ResourceDesc out = full;
    if (min_mip == 0 || min_mip >= full.mip_levels)
        return out;
    out.width = std::max<uint64_t>(1u, full.width >> min_mip);
    out.height = std::max<uint64_t>(1u, full.height >> min_mip);
    out.mip_levels = static_cast<uint16_t>(full.mip_levels - min_mip);
    return out;
}

StreamedLayoutMeta build_streamed_layout_meta(const GameTextureDesc& desc) {
    StreamedLayoutMeta m{};
    m.game_desc = desc;
    m.xg_desc = build_streamed_xg_desc(desc);
    m.spans = xg_compute_layout_spans(m.xg_desc);
    m.total_xg_bytes =
        m.spans.layout_bytes ? m.spans.layout_bytes : compute_resource_allocation_info(m.xg_desc).size_in_bytes;
    m.width = static_cast<uint32_t>(m.xg_desc.width);
    m.height = m.xg_desc.height;
    m.is_3d = (desc.dimension == 3);
    m.is_cube = (desc.dimension == 2);
    m.depth = m.is_3d ? std::max<uint32_t>(1u, m.xg_desc.depth_or_array_size) : 1u;
    m.layers = m.is_3d ? 1u : std::max<uint32_t>(1u, m.xg_desc.depth_or_array_size);
    m.mips = std::max<uint32_t>(1u, m.xg_desc.mip_levels);

    m.mip_min_byte.fill(UINT64_MAX);
    m.mip_max_byte.fill(0);
    for (const XgMipSpan& sp : m.spans.spans) {
        if (sp.mip < 16u && sp.begin < sp.end) {
            m.mip_min_byte[sp.mip] = std::min(m.mip_min_byte[sp.mip], sp.begin);
            m.mip_max_byte[sp.mip] = std::max(m.mip_max_byte[sp.mip], sp.end);
            m.valid_mip_mask |= (1u << sp.mip);
        }
    }
    return m;
}

uint32_t compute_tag_mip_mask(const GameStreamLayout& layout, const StreamedLayoutMeta& meta,
                              const host::storage::StreamedTextureRequestTag& tag, uint32_t dest_size,
                              uint32_t& out_first_layer, uint32_t& out_layer_count) noexcept {
    const bool per_slice = (!tag.is_block_path && layout.slice_count > 1 && meta.layers > 1);
    out_first_layer = per_slice ? std::min<uint32_t>(tag.slice_index, meta.layers - 1u) : 0u;
    out_layer_count = per_slice ? 1u : meta.layers;

    const uint32_t target_min_mip = layout.min_mip_for_rank(tag.target_rank);
    const uint32_t allowed = mips_from_min_mip(target_min_mip, meta.mips);

    if (tag.is_block_path && is_shrunk_4kb_cube(layout.desc, target_min_mip))
        return allowed;

    const uint64_t buf_begin = tag.layout_byte_offset();
    const uint64_t len =
        dest_size ? uint64_t(dest_size) : (tag.read_bytes ? uint64_t(tag.read_bytes) : meta.total_xg_bytes);
    const uint64_t buf_end = (buf_begin <= UINT64_MAX - len) ? (buf_begin + len) : UINT64_MAX;
    uint32_t touched = 0;
    for (size_t idx = 0; idx < meta.spans.spans.size(); ++idx) {
        const XgMipSpan& sp = meta.spans.spans[idx];
        if (sp.mip >= meta.mips || sp.begin >= sp.end)
            continue;
        const uint32_t slice = meta.is_3d ? 0u : static_cast<uint32_t>(idx / meta.mips);
        if (!meta.is_3d && (slice < out_first_layer || slice >= out_first_layer + out_layer_count))
            continue;
        if (sp.begin < buf_end && sp.end > buf_begin)
            touched |= (1u << sp.mip);
    }
    return (touched ? (touched & allowed) : allowed);
}

UploadPlanResult plan_streamed_uploads(const std::vector<PlanChunkInput>& inputs,
                                       const std::function<PlannerEntryState*(uint64_t)>& find_entry,
                                       bool defer_coalesce_copy) {
    UploadPlanResult res{};
    res.keep_input_for_batch.assign(inputs.size(), 0u);
    struct BatchPlanned {
        uint32_t whole_mask = 0;
        std::vector<uint32_t> per_slice;
    };
    std::unordered_map<uint64_t, BatchPlanned> batch_planned;

    for (size_t input_i = 0; input_i < inputs.size(); ++input_i) {
        const PlanChunkInput& pc = inputs[input_i];
        PlannerEntryState* ep = find_entry(pc.tag.texture_ptr);
        if (!ep || !ep->layout || !ep->meta || !ep->partial_spans || ep->generation != pc.entry_generation) {
            ++res.skipped_dead_reqs;
            continue;
        }
        PlannerEntryState& e = *ep;
        const GameStreamLayout& layout = *e.layout;
        const StreamedLayoutMeta& meta = *e.meta;
        const uint32_t target_min_mip = layout.min_mip_for_rank(pc.tag.target_rank);
        const uint32_t allowed = mips_from_min_mip(target_min_mip, meta.mips);

        // Case 1: Shrunk 4KB_S cube (block path).
        BatchPlanned& bp = batch_planned[e.texture_ptr];
        if (pc.tag.is_block_path && is_shrunk_4kb_cube(layout.desc, target_min_mip)) {
            const uint32_t missing_full =
                allowed & ~((e.resident_mip_mask & ~e.pending_evict_mip_mask) | bp.whole_mask);
            if (missing_full == 0)
                continue;
            PlannedUpload u{};
            u.texture_ptr = e.texture_ptr;
            u.entry_generation = e.generation;
            u.xg_desc = make_shrunk_xg_desc(meta.xg_desc, target_min_mip);
            u.source_kind = PlannedUpload::SourceKind::Contiguous;
            u.tiled_bda = pc.bda;
            u.tiled_base_offset = pc.tag.layout_byte_offset();
            u.dst_mip_offset = target_min_mip;
            u.full_mip_mask = missing_full;
            u.first_layer = 0;
            u.layer_count = meta.layers;
            u.is_shrunk_cube = true;
            if ((missing_full & e.pending_evict_mip_mask) != 0)
                e.evict_overlapped = true;
            bp.whole_mask |= missing_full;
            ++res.shrunk_cube_uploads;
            res.keep_input_for_batch[input_i] = 1u;
            res.uploads.push_back(std::move(u));
            continue;
        }

        // Case 2: Standard layout (2D, 2D array, 3D, 64KB_D cube, coarsest-only 4KB_S cube).
        const bool per_slice = (!pc.tag.is_block_path && layout.slice_count > 1 && meta.layers > 1);
        const uint32_t fl = per_slice ? std::min<uint32_t>(pc.tag.slice_index, meta.layers - 1u) : 0u;
        const uint32_t lc = per_slice ? 1u : meta.layers;

        const uint64_t buf_begin = pc.tag.layout_byte_offset();
        const uint64_t buf_end = buf_begin + pc.byte_size;

        uint32_t cur_res = e.resident_mip_mask;
        if (per_slice && e.per_slice_resident_mask && fl < e.per_slice_resident_mask->size())
            cur_res = (*e.per_slice_resident_mask)[fl];
        cur_res &= ~e.pending_evict_mip_mask;
        if (per_slice) {
            if (fl < bp.per_slice.size())
                cur_res |= bp.per_slice[fl];
        } else {
            cur_res |= bp.whole_mask;
        }

        auto mark_planned = [&](uint32_t mask) {
            if ((mask & e.pending_evict_mip_mask) != 0)
                e.evict_overlapped = true;
            if (per_slice) {
                if (bp.per_slice.size() < meta.layers)
                    bp.per_slice.resize(meta.layers, 0u);
                for (uint32_t l = fl; l < fl + lc && l < bp.per_slice.size(); ++l)
                    bp.per_slice[l] |= mask;
            } else {
                bp.whole_mask |= mask;
            }
        };

        const uint32_t needed = allowed & ~cur_res;
        if (needed == 0)
            continue;

        uint32_t full_covered_mask = 0;
        uint32_t partial_mask = 0;
        for (uint32_t m = 0; m < meta.mips; ++m) {
            if ((needed & (1u << m)) == 0)
                continue;
            bool any_span = false;
            bool all_covered = true;
            bool any_overlap = false;
            for (size_t idx = 0; idx < meta.spans.spans.size(); ++idx) {
                const XgMipSpan& sp = meta.spans.spans[idx];
                if (sp.mip != m || sp.begin >= sp.end)
                    continue;
                const uint32_t slice = meta.is_3d ? 0u : static_cast<uint32_t>(idx / meta.mips);
                if (!meta.is_3d && (slice < fl || slice >= fl + lc))
                    continue;
                any_span = true;
                if (sp.begin >= buf_begin && sp.end <= buf_end)
                    any_overlap = true;
                else {
                    all_covered = false;
                    if (sp.begin < buf_end && sp.end > buf_begin)
                        any_overlap = true;
                }
            }
            if (any_span && all_covered && any_overlap)
                full_covered_mask |= (1u << m);
            else if (any_overlap)
                partial_mask |= (1u << m);
        }

        if (full_covered_mask != 0) {
            PlannedUpload u{};
            u.texture_ptr = e.texture_ptr;
            u.entry_generation = e.generation;
            u.xg_desc = meta.xg_desc;
            u.source_kind = PlannedUpload::SourceKind::Contiguous;
            u.tiled_bda = pc.bda;
            u.tiled_base_offset = buf_begin;
            u.dst_mip_offset = 0;
            u.full_mip_mask = full_covered_mask;
            u.first_layer = fl;
            u.layer_count = lc;
            mark_planned(full_covered_mask);
            res.keep_input_for_batch[input_i] = 1u;
            res.uploads.push_back(std::move(u));
        }

        // Rare multi-chunk single-mip assembly (0.04% of groups): copy piece bytes into CPU PartialSpan and
        // emit one Coalesced upload once contiguous coverage of [req_lo, req_hi) completes.
        if (partial_mask != 0 && pc.host_ptr && pc.byte_size > 0) {
            auto& partials = *e.partial_spans;
            PartialSpan ps{};
            ps.buf_begin = buf_begin;
            ps.buf_end = buf_end;
            ps.first_layer = fl;
            ps.layer_count = lc;
            ps.bytes.assign(pc.host_ptr, pc.host_ptr + pc.byte_size);
            partials.push_back(std::move(ps));

            for (uint32_t m = 0; m < meta.mips; ++m) {
                if ((partial_mask & (1u << m)) == 0)
                    continue;
                uint64_t req_lo = UINT64_MAX, req_hi = 0;
                for (size_t idx = 0; idx < meta.spans.spans.size(); ++idx) {
                    const XgMipSpan& sp = meta.spans.spans[idx];
                    if (sp.mip != m || sp.begin >= sp.end)
                        continue;
                    const uint32_t slice = meta.is_3d ? 0u : static_cast<uint32_t>(idx / meta.mips);
                    if (!meta.is_3d && (slice < fl || slice >= fl + lc))
                        continue;
                    req_lo = std::min(req_lo, sp.begin);
                    req_hi = std::max(req_hi, sp.end);
                }
                if (req_lo >= req_hi)
                    continue;

                std::vector<size_t> idxs;
                for (size_t i = 0; i < partials.size(); ++i) {
                    if (partials[i].buf_begin < req_hi && partials[i].buf_end > req_lo)
                        idxs.push_back(i);
                }
                std::sort(idxs.begin(), idxs.end(),
                          [&](size_t a, size_t b) { return partials[a].buf_begin < partials[b].buf_begin; });

                uint64_t cov = req_lo;
                for (size_t i : idxs) {
                    if (partials[i].buf_begin > cov)
                        break;
                    cov = std::max(cov, partials[i].buf_end);
                }
                if (cov < req_hi)
                    continue;

                PlannedUpload u{};
                u.texture_ptr = e.texture_ptr;
                u.entry_generation = e.generation;
                u.xg_desc = meta.xg_desc;
                u.source_kind = PlannedUpload::SourceKind::Coalesced;
                u.tiled_base_offset = req_lo;
                u.coalesced_total_bytes = req_hi - req_lo;
                u.dst_mip_offset = 0;
                u.full_mip_mask = (1u << m);
                u.first_layer = fl;
                u.layer_count = lc;
                if (!defer_coalesce_copy) {
                    u.coalesced_bytes.assign(static_cast<size_t>(req_hi - req_lo), 0u);
                    for (size_t i : idxs) {
                        const PartialSpan& q = partials[i];
                        const uint64_t lo = std::max(q.buf_begin, req_lo);
                        const uint64_t hi = std::min(q.buf_end, req_hi);
                        if (lo < hi) {
                            std::memcpy(u.coalesced_bytes.data() + (lo - req_lo), q.bytes.data() + (lo - q.buf_begin),
                                        static_cast<size_t>(hi - lo));
                        }
                    }
                } else {
                    u.coalesced_pieces.reserve(idxs.size());
                    // Capture pieces in ascending buf_begin order (matching overwrite precedence of the eager path),
                    // moving whole non-straddling PartialSpan vectors out with zero copy before trimming/erasing below.
                    for (size_t i : idxs) {
                        PartialSpan& q = partials[i];
                        const uint64_t lo = std::max(q.buf_begin, req_lo);
                        const uint64_t hi = std::min(q.buf_end, req_hi);
                        if (lo >= hi)
                            continue;
                        const bool keep_lo = q.buf_begin < req_lo;
                        const bool keep_hi = q.buf_end > req_hi;
                        if (!keep_lo && !keep_hi) {
                            u.coalesced_pieces.push_back(
                                CoalescedPiece{lo - req_lo, lo - q.buf_begin, hi - lo, std::move(q.bytes)});
                        } else {
                            const size_t src_off = static_cast<size_t>(lo - q.buf_begin);
                            const size_t len = static_cast<size_t>(hi - lo);
                            std::vector<uint8_t> slice(q.bytes.begin() + static_cast<ptrdiff_t>(src_off),
                                                       q.bytes.begin() + static_cast<ptrdiff_t>(src_off + len));
                            u.coalesced_pieces.push_back(CoalescedPiece{lo - req_lo, 0u, len, std::move(slice)});
                        }
                    }
                }

                // Trim consumed [req_lo, req_hi) out of each contributing PartialSpan rather than erasing it whole:
                // a single streaming chunk can straddle the boundary between mip m and mip m+1, and erasing the whole
                // span would drop the partial bytes already received for the neighboring mip.
                std::sort(idxs.begin(), idxs.end(), std::greater<size_t>());
                for (size_t i : idxs) {
                    PartialSpan& q = partials[i];
                    const bool keep_lo = q.buf_begin < req_lo;
                    const bool keep_hi = q.buf_end > req_hi;
                    if (!keep_lo && !keep_hi) {
                        partials.erase(partials.begin() + static_cast<ptrdiff_t>(i));
                    } else if (keep_lo && keep_hi) {
                        PartialSpan tail{};
                        tail.buf_begin = req_hi;
                        tail.buf_end = q.buf_end;
                        tail.first_layer = q.first_layer;
                        tail.layer_count = q.layer_count;
                        const size_t tail_off = static_cast<size_t>(req_hi - q.buf_begin);
                        tail.bytes.assign(q.bytes.begin() + static_cast<ptrdiff_t>(tail_off), q.bytes.end());
                        q.bytes.resize(static_cast<size_t>(req_lo - q.buf_begin));
                        q.buf_end = req_lo;
                        partials.push_back(std::move(tail));
                    } else if (keep_lo) {
                        q.bytes.resize(static_cast<size_t>(req_lo - q.buf_begin));
                        q.buf_end = req_lo;
                    } else {
                        const size_t shift = static_cast<size_t>(req_hi - q.buf_begin);
                        const size_t rem = static_cast<size_t>(q.buf_end - req_hi);
                        std::memmove(q.bytes.data(), q.bytes.data() + shift, rem);
                        q.bytes.resize(rem);
                        q.buf_begin = req_hi;
                    }
                }

                mark_planned(1u << m);
                ++res.multi_chunk_mips_assembled;
                res.uploads.push_back(std::move(u));
            }
        }
    }
    return res;
}

} // namespace host::gfx::textures
