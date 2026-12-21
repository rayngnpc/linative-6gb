// perf-frametime gate 67: access census hooks in the translator (vk_census.h).
#include "gfx/vk_translate_internal.h"
#include "gfx/vk_census.h"
#include "gfx/fssm_used_resources.h"
#include "gfx/desc/root_signature.h"

#include "census/spv_census.h"

#include <algorithm>

namespace host::gfx::xlat_detail {

census::Granule* Translator::census_granule() {
    if (!rec_ || !census::active(ctx_, rec_->closed_frame))
        return nullptr;
    if (census_rec_ != rec_ || !rec_->census || rec_->census->frame != rec_->closed_frame) {
        rec_->census = std::make_shared<census::RecCensus>();
        rec_->census->frame = rec_->closed_frame;
        rec_->census->rec_id = rec_->diag_rec_id;
        rec_->census->compute_family = compute_family_;
        census_rec_ = rec_;
        census_cur_ = -1;
        census_op_ = 0;
        rec_->census->begin_ms = census::wall_ms();
        std::fprintf(stderr, "[gfx] census: record_begin rec %u frame %llu pass %u%s gpu %d t %.1f ms\n", rec_->diag_rec_id,
                     static_cast<unsigned long long>(rec_->closed_frame), cur_pass_id_,
                     compute_family_ ? " (compute list)" : "", census::gpu_frame(ctx_, rec_->closed_frame) ? 1 : 0,
                     rec_->census->begin_ms);
        std::fflush(stderr);
    }
    auto& v = rec_->census->granules;
    ++census_op_;
    if (census_cur_ < 0 || v[size_t(census_cur_)].pass != cur_pass_id_ ||
        v[size_t(census_cur_)].dispatches + v[size_t(census_cur_)].draws >= census::kOpsPerGranule) {
        v.emplace_back();
        census_cur_ = int(v.size()) - 1;
        v.back().pass = cur_pass_id_;
        v.back().op_lo = census_op_;
    }
    census::Granule& g = v[size_t(census_cur_)];
    g.op_hi = census_op_;
    return &g;
}

namespace {
void note_program(std::vector<uint64_t>& v, uint64_t h) {
    if (h && std::find(v.begin(), v.end(), h) == v.end() && v.size() < 64)
        v.push_back(h);
}
std::string image_key_of(const Image* img) {
    return img ? census::image_key(img->guest_va, img->width, img->height, img->dxgi_format) : std::string();
}
} // namespace

// After the dispatch's compute pipeline is bound: the census variant and the granule's bitmaps, plus what the host
// knows (the program's static table slots at the bound tables, the root views).
void Translator::census_dispatch() {
    if (rec_ && census::prebuild(ctx_, rec_->closed_frame))
        census_request(st_.pso);
    census::Granule* g = census_granule();
    if (!g)
        return;
    ++g->dispatches;
    const uint64_t prog = pipeline_program_hash(st_.pso);
    note_program(g->programs, prog);
    if (binder_ && !g->gpu_va && !g->untraced && census::gpu_frame(ctx_, rec_->closed_frame)) {
        const HeapBinding& heap = binder_->resource_heap();
        g->heap_game_va = heap.game_va;
        g->heap_bytes = heap.bytes;
        census::alloc_bitmaps(ctx_, heap.final_va, heap.bytes, g->gpu_va, g->gpu_cpu);
    }
    const VkPipeline cp = g->gpu_va ? pipeline_census(st_.pso) : VK_NULL_HANDLE;
    if (cp) {
        bind_guest_pipeline(true, cp);
        const uint64_t a = g->gpu_va;
        push_data(xlat::CensusLayout::kPushOffset, &a, sizeof a);
        ++g->traced;
    } else {
        ++g->untraced;
        g->flags |= 4u;
        note_program(g->untraced_programs, prog);
    }
    if (!binder_)
        return;
    const HeapBinding& heap = binder_->resource_heap();
    if (g->heap_game_va == 0) {
        g->heap_game_va = heap.game_va;
        g->heap_bytes = heap.bytes;
    }
    const ShaderUsedTableSlots* used = pipeline_used_table_slots(st_.pso);
    if (!used || !used->known || used->dynamic_table_mask)
        g->flags |= 1u;
    if (used && used->known)
        for (const ShaderUsedTableSlots::Slot& s : used->slots) {
            const uint64_t va = binder_->view_value(true, s.param);
            if (heap.game_va && va >= heap.game_va && va < heap.game_va + heap.bytes)
                g->table_slots.push_back(uint32_t((va - heap.game_va) / 32u) + s.slot);
        }
    const RootLayout* lay = binder_->layout(true);
    for (uint64_t views = binder_->views_mask(true); views; views &= views - 1u) {
        const uint32_t i = uint32_t(__builtin_ctzll(views));
        const uint64_t va = binder_->view_value(true, i);
        const uint32_t type = lay && i < lay->parameters.size() ? lay->parameters[i].parameter_type : 3u;
        if (va && g->root_views.size() < 256)
            g->root_views.push_back({va, type});
    }
}

// gate 67c: the draw's pipeline bind in a GPU census granule: the census twin of `pipeline` (pass 53's listed
// programs), the granule's bitmaps allocated on first use and their address pushed at byte 184.
VkPipeline Translator::census_bind_gfx(VkPipeline pipeline) {
    census::Granule* g = census_gfx_g_;
    const VkPipeline cg = reinterpret_cast<VkPipeline>(census::gfx_lookup(reinterpret_cast<uint64_t>(pipeline)));
    if (!cg || !g || !binder_)
        return pipeline;
    if (!g->gpu_va && !g->untraced) {
        const HeapBinding& heap = binder_->resource_heap();
        g->heap_game_va = heap.game_va;
        g->heap_bytes = heap.bytes;
        census::alloc_bitmaps(ctx_, heap.final_va, heap.bytes, g->gpu_va, g->gpu_cpu);
    }
    if (!g->gpu_va)
        return pipeline;
    const uint64_t a = g->gpu_va;
    push_data(xlat::CensusLayout::kPushOffset, &a, sizeof a);
    ++g->traced; // a traced draw (its shader reads and writes are in the bitmaps)
    return cg;
}

// Before a draw: its render / depth targets are written; its shaders' reads are not instrumented (flag 2).
void Translator::census_draw() {
    census_gfx_g_ = nullptr;
    census::Granule* g = census_granule();
    if (!g)
        return;
    ++g->draws;
    // gate 67c: in a GPU frame the draw's own pipeline bind may take a registered census twin (census_bind_gfx)
    const bool gfx_traced = false;
    if (binder_ && census::gpu_frame(ctx_, rec_->closed_frame))
        census_gfx_g_ = g;
    // gate 67b: the draw's reads the host can name: its programs' static table slots at the bound graphics tables and its
    // root views; a pipeline that indexes the heap directly (or whose slots are unknown / dynamic) keeps flag 2
    if (binder_) {
        const HeapBinding& heap = binder_->resource_heap();
        const ShaderUsedTableSlots* used = st_.pso ? pipeline_used_table_slots(st_.pso) : nullptr;
        const RootLayout* lay = binder_->layout(false);
        const bool direct = lay && (lay->flags & kRootHeapDirectlyIndexed) != 0u;
        if (!gfx_traced && (!used || !used->known || used->dynamic_table_mask || direct))
            g->flags |= 2u;
        if (used && used->known)
            for (const ShaderUsedTableSlots::Slot& s : used->slots) {
                const uint64_t va = binder_->view_value(false, s.param);
                if (heap.game_va && va >= heap.game_va && va < heap.game_va + heap.bytes)
                    g->table_slots.push_back(uint32_t((va - heap.game_va) / 32u) + s.slot);
            }
        if (g->heap_game_va == 0) {
            g->heap_game_va = heap.game_va;
            g->heap_bytes = heap.bytes;
        }
        for (uint64_t views = binder_->views_mask(false); views; views &= views - 1u) {
            const uint32_t i = uint32_t(__builtin_ctzll(views));
            const uint64_t va = binder_->view_value(false, i);
            const uint32_t type = lay && i < lay->parameters.size() ? lay->parameters[i].parameter_type : 3u;
            if (va && g->root_views.size() < 256 &&
                std::find(g->root_views.begin(), g->root_views.end(), std::make_pair(va, type)) == g->root_views.end())
                g->root_views.push_back({va, type});
        }
    } else {
        g->flags |= 2u;
    }
    note_program(g->programs, st_.pso ? pipeline_program_hash(st_.pso) : 0);
    for (uint32_t i = 0; i < st_.rtv_count && i < 8; ++i) // a plain lookup: a stale target is skipped, never stopped on
        if (st_.rtvs[i].descriptor_kind() == DescriptorKind::Rtv)
            if (ImageView* v = ctx_.views().lookup(st_.rtvs[i].payload))
                census::note_key(g->writes, image_key_of(v->image));
    if (st_.has_dsv && st_.dsv.descriptor_kind() == DescriptorKind::Dsv) // gate 69: a read (depth test); census_depth
        if (ImageView* v = ctx_.views().lookup(st_.dsv.payload))          // notes the write when the draw writes it
            census::note_key(g->reads, image_key_of(v->image));
}

// gate 69: after a draw's state is final: its depth target is written only when depth writes are on for it
// (depth_written); a stencil-writable view without depth writes is a possible write ("?").
void Translator::census_depth(Image* depth_written) {
    if (census_cur_ < 0 || census_rec_ != rec_ || !rec_ || !rec_->census || rec_->census->frame != rec_->closed_frame ||
        size_t(census_cur_) >= rec_->census->granules.size())
        return;
    census::Granule& g = rec_->census->granules[size_t(census_cur_)];
    if (depth_written)
        census::note_key(g.writes, image_key_of(depth_written));
    else if (active_dsv_ && dsv_any_writable(active_dsv_, active_dsv_flags_))
        census::note_key(g.writes, image_key_of(active_dsv_->image) + "?");
}

// Copies and clears: their destinations are written, their sources read.
void Translator::census_copy(const Image* dst, const Image* src, uint64_t dst_va, uint64_t src_va, uint64_t bytes) {
    census::Granule* g = census_granule();
    if (!g)
        return;
    if (dst)
        census::note_key(g->writes, image_key_of(dst));
    if (src)
        census::note_key(g->reads, image_key_of(src));
    if (dst_va)
        census::note_key(g->writes, census::range_key(dst_va, bytes));
    if (src_va)
        census::note_key(g->reads, census::range_key(src_va, bytes));
}
void Translator::census_clear(const HostDescriptor& d, DescriptorKind kind) {
    if (!census::enabled() || d.descriptor_kind() != kind)
        return;
    census::Granule* g = census_granule();
    if (!g)
        return;
    if (ImageView* v = ctx_.views().lookup(d.payload))
        census::note_key(g->writes, image_key_of(v->image));
}

} // namespace host::gfx::xlat_detail
