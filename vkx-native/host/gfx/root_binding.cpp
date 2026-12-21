#include "gfx/root_binding.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "gfx/gfx_abi.h"

namespace host::gfx {

namespace {
[[noreturn]] void stop_binding(const char* why, const char* what, bool compute, uint64_t a, uint64_t b) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "root binding (%s): %s (0x%llx, 0x%llx)", compute ? "compute" : "graphics", what,
                  static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
    stop_loudly_reason("root_binding", why, buf, 0);
}
} // namespace

void require_root_key(uint32_t translated_for, uint32_t bound, uint32_t list_slot) {
    // Compared on the layout id (bits 31:16) and the two heap flags (0x400, 0x800): the programs of one set differ in
    // the other flags.
    constexpr uint32_t kCompared = 0xFFFF0000u | 0x400u | 0x800u;
    if (translated_for && (translated_for & kCompared) != (bound & kCompared)) {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "list slot %u: the pipeline was translated for root signature 0x%x, 0x%x is bound", list_slot,
                      translated_for, bound);
        stop_loudly_reason("root_binding", bound ? "root_key_mismatch" : "no_root_signature", buf, 0);
    }
}

// The plan: built once per signature per Close (cached in plan_cache_), read by every setter and draw after. The
// launch form is not the signature's to say (an RTS0 blob is the builder's and the game's own alike): it is the bound
// pipeline's, set by set_launch_form at the dispatch, and the plan serves both.
void RootBinder::set_signature(bool compute, const RootLayout* layout, uint32_t key) {
    Point& p = point_[compute];
    p.key = key;
    if (p.layout == layout)
        return; // D3D12 keeps the arguments when the same signature is set again
    p.layout = layout;
    p.key = key;
    ++const_gen_[compute];
    p.nparams = 0;
    p.pending = 0;
    p.stale = 0;
    p.tables = 0;
    p.validated_tables = 0;
    p.views = 0;
    p.arg_dwords = 0;
    p.const_dword_mask = 0;
    p.dirty = true;
    p.heaps_ok = true;
    p.blocks_dirty = true;
    p.param_dwords = 0;
    p.fits = true;
    p.table_param[0] = p.table_param[1] = p.table_param[2] = 0xFF;
    std::memset(p.push.args, 0, sizeof p.push.args);
    p.push.res_base = res_base_;
    p.push.smp_base = smp_base_;
    p.push.table_addr[0] = p.push.table_addr[1] = p.push.table_addr[2] = res_.final_va;
    p.push.table_addr[3] = smp_.final_va;
    p.push.table_addr[4] = 0;
    if (!layout)
        return;
    const Plan* cached = nullptr;
    for (uint32_t k = 0; k < plan_cache_count_; ++k)
        if (plan_cache_[k].layout == layout) {
            cached = &plan_cache_[k];
            break;
        }
    if (cached) {
        p.nparams = cached->nparams;
        p.param_dwords = cached->param_dwords;
        p.const_dword_mask = cached->const_dword_mask;
        p.tables = cached->tables;
        p.views = cached->views;
        p.fits = cached->fits;
        p.table_param[0] = cached->table_param[0];
        p.table_param[1] = cached->table_param[1];
        p.table_param[2] = cached->table_param[2];
        std::memcpy(p.param, cached->param, size_t(p.nparams) * sizeof(Param));
        std::memset(p.value, 0, size_t(p.nparams) * sizeof(p.value[0]));
        for (uint32_t i = 0; i < p.nparams; ++i)
            if (p.param[i].type == 1)
                std::memset(p.constants[i], 0, size_t(p.param[i].constants) * sizeof(uint32_t));
    } else {
        if (layout->parameters.size() > RootValues::kMaxParameters)
            stop_binding("too_many_parameters", "a root signature with more parameters than the layer tracks", compute,
                         layout->parameters.size(), RootValues::kMaxParameters);
        p.nparams = uint32_t(layout->parameters.size());
        std::memset(p.value, 0, p.nparams * sizeof(p.value[0]));
        uint32_t dw = 0, tables = 0;
        for (uint32_t i = 0; i < p.nparams; ++i) {
            const RootParameterLayout& r = layout->parameters[i];
            Param& q = p.param[i];
            q.type = uint8_t(r.parameter_type);
            q.table = 0xFF;
            q.dword = uint8_t(std::min(dw, 0xFFu));
            q.constants = 0;
            switch (r.parameter_type) {
            case 0:
                if (tables < 3) {
                    q.table = uint8_t(tables);
                    p.table_param[tables] = uint8_t(i);
                }
                ++tables;
                p.tables |= 1ull << i;
                dw += 1;
                break;
            case 1:
                if (r.constants.num_32bit_values > kMaxRootConstants)
                    stop_binding("too_many_constants", "more root constants in one parameter than the layer tracks",
                                 compute, r.constants.num_32bit_values, kMaxRootConstants);
                q.constants = uint8_t(r.constants.num_32bit_values);
                std::memset(p.constants[i], 0, size_t(q.constants) * sizeof(uint32_t));
                for (uint32_t j = 0; j < r.constants.num_32bit_values && dw + j < kMaxRootArgumentDwords; ++j)
                    p.const_dword_mask |= (1u << (dw + j));
                dw += r.constants.num_32bit_values;
                break;
            case 2:
            case 3:
            case 4:
                p.views |= 1ull << i;
                dw += 2;
                break;
            default:
                stop_binding("unknown_parameter_type", "a root parameter type the block cannot express (index, type)",
                             compute, i, r.parameter_type);
            }
        }
        p.param_dwords = dw;
        const uint32_t total_dw = dw + ((layout->flags & kRootHeapDirectlyIndexed) != 0) +
                                  ((layout->flags & kSamplerHeapDirectlyIndexed) != 0);
        p.fits = total_dw <= kMaxRootArgumentDwords;
        if (plan_cache_count_ < kPlanCacheCap) {
            Plan& slot = plan_cache_[plan_cache_count_++];
            slot.layout = layout;
            slot.nparams = p.nparams;
            slot.param_dwords = p.param_dwords;
            slot.const_dword_mask = p.const_dword_mask;
            slot.tables = p.tables;
            slot.views = p.views;
            slot.fits = p.fits;
            slot.table_param[0] = p.table_param[0];
            slot.table_param[1] = p.table_param[1];
            slot.table_param[2] = p.table_param[2];
            std::memcpy(slot.param, p.param, size_t(p.nparams) * sizeof(Param));
        }
    }
    // The register form's arguments must fit the block. A draw's are always in registers: refused here. A
    // dispatch's form is its pipeline's, so a signature too big for registers (the builder's) is refused only when a
    // dispatch reads it in registers (block_for).
    if (!p.fits && !compute)
        stop_binding("signature_exceeds_block",
                     "a root signature whose arguments do not fit the 64-byte parameter block", compute,
                     root_argument_dwords(*layout), kMaxRootArgumentDwords);
    if (p.registers()) {
        p.arg_dwords = p.param_dwords;
        if (layout->flags & kRootHeapDirectlyIndexed)
            p.push.args[p.arg_dwords++] = p.native_views ? 0u : uint32_t(res_.effective_gpu_va());
        if (layout->flags & kSamplerHeapDirectlyIndexed)
            p.push.args[p.arg_dwords++] = uint32_t(smp_.effective_gpu_va());
    }
    update_heaps_ok(p);
}

// The register form's block from the arguments as set: tables and constants written, views resolved at the next
// block_for, then the heap dwords (q41: resource then sampler).
void RootBinder::fill_registers(Point& p) {
    p.arg_dwords = p.param_dwords;
    std::memset(p.push.args, 0, sizeof p.push.args);
    for (uint32_t i = 0; i < p.nparams; ++i) {
        const Param& q = p.param[i];
        if (q.type == 0)
            p.push.args[q.dword] = uint32_t(p.value[i]);
        else if (q.type == 1)
            std::memcpy(&p.push.args[q.dword], p.constants[i], size_t(q.constants) * 4);
    }
    p.pending |= p.views;
    if (p.layout->flags & kRootHeapDirectlyIndexed)
        p.push.args[p.arg_dwords++] = p.native_views ? 0u : uint32_t(res_.effective_gpu_va());
    if (p.layout->flags & kSamplerHeapDirectlyIndexed)
        p.push.args[p.arg_dwords++] = uint32_t(smp_.effective_gpu_va());
    p.dirty = true;
}

void RootBinder::set_launch_form(bool table_form) {
    Point& p = point_[1];
    if (p.table_form == table_form)
        return;
    p.table_form = table_form;
    p.dirty = true;
    ++const_gen_[1];
    if (p.layout && p.registers())
        fill_registers(p);
}

const RootBinder::Param& RootBinder::param(bool compute, uint32_t index, uint8_t want_type, const char* what) {
    const Point& p = point_[compute];
    if (!p.layout)
        stop_binding("no_root_signature", "a root argument set before any root signature (index)", compute, index, 0);
    if (index >= p.nparams)
        stop_binding("param_index_oob", "an argument index outside the bound root signature", compute, index,
                     p.nparams);
    const Param& q = p.param[index];
    const bool view = want_type == 0xFE; // any root view
    if (view ? (q.type < 2 || q.type > 4) : q.type != want_type)
        stop_binding("param_kind_mismatch", what, compute, index, q.type);
    return q;
}

void RootBinder::update_table_block(Point& p, uint32_t index) {
    const Param& q = p.param[index];
    if (q.table == 0xFF)
        return;
    const uint64_t h = p.value[index];
    // The table's uniform block: the heap's buffer at the pointer rounded down to 64 (the program reads it at
    // (P & 63) + offset); a pointer outside the heap reads the heap's start (design 5.12).
    const uint64_t at =
        res_.contains_gpu_handle(h) ? res_.final_va + ((h - res_.effective_gpu_va()) & ~63ull) : res_.final_va;
    if (p.push.table_addr[q.table] != at) {
        p.push.table_addr[q.table] = at;
        p.blocks_dirty = true;
    }
}

void RootBinder::set_table(bool compute, uint32_t index, uint64_t gpu_handle) {
    const Param& q = param(compute, index, 0, "an argument of the wrong kind for its root parameter (index, type)");
    if (__builtin_expect(gpu_handle >> 32, 0))
        stop_binding("table_above_4gb", "a descriptor table outside the low 4 GiB", compute, gpu_handle, index);
    Point& p = point_[compute];
    const uint64_t bit = 1ull << index;
    if (p.value[index] == gpu_handle && (p.validated_tables & bit))
        return;
    p.value[index] = gpu_handle;
    p.stale &= ~bit;
    if (!p.registers()) {
        p.dirty = true;
    } else if (p.push.args[q.dword] != uint32_t(gpu_handle)) {
        p.push.args[q.dword] = uint32_t(gpu_handle);
        p.dirty = true;
    }
    // Fast path: when the resource heap is already bound and the handle lies inside it, validate and update the
    // uniform-block address now so the draw sees pending == 0.
    if (__builtin_expect(res_.contains_gpu_handle(gpu_handle), 1)) {
        p.validated_tables |= bit;
        p.pending &= ~bit;
        if (q.table != 0xFF) {
            const uint64_t at = res_.final_va + ((gpu_handle - res_.effective_gpu_va()) & ~63ull);
            if (p.push.table_addr[q.table] != at) {
                p.push.table_addr[q.table] = at;
                p.blocks_dirty = true;
            }
        }
    } else {
        p.validated_tables &= ~bit;
        p.pending |= bit; // checked against the heap at the draw (the heap may be set after the table)
    }
}

void RootBinder::set_view_kind_slow(bool compute, uint32_t index, uint8_t kind, uint64_t game_address) {
    const Param& q = param(compute, index, 0xFE, "an argument of the wrong kind for its root parameter (index, type)");
    if (__builtin_expect(kind && q.type != kind, 0))
        stop_binding("param_kind_mismatch",
                     "an argument of the wrong kind for its root parameter (index, parameter type)", compute, index,
                     q.type);
    Point& p = point_[compute];
    if (p.value[index] != game_address || !p.registers()) {
        p.value[index] = game_address;
        p.pending |= 1ull << index; // resolved at the draw, once
        p.dirty = true;
    }
}

void RootBinder::set_constants(bool compute, uint32_t index, uint32_t dest_offset, uint32_t count,
                               const uint32_t* values) {
    const Param& q = param(compute, index, 1, "an argument of the wrong kind for its root parameter (index, type)");
    if (__builtin_expect(uint64_t(dest_offset) + count > q.constants, 0)) {
        // XboxBvhBuilder.dll (BuildBVHSplits / BuildBVHSplits64, +0x1bb9a) passes sizeof(struct)/4 = 4 dwords
        // (uint64_t + uint32_t + zeroed 4-byte tail padding) into a 3-dword root-constants parameter whose shader
        // never reads the 4th dword. Accept zeroed tail padding within 16-byte struct alignment on a whole-parameter
        // write and clamp to q.constants; stop loudly on anything else.
        const uint32_t aligned = (uint32_t(q.constants) + 3u) & ~3u;
        bool zero_pad = dest_offset == 0 && q.constants > 0 && count <= aligned;
        for (uint32_t i = q.constants; zero_pad && i < count; ++i)
            zero_pad = values[i] == 0;
        if (!zero_pad)
            stop_binding("constants_oob", "root constants past their parameter", compute, uint64_t(dest_offset) + count,
                         q.constants);
        count = q.constants;
    }
    Point& p = point_[compute];
    if (count == 1) {
        const uint32_t v = values[0];
        p.constants[index][dest_offset] = v;
        if (p.registers()) {
            uint32_t& dst = p.push.args[q.dword + dest_offset];
            if (dst != v) {
                dst = v;
                p.dirty = true;
                ++const_gen_[compute];
            }
        } else {
            p.dirty = true;
            ++const_gen_[compute];
        }
        return;
    }
    std::memcpy(&p.constants[index][dest_offset], values, size_t(count) * 4);
    if (p.registers()) {
        uint32_t* dst = &p.push.args[q.dword + dest_offset];
        if (std::memcmp(dst, values, size_t(count) * 4) != 0) {
            std::memcpy(dst, values, size_t(count) * 4);
            p.dirty = true;
            ++const_gen_[compute];
        }
    } else {
        p.dirty = true;
        ++const_gen_[compute];
    }
}

void RootBinder::set_heaps(const HeapBinding& resource, const HeapBinding& sampler) {
    const uint64_t res_gpu = resource.effective_gpu_va();
    const uint64_t smp_gpu = sampler.effective_gpu_va();
    const bool res_changed = resource.game_va != res_.game_va || resource.final_va != res_.final_va ||
                             resource.bytes != res_.bytes || res_gpu != res_.effective_gpu_va();
    const bool smp_changed = sampler.game_va != smp_.game_va || sampler.final_va != smp_.final_va ||
                             sampler.bytes != smp_.bytes || smp_gpu != smp_.effective_gpu_va();
    if (!res_changed && !smp_changed)
        return;
    // The bases are handed to programs as `base + uint64_t(uint32_t(arg)) + offset`: canonical in 48 bits, so a heap
    // whose final address lies below the 32-bit register value is an upper-half (negative) value. When `gpu_va` is
    // explicitly provided (decoupled < 4 GiB GPU handle for a 48-bit ReBAR CPU VA), it must lie below 4 GiB and never
    // straddle the 4 GiB boundary. When `gpu_va == 0`, subtracting only uint32_t(game_va) keeps legacy 3-field
    // HeapBindings working (including Stop-5 sampler heaps above 4 GiB) while refusing 4 GiB straddles.
    if (resource.gpu_va && (resource.gpu_va >> 32))
        stop_binding("heap_above_4gb", "a resource heap gpu_va outside the low 4 GiB (gpu_va, bytes)", false,
                     resource.gpu_va, resource.bytes);
    if (sampler.gpu_va && (sampler.gpu_va >> 32))
        stop_binding("heap_above_4gb", "a sampler heap gpu_va outside the low 4 GiB (gpu_va, bytes)", false,
                     sampler.gpu_va, sampler.bytes);
    if (resource.game_va && resource.bytes > (1ull << 32) - uint64_t(uint32_t(res_gpu)))
        stop_binding("heap_straddles_4gb", "a resource heap straddling a 4 GiB boundary (gpu_va, bytes)", false,
                     res_gpu, resource.bytes);
    if (sampler.game_va && sampler.bytes > (1ull << 32) - uint64_t(uint32_t(smp_gpu)))
        stop_binding("heap_straddles_4gb", "a sampler heap straddling a 4 GiB boundary (gpu_va, bytes)", false, smp_gpu,
                     sampler.bytes);
    if (sampler.game_va && sampler.bytes > kSamplerHeapWindowBytes)
        stop_binding("sampler_heap_over_window",
                     "a sampler heap larger than the 64 KiB binding 3 window (gpu_va, bytes)", false, smp_gpu,
                     sampler.bytes);
    const uint64_t rb =
        resource.game_va ? program_address(resource.final_va - uint64_t(uint32_t(res_gpu)), "the resource heap's base")
                         : 0;
    const uint64_t sb = sampler.game_va
                            ? program_address(sampler.final_va - uint64_t(uint32_t(smp_gpu)), "the sampler heap's base")
                            : 0;
    for (int c = 0; c < 2; ++c) {
        Point& p = point_[c];
        // D3D12: tables set before the resource heap changes point into the old heap; they must be set again.
        if (res_changed) {
            p.validated_tables = 0;
            if (res_.game_va)
                for (uint32_t i = 0; i < p.nparams; ++i)
                    if ((p.tables >> i & 1) && p.value[i])
                        p.stale |= 1ull << i;
        }
        p.push.res_base = rb;
        p.push.smp_base = sb;
        if (p.layout && p.registers()) {
            uint32_t at = p.arg_dwords;
            if (p.layout->flags & kSamplerHeapDirectlyIndexed)
                p.push.args[--at] = uint32_t(smp_gpu);
            if (p.layout->flags & kRootHeapDirectlyIndexed)
                p.push.args[--at] = p.native_views ? 0u : uint32_t(res_gpu);
        }
        p.push.table_addr[3] = sampler.final_va;
        p.dirty = p.blocks_dirty = true;
    }
    res_ = resource;
    smp_ = sampler;
    res_base_ = rb;
    smp_base_ = sb;
    update_heaps_ok(point_[0]);
    update_heaps_ok(point_[1]);
    for (int c = 0; c < 2; ++c)
        for (uint32_t i = 0; i < point_[c].nparams; ++i)
            update_table_block(point_[c], i);
}

bool RootBinder::prepare_point(bool compute, FnRef<uint64_t(uint64_t)> resolve,
                               FnRef<uint64_t(const uint8_t*, uint32_t)> place_table, bool& out_blocks_changed) {
    Point& p = point_[compute];
    if (__builtin_expect(!p.layout, 0))
        stop_binding("no_root_signature",
                     compute ? "a dispatch with no root signature bound" : "a draw with no root signature bound",
                     compute, 0, 0);
    if (__builtin_expect(!p.table_form && !p.fits, 0))
        stop_binding("signature_exceeds_block",
                     "a dispatch whose pipeline reads its arguments in registers, under a root signature whose "
                     "arguments do not fit the 64-byte parameter block",
                     compute, root_argument_dwords(*p.layout), kMaxRootArgumentDwords);
    if (__builtin_expect(!p.heaps_ok, 0))
        stop_binding("heap_not_bound", "the signature reads a heap that is not bound (flags)", compute, p.layout->flags,
                     0);
    if (__builtin_expect((p.pending | p.stale) != 0, 0)) { // a 64-bit mask: __builtin_expect takes a long
        if (p.stale & p.tables)
            stop_binding("table_stale_after_heap_change",
                         "a descriptor table set before SetDescriptorHeaps changed the resource heap", compute,
                         uint64_t(__builtin_ctzll(p.stale)), p.value[__builtin_ctzll(p.stale)]);
        // Only what was set since the last draw: tables not validated inline, views resolved once.
        for (uint64_t m = p.pending; m; m &= m - 1) {
            const uint32_t i = uint32_t(__builtin_ctzll(m));
            const Param& q = p.param[i];
            if (q.type == 0) {
                const uint64_t h = p.value[i];
                if (!res_.contains_gpu_handle(h))
                    stop_binding("table_outside_heap",
                                 "a descriptor table outside the bound resource heap (handle, heap)", compute, h,
                                 res_.effective_gpu_va());
                p.validated_tables |= 1ull << i;
                update_table_block(p, i);
            } else if (p.registers()) {
                uint64_t a = 0;
                if (__builtin_expect(p.native_views, 0)) {
                    // native-v1: {heap index, byte offset} (native_binding_abi.h kRootViewIndexDword).
                    if (!native_resolver_)
                        stop_binding("native_view_resolver_missing",
                                     "a native-v1 pipeline's root view with no native view resolver", compute, i, 0);
                    a = p.value[i] ? native_resolver_->native_root_view_words(q.type, p.value[i]) : 0;
                } else {
                    // Truncated to 48 bits (root_view_address) for ORed descriptor fields such as stride.
                    a = p.value[i] ? root_view_address(resolve(p.value[i]), "a root view") : 0;
                }
                p.push.args[q.dword] = uint32_t(a);
                p.push.args[q.dword + 1] = uint32_t(a >> 32);
            }
        }
        p.pending = 0;
    }
    if (__builtin_expect(p.table_form, 0)) {
        if (p.native_views)
            stop_binding("native_view_root_table", "a native-v1 pipeline launched in the root-table form", compute, 0,
                         0);
        // A fresh table per dispatch: the GPU reads each dispatch's own copy while the list's arguments move on.
        // Resolve root views to device addresses directly (no RangeTable lookup).
        uint64_t resolved[RootValues::kMaxParameters];
        for (uint32_t i = 0; i < p.nparams; ++i) {
            const uint8_t t = p.param[i].type;
            const uint64_t raw = p.value[i] & RootValues::kValueMask;
            resolved[i] = (t >= 2 && raw) ? program_address(resolve(raw), "a root view") : raw;
        }
        uint8_t* table = table_scratch_; // a member, not the stack: keeps this function's frame small
        const uint32_t n = pack_root_table(*p.layout, resolved, p.constants, table);
        if (!place_table)
            stop_binding("table_placement_missing", "a root-table signature with nowhere to place its table", compute,
                         n, 0);
        const uint64_t d = place_table(table, n), a = program_address(d, "a root table");
        p.push.args[0] = uint32_t(a), p.push.args[1] = uint32_t(a >> 32);
        p.arg_dwords = 2;
        if (p.push.table_addr[4] != d)
            p.push.table_addr[4] = d, p.blocks_dirty = true;
        p.dirty = true;
    }
    if (__builtin_expect(null_table_addr_ != 0, 0)) {
        // RTX 30/40 probe: a table-block address of 0 (no resource heap, or no root table) becomes the all-zero span,
        // so a program reading that block reads zeros instead of address 0.
        for (uint32_t t = 0; t < 5; ++t)
            if (p.push.table_addr[t] == 0) {
                p.push.table_addr[t] = null_table_addr_;
                p.blocks_dirty = true;
                null_table_hits_ |= 1u << t;
            }
    }
    const bool switched = last_pushed_ != int(compute);
    out_blocks_changed = p.blocks_dirty || switched;
    p.blocks_dirty = false;
    const bool push_params = p.dirty || switched;
    p.dirty = false;
    last_pushed_ = int(compute);
    return push_params;
}

bool RootBinder::block_for_changed(bool compute, FnRef<uint64_t(uint64_t)> resolve, ParameterBlock& out,
                                   FnRef<uint64_t(const uint8_t*, uint32_t)> place_table, TableBlocks* blocks,
                                   bool* blocks_changed) {
    bool bc = false;
    const bool push_params = prepare_point(compute, resolve, place_table, bc);
    const Point& p = point_[compute];
    if (blocks) {
        if (blocks_changed)
            *blocks_changed = bc;
        if (bc)
            std::memcpy(blocks->addr, p.push.table_addr, sizeof blocks->addr);
    }
    if (!push_params)
        return false;
    std::memcpy(&out, &p.push, kParameterBlockBytes);
    out.arg_dwords = p.arg_dwords;
    return true;
}

RootBinder::PushSpan RootBinder::prepare_push(bool compute, FnRef<uint64_t(uint64_t)> resolve,
                                              FnRef<uint64_t(const uint8_t*, uint32_t)> place_table,
                                              const uint32_t dispatch_block[4], bool dispatch_dirty,
                                              uint64_t range_word, bool force_full, uint64_t zero_span_addr,
                                              uint64_t quad_sample_mask) {
    bool bc = false;
    const bool push_params = prepare_point(compute, resolve, place_table, bc);
    Point& p = point_[compute];
    if (__builtin_expect(force_full, 0)) {
        std::memcpy(p.push.dispatch, dispatch_block, 16);
        point_[0].push.range_word = point_[1].push.range_word = range_word;
        point_[0].push.zero_span_addr = point_[1].push.zero_span_addr = zero_span_addr;
        point_[0].push.quad_sample_mask = point_[1].push.quad_sample_mask = quad_sample_mask;
        return {&p.push, 0, sizeof(PushBuf)};
    }
    if (push_params && (bc || dispatch_dirty)) {
        std::memcpy(p.push.dispatch, dispatch_block, 16);
        return {&p.push, 0, bc ? uint32_t(kTableBlocksPushOffset + sizeof(TableBlocks::addr)) : uint32_t(80)};
    }
    if (push_params)
        return {&p.push, 0, kParameterBlockBytes};
    if (dispatch_dirty && bc) {
        std::memcpy(p.push.dispatch, dispatch_block, 16);
        return {p.push.dispatch, kParameterBlockBytes, uint32_t(16 + sizeof(TableBlocks::addr))};
    }
    if (bc)
        return {p.push.table_addr, kTableBlocksPushOffset, uint32_t(sizeof(TableBlocks::addr))};
    if (dispatch_dirty) {
        std::memcpy(p.push.dispatch, dispatch_block, 16);
        return {p.push.dispatch, kParameterBlockBytes, 16};
    }
    return {};
}

void RootBinder::snapshot_compute_registers(FnRef<uint64_t(uint64_t)> resolve, uint64_t& out_res_base,
                                            uint64_t& out_smp_base, uint32_t (&out_args)[kMaxRootArgumentDwords],
                                            uint64_t (&out_tables)[5]) {
    bool bc = false;
    (void)prepare_point(true, resolve, {}, bc);
    Point& p = point_[1];
    out_res_base = p.push.res_base;
    out_smp_base = p.push.smp_base;
    std::memcpy(out_args, p.push.args, sizeof out_args);
    std::memcpy(out_tables, p.push.table_addr, sizeof out_tables);
    // prepare_point cleared dirty/blocks_dirty without pushing to the GPU; keep them marked so a subsequent
    // bind_arguments() (e.g. singleton holdback flush) still emits the updated push data.
    p.dirty = true;
    p.blocks_dirty = true;
}

void RootBinder::snapshot_graphics_registers(FnRef<uint64_t(uint64_t)> resolve, uint64_t& out_res_base,
                                             uint64_t& out_smp_base, uint32_t (&out_args)[kMaxRootArgumentDwords],
                                             uint64_t (&out_tables)[5], uint32_t (&out_table_heap_off)[4]) {
    bool bc = false;
    (void)prepare_point(false, resolve, {}, bc);
    Point& p = point_[0];
    out_res_base = p.push.res_base;
    out_smp_base = p.push.smp_base;
    std::memcpy(out_args, p.push.args, sizeof out_args);
    std::memcpy(out_tables, p.push.table_addr, sizeof out_tables);
    const uint64_t res_gpu = res_.effective_gpu_va();
    for (uint32_t t = 0; t < 3; ++t) {
        const uint8_t param_idx = p.table_param[t];
        if (param_idx != 0xFF && res_.contains_gpu_handle(p.value[param_idx]))
            out_table_heap_off[t] = uint32_t(p.value[param_idx] - res_gpu);
        else
            out_table_heap_off[t] = 0u;
    }
    out_table_heap_off[3] = 0u;
    // prepare_point cleared dirty/blocks_dirty without pushing to the GPU; keep them marked so a subsequent
    // bind_arguments() (e.g. singleton holdback flush) still emits the updated push data.
    p.dirty = true;
    p.blocks_dirty = true;
}

uint32_t RootBinder::compute_resource_table_dwords() const noexcept {
    const Point& p = point_[1];
    uint32_t dwords = 0;
    for (uint64_t tables = p.tables; tables; tables &= tables - 1) {
        const uint32_t i = uint32_t(__builtin_ctzll(tables));
        const auto& ranges = p.layout->parameters[i].ranges;
        if (std::ranges::any_of(ranges, [](const auto& r) { return r.range_type != 3; }))
            dwords |= 1u << p.param[i].dword;
    }
    return dwords;
}

} // namespace host::gfx
