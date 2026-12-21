#pragma once

// Binding at draw and dispatch time: what a list has
// set for each bind point (root signature, tables, views, constants) and which descriptor heaps are bound, turned into
// what the next draw (graphics) or dispatch (compute) pushes:
//   - the parameter block (push bytes 0-63, root_args.h), and
//   - the five table-block addresses (push bytes 80-119, TableBlocks below; translator design 5.12): descriptor
//     tables 0-2 read as uniform blocks at the table pointer rounded down to 64 inside the resource heap's buffer,
//     the sampler heap's start, the builder's root table. Nothing is read or copied: the GPU reads the game's
//     descriptor memory when the draw executes.
// Push data is one range shared by both bind points, so a point whose block was not the last one pushed is pushed
// again.
//
// Cost: the work is done when something is set, not at every draw.
// Setting a signature builds its plan once (each parameter's kind and dword offset, which parameters are tables 0-2);
// a setter checks against the plan and writes its words straight into the block; a root view is resolved (the memory
// component's lock) only when its address changes. A draw with nothing changed tests two flags and returns.
//
// D3D12 rules kept: setting a root signature that differs from the bound one discards that bind point's arguments;
// SetDescriptorHeaps applies to both bind points, and tables set before it changes the resource heap must be set
// again. What stops loudly: no root signature at a draw; an argument index outside the signature, or of the wrong kind
// for its parameter; constants past their parameter; a table outside the bound resource heap; a stale table; a heap
// the signature indexes directly that is not bound; an address not canonical in 48 bits (a root table's: 40).

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "gfx/native_buffer_abi.h"
#include "gfx/root_args.h"

namespace host::gfx {

struct HeapBinding {
    uint64_t game_va = 0;  // the heap's first descriptor (real CPU VA h->cpu_start; may be >= 4 GiB for ReBAR)
    uint64_t final_va = 0; // the memory component's final device address of the same byte
    uint64_t bytes = 0;    // its extent: a table handle must lie inside it
    uint64_t gpu_va = 0;   // the heap's < 4 GiB GPU descriptor handle start (0 => same as game_va)

    uint64_t effective_gpu_va() const noexcept { return gpu_va ? gpu_va : game_va; }
    uint64_t cpu_va_for(uint64_t gpu_handle) const noexcept { return game_va + (gpu_handle - effective_gpu_va()); }
    bool contains_gpu_handle(uint64_t gpu_handle) const noexcept {
        const uint64_t g = effective_gpu_va();
        return game_va != 0 && g != 0 && bytes != 0 && gpu_handle >= g && (gpu_handle - g) < bytes;
    }
};

// Lightweight bound root-view or root-table snapshot captured into Recording on pipeline/op transitions for
// hang diagnostics (zero allocations once Recording vectors are warmed; no raw RootLayout pointers that could dangle).
struct BoundRootInput {
    uint8_t slot = 0;
    uint8_t table_ordinal = 0;   // 0-based ordinal among table params (for DeclaredBufferSlot correlation)
    uint16_t declared_slots = 0; // 0 = unknown/unbounded (dumper falls back to 16)
    uint16_t bound_slots = 0;    // 0 = unknown/unbounded or matches declared_slots
    uint64_t guest_va = 0;
    uint64_t dev_va = 0;
};

// Push bytes 80-119: the device addresses of the five uniform blocks (descriptor-heap mapping source PUSH_ADDRESS,
// set 2 bindings 0-4; vk_init.cpp create_heap_compute_pipeline).
inline constexpr uint32_t kTableBlocksPushOffset = 80;
inline constexpr uint32_t kTableBlockSet = 2;
struct TableBlocks {
    uint64_t addr[5] = {}; // tables 0-2 (rounded down to 64), the sampler heap's start, the builder's root table
};

// Set 2 binding 3 maps the bound shader-visible sampler heap's start as one uniform block, and lifted overrides index
// it dynamically over this whole window (shader_overrides/sampler_heap.hlsli): Vulkan's maxUniformBufferRange floor
// on our targets, 4,096 16-byte samplers (D3D12's shader-visible limit is 2,048 = 32 KiB). set_heaps stops loudly on
// a larger sampler heap.
inline constexpr uint64_t kSamplerHeapWindowBytes = 64 * 1024;

// A non-owning callable reference: what std::function costs per call (construction, an indirect call through its
// manager) without it.
template <typename Sig> class FnRef;
template <typename R, typename... A> class FnRef<R(A...)> {
  public:
    template <typename F, typename = std::enable_if_t<!std::is_same_v<std::decay_t<F>, FnRef>>>
    FnRef(F&& f) noexcept // NOLINT: implicit, like a function argument
        : obj_(const_cast<void*>(static_cast<const void*>(&f))),
          call_([](void* o, A... a) -> R { return (*static_cast<std::remove_reference_t<F>*>(o))(a...); }) {}
    FnRef() noexcept = default;
    R operator()(A... a) const { return call_(obj_, a...); }
    explicit operator bool() const noexcept { return call_ != nullptr; }

  private:
    void* obj_ = nullptr;
    R (*call_)(void*, A...) = nullptr;
};

// A pipeline's translation states the root-signature key it was made for (0: not stated); a dispatch or draw under a
// bound signature with another layout id or other heap flags stops loudly. Other flag bits may differ.
void require_root_key(uint32_t translated_for, uint32_t bound, uint32_t list_slot);

// A native-v1 pipeline's root views (native_binding_abi.h): instead of a device address, a root CBV/SRV/UAV argument
// carries a heap index (dword 0) and a byte offset inside that descriptor (dword 1). VkDeviceContext implements this.
class NativeRootViewResolver {
  public:
    // `param_type`: the root parameter's D3D12_ROOT_PARAMETER_TYPE (2 CBV, 3 SRV, 4 UAV); `game_address` non-zero.
    // Returns index | uint64_t(byte_offset) << 32.
    virtual uint64_t native_root_view_words(uint8_t param_type, uint64_t game_address) = 0;

  protected:
    ~NativeRootViewResolver() = default;
};

class RootBinder {
  public:
    // Reset to initial empty state for reuse across List::Close calls without zeroing the 16 KiB constants array.
    void reset() noexcept {
        for (int c = 0; c < 2; ++c) {
            Point& p = point_[c];
            p.layout = nullptr;
            p.key = 0;
            p.nparams = 0;
            p.table_form = false;
            p.fits = true;
            p.param_dwords = 0;
            p.arg_dwords = 0;
            p.views = 0;
            p.pending = 0;
            p.stale = 0;
            p.tables = 0;
            p.validated_tables = 0;
            p.const_dword_mask = 0;
            p.push = PushBuf{};
            p.native_views = false;
            p.dirty = true;
            p.heaps_ok = true;
            p.blocks_dirty = true;
            p.table_param[0] = p.table_param[1] = p.table_param[2] = 0xFF;
        }
        res_ = {};
        smp_ = {};
        res_base_ = 0;
        smp_base_ = 0;
        last_pushed_ = -1;
        plan_cache_count_ = 0;
        ++const_gen_[0];
        ++const_gen_[1];
    }
    // `key`: the signature's console cache key as the device computed it at creation (slot 16).
    void set_signature(bool compute, const RootLayout* layout, uint32_t key = 0);
    // The launch form of the bound compute pipeline (translator design 5.11): true when its translation reads the
    // builder's root table, false when it reads its arguments in registers. The form is the program's, not the
    // signature's (the game's own signatures are RTS0 too, serialized from their PRIV parts), so the layer sets it at
    // each dispatch from the pipeline it binds. Draws always read registers.
    void set_launch_form(bool table_form);
    bool table_form() const noexcept { return point_[1].table_form; }
    // Whether the bound pipeline of a bind point is native-v1 (its override's `.desc` says `abi native-v1`): its root
    // views take NativeRootViewResolver's words, not addresses, and its trailing `kRootHeapDirectlyIndexed` argument is
    // 0 (byte offset inside `gNativeHeapWords`, which already begins at the bound resource heap). Set at each draw or
    // dispatch from the pipeline, like the launch form; a change re-resolves every bound view at the next block.
    void set_native_views(bool compute, bool native) noexcept {
        Point& p = point_[compute];
        if (p.native_views == native)
            return;
        p.native_views = native;
        if (p.layout && p.registers() && (p.layout->flags & kRootHeapDirectlyIndexed))
            p.push.args[p.param_dwords] = native ? 0u : uint32_t(res_.effective_gpu_va());
        p.pending |= p.views;
        p.dirty = true;
    }
    bool native_views(bool compute) const noexcept { return point_[compute].native_views; }
    void set_native_view_resolver(NativeRootViewResolver* resolver) noexcept { native_resolver_ = resolver; }
    // From a SetRootTable / SetRootView record: aux = index (bits 23:0) | view kind (30:24) | compute (31).
    void set_table_record(uint32_t aux, uint64_t gpu_handle) { set_table(aux >> 31, aux & 0xFFFFFF, gpu_handle); }
    // aux bits 30:24: the setter's view kind (0 CBV, 1 SRV, 2 UAV), checked against the parameter's type.
    void set_view_record(uint32_t aux, uint64_t game_address) {
        set_view_kind(aux >> 31, aux & 0xFFFFFF, 2 + ((aux >> 24) & 3), game_address);
    }
    void set_table(bool compute, uint32_t index, uint64_t gpu_handle);
    void set_view_kind(bool compute, uint32_t index, uint8_t kind, uint64_t game_address) {
        Point& p = point_[compute];
        if (__builtin_expect(p.layout != nullptr && index < p.nparams, 1)) {
            const uint8_t pt = p.param[index].type;
            if (__builtin_expect(kind ? (pt == kind) : (pt >= 2 && pt <= 4), 1)) {
                if (p.value[index] != game_address || !p.registers()) {
                    p.value[index] = game_address;
                    p.pending |= 1ull << index; // resolved at the draw, once
                    p.dirty = true;
                }
                return;
            }
        }
        set_view_kind_slow(compute, index, kind, game_address);
    }
    void set_view(bool compute, uint32_t index, uint64_t game_address) {
        set_view_kind(compute, index, 0, game_address);
    }
    void set_constants(bool compute, uint32_t index, uint32_t dest_offset, uint32_t count, const uint32_t* values);
    // heaps[0]: the CBV/SRV/UAV heap, heaps[1]: the sampler heap (either may be absent: game_va 0).
    void set_heaps(const HeapBinding& resource, const HeapBinding& sampler);

    // The block for a draw (compute = false) or dispatch. Returns true when it must be pushed: it changed, or the
    // other bind point pushed last. `resolve` gives a root view's final address (called only for views set since the
    // last draw). For a dispatch in the root-table form (set_launch_form) the arguments are packed as a root table and
    // handed to `place_table(bytes, size)`, which returns its device address (the fifth table block's); the block's
    // argument dwords 0-1 carry that device address directly.
    // `blocks`, when given, receives the five table-block addresses and `*blocks_changed` whether they changed since
    // they were last handed out.
    // Nothing set since this point's block was pushed (the common draw): a few loads and compares, inline. A caller
    // may test it first and skip building what block_for's slow path needs.
    bool unchanged(bool compute) const noexcept {
        const Point& p = point_[compute];
        return !(p.pending | p.stale) && !p.dirty && !p.blocks_dirty && p.heaps_ok && !p.table_form &&
               last_pushed_ == int(compute);
    }
    bool block_for(bool compute, FnRef<uint64_t(uint64_t)> resolve, ParameterBlock& out,
                   FnRef<uint64_t(const uint8_t*, uint32_t)> place_table = {}, TableBlocks* blocks = nullptr,
                   bool* blocks_changed = nullptr) {
        if (__builtin_expect(unchanged(compute), 1)) {
            if (blocks_changed)
                *blocks_changed = false;
            return false;
        }
        return block_for_changed(compute, resolve, out, place_table, blocks, blocks_changed);
    }

    // Zero-copy push path for vk_translate.cpp: prepares the contiguous 152-byte push buffer in place
    // ([ParameterBlock(64) | dispatch(16) | TableBlocks(40) | range_word(8) | zero_span(8) | reserved(8) |
    //   quad_sample_mask(8)]) and returns the exact slice to push.
    struct PushSpan {
        const void* data = nullptr;
        uint32_t offset = 0;
        uint32_t bytes = 0;
    };
    PushSpan prepare_push(bool compute, FnRef<uint64_t(uint64_t)> resolve,
                          FnRef<uint64_t(const uint8_t*, uint32_t)> place_table, const uint32_t dispatch_block[4],
                          bool dispatch_dirty, uint64_t range_word, bool force_full, uint64_t zero_span_addr = 0,
                          uint64_t quad_sample_mask = ~0ull);
    // Validates & resolves the current compute register-form root arguments and TableBlocks into caller-owned storage
    // (for batched compute dispatch instancing) without emitting push data.
    void snapshot_compute_registers(FnRef<uint64_t(uint64_t)> resolve, uint64_t& out_res_base, uint64_t& out_smp_base,
                                    uint32_t (&out_args)[kMaxRootArgumentDwords], uint64_t (&out_tables)[5]);
    // Validates & resolves the current graphics register-form root arguments, TableBlocks, and exact byte offsets of
    // direct descriptor tables 0..2 inside the bound resource heap (for multi-draw mesh folding) without pushing.
    void snapshot_graphics_registers(FnRef<uint64_t(uint64_t)> resolve, uint64_t& out_res_base, uint64_t& out_smp_base,
                                     uint32_t (&out_args)[kMaxRootArgumentDwords], uint64_t (&out_tables)[5],
                                     uint32_t (&out_table_heap_off)[4]);
    bool graphics_uses_registers() const noexcept { return point_[0].layout != nullptr && point_[0].registers(); }
    uint32_t compute_resource_table_dwords() const noexcept;
    // Marks the command buffer's push data overwritten (e.g. after a batched compute dispatch wrote inst_table_bda /
    // wg_map_bda into push bytes 16..31) so the next draw or unbatched dispatch re-pushes its ParameterBlock.
    void invalidate_pushed() noexcept { last_pushed_ = -1; }
    // RTX 30/40 probe (diag.null_table_zero_span): push `addr` in place of a table-block address of 0 (0: off).
    void set_null_table_fallback(uint64_t addr) noexcept { null_table_addr_ = addr; }
    // A bit per table block (0..4) replaced since the last call.
    uint32_t take_null_table_hits() noexcept { return std::exchange(null_table_hits_, 0u); }
    // Read-only pointer to the current contiguous 152-byte push block for `compute` (valid after prepare_push).
    const void* push_block_data(bool compute) const noexcept { return &point_[compute].push; }
    // The bound CBV/SRV/UAV heap: after a block is prepared, every table handle lies inside it.
    const HeapBinding& resource_heap() const noexcept { return res_; }
    const HeapBinding& sampler_heap() const noexcept { return smp_; }
    // The bound CPU VA for direct table `table_slot` (0..2) inside the bound resource heap, or 0 if not set.
    uint64_t table_gpu_va(bool compute, uint32_t table_slot) const noexcept {
        if (table_slot >= 3)
            return 0;
        const Point& p = point_[compute];
        const uint8_t idx = p.table_param[table_slot];
        if (idx >= p.nparams)
            return 0;
        const uint64_t h = p.value[idx];
        if (!h)
            return 0;
        if (res_.contains_gpu_handle(h))
            return res_.cpu_va_for(h);
        return res_.gpu_va ? 0 : h;
    }
    // Stage 6C: validated direct-root table binding query (fails closed if root-table launch, stale, unbound, or
    // outside the bound resource heap) and monotonic heap/binding generation counters. Returns the host CPU VA.
    bool table_binding_info(bool compute, uint32_t table_slot, uint64_t& out_gpu_va,
                            uint16_t& out_root_dword) const noexcept {
        out_gpu_va = 0;
        out_root_dword = 0xffffu;
        if (table_slot >= 3 || !res_.game_va || !res_.bytes || res_.game_va > UINT64_MAX - res_.bytes)
            return false;
        const Point& p = point_[compute];
        if (!p.layout || !p.registers())
            return false;
        const uint8_t i = p.table_param[table_slot];
        if (i >= p.nparams)
            return false;
        const uint64_t bit = 1ull << i;
        const uint64_t h = p.value[i];
        if ((p.stale & bit) || !h || !res_.contains_gpu_handle(h))
            return false;
        out_gpu_va = res_.cpu_va_for(h);
        out_root_dword = p.param[i].dword;
        return true;
    }

    uint64_t const_gen(bool compute) const noexcept { return const_gen_[compute]; }
    // Bitmask of register-form 32-bit root-constant dwords (`ArgKind::constant`, bits 0..kMaxRootArgumentDwords-1).
    // Returns 0 when no layout is bound, launch is root-table form, or the signature has no root constants.
    uint32_t bound_constant_dword_mask(bool compute) const noexcept {
        const Point& p = point_[compute];
        return (p.layout && p.registers()) ? p.const_dword_mask : 0u;
    }
    // Copies live register-form 32-bit root-constant dwords into `out_values` (0 outside mask) and returns their
    // bitmask (`ArgKind::constant` only — never table, view, or heap pointers).
    uint32_t bound_constant_dwords(bool compute, uint32_t (&out_values)[kMaxRootArgumentDwords]) const noexcept {
        const Point& p = point_[compute];
        if (!p.layout || !p.registers() || p.const_dword_mask == 0u)
            return 0u;
        const uint32_t mask = p.const_dword_mask;
        for (uint32_t d = 0; d < kMaxRootArgumentDwords; ++d)
            out_values[d] = ((mask >> d) & 1u) ? p.push.args[d] : 0u;
        return mask;
    }
    // The bound signature, a root view's game address (or a table's CPU VA inside the bound resource heap) and a root
    // constant as set.
    const RootLayout* layout(bool compute) const noexcept { return point_[compute].layout; }
    // Raw bound GPU descriptor handle for parameter `index` (as passed to set_table; < 4 GiB), without CPU VA
    // translation.
    uint64_t raw_table_handle(bool compute, uint32_t index) const noexcept {
        return index < RootValues::kMaxParameters ? point_[compute].value[index] : 0;
    }
    uint64_t view_value(bool compute, uint32_t index) const noexcept {
        if (index >= RootValues::kMaxParameters)
            return 0;
        const Point& p = point_[compute];
        const uint64_t v = p.value[index];
        if (v && (p.tables & (1ull << index))) {
            if (res_.contains_gpu_handle(v))
                return res_.cpu_va_for(v);
            return res_.gpu_va ? 0 : v;
        }
        return v;
    }
    uint32_t constant(bool compute, uint32_t index, uint32_t dword) const noexcept {
        return index < RootValues::kMaxParameters && dword < kMaxRootConstants ? point_[compute].constants[index][dword]
                                                                               : 0;
    }
    const uint32_t* constants_data(bool compute, uint32_t index) const noexcept {
        return index < RootValues::kMaxParameters ? point_[compute].constants[index] : nullptr;
    }
    uint32_t bound_key(bool compute) const noexcept { return point_[compute].key; }
    uint64_t views_mask(bool compute) const noexcept { return point_[compute].views; }
    uint64_t tables_mask(bool compute) const noexcept { return point_[compute].tables; }
    // Resolved device VA of a bound root view when already packed in register form (zero locks, zero lookups;
    // returns 0 if unresolved or in root-table launch form).
    uint64_t resolved_view_dev_va(bool compute, uint32_t index) const noexcept {
        const Point& p = point_[compute];
        if (index >= p.nparams || !(p.views & (1ull << index)) || p.native_views)
            return 0;
        if (p.registers() && !(p.pending & (1ull << index))) {
            const uint32_t dw = p.param[index].dword;
            if (dw + 1 < kMaxRootArgumentDwords)
                return uint64_t(p.push.args[dw]) | (uint64_t(p.push.args[dw + 1]) << 32);
        }
        return 0;
    }
    // Resolved device VA of a bound root table handle inside the currently bound resource heap (0 if unavailable).
    uint64_t table_dev_va(bool compute, uint32_t index) const noexcept {
        const Point& p = point_[compute];
        if (index >= p.nparams || !(p.tables & (1ull << index)))
            return 0;
        const uint64_t h = p.value[index];
        if (!h || !res_.final_va || !res_.contains_gpu_handle(h))
            return 0;
        return res_.final_va + (h - res_.effective_gpu_va());
    }

  private:
    __attribute__((noinline)) bool block_for_changed(bool compute, FnRef<uint64_t(uint64_t)> resolve,
                                                     ParameterBlock& out,
                                                     FnRef<uint64_t(const uint8_t*, uint32_t)> place_table,
                                                     TableBlocks* blocks, bool* blocks_changed);
    bool prepare_point(bool compute, FnRef<uint64_t(uint64_t)> resolve,
                       FnRef<uint64_t(const uint8_t*, uint32_t)> place_table, bool& out_blocks_changed);
    struct alignas(8) PushBuf {
        uint64_t res_base = 0;
        uint64_t smp_base = 0;
        uint32_t args[kMaxRootArgumentDwords] = {};
        uint32_t dispatch[4] = {};
        uint64_t table_addr[5] = {};
        uint64_t range_word = 0;
        uint64_t zero_span_addr = 0;
        uint64_t reserved = 0;
        uint64_t quad_sample_mask = ~0ull;
    };
    static_assert(offsetof(PushBuf, args) == 16 && offsetof(PushBuf, dispatch) == kParameterBlockBytes &&
                  offsetof(PushBuf, table_addr) == kTableBlocksPushOffset && offsetof(PushBuf, range_word) == 120 &&
                  offsetof(PushBuf, zero_span_addr) == kZeroSpanPushOffset &&
                  offsetof(PushBuf, quad_sample_mask) == kQuadSampleMaskPushOffset &&
                  sizeof(PushBuf) == kPushDataBytes);
    struct Param {
        uint8_t type = 0xFF;   // RootParameterLayout::parameter_type
        uint8_t table = 0xFF;  // 0-2 for the first three tables (the uniform blocks), else 0xFF
        uint8_t dword = 0;     // offset of its words in the block's arguments
        uint8_t constants = 0; // 32-bit values a constants parameter holds
    };
    struct Plan {
        const RootLayout* layout = nullptr;
        uint32_t nparams = 0;
        uint32_t param_dwords = 0;
        uint32_t const_dword_mask = 0;
        uint64_t tables = 0;
        uint64_t views = 0;
        bool fits = true;
        uint8_t table_param[3] = {0xFF, 0xFF, 0xFF};
        Param param[RootValues::kMaxParameters];
    };
    struct Point {
        const RootLayout* layout = nullptr;
        uint32_t key = 0;
        uint32_t nparams = 0;
        bool table_form = false;                     // the bound pipeline's launch form (set_launch_form)
        bool native_views = false;                   // the bound pipeline is native-v1 (set_native_views)
        bool fits = true;                            // the arguments fit the register form's block
        uint32_t param_dwords = 0;                   // the register form's argument dwords before the heap dwords
        uint32_t arg_dwords = 0;                     // param_dwords plus direct-indexed heap dwords
        uint32_t const_dword_mask = 0;               // bit d = 1 iff P[d] is ArgKind::constant (parameter_type == 1)
        uint64_t views = 0;                          // root-view parameters
        uint8_t table_param[3] = {0xFF, 0xFF, 0xFF}; // param index of direct tables 0..2 (0xFF if absent)
        bool registers() const noexcept { return !table_form && fits; }
        Param param[RootValues::kMaxParameters];
        uint64_t value[RootValues::kMaxParameters] = {}; // table: handle; view: game address (as set)
        uint64_t pending = 0;                            // set since the last draw: views to resolve, tables to check
        uint64_t stale = 0;                              // tables set before the resource heap changed
        uint64_t tables = 0;                             // table parameters
        uint64_t validated_tables = 0;                   // tables already checked against res_ and placed in table_addr
        PushBuf push{};                                  // packed as it is set (zero-copy)
        bool dirty = true;                               // parameter block changed since pushed
        bool heaps_ok = true;     // the heaps the signature indexes directly are bound (set_signature, set_heaps)
        bool blocks_dirty = true; // table_addr changed since pushed
        uint32_t constants[RootValues::kMaxParameters][kMaxRootConstants] = {}; // kept for root tables and readers
    };
    const Param& param(bool compute, uint32_t index, uint8_t want_type, const char* what);
    __attribute__((noinline, cold)) void set_view_kind_slow(bool compute, uint32_t index, uint8_t kind,
                                                            uint64_t game_address);
    void update_table_block(Point& p, uint32_t index);
    void fill_registers(Point& p);
    void update_heaps_ok(Point& p) const noexcept {
        p.heaps_ok = !p.layout || !(((p.layout->flags & kRootHeapDirectlyIndexed) && !res_.game_va) ||
                                    ((p.layout->flags & kSamplerHeapDirectlyIndexed) && !smp_.game_va));
    }
    Point point_[2];
    NativeRootViewResolver* native_resolver_ = nullptr;
    HeapBinding res_, smp_;
    uint64_t res_base_ = 0, smp_base_ = 0;
    int last_pushed_ = -1; // the bind point whose block push data holds
    uint64_t null_table_addr_ = 0; // set_null_table_fallback
    uint32_t null_table_hits_ = 0;
    uint64_t const_gen_[2] = {1, 1};
    static constexpr uint32_t kPlanCacheCap = 8;
    Plan plan_cache_[kPlanCacheCap]{};
    uint32_t plan_cache_count_ = 0;
    alignas(8) uint8_t table_scratch_[kMaxRootTableBytes];
};

} // namespace host::gfx
