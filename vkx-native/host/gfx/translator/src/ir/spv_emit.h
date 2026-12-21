// ===================================================================================================================
// xlat::ir SPIR-V Emitter Contract (FROZEN interface for instruction-family writers E1..E5 and core emitter).
//
// Each instruction-family writer owns ONE .cpp file under src/ir/:
//   - Unit E1: src/ir/spv_int.cpp    -> emit_int_op()    (IAdd..ICmp16, MovRelRead, MovRelWrite)
//   - Unit E2: src/ir/spv_float.cpp  -> emit_float_op()  (FAdd..CvtU32F16)
//   - Unit E3: src/ir/spv_mem.cpp    -> emit_mem_op()    (SLoad/UboLoad/CodeTableLoad, Buf*, Global*, Addr48SignExt)
//   - Unit E4: src/ir/spv_image.cpp  -> emit_image_op()  (ImgSample/Load/Store/GetResinfo/Atomic, BvhIntersect)
//   - Unit E5: src/ir/spv_lds_io.cpp -> emit_lds_io_op() (Interp*, Export, Barrier)
//
// Core emitter (src/ir/spv_emit_core.cpp) owns:
//   - SSA value materialization, cross-block & Phi Function-variable lowering, cfg.cpp structured walk
//   - Constants, Entry, Copy, Bitcast, Extract, Pack64/Lo32/Hi32, GetPc64, Select, LNot/LAnd/LOr/LXor
//   - All Mask*, LaneSelect, ReadFirstLane/ReadLane/WriteLane, Dpp*, PermLaneX16, DsSwizzle/DsBpermute, Mbcnt*,
//   WorkgroupAny
//   - Control flow (Branch, CondBranch, Return, Barrier, SendMsg, VertexFetch, SetRegMode)
//   - Stage shells (compute_shell first, then compute/vertex/pixel/export_vertex/geometry/mesh)
//
// Contract invariants a writer may rely on:
//   1. Value types: ctx.val(v) returns a SPIR-V SSA ID whose type matches ir.insts[v].ty:
//        Ty::U32  -> ctx.t_u32  (OpTypeInt 32 0)
//        Ty::F32  -> ctx.t_f32  (OpTypeFloat 32)
//        Ty::U64  -> ctx.t_u64  (OpTypeInt 64 0)
//        Ty::F64  -> ctx.t_f64_type() (OpTypeFloat 64)
//        Ty::F16  -> ctx.t_f16_type() (OpTypeFloat 16)
//        Ty::B1   -> ctx.t_bool (OpTypeBool)
//        Ty::Mask -> ctx.t_mask() (t_bool in Independent, t_u32 in wave32 convergent, t_u64 in wave64
//        convergent/lockstep)
//   2. Multi-result ops (ins.ty == Ty::Tuple): do NOT build a SPIR-V struct. Call ctx.set_tuple(id, {r0, r1, ...})
//      with exactly ins.nresults SPIR-V IDs (each matching the element type in ir.h). Op::Extract reads them directly.
//   3. Exec guards: every side-effecting op (store/atomic/export/lds) receives its per-lane `exec_b1` (Ty::B1) as an
//      explicit operand (see ir.h). Wrap the side effect with `auto g = ctx.exec_guard_begin(eb); ...
//      ctx.exec_guard_end(g);` — it automatically elides the branch when `eb` is ConstBool(true).
//   4. Unimplemented / unsupported ops: return `ctx.unimplemented(ins)` or `ctx.fail(Reason::..., ins, "why")`.
//   5. No writer ever mutates `ir` or emits control flow crossing IrBlock boundaries (only structured intra-op
//   diamonds/loops).
//   6. Safe-address loads (E3 correctness condition on CPU/llvmpipe drivers, program 24852): NEVER wrap a bounded
//      load in `OpBranchConditional %ok` around `OpLoad(OpSelect(%ok, addr, safe))` — LLVM simplifies the inner
//      select to `addr` and speculatively if-converts the load, faulting on OOB addresses. Bounded scalar/buffer
//      loads MUST be straight-line: `ptr = OpSelect(ok, addr, safe); val = OpLoad(ptr); res = OpSelect(ok, val, 0);`
//      with NO branch on `ok` around the load.
// ===================================================================================================================
#pragma once

#include <memory>

#include "../spirv.h"
#include "ir.h"

#include <functional>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace xlat::ir::mem {
struct DescPlan;
}

namespace xlat::ir {

// Compute test shell record layout (single source of truth for core emitter and family writers; matches ComputeShell).
inline constexpr uint32_t kInSgpr = 0;
inline constexpr uint32_t kInExecLo = 126;
inline constexpr uint32_t kInExecHi = 127;
inline constexpr uint32_t kInScc = 128;
inline constexpr uint32_t kInV = 130;
inline constexpr uint32_t kInterpWords = 384;
inline constexpr uint32_t kOutScc = 128;
inline constexpr uint32_t kOutExec = 129;
inline constexpr uint32_t kOutV = 130;
inline constexpr uint32_t kExpTargets = 46;
inline constexpr uint32_t kExpWords = 5;
inline constexpr uint32_t kVgpr0 = 256;

// Compute test shell push-constant member indices (48-byte struct).
inline constexpr uint32_t kShellPushResBase = 0;
inline constexpr uint32_t kShellPushSmpBase = 1;
inline constexpr uint32_t kShellPushInBase = 2;
inline constexpr uint32_t kShellPushOutBase = 3;
inline constexpr uint32_t kShellPushNv = 4;
inline constexpr uint32_t kShellPushLanes = 5;
inline constexpr uint32_t kShellPushCount = 6;
inline constexpr uint32_t kShellPushTail = 7;

// Design 5.12 read-only uniform blocks (xlat.mem.block0..3): set kUniformBlockSet, bindings 0..kUniformBlockCount-1.
inline constexpr uint32_t kUniformBlockSet = 2;
inline constexpr uint32_t kUniformBlockCount = 4;

// Export target to slot in the compute shell's export area: mrt0..7 -> 0..7, pos0..3 -> 8..11,
// param0..31 -> 12..43, mrtz -> 44, null -> 45, or -1 if unsupported.
inline constexpr int exp_slot(uint32_t tgt) {
    if (tgt < 8)
        return int(tgt);
    if (tgt == 8 || tgt == 9)
        return int(44 + tgt - 8);
    if (tgt >= 12 && tgt < 16)
        return int(8 + tgt - 12);
    if (tgt >= 32 && tgt < 64)
        return int(12 + tgt - 32);
    return -1;
}

struct EmitOptions {
    uint32_t target_subgroup_size = 0;     // 0 = auto (32 default, or 64 if requested)
    uint32_t mesh_preferred_workgroup = 0; // 0 = 128 (unpacked); e.g. 32 on RTX 5080, 128 on Radeon
    bool device_flushes_denormals = false;
    bool device_fma = false;
    bool device_float16 = false;
    bool device_float16_szinp = false;
    bool device_contracts_const_mul = false;
    bool device_f2i_saturates = false;
    bool device_log2_edges_exact = false;
    bool device_pack_half_rtz = false;
    bool device_shift_add_carry_wrong = false;
    bool device_quad_divergent_implicit_lod = false;
    bool device_storage_8_16bit = false;
    bool dual_src_blend = false;        // pixel: mrt0 is Location 0 Index 0, mrt1 Location 0 Index 1
    bool quad_sample_mask = false;      // pixel: apply 64-bit 2x2 quad sample mask from push offset 144
    uint8_t full_precision_rt_mask = 0; // pixel: bit i = 1 for 32-bit float or 16-bit UNORM/SNORM RTVs
    bool prune_outputs = false;         // vertex, mesh: write only the user output words in live_outputs
    InterfaceWords live_outputs;
    bool table_blocks = true;
    bool direct_addresses = false;
    bool exact_intersection = false;
    bool loop_guard = false;
    bool loop_guard_faults = false;
    bool unwritten_sampler_faults = false; // Input::unwritten_sampler_faults
    bool mesh_capture = false;
    uint8_t mesh_split = 0; // Input::mesh_split (1 phase-1 compute, 2 copy-mesh)
    bool reuse_ray_query = false;
    bool auto_cbv_ubo = false;
    std::span<const CbvUboFact> cbv_ubo_slots;
    bool auto_buf_ssbo = false;
    std::span<const BufSsboFact> buf_ssbo_slots;
    bool fast_f16_cvt = false; // Input::fast_f16_cvt
    bool count_lookups = false;
    bool spirv_as_written = false; // DebugOptions::spirv_as_written: no value numbering over the finished module
    bool verify_lowered = false;   // DebugOptions::verify_lowered: verify_ir() on the module a lowering made
    bool test_stage_rule = false;  // compute_shell: dispatch choose_wave_mode on ir.stage instead of compute_test
    uint32_t program_id = 0;
    native_buf::NativeBufferCaps native_buffer_caps;
    bool fast_fp_ftz = false;              // Input::fast_fp_ftz
    bool batched_compute_dispatch = false; // Input::batched_compute_dispatch
    bool has_buffer_profile = false;       // Prior to merging the host facts with static declarations
    bool aligned_wide_loads = false;       // Input::aligned_wide_loads
    TargetCaps caps;                       // Input::caps
    uint8_t fast_math = 0;                 // Input::fast_math
    DebugOptions debug;                    // Input::debug
    std::vector<uint8_t> guarded_loops;    // loop_guard_faults: per block, 1 = count this header (empty => all loops)
    std::vector<uint32_t> block_pc;        // optional per-block first console byte offset (for loop guard PC reporting)
};

struct ExecGuard {
    bool active = false;
    uint32_t merge = 0;
};

struct SpvEmitCtx {
    const IrModule& ir;
    // The module as the passes left it: `ir` before any family was lowered (lower.h), and `ir` itself where none
    // is. A question about the program (does it store to memory, does it make a guarded load, which of its own
    // words does it read) is asked of this one: lowering changes how an access is spelled, never what the
    // program does, and every value of this module is the same value in `ir`.
    const IrModule* program;
    const Cfg& g;
    const Structure& s;
    const EmitOptions& opts;
    spv::Module m;
    Description& desc;
    Refusal& ref;
    bool failed = false;
    // Native PC / Blackwell FP lowering seam (matches fast_mul_legacy): active on native game stages on FTZ devices,
    // disabled in compute_shell and bit-exact oracle harnesses (debug.exact_mul_legacy). Keeps SignedZeroInfNanPreserve
    // enabled and preserves Z-prepass SV_Position invariance on pre-raster and FragDepth-exporting stages.
    bool native_pc_fp() const noexcept {
        return !ir.compute_shell && !opts.debug.exact_mul_legacy && opts.device_flushes_denormals;
    }

    // Active Vulkan memory model for this module (opts.caps.vulkan_memory_model && no legacy Coherent/Volatile decos).
    bool vulkan_memory_model = false;

    // Cached core SPIR-V types (initialized before any emission)
    uint32_t t_void = 0;
    uint32_t t_bool = 0;
    uint32_t t_u32 = 0;
    uint32_t t_i32 = 0;
    uint32_t t_u64 = 0;
    uint32_t t_f32 = 0;
    uint32_t t_fn_void = 0;

    // Lazy types & imports (use accessors below)
    uint32_t t_f64_ = 0;
    uint32_t t_f16_ = 0;
    uint32_t t_u8_ = 0;
    uint32_t t_u16_ = 0;
    uint32_t t_i16_ = 0;
    uint32_t t_pu8_psb_ = 0;
    uint32_t t_pu16_psb_ = 0;
    uint32_t t_pu32_psb_ = 0;
    uint32_t glsl_ = 0;
    bool uses_psb_ = false;

    // Active WaveMode for this emission (selected before body emission)
    WaveMode wave_mode = WaveMode::Independent;
    // The compute stage proved that both halves can use native 32-lane subgroup operations.
    bool split_wave_subgroups() const {
        return wave_mode == WaveMode::SubgroupConvergent && ir.wave == 64 && ir.stage == Stage::compute &&
               !ir.compute_shell && !ir.builder && (opts.target_subgroup_size == 0 || opts.target_subgroup_size == 32);
    }
    std::vector<uint8_t> half_local; // 1 for ValueIds in WaveModeDecision::half_local (own-half, zero v_xchg)
    bool is_half_local(ValueId v) const { return v < half_local.size() && half_local[v] != 0; }
    std::vector<uint8_t> own_lane; // 1 for ValueIds in WaveModeDecision::own_lane (own operand in Independent)
    bool is_own_lane(ValueId v) const { return v < own_lane.size() && own_lane[v] != 0; }
    // SubgroupConvergent (non-quad, required_subgroup_size == wave) and WorkgroupLockstep (half-local MaskAny):
    // 1 for single-use MaskFromLane fused directly into a same-block MaskAny -> OpGroupNonUniformAny (no ballot).
    std::vector<uint8_t> fused_ballot_skip;
    // General per-lane Ty::Mask lowering: 1 for Ty::Mask values whose only consumers are MaskLaneBit, eligible
    // subgroup-local MaskAny (emitted as OpGroupNonUniformAny), or other lane-only masks. Represented in SPIR-V as
    // t_bool instead of t_mask(), eliminating ballots, 64-bit mask replication, and wide mask Phis.
    std::vector<uint8_t> lane_only_mask;
    bool is_lane_only_mask(ValueId v) const { return v < lane_only_mask.size() && lane_only_mask[v] != 0; }
    // 1 for Tuple values (IAddCarry/ISubBorrow/IAddCoCi/ISubCoCi) whose carry-out
    // (`extract.1`) is read by at least one live Extract; 0 skips emitting dead overflow/carry-out SPIR-V ops.
    std::vector<uint8_t> carry_out_used;
    bool is_carry_out_used(ValueId v) const { return v >= carry_out_used.size() || carry_out_used[v] != 0; }

    // Module-level variables & entry-point interface
    std::vector<uint32_t> interface;
    std::vector<uint32_t> helpers;
    std::vector<uint32_t> func_var_decls; // hoisted Function-scope OpVariable words inserted at body entry

    // Shell-provided module variables (populated by shell setup; see StageShell contract below)
    uint32_t v_push = 0;
    uint32_t v_gin = 0;           // compute_shell: Private u64 ptr to case's input record
    uint32_t v_gout = 0;          // compute_shell: Private u64 ptr to invocation's output record
    uint32_t v_lane = 0;          // Private u32: lane index 0..wave-1 within console wave
    uint32_t v_wave_idx = 0;      // Private u32: console wave index 0..xchg_waves-1 within workgroup (0 if single-wave)
    uint32_t v_wave_half = 0;     // Private u32: 0 or 1 (WorkgroupLockstep wave64-on-32)
    uint32_t v_guard_tripped = 0; // Private bool: 0 when no guard active; exec_guard_begin() ANDs !v_guard_tripped
    uint32_t v_guard_trips = 0;   // Private u32: loop trip counter (loop_guard / loop_guard_faults)
    uint32_t v_guard_pc = 0;      // Private u32: first tripped loop byte offset (loop_guard_faults)
    uint32_t sc_guard_lo = 0;     // SpecId 1002: low 32 bits of loop_guard buffer address
    uint32_t sc_guard_hi = 0;     // SpecId 1003: high 32 bits of loop_guard buffer address
    bool is_quad_model = false; // true in Stage::pixel (tells spv_wave.cpp to use quad-scope ops, not Workgroup v_xchg)
    bool allow_fp_contraction = false; // opts.fast_fp_contraction on Compute or non-FragDepth Pixel only
    uint32_t v_lds = 0;                // Workgroup u32[lds_words_]
    uint32_t lds_words_ = 0;
    uint32_t v_xchg = 0;     // Workgroup u32[4 * xchg_waves] (2 ping-pong banks) for wave64-on-32 cross-half exchange
    uint32_t v_xchg_gen = 0; // Private u32 (init 0): bank toggle (0/1) for double-buffered v_xchg (1 barrier/exchange)
    uint32_t xchg_waves_ = 0;
    uint32_t mesh_workgroup_size = 128; // Stage::mesh LocalSize.x set by MeshShell::declare_vars (32, 64, or 128)
    bool single_half_lockstep = false;  // Stage::compute wave64 WorkgroupLockstep with thr<=32 (LocalSize 32, 0 v_xchg)
    uint32_t wave_groups = 1; // Stage::compute: host workgroups per console group, one console wave each (shell.h)
    uint32_t v_ladder = 0;    // Private u32: structured control-flow ladder

    // Writer-requested entry-point OpExecutionMode entries (emitted on main() by every StageShell)
    std::vector<std::vector<uint32_t>> extra_exec_modes;

    // Entry-materialized SPIR-V values (valid in every block of body)
    uint32_t spv_res_base = 0;
    uint32_t spv_smp_base = 0;
    uint32_t spv_safe_addr = 0;
    uint32_t spv_lane_id = 0;

    // Per-ValueId materialization state (managed by core emitter)
    // - block_val[v]: valid SPIR-V SSA ID in the current block (cleared on block entry for spilled values)
    // - spill_var[v]: non-zero Function-scope OpVariable for Phi and cross-block SSA values
    // - tuple_vals[v]: SPIR-V SSA IDs (or spill_vars loaded on demand) for Ty::Tuple ops
    std::vector<uint32_t> block_val;
    std::vector<uint32_t> spill_var;
    std::vector<uint32_t> block_val_gen;
    uint32_t cur_gen = 1;
    std::unordered_map<ValueId, std::vector<uint32_t>> tuple_vals;
    std::unordered_map<ValueId, std::vector<uint32_t>> tuple_spill_vars;

    // Per-module writer state caches (e.g. helper function IDs, format tables, descriptor arrays, keyed by name)
    std::unordered_map<std::string, uint32_t> writer_cache;
    std::vector<uint8_t> clamped_legacy_muls;
    std::unordered_map<std::string, std::vector<uint32_t>> writer_vec_cache;
    std::shared_ptr<const mem::DescPlan> desc_plan; // the module's descriptor plan, once made (desc_plan.h)

    // compute_shell output variables (populated by shell setup; written at Op::Return)
    std::array<uint32_t, 512> shell_out_var{};
    std::array<uint8_t, 256> shell_read_vgpr{}; // VGPRs read at launch (compute_shell writes back all touched v0..v255)
    uint32_t shell_out_scc_var = 0;
    uint32_t shell_out_exec_var = 0;
    bool cur_open = true; // whether the current SPIR-V block still accepts instructions
    // The selections open inside the block being written (LowIf .. LowElse .. LowEndIf), innermost last, and the
    // one closed last, whose arms' last blocks a LowMerge names.
    struct LowRegion {
        struct MergeSlot {
            ValueId merge_id = 0;
            ValueId args[3] = {};
            bool is_tuple = false;
            uint8_t nresults = 0;
            std::vector<uint32_t> spv_vals[3];
        };
        uint32_t else_lbl = 0, merge_lbl = 0, then_end = 0, else_end = 0;
        uint32_t arm_lbl = 0, arm_idx = 0;
        size_t arm_mark = 0;
        uint32_t case_lbl[3] = {};
        uint32_t arm_end[3] = {};
        bool merges = false, exec = false, flat = false, one_arm = false, switch3 = false;
        ExecGuard guard;
        std::vector<MergeSlot> merge_slots;
        size_t merge_next = 0;
        std::vector<std::pair<uint32_t, uint32_t>> deferred_phi_stores;
    };
    std::vector<LowRegion> low_regions;
    LowRegion low_closed;
    BlockId low_scan_blk = ~0u;
    size_t low_scan_idx = 0;
    // Intra-block (same cur_gen) deduplication of OpLoad(%t_img) for LowImgLoad/LowImgStore.
    struct LowLoadedImg {
        uint32_t dim = 0, cls = 0, index = 0, im = 0;
        bool arrayed = false, storage = false, non_uniform = false;
    };
    uint32_t low_img_cache_gen = 0;
    std::vector<LowLoadedImg> low_img_cache;
    // The generations of the blocks the open selections branch from: what one of them cached of a spilled value
    // holds in the arms too (the block dominates them), as what the current block cached does.
    std::vector<uint32_t> low_outer_gens;
    bool gen_live(uint32_t gen) const {
        return gen == cur_gen || std::find(low_outer_gens.begin(), low_outer_gens.end(), gen) != low_outer_gens.end();
    }

    SpvEmitCtx(const IrModule& ir_, const Cfg& g_, const Structure& s_, const EmitOptions& opts_, Description& desc_,
               Refusal& ref_)
        : ir(ir_), program(&ir_), g(g_), s(s_), opts(opts_), desc(desc_), ref(ref_) {}

    // --- Error / refusal reporting ---
    bool fail(Reason r, const IrInst& ins, const std::string& detail);
    bool unimplemented(const IrInst& ins);

    // --- Type & capability accessors ---
    uint32_t spv_type(Ty ty);
    uint32_t spv_type_of(ValueId v) { return is_lane_only_mask(v) ? t_bool : spv_type(ir.insts[v].ty); }
    uint32_t t_mask() const {
        if (wave_mode == WaveMode::Independent)
            return t_bool;
        return ir.wave == 64 ? t_u64 : t_u32;
    }
    uint32_t t_f64_type();
    uint32_t t_f16_type();
    uint32_t t_u8_type();
    uint32_t t_u16_type();
    uint32_t t_i16_type();
    uint32_t t_pu8_psb();
    uint32_t t_pu16_psb();
    uint32_t t_pu32_psb();
    uint32_t glsl_id();

    void require_feature(Feature f) { desc.features |= uint32_t(f); }
    void require_extension(Extension e) { desc.extensions |= uint32_t(e); }
    void add_exec_mode(uint32_t mode, std::initializer_list<uint32_t> operands = {}) {
        std::vector<uint32_t> entry;
        entry.reserve(1 + operands.size());
        entry.push_back(mode);
        entry.insert(entry.end(), operands.begin(), operands.end());
        for (const auto& existing : extra_exec_modes)
            if (existing == entry)
                return;
        extra_exec_modes.push_back(std::move(entry));
    }
    uint32_t xchg_shared_bytes() const {
        const auto it = writer_cache.find("wg_any_bytes");
        return (v_xchg ? xchg_waves_ * 16u : 0u) + (it != writer_cache.end() ? it->second : 0u);
    }

    // --- Constants ---
    uint32_t c32(uint32_t v) { return m.c_u32(v); }
    uint32_t c64(uint64_t v) { return m.c_u64(v); }
    uint32_t cf32(uint32_t bits) { return m.intern(spv::OpConstant, {t_f32, bits}, true); }
    uint32_t cbool(bool v) { return m.c_bool(v); }

    // Entry/mask liveness (computed in materialize_entries so dead mask chains like MaskAnd(WQM, MaskEntry) feeding
    // only unguarded pixel exports are skipped and do not emit BuiltInHelperInvocation).
    std::vector<uint8_t> skip_dead_mask;

    // --- Value read/write (SSA + transparent cross-block spill) ---
    uint32_t val(ValueId v);
    uint32_t val_as_lane_b1(ValueId v);
    void set_val(ValueId id, uint32_t spv_id);
    void set_phi_val(ValueId id, uint32_t spv_id, std::vector<std::pair<uint32_t, uint32_t>>& deferred_stores);
    void set_tuple(ValueId id, std::initializer_list<uint32_t> elems);
    void set_tuple(ValueId id, const std::vector<uint32_t>& elems);
    void set_phi_tuple(ValueId id, const std::vector<uint32_t>& elems,
                       std::vector<std::pair<uint32_t, uint32_t>>& deferred_stores);
    uint32_t tuple_elem(ValueId tuple_id, uint8_t idx);

    // --- Common SPIR-V emitters ---
    uint32_t un_op(uint16_t spv_op, uint32_t ty, uint32_t a) { return m.op(spv_op, ty, {a}); }
    uint32_t bin_op(uint16_t spv_op, uint32_t ty, uint32_t a, uint32_t b) { return m.op(spv_op, ty, {a, b}); }
    uint32_t sel(uint32_t ty, uint32_t cond, uint32_t t, uint32_t f) { return m.op(spv::OpSelect, ty, {cond, t, f}); }
    uint32_t bitcast(uint32_t ty, uint32_t v) { return m.op(spv::OpBitcast, ty, {v}); }
    uint32_t glsl(uint32_t ext_op, uint32_t ty, std::initializer_list<uint32_t> args);
    // The module's float rules, in one of two models that are never mixed (SPV_KHR_float_controls2: a module that
    // sets fast-math modes must not also rely on the older defaults):
    //   - the older one: SignedZeroInfNanPreserve on the entry point, NoContraction on each operation that must not
    //     be fused, nothing on one that may;
    //   - TargetCaps::float_controls2: FPFastMathDefault of no flags for every float type (NaN, infinities and the
    //     sign of zero kept, no contraction), and FPFastMathMode on each operation that may do more.
    // A shell calls float_rules() with its entry function; a writer says what an operation allows.
    void float_rules(uint32_t entry_fn);
    void finish_float_rules(); // once the module's types are all declared
    void preserve_f16_specials();
    uint32_t no_contraction(uint32_t id) {
        if (!opts.caps.float_controls2 && !(opts.fast_math >= 1 && allow_fp_contraction))
            m.decorate(id, spv::DecNoContraction);
        return id;
    }
    uint32_t contractible(uint32_t id) {
        if (opts.fast_math >= 1 && opts.caps.float_controls2 && allow_fp_contraction)
            return id;
        return fp_fast_math(id, spv::FPFastMathAllowContract);
    }
    uint32_t fp_fast_math(uint32_t id, uint32_t mode_bits);
    std::vector<uint32_t> fc2_entry_fns_;
    void emit_assume(uint32_t cond_bool);

    // --- Variables & helpers ---
    uint32_t add_private_var(uint32_t ty);
    uint32_t add_func_var(uint32_t ty);
    uint32_t add_workgroup_var(uint32_t ty);
    uint32_t build_helper(uint32_t ret_ty, std::initializer_list<uint32_t> param_tys,
                          const std::function<uint32_t(const uint32_t*)>& build, uint32_t func_ctrl = 0);

    // --- Exec predication guard for side effects ---
    ExecGuard exec_guard_begin(ValueId exec_b1);
    void exec_guard_end(const ExecGuard& g);

    // --- Stage / shell resources ---
    uint32_t lane_id();
    uint32_t res_base();
    uint32_t smp_base();
    uint32_t safe_addr();
    uint32_t addr48_sign_ext(uint32_t lo_u32, uint32_t hi_u32);
    uint32_t ensure_lds();
    uint32_t lds_word_count() const { return lds_words_; }
    // The untyped encoding of the Workgroup share, in compute only: a mesh entry point with an untyped variable in its
    // interface aborts spirv-val (v2026.4), so nothing here can check that module.
    bool lds_untyped() const { return opts.caps.untyped_pointers && (ir.compute_shell || ir.stage == Stage::compute); }
    bool lds_zero_initialized() const { return lds_zero_init_; }
    uint32_t lds_ptr(uint32_t word_idx);
    uint32_t lds_ptr_u16(uint32_t half_idx);
    uint32_t lds_ptr_v2(uint32_t pair_idx);
    uint32_t lds_load_u32(uint32_t word_idx);
    void lds_store_u32(uint32_t word_idx, uint32_t val);
    // Workgroup-storage u32 load/store: sets MemNonPrivatePointer under MemoryModel::Vulkan.
    uint32_t wg_load_u32(uint32_t ptr);
    void wg_store_u32(uint32_t ptr, uint32_t val);
    uint32_t lds_blk_u32_ = 0;
    uint32_t lds_blk_u16_ = 0;
    uint32_t lds_blk_v2_ = 0;
    bool lds_zero_init_ = false;
    uint32_t push_member(uint32_t idx, uint32_t ty);
    uint32_t shell_in_word(uint32_t word_idx);
    uint32_t shell_out_ptr(uint32_t word_idx);

    // --- Shared float/half helpers (usable by spv_float.cpp, spv_lds_io.cpp, spv_mem.cpp) ---
    uint32_t flush_f32(uint32_t u32_bits, bool force = false);
    uint32_t f16_to_f32(uint32_t h_u32);
    uint32_t f16_to_f32_half(uint32_t word_u32, bool hi);
    uint32_t f32_to_f16_rne(uint32_t x_u32);
    uint32_t fma_f32(uint32_t a_f32, uint32_t b_f32, uint32_t c_f32, bool require_khr = false);
    uint32_t fma_f16(uint32_t a_f32, uint32_t b_f32, uint32_t c_f32, uint8_t round_mode);

    // --- Mask / wave helpers (usable by core & writers) ---
    uint32_t mask_lane_bit(uint32_t spv_mask);
    uint32_t mask_from_lane(uint32_t spv_b1);
    uint32_t mask_from_bits(uint32_t lo_u32, uint32_t hi_u32);
    uint32_t mask_lo(uint32_t spv_mask);
    uint32_t mask_hi(uint32_t spv_mask);
    uint32_t mask_any(uint32_t spv_mask);
    uint32_t wave_any_from_half_bool(uint32_t spv_half_any);
    uint32_t emit_xchg_barrier();
    uint32_t ensure_xchg();
    uint32_t xchg_bank_wbase();
};

// --- Mask / wave helpers (usable by core & writers) ---
bool is_native_pixel_wqm_entry(const IrModule& ir, ValueId v);
bool is_native_pixel_wqm_entry_b1(const IrModule& ir, ValueId v);
bool pixel_implies_launch_exec(const IrModule& ir, ValueId v);
bool pixel_always_valid(const IrModule& ir);

// --- Stage-shell interface (each shell lives in its own src/ir/shell_*.cpp file) ---
// What every shell MUST provide to spv_emit_core.cpp and spv_wave.cpp:
//   1. declare_vars(): declare stage push constants, Input/Output/descriptor vars, `v_lane` (if ir.uses_lane_id ||
//      wave_mode != Independent), `v_wave_idx` (if workgroup has >1 console wave and WorkgroupLockstep), `v_wave_half`
//      (if WorkgroupLockstep), `v_guard_tripped` (if opts.loop_guard), `is_quad_model` (true for Stage::pixel),
//      and `ensure_lds()` (if ir.uses_lds). Push every global variable into `ctx.interface`.
//   2. materialize_entry(): emit stage-specific `Op::Entry` / `Op::MaskEntry` values at body entry (block 0).
//   3. emit_stage_op(): emit stage-specific ops (`Op::SendMsg`, `Op::VertexFetch`, `Op::Return` epilogue,
//      pixel `Op::Interp*` if delegated by spv_lds_io.cpp).
//   4. emit_export(): emit stage-specific `Op::Export` (vertex/pixel/export_vertex/geometry/mesh/compute_test);
//      defaults to `ctx.unimplemented(ins)` for stages that never export (e.g. compute).
//   5. emit_main(): emit `main()`, initialize `v_lane`/`v_wave_idx`/`v_wave_half`/`v_guard_tripped`, call `body_fn`,
//      emit epilogue/writeback, emit all `OpExecutionMode`s INCLUDING every entry in `ctx.extra_exec_modes`,
//      populate `ctx.desc` (including `ctx.xchg_shared_bytes()` in `desc.shared_bytes`, plus `full_subgroups` &
//      `required_subgroup_size` when `ctx.wave_mode != WaveMode::Independent`), deduplicate `ctx.interface`, and
//      emit `OpEntryPoint`.
struct StageShell {
    virtual ~StageShell() = default;
    virtual void declare_vars(SpvEmitCtx& ctx) = 0;
    virtual bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) = 0;
    virtual bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) = 0;
    virtual bool emit_export(SpvEmitCtx& ctx, const IrInst& ins) { return ctx.unimplemented(ins); }
    virtual void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) = 0;
};

// --- Wave-mode selection (src/ir/wave_mode.{h,cpp}) and mask/cross-lane/LockstepRegion lowering (src/ir/spv_wave.cpp)
// ---
WaveMode choose_default_wave_mode(const IrModule& ir, const EmitOptions& opts);
bool emit_wave_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);
// Computes per-block subgroup lane-divergence flags (`blk_lane_div[b] == 0` iff all subgroup lanes are guaranteed
// active in main-RPO block `b`, i.e., `b` is not enclosed by any IF_ExecBranchLifted or non-subgroup-uniform branch).
// Does not read `lane_only_mask`, so it is safe to call before lane-only mask planning.
void compute_subgroup_lane_div(const IrModule& ir, const std::vector<uint8_t>& in_main,
                               std::vector<uint32_t>& blk_lane_div, std::vector<uint32_t>* blk_lifted_off = nullptr,
                               std::vector<uint32_t>* blk_lifted_len = nullptr,
                               std::vector<uint32_t>* blk_lifted_data = nullptr,
                               const std::vector<uint8_t>* half_local_ops = nullptr);

// --- Instruction-family writer entry points (each implemented in its own src/ir/spv_*.cpp) ---
bool emit_int_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);    // Unit E1: src/ir/spv_int.cpp
bool emit_float_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);  // Unit E2: src/ir/spv_float.cpp
bool emit_mem_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);    // Unit E3: src/ir/spv_mem.cpp
uint32_t emit_img_class_is(SpvEmitCtx& ctx, const IrInst& ins);      // a LowImgClassIs, by the image writer's encoder
bool emit_image_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);  // Unit E4: src/ir/spv_image.cpp
bool emit_lds_io_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins); // Unit E5: src/ir/spv_lds_io.cpp

// One record in the range table's fault ring (host/gfx/range_table.h): `pc` (a u32 id, the console byte offset it
// concerns) and the program id, then, after a device-scope barrier, `flags` with kFaultWritten.
void emit_fault_record(SpvEmitCtx& ctx, uint32_t pc, uint32_t flags);
// --- Core hooks for outlined helper functions (src/ir/spv_outline.cpp) ---
bool emit_ir_inst(SpvEmitCtx& ctx, StageShell& shell, ValueId id, const IrInst& ins);
bool spv_outline_emit_with_spills(SpvEmitCtx& ctx,
                                  const std::function<void(const std::vector<uint8_t>& force, bool all)>& emit_body);
// Shared structured-CFG + loop-guard walk: reused by spv_outline.cpp so outlined loops share the exact same
// loop_guard / loop_guard_faults machinery without duplicating it. `on_return`, if non-empty, emits the helper's
// OpReturn / OpReturnValue (and suppresses main-body shell return epilogues).
void emit_structured_cfg(SpvEmitCtx& ctx, StageShell& shell, const Cfg& cfg, const Structure& st,
                         const std::vector<uint32_t>& phi_var, const std::function<void()>& on_return = {},
                         bool reset_guard_counters = true, const std::function<bool(BlockId)>& on_node = {});
bool emit_outlined_functions(SpvEmitCtx& ctx, StageShell& shell);
bool emit_outlined_call(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);
void emit_outlined_shared_body(SpvEmitCtx& ctx, StageShell& shell, const std::vector<uint32_t>& body_phi_var,
                               const std::vector<uint8_t>& force, bool all);

// --- Dominator-tree GVN and read-only / intra-block load CSE (src/ir/spv_gvn.cpp) ---
struct SpvOptConfig {
    bool shorten_live_ranges = true; // Step 8d: pressure-gated post-loop sinking & rematerialization
    bool pack_uniform_bools = true;  // Step 8e: uniform-predicate (UP) bit-test remat & bool packing
    bool state_kill_fences = true;   // Step 7a2 (spv_gvn_kill_fences.cpp); off with TargetCaps::no_state_kill_fences
};
void gvn_spirv_module(spv::Module& m, const SpvOptConfig& cfg = {});

// --- Top-level IR -> SPIR-V emission entry point (src/ir/spv_emit_core.cpp) ---
bool emit_ir_to_spirv(const IrModule& ir, const Cfg& g, const Structure& s, const EmitOptions& opts, Output& out);

} // namespace xlat::ir
