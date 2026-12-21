// Private header shared by the core SPIR-V emitter units:
//   spv_emit_core.cpp   — module orchestration, shell wiring, lowering & spill-retry entry points
//   spv_emit_inst.cpp   — entry materialization, central IR instruction dispatch, fault-ring loop-guard wrapper
//   spv_emit_masks.cpp  — lane-only Ty::Mask planning and 1-hop MaskFromLane -> MaskAny ballot fusion
//   spv_emit_exec.cpp   — WaveMode::Independent / quad-model exec CFG truth propagation & simplification
//   spv_emit_post.cpp   — post-emit VMM barrier semantics & SM120 subgroup reconvergence / exit convergence guards
//   spv_emit_ctx.cpp    — SpvEmitCtx helpers (types, constants, values/spills, exec guards, float/f16/fma)
//   spv_emit_cfg.cpp    — flat O(1)-depth structured CFG walker, loop guards, Phi lifetime kills
//   spv_emit_spills.cpp — SpillRule dominance verification, spill planning, outline/cross-block spill hooks
#pragma once

#include "shell.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

inline bool is_hoisted_op(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Entry ||
           op == Op::MaskEntry || op == Op::Undef;
}

inline bool is_const_or_undef_op(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Undef;
}

// The spill rule. A value is a plain SSA id wherever its definition dominates its uses in what is emitted, and a
// Function variable only where it does not: every Phi still goes through a variable (the copies at the ends of its
// predecessors), but its value, loaded once where its block starts, is an id like any other. Measured on the anchors
// (masks,exec,fold): real OpPhi everywhere (spirv-opt's ssa-rewrite) compiled 0-4% cheaper on the RTX 5080 and
// 0-5% dearer on the Radeon (Mesa's spirv_to_nir turns each OpPhi back into a variable), while dropping the variables
// of values a single definition dominates was 1-4% cheaper on both and 4-9% fewer words.
// The emitted function is checked, not reasoned about: each definition's block and every use's block are found in
// the emitted words, and a value whose definition does not dominate a use is emitted again with a variable.
struct SpillRule {
    std::vector<uint8_t> force;    // by ValueId: a Function variable, as before the rule
    bool all = false;              // the last resort: every Phi and every value used outside its block, as before
    std::vector<uint32_t> phi_var; // by ValueId: a Phi's copies
    struct Def {
        uint32_t spv, off;
        ValueId v;
        uint64_t key = 0; // a writer's own value reused across blocks (track_cross_block), v 0
    };
    std::vector<Def> defs;          // every non-spilled definition in the body: its id, and where the body's code stood
    int helper_depth = 0;           // in build_helper the code is the helper's, not the body's
    bool allow_mem_reuse = true;    // false inside outlined helpers (no cross-block mem.range reuse)
    std::vector<ValueId> bad;       // after an emission: values whose definition does not dominate a use
    std::vector<uint64_t> bad_keys; // after an emission: reused writer values that do not dominate a use
    std::unordered_set<uint64_t> no_reuse; // keys of earlier rounds' bad_keys: reused in their own block only
};

extern thread_local SpillRule* t_spill;

uint32_t loop_header_pc(const SpvEmitCtx& ctx, BlockId h);
bool loop_needs_guard(const SpvEmitCtx& ctx, BlockId h);

void plan_spills(SpvEmitCtx& ctx, SpillRule& rule);
void check_spills(const SpvEmitCtx& ctx, size_t begin, SpillRule& rule);

void materialize_entries(SpvEmitCtx& ctx, StageShell& shell);
uint32_t emit_guard_ring_wrapper(SpvEmitCtx& ctx, uint32_t body_fn);
bool emit_instruction(SpvEmitCtx& ctx, StageShell& shell, ValueId id, const IrInst& ins);

void plan_lane_only_masks(SpvEmitCtx& ctx);
void simplify_independent_exec_cfg(IrModule& m, const Cfg& cfg, const std::vector<BlockId>& order, BlockId entry_blk,
                                   bool main_graph, bool quad_model);

void patch_vmm_barrier_semantics(SpvEmitCtx& ctx);
void guard_subgroup_reconvergence(SpvEmitCtx& ctx, uint32_t body_fn);
void ensure_post_gvn_subgroup_exit_convergence(SpvEmitCtx& ctx, uint32_t body_fn);

void emit_structured_cfg_impl(SpvEmitCtx& ctx, StageShell& shell, const Cfg& cfg, const Structure& st,
                              const std::vector<uint32_t>& phi_var, const std::function<void()>& on_return,
                              bool reset_guard_counters, const std::function<bool(BlockId)>& on_node = {});

// Shared helpers between spv_outline.cpp and spv_outline_shared.cpp.
void clear_outline_image_class_cache(SpvEmitCtx& ctx);
bool emit_outlined_function_one(SpvEmitCtx& ctx, StageShell& shell, uint32_t fi, bool save_caller_ssa);
void split_monolithic_body_spv(SpvEmitCtx& ctx);

} // namespace xlat::ir
