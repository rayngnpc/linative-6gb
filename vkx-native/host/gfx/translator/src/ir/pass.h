// ===================================================================================================================
// xlat::ir Pass Pipeline Contract (FROZEN interface for Unit 2 core passes & Unit P1 pass_fold.cpp).
//
// Pass ownership:
//   - Unit P1 (`src/ir/pass_fold.cpp`): `pass_fold()` — constant folding, algebraic/identity simplification,
//     descriptor & address origin analysis (`IrModule::mem_origins`, `IF_StorageSlot`, `IF_RangeDirect`,
//     `IF_TableHiIdent`), `FClampOrd`, `IF_FmulFnz`, `CvtF16F32NoNaN` (R2/R3: ONLY when proven non-NaN AND
//     in [-65504, 65504]!), `InterpAttr` fusion, and dead-code elimination.
//   - Unit 2 (`src/ir/pass_{masks,uniformity,exec_rbw,waterfall,lds,lockstep,pipeline}.cpp`):
//     inverse-ballot pushdown, 6-level uniformity & interval bounds, exec/RBW, R6 waterfall erasure,
//     R4 3D LDS bounds & wave-independence, WaveMode selection & nested LockstepRegion tree.
//
// Contract invariants every pass MUST preserve:
//   1. `verify_ir(m, g, err)` passes before and after the pass (every non-dead instruction's operands are non-dead,
//      dominate the use, and match the op's static `Ty`; Phi incoming lists match `blocks[b].preds`).
//   2. Dead instructions are marked with `IF_Dead` (do NOT erase from `IrModule::insts`, keeping ValueIds stable).
//      Dead Phis may be removed from `IrBlock::phis` once zero live uses remain.
//   3. Passes that replace a ValueId MUST rewrite all uses in `phis`, `body`, `term`, AND `shell_returns`!
//   4. Canonical pipeline order & form contract (what each pass may assume about earlier rewrites):
//        waterfall -> masks -> exec -> uniformity -> fold (incl. origins) -> lds -> quad -> lockstep
//      Why this order:
//        - `waterfall`, `masks`, and `exec` run BEFORE `uniformity` so erased waterfall loops, simplified mask
//          predicates, and elided `LaneSelect`s sharpen uniformity (`Scope`, `group_uniform`) and `[umin, umax]`
//          intervals.
//        - `fold` (which runs `find_origins` internally) folds constant address arithmetic before `lds` and `quad`.
//        - `lds` and `lockstep` depend on `uniformity`'s `group_uniform` and `[umin, umax]`, so they run after it.
//      Form assumptions (a pass's output forms are part of the contract, so a later pass follows them):
//        - `masks` may fold `MaskLaneBit(MaskFromLane(b)) -> b` and clone `Phi(Mask)` to `Phi(B1)`.
//        - `exec` may elide redundant `LaneSelect`, fold `Bitcast(T, Bitcast(U, x)) -> x`, and retype float-valued
//          `LaneSelect`/`Select`/`Phi` clusters to `Ty::F32` (wrapping remaining `U32` consumers in `Bitcast(U32,
//          F32)`). Any integer/address analysis following `U32` values after `exec` MUST look through `Op::Copy` and
//          `Op::Bitcast`.
//        - `fold` may replace constant expressions with `Const32`/`Const64`/`ConstBool`, rewrite `SLoad` -> `UboLoad`,
//          and mark dead ops `IF_Dead`.
//        - `pass_lds` may insert `Op::Barrier` (with `sub = Barrier_Workgroup` or `Barrier_Subgroup`) at any point in a
//          block's `body` (e.g. after an LDS write or at a GU join), preserving `verify_ir()`.
//        - `pass_fold` MUST be idempotent.
//   5. WaveMode decision & refusal contract (stage rules vs passes):
//        - The stage's rule (`choose_wave_mode_<stage>` in `wave_mode_*.cpp`) is the ONE place a program's `WaveMode`
//          is decided; only the stage's rule or the writer refuses.
//        - `pass_lockstep` records facts and NEVER refuses and NEVER sets `IrModule::wave_mode`:
//            * `IF_PerLane` on `MaskAny`: Case-1 proven safe per-lane in `Independent` mode (no wave op survives
//              anywhere; `MaskFromLane` inside the arm is per-lane with zero barriers).
//            * `IF_HalfLocal` on `MaskAny`: Case-1 proven safe as intra-32-lane `OpGroupNonUniformAny` in convergent/
//              lockstep modes (no `MaskFromLane`/sync/barrier inside the arm; `group_uniform` cleared on arm blocks).
//            * `lockstep_has_non_gu_barrier`, `lockstep_non_gu_xchg_blocks`, `lockstep_region_reason`, and `regions[]`
//              (empty for one-wave compute groups under C3).
//          Stage rules read those facts without ever being preempted or forced into lockstep by `pass_lockstep`.
//        - Unlowered lockstep regions are refused at the point where the refusal is true: by a stage rule that chooses
//          `WorkgroupLockstep` for a multi-wave program with non-empty `regions` / `lockstep_non_gu_xchg_blocks`, and
//          again by the writer (`spv_wave.cpp`). A one-wave compute group under C3 needs no region.
//        - Pass-to-stage-rule refusal channel: a pass that proves a program untranslatable records the reason in
//          `IrModule::pass_refusal` (a `xlat::Refusal`, `Reason::none` when clear) instead of refusing itself;
//          `choose_wave_mode` / the stage rule returns that refusal. (`pass_lds` and any future pass share this field.)
//        - Independent-mode rule for `Op::MaskAny`: taking a non-constant `MaskAny` branch per lane in `Independent`
//          mode is sound ONLY when Case 1 (`IF_PerLane`, conditions (a)-(f)) proves every such branch (or a stage
//          rule proves its own equivalence, e.g. `pass_quad` outside bits in pixel); otherwise the program MUST run in
//          a wave mode or be refused by name.
//   6. Constant-branch CFG pruning & `Cfg` consistency (`pass_pipeline.cpp::prune_const_branches`):
//        - Immediately after `pass_waterfall` and again after `pass_fold`, `run_ir_passes` prunes every live
//          `Op::CondBranch` whose condition is a constant `ConstBool` (rewriting it to `Op::Branch` to the taken
//          successor), marks newly unreachable blocks `dead` (marking their instructions `IF_Dead` and erasing their
//          `shell_returns`), filters and simplifies Phis on remaining live blocks (collapsing single-predecessor and
//          identical-operand Phis), and refreshes `Cfg& g` (edges, `order`/`rpo`, `idom`, `back`, `header`, `merge`)
//          to agree with `IrModule::blocks` and `IrModule::rpo`.
//        - Later passes (`masks`, `exec`, `uniformity`, `lds`, `quad`, `lockstep`), stage rules (`lane_form`,
//          `wave_mode_*`), and `structure(cfg, structured)` therefore see no dead back-edge or constant `CondBranch`
//          from an erased waterfall loop or a folded branch, and `Cfg` and `IrModule::blocks` agree.
// ===================================================================================================================
#pragma once

#include "ir.h"

#include <span>
#include <string>

namespace xlat::ir {

struct PassOptions {
    uint32_t target_subgroup_size = 32; // 32 (RTX 5080 / default) or 64 (RADV wave64)
    bool device_flushes_denormals = false;
    bool device_fma = false;
    bool device_float16 = false;
    bool table_blocks = true;
    bool direct_addresses = false;
    bool exact_intersection = false;
    bool native_ray_query = false;
    bool device_ray_tracing_position_fetch = true;
    bool native_ray_query_canonical_leak_plug = true; // Input::native_ray_query_canonical_leak_plug
    bool reuse_ray_query = false;                     // Input::reuse_ray_query
    bool subgroup_partitioned = false;                // TargetCaps::subgroup_partitioned (W5 waterfall erasure)
    DebugOptions debug;                               // Input::debug
    // Optional comma-separated pass list: subset of
    // "waterfall,masks,exec,uniformity,fold,shortcircuit,tailmerge,reroll,lds,quad,lockstep,outline", or "all" /
    // "none". Empty string runs the full canonical pipeline. (Origin discovery runs inside `fold`.)
    std::string pass_filter;
    uint32_t outline_min_insts = 0;        // 0 = default size gate (12,000 live IR insts); non-zero overrides for tests
    uint32_t outline_min_region_insts = 0; // 0 = default region gate (40 live IR insts); non-zero overrides for tests
    uint32_t shortcircuit_min_loads = 0;   // 0 = default gate (64 live buffer loads); non-zero overrides for tests
    uint32_t tailmerge_min_insts = 0;      // 0 = default gate (>=6000 insts, >=1500 & >=10% saved); non-zero for tests
    uint32_t reroll_min_insts = 0;         // 0 = default size gate (6,000 live IR insts); non-zero overrides for tests
    uint32_t reroll_min_savings = 0;       // 0 = default savings gate (400 live IR insts); non-zero overrides for tests
    std::span<const CbvWordFact> cbv_words;              // Input::cbv_words (pass_cbv_words)
    std::span<const UserDataConstFact> user_data_consts; // Input::user_data_consts (pass_const_spec)
    std::span<const CBufferConstFact> cbuffer_consts;    // Input::cbuffer_consts (pass_const_spec)
    uint32_t exec_branch_mode = 3; // 0 = off, 1 = ALU-only Wave32 SESE, 2 = all ballot-free mem+ALU+inner-loop
                                   // SESE, 3 = cost-guided out-of-loop SESE + two-arm if-else fusion (default),
                                   // 4 = all + WorkgroupLockstep GU half_local SESE (cs/w64, ms/w64)
};

struct PassStats {
    uint32_t inverse_ballots_cancelled = 0;
    uint32_t lane_selects_elided = 0;
    uint32_t undef_sinks_guarded = 0;
    uint32_t waterfalls_erased = 0;
    uint32_t rfl_collapsed = 0;
    uint32_t folded_insts = 0;
    uint32_t mem_origins_found = 0;
    uint32_t dce_removed = 0;
    uint32_t shortcircuit_regions = 0;
    uint32_t shortcircuit_blocks_removed = 0;
    uint32_t reroll_loops = 0;
    uint32_t reroll_blocks_removed = 0;
    uint32_t tailmerge_blocks_removed = 0;
    uint32_t tailmerge_insts_removed = 0;
    uint32_t lds_in_bounds = 0;
    uint32_t lds_total = 0;
    bool lds_wave_independent = true;
    uint32_t lockstep_envelopes = 0;
    uint32_t lockstep_loops = 0;
    uint32_t non_gu_barrier_refusals = 0;
    uint32_t outlined_fns = 0;
    uint32_t outlined_calls = 0;
    uint32_t rayquery_regions = 0;
    uint32_t unscalarized_rfl = 0;
    uint32_t unscalarized_mask_any = 0;
    uint32_t unscalarized_quad_red = 0;
    uint32_t unscalarized_bitwalk_loops = 0;
    uint32_t exec_branches_lifted = 0;
    uint32_t exec_branch_ls_elided = 0;
    uint32_t exec_branches_fused = 0;
    std::vector<CbvWordSlot> cbv_word_slots; // pass_cbv_words: the program's candidate words (Description recipe)
    uint32_t cbv_words_specialized = 0;      // pass_cbv_words: words the guard tests (0: no specialization)
    uint32_t const_spec_user_applied = 0;    // pass_const_spec: UserDataConstFact applications
    uint32_t const_spec_cbv_applied = 0;     // pass_const_spec: CBufferConstFact applications
    std::string refusal_detail;
};

struct ExecBranchCensus {
    uint32_t total_maskany = 0;
    uint32_t sese_diamonds = 0;
    uint32_t eligible_alu_only = 0;
    uint32_t eligible_with_mem = 0;
    uint32_t eligible_alu_insts = 0;
    uint32_t eligible_ls = 0;
    uint32_t rej_not_sese = 0;
    uint32_t rej_loop = 0;
    uint32_t rej_not_per_lane = 0;
    uint32_t rej_salu_escape = 0;
    uint32_t rej_cross_lane_ballot = 0;
    uint32_t rej_barrier_sync = 0;
    uint32_t rej_wqm_deriv = 0;
    uint32_t rej_mem = 0;
    uint32_t rej_lds = 0;
    uint32_t rej_liveout_phi = 0;
};

// Bounded recursive implication proofs shared by pass_fold and pass_masks for the exact universal tautology
// LAnd(MaskAny(M), b) === b whenever b => lane_bit(M). `resolve` maps each ValueId to its canonical replacement
// (identity in pass_fold, active replacement chain in pass_masks). Depth cap is 8.
template <class Resolve>
inline bool b1_implies_b1(const IrModule& m, ValueId sub, ValueId sup, Resolve&& resolve, int depth = 0) {
    if (!sub || !sup || depth > 8)
        return false;
    sub = resolve(sub);
    sup = resolve(sup);
    if (sub == sup)
        return true;
    const IrInst& si = m.insts[sub];
    const IrInst& ui = m.insts[sup];
    if (si.op == Op::Copy)
        return b1_implies_b1(m, si.args[0], sup, resolve, depth + 1);
    if (ui.op == Op::Copy)
        return b1_implies_b1(m, sub, ui.args[0], resolve, depth + 1);
    if (si.op == Op::LAnd && (b1_implies_b1(m, si.args[0], sup, resolve, depth + 1) ||
                              b1_implies_b1(m, si.args[1], sup, resolve, depth + 1)))
        return true;
    if (ui.op == Op::LAnd)
        return b1_implies_b1(m, sub, ui.args[0], resolve, depth + 1) &&
               b1_implies_b1(m, sub, ui.args[1], resolve, depth + 1);
    if (ui.op == Op::LOr)
        return b1_implies_b1(m, sub, ui.args[0], resolve, depth + 1) ||
               b1_implies_b1(m, sub, ui.args[1], resolve, depth + 1);
    return false;
}

template <class Resolve>
inline bool b1_implies_mask_bit(const IrModule& m, ValueId b, ValueId mv, Resolve&& resolve, int depth = 0) {
    if (!b || !mv || depth > 8)
        return false;
    b = resolve(b);
    mv = resolve(mv);
    const IrInst& bi = m.insts[b];
    const IrInst& mi = m.insts[mv];
    if (bi.op == Op::Copy)
        return b1_implies_mask_bit(m, bi.args[0], mv, resolve, depth + 1);
    if (mi.op == Op::Copy || mi.op == Op::MaskWqm)
        return b1_implies_mask_bit(m, b, mi.args[0], resolve, depth + 1);
    if (bi.op == Op::MaskLaneBit && resolve(bi.args[0]) == mv)
        return true;
    if (mi.op == Op::MaskFromLane && b1_implies_b1(m, b, mi.args[0], resolve, 0))
        return true;
    if (mi.op == Op::MaskAnd)
        return b1_implies_mask_bit(m, b, mi.args[0], resolve, depth + 1) &&
               b1_implies_mask_bit(m, b, mi.args[1], resolve, depth + 1);
    if (mi.op == Op::MaskOr)
        return b1_implies_mask_bit(m, b, mi.args[0], resolve, depth + 1) ||
               b1_implies_mask_bit(m, b, mi.args[1], resolve, depth + 1);
    if (bi.op == Op::LAnd)
        return b1_implies_mask_bit(m, bi.args[0], mv, resolve, depth + 1) ||
               b1_implies_mask_bit(m, bi.args[1], mv, resolve, depth + 1);
    return false;
}

// Unit P1: constant/algebraic folding, descriptor/address origin tracking, float/interp folds, DCE
// (src/ir/pass_fold.cpp).
void pass_fold(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st = nullptr);
// full_fp_proofs=false: FNZ/CvtF16F32NoNaN-only re-pass (used after simplify_independent_exec_cfg without overwriting
// existing fp_proof demand annotations).
uint32_t prove_fmul_fnz(IrModule& m, bool full_fp_proofs = true);
std::vector<uint8_t> find_clamped_legacy_muls(const IrModule& m);

// Unit 2 core analysis & transformation passes (src/ir/pass_*.cpp).
// full_opt=false: lightweight post-exec-branch cleanup without re-running cross-block ballot fusion.
void pass_masks_inverse_ballot(IrModule& m, const Cfg& g, PassStats* st = nullptr, bool full_opt = true);
void pass_uniformity(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st = nullptr);
void pass_exec_rbw(IrModule& m, const Cfg& g, PassStats* st = nullptr);
// Non-mutating IR eligibility census for SESE EXEC-to-branch lifting.
ExecBranchCensus census_exec_branch(const IrModule& m, const Cfg& g);
// Guarded SESE EXEC-to-branch lifting + if-else fusion (PassOptions::exec_branch_mode).
bool pass_exec_branch(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);
void pass_waterfall(IrModule& m, const Cfg& g, PassStats* st = nullptr, const PassOptions* opts = nullptr);
void pass_lds(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st = nullptr);
bool pass_lockstep(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

// Collapses acyclic duplicated short-circuit buffer-load decision DAGs into compact linear chains via ROBDD proof.
bool pass_shortcircuit(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

// Re-rolls consecutive or guarded-consecutive isomorphic/near-isomorphic SESE region chains into structured loops.
bool pass_reroll(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

// Bottom-up exact common-tail block merging on lifted SSA IR (preserves GetPc64, convergence, and reducibility).
bool pass_tailmerge(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

// Guarded constant-buffer word specialization (pass_cbv_words.cpp): publishes the entry-block constant-buffer words
// branch conditions depend on (st->cbv_word_slots) and, given facts for some (opts.cbv_words), splits the entry block
// on a uniform guard into a copy of the program with those words constant and the program itself. Runs once, after
// the first pass_fold (origins). True when it specialized (run uniformity + fold + prune after).
bool pass_cbv_words(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

// Unconditional root-constant (UserData) and direct-root CBV known-bits specialization (pass_const_spec.cpp).
// Canonicalizers are order-independent, mask-normalizing, and conflict-safe.
std::vector<UserDataConstFact> canonicalize_user_data_consts(std::span<const UserDataConstFact> in);
std::vector<CBufferConstFact> canonicalize_cbuffer_consts(std::span<const CBufferConstFact> in);
bool pass_const_spec(IrModule& m, const PassOptions& opts, PassStats* st = nullptr);

// Rebuilds Cfg g, m.rpo, live/dead blocks, IrBlock::preds, and filtered Phis after a CFG rewrite.
void refresh_ir_cfg(IrModule& m, Cfg& g);

// Prunes dead edges of constant Op::CondBranch instructions in m, removes unreachable blocks/Phis/shell_returns,
// and refreshes Cfg g so g and m.blocks/m.rpo agree. Returns true if any edge or Phi was pruned.
bool prune_const_branches(IrModule& m, Cfg& g, PassStats* st = nullptr);

// Fold bitwise float sign-bit masks (`IAnd(x, 0x7fffffff)` / `IXor(x, 0x80000000)`)
// into `Op::FAbs` / `Op::FNeg` when every transitive consumer is F32 arithmetic/compare/convert (never raw-bit,
// `FClass`, store/export, or `ShellReturnState`). Defined in pass_masks.cpp.
bool pass_fold_bitwise_float_sign(IrModule& m);

// Shrinks or removes non-coherent (no IF_Glc / IF_Dlc) Op::SBufferLoads whose trailing lanes (or all lanes) have no
// live Op::Extract users. Leaves loads with any non-Extract live user intact. Returns the number of SBufferLoads
// marked IF_Dead. Defined in pass_fold.cpp.
uint32_t narrow_dead_sbuf_loads(IrModule& m);

// Runs the canonical pass pipeline (or only the comma-separated passes named in opts.pass_filter).
// Refreshes Cfg g whenever pass_waterfall or pass_fold folds a branch condition to a constant.
// Returns false if an unknown pass name is given.
bool run_ir_passes(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

} // namespace xlat::ir
