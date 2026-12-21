// The mesh stage (design sections 3 and 5; q66), carried over from src/emit/stage_mesh.cpp, lower/exports.cpp and
// lower/control.cpp. The wave mode is wave_mode_mesh.cpp's.
//
// What the console does (read from the game's 9,282 mesh programs, all wave64): a group is 128 threads in two 64-lane
// waves. Every program starts `s_mov_b64 exec, -1`, takes its lane from `v_mbcnt_lo/hi` of all ones, its wave from
// s3[27:24] and its thread index as wave * 64 + lane; the group's number is `v_readfirstlane v5` (128 group) shifted
// right by 7. Root arguments start at s16. A thread sends `MSG_GS_ALLOC_REQ` with m0 = primitives << 12 | vertices;
// each thread then exports its own vertex (`exp pos0`, `exp paramN`) and its own primitive (`exp prim`: three 10-bit
// indices, bit 31 culled).
//
// Here one console group is one Vulkan mesh workgroup. By default (and on devices with
// `maxPreferredMeshWorkGroupInvocations >= 128` such as Radeon, which prefer 128 invocations and local-invocation
// vertex output, or when the program uses LDS/stores or cannot prove SendMsg runs in threads 0..31), the workgroup is
// 128 invocations, invocation t the console's thread t (wave t / 64, lane t % 64). When the device prefers a smaller
// mesh workgroup (`opts.mesh_preferred_workgroup < 128`, e.g. 32 on RTX 5080) on a non-LDS, non-store program with
// `facts.sendmsg_in_first_32`, the group is packed onto 32 invocations (Independent, 4 iterations) or 64 invocations
// (WorkgroupLockstep, 2 iterations) so 32-lane hardware does not 4x thread-coarsen live registers across the allocation
// barrier and SetMeshOutputsEXT. Exports go to the invocation's own copies while the body runs; the message stores its
// m0 in a group word (whatever exec is: the console's wave sends it with any lanes on). After iteration 0's body,
// behind a barrier, every invocation calls SetMeshOutputsEXT with the message's counts (the group's: the wave-mode rule
// shows it) and each iteration writes its own vertex and primitive from its copies: the console's thread t exports
// vertex t and primitive t.
#include "shell_mesh.h"
#include "half_form.h"
#include "ir_dom.h"
#include "lane_form.h"
#include "shell_vertex.h"

#include "../emit.h" // location_of

#include <algorithm>
#include <array>
#include <functional>
#include <string>

namespace xlat {
Element sig_element(const SigElement& e, uint32_t loc); // emit/locations.cpp
} // namespace xlat

namespace xlat::ir {

namespace {

// The test capture's record (mesh_whole.py; emit_state.h's kMeshCapture*): per group the m0, then per thread its
// primitive word, position and 32 parameters.
constexpr uint32_t kCaptureThreadWords = 1 + 4 + 4 * 32, kCaptureGroupWords = 1 + 128 * kCaptureThreadWords;
constexpr uint32_t kCulled = 0x80000000u; // a primitive word nobody exported: culled
constexpr uint32_t kPos0 = 12, kPrim = 20, kParam0 = 32;
constexpr uint32_t kDecInvariant =
    18; // SPIR-V Decoration::Invariant (bit-identical Position across pruned/generic libs)

bool is_shared_or_mem_write_op(Op op) {
    switch (op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::GlobalStore:
    case Op::BufAtomic:
    case Op::GlobalAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::LdsRead:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::LowLdsLoad:
    case Op::LowLdsStore:
    case Op::LowLdsAtomic:
    case Op::LowMemStore:
    case Op::LowMemAtomic:
    case Op::LowBufStore:
    case Op::LowBufAtomic:
    case Op::LowSsboStore:
    case Op::LowSlotStore:
    case Op::LowFmtStoreFn:
    case Op::LowFmtStoreConst:
    case Op::LowTexelStore:
    case Op::LowImgStore:
    case Op::LowImgAtomic:
        return true;
    default:
        return false;
    }
}

// True ONLY for pure register/ALU/mask/control-flow/per-thread-Export ops that provably touch zero guest
// shared, buffer, global, or image memory and perform zero guest synchronization. Any op outside this whitelist
// (every load, store, atomic, LDS, image, barrier, sendmsg, call, or Low* memory op) is conservatively treated as
// potentially observing or ordering guest memory across alloc_bar.
bool is_pure_non_mem_after_alloc_op(Op op) {
    if (op >= Op::LNot && op <= Op::MovRelWrite)
        return true;
    switch (op) {
    case Op::Nop:
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::Undef:
    case Op::Entry:
    case Op::Phi:
    case Op::Copy:
    case Op::Bitcast:
    case Op::Extract:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::GetPc64:
    case Op::Branch:
    case Op::CondBranch:
    case Op::Return:
    case Op::SetRegMode:
    case Op::MaskConst:
    case Op::MaskEntry:
    case Op::MaskFromLane:
    case Op::MaskFromBits:
    case Op::MaskBfm:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskAndN2:
    case Op::MaskNot:
    case Op::MaskSelect:
    case Op::MaskLaneBit:
    case Op::MaskAny:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::LaneSelect:
    case Op::MbcntLo:
    case Op::MbcntHi:
    case Op::Export:
    case Op::LowTuple:
    case Op::LowAssume:
        return true;
    default:
        return false;
    }
}

// True when the module touches LDS or performs any buffer/global/image store or atomic. With none, an in-body barrier
// orders only MSG_GS_ALLOC_REQ against exports, which the shell already orders behind its own workgroup barrier.
bool has_shared_or_mem_writes(const IrModule& ir) {
    if (ir.uses_lds)
        return true;
    for (size_t i = 1; i < ir.insts.size(); i++) {
        const IrInst& ins = ir.insts[i];
        if (ins.flags & IF_Dead)
            continue;
        if (is_shared_or_mem_write_op(ins.op))
            return true;
    }
    return false;
}

// Compute per-block cycle membership (Tarjan SCC on main CFG).
std::vector<uint8_t> compute_in_cycle(const IrModule& ir) {
    const size_t nb = ir.blocks.size();
    std::vector<uint8_t> in_cycle(nb, 0);
    std::vector<uint32_t> idx(nb, 0), low(nb, 0);
    std::vector<uint8_t> on_stk(nb, 0);
    std::vector<BlockId> stk;
    uint32_t next_idx = 1;
    struct Frame {
        BlockId u;
        size_t si;
    };
    std::vector<Frame> call;
    for (BlockId root : ir.rpo) {
        if (root >= nb || ir.blocks[root].dead || idx[root])
            continue;
        idx[root] = low[root] = next_idx++;
        stk.push_back(root);
        on_stk[root] = 1;
        call.push_back({root, 0});
        while (!call.empty()) {
            Frame& f = call.back();
            const BlockId u = f.u;
            if (f.si < ir.blocks[u].succs.size()) {
                const BlockId v = ir.blocks[u].succs[f.si++];
                if (v >= nb || ir.blocks[v].dead)
                    continue;
                if (v == u)
                    in_cycle[u] = 1;
                if (!idx[v]) {
                    idx[v] = low[v] = next_idx++;
                    stk.push_back(v);
                    on_stk[v] = 1;
                    call.push_back({v, 0});
                } else if (on_stk[v]) {
                    low[u] = std::min(low[u], idx[v]);
                }
            } else {
                if (low[u] == idx[u]) {
                    std::vector<BlockId> comp;
                    for (;;) {
                        const BlockId w = stk.back();
                        stk.pop_back();
                        on_stk[w] = 0;
                        comp.push_back(w);
                        if (w == u)
                            break;
                    }
                    if (comp.size() > 1)
                        for (BlockId w : comp)
                            in_cycle[w] = 1;
                }
                call.pop_back();
                if (!call.empty())
                    low[call.back().u] = std::min(low[call.back().u], low[u]);
            }
        }
    }
    return in_cycle;
}

// True when a WorkgroupLockstep mesh module has any live operation that exchanges between the two 32-lane halves
// of a 64-lane console wave (requires LocalSize >= 64). When false, every wave operation is either strictly
// intra-32-lane (half_local, half_form zero_xchg under mesh_opt, or intra-half shuffle such as
// ds_swizzle/dpp/permlanex16) or a non-loop, group-uniform lane-0 ReadFirstLane (exec bit 0 statically set, outside
// outlined helpers), which spv_wave carries from half 0 (it=0,2) to half 1 (it=1,3) via a Private slot with zero
// v_xchg barriers or shared memory.
bool has_cross_half_xchg(const IrModule& ir, const WaveModeDecision& d) {
    std::vector<uint8_t> hl(ir.insts.size(), 0);
    for (ValueId v : d.half_local)
        if (v < hl.size())
            hl[v] = 1;
    std::vector<uint8_t> zx(ir.insts.size(), 0);
    for (ValueId v : d.zero_xchg)
        if (v < zx.size())
            zx[v] = 1;
    const size_t nb = ir.blocks.size();
    const std::vector<uint8_t> in_cycle = compute_in_cycle(ir);
    auto is_wg32_lane0_rfl = [&](const IrInst& u, bool in_outlined) -> bool {
        if (in_outlined || u.op != Op::ReadFirstLane)
            return false;
        if (!(ir.passes_run & Pass_Uniformity) || u.block >= nb || !ir.blocks[u.block].group_uniform ||
            in_cycle[u.block])
            return false;
        if (!u.args[1] || u.args[1] >= ir.insts.size())
            return false;
        const IrInst& em = ir.insts[u.args[1]];
        return em.op == Op::MaskEntry || (em.op == Op::MaskConst && (em.imm & 1ull) != 0);
    };
    auto scan_block = [&](BlockId b, bool in_outlined) -> bool {
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& u = ir.insts[id];
            if (u.flags & IF_Dead)
                continue;
            if (u.op == Op::WorkgroupAny || u.op == Op::WriteLane)
                return true;
            if (u.op == Op::ReadFirstLane && !hl[id]) {
                if (!is_wg32_lane0_rfl(u, in_outlined))
                    return true;
                continue;
            }
            if ((u.op == Op::MaskFromLane || u.op == Op::ReadLane) && !hl[id] && !zx[id])
                return true;
            if (is_mask_query_op(u.op) && !zx[id])
                return true;
            if (lane::is_cross_lane(u.op) && !is_intra_half_op(u.op) && !hl[id] && !zx[id] &&
                u.op != Op::ReadFirstLane && u.op != Op::ReadLane && u.op != Op::WriteLane)
                return true;
        }
        return false;
    };
    for (BlockId b : ir.rpo)
        if (!ir.blocks[b].dead && scan_block(b, false))
            return true;
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            if (scan_block(b, true))
                return true;
    return false;
}

// Plan for Direct-to-Output mesh export lowering (opt-in Input::mesh_opt): finds a single group-uniform, non-loop
// Op::Barrier `alloc_bar` that post-dominates entry (no Return bypasses it), executes strictly after every Op::SendMsg,
// and strictly dominates every live real Op::Export. When found, OpSetMeshOutputsEXT runs at `alloc_bar` (on it == 0
// when packed) and every vertex export writes directly to Output storage, eliminating all Private v_out copies and the
// post-body workgroup barrier.
struct DirectOutPlan {
    bool active = false;
    ValueId alloc_bar = 0;
    // Barrier where OpSetMeshOutputsEXT runs: defaults to alloc_bar, or hoisted to the last real workgroup barrier
    // strictly dominating alloc_bar when uniform_alloc_val's pure WG-uniform DAG is available there (avoids splitting
    // NVuc's 4x thread-coarsening loop between vertex shading and direct Output writes).
    ValueId set_bar = 0;
    // Non-zero when the single SendMsg's m0 is group-uniform, dominates alloc_bar (or is a pure WG-uniform DAG),
    // is guaranteed executed by thread 0, and no LDS/store/atomic is reachable after alloc_bar: OpSetMeshOutputsEXT
    // reads m0 directly without v_alloc.
    ValueId uniform_alloc_val = 0;
    // True ONLY when OpSetMeshOutputsEXT hoisted to set_bar != alloc_bar AND zero memory/LDS/image/sync ops
    // (including loads such as LowMemLoad) are reachable after alloc_bar.
    bool drop_alloc_bar = false;
    std::vector<ValueId> alloc_reemit; // non-dominating pure WG-uniform ops in m0's DAG to re-emit at set_bar
    std::array<bool, 64> has_tgt{};
};

DirectOutPlan plan_direct_out(const IrModule& ir, const MeshFacts& facts, const SlotMap& pm, bool pm_ok) {
    DirectOutPlan plan;
    if (!pm_ok || !ir.mesh_max_vertices || !ir.mesh_max_primitives || !(ir.passes_run & Pass_Uniformity) ||
        ir.rpo.empty())
        return plan;
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            if (b < ir.blocks.size() && !ir.blocks[b].dead)
                for (ValueId id : ir.blocks[b].body) {
                    const IrInst& u = ir.insts[id];
                    if (!(u.flags & IF_Dead) && (u.op == Op::Export || u.op == Op::SendMsg))
                        return plan;
                }
    const size_t nb = ir.blocks.size();
    const std::vector<uint8_t> in_cycle = compute_in_cycle(ir);
    IrDom dom;
    IrDom::build(ir, dom.d);

    std::vector<uint8_t> has_sendmsg(nb, 0), has_ret(nb, 0);
    ValueId sole_sendmsg = 0;
    uint32_t sendmsg_count = 0;
    struct ExpSite {
        BlockId b;
        size_t pos;
    };
    std::vector<ExpSite> exp_sites;
    bool any_vtx_exp = false;
    for (BlockId b : ir.rpo) {
        if (b >= nb || ir.blocks[b].dead)
            continue;
        const IrBlock& B = ir.blocks[b];
        if (B.term && !(ir.insts[B.term].flags & IF_Dead) && ir.insts[B.term].op == Op::Return)
            has_ret[b] = 1;
        for (size_t pos = 0; pos < B.body.size(); pos++) {
            const IrInst& u = ir.insts[B.body[pos]];
            if (u.flags & IF_Dead)
                continue;
            if (u.op == Op::SendMsg) {
                has_sendmsg[b] = 1;
                sole_sendmsg = B.body[pos];
                sendmsg_count++;
                continue;
            }
            if (u.op != Op::Export)
                continue;
            const uint32_t tgt = exp_tgt(u.imm), en = exp_en(u.imm);
            if (tgt == 9)
                continue;
            if (tgt == kPrim) {
                if (en != 1 || exp_compr(u.imm))
                    return plan; // let normal put() emit exact refusal
                plan.has_tgt[tgt] = true;
                continue;
            }
            if (en == 0) {
                if (tgt == kPos0)
                    plan.has_tgt[kPos0] = true;
                continue;
            }
            if (tgt < kPos0 || (tgt >= 16 && tgt < kParam0) || tgt >= 64)
                return plan; // let normal put() emit exact refusal
            if (tgt > kPos0 && tgt < 16) {
                bool any = false, cull;
                uint32_t index;
                for (uint32_t k = 0; k < 4; k++)
                    any |= clip_cull_slot(ir, tgt - kPos0, k, cull, index);
                if (!any)
                    return plan; // let normal put() emit exact refusal
            } else if (tgt >= kParam0) {
                const auto& c4 = pm.comp[tgt - kParam0];
                bool any = false;
                for (int16_t e : c4)
                    any |= e >= 0 && ir.osg[e].system_value == 0;
                if (!any)
                    continue;
            }
            plan.has_tgt[tgt] = true;
            any_vtx_exp = true;
            exp_sites.push_back({b, pos});
        }
    }
    if (!any_vtx_exp)
        return plan;

    const BlockId entry = ir.rpo[0];
    auto reaches_ret_without = [&](BlockId skip) -> bool {
        if (entry == skip)
            return false;
        std::vector<uint8_t> vis(nb, 0);
        std::vector<BlockId> q = {entry};
        vis[entry] = 1;
        while (!q.empty()) {
            const BlockId u = q.back();
            q.pop_back();
            if (has_ret[u])
                return true;
            for (BlockId v : ir.blocks[u].succs)
                if (v < nb && !ir.blocks[v].dead && v != skip && !vis[v]) {
                    vis[v] = 1;
                    q.push_back(v);
                }
        }
        return false;
    };
    auto reaches_sendmsg_from_succs = [&](BlockId start) -> bool {
        std::vector<uint8_t> vis(nb, 0);
        std::vector<BlockId> q;
        for (BlockId v : ir.blocks[start].succs)
            if (v < nb && !ir.blocks[v].dead && !vis[v]) {
                vis[v] = 1;
                q.push_back(v);
            }
        while (!q.empty()) {
            const BlockId u = q.back();
            q.pop_back();
            if (has_sendmsg[u])
                return true;
            for (BlockId v : ir.blocks[u].succs)
                if (v < nb && !ir.blocks[v].dead && !vis[v]) {
                    vis[v] = 1;
                    q.push_back(v);
                }
        }
        return false;
    };

    for (BlockId b : ir.rpo) {
        if (b >= nb || ir.blocks[b].dead || !ir.blocks[b].group_uniform || in_cycle[b])
            continue;
        const IrBlock& B = ir.blocks[b];
        for (size_t pos = 0; pos < B.body.size(); pos++) {
            const ValueId bid = B.body[pos];
            const IrInst& u = ir.insts[bid];
            if ((u.flags & IF_Dead) || u.op != Op::Barrier)
                continue;
            if (std::find(facts.dropped_barriers.begin(), facts.dropped_barriers.end(), bid) !=
                facts.dropped_barriers.end())
                continue;
            bool sm_after_in_blk = false;
            for (size_t k = pos + 1; k < B.body.size(); k++) {
                const IrInst& w = ir.insts[B.body[k]];
                if (!(w.flags & IF_Dead) && w.op == Op::SendMsg) {
                    sm_after_in_blk = true;
                    break;
                }
            }
            if (sm_after_in_blk || reaches_sendmsg_from_succs(b) || reaches_ret_without(b))
                continue;
            auto dom_all_exp = [&](BlockId tb, size_t tpos) -> bool {
                for (const ExpSite& es : exp_sites) {
                    if (es.b == tb) {
                        if (es.pos <= tpos)
                            return false;
                    } else if (!dom.dominates(tb, es.b)) {
                        return false;
                    }
                }
                return true;
            };
            const bool b_dom = dom_all_exp(b, pos);
            DirectOutPlan cand;
            cand.alloc_bar = bid;
            cand.set_bar = bid;
            BlockId set_blk = b;
            size_t set_pos = pos;
            if (b_dom || (sendmsg_count == 1 && sole_sendmsg)) {
                // Check if the single SendMsg's m0 is group-uniform, dominates `b` (or an earlier real barrier),
                // is guaranteed executed by thread 0, and no LDS/memory/sync op is reachable after `bid`.
                if (sendmsg_count == 1 && sole_sendmsg) {
                    const IrInst& sm = ir.insts[sole_sendmsg];
                    const ValueId m0 = sm.args[0];
                    bool mem_after = false;
                    bool any_mem_or_sync_after = false;
                    auto scan_after_inst = [&](const IrInst& inst) {
                        if (inst.flags & IF_Dead)
                            return;
                        if (is_shared_or_mem_write_op(inst.op))
                            mem_after = true;
                        if (!is_pure_non_mem_after_alloc_op(inst.op))
                            any_mem_or_sync_after = true;
                    };
                    for (size_t k = pos + 1; k < B.body.size() && !(mem_after && any_mem_or_sync_after); k++)
                        scan_after_inst(ir.insts[B.body[k]]);
                    if (!(mem_after && any_mem_or_sync_after)) {
                        std::vector<uint8_t> vis(nb, 0);
                        std::vector<BlockId> q;
                        for (BlockId v : B.succs)
                            if (v < nb && !ir.blocks[v].dead && !vis[v]) {
                                vis[v] = 1;
                                q.push_back(v);
                            }
                        while (!q.empty() && !(mem_after && any_mem_or_sync_after)) {
                            const BlockId x = q.back();
                            q.pop_back();
                            for (ValueId vid : ir.blocks[x].body) {
                                scan_after_inst(ir.insts[vid]);
                                if (mem_after && any_mem_or_sync_after)
                                    break;
                            }
                            for (BlockId v : ir.blocks[x].succs)
                                if (v < nb && !ir.blocks[v].dead && !vis[v]) {
                                    vis[v] = 1;
                                    q.push_back(v);
                                }
                        }
                    }
                    auto strip = [&](ValueId v) {
                        for (int d = 0; d < 8 && v && v < ir.insts.size() && ir.insts[v].op == Op::Copy; d++)
                            v = ir.insts[v].args[0];
                        return v;
                    };
                    auto is_tid0_pred = [&](ValueId c, bool want_true) -> bool {
                        for (int d = 0; d < 4; d++) {
                            c = strip(c);
                            if (!c || c >= ir.insts.size())
                                return false;
                            if (ir.insts[c].op == Op::LNot) {
                                want_true = !want_true;
                                c = ir.insts[c].args[0];
                                continue;
                            }
                            if (ir.insts[c].op == Op::MaskAny) {
                                // Only sound when checking MaskAny(...) == true: MaskAny(MaskFromLane(P)) == false
                                // requires P == false on ALL active lanes, not just tid == 0 (e.g. tid != 0 is true
                                // on lanes 1..63 so MaskAny is true and the fallthrough branch is never taken).
                                if (!want_true)
                                    return false;
                                ValueId mk = strip(ir.insts[c].args[0]);
                                if (mk && mk < ir.insts.size() && ir.insts[mk].op == Op::MaskFromLane) {
                                    c = ir.insts[mk].args[0];
                                    continue;
                                }
                                return false;
                            }
                            break;
                        }
                        c = strip(c);
                        if (!c || c >= ir.insts.size() || ir.insts[c].op != Op::ICmp)
                            return false;
                        const CmpPred pred = CmpPred(ir.insts[c].sub & 15u);
                        if (want_true ? pred != CmpPred::EQ : pred != CmpPred::NE)
                            return false;
                        auto is_zero = [&](ValueId v) {
                            uint32_t k = 1;
                            return ir.is_const32(strip(v), k) && k == 0;
                        };
                        auto is_tid = [&](ValueId v) {
                            v = strip(v);
                            if (!v || v >= ir.insts.size())
                                return false;
                            const IrInst& x = ir.insts[v];
                            auto is_lane = [&](ValueId lv) {
                                lv = strip(lv);
                                if (!lv || lv >= ir.insts.size())
                                    return false;
                                if (ir.insts[lv].op == Op::Entry && entry_kind(ir.insts[lv].imm) == EntryKind::LaneId)
                                    return true;
                                if (ir.insts[lv].op != Op::MbcntHi)
                                    return false;
                                ValueId lo = strip(ir.insts[lv].args[1]);
                                uint32_t acc = 1;
                                return lo && lo < ir.insts.size() && ir.insts[lo].op == Op::MbcntLo &&
                                       ir.is_const32(strip(ir.insts[lo].args[1]), acc) && acc == 0;
                            };
                            auto is_wave = [&](ValueId wv) {
                                wv = strip(wv);
                                if (!wv || wv >= ir.insts.size())
                                    return false;
                                const IrInst& w = ir.insts[wv];
                                uint32_t off = 0, wd = 0;
                                if (w.op == Op::IBfeU) {
                                    ValueId src = strip(w.args[0]);
                                    return src && src < ir.insts.size() && ir.insts[src].op == Op::Entry &&
                                           entry_kind(ir.insts[src].imm) == EntryKind::MeshStateReg &&
                                           ir.is_const32(strip(w.args[1]), off) &&
                                           ir.is_const32(strip(w.args[2]), wd) && off == 24 && wd >= 1 && wd <= 8;
                                }
                                if (w.op == Op::ILShr) {
                                    ValueId src = strip(w.args[0]);
                                    return src && src < ir.insts.size() && ir.insts[src].op == Op::Entry &&
                                           entry_kind(ir.insts[src].imm) == EntryKind::MeshStateReg &&
                                           ir.is_const32(strip(w.args[1]), off) && (off & 31u) == 24;
                                }
                                return false;
                            };
                            uint32_t sh = 0;
                            if (x.op == Op::ILshlAdd)
                                return is_wave(x.args[0]) && ir.is_const32(strip(x.args[1]), sh) && (sh & 31u) == 6 &&
                                       is_lane(x.args[2]);
                            if (x.op == Op::IAdd || x.op == Op::IOr)
                                for (int k = 0; k < 2; k++) {
                                    ValueId yv = strip(x.args[k]);
                                    if (yv && yv < ir.insts.size() && ir.insts[yv].op == Op::IShl &&
                                        is_wave(ir.insts[yv].args[0]) &&
                                        ir.is_const32(strip(ir.insts[yv].args[1]), sh) && (sh & 31u) == 6 &&
                                        is_lane(x.args[1 - k]))
                                        return true;
                                }
                            return false;
                        };
                        return (is_zero(ir.insts[c].args[0]) && is_tid(ir.insts[c].args[1])) ||
                               (is_zero(ir.insts[c].args[1]) && is_tid(ir.insts[c].args[0]));
                    };
                    bool t0_must_send = dom.dominates(sm.block, b);
                    if (!t0_must_send && sm.block < nb && ir.blocks[sm.block].preds.size() == 1) {
                        const BlockId p = ir.blocks[sm.block].preds[0];
                        if (p < nb && !ir.blocks[p].dead && ir.blocks[p].group_uniform && dom.dominates(p, b) &&
                            !reaches_ret_without(p) && ir.blocks[p].term &&
                            ir.insts[ir.blocks[p].term].op == Op::CondBranch) {
                            const IrInst& br = ir.insts[ir.blocks[p].term];
                            const BlockId tk = cbranch_taken(br.imm), fl = cbranch_fall(br.imm);
                            if (tk == sm.block && is_tid0_pred(br.args[0], true))
                                t0_must_send = true;
                            else if (fl == sm.block && is_tid0_pred(br.args[0], false))
                                t0_must_send = true;
                        }
                    }
                    // Verify m0 is WG-uniform and evaluable at a target site `(tb, tpos)` as a bounded pure WG-uniform
                    // DAG whose leaves dominate `(tb, tpos)` (constants or earlier instructions in dominating blocks).
                    auto try_eval_at = [&](BlockId tb, size_t tpos, std::vector<ValueId>& reemit) -> bool {
                        reemit.clear();
                        int budget = 32;
                        auto before_in_tb = [&](ValueId v) -> bool {
                            const auto& body = ir.blocks[tb].body;
                            for (size_t k = 0; k < tpos && k < body.size(); k++)
                                if (body[k] == v)
                                    return true;
                            for (ValueId ph : ir.blocks[tb].phis)
                                if (ph == v)
                                    return true;
                            return false;
                        };
                        std::function<bool(ValueId, int)> walk = [&](ValueId v, int depth) -> bool {
                            if (!v || v >= ir.insts.size() || depth > 12 || budget <= 0)
                                return false;
                            const IrInst& x = ir.insts[v];
                            if (x.scope < Scope::Workgroup)
                                return false;
                            if (x.op == Op::Const32 || x.op == Op::ConstBool || x.op == Op::Entry)
                                return true;
                            if (x.block == tb ? before_in_tb(v) : dom.dominates(x.block, tb))
                                return true;
                            if (std::find(reemit.begin(), reemit.end(), v) != reemit.end())
                                return true;
                            budget--;
                            reemit.push_back(v);
                            switch (x.op) {
                            case Op::Copy:
                            case Op::LNot:
                                return walk(x.args[0], depth + 1);
                            case Op::IOr:
                            case Op::IAnd:
                            case Op::IXor:
                            case Op::IShl:
                            case Op::ILShr:
                            case Op::IAdd:
                            case Op::ISub:
                            case Op::LOr:
                            case Op::LAnd:
                                return walk(x.args[0], depth + 1) && walk(x.args[1], depth + 1);
                            case Op::ICmp: {
                                const CmpPred pr = CmpPred(x.sub & 0xfu);
                                return x.args[0] < ir.insts.size() && ir.insts[x.args[0]].ty == Ty::U32 &&
                                       x.args[1] < ir.insts.size() && ir.insts[x.args[1]].ty == Ty::U32 &&
                                       pr <= CmpPred::T && walk(x.args[0], depth + 1) && walk(x.args[1], depth + 1);
                            }
                            case Op::Select:
                                return (x.ty == Ty::U32 || x.ty == Ty::B1) && walk(x.args[0], depth + 1) &&
                                       walk(x.args[1], depth + 1) && walk(x.args[2], depth + 1);
                            default:
                                return false;
                            }
                        };
                        return walk(m0, 0);
                    };
                    std::vector<ValueId> reemit;
                    if (!mem_after && t0_must_send && try_eval_at(b, pos, reemit)) {
                        cand.uniform_alloc_val = m0;
                        cand.alloc_reemit = std::move(reemit);
                        // Hoist OpSetMeshOutputsEXT to the last real (non-dropped) GU non-loop barrier strictly
                        // dominating `b` where m0's pure DAG is already available: piggybacks on the existing
                        // coarsening boundary so vertex shading and direct Output writes stay in one 4x loop.
                        for (BlockId sb : ir.rpo) {
                            if (sb == b || sb >= nb || ir.blocks[sb].dead || !ir.blocks[sb].group_uniform ||
                                in_cycle[sb] || !dom.dominates(sb, b) || reaches_ret_without(sb))
                                continue;
                            const IrBlock& SB = ir.blocks[sb];
                            for (size_t spos = 0; spos < SB.body.size(); spos++) {
                                const ValueId sbid = SB.body[spos];
                                const IrInst& su = ir.insts[sbid];
                                if ((su.flags & IF_Dead) || su.op != Op::Barrier)
                                    continue;
                                if (std::find(facts.dropped_barriers.begin(), facts.dropped_barriers.end(), sbid) !=
                                    facts.dropped_barriers.end())
                                    continue;
                                std::vector<ValueId> sreemit;
                                if (try_eval_at(sb, spos, sreemit)) {
                                    cand.set_bar = sbid;
                                    set_blk = sb;
                                    set_pos = spos;
                                    cand.alloc_reemit = std::move(sreemit);
                                }
                            }
                        }
                        if (cand.set_bar != bid && !any_mem_or_sync_after)
                            cand.drop_alloc_bar = true;
                    }
                }
                if (b_dom || (cand.uniform_alloc_val != 0 && cand.set_bar != bid && dom_all_exp(set_blk, set_pos))) {
                    plan.active = true;
                    plan.alloc_bar = cand.alloc_bar;
                    plan.set_bar = cand.set_bar;
                    plan.uniform_alloc_val = cand.uniform_alloc_val;
                    plan.drop_alloc_bar = cand.drop_alloc_bar;
                    plan.alloc_reemit = std::move(cand.alloc_reemit);
                    return plan;
                }
            }
        }
    }
    return plan;
}

struct MeshShell final : RootShell {
    MeshFacts facts;
    bool has_mem_writes = false;
    uint32_t wg_size = 128;                    // host LocalSize.x: 32, 64, or 128
    uint32_t v_index = 0, v_wg = 0, v_nwg = 0; // LocalInvocationIndex, WorkgroupId, NumWorkgroups
    uint32_t v_split_inst = 0, v_split_group = 0; // Input::mesh_split == 1: the draw (instance) and its group
    uint32_t v_thread = 0;                     // console thread index t = it * wg_size + lid (Private, when packed)
    uint32_t v_alloc = 0;                      // the group's m0 (Workgroup)
    uint32_t v_prim = 0;                       // the invocation's primitive word (Private)
    std::array<uint32_t, 64> v_out{};          // per export target: the invocation's vec4 copy (Private)
    std::array<uint32_t, 64> out_ty{};         // its component type
    SlotMap pm;
    bool pm_ok = false;
    std::string pm_why;

    // Direct-to-Output state (opt-in Input::mesh_opt, wg_size == 128): OpSetMeshOutputsEXT runs at direct_out.alloc_bar
    // and vertex exports store straight to Output storage without Private v_out copies or a post-body barrier.
    DirectOutPlan direct_out;
    uint32_t v_nv = 0, v_np = 0;
    uint32_t d_pos_var = 0, d_n_clip = 0, d_n_cull = 0;
    struct DirectParamOut {
        uint32_t ov = 0, et = 0, evt = 0, comp = 0, count = 0;
    };
    std::array<std::vector<DirectParamOut>, 64> d_param_outs; // indexed by p * 2 + h

    // Channels of param `p` that reach any live output (0xf when generic or mesh_capture is on).
    // ignore_capture: the split record's own set (the same whether or not the test capture is also on).
    uint32_t param_live_words(const SpvEmitCtx& ctx, uint32_t p, bool ignore_capture = false) const {
        if (!pm_ok || p >= 32)
            return 0xfu;
        const IrModule& ir = ctx.ir;
        auto half_live = [&](const std::array<int16_t, 4>& c4) -> uint32_t {
            uint32_t m = 0;
            for (uint32_t k = 0; k < 4; k++) {
                const int16_t ei = c4[k];
                if (ei < 0 || ir.osg[ei].system_value != 0)
                    continue;
                if (!ctx.opts.prune_outputs || (ctx.opts.mesh_capture && !ignore_capture))
                    m |= 0xfu;
                else
                    m |= ctx.opts.live_outputs.location_mask(
                        uint32_t(location_of(ir.osg[ei].semantic, ir.osg[ei].index)));
            }
            return m;
        };
        if (!pm.packed[p])
            return half_live(pm.comp[p]);
        const uint32_t lo = half_live(pm.comp[p]);
        const uint32_t hi = half_live(pm.hi_comp[p]);
        return ((lo & 0x3u) ? 1u : 0u) | ((lo & 0xcu) ? 2u : 0u) | ((hi & 0x3u) ? 4u : 0u) | ((hi & 0xcu) ? 8u : 0u);
    }

    bool convergent(const SpvEmitCtx& ctx) const { return ctx.wave_mode != WaveMode::Independent; }

    uint32_t input(SpvEmitCtx& ctx, uint32_t& var, uint32_t ty, uint32_t builtin_id) {
        if (!var) {
            var = ctx.m.variable(ctx.m.t_ptr(spv::Input, ty), spv::Input);
            ctx.m.decorate(var, spv::DecBuiltIn, {builtin_id});
            ctx.interface.push_back(var);
        }
        return ctx.m.op(spv::OpLoad, ty, {var});
    }
    uint32_t local_index(SpvEmitCtx& ctx) { return input(ctx, v_index, ctx.t_u32, spv::BuiltInLocalInvocationIndex); }
    uint32_t thread(SpvEmitCtx& ctx) {
        return v_thread ? ctx.m.op(spv::OpLoad, ctx.t_u32, {v_thread}) : local_index(ctx);
    }
    uint32_t wave_of(SpvEmitCtx& ctx, uint32_t t) {
        return ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, t, ctx.c32(6));
    }
    // The group's number in the console's order: x fastest (the game's records count groups in x only).
    uint32_t group(SpvEmitCtx& ctx) {
        if (ctx.opts.mesh_split == 1) // phase 1: the draw's own group, from the workgroup map (emit_split_main)
            return ctx.m.op(spv::OpLoad, ctx.t_u32, {v_split_group});
        const uint32_t t3 = ctx.m.t_vec(ctx.t_u32, 3);
        const uint32_t wg = input(ctx, v_wg, t3, spv::BuiltInWorkgroupId);
        const uint32_t nwg = input(ctx, v_nwg, t3, 24 /* NumWorkgroups */);
        auto comp = [&](uint32_t v, uint32_t k) { return ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {v, k}); };
        auto add = [&](uint32_t a, uint32_t b) { return ctx.bin_op(spv::OpIAdd, ctx.t_u32, a, b); };
        auto mul = [&](uint32_t a, uint32_t b) { return ctx.bin_op(spv::OpIMul, ctx.t_u32, a, b); };
        return add(comp(wg, 0), mul(comp(nwg, 0), add(comp(wg, 1), mul(comp(nwg, 1), comp(wg, 2)))));
    }

    void if_then(SpvEmitCtx& ctx, uint32_t cond, const std::function<void()>& then) {
        const uint32_t yes = ctx.m.id(), merge = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
        ctx.m.op0(spv::OpBranchConditional, {cond, yes, merge});
        ctx.m.label(yes);
        ctx.cur_gen++;
        then();
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(merge);
        ctx.cur_gen++;
    }
    void barrier(SpvEmitCtx& ctx, bool guest = false) {
        uint32_t sem = spv::MemSemAcquireRelease | spv::MemSemWorkgroupMemory;
        if (guest)
            sem |= spv::MemSemUniformMemory | spv::MemSemImageMemory;
        if (ctx.vulkan_memory_model)
            sem |= spv::MemSemMakeAvailable | spv::MemSemMakeVisible;
        ctx.m.op0(spv::OpControlBarrier, {ctx.c32(spv::ScopeWorkgroup), ctx.c32(spv::ScopeWorkgroup), ctx.c32(sem)});
    }

    void declare_direct_outputs(SpvEmitCtx& ctx) {
        const IrModule& ir = ctx.ir;
        const uint32_t nv = ir.mesh_max_vertices;
        for (uint32_t p = 0; p < 32; p++) {
            const uint32_t tgt = kParam0 + p;
            if (!direct_out.has_tgt[tgt])
                continue;
            const uint32_t ct = elem_type(ctx, ir.osg[pm.elem[p]]);
            for (uint32_t h = 0; h < (pm.packed[p] ? 2u : 1u); h++) {
                const auto& c4 = h ? pm.hi_comp[p] : pm.comp[p];
                for (uint32_t k = 0; k < 4; k++) {
                    const int16_t ei = c4[k];
                    bool first = ei >= 0 && ir.osg[ei].system_value == 0;
                    for (uint32_t j = 0; j < k; j++)
                        first &= c4[j] != ei;
                    if (!first)
                        continue;
                    const SigElement& e = ir.osg[ei];
                    const uint32_t loc = uint32_t(location_of(e.semantic, e.index));
                    const uint32_t live = ctx.opts.prune_outputs ? ctx.opts.live_outputs.location_mask(loc) : 0xfu;
                    if (!live)
                        continue;
                    const uint32_t et = pm.packed[p] ? ctx.t_f32 : ei == pm.elem[p] ? ct : elem_type(ctx, e);
                    const InterfaceRuns runs = interface_runs(live);
                    for (uint8_t r = 0; r < runs.n; r++) {
                        const InterfaceRun& run = runs.runs[r];
                        const uint32_t evt = run.count == 1 ? et : ctx.m.t_vec(et, run.count);
                        const uint32_t ov = output(ctx, ctx.m.t_array(evt, nv));
                        ctx.m.decorate(ov, spv::DecLocation, {loc});
                        if (run.comp > 0)
                            ctx.m.decorate(ov, spv::DecComponent, {run.comp});
                        d_param_outs[2 * p + h].push_back({ov, et, evt, run.comp, run.count});
                    }
                    ctx.desc.outputs.push_back(sig_element(e, loc));
                }
            }
        }
        if (direct_out.has_tgt[kPos0]) {
            const bool pos_d = direct_out.has_tgt[13] || direct_out.has_tgt[14] || direct_out.has_tgt[15];
            d_n_clip = pos_d ? distances(ir, 2) : 0;
            d_n_cull = pos_d ? distances(ir, 3) : 0;
            const uint32_t v4 = ctx.m.t_vec(ctx.t_f32, 4), st = ctx.m.id();
            std::vector<uint32_t> mem = {st, v4};
            if (d_n_clip)
                mem.push_back(ctx.m.t_array(ctx.t_f32, d_n_clip));
            if (d_n_cull)
                mem.push_back(ctx.m.t_array(ctx.t_f32, d_n_cull));
            spv::Module::put(ctx.m.globals, spv::OpTypeStruct, mem.data(), mem.size());
            ctx.m.decorate(st, spv::DecBlock);
            ctx.m.member_decorate(st, 0, spv::DecBuiltIn, {spv::BuiltInPosition});
            ctx.m.member_decorate(st, 0, kDecInvariant);
            if (d_n_clip)
                ctx.m.member_decorate(st, 1, spv::DecBuiltIn, {spv::BuiltInClipDistance});
            if (d_n_cull)
                ctx.m.member_decorate(st, d_n_clip ? 2 : 1, spv::DecBuiltIn, {spv::BuiltInCullDistance});
            d_pos_var = output(ctx, ctx.m.t_array(st, nv));
            ctx.desc.clip_distances = uint8_t(d_n_clip);
            ctx.desc.cull_distances = uint8_t(d_n_cull);
            for (const SigElement& e : ir.osg)
                if (e.system_value == 1 || (pos_d && (e.system_value == 2 || e.system_value == 3)))
                    ctx.desc.outputs.push_back(sig_element(e, ~0u));
            if (pos_d)
                ctx.desc.features |= feat_clip_distance;
        }
    }

    void declare_vars(SpvEmitCtx& ctx) override {
        const IrModule& ir = ctx.ir;
        facts = mesh_facts(ir, ctx.opts);
        has_mem_writes = has_shared_or_mem_writes(*ctx.program);
        wg_size = 128;
        const uint32_t pref = ctx.opts.mesh_preferred_workgroup ? ctx.opts.mesh_preferred_workgroup : 128u;
        if (ctx.opts.mesh_split != 1 && pref < 128u && !has_mem_writes && facts.sendmsg_in_first_32) {
            if (ctx.wave_mode == WaveMode::Independent)
                wg_size = pref <= 32u ? 32u : 64u;
            else if (ctx.wave_mode == WaveMode::WorkgroupLockstep)
                wg_size = (pref <= 32u && !has_cross_half_xchg(ir, facts.decision)) ? 32u : 64u;
        }
        ctx.mesh_workgroup_size = wg_size;
        pm_ok = slot_map(ir, SlotSide::vertex_outputs, pm, pm_why);
        declare_params(ctx, needs_safe_address(*ctx.program));
        if (!ctx.opts.mesh_capture && !ctx.opts.mesh_split && wg_size == 128)
            direct_out = plan_direct_out(ir, facts, pm, pm_ok);
        if (ctx.opts.mesh_split == 1) {
            v_split_inst = ctx.add_private_var(ctx.t_u32);
            v_split_group = ctx.add_private_var(ctx.t_u32);
        }
        if (wg_size < 128)
            v_thread = ctx.add_private_var(ctx.t_u32);
        if (!direct_out.active || !direct_out.uniform_alloc_val)
            v_alloc = ctx.add_workgroup_var(ctx.t_u32);
        ctx.v_lane = ctx.add_private_var(ctx.t_u32);
        if (ctx.wave_mode == WaveMode::WorkgroupLockstep) {
            ctx.v_wave_half = ctx.add_private_var(ctx.t_u32);
            if (wg_size > 64)
                ctx.v_wave_idx = ctx.add_private_var(ctx.t_u32);
        }
        if (ir.uses_lds)
            ctx.ensure_lds();
        if (direct_out.active) {
            v_nv = ctx.add_private_var(ctx.t_u32);
            v_np = ctx.add_private_var(ctx.t_u32);
            declare_direct_outputs(ctx);
        }
    }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        if (ins.op == Op::MaskEntry) { // every lane of the group is launched
            ctx.block_val[id] = !convergent(ctx) ? ctx.cbool(true) : ctx.c64(~0ull);
            return true;
        }
        if (ctx.opts.mesh_split == 1 && entry_kind(ins.imm) == EntryKind::RootArg) {
            const uint32_t idx = entry_index(ins.imm);
            if (idx >= 12)
                return ctx.fail(Reason::unsupported_form, ins, "a root argument past the parameter block's dwords");
            const uint32_t inst = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_split_inst});
            ctx.block_val[id] = psb_load(ctx, inst_field(ctx, inst, 16u + 4u * idx));
            return true;
        }
        bool handled = false;
        if (!root_entry(ctx, id, ins, handled) || handled)
            return !ctx.failed;
        switch (entry_kind(ins.imm)) {
        case EntryKind::MeshStateReg: // s3: the wave's number in bits 27:24
            ctx.block_val[id] = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, wave_of(ctx, thread(ctx)), ctx.c32(24));
            return true;
        case EntryKind::MeshGroupId: // v5: 128 group in every lane of both waves (areas/graphics/q75-mesh-launch-v5.md:
                                     // read on this machine's RDNA2 under the console's launch registers, inferred
                                     // for the console's; every program reads it as a first lane >> 7)
            ctx.block_val[id] = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, group(ctx), ctx.c32(7));
            return true;
        case EntryKind::LaneId:
            ctx.block_val[id] = ctx.lane_id();
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the mesh stage has not");
        }
    }

    uint32_t copy(SpvEmitCtx& ctx, uint32_t tgt, uint32_t ty) {
        if (!v_out[tgt]) {
            const uint32_t vt = ctx.m.t_vec(ty, 4);
            v_out[tgt] = ctx.m.id();
            out_ty[tgt] = ty;
            spv::Module::put(ctx.m.globals, spv::OpVariable,
                             {ctx.m.t_ptr(spv::Private, vt), v_out[tgt], spv::Private,
                              ctx.m.intern(46 /* OpConstantNull */, {vt}, true)});
            ctx.interface.push_back(v_out[tgt]);
        }
        return v_out[tgt];
    }

    // An export to the invocation's copies: the primitive's word, pos0, a clip or cull register (pos1-3, as f32), a
    // parameter as its register's first element's class; every channel the export enables.
    bool put(SpvEmitCtx& ctx, const IrInst& ins, const uint32_t* vals) {
        const IrModule& ir = ctx.ir;
        const uint32_t tgt = exp_tgt(ins.imm), en = exp_en(ins.imm);
        if (tgt == 9)
            return true; // null: no data
        if (tgt == kPrim) {
            if (en != 1 || exp_compr(ins.imm))
                return ctx.fail(Reason::unsupported_form, ins, "a primitive export of other than one word");
            if (!v_prim) {
                v_prim = ctx.m.id();
                spv::Module::put(ctx.m.globals, spv::OpVariable,
                                 {ctx.m.t_ptr(spv::Private, ctx.t_u32), v_prim, spv::Private, ctx.c32(kCulled)});
                ctx.interface.push_back(v_prim);
            }
            ctx.m.op0(spv::OpStore, {v_prim, vals[0]});
            return true;
        }
        if (tgt < kPos0 || (tgt >= 16 && tgt < kParam0) || tgt >= 64)
            return ctx.fail(Reason::unsupported_form, ins, "mesh export to target " + std::to_string(tgt));
        if (!pm_ok)
            return ctx.fail(Reason::unsupported_form, ins, pm_why);
        uint32_t ty = ctx.t_f32;
        if (tgt > kPos0 && tgt < 16) {
            bool any = false, cull;
            uint32_t index;
            for (uint32_t k = 0; k < 4; k++)
                any |= clip_cull_slot(ir, tgt - kPos0, k, cull, index);
            if (!any)
                return ctx.fail(Reason::unsupported_form, ins,
                                "pos" + std::to_string(tgt - kPos0) +
                                    " without a clip or cull distance register in OSG1");
        } else if (tgt >= kParam0) {
            // a param no OSG1 element names (the compiler's dummy, or a distance register) is read by no pixel program
            const auto& c4 = pm.comp[tgt - kParam0];
            bool any = false;
            for (int16_t e : c4)
                any |= e >= 0 && ir.osg[e].system_value == 0;
            if (!any)
                return true;
            ty = elem_type(ctx, ir.osg[pm.elem[tgt - kParam0]]);
        }
        if (direct_out.active) {
            const uint32_t t = thread(ctx);
            const uint32_t nv = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_nv});
            if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, t, nv), [&] {
                if (tgt == kPos0) {
                    const uint32_t v4 = ctx.m.t_vec(ctx.t_f32, 4);
                    if (en == 0xf) {
                        const uint32_t fv =
                            ctx.m.op(spv::OpCompositeConstruct, v4,
                                     {ctx.bitcast(ctx.t_f32, vals[0]), ctx.bitcast(ctx.t_f32, vals[1]),
                                      ctx.bitcast(ctx.t_f32, vals[2]), ctx.bitcast(ctx.t_f32, vals[3])});
                        ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, v4),
                                                          {d_pos_var, t, ctx.c32(0)}),
                                                 fv});
                    } else {
                        for (uint32_t k = 0; k < 4; k++)
                            if (en >> k & 1)
                                ctx.m.op0(spv::OpStore,
                                          {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ctx.t_f32),
                                                    {d_pos_var, t, ctx.c32(0), ctx.c32(k)}),
                                           ctx.bitcast(ctx.t_f32, vals[k])});
                    }
                } else if (tgt > kPos0 && tgt < 16) {
                    for (uint32_t k = 0; k < 4; k++) {
                        if (!(en >> k & 1))
                            continue;
                        bool cull = false;
                        uint32_t index = 0;
                        if (!clip_cull_slot(ir, tgt - kPos0, k, cull, index))
                            continue;
                        ctx.m.capability(cull ? spv::CapCullDistance : spv::CapClipDistance);
                        ctx.m.op0(spv::OpStore,
                                  {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ctx.t_f32),
                                            {d_pos_var, t, ctx.c32(cull && d_n_clip ? 2 : 1), ctx.c32(index)}),
                                   ctx.bitcast(ctx.t_f32, vals[k])});
                    }
                } else if (tgt >= kParam0) {
                    const uint32_t p = tgt - kParam0;
                    if (pm.packed[p]) {
                        uint32_t lo[4], hi[4];
                        widen_packed(ctx, vals, en, lo, hi);
                        for (uint32_t h = 0; h < 2; h++) {
                            const auto& outs = d_param_outs[2 * p + h];
                            if (outs.empty())
                                continue;
                            const uint32_t en_h = (en >> (2 * h)) & 3u;
                            if (!en_h)
                                continue;
                            const uint32_t cmask = ((en_h & 1u) ? 0x3u : 0u) | ((en_h & 2u) ? 0xcu : 0u);
                            const uint32_t* src = h ? hi : lo;
                            for (const DirectParamOut& o : outs) {
                                const uint32_t run_mask = ((1u << o.count) - 1u) << o.comp;
                                const uint32_t wm = cmask & run_mask;
                                if (!wm)
                                    continue;
                                if (o.count == 1) {
                                    ctx.m.op0(spv::OpStore,
                                              {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, o.et), {o.ov, t}),
                                               ctx.bitcast(o.et, src[o.comp])});
                                } else if (wm == run_mask) {
                                    uint32_t cs[4];
                                    for (uint32_t j = 0; j < o.count; j++)
                                        cs[j] = ctx.bitcast(o.et, src[o.comp + j]);
                                    const uint32_t fv = ctx.m.op(spv::OpCompositeConstruct, o.evt, cs, o.count);
                                    ctx.m.op0(
                                        spv::OpStore,
                                        {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, o.evt), {o.ov, t}), fv});
                                } else {
                                    for (uint32_t j = 0; j < o.count; j++)
                                        if ((wm >> (o.comp + j)) & 1u)
                                            ctx.m.op0(spv::OpStore,
                                                      {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, o.et),
                                                                {o.ov, t, ctx.c32(j)}),
                                                       ctx.bitcast(o.et, src[o.comp + j])});
                                }
                            }
                        }
                    } else {
                        for (const DirectParamOut& o : d_param_outs[2 * p]) {
                            const uint32_t run_mask = ((1u << o.count) - 1u) << o.comp;
                            const uint32_t wm = en & run_mask;
                            if (!wm)
                                continue;
                            if (o.count == 1) {
                                ctx.m.op0(spv::OpStore,
                                          {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, o.et), {o.ov, t}),
                                           o.et == ctx.t_u32 ? vals[o.comp] : ctx.bitcast(o.et, vals[o.comp])});
                            } else if (wm == run_mask) {
                                uint32_t cs[4];
                                for (uint32_t j = 0; j < o.count; j++)
                                    cs[j] = o.et == ctx.t_u32 ? vals[o.comp + j] : ctx.bitcast(o.et, vals[o.comp + j]);
                                const uint32_t v = ctx.m.op(spv::OpCompositeConstruct, o.evt, cs, o.count);
                                ctx.m.op0(
                                    spv::OpStore,
                                    {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, o.evt), {o.ov, t}), v});
                            } else {
                                for (uint32_t j = 0; j < o.count; j++)
                                    if ((wm >> (o.comp + j)) & 1u)
                                        ctx.m.op0(spv::OpStore,
                                                  {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, o.et),
                                                            {o.ov, t, ctx.c32(j)}),
                                                   o.et == ctx.t_u32 ? vals[o.comp + j]
                                                                     : ctx.bitcast(o.et, vals[o.comp + j])});
                            }
                        }
                    }
                }
            });
            return true;
        }
        const uint32_t keep = (tgt >= kParam0 && tgt < 64) ? (en & param_live_words(ctx, tgt - kParam0)) : en;
        if (!keep)
            return true;
        const uint32_t var = copy(ctx, tgt, ty);
        for (uint32_t k = 0; k < 4; k++)
            if (keep >> k & 1)
                ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, ty), {var, ctx.c32(k)}),
                                         ty == ctx.t_u32 ? vals[k] : ctx.bitcast(ty, vals[k])});
        return true;
    }

    bool emit_export(SpvEmitCtx& ctx, const IrInst& ins) override {
        const uint32_t tgt = exp_tgt(ins.imm), en = exp_en(ins.imm);
        if (tgt == 9)
            return true; // null: no data (skip exec_guard + channel unpack)
        if (tgt != kPrim && en == 0) {
            if (tgt == kPos0 && !direct_out.active)
                copy(ctx, kPos0, ctx.t_f32); // preserve BuiltInPosition declaration if pos0 only ever has en == 0
            return true;
        }
        if (tgt >= kParam0 && tgt < 64 && pm_ok) {
            if (!(en & param_live_words(ctx, tgt - kParam0)))
                return true; // dead param (dummy, clip/cull duplicate, or pruned): skip exec_guard + channel unpack
        }
        return export_with(ctx, ins, [&](const uint32_t* vals) { return put(ctx, ins, vals); });
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        switch (ins.op) {
        case Op::Return:
            return true; // the outputs are written after the body
        case Op::Barrier:
            // When OpSetMeshOutputsEXT is hoisted to an earlier set_bar (set_bar != alloc_bar), alloc_bar may be
            // omitted ONLY when plan_direct_out proved zero memory/LDS/image/sync ops (including loads such as
            // LowMemLoad) are reachable after alloc_bar. Otherwise alloc_bar falls through to the retained guest
            // barrier path below so stores between set_bar and alloc_bar stay ordered before loads after alloc_bar.
            if (direct_out.active && id == direct_out.alloc_bar && direct_out.drop_alloc_bar)
                return true;
            if (direct_out.active && id == direct_out.set_bar) {
                const IrModule& ir = ctx.ir;
                uint32_t a0 = 0;
                if (direct_out.uniform_alloc_val) {
                    if (has_mem_writes && std::find(facts.dropped_barriers.begin(), facts.dropped_barriers.end(), id) ==
                                              facts.dropped_barriers.end())
                        barrier(ctx, /*guest=*/true); // preserve the real barrier before SetMeshOutputsEXT
                    std::unordered_map<ValueId, uint32_t> memo;
                    auto icmp_op = [](CmpPred pr, bool sig) -> uint16_t {
                        switch (pr) {
                        case CmpPred::EQ:
                            return spv::OpIEqual;
                        case CmpPred::NE:
                            return spv::OpINotEqual;
                        case CmpPred::LT:
                            return sig ? 177 /* OpSLessThan */ : spv::OpULessThan;
                        case CmpPred::LE:
                            return sig ? 179 /* OpSLessThanEqual */ : spv::OpULessThanEqual;
                        case CmpPred::GT:
                            return sig ? 173 /* OpSGreaterThan */ : spv::OpUGreaterThan;
                        case CmpPred::GE:
                            return sig ? 175 /* OpSGreaterThanEqual */ : spv::OpUGreaterThanEqual;
                        default:
                            return 0;
                        }
                    };
                    std::function<uint32_t(ValueId)> eval_alloc = [&](ValueId v) -> uint32_t {
                        if (auto it = memo.find(v); it != memo.end())
                            return it->second;
                        const IrInst& x = ir.insts[v];
                        if (x.op == Op::Const32)
                            return ctx.c32(uint32_t(x.imm));
                        if (x.op == Op::ConstBool)
                            return ctx.cbool(x.imm != 0);
                        const bool need_reemit =
                            std::find(direct_out.alloc_reemit.begin(), direct_out.alloc_reemit.end(), v) !=
                            direct_out.alloc_reemit.end();
                        if (!need_reemit)
                            return ctx.val(v);
                        uint32_t res = 0;
                        switch (x.op) {
                        case Op::Copy:
                            res = eval_alloc(x.args[0]);
                            break;
                        case Op::LNot:
                            res = ctx.un_op(spv::OpLogicalNot, ctx.t_bool, eval_alloc(x.args[0]));
                            break;
                        case Op::LOr:
                            res =
                                ctx.bin_op(spv::OpLogicalOr, ctx.t_bool, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::LAnd:
                            res =
                                ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::IOr:
                            res = ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::IAnd:
                            res =
                                ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::IXor:
                            res =
                                ctx.bin_op(spv::OpBitwiseXor, ctx.t_u32, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::IShl: {
                            const uint32_t sh =
                                ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, eval_alloc(x.args[1]), ctx.c32(31));
                            res = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, eval_alloc(x.args[0]), sh);
                            break;
                        }
                        case Op::ILShr: {
                            const uint32_t sh =
                                ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, eval_alloc(x.args[1]), ctx.c32(31));
                            res = ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, eval_alloc(x.args[0]), sh);
                            break;
                        }
                        case Op::IAdd:
                            res = ctx.bin_op(spv::OpIAdd, ctx.t_u32, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::ISub:
                            res = ctx.bin_op(spv::OpISub, ctx.t_u32, eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        case Op::ICmp: {
                            const CmpPred pr = CmpPred(x.sub & 0xfu);
                            if (pr == CmpPred::F || pr == CmpPred::T)
                                res = ctx.cbool(pr == CmpPred::T);
                            else
                                res = ctx.bin_op(icmp_op(pr, ((x.sub >> 4) & 1u) != 0), ctx.t_bool,
                                                 eval_alloc(x.args[0]), eval_alloc(x.args[1]));
                            break;
                        }
                        case Op::Select:
                            res = ctx.sel(x.ty == Ty::B1 ? ctx.t_bool : ctx.t_u32, eval_alloc(x.args[0]),
                                          eval_alloc(x.args[1]), eval_alloc(x.args[2]));
                            break;
                        default:
                            res = ctx.val(v);
                            break;
                        }
                        memo[v] = res;
                        return res;
                    };
                    a0 = eval_alloc(direct_out.uniform_alloc_val);
                } else {
                    const bool retained_guest =
                        has_mem_writes && std::find(facts.dropped_barriers.begin(), facts.dropped_barriers.end(), id) ==
                                              facts.dropped_barriers.end();
                    barrier(ctx, retained_guest);
                    a0 = ctx.wg_load_u32(v_alloc);
                }
                const uint32_t nv0 = ctx.glsl(
                    38 /* UMin */, ctx.t_u32,
                    {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, a0, ctx.c32(0xfff)), ctx.c32(ir.mesh_max_vertices)});
                const uint32_t np0 = ctx.glsl(
                    38, ctx.t_u32,
                    {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, a0, ctx.c32(12)), ctx.c32(0xfff)),
                     ctx.c32(ir.mesh_max_primitives)});
                ctx.m.op0(5295 /* OpSetMeshOutputsEXT */, {nv0, np0});
                ctx.m.op0(spv::OpStore, {v_nv, nv0});
                ctx.m.op0(spv::OpStore, {v_np, np0});
                return true;
            }
            if (has_mem_writes && std::find(facts.dropped_barriers.begin(), facts.dropped_barriers.end(), id) ==
                                      facts.dropped_barriers.end())
                barrier(ctx, /*guest=*/true);
            return true;
        case Op::SendMsg: // MSG_GS_ALLOC_REQ (the rule refuses any other): its m0, the group's
            if (direct_out.active && direct_out.uniform_alloc_val)
                return true; // m0 is group-uniform and passed directly to OpSetMeshOutputsEXT at alloc_bar
            ctx.m.op0(228 /* OpAtomicStore */,
                      {v_alloc, ctx.c32(spv::ScopeWorkgroup), ctx.c32(0), ctx.val(ins.args[0])});
            return true;
        default:
            return ctx.unimplemented(ins);
        }
    }

    // The group's shared memory starts at zero: every word, the 128 invocations taking one each in turn.
    void lds_zero(SpvEmitCtx& ctx, uint32_t t) {
        if (ctx.lds_zero_initialized())
            return;
        const uint32_t words = ctx.lds_word_count();
        const uint32_t pre = ctx.m.id(), hdr = ctx.m.id(), body = ctx.m.id(), cont = ctx.m.id(), mg = ctx.m.id();
        const uint32_t k = ctx.m.id(), next = ctx.m.id();
        ctx.m.op0(spv::OpBranch, {pre});
        ctx.m.label(pre);
        ctx.m.op0(spv::OpBranch, {hdr});
        ctx.m.label(hdr);
        spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, k, t, pre, next, cont});
        const uint32_t more = ctx.bin_op(spv::OpULessThan, ctx.t_bool, k, ctx.c32(words)); // before the merge
        ctx.m.op0(spv::OpLoopMerge, {mg, cont, 0});
        ctx.m.op0(spv::OpBranchConditional, {more, body, mg});
        ctx.m.label(body);
        ctx.lds_store_u32(k, ctx.c32(0));
        ctx.m.op0(spv::OpBranch, {cont});
        ctx.m.label(cont);
        spv::Module::put(ctx.m.code, spv::OpIAdd, {ctx.t_u32, next, k, ctx.c32(128)});
        ctx.m.op0(spv::OpBranch, {hdr});
        ctx.m.label(mg);
    }

    uint32_t typed_copy(SpvEmitCtx& ctx, uint32_t tgt) {
        return ctx.m.op(spv::OpLoad, ctx.m.t_vec(out_ty[tgt], 4), {v_out[tgt]});
    }

    // The test capture (mesh_whole.py): the group's m0 (thread 0), then each thread's primitive word, position and
    // parameters, from the copies.
    void capture(SpvEmitCtx& ctx, uint32_t t, uint32_t grp, uint32_t a) {
        const uint32_t lo = ctx.m.id(), hi = ctx.m.id();
        spv::Module::put(ctx.m.globals, spv::OpSpecConstant, {ctx.t_u32, lo, 0});
        spv::Module::put(ctx.m.globals, spv::OpSpecConstant, {ctx.t_u32, hi, 0});
        ctx.m.decorate(lo, spv::DecSpecId, {1000});
        ctx.m.decorate(hi, spv::DecSpecId, {1001});
        const uint32_t u64 = ctx.t_u64, psb = ctx.t_pu32_psb();
        const uint32_t base =
            ctx.bin_op(spv::OpBitwiseOr, u64, ctx.un_op(spv::OpUConvert, u64, lo),
                       ctx.bin_op(spv::OpShiftLeftLogical, u64, ctx.un_op(spv::OpUConvert, u64, hi), ctx.c32(32)));
        const uint32_t rec = ctx.bin_op(spv::OpIMul, ctx.t_u32, grp, ctx.c32(kCaptureGroupWords));
        const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        auto store = [&](uint32_t word, uint32_t v) {
            const uint32_t off = ctx.bin_op(spv::OpIMul, u64, ctx.un_op(spv::OpUConvert, u64, word), ctx.c64(4));
            const uint32_t ptr = ctx.un_op(spv::OpConvertUToPtr, psb, ctx.bin_op(spv::OpIAdd, u64, base, off));
            ctx.m.op0(spv::OpStore, {ptr, v, mem_mask, 4});
        };
        if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, t, ctx.c32(0)), [&] { store(rec, a); });
        const uint32_t at = ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.bin_op(spv::OpIAdd, ctx.t_u32, rec, ctx.c32(1)),
                                       ctx.bin_op(spv::OpIMul, ctx.t_u32, t, ctx.c32(kCaptureThreadWords)));
        store(at, v_prim ? ctx.m.op(spv::OpLoad, ctx.t_u32, {v_prim}) : ctx.c32(kCulled));
        auto slot = [&](uint32_t tgt, uint32_t word) {
            if (!v_out[tgt])
                return;
            const uint32_t v = typed_copy(ctx, tgt);
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t x = ctx.m.op(spv::OpCompositeExtract, out_ty[tgt], {v, k});
                store(ctx.bin_op(spv::OpIAdd, ctx.t_u32, at, ctx.c32(word + k)),
                      out_ty[tgt] == ctx.t_u32 ? x : ctx.bitcast(ctx.t_u32, x));
            }
        };
        slot(kPos0, 1);
        for (uint32_t p = 0; p < 32; p++)
            slot(kParam0 + p, 5 + 4 * p);
    }

    uint32_t output(SpvEmitCtx& ctx, uint32_t ty) {
        const uint32_t v = ctx.m.variable(ctx.m.t_ptr(spv::Output, ty), spv::Output);
        ctx.interface.push_back(v);
        return v;
    }

    // The vertex t: the position (with the clip and cull distances pos1-3 carried), each parameter register's elements
    // at their locations, every channel exported (exports.cpp).
    void vertex(SpvEmitCtx& ctx, uint32_t t) {
        const IrModule& ir = ctx.ir;
        const uint32_t nv = ir.mesh_max_vertices;
        for (uint32_t p = 0; p < 32; p++) {
            const uint32_t tgt = kParam0 + p;
            if (!v_out[tgt])
                continue;
            const uint32_t ct = out_ty[tgt], vt = ctx.m.t_vec(ct, 4);
            // a packed slot (shell_vertex.h widen_packed): each register's live components as floats
            uint32_t widened[2][4] = {};
            if (pm.packed[p]) {
                const uint32_t live_w = param_live_words(ctx, p);
                uint32_t w[4] = {}, lo[4] = {}, hi[4] = {};
                for (uint32_t k = 0; k < 4; k++) {
                    if (!((live_w >> k) & 1u))
                        continue;
                    const uint32_t x = ctx.m.op(
                        spv::OpLoad, ct,
                        {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, ct), {v_out[tgt], ctx.c32(k)})});
                    w[k] = ct == ctx.t_u32 ? x : ctx.bitcast(ctx.t_u32, x);
                }
                widen_packed(ctx, w, live_w, lo, hi);
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t* c = h ? hi : lo;
                    for (uint32_t j = 0; j < 4; j++)
                        widened[h][j] = ctx.bitcast(ctx.t_f32, c[j]);
                }
            }
            for (uint32_t h = 0; h < (pm.packed[p] ? 2u : 1u); h++) {
                const auto& c4 = h ? pm.hi_comp[p] : pm.comp[p];
                for (uint32_t k = 0; k < 4; k++) {
                    const int16_t ei = c4[k];
                    bool first = ei >= 0 && ir.osg[ei].system_value == 0;
                    for (uint32_t j = 0; j < k; j++)
                        first &= c4[j] != ei;
                    if (!first)
                        continue;
                    const SigElement& e = ir.osg[ei];
                    const uint32_t loc = uint32_t(location_of(e.semantic, e.index));
                    // Input::prune_outputs: narrow declared Output variables to the exact contiguous component runs the
                    // linked pixel program loads (cuts SM120 mesh ISBE footprint below the 16 KiB occupancy cliff).
                    const uint32_t live = ctx.opts.prune_outputs ? ctx.opts.live_outputs.location_mask(loc) : 0xfu;
                    if (!live)
                        continue;
                    const uint32_t et = pm.packed[p] ? ctx.t_f32 : ei == pm.elem[p] ? ct : elem_type(ctx, e);
                    const InterfaceRuns runs = interface_runs(live);
                    for (uint8_t r = 0; r < runs.n; r++) {
                        const InterfaceRun& run = runs.runs[r];
                        const uint32_t evt = run.count == 1 ? et : ctx.m.t_vec(et, run.count);
                        const uint32_t ov = output(ctx, ctx.m.t_array(evt, nv));
                        ctx.m.decorate(ov, spv::DecLocation, {loc});
                        if (run.comp > 0)
                            ctx.m.decorate(ov, spv::DecComponent, {run.comp});
                        auto load_ch = [&](uint32_t c) -> uint32_t {
                            if (pm.packed[p])
                                return widened[h][c];
                            const uint32_t x = ctx.m.op(spv::OpLoad, ct,
                                                        {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, ct),
                                                                  {v_out[tgt], ctx.c32(c)})});
                            return et == ct ? x : ctx.bitcast(et, x);
                        };
                        uint32_t val = 0;
                        if (run.count == 1) {
                            val = load_ch(run.comp);
                        } else if (!pm.packed[p] && run.count == 4) {
                            val = ctx.m.op(spv::OpLoad, vt, {v_out[tgt]});
                            if (evt != vt)
                                val = ctx.bitcast(evt, val);
                        } else {
                            uint32_t cs[4];
                            for (uint32_t j = 0; j < run.count; j++)
                                cs[j] = load_ch(run.comp + j);
                            val = ctx.m.op(spv::OpCompositeConstruct, evt, cs, run.count);
                        }
                        ctx.m.op0(spv::OpStore,
                                  {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, evt), {ov, t}), val});
                    }
                    ctx.desc.outputs.push_back(sig_element(e, loc));
                }
            }
        }
        if (v_out[kPos0]) {
            const bool pos_d = v_out[13] || v_out[14] || v_out[15];
            const uint32_t n_clip = pos_d ? distances(ir, 2) : 0, n_cull = pos_d ? distances(ir, 3) : 0;
            const uint32_t v4 = ctx.m.t_vec(ctx.t_f32, 4), st = ctx.m.id();
            std::vector<uint32_t> mem = {st, v4};
            if (n_clip)
                mem.push_back(ctx.m.t_array(ctx.t_f32, n_clip));
            if (n_cull)
                mem.push_back(ctx.m.t_array(ctx.t_f32, n_cull));
            spv::Module::put(ctx.m.globals, spv::OpTypeStruct, mem.data(), mem.size());
            ctx.m.decorate(st, spv::DecBlock);
            ctx.m.member_decorate(st, 0, spv::DecBuiltIn, {spv::BuiltInPosition});
            ctx.m.member_decorate(st, 0, kDecInvariant);
            if (n_clip)
                ctx.m.member_decorate(st, 1, spv::DecBuiltIn, {spv::BuiltInClipDistance});
            if (n_cull)
                ctx.m.member_decorate(st, n_clip ? 2 : 1, spv::DecBuiltIn, {spv::BuiltInCullDistance});
            const uint32_t pv = output(ctx, ctx.m.t_array(st, nv));
            ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, v4), {pv, t, ctx.c32(0)}),
                                     ctx.m.op(spv::OpLoad, v4, {v_out[kPos0]})});
            for (uint32_t pos = 1; pos < 4; pos++)
                for (uint32_t k = 0; v_out[kPos0 + pos] && k < 4; k++) {
                    bool cull;
                    uint32_t index;
                    if (!clip_cull_slot(ir, pos, k, cull, index))
                        continue;
                    ctx.m.capability(cull ? spv::CapCullDistance : spv::CapClipDistance);
                    const uint32_t x = ctx.m.op(spv::OpLoad, ctx.t_f32,
                                                {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, ctx.t_f32),
                                                          {v_out[kPos0 + pos], ctx.c32(k)})});
                    ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ctx.t_f32),
                                                      {pv, t, ctx.c32(cull && n_clip ? 2 : 1), ctx.c32(index)}),
                                             x});
                }
            ctx.desc.clip_distances = uint8_t(n_clip);
            ctx.desc.cull_distances = uint8_t(n_cull);
            for (const SigElement& e : ir.osg)
                if (e.system_value == 1 || (pos_d && (e.system_value == 2 || e.system_value == 3)))
                    ctx.desc.outputs.push_back(sig_element(e, ~0u));
            if (pos_d)
                ctx.desc.features |= feat_clip_distance;
        }
    }

    // The primitive t: three indices of ten bits (bit 9 of each is the edge flag), culled when bit 31 is set or an
    // index is past the vertices (that vertex is not the console's either; Vulkan must not see it).
    void primitive(SpvEmitCtx& ctx, uint32_t t, uint32_t nv) {
        const uint32_t np = ctx.ir.mesh_max_primitives, uv3 = ctx.m.t_vec(ctx.t_u32, 3);
        const uint32_t vi = output(ctx, ctx.m.t_array(uv3, np));
        ctx.m.decorate(vi, spv::DecBuiltIn, {5296 /* PrimitiveTriangleIndicesEXT */});
        const uint32_t st = ctx.m.id();
        spv::Module::put(ctx.m.globals, spv::OpTypeStruct, {st, ctx.t_bool});
        ctx.m.decorate(st, spv::DecBlock);
        ctx.m.member_decorate(st, 0, spv::DecBuiltIn, {5299 /* CullPrimitiveEXT */});
        ctx.m.member_decorate(st, 0, 5271 /* PerPrimitiveEXT */);
        const uint32_t vc = output(ctx, ctx.m.t_array(st, np));
        const uint32_t p = v_prim ? ctx.m.op(spv::OpLoad, ctx.t_u32, {v_prim}) : ctx.c32(kCulled);
        uint32_t idx[3];
        uint32_t out = ctx.bin_op(spv::OpINotEqual, ctx.t_bool,
                                  ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, p, ctx.c32(31)), ctx.c32(0));
        for (uint32_t k = 0; k < 3; k++) {
            idx[k] = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, p, ctx.c32(10 * k)), ctx.c32(0x1ff));
            out = ctx.bin_op(spv::OpLogicalOr, ctx.t_bool, out,
                             ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, idx[k], nv));
        }
        const uint32_t z = ctx.c32(0);
        const uint32_t ind = ctx.sel(uv3, out, ctx.m.op(spv::OpCompositeConstruct, uv3, {z, z, z}),
                                     ctx.m.op(spv::OpCompositeConstruct, uv3, {idx[0], idx[1], idx[2]}));
        ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, uv3), {vi, t}), ind});
        // the cull bit as a constant on each side of a branch: llvmpipe's compiler fails on a stored computed boolean
        // ("Cannot emit physreg copy instruction", Mesa 26.3.1, LLVM 23.1.5)
        const uint32_t cull = ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ctx.t_bool), {vc, t, ctx.c32(0)});
        const uint32_t yes = ctx.m.id(), no = ctx.m.id(), merge = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
        ctx.m.op0(spv::OpBranchConditional, {out, yes, no});
        ctx.m.label(yes);
        ctx.m.op0(spv::OpStore, {cull, ctx.cbool(true)});
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(no);
        ctx.m.op0(spv::OpStore, {cull, ctx.cbool(false)});
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(merge);
    }

    // ---- Split geometry (Input::mesh_split; perf-frametime) -------------------------------------------------------
    // Phase 1 (1) runs the program's body as a batched compute shader, one workgroup a console group, and stores what
    // the mesh epilogue reads (the allocation word, each thread's primitive word, the live channels of its output
    // copies) to a record; the copy-mesh (2, 3) loads those into the same copies in place of the body and runs the
    // unchanged epilogue (OpSetMeshOutputsEXT, vertex(), primitive()), so its outputs are the original's bits.
    //
    // Records are compact (gate 28): a meshlet's record is exactly 1 + np + nv * S words (the allocation word, np
    // primitive words, then each of the S recorded channels for nv vertices), bump-allocated by phase 1 from the
    // stretch's pool, and the run's index table maps the group's flat number to its record's word offset. The draw's
    // InstanceRecord: +96 the draw's first flat group, +100 the groups the run emitted (indirect_batch_prep), +104 the
    // pool, +112 the run's index table. The pool: word 0 the bump counter, 1 its capacity in data words, 2-3 the host's
    // counters (+16 groups that did not fit, +20 the largest end offset, +24 words recorded), data from byte 64. A group
    // that did not fit (or past what the run emitted) has no record: the copy-mesh outputs nothing for it (2, tests
    // only) or runs the program's own body in its place (3, the runtime's: exact, and with no extra draw).
    uint32_t psb_addr_load(SpvEmitCtx& ctx, uint32_t addr) {
        const uint32_t ptr = ctx.m.op(spv::OpConvertUToPtr, ctx.t_pu32_psb(), {addr});
        const uint32_t mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        return ctx.m.op(spv::OpLoad, ctx.t_u32, {ptr, mask, 4});
    }
    uint32_t psb_load(SpvEmitCtx& ctx, uint32_t addr) { return psb_addr_load(ctx, addr); }
    void psb_store(SpvEmitCtx& ctx, uint32_t addr, uint32_t v) {
        const uint32_t ptr = ctx.m.op(spv::OpConvertUToPtr, ctx.t_pu32_psb(), {addr});
        const uint32_t mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        ctx.m.op0(spv::OpStore, {ptr, v, mask, 4});
    }
    static constexpr uint32_t kSplitNoRecord = 0xffffffffu;
    uint32_t psb_atomic(SpvEmitCtx& ctx, spv::Op op, uint32_t addr, uint32_t v) {
        const uint32_t ptr = ctx.m.op(spv::OpConvertUToPtr, ctx.t_pu32_psb(), {addr});
        return ctx.m.op(op, ctx.t_u32, {ptr, ctx.c32(spv::ScopeDevice), ctx.c32(0), v});
    }
    uint32_t addr_u64(SpvEmitCtx& ctx, uint32_t addr) { // the u64 at a 4-aligned address (two u32 loads)
        return u64_of(ctx, psb_load(ctx, addr), psb_load(ctx, ctx.bin_op(spv::OpIAdd, ctx.t_u64, addr, ctx.c64(4))));
    }
    uint32_t add64(SpvEmitCtx& ctx, uint32_t a, uint64_t k) { return ctx.bin_op(spv::OpIAdd, ctx.t_u64, a, ctx.c64(k)); }
    uint32_t u64_of(SpvEmitCtx& ctx, uint32_t lo, uint32_t hi) {
        return ctx.bin_op(spv::OpBitwiseOr, ctx.t_u64, ctx.un_op(spv::OpUConvert, ctx.t_u64, lo),
                          ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u64, ctx.un_op(spv::OpUConvert, ctx.t_u64, hi),
                                     ctx.c32(32)));
    }
    // Phase 1's parameter block (the batched-compute ABI): bytes 16, 24, 32 (the root argument dwords 0-5) hold the
    // instance table, the workgroup map and the records' base.
    uint32_t split_push_u64(SpvEmitCtx& ctx, uint32_t dword) {
        auto w = [&](uint32_t k) {
            return ctx.m.op(spv::OpLoad, ctx.t_u32,
                            {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::PushConstant, ctx.t_u32),
                                      {ctx.v_push, ctx.c32(2 /* the argument dwords */), ctx.c32(k)})});
        };
        return u64_of(ctx, w(dword), w(dword + 1));
    }
    uint32_t inst_field(SpvEmitCtx& ctx, uint32_t inst, uint32_t byte_off) {
        const uint32_t table = split_push_u64(ctx, 0);
        const uint32_t off = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u64, ctx.un_op(spv::OpUConvert, ctx.t_u64, inst),
                                        ctx.c32(7)); // 128-byte InstanceRecord
        return ctx.bin_op(spv::OpIAdd, ctx.t_u64, ctx.bin_op(spv::OpIAdd, ctx.t_u64, table, off), ctx.c64(byte_off));
    }
    // The recorded channels, in record order: pos0-3 whole, then each parameter register's live words.
    std::vector<std::pair<uint32_t, uint32_t>> split_slots(const SpvEmitCtx& ctx) const {
        std::vector<std::pair<uint32_t, uint32_t>> s;
        for (uint32_t tgt = kPos0; tgt < kPos0 + 4; tgt++)
            if (v_out[tgt])
                for (uint32_t k = 0; k < 4; k++)
                    s.push_back({tgt, k});
        for (uint32_t p = 0; p < 32; p++)
            if (v_out[kParam0 + p]) {
                const uint32_t m = param_live_words(ctx, p, true);
                for (uint32_t k = 0; k < 4; k++)
                    if ((m >> k) & 1u)
                        s.push_back({kParam0 + p, k});
            }
        return s;
    }
    uint32_t split_words(const SpvEmitCtx& ctx) const { return 1u + 128u + 128u * uint32_t(split_slots(ctx).size()); }
    uint32_t rec_word(SpvEmitCtx& ctx, uint32_t rec, uint32_t word) {
        return ctx.bin_op(spv::OpIAdd, ctx.t_u64, rec,
                          ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u64, ctx.un_op(spv::OpUConvert, ctx.t_u64, word),
                                     ctx.c32(2)));
    }
    uint32_t chan_ptr(SpvEmitCtx& ctx, uint32_t tgt, uint32_t k) {
        return ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, out_ty[tgt]), {v_out[tgt], ctx.c32(k)});
    }
    uint32_t clamp_counts(SpvEmitCtx& ctx, uint32_t a, bool prims) {
        const IrModule& ir = ctx.ir;
        const uint32_t f = prims ? ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, a, ctx.c32(12)) : a;
        return ctx.glsl(38 /* UMin */, ctx.t_u32,
                        {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, f, ctx.c32(0xfff)),
                         ctx.c32(prims ? ir.mesh_max_primitives : ir.mesh_max_vertices)});
    }

    // The copy-mesh's body place (2, 3). A group with a record restores thread t's copies (and thread 0's allocation
    // word) from it; a group without one outputs nothing (2) or runs the program's own body (3). Whether it has one is
    // the group's alone (workgroup-uniform), so a barrier in the body stays in uniform control flow.
    void split_restore(SpvEmitCtx& ctx, uint32_t t, uint32_t body_fn) {
        const uint32_t u64 = ctx.t_u64, u32 = ctx.t_u32;
        const uint32_t inst_rec = ctx.push_member(split_push_member, u64);
        const uint32_t base = psb_load(ctx, add64(ctx, inst_rec, 96));
        const uint32_t emitted = psb_load(ctx, add64(ctx, inst_rec, 100));
        const uint32_t flat = ctx.bin_op(spv::OpIAdd, u32, base, group(ctx));
        const uint32_t in_run = ctx.bin_op(spv::OpULessThan, ctx.t_bool, flat, emitted);
        // the index entry (read at 0 for a group past the run's emitted, whose entry was never written)
        const uint32_t index = addr_u64(ctx, add64(ctx, inst_rec, 112));
        const uint32_t at = ctx.sel(u32, in_run, flat, ctx.c32(0));
        const uint32_t off_raw = psb_load(ctx, rec_word(ctx, index, at));
        const uint32_t off = ctx.sel(u32, in_run, off_raw, ctx.c32(kSplitNoRecord));
        const uint32_t ok = ctx.bin_op(spv::OpINotEqual, ctx.t_bool, off, ctx.c32(kSplitNoRecord));
        const uint32_t l_rec = ctx.m.id(), l_none = ctx.m.id(), merge = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
        ctx.m.op0(spv::OpBranchConditional, {ok, l_rec, l_none});
        ctx.m.label(l_rec);
        ctx.cur_gen++;
        if (ctx.opts.mesh_split == 5) { // gate 67 (5B): the complement draw: a recorded group outputs nothing
            if (v_alloc)
                if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, t, ctx.c32(0)), [&] { ctx.wg_store_u32(v_alloc, ctx.c32(0)); });
        } else {
            const uint32_t pool = addr_u64(ctx, add64(ctx, inst_rec, 104));
            const uint32_t rec = add64(ctx, rec_word(ctx, pool, off), 64);
            const uint32_t a = psb_load(ctx, rec);
            if (v_alloc)
                if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, t, ctx.c32(0)), [&] { ctx.wg_store_u32(v_alloc, a); });
            const uint32_t nv = clamp_counts(ctx, a, false), np = clamp_counts(ctx, a, true);
            if (v_prim)
                if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, t, np), [&] {
                    ctx.m.op0(spv::OpStore,
                              {v_prim, psb_load(ctx, rec_word(ctx, rec, ctx.bin_op(spv::OpIAdd, u32, t, ctx.c32(1))))});
                });
            const auto slots = split_slots(ctx);
            if (!slots.empty())
                if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, t, nv), [&] {
                    const uint32_t first = ctx.bin_op(spv::OpIAdd, u32, ctx.bin_op(spv::OpIAdd, u32, np, ctx.c32(1)), t);
                    for (size_t si = 0; si < slots.size(); si++) {
                        const auto [tgt, k] = slots[si];
                        const uint32_t w_at = ctx.bin_op(spv::OpIAdd, u32, first,
                                                         ctx.bin_op(spv::OpIMul, u32, nv, ctx.c32(uint32_t(si))));
                        const uint32_t w = psb_load(ctx, rec_word(ctx, rec, w_at));
                        ctx.m.op0(spv::OpStore,
                                  {chan_ptr(ctx, tgt, k), out_ty[tgt] == ctx.t_u32 ? w : ctx.bitcast(out_ty[tgt], w)});
                    }
                });
        }
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(l_none);
        ctx.cur_gen++;
        if (ctx.opts.mesh_split == 3 || ctx.opts.mesh_split == 5)
            ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn}); // in place: the original mesh body
        else if (v_alloc)
            if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, t, ctx.c32(0)), [&] { ctx.wg_store_u32(v_alloc, ctx.c32(0)); });
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(merge);
        ctx.cur_gen++;
    }
    void body_or_restore(SpvEmitCtx& ctx, uint32_t body_fn, uint32_t t) {
        if (ctx.opts.mesh_split >= 2)
            split_restore(ctx, t, body_fn);
        else
            ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
    }

    // Phase 1's entry: a 128-invocation compute workgroup per console group of the batched run.
    void emit_split_main(SpvEmitCtx& ctx, uint32_t body_fn) {
        const IrModule& ir = ctx.ir;
        const uint32_t u64 = ctx.t_u64, t3 = ctx.m.t_vec(ctx.t_u32, 3);
        const uint32_t fn = open_main(ctx);
        const uint32_t lid = local_index(ctx);
        const bool need_lds_zero = ctx.v_lds && !ctx.lds_zero_initialized();
        if (ctx.v_lds)
            lds_zero(ctx, lid);
        if (v_alloc)
            if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, lid, ctx.c32(0)),
                    [&] { ctx.wg_store_u32(v_alloc, ctx.c32(0)); });
        const uint32_t flat = ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {input(ctx, v_wg, t3, spv::BuiltInWorkgroupId), 0});
        const uint32_t entry = ctx.bin_op(spv::OpIAdd, u64, split_push_u64(ctx, 2),
                                          ctx.bin_op(spv::OpShiftLeftLogical, u64, ctx.un_op(spv::OpUConvert, u64, flat),
                                                     ctx.c32(3)));
        const uint32_t inst = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, psb_load(ctx, entry), ctx.c32(0xffffu));
        ctx.m.op0(spv::OpStore, {v_split_inst, inst});
        // the draw's own group: the run's workgroup less the draw's first (indirect_batch_prep's exclusive prefix,
        // InstanceRecord byte 96), x fastest as the mesh launch numbers them
        ctx.m.op0(spv::OpStore, {v_split_group, ctx.bin_op(spv::OpISub, ctx.t_u32, flat, psb_load(ctx, inst_field(ctx, inst, 96)))});
        if (v_alloc || need_lds_zero)
            barrier(ctx);
        ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, lid, ctx.c32(63))});
        if (ctx.v_wave_half)
            ctx.m.op0(spv::OpStore, {ctx.v_wave_half,
                                     ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                                ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, lid, ctx.c32(5)), ctx.c32(1))});
        if (ctx.v_wave_idx)
            ctx.m.op0(spv::OpStore, {ctx.v_wave_idx, wave_of(ctx, lid)});
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        barrier(ctx);
        const uint32_t a = v_alloc ? ctx.wg_load_u32(v_alloc) : ctx.c32(0);
        const uint32_t nv = clamp_counts(ctx, a, false), np = clamp_counts(ctx, a, true);
        const uint32_t words = split_words(ctx);
        const auto slots = split_slots(ctx);
        if (!v_alloc) {
            IrInst none;
            ctx.fail(Reason::unsupported_form, none, "split geometry: a mesh program without an allocation word");
            return;
        }
        // Thread 0 allocates the meshlet's compact record once every thread has read the allocation word (v_alloc then
        // carries the record's offset to the group).
        const uint32_t size = ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.bin_op(spv::OpIAdd, ctx.t_u32, np, ctx.c32(1)),
                                         ctx.bin_op(spv::OpIMul, ctx.t_u32, nv, ctx.c32(uint32_t(slots.size()))));
        const uint32_t pool = addr_u64(ctx, inst_field(ctx, inst, 104));
        barrier(ctx);
        if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, lid, ctx.c32(0)), [&] {
            const uint32_t old = psb_atomic(ctx, spv::OpAtomicIAdd, pool, size);
            const uint32_t cap = psb_load(ctx, add64(ctx, pool, 4));
            const uint32_t room = ctx.bin_op(spv::OpISub, ctx.t_u32, cap, ctx.glsl(38 /* UMin */, ctx.t_u32, {old, cap}));
            const uint32_t fits = ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool,
                                             ctx.bin_op(spv::OpULessThanEqual, ctx.t_bool, old, cap),
                                             ctx.bin_op(spv::OpULessThanEqual, ctx.t_bool, size, room));
            const uint32_t off = ctx.sel(ctx.t_u32, fits, old, ctx.c32(kSplitNoRecord));
            const uint32_t ctrs = addr_u64(ctx, add64(ctx, pool, 8));
            if_then(ctx, fits, [&] {
                psb_atomic(ctx, spv::OpAtomicUMax, add64(ctx, ctrs, 20), ctx.bin_op(spv::OpIAdd, ctx.t_u32, old, size));
                psb_atomic(ctx, spv::OpAtomicIAdd, add64(ctx, ctrs, 24), size); // words recorded, all stretches
                psb_atomic(ctx, spv::OpAtomicIAdd, add64(ctx, ctrs, 28), nv); // vertices recorded (accounting)
                psb_atomic(ctx, spv::OpAtomicIAdd, add64(ctx, ctrs, 32), np); // primitives recorded
            });
            if_then(ctx, ctx.un_op(spv::OpLogicalNot, ctx.t_bool, fits), [&] {
                psb_atomic(ctx, spv::OpAtomicIAdd, add64(ctx, ctrs, 16), ctx.c32(1));
            });
            psb_store(ctx, rec_word(ctx, addr_u64(ctx, inst_field(ctx, inst, 112)), flat), off);
            ctx.wg_store_u32(v_alloc, off);
        });
        barrier(ctx);
        const uint32_t off = ctx.wg_load_u32(v_alloc);
        if_then(ctx, ctx.bin_op(spv::OpINotEqual, ctx.t_bool, off, ctx.c32(kSplitNoRecord)), [&] {
            const uint32_t rec = add64(ctx, rec_word(ctx, pool, off), 64);
            if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, lid, ctx.c32(0)), [&] { psb_store(ctx, rec, a); });
            if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, lid, np), [&] {
                psb_store(ctx, rec_word(ctx, rec, ctx.bin_op(spv::OpIAdd, ctx.t_u32, lid, ctx.c32(1))),
                          v_prim ? ctx.m.op(spv::OpLoad, ctx.t_u32, {v_prim}) : ctx.c32(kCulled));
            });
            if (!slots.empty())
                if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, lid, nv), [&] {
                    const uint32_t first =
                        ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.bin_op(spv::OpIAdd, ctx.t_u32, np, ctx.c32(1)), lid);
                    for (size_t si = 0; si < slots.size(); si++) {
                        const auto [tgt, k] = slots[si];
                        const uint32_t x = ctx.m.op(spv::OpLoad, out_ty[tgt], {chan_ptr(ctx, tgt, k)});
                        const uint32_t w_at = ctx.bin_op(spv::OpIAdd, ctx.t_u32, first,
                                                         ctx.bin_op(spv::OpIMul, ctx.t_u32, nv, ctx.c32(uint32_t(si))));
                        psb_store(ctx, rec_word(ctx, rec, w_at), out_ty[tgt] == ctx.t_u32 ? x : ctx.bitcast(ctx.t_u32, x));
                    }
                });
        });
        close_main(ctx, fn, 5 /* GLCompute */);
        if (convergent(ctx)) {
            ctx.m.extension("SPV_KHR_subgroup_uniform_control_flow");
            ctx.m.capability(spv::CapGroupNonUniform);
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeSubgroupUniformControlFlowKHR});
        }
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeLocalSize, 128u, 1, 1});
        Description& D = ctx.desc;
        describe_root(ctx, Stage::mesh);
        for (int k = 0; k < 3; k++)
            D.console_group[k] = ir.group[k];
        D.workgroup[0] = 128;
        D.workgroup[1] = D.workgroup[2] = 1;
        D.shared_bytes = (ctx.v_lds ? ctx.lds_word_count() * 4 : 0) + 4 + ctx.xchg_shared_bytes();
        if (convergent(ctx)) {
            D.full_subgroups = true;
            D.required_subgroup_size = ctx.wave_mode == WaveMode::WorkgroupLockstep ? 32u : uint32_t(ir.wave);
            D.extensions |= ext_subgroup_uniform_control_flow;
        }
        D.split_record_words = words;
        for (const auto& [tgt, k] : slots)
            D.split_slots.push_back(uint16_t(tgt << 2 | k));
    }

    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        if (!ir.mesh_max_vertices || !ir.mesh_max_primitives) {
            IrInst none;
            ctx.fail(Reason::unsupported_stage, none, "a mesh program without PSV0's output limits");
            return;
        }
        if (ctx.opts.mesh_split == 1) {
            emit_split_main(ctx, body_fn);
            return;
        }
        const uint32_t fn = open_main(ctx);
        const uint32_t lid = local_index(ctx);
        const uint32_t grp = ctx.opts.mesh_capture ? group(ctx) : 0;
        const bool need_lds_zero = ctx.v_lds && !ctx.lds_zero_initialized();
        if (ctx.v_lds)
            lds_zero(ctx, lid);
        if (v_alloc)
            if_then(ctx, ctx.bin_op(spv::OpIEqual, ctx.t_bool, lid, ctx.c32(0)),
                    [&] { ctx.wg_store_u32(v_alloc, ctx.c32(0)); });
        if (v_alloc || need_lds_zero)
            barrier(ctx);
        if (wg_size == 128) {
            ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, lid, ctx.c32(63))});
            if (ctx.v_wave_half)
                ctx.m.op0(spv::OpStore,
                          {ctx.v_wave_half,
                           ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                      ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, lid, ctx.c32(5)), ctx.c32(1))});
            if (ctx.v_wave_idx)
                ctx.m.op0(spv::OpStore, {ctx.v_wave_idx, wave_of(ctx, lid)});
            body_or_restore(ctx, body_fn, lid);
            if (direct_out.active) {
                const uint32_t nv = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_nv});
                const uint32_t np = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_np});
                if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, lid, np), [&] { primitive(ctx, lid, nv); });
            } else {
                barrier(ctx);
                const uint32_t a = ctx.wg_load_u32(v_alloc);
                const uint32_t nv = ctx.glsl(
                    38 /* UMin */, ctx.t_u32,
                    {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, a, ctx.c32(0xfff)), ctx.c32(ir.mesh_max_vertices)});
                const uint32_t np = ctx.glsl(
                    38, ctx.t_u32,
                    {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, a, ctx.c32(12)), ctx.c32(0xfff)),
                     ctx.c32(ir.mesh_max_primitives)});
                ctx.m.op0(5295 /* OpSetMeshOutputsEXT */, {nv, np});
                if (ctx.opts.mesh_capture)
                    capture(ctx, lid, grp, a);
                if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, lid, nv), [&] { vertex(ctx, lid); });
                if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, lid, np), [&] { primitive(ctx, lid, nv); });
            }
        } else {
            if (ctx.v_wave_half && wg_size == 64)
                ctx.m.op0(spv::OpStore,
                          {ctx.v_wave_half,
                           ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                      ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, lid, ctx.c32(5)), ctx.c32(1))});
            if (wg_size == 64)
                ctx.m.op0(spv::OpStore, {ctx.v_lane, lid}); // (it << 6 | lid) & 63 == lid
            const uint32_t iters = 128u / wg_size;
            const uint32_t wg_shift = wg_size == 32u ? 5u : 6u;
            const bool want_cap = ctx.opts.mesh_capture;
            const uint32_t pre = ctx.m.id(), hdr = ctx.m.id(), body = ctx.m.id(), cont = ctx.m.id(), mg = ctx.m.id();
            const uint32_t set_yes = ctx.m.id(), set_mg = ctx.m.id();
            const uint32_t it = ctx.m.id(), it_next = ctx.m.id();
            const uint32_t a_in = want_cap ? ctx.m.id() : 0, a_out = want_cap ? ctx.m.id() : 0;
            const uint32_t nv_in = ctx.m.id(), np_in = ctx.m.id(), iters_in = ctx.m.id();
            const uint32_t nv_out = ctx.m.id(), np_out = ctx.m.id(), iters_out = ctx.m.id();
            ctx.m.op0(spv::OpBranch, {pre});
            ctx.m.label(pre);
            ctx.m.op0(spv::OpBranch, {hdr});
            ctx.m.label(hdr);
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, it, ctx.c32(0), pre, it_next, cont});
            if (want_cap)
                spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, a_in, ctx.c32(0), pre, a_out, cont});
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, nv_in, ctx.c32(0), pre, nv_out, cont});
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, np_in, ctx.c32(0), pre, np_out, cont});
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, iters_in, ctx.c32(1), pre, iters_out, cont});
            ctx.m.op0(spv::OpLoopMerge, {mg, cont, 0});
            ctx.m.op0(spv::OpBranch, {body});
            ctx.m.label(body);
            // Subgroup-scope compiler memory fence at the top of the packed loop: prevents backend LICM from hoisting
            // read-only buffer/descriptor loads into the pre-loop prologue where they stay live across the entire body
            // (cuts 11-23 VGPRs on packed Independent mesh shaders with zero MEMBAR/BAR emitted on SM120).
            ctx.m.op0(225 /* OpMemoryBarrier */,
                      {ctx.c32(spv::ScopeSubgroup), ctx.c32(spv::MemSemAcquireRelease | spv::MemSemUniformMemory)});
            const uint32_t t = ctx.bin_op(spv::OpIAdd, ctx.t_u32,
                                          ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, it, ctx.c32(wg_shift)), lid);
            ctx.m.op0(spv::OpStore, {v_thread, t});
            if (wg_size != 64)
                ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, t, ctx.c32(63))});
            if (ctx.v_wave_half && wg_size == 32)
                ctx.m.op0(spv::OpStore, {ctx.v_wave_half, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, it, ctx.c32(1))});
            if (v_prim)
                ctx.m.op0(spv::OpStore, {v_prim, ctx.c32(kCulled)});
            for (uint32_t tgt = 0; tgt < 64; tgt++)
                if (v_out[tgt])
                    ctx.m.op0(spv::OpStore,
                              {v_out[tgt], ctx.m.intern(46 /* OpConstantNull */, {ctx.m.t_vec(out_ty[tgt], 4)}, true)});
            body_or_restore(ctx, body_fn, t);
            // The block that branches to set_mg (the phis below name it): the restore's branches end in a block of
            // their own, the body call stays in `body`.
            uint32_t body_end = body;
            if (ctx.opts.mesh_split >= 2) {
                body_end = ctx.m.id();
                ctx.m.op0(spv::OpBranch, {body_end});
                ctx.m.label(body_end);
            }
            const uint32_t is0 = ctx.bin_op(spv::OpIEqual, ctx.t_bool, it, ctx.c32(0));
            ctx.m.op0(spv::OpSelectionMerge, {set_mg, 0});
            ctx.m.op0(spv::OpBranchConditional, {is0, set_yes, set_mg});
            ctx.m.label(set_yes);
            barrier(ctx);
            const uint32_t a0 = ctx.wg_load_u32(v_alloc);
            const uint32_t nv0 =
                ctx.glsl(38 /* UMin */, ctx.t_u32,
                         {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, a0, ctx.c32(0xfff)), ctx.c32(ir.mesh_max_vertices)});
            const uint32_t np0 =
                ctx.glsl(38, ctx.t_u32,
                         {ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                     ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, a0, ctx.c32(12)), ctx.c32(0xfff)),
                          ctx.c32(ir.mesh_max_primitives)});
            ctx.m.op0(5295 /* OpSetMeshOutputsEXT */, {nv0, np0});
            // Dynamic loop bound (Stage 6B-2): !has_mem_writes and MSG_GS_ALLOC_REQ already ran in it == 0, so
            // threads >= max(nv0, np0) have no observable side effects or outputs. Skipping unused iterations avoids
            // up to 3x redundant body executions on culled or small (<32 / <64 / <96) meshlets.
            const uint32_t max_out = ctx.glsl(41 /* UMax */, ctx.t_u32, {nv0, np0});
            const uint32_t needed_iters = ctx.glsl(
                38 /* UMin */, ctx.t_u32,
                {ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32,
                            ctx.bin_op(spv::OpIAdd, ctx.t_u32, max_out, ctx.c32(wg_size - 1u)), ctx.c32(wg_shift)),
                 ctx.c32(iters)});
            ctx.m.op0(spv::OpBranch, {set_mg});
            ctx.m.label(set_mg);
            if (want_cap)
                spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, a_out, a0, set_yes, a_in, body_end});
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, nv_out, nv0, set_yes, nv_in, body_end});
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, np_out, np0, set_yes, np_in, body_end});
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, iters_out, needed_iters, set_yes, iters_in, body_end});
            if (want_cap)
                capture(ctx, t, grp, a_out);
            if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, t, nv_out), [&] { vertex(ctx, t); });
            if_then(ctx, ctx.bin_op(spv::OpULessThan, ctx.t_bool, t, np_out), [&] { primitive(ctx, t, nv_out); });
            ctx.m.op0(spv::OpBranch, {cont});
            ctx.m.label(cont);
            spv::Module::put(ctx.m.code, spv::OpIAdd, {ctx.t_u32, it_next, it, ctx.c32(1)});
            const uint32_t more = ctx.bin_op(spv::OpULessThan, ctx.t_bool, it_next, iters_out);
            ctx.m.op0(spv::OpBranchConditional, {more, hdr, mg});
            ctx.m.label(mg);
        }

        ctx.m.capability(5283 /* MeshShadingEXT */);
        ctx.m.extension("SPV_EXT_mesh_shader");
        close_main(ctx, fn, 5365 /* MeshEXT */);
        if (convergent(ctx)) {
            ctx.m.extension("SPV_KHR_subgroup_uniform_control_flow");
            ctx.m.capability(spv::CapGroupNonUniform);
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeSubgroupUniformControlFlowKHR});
        }
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeLocalSize, wg_size, 1, 1});
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, 26 /* OutputVertices */, ir.mesh_max_vertices});
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode,
                         {fn, 5270 /* OutputPrimitivesEXT */, ir.mesh_max_primitives});
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, 5298 /* OutputTrianglesEXT */});

        // The description: one console group one workgroup of `wg_size` invocations (the GPU-written group counts pass
        // unchanged), its outputs' limits, its local data share and the allocation's word.
        Description& D = ctx.desc;
        describe_root(ctx, Stage::mesh);
        D.mesh_topology = 2; // triangles, as PSV0 states
        D.mesh_max_vertices = ir.mesh_max_vertices;
        D.mesh_max_primitives = ir.mesh_max_primitives;
        for (int k = 0; k < 3; k++)
            D.console_group[k] = ir.group[k];
        D.workgroup[0] = wg_size;
        D.workgroup[1] = D.workgroup[2] = 1;
        D.shared_bytes = (ctx.v_lds ? ctx.lds_word_count() * 4 : 0) + 4 + ctx.xchg_shared_bytes();
        if (convergent(ctx)) {
            D.full_subgroups = true;
            D.required_subgroup_size = ctx.wave_mode == WaveMode::WorkgroupLockstep ? 32u : uint32_t(ir.wave);
            D.extensions |= ext_subgroup_uniform_control_flow;
        }
        D.extensions |= ext_mesh_shader;
        if (ctx.opts.mesh_split >= 2) {
            D.split_record_words = split_words(ctx);
            for (const auto& [tgt, k] : split_slots(ctx))
                D.split_slots.push_back(uint16_t(tgt << 2 | k));
        }
    }
};

} // namespace

std::unique_ptr<StageShell> make_mesh_shell() {
    return std::make_unique<MeshShell>();
}

void hoist_guarded_mesh_exports(IrModule& ir, const EmitOptions& opts) {
    if (opts.mesh_capture || opts.mesh_split || ir.stage != Stage::mesh || !ir.outlined.empty() || !has_shared_or_mem_writes(ir) ||
        ir.rpo.empty())
        return;

    const MeshFacts facts = mesh_facts(ir, opts);
    SlotMap pm;
    std::string pm_why;
    const bool pm_ok = slot_map(ir, SlotSide::vertex_outputs, pm, pm_why);
    const DirectOutPlan plan = plan_direct_out(ir, facts, pm, pm_ok);
    if (!plan.active || !plan.uniform_alloc_val || !plan.set_bar || plan.set_bar == plan.alloc_bar)
        return;

    const size_t nb = ir.blocks.size();
    const BlockId set_blk = ir.insts[plan.set_bar].block;
    if (set_blk >= nb || ir.blocks[set_blk].dead)
        return;
    const std::vector<uint8_t> in_cycle = compute_in_cycle(ir);
    IrDom dom;
    IrDom::build(ir, dom.d);

    auto strip_copy = [&](ValueId v) {
        for (int d = 0; d < 8 && v && v < ir.insts.size() && ir.insts[v].op == Op::Copy; d++)
            v = ir.insts[v].args[0];
        return v;
    };
    auto strip_copy_bitcast = [&](ValueId v) {
        for (int d = 0;
             d < 8 && v && v < ir.insts.size() && (ir.insts[v].op == Op::Copy || ir.insts[v].op == Op::Bitcast); d++)
            v = ir.insts[v].args[0];
        return v;
    };

    // Unwrap unsigned shift-compare predicates:
    //   `p_enter`: N >_u (X >> S)   <=>   `q`: (N << S) >_u X   is FALSE whenever !p_enter holds
    // Proof: if (X >> s) >= N for s = S & 31, then X >= N * 2^s >= ((N << s) mod 2^32), so (N << s) >_u X is false
    // for all 32-bit unsigned N, X, S without overflow assumptions.
    auto parse_u_gt = [&](ValueId v, ValueId& hi, ValueId& lo) -> bool {
        v = strip_copy(v);
        if (!v || v >= ir.insts.size() || ir.insts[v].op != Op::ICmp)
            return false;
        const IrInst& x = ir.insts[v];
        if ((x.sub >> 4) & 1u)
            return false; // signed compare
        const CmpPred pr = CmpPred(x.sub & 0xfu);
        if (pr == CmpPred::GT) {
            hi = strip_copy(x.args[0]);
            lo = strip_copy(x.args[1]);
            return true;
        }
        if (pr == CmpPred::LT) {
            hi = strip_copy(x.args[1]);
            lo = strip_copy(x.args[0]);
            return true;
        }
        return false;
    };

    std::function<bool(ValueId, ValueId, int)> implies_false_when_not = [&](ValueId p_enter, ValueId q,
                                                                            int depth) -> bool {
        if (depth > 8)
            return false;
        p_enter = strip_copy(p_enter);
        q = strip_copy(q);
        if (!p_enter || !q || p_enter >= ir.insts.size() || q >= ir.insts.size())
            return false;
        if (p_enter == q)
            return true;
        if (ir.insts[q].op == Op::LAnd)
            return implies_false_when_not(p_enter, ir.insts[q].args[0], depth + 1) ||
                   implies_false_when_not(p_enter, ir.insts[q].args[1], depth + 1);
        ValueId p_hi = 0, p_lo = 0, q_hi = 0, q_lo = 0;
        if (parse_u_gt(p_enter, p_hi, p_lo) && parse_u_gt(q, q_hi, q_lo)) {
            if (p_hi == q_hi && p_lo == q_lo)
                return true;
            if (p_lo < ir.insts.size() && q_hi < ir.insts.size() && ir.insts[p_lo].op == Op::ILShr &&
                ir.insts[q_hi].op == Op::IShl) {
                const ValueId x1 = strip_copy(ir.insts[p_lo].args[0]);
                const ValueId s1 = strip_copy(ir.insts[p_lo].args[1]);
                const ValueId n2 = strip_copy(ir.insts[q_hi].args[0]);
                const ValueId s2 = strip_copy(ir.insts[q_hi].args[1]);
                if (p_hi == n2 && x1 == q_lo && s1 == s2)
                    return true;
            }
        }
        return false;
    };

    bool any_hoisted = false;
    for (BlockId exp_blk : ir.rpo) {
        if (exp_blk >= nb || ir.blocks[exp_blk].dead || in_cycle[exp_blk] || ir.blocks[exp_blk].preds.size() != 1)
            continue;
        const BlockId guard_blk = ir.blocks[exp_blk].preds[0];
        if (guard_blk >= nb || ir.blocks[guard_blk].dead || in_cycle[guard_blk] || !ir.blocks[guard_blk].term ||
            ir.insts[ir.blocks[guard_blk].term].op != Op::CondBranch)
            continue;
        const IrInst& gbr = ir.insts[ir.blocks[guard_blk].term];
        const BlockId g_tk = cbranch_taken(gbr.imm), g_fl = cbranch_fall(gbr.imm);
        if (g_tk != exp_blk && g_fl != exp_blk)
            continue;
        const bool guard_want_true = (g_tk == exp_blk);
        const ValueId guard_cond = gbr.args[0];

        // Collect all live instructions in exp_blk: must contain only vertex Exports + pure ops.
        std::vector<ValueId> exps;
        std::array<bool, 64> exp_tgts{};
        bool blk_ok = true;
        ValueId shared_ex_pred = 0;
        for (ValueId id : ir.blocks[exp_blk].body) {
            const IrInst& u = ir.insts[id];
            if (u.flags & IF_Dead)
                continue;
            if (u.op == Op::Export) {
                const uint32_t tgt = exp_tgt(u.imm), en = exp_en(u.imm);
                if (tgt == 9)
                    continue;
                if (tgt == kPrim || tgt < kPos0 || tgt >= 64 || en == 0 || u.extra.empty() || !u.extra[0]) {
                    blk_ok = false;
                    break;
                }
                if (!shared_ex_pred)
                    shared_ex_pred = u.extra[0];
                else if (strip_copy(shared_ex_pred) != strip_copy(u.extra[0])) {
                    blk_ok = false;
                    break;
                }
                exp_tgts[tgt] = true;
                exps.push_back(id);
            } else if (u.op != Op::Bitcast && u.op != Op::Copy && u.op != Op::Const32 && u.op != Op::ConstBool) {
                blk_ok = false;
                break;
            }
        }
        if (!blk_ok || exps.empty() || !shared_ex_pred)
            continue;

        // Unwrap guard_blk's branch condition to positive form if possible; the effective condition under which
        // exp_blk's exports execute is `(guard_cond == guard_want_true) && shared_ex_pred`. Note that
        // `simplify_independent_exec_cfg` may already have folded `shared_ex_pred` to `ConstBool(true)` inside
        // `exp_blk`, in which case `(guard_cond == guard_want_true)` alone carries the export guard.
        const ValueId eff_pred = strip_copy(shared_ex_pred);
        bool eff_cb = false;
        const bool eff_is_true = ir.is_const_bool(eff_pred, eff_cb) && eff_cb;
        ValueId gc = strip_copy(guard_cond);
        bool gc_want = guard_want_true;
        for (int d = 0; d < 4 && gc && gc < ir.insts.size(); d++) {
            if (ir.insts[gc].op == Op::LNot) {
                gc = strip_copy(ir.insts[gc].args[0]);
                gc_want = !gc_want;
            } else if (ir.insts[gc].op == Op::MaskAny) {
                const ValueId mk = strip_copy(ir.insts[gc].args[0]);
                if (mk && mk < ir.insts.size() && ir.insts[mk].op == Op::MaskFromLane)
                    gc = strip_copy(ir.insts[mk].args[0]);
                else
                    break;
            } else {
                break;
            }
        }
        const bool need_gc_and = eff_is_true || !(gc_want && gc == eff_pred);

        // Identify the unique merge_blk whose Phis feed exp_blk's export operands.
        BlockId merge_blk = ~0u;
        bool single_merge = true;
        for (ValueId eid : exps) {
            const IrInst& ex = ir.insts[eid];
            const uint32_t en = exp_en(ex.imm);
            for (uint32_t k = 0; k < 4; k++) {
                if (!(en >> k & 1))
                    continue;
                const ValueId v = strip_copy_bitcast(ex.args[k]);
                if (v && v < ir.insts.size() && ir.insts[v].op == Op::Phi) {
                    if (merge_blk == ~0u)
                        merge_blk = ir.insts[v].block;
                    else if (merge_blk != ir.insts[v].block)
                        single_merge = false;
                }
            }
        }
        if (!single_merge || merge_blk >= nb || ir.blocks[merge_blk].dead || in_cycle[merge_blk])
            continue;

        // Find merge_blk's two live predecessors: skip_blk (directly branching to merge_blk) and shade_blk.
        std::vector<BlockId> live_preds;
        for (BlockId p : ir.blocks[merge_blk].preds)
            if (p < nb && !ir.blocks[p].dead)
                live_preds.push_back(p);
        if (live_preds.size() != 2)
            continue;
        BlockId skip_blk = ~0u, shade_blk = ~0u;
        for (int i = 0; i < 2; i++) {
            const BlockId cand_skip = live_preds[i], cand_shade = live_preds[1 - i];
            if (cand_skip != merge_blk && dom.dominates(cand_skip, merge_blk) && dom.dominates(cand_skip, cand_shade) &&
                ir.blocks[cand_skip].term && ir.insts[ir.blocks[cand_skip].term].op == Op::CondBranch &&
                ir.blocks[cand_shade].succs.size() == 1 && ir.blocks[cand_shade].succs[0] == merge_blk &&
                ir.blocks[cand_shade].term && ir.insts[ir.blocks[cand_shade].term].op == Op::Branch) {
                skip_blk = cand_skip;
                shade_blk = cand_shade;
                break;
            }
        }
        if (skip_blk == ~0u || shade_blk == ~0u || in_cycle[shade_blk])
            continue;
        if (set_blk != skip_blk && !dom.dominates(set_blk, skip_blk))
            continue; // OpSetMeshOutputsEXT must strictly precede shade_blk

        // Extract `p_enter` (the predicate that is FALSE on the skip_blk -> merge_blk edge).
        const IrInst& sbr = ir.insts[ir.blocks[skip_blk].term];
        const BlockId s_tk = cbranch_taken(sbr.imm), s_fl = cbranch_fall(sbr.imm);
        if (s_tk != merge_blk && s_fl != merge_blk)
            continue;
        bool enter_want_true = (s_fl == merge_blk);
        ValueId p_enter = strip_copy(sbr.args[0]);
        for (int d = 0; d < 4 && p_enter && p_enter < ir.insts.size(); d++) {
            if (ir.insts[p_enter].op == Op::LNot) {
                enter_want_true = !enter_want_true;
                p_enter = strip_copy(ir.insts[p_enter].args[0]);
            } else if (ir.insts[p_enter].op == Op::MaskAny) {
                const ValueId mk = strip_copy(ir.insts[p_enter].args[0]);
                if (mk && mk < ir.insts.size() && ir.insts[mk].op == Op::MaskFromLane)
                    p_enter = strip_copy(ir.insts[mk].args[0]);
                else
                    break;
            } else {
                break;
            }
        }
        const bool pred_implied =
            implies_false_when_not(p_enter, eff_pred, 0) || (gc_want && implies_false_when_not(p_enter, gc, 0));
        if (!enter_want_true || !pred_implied)
            continue;

        // Verify guard_blk post-dominates merge_blk and no other export to any target in exp_tgts lies between
        // merge_blk and Return (outside exp_blk).
        {
            std::vector<uint8_t> vis(nb, 0);
            std::vector<BlockId> q = {merge_blk};
            vis[merge_blk] = 1;
            bool ret_bypass = false, tgt_conflict = false;
            while (!q.empty() && !ret_bypass && !tgt_conflict) {
                const BlockId u = q.back();
                q.pop_back();
                if (u != exp_blk) {
                    for (ValueId id : ir.blocks[u].body) {
                        const IrInst& ins = ir.insts[id];
                        if (!(ins.flags & IF_Dead) && ins.op == Op::Export && exp_en(ins.imm) != 0) {
                            const uint32_t t = exp_tgt(ins.imm);
                            if (t < 64 && exp_tgts[t])
                                tgt_conflict = true;
                        }
                    }
                }
                if (u == guard_blk)
                    continue;
                if (ir.blocks[u].term && !(ir.insts[ir.blocks[u].term].flags & IF_Dead) &&
                    ir.insts[ir.blocks[u].term].op == Op::Return)
                    ret_bypass = true;
                for (BlockId v : ir.blocks[u].succs)
                    if (v < nb && !ir.blocks[v].dead && !vis[v]) {
                        vis[v] = 1;
                        q.push_back(v);
                    }
            }
            if (ret_bypass || tgt_conflict)
                continue;
            // Also ensure no conflicting vertex export in shade_blk itself.
            for (ValueId id : ir.blocks[shade_blk].body) {
                const IrInst& ins = ir.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::Export && exp_en(ins.imm) != 0) {
                    const uint32_t t = exp_tgt(ins.imm);
                    if (t < 64 && exp_tgts[t])
                        tgt_conflict = true;
                }
            }
            if (tgt_conflict)
                continue;
        }

        // Verify eff_pred (and gc if distinct) are evaluable as bounded pure DAGs whose leaves dominate shade_blk.
        std::vector<ValueId> pred_clone_order;
        {
            int budget = 48;
            std::unordered_set<ValueId> seen;
            std::function<bool(ValueId, int)> walk_pred = [&](ValueId v, int depth) -> bool {
                if (!v || v >= ir.insts.size() || depth > 12 || budget <= 0)
                    return false;
                const IrInst& x = ir.insts[v];
                if (x.op == Op::Const32 || x.op == Op::ConstBool || x.op == Op::MaskConst ||
                    dom.dominates(x.block, shade_blk))
                    return true;
                if (seen.count(v))
                    return true;
                seen.insert(v);
                budget--;
                bool ok = false;
                switch (x.op) {
                case Op::Copy:
                case Op::LNot:
                case Op::MaskAny:
                case Op::MaskFromLane:
                case Op::MaskNot:
                    ok = walk_pred(x.args[0], depth + 1);
                    break;
                case Op::IOr:
                case Op::IAnd:
                case Op::IXor:
                case Op::IShl:
                case Op::ILShr:
                case Op::IAdd:
                case Op::ISub:
                case Op::LOr:
                case Op::LAnd:
                case Op::LXor:
                case Op::ICmp:
                case Op::MaskAnd:
                case Op::MaskOr:
                case Op::MaskXor:
                case Op::MaskAndN2:
                    ok = walk_pred(x.args[0], depth + 1) && walk_pred(x.args[1], depth + 1);
                    break;
                case Op::Select:
                case Op::MaskSelect:
                    ok = walk_pred(x.args[0], depth + 1) && walk_pred(x.args[1], depth + 1) &&
                         walk_pred(x.args[2], depth + 1);
                    break;
                default:
                    ok = false;
                    break;
                }
                if (ok)
                    pred_clone_order.push_back(v);
                return ok;
            };
            if (!walk_pred(eff_pred, 0) || (need_gc_and && !walk_pred(gc, 0)))
                continue;
        }

        // Verify every export operand maps cleanly to shade_blk (via merge_blk Phi incoming value + Copy/Bitcast).
        auto phi_from_shade = [&](ValueId pid) -> ValueId {
            const IrInst& ph = ir.insts[pid];
            for (size_t k = 0; k + 1 < ph.extra.size(); k += 2)
                if (BlockId(ph.extra[k + 1]) == shade_blk)
                    return ph.extra[k];
            return 0;
        };
        std::function<bool(ValueId, int)> op_ok = [&](ValueId v, int depth) -> bool {
            if (!v || v >= ir.insts.size() || depth > 8)
                return false;
            const IrInst& x = ir.insts[v];
            if (x.op == Op::Const32 || x.op == Op::ConstBool || dom.dominates(x.block, shade_blk))
                return true;
            if (x.op == Op::Phi && x.block == merge_blk) {
                const ValueId in_v = phi_from_shade(v);
                return in_v && in_v < ir.insts.size() &&
                       (ir.insts[in_v].op == Op::Const32 || ir.insts[in_v].op == Op::ConstBool ||
                        dom.dominates(ir.insts[in_v].block, shade_blk));
            }
            if (x.op == Op::Copy || x.op == Op::Bitcast)
                return op_ok(x.args[0], depth + 1);
            return false;
        };
        bool all_ops_ok = true;
        for (ValueId eid : exps) {
            const IrInst& ex = ir.insts[eid];
            const uint32_t en = exp_en(ex.imm);
            for (uint32_t k = 0; k < 4; k++)
                if ((en >> k & 1) && !op_ok(ex.args[k], 0))
                    all_ops_ok = false;
        }
        if (!all_ops_ok)
            continue;

        // Commit rewrite: clone eff_pred DAG and mapped exports at the end of shade_blk, kill old exports in exp_blk.
        std::unordered_map<ValueId, ValueId> clone_map;
        auto remap_pred = [&](ValueId v) -> ValueId {
            auto it = clone_map.find(v);
            return it != clone_map.end() ? it->second : v;
        };
        for (ValueId v : pred_clone_order) {
            IrInst copy = ir.insts[v];
            for (uint32_t k = 0; k < 4; k++)
                if (copy.args[k])
                    copy.args[k] = remap_pred(copy.args[k]);
            clone_map[v] = ir.add(shade_blk, std::move(copy));
        }
        ValueId shade_guard = remap_pred(eff_pred);
        if (need_gc_and) {
            ValueId gc_val = remap_pred(gc);
            if (!gc_want) {
                IrInst neg{};
                neg.op = Op::LNot;
                neg.ty = Ty::B1;
                neg.scope = ir.insts[gc_val].scope;
                neg.args[0] = gc_val;
                gc_val = ir.add(shade_blk, std::move(neg));
            }
            if (eff_is_true) {
                shade_guard = gc_val;
            } else {
                IrInst comb{};
                comb.op = Op::LAnd;
                comb.ty = Ty::B1;
                comb.scope = std::min(ir.insts[shade_guard].scope, ir.insts[gc_val].scope);
                comb.args[0] = shade_guard;
                comb.args[1] = gc_val;
                shade_guard = ir.add(shade_blk, std::move(comb));
            }
        }

        std::unordered_map<ValueId, ValueId> val_map;
        std::function<ValueId(ValueId)> map_val = [&](ValueId v) -> ValueId {
            if (auto it = val_map.find(v); it != val_map.end())
                return it->second;
            const IrInst& x = ir.insts[v];
            if (x.op == Op::Const32 || x.op == Op::ConstBool || dom.dominates(x.block, shade_blk))
                return v;
            if (x.op == Op::Phi && x.block == merge_blk) {
                const ValueId r = phi_from_shade(v);
                val_map[v] = r;
                return r;
            }
            if (x.op == Op::Copy) {
                const ValueId r = map_val(x.args[0]);
                val_map[v] = r;
                return r;
            }
            if (x.op == Op::Bitcast) {
                const ValueId src = map_val(x.args[0]);
                IrInst bc = x;
                bc.args[0] = src;
                const ValueId r = ir.add(shade_blk, std::move(bc));
                val_map[v] = r;
                return r;
            }
            return v;
        };

        for (ValueId eid : exps) {
            IrInst ex = ir.insts[eid];
            const uint32_t en = exp_en(ex.imm);
            for (uint32_t k = 0; k < 4; k++)
                if (en >> k & 1)
                    ex.args[k] = map_val(ex.args[k]);
            ex.extra = {shade_guard};
            ir.add(shade_blk, std::move(ex));
            ir.insts[eid].flags |= IF_Dead;
        }
        any_hoisted = true;
    }

    if (!any_hoisted)
        return;

    // Backward DCE over side-effect-free ops & Phis so dead vertex-attribute Phis at merge_blk and dead pre-barrier
    // values feeding only those Phis are eliminated before spill planning and SPIR-V emission.
    auto is_dce_pure = [](Op op) {
        switch (op) {
        case Op::Phi:
        case Op::Copy:
        case Op::Bitcast:
        case Op::Select:
        case Op::LaneSelect:
        case Op::ICmp:
        case Op::LNot:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::IAdd:
        case Op::ISub:
        case Op::IAnd:
        case Op::IOr:
        case Op::IXor:
        case Op::IShl:
        case Op::ILShr:
        case Op::MaskFromLane:
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskNot:
        case Op::MaskAndN2:
        case Op::MaskAny:
        case Op::MaskSelect:
            return true;
        default:
            return false;
        }
    };
    const size_t ni = ir.insts.size();
    std::vector<uint32_t> uses(ni, 0);
    auto for_each_use = [&](const IrInst& u, auto&& fn) {
        for (uint32_t k = 0; k < 4; k++)
            if (u.args[k] && u.args[k] < ni)
                fn(u.args[k]);
        if (u.op == Op::Phi) {
            for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                if (u.extra[k] && u.extra[k] < ni)
                    fn(u.extra[k]);
        } else {
            for (ValueId v : u.extra)
                if (v && v < ni)
                    fn(v);
        }
    };
    for (const IrBlock& B : ir.blocks) {
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(ir.insts[id].flags & IF_Dead))
                for_each_use(ir.insts[id], [&](ValueId v) { uses[v]++; });
        for (ValueId id : B.body)
            if (!(ir.insts[id].flags & IF_Dead))
                for_each_use(ir.insts[id], [&](ValueId v) { uses[v]++; });
        if (B.term && !(ir.insts[B.term].flags & IF_Dead))
            for_each_use(ir.insts[B.term], [&](ValueId v) { uses[v]++; });
    }
    std::vector<ValueId> wl;
    for (const IrBlock& B : ir.blocks) {
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(ir.insts[id].flags & IF_Dead) && uses[id] == 0)
                wl.push_back(id);
        for (ValueId id : B.body)
            if (!(ir.insts[id].flags & IF_Dead) && uses[id] == 0 && is_dce_pure(ir.insts[id].op))
                wl.push_back(id);
    }
    while (!wl.empty()) {
        const ValueId id = wl.back();
        wl.pop_back();
        if (ir.insts[id].flags & IF_Dead)
            continue;
        ir.insts[id].flags |= IF_Dead;
        for_each_use(ir.insts[id], [&](ValueId v) {
            if (uses[v] > 0 && --uses[v] == 0 && !(ir.insts[v].flags & IF_Dead) && is_dce_pure(ir.insts[v].op))
                wl.push_back(v);
        });
    }
    for (IrBlock& B : ir.blocks) {
        if (B.dead)
            continue;
        std::erase_if(B.phis, [&](ValueId id) { return (ir.insts[id].flags & IF_Dead) != 0; });
    }
}

} // namespace xlat::ir
