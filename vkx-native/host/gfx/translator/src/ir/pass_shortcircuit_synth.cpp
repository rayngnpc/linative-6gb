// Region op filters, canonical integer comparisons, and compact IR synthesizer for pass_shortcircuit.
#include "pass_shortcircuit_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::shortcircuit_detail {

// -------------------------------------------------------------------------------------------------------------------
// 4. Cleanliness & Discovery Helpers
// -------------------------------------------------------------------------------------------------------------------
bool is_disallowed_in_region(Op op) {
    switch (op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::GlobalStore:
    case Op::BufAtomic:
    case Op::GlobalAtomic:
    case Op::GlobalLoad:
    case Op::LdsRead:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
    case Op::BvhIntersect:
    case Op::Barrier:
    case Op::SendMsg:
    case Op::VertexFetch:
    case Op::SetRegMode:
    case Op::Export:
    case Op::Call:
    case Op::MovRelRead:
    case Op::MovRelWrite:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::WorkgroupAny:
    case Op::MaskWqm:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskHi:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MbcntLo:
    case Op::MbcntHi:
    case Op::Return:
        return true;
    default:
        return false;
    }
}

bool is_candidate_load_op(Op op) {
    return op == Op::BufLoadFmt || op == Op::BufLoad;
}

// Canonicalize ICmp(sub, e0, e1) -> (canonical_sub, a, b, negated).
// Returns false if statically constant (in which case `const_out` holds the boolean constant).
bool canonicalize_icmp(uint8_t sub, ExprId e0, ExprId e1, const ExprArena& arena, uint8_t& out_sub, ExprId& out_a,
                       ExprId& out_b, bool& out_neg, bool& const_out) {
    const CmpPred pred = CmpPred(sub & 0xfu);
    const bool is_signed = (sub & 0x10u) != 0;
    out_neg = false;
    if (pred == CmpPred::F) {
        const_out = false;
        return false;
    }
    if (pred == CmpPred::T) {
        const_out = true;
        return false;
    }
    if (e0 == e1) {
        const_out = (pred == CmpPred::EQ || pred == CmpPred::LE || pred == CmpPred::GE);
        return false;
    }
    uint32_t c0 = 0, c1 = 0;
    if (arena.is_const(e0, c0) && arena.is_const(e1, c1)) {
        const int32_t s0 = int32_t(c0), s1 = int32_t(c1);
        switch (pred) {
        case CmpPred::LT:
            const_out = is_signed ? (s0 < s1) : (c0 < c1);
            return false;
        case CmpPred::EQ:
            const_out = (c0 == c1);
            return false;
        case CmpPred::LE:
            const_out = is_signed ? (s0 <= s1) : (c0 <= c1);
            return false;
        case CmpPred::GT:
            const_out = is_signed ? (s0 > s1) : (c0 > c1);
            return false;
        case CmpPred::NE:
            const_out = (c0 != c1);
            return false;
        case CmpPred::GE:
            const_out = is_signed ? (s0 >= s1) : (c0 >= c1);
            return false;
        default:
            const_out = false;
            return false;
        }
    }

    // Equality / inequality: symmetric, normalize to EQ(min, max).
    if (pred == CmpPred::EQ || pred == CmpPred::NE) {
        out_sub = uint8_t(CmpPred::EQ);
        out_a = std::min(e0, e1);
        out_b = std::max(e0, e1);
        out_neg = (pred == CmpPred::NE);
        return true;
    }

    // Signed negative checks: all 8 spellings of (x <s 0) / (x >=s 0) normalize to SLT(x, 0) +/- neg!
    if (is_signed) {
        const bool e0_z = (e0 == arena.c_zero), e1_z = (e1 == arena.c_zero);
        const bool e0_m1 = (e0 == arena.c_neg1), e1_m1 = (e1 == arena.c_neg1);
        if ((pred == CmpPred::LT && e1_z) || (pred == CmpPred::GT && e0_z) || (pred == CmpPred::LE && e1_m1) ||
            (pred == CmpPred::GE && e0_m1)) {
            out_sub = uint8_t(CmpPred::LT) | 0x10u;
            out_a = (e1_z || e1_m1) ? e0 : e1;
            out_b = arena.c_zero;
            out_neg = false;
            return true;
        }
        if ((pred == CmpPred::GE && e1_z) || (pred == CmpPred::LE && e0_z) || (pred == CmpPred::GT && e1_m1) ||
            (pred == CmpPred::LT && e0_m1)) {
            out_sub = uint8_t(CmpPred::LT) | 0x10u;
            out_a = (e1_z || e1_m1) ? e0 : e1;
            out_b = arena.c_zero;
            out_neg = true;
            return true;
        }
    }

    // General order normalization: LT(a, b) is the single canonical form!
    const uint8_t lt_sub = uint8_t(CmpPred::LT) | (is_signed ? 0x10u : 0u);
    switch (pred) {
    case CmpPred::LT:
        out_sub = lt_sub;
        out_a = e0;
        out_b = e1;
        out_neg = false;
        return true;
    case CmpPred::GE:
        out_sub = lt_sub;
        out_a = e0;
        out_b = e1;
        out_neg = true;
        return true;
    case CmpPred::GT:
        out_sub = lt_sub;
        out_a = e1;
        out_b = e0;
        out_neg = false;
        return true;
    case CmpPred::LE:
        out_sub = lt_sub;
        out_a = e1;
        out_b = e0;
        out_neg = true;
        return true;
    default:
        out_sub = sub;
        out_a = e0;
        out_b = e1;
        out_neg = false;
        return true;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 6. Compact IR Synthesis
// ---------------------------------------------------------------------------------------------------------------
struct Synth {
    RegionAnalyzer& A;
    IrModule& m;
    std::unordered_map<uint64_t, ValueId> ubo_cache; // (root, imm) -> UboLoad Tuple
    std::unordered_map<ExprId, ValueId> entry_expr_cache;
    std::unordered_map<uint32_t, ValueId> atom_val_cache;

    BlockId new_block() {
        const BlockId id = BlockId(m.blocks.size());
        IrBlock nb;
        nb.id = id;
        m.blocks.push_back(std::move(nb));
        return id;
    }

    ValueId add_op(BlockId blk, Op op, Ty ty, ValueId a0 = 0, ValueId a1 = 0, ValueId a2 = 0, uint8_t sub = 0,
                   uint64_t imm = 0) {
        IrInst ins;
        ins.op = op;
        ins.ty = ty;
        ins.sub = sub;
        ins.imm = imm;
        ins.args[0] = a0;
        ins.args[1] = a1;
        ins.args[2] = a2;
        return m.add(blk, std::move(ins));
    }

    void set_branch(BlockId blk, BlockId tgt) {
        if (m.blocks[blk].term)
            m.insts[m.blocks[blk].term].flags |= IF_Dead;
        add_op(blk, Op::Branch, Ty::Void, 0, 0, 0, 0, tgt);
        m.blocks[blk].succs = {tgt};
    }

    void set_cbranch(BlockId blk, ValueId cond, BlockId taken, BlockId fall, uint8_t hint = BH_Scalar) {
        if (m.blocks[blk].term)
            m.insts[m.blocks[blk].term].flags |= IF_Dead;
        const uint64_t imm = uint64_t(taken) | (uint64_t(fall) << 32);
        add_op(blk, Op::CondBranch, Ty::Void, cond, 0, 0, hint, imm);
        if (taken == fall)
            m.blocks[blk].succs = {taken};
        else
            m.blocks[blk].succs = {taken, fall};
    }

    ValueId synth_expr(ExprId id, BlockId blk, const std::unordered_map<uint32_t, ValueId>& load_tuples,
                       bool cache_in_entry = false) {
        if (cache_in_entry) {
            if (auto it = entry_expr_cache.find(id); it != entry_expr_cache.end())
                return it->second;
        }
        const Expr e = A.arena.exprs[id]; // copy (safe across m.add)
        ValueId res = 0;
        switch (e.kind) {
        case ExprKind::Leaf:
            res = e.val;
            break;
        case ExprKind::UboWord: {
            const uint64_t uk = (uint64_t(e.val) << 32) ^ (e.imm * 0x9e3779b97f4a7c15ull) ^ e.aux;
            ValueId ubo = 0;
            if (auto it = ubo_cache.find(uk); it != ubo_cache.end()) {
                ubo = it->second;
            } else {
                IrInst ins;
                ins.op = Op::UboLoad;
                ins.ty = Ty::Tuple;
                ins.sub = e.aux;
                ins.nresults = e.aux;
                ins.imm = e.imm;
                ins.args[0] = e.val;
                ubo = m.add(A.entry_b, std::move(ins));
                ubo_cache.emplace(uk, ubo);
            }
            res = add_op(A.entry_b, Op::Extract, Ty::U32, ubo, 0, 0, e.sub);
            break;
        }
        case ExprKind::LoadRes: {
            const ValueId tup = load_tuples.at(e.load_k);
            res = add_op(blk, Op::Extract, Ty::U32, tup, 0, 0, e.sub);
            if (e.aux)
                res = add_op(blk, Op::ReadFirstLane, Ty::U32, res, m.cmask(true));
            break;
        }
        case ExprKind::Poly: {
            if (e.terms.empty()) {
                res = m.c32(0u);
                break;
            }
            std::vector<ValueId> summands;
            for (const auto& [mono, coeff] : e.terms) {
                ValueId term = 0;
                if (mono.empty()) {
                    term = m.c32(coeff);
                } else {
                    for (ExprId x : mono) {
                        const ValueId xv = synth_expr(x, blk, load_tuples, cache_in_entry);
                        term = term ? add_op(blk, Op::IMul, Ty::U32, term, xv) : xv;
                    }
                    if (coeff != 1u)
                        term = add_op(blk, Op::IMul, Ty::U32, term, m.c32(coeff));
                }
                summands.push_back(term);
            }
            res = summands[0];
            size_t i = 1;
            while (i + 1 < summands.size()) {
                res = add_op(blk, Op::IAdd3, Ty::U32, res, summands[i], summands[i + 1]);
                i += 2;
            }
            if (i < summands.size())
                res = add_op(blk, Op::IAdd, Ty::U32, res, summands[i]);
            break;
        }
        case ExprKind::BitOr: {
            std::vector<ValueId> vals;
            vals.reserve(e.args.size());
            for (ExprId x : e.args)
                vals.push_back(synth_expr(x, blk, load_tuples, cache_in_entry));
            res = vals[0];
            size_t i = 1;
            while (i + 1 < vals.size()) {
                res = add_op(blk, Op::IOr3, Ty::U32, res, vals[i], vals[i + 1]);
                i += 2;
            }
            if (i < vals.size())
                res = add_op(blk, Op::IOr, Ty::U32, res, vals[i]);
            break;
        }
        case ExprKind::BitAnd: {
            res = synth_expr(e.args[0], blk, load_tuples, cache_in_entry);
            for (size_t i = 1; i < e.args.size(); i++) {
                const ValueId v = synth_expr(e.args[i], blk, load_tuples, cache_in_entry);
                res = add_op(blk, Op::IAnd, Ty::U32, res, v);
            }
            break;
        }
        case ExprKind::BinOp: {
            const ValueId v0 = synth_expr(e.args[0], blk, load_tuples, cache_in_entry);
            const ValueId v1 = synth_expr(e.args[1], blk, load_tuples, cache_in_entry);
            res = add_op(blk, Op(e.aux), Ty::U32, v0, v1, 0, e.sub, e.imm);
            break;
        }
        }
        if (cache_in_entry && blk == A.entry_b)
            entry_expr_cache.emplace(id, res);
        return res;
    }

    // Emit each pre-region boolean atom once in entry_b so it dominates all steps & exits!
    ValueId synth_atom(uint32_t var) {
        if (auto it = atom_val_cache.find(var); it != atom_val_cache.end())
            return it->second;
        const AtomKey& k = A.atoms[var];
        const std::unordered_map<uint32_t, ValueId> no_loads;
        ValueId res = 0;
        if (k.kind == AtomKind::PreBool) {
            if (m.insts[k.a].ty == Ty::Mask)
                res = add_op(A.entry_b, Op::MaskLaneBit, Ty::B1, k.a);
            else
                res = k.a;
        } else if (k.kind == AtomKind::ICmp) {
            const ValueId va = synth_expr(k.a, A.entry_b, no_loads, true);
            const ValueId vb = synth_expr(k.b, A.entry_b, no_loads, true);
            res = add_op(A.entry_b, Op::ICmp, Ty::B1, va, vb, 0, k.sub);
        } else { // MaskAnyOp
            ValueId mv = k.a;
            if (k.sub == 1)
                mv = add_op(A.entry_b, Op::MaskNot, Ty::Mask, k.a);
            else if (k.sub == 2)
                mv = add_op(A.entry_b, Op::MaskAndN2, Ty::Mask, k.a, k.b);
            else if (k.sub == 3)
                mv = add_op(A.entry_b, Op::MaskAnd, Ty::Mask, k.a, k.b);
            else if (k.sub == 4)
                mv = add_op(A.entry_b, Op::MaskOr, Ty::Mask, k.a, k.b);
            res = add_op(A.entry_b, Op::MaskAny, Ty::B1, mv);
        }
        atom_val_cache.emplace(var, res);
        return res;
    }

    ValueId synth_bdd(uint32_t u, BlockId blk, std::unordered_map<uint32_t, ValueId>& memo) {
        if (u == 0)
            return m.cbool(false);
        if (u == 1)
            return m.cbool(true);
        if (auto it = memo.find(u); it != memo.end())
            return it->second;
        const Robdd::Node n = A.bdd.nodes[u];
        const ValueId av = synth_atom(n.var);
        ValueId res = 0;
        if (n.lo == 0 && n.hi == 1) {
            res = av;
        } else if (n.lo == 1 && n.hi == 0) {
            res = add_op(blk, Op::LNot, Ty::B1, av);
        } else if (n.lo == 0) {
            const ValueId hv = synth_bdd(n.hi, blk, memo);
            res = add_op(blk, Op::LAnd, Ty::B1, av, hv);
        } else if (n.hi == 1) {
            const ValueId lv = synth_bdd(n.lo, blk, memo);
            res = add_op(blk, Op::LOr, Ty::B1, av, lv);
        } else if (n.hi == 0) {
            const ValueId na = add_op(blk, Op::LNot, Ty::B1, av);
            const ValueId lv = synth_bdd(n.lo, blk, memo);
            res = add_op(blk, Op::LAnd, Ty::B1, na, lv);
        } else if (n.lo == 1) {
            const ValueId na = add_op(blk, Op::LNot, Ty::B1, av);
            const ValueId hv = synth_bdd(n.hi, blk, memo);
            res = add_op(blk, Op::LOr, Ty::B1, na, hv);
        } else {
            const ValueId hv = synth_bdd(n.hi, blk, memo);
            const ValueId lv = synth_bdd(n.lo, blk, memo);
            res = add_op(blk, Op::Select, Ty::B1, av, hv, lv);
        }
        memo.emplace(u, res);
        return res;
    }

    ValueId emit_load_and_hit(uint32_t k, BlockId blk, ValueId exec_b1) {
        const CanonLoadKey& lk = A.canon_loads[k];
        const IrInst sample = m.insts[A.load_sample_vid[k]]; // copy!
        const std::unordered_map<uint32_t, ValueId> no_loads;

        ValueId d[4];
        for (int i = 0; i < 4; i++)
            d[i] = synth_expr(lk.d[i], A.entry_b, no_loads, true);
        const ValueId vidx = synth_expr(lk.vidx, blk, no_loads, false);
        const ValueId voff = synth_expr(lk.voff, blk, no_loads, false);
        const ValueId soff = synth_expr(lk.soff, blk, no_loads, false);

        IrInst lins;
        lins.op = lk.op;
        lins.ty = sample.ty;
        lins.sub = lk.sub;
        lins.nresults = sample.nresults;
        lins.flags = lk.flags;
        lins.imm = lk.imm;
        lins.orig_pc = sample.orig_pc;
        for (int i = 0; i < 4; i++)
            lins.args[i] = d[i];
        lins.extra = {vidx, voff, soff, exec_b1};
        const ValueId load_tup = m.add(blk, std::move(lins));

        std::unordered_map<uint32_t, ValueId> lt = {{k, load_tup}};
        const HitTestSpec& spec = A.hit_specs[k];
        const ValueId lhs = synth_expr(spec.lhs, blk, lt, false);
        const ValueId rhs = synth_expr(spec.rhs, blk, lt, false);
        return add_op(blk, Op::ICmp, Ty::B1, lhs, rhs, 0, spec.icmp_sub);
    }

    // Wire exit dispatch from `src_blk` across active exits (those with cond[i] != 0),
    // appending (phi_val_list, pred_blk) to `new_exit_arms[exit_idx]`.
    void emit_exit_dispatch(BlockId src_blk, bool is_hit,
                            std::vector<std::vector<std::pair<BlockId, std::vector<ValueId>>>>& new_exit_arms) {
        const auto& conds = is_hit ? A.exit_hit_cond : A.exit_miss_cond;
        std::vector<size_t> active;
        for (size_t i = 0; i < A.exits.size(); i++)
            if (conds[i] != 0)
                active.push_back(i);

        const std::unordered_map<uint32_t, ValueId> no_loads;
        auto finish_to = [&](BlockId b, size_t ex_i) {
            std::vector<ValueId> pvals;
            for (const auto& [vh, vm] : A.exit_phi_exprs[ex_i]) {
                const ExprId eid = is_hit ? vh : vm;
                pvals.push_back(synth_expr(eid, b, no_loads, false));
            }
            set_branch(b, A.exits[ex_i]);
            new_exit_arms[ex_i].push_back({b, std::move(pvals)});
        };

        if (active.size() == 1) {
            finish_to(src_blk, active[0]);
            return;
        }

        // Emit a sequential decision chain over active exits (for 2 exits like 22813_r1: 1 cbr + 2 tiny blocks).
        BlockId cur = src_blk;
        for (size_t idx = 0; idx + 1 < active.size(); idx++) {
            const size_t ex_i = active[idx];
            std::unordered_map<uint32_t, ValueId> bmemo;
            const ValueId cv = synth_bdd(conds[ex_i], cur, bmemo);
            const BlockId yes_b = new_block();
            const BlockId no_b = new_block();
            set_cbranch(cur, cv, yes_b, no_b, BH_Scalar);
            finish_to(yes_b, ex_i);
            cur = no_b;
        }
        finish_to(cur, active.back());
    }

    void rewrite() {
        const size_t K = A.load_order.size();
        const size_t nex = A.exits.size();
        std::vector<std::vector<std::pair<BlockId, std::vector<ValueId>>>> new_exit_arms(nex);

        if (A.is_scalar_mode) {
            std::vector<BlockId> check_b(K), load_b(K);
            for (size_t i = 0; i < K; i++) {
                check_b[i] = new_block();
                load_b[i] = new_block();
            }
            const BlockId hit_b = new_block();
            const BlockId miss_b = new_block();

            set_branch(A.entry_b, check_b[0]);

            for (size_t i = 0; i < K; i++) {
                const uint32_t k = A.load_order[i];
                const BlockId next_b = (i + 1 < K) ? check_b[i + 1] : miss_b;
                std::unordered_map<uint32_t, ValueId> bmemo;
                const ValueId gk = synth_bdd(A.guard_bdd[k], check_b[i], bmemo);
                set_cbranch(check_b[i], gk, load_b[i], next_b, BH_Scalar);

                const ValueId hk = emit_load_and_hit(k, load_b[i], m.cbool(true));
                set_cbranch(load_b[i], hk, hit_b, next_b, BH_Scalar);
            }

            emit_exit_dispatch(hit_b, true, new_exit_arms);
            emit_exit_dispatch(miss_b, false, new_exit_arms);
        } else {
            // SIMT mode (single exit): K guarded steps with MaskAny(MaskFromLane(act_k)) -> 0 barriers!
            std::vector<BlockId> step_b(K), load_b(K);
            for (size_t i = 0; i < K; i++) {
                step_b[i] = new_block();
                load_b[i] = new_block();
            }
            const BlockId done_b = new_block();
            const ValueId v_false = m.cbool(false);

            set_branch(A.entry_b, step_b[0]);

            ValueId prev_hit_step = v_false;
            ValueId prev_hit_load = v_false;
            BlockId prev_step_blk = A.entry_b;
            BlockId prev_load_blk = kNo;

            for (size_t i = 0; i < K; i++) {
                const uint32_t k = A.load_order[i];
                const BlockId sb = step_b[i];
                const BlockId lb = load_b[i];
                const BlockId next_b = (i + 1 < K) ? step_b[i + 1] : done_b;

                ValueId hit_cur = v_false;
                if (i > 0) {
                    IrInst phi;
                    phi.op = Op::Phi;
                    phi.ty = Ty::B1;
                    phi.extra = {prev_hit_step, prev_step_blk, prev_hit_load, prev_load_blk};
                    hit_cur = m.add(sb, std::move(phi));
                }

                std::unordered_map<uint32_t, ValueId> bmemo;
                const ValueId gk = synth_bdd(A.guard_bdd[k], sb, bmemo);
                ValueId act_k = gk;
                if (i > 0) {
                    const ValueId not_hit = add_op(sb, Op::LNot, Ty::B1, hit_cur);
                    act_k = add_op(sb, Op::LAnd, Ty::B1, gk, not_hit);
                }
                const ValueId mk = add_op(sb, Op::MaskFromLane, Ty::Mask, act_k);
                const ValueId any_k = add_op(sb, Op::MaskAny, Ty::B1, mk);
                set_cbranch(sb, any_k, lb, next_b, BH_ExecNZ);

                const ValueId hk = emit_load_and_hit(k, lb, act_k);
                const ValueId lane_hit = add_op(lb, Op::LAnd, Ty::B1, act_k, hk);
                const ValueId hit_new = (i == 0) ? lane_hit : add_op(lb, Op::LOr, Ty::B1, hit_cur, lane_hit);
                set_branch(lb, next_b);

                prev_hit_step = hit_cur;
                prev_hit_load = hit_new;
                prev_step_blk = sb;
                prev_load_blk = lb;
            }

            // Finalize any_hit in done_b and select exit Phi values.
            IrInst fphi;
            fphi.op = Op::Phi;
            fphi.ty = Ty::B1;
            fphi.extra = {prev_hit_step, prev_step_blk, prev_hit_load, prev_load_blk};
            const ValueId any_hit_final = m.add(done_b, std::move(fphi));

            const std::unordered_map<uint32_t, ValueId> no_loads;
            std::vector<ValueId> pvals;
            for (const auto& [vh, vm] : A.exit_phi_exprs[0]) {
                const ValueId v_miss = synth_expr(vm, done_b, no_loads, false);
                if (vh == vm) {
                    pvals.push_back(v_miss);
                } else {
                    const ValueId v_hit = synth_expr(vh, done_b, no_loads, false);
                    pvals.push_back(add_op(done_b, Op::LaneSelect, Ty::U32, any_hit_final, v_hit, v_miss));
                }
            }
            set_branch(done_b, A.exits[0]);
            new_exit_arms[0].push_back({done_b, std::move(pvals)});
        }

        // Patch Exit Phis: strip incoming pairs from reg|entry_b and append new synthesized incoming arms!
        for (size_t i = 0; i < nex; i++) {
            const BlockId x = A.exits[i];
            size_t live_phi_idx = 0;
            for (ValueId pid : m.blocks[x].phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                std::vector<ValueId> kept;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    const BlockId pr = pins.extra[k + 1];
                    if (!A.in_reg[pr] && pr != A.entry_b) {
                        kept.push_back(pins.extra[k]);
                        kept.push_back(pr);
                    }
                }
                for (const auto& [pred_b, pvals] : new_exit_arms[i]) {
                    kept.push_back(pvals[live_phi_idx]);
                    kept.push_back(pred_b);
                }
                pins.extra.swap(kept);
                live_phi_idx++;
            }
        }

        // Mark all blocks and instructions inside reg as dead!
        for (BlockId b : A.topo) {
            IrBlock& B = m.blocks[b];
            B.dead = true;
            for (ValueId id : B.phis)
                m.insts[id].flags |= IF_Dead;
            for (ValueId id : B.body)
                m.insts[id].flags |= IF_Dead;
            if (B.term)
                m.insts[B.term].flags |= IF_Dead;
            B.phis.clear();
            B.succs.clear();
            B.preds.clear();
        }
    }
};

void synthesize_shortcircuit_region(RegionAnalyzer& A) {
    Synth synth{A, A.m, {}, {}, {}};
    synth.rewrite();
}

} // namespace xlat::ir::shortcircuit_detail
