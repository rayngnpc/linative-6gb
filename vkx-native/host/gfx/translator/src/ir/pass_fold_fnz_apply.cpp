// Observed-exec backward dataflow, FP proof/flag application, deferred rewrites, and backward demanded-FP
// analysis for prove_fmul_fnz (split from pass_fold_fnz.cpp).
#include "pass_fold_fnz_internal.h"

#include <algorithm>
#include <bit>
#include <vector>

namespace xlat::ir::fnz_detail {

namespace {

bool is_pure_single_lane_obs_op(Op op) {
    if (op >= Op::LNot && op <= Op::CvtPkU8F32)
        return true;
    switch (op) {
    case Op::Copy:
    case Op::Bitcast:
    case Op::Extract:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::LaneSelect:
    case Op::Phi:
        return true;
    default:
        return false;
    }
}

enum DemandBit : uint8_t {
    DM_None = 0,
    DM_ZeroSign = 1u << 0,
    DM_Subnorm = 1u << 1,
    DM_NanPayload = 1u << 2,
    DM_All = DM_ZeroSign | DM_Subnorm | DM_NanPayload,
};

struct FpDemandPropagator {
    const IrModule& m;
    const std::vector<KnownBits32>& kb;
    size_t ni;
    size_t ni_cur;
    size_t nb;
    std::vector<uint8_t> demand;
    bool changed = false;

    FpDemandPropagator(const IrModule& mod, const std::vector<KnownBits32>& known_bits, size_t orig_ni)
        : m(mod), kb(known_bits), ni(orig_ni), ni_cur(mod.insts.size()), nb(mod.blocks.size()),
          demand(ni_cur, DM_None) {}

    void add_dem(ValueId u, uint8_t bits) {
        if (!u || u >= ni_cur || !bits)
            return;
        const uint8_t nw = uint8_t(demand[u] | bits);
        if (nw != demand[u]) {
            demand[u] = nw;
            changed = true;
        }
    }

    void add_all_ops(const IrInst& ins, uint8_t bits) {
        for (int k = 0; k < 4; k++)
            add_dem(ins.args[k], bits);
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                if (ins.extra[k + 1] < nb && !m.blocks[ins.extra[k + 1]].dead)
                    add_dem(ins.extra[k], bits);
        } else {
            for (ValueId u : ins.extra)
                add_dem(u, bits);
        }
    }

    uint8_t kclass_of(ValueId u) const {
        if (!u || u >= ni)
            return 0;
        uint32_t kv = 0;
        if (!kb[u].is_constant(kv))
            return 0;
        const uint32_t a = kv & 0x7fffffffu;
        return a == 0u ? 1u : a == 0x3f800000u ? 2u : 0u;
    }

    bool is_fp_ident(const IrInst& ins) const {
        const uint8_t k0 = kclass_of(ins.args[0]), k1 = kclass_of(ins.args[1]);
        const bool z = k0 == 1u || k1 == 1u, one = k0 == 2u || k1 == 2u;
        switch (ins.op) {
        case Op::FAdd:
        case Op::FSub:
            return z;
        case Op::FMul:
        case Op::FMulLegacy:
            return one;
        case Op::FFma:
        case Op::FMad:
            return z || (kclass_of(ins.args[2]) == 1u && one);
        case Op::FMadLegacy:
            return z || one;
        default:
            return false;
        }
    }

    bool const_not_neg_zero(ValueId u) const {
        uint32_t kv = 0;
        if (!u || u >= ni || !kb[u].is_constant(kv))
            return false;
        return !((kv & 0x7f800000u) == 0u && (kv & 0x80000000u) != 0u);
    }

    bool const_not_pos_zero(ValueId u) const {
        uint32_t kv = 0;
        if (!u || u >= ni || !kb[u].is_constant(kv))
            return false;
        return !((kv & 0x7f800000u) == 0u && (kv & 0x80000000u) == 0u);
    }

    bool is_const_u32(ValueId u, uint32_t val) const {
        uint32_t kv = 0;
        return u && u < ni && kb[u].is_constant(kv) && kv == val;
    }

    void seed_roots() {
        for (const ShellReturnState& sr : m.shell_returns) {
            add_dem(sr.exec, DM_All);
            add_dem(sr.scc, DM_All);
            for (const auto& [reg, v] : sr.regs) {
                (void)reg;
                add_dem(v, DM_All);
            }
        }
        for (const OutlinedFn& fn : m.outlined) {
            for (ValueId rv : fn.ret_vals)
                add_dem(rv, DM_All);
        }
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead || !m.blocks[b].term)
                continue;
            const IrInst& tm = m.insts[m.blocks[b].term];
            if (!(tm.flags & IF_Dead))
                add_all_ops(tm, DM_All);
        }
    }

    void propagate_inst(const IrInst& ins, uint8_t d) {
        if (!pure(ins.op) || is_cross_lane_obs_op(ins)) {
            add_all_ops(ins, DM_All);
            return;
        }
        switch (ins.op) {
        case Op::Copy:
        case Op::Bitcast:
            if (ins.args[0] && (m.insts[ins.args[0]].ty == Ty::U32 || m.insts[ins.args[0]].ty == Ty::F32))
                add_dem(ins.args[0], d);
            else
                add_all_ops(ins, DM_All);
            break;
        case Op::Select:
        case Op::LaneSelect:
            add_dem(ins.args[0], DM_All);
            add_dem(ins.args[1], d);
            add_dem(ins.args[2], d);
            break;
        case Op::IAnd:
            if (is_const_u32(ins.args[1], 0x7fffffffu))
                add_dem(ins.args[0], uint8_t(d & ~DM_ZeroSign));
            else if (is_const_u32(ins.args[0], 0x7fffffffu))
                add_dem(ins.args[1], uint8_t(d & ~DM_ZeroSign));
            else
                add_all_ops(ins, DM_All);
            break;
        case Op::IOr:
            if (is_const_u32(ins.args[1], 0x80000000u))
                add_dem(ins.args[0], uint8_t(d & ~DM_ZeroSign));
            else if (is_const_u32(ins.args[0], 0x80000000u))
                add_dem(ins.args[1], uint8_t(d & ~DM_ZeroSign));
            else
                add_all_ops(ins, DM_All);
            break;
        case Op::IXor:
            if (is_const_u32(ins.args[1], 0x80000000u))
                add_dem(ins.args[0], d);
            else if (is_const_u32(ins.args[0], 0x80000000u))
                add_dem(ins.args[1], d);
            else
                add_all_ops(ins, DM_All);
            break;
        case Op::FAdd:
        case Op::FSub:
        case Op::FMul:
        case Op::FMulLegacy: {
            const uint8_t sub_d = is_fp_ident(ins) ? uint8_t(d & DM_Subnorm) : uint8_t(0);
            uint8_t d0 = sub_d, d1 = sub_d;
            if (d & DM_ZeroSign) {
                if (ins.op == Op::FAdd) {
                    // Only use constant proof to stay unconditionally non-circular with FP_NoZeroSignObs.
                    if (!const_not_neg_zero(ins.args[1]))
                        d0 |= DM_ZeroSign;
                    if (!const_not_neg_zero(ins.args[0]))
                        d1 |= DM_ZeroSign;
                } else if (ins.op == Op::FSub) {
                    if (!const_not_pos_zero(ins.args[1]))
                        d0 |= DM_ZeroSign;
                    if (!const_not_neg_zero(ins.args[0]))
                        d1 |= DM_ZeroSign;
                } else { // FMul / FMulLegacy
                    if (!is_same_sign_square(m, ins.args[0], ins.args[1])) {
                        d0 |= DM_ZeroSign;
                        d1 |= DM_ZeroSign;
                    }
                }
            }
            add_dem(ins.args[0], d0);
            add_dem(ins.args[1], d1);
            break;
        }
        case Op::FFma:
        case Op::FMad:
        case Op::FMadLegacy: {
            const uint8_t sub_d = is_fp_ident(ins) ? uint8_t(d & DM_Subnorm) : uint8_t(0);
            uint8_t d01 = sub_d, d2 = sub_d;
            if (d & DM_ZeroSign) {
                if (!const_not_neg_zero(ins.args[2]))
                    d01 |= DM_ZeroSign;
                d2 |= DM_ZeroSign;
            }
            add_dem(ins.args[0], d01);
            add_dem(ins.args[1], d01);
            add_dem(ins.args[2], d2);
            break;
        }
        case Op::FMin:
        case Op::FMax: {
            uint8_t dop = uint8_t(d & DM_ZeroSign);
            if (ins.fp_proof & (FP_NoZeroTie | FP_NoSubnorm))
                dop |= uint8_t(d & DM_Subnorm);
            add_dem(ins.args[0], dop);
            add_dem(ins.args[1], dop);
            break;
        }
        case Op::FMin3:
        case Op::FMax3:
        case Op::FMed3: {
            uint8_t dop = uint8_t(d & DM_ZeroSign);
            if (ins.fp_proof & FP_NoZeroTie)
                dop |= uint8_t(d & DM_Subnorm);
            add_dem(ins.args[0], dop);
            add_dem(ins.args[1], dop);
            add_dem(ins.args[2], dop);
            break;
        }
        case Op::FClamp01:
        case Op::FClampOrd: {
            uint32_t lo_k = 0, hi_k = 0;
            const bool is_zero_hi =
                ins.op == Op::FClamp01 || (m.is_const32(ins.args[1], lo_k) && m.is_const32(ins.args[2], hi_k) &&
                                           lo_k == 0u && hi_k < 0x7f800000u && ((hi_k >> 23) & 0xffu) != 0u);
            if (is_zero_hi) {
                uint8_t dop = 0;
                if ((ins.fp_proof & FP_NonNegClean) ||
                    (ins.fp_proof & (FP_NoSubnorm | FP_NoNegZero)) == (FP_NoSubnorm | FP_NoNegZero))
                    dop = uint8_t(d & (DM_ZeroSign | DM_Subnorm));
                else if ((ins.fp_proof & FP_NoSubnorm) && (d & (DM_ZeroSign | DM_Subnorm)))
                    dop = uint8_t(d & DM_Subnorm);
                add_dem(ins.args[0], dop);
            } else {
                const uint8_t z_d = uint8_t(d & DM_ZeroSign);
                uint8_t d0 = z_d;
                if (ins.fp_proof & FP_NoSubnorm)
                    d0 |= uint8_t(d & DM_Subnorm);
                add_dem(ins.args[0], d0);
                add_dem(ins.args[1], z_d);
                add_dem(ins.args[2], z_d);
            }
            break;
        }
        case Op::FCmp:
        case Op::CvtU32F32:
        case Op::CvtI32F32:
        case Op::FExp2:
            break; // on FTZ devices, ignores zero sign, subnormals, and NaN payload
        case Op::FLog2:
            if (ins.fp_proof & FP_PosNorm)
                add_dem(ins.args[0], DM_Subnorm);
            break;
        case Op::FSin:
        case Op::FCos: {
            uint8_t dop = (ins.fp_proof & FP_NoSubnorm) ? DM_Subnorm : DM_None;
            if (ins.op == Op::FSin)
                dop |= uint8_t(d & DM_ZeroSign);
            add_dem(ins.args[0], dop);
            break;
        }
        case Op::FRcp:
        case Op::FRcpIflag:
        case Op::FRsq:
            add_dem(ins.args[0], DM_ZeroSign);
            break;
        case Op::FSqrt:
        case Op::FTrunc:
        case Op::FRndNE:
            add_dem(ins.args[0], uint8_t(d & DM_ZeroSign));
            break;
        case Op::FFloor:
        case Op::FCeil: {
            uint8_t dop = uint8_t(d & DM_ZeroSign);
            if (ins.fp_proof & FP_NoSubnorm)
                dop |= DM_Subnorm;
            add_dem(ins.args[0], dop);
            break;
        }
        case Op::FFract: {
            uint8_t dop = (ins.fp_proof & FP_NoSubnorm) ? DM_Subnorm : DM_None;
            if (!(ins.fp_proof & FP_Finite))
                dop |= uint8_t(d & DM_NanPayload);
            add_dem(ins.args[0], dop);
            break;
        }
        case Op::FOutMod: {
            uint8_t dop = uint8_t(d & DM_NanPayload);
            if (ins.fp_proof & FP_DirectOmod)
                dop |= uint8_t(d & DM_ZeroSign);
            add_dem(ins.args[0], dop);
            break;
        }
        case Op::CvtF32F16:
            add_dem(ins.args[0], uint8_t(d & (DM_ZeroSign | DM_NanPayload)));
            break;
        case Op::CvtF16F32:
        case Op::CvtF16F32NoNaN:
            add_dem(ins.args[0], uint8_t(d & (DM_ZeroSign | DM_NanPayload)));
            add_dem(ins.args[1], DM_All);
            break;
        case Op::FFmaMixF32:
        case Op::FFmaMixLoF16:
        case Op::FFmaMixHiF16: {
            const uint32_t osh = pkf16_opsel_hi(ins.imm);
            for (int k = 0; k < 3; k++) {
                if ((osh >> k) & 1u)
                    add_dem(ins.args[k], uint8_t(d & DM_ZeroSign));
                else
                    add_dem(ins.args[k], uint8_t(d & (DM_ZeroSign | DM_Subnorm)));
            }
            if (ins.op != Op::FFmaMixF32)
                add_dem(ins.args[3], DM_All);
            break;
        }
        case Op::F16Cmp:
        case Op::F16Add:
        case Op::F16Sub:
        case Op::F16Mul:
        case Op::F16Fma:
        case Op::F16Min:
        case Op::F16Max:
        case Op::F16Min3:
        case Op::F16Max3:
        case Op::F16Med3:
        case Op::F16Trunc:
        case Op::F16Rcp:
        case Op::F16Rsq:
        case Op::F16Sqrt:
        case Op::F16Exp2:
        case Op::F16Sin:
        case Op::F16Cos:
        case Op::PkF16Add:
        case Op::PkF16Mul:
        case Op::PkF16Fma:
        case Op::PkF16Min:
        case Op::PkF16Max: {
            // Half arithmetic uses Rule-1 NaN; untouched halves placed from old_dst keep DM_All.
            int n_arith = 2;
            int old_idx = -1;
            if (ins.op == Op::F16Fma || ins.op == Op::F16Min3 || ins.op == Op::F16Max3 || ins.op == Op::F16Med3) {
                n_arith = 3;
                old_idx = 3;
            } else if (ins.op == Op::F16Trunc || ins.op == Op::F16Rcp || ins.op == Op::F16Rsq ||
                       ins.op == Op::F16Sqrt || ins.op == Op::F16Exp2 || ins.op == Op::F16Sin || ins.op == Op::F16Cos) {
                n_arith = 1;
                old_idx = 1;
            } else if (ins.op == Op::F16Add || ins.op == Op::F16Sub || ins.op == Op::F16Mul || ins.op == Op::F16Min ||
                       ins.op == Op::F16Max) {
                n_arith = 2;
                old_idx = 2;
            } else if (ins.op == Op::PkF16Fma) {
                n_arith = 3;
            }
            for (int k = 0; k < n_arith; k++)
                add_dem(ins.args[k], uint8_t(DM_ZeroSign | DM_Subnorm));
            if (old_idx >= 0)
                add_dem(ins.args[old_idx], DM_All);
            break;
        }
        default:
            add_all_ops(ins, DM_All);
            break;
        }
    }

    void run_fixpoint() {
        for (int iter = 0; iter < 16; iter++) {
            changed = false;
            for (size_t ri = m.rpo.size(); ri-- > 0;) {
                const BlockId b = m.rpo[ri];
                if (b >= nb || m.blocks[b].dead)
                    continue;
                const auto& body = m.blocks[b].body;
                for (size_t bi = body.size(); bi-- > 0;) {
                    const ValueId v = body[bi];
                    if (!v || v >= ni_cur)
                        continue;
                    const IrInst& ins = m.insts[v];
                    if (ins.flags & IF_Dead)
                        continue;
                    propagate_inst(ins, demand[v]);
                }
                for (ValueId p : m.blocks[b].phis) {
                    if (!p || p >= ni_cur || (m.insts[p].flags & IF_Dead))
                        continue;
                    add_all_ops(m.insts[p], demand[p]);
                }
            }
            if (!changed)
                break;
        }
    }
};

} // namespace

uint32_t FnzProver::collect_b1_fac(ValueId c, ValueId out[16]) const {
    if (!c || c == ValueId(~0u) || c >= ni)
        return 0;
    uint32_t n = 0;
    auto push = [&](ValueId x) {
        if (!x || x >= ni || n >= 16)
            return;
        for (uint32_t k = 0; k < n; k++)
            if (out[k] == x)
                return;
        out[n++] = x;
    };
    push(c);
    for (uint32_t h = 0; h < n && n < 16; h++) {
        const IrInst& si = m.insts[out[h]];
        if (si.op == Op::Copy)
            push(si.args[0]);
        else if (si.op == Op::LAnd) {
            push(si.args[0]);
            push(si.args[1]);
        }
    }
    return n;
}

ValueId FnzProver::join_exec(ValueId a, ValueId b) const {
    if (!a)
        return b;
    if (!b)
        return a;
    if (a == ValueId(~0u) || b == ValueId(~0u))
        return ValueId(~0u);
    if (a == b)
        return a;
    if (b1_imp_fold(m, a, b))
        return b;
    if (b1_imp_fold(m, b, a))
        return a;
    ValueId fa[16], fb[16];
    const uint32_t na = collect_b1_fac(a, fa), nb_f = collect_b1_fac(b, fb);
    for (uint32_t i = 0; i < na; i++)
        for (uint32_t j = 0; j < nb_f; j++)
            if (fa[i] == fb[j])
                return fa[i];
    return ValueId(~0u);
}

ValueId FnzProver::narrow_exec(ValueId cur, ValueId extra) const {
    if (!extra || extra == ValueId(~0u))
        return cur;
    if (!cur || cur == ValueId(~0u))
        return extra;
    if (b1_imp_fold(m, cur, extra))
        return cur;
    if (b1_imp_fold(m, extra, cur))
        return extra;
    return extra;
}

bool FnzProver::dom_b1_ok(ValueId ex, BlockId vb) const {
    if (!ex || ex >= ni)
        return false;
    if (hoisted(m.insts[ex].op))
        return true;
    return dom.dom(m.insts[ex].block, vb);
}

ValueId FnzProver::project_dom_b1(ValueId ex, BlockId vb, int d) const {
    if (!ex || ex == ValueId(~0u) || ex >= ni || d > 6)
        return ValueId(~0u);
    if (dom_b1_ok(ex, vb))
        return ex;
    const IrInst& ei = m.insts[ex];
    if (ei.op == Op::Copy)
        return project_dom_b1(ei.args[0], vb, d + 1);
    if (ei.op == Op::LAnd) {
        const ValueId r0 = project_dom_b1(ei.args[0], vb, d + 1);
        if (r0 != ValueId(~0u))
            return r0;
        return project_dom_b1(ei.args[1], vb, d + 1);
    }
    return ValueId(~0u);
}

bool FnzProver::mark_obs(ValueId v, ValueId ex) {
    if (!v || v >= ni || !ex)
        return false;
    if (ex != ValueId(~0u) && !dom_b1_ok(ex, m.insts[v].block))
        ex = project_dom_b1(ex, m.insts[v].block, 0);
    const ValueId nv = join_exec(obs_exec[v], ex);
    if (nv != obs_exec[v]) {
        obs_exec[v] = nv;
        return true;
    }
    return false;
}

// Multi-use backward observed-exec dataflow over all pure per-lane ops, LaneSelect, Select, and predicated
// memory/store/export/image ops (explicit-LOD only). Any pure float chain observed ONLY under `obs_exec` can
// evaluate its operands assuming `obs_exec == true` (including any FCmp/FClass factors inside `obs_exec`).
void FnzProver::compute_observed_exec() {
    obs_exec.assign(ni, 0);
    for (const ShellReturnState& sr : m.shell_returns) {
        mark_obs(sr.exec, ValueId(~0u));
        mark_obs(sr.scc, ValueId(~0u));
        for (const auto& [r, v] : sr.regs)
            mark_obs(v, ValueId(~0u));
    }
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            mark_obs(rv, ValueId(~0u));
    for (const LockstepRegion& r : m.regions)
        mark_obs(r.live_var, ValueId(~0u));
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        const IrBlock& B = m.blocks[b];
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                mark_obs(a, ValueId(~0u));
            for (ValueId a : tm.extra)
                mark_obs(a, ValueId(~0u));
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || is_pure_single_lane_obs_op(ins.op))
                continue;
            // Predicated Void effects (stores, exports, void atomics) only observe non-exec operands under exec_b1.
            if (!is_cross_lane_obs_op(ins) && is_predicated_effect_or_mem_op(ins.op) && ins.ty == Ty::Void) {
                if (const ValueId ueb = op_exec_b1(ins)) {
                    mark_obs(ueb, ValueId(~0u));
                    for (ValueId a : ins.args)
                        if (a && a != ueb)
                            mark_obs(a, ueb);
                    for (ValueId a : ins.extra)
                        if (a && a != ueb)
                            mark_obs(a, ueb);
                    continue;
                }
            }
            if (!is_cross_lane_obs_op(ins) && is_predicated_effect_or_mem_op(ins.op) && op_exec_b1(ins))
                continue; // handled iteratively below using narrowed obs_exec
            for (ValueId a : ins.args)
                mark_obs(a, ValueId(~0u));
            for (ValueId a : ins.extra)
                mark_obs(a, ValueId(~0u));
        }
    }
    for (int round = 0; round < 16; round++) {
        bool ch = false;
        for (size_t ri = m.rpo.size(); ri--;) {
            const BlockId b = m.rpo[ri];
            if (b >= nb || m.blocks[b].dead)
                continue;
            const IrBlock& B = m.blocks[b];
            for (size_t ji = B.body.size(); ji--;) {
                const ValueId id = B.body[ji];
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                const ValueId cur = obs_exec[id];
                if (!cur)
                    continue;
                if (is_pure_single_lane_obs_op(ins.op)) {
                    if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
                        ch |= mark_obs(ins.args[0], cur);
                        if (cur == ValueId(~0u) || !b1_disjoint_fold(m, cur, ins.args[0]))
                            ch |= mark_obs(ins.args[1], narrow_exec(cur, ins.args[0]));
                        if (cur == ValueId(~0u) || !b1_imp_fold(m, cur, ins.args[0]))
                            ch |= mark_obs(ins.args[2], cur);
                    } else {
                        for (ValueId a : ins.args)
                            ch |= mark_obs(a, cur);
                        for (ValueId a : ins.extra)
                            ch |= mark_obs(a, cur);
                    }
                } else if (!is_cross_lane_obs_op(ins) && is_predicated_effect_or_mem_op(ins.op)) {
                    if (const ValueId ueb = op_exec_b1(ins)) {
                        const ValueId nar = narrow_exec(cur, ueb);
                        ch |= mark_obs(ueb, cur);
                        for (ValueId a : ins.args)
                            if (a && a != ueb)
                                ch |= mark_obs(a, nar);
                        for (ValueId a : ins.extra)
                            if (a && a != ueb)
                                ch |= mark_obs(a, nar);
                    }
                }
            }
            for (ValueId pid : B.phis) {
                const IrInst& ins = m.insts[pid];
                if (ins.flags & IF_Dead)
                    continue;
                ValueId cur = obs_exec[pid];
                if (!cur)
                    continue;
                if (cur != ValueId(~0u) && !hoisted(m.insts[cur].op)) {
                    const BlockId cb = m.insts[cur].block;
                    const bool ok = dom.is_loop_hdr[b] ? (cb != b && dom.dom(cb, b)) : dom.dom(cb, b);
                    if (!ok)
                        cur = ValueId(~0u);
                }
                for (size_t k = 0; k < ins.extra.size(); k += 2)
                    ch |= mark_obs(ins.extra[k], cur);
            }
        }
        if (!ch)
            break;
    }
    memo_val.assign(ni, FloatInfo::bottom());
    memo_gen.assign(ni, 0);
}

FloatInfo FnzProver::query_op(ValueId arg, BlockId b, ValueId user_v, bool try_obs) {
    FloatInfo f = apply_pfs(arg, read_final(arg), blk_facts[b]);
    if (try_obs) {
        const ValueId ex = obs_exec_of(user_v);
        if (ex || !blk_facts[b].empty())
            f = fi_intersect(f, eval_under_root(arg, ex, b));
    }
    return f;
}

uint32_t FnzProver::prove_cvt_f16(BlockId b, ValueId v) {
    IrInst& ins = m.insts[v];
    FloatInfo fa = apply_pfs(ins.args[0], read_final(ins.args[0]), blk_facts[b]);
    if (!fa.is_finite()) {
        const ValueId ex = obs_exec_of(v);
        if (ex || !blk_facts[b].empty())
            fa = eval_under_root(ins.args[0], ex, b);
    }
    if (fa.is_finite()) {
        ins.op = Op::CvtF16F32NoNaN;
        return 1;
    }
    if (full_fp_proofs && fa.no_nan()) {
        ins.fp_proof |= FP_NoNanPayloadObs;
        return 1;
    }
    return 0;
}

uint32_t FnzProver::prove_fmul_legacy(BlockId b, ValueId v) {
    IrInst& ins = m.insts[v];
    FloatInfo fa = apply_pfs(ins.args[0], read_final(ins.args[0]), blk_facts[b]);
    FloatInfo fb = apply_pfs(ins.args[1], read_final(ins.args[1]), blk_facts[b]);
    const auto fnz_ok = [](const FloatInfo& x, const FloatInfo& y) {
        return x.is_fnz() || y.is_fnz() || (x.is_finite() && y.is_finite());
    };
    const auto arms_fnz = [&] {
        const ValueId a = strip_f32_copy_bc(m, ins.args[0]), c = strip_f32_copy_bc(m, ins.args[1]);
        const IrInst& sa = m.insts[a];
        const IrInst& sc = m.insts[c];
        const auto pair_ok = [&](ValueId x, ValueId y) { return fnz_ok(read_final(x), read_final(y)); };
        const auto is_mux = [](Op op) { return op == Op::Select || op == Op::LaneSelect; };
        if (is_mux(sa.op) && is_mux(sc.op) && sa.args[0] == sc.args[0])
            return pair_ok(sa.args[1], sc.args[1]) && pair_ok(sa.args[2], sc.args[2]);
        // Two phis from the same block take the same incoming edge, including on a loop backedge.
        if (sa.op != Op::Phi || sc.op != Op::Phi || sa.block != sc.block || sa.extra.empty() ||
            sa.extra.size() != sc.extra.size())
            return false;
        for (size_t i = 0; i + 1 < sa.extra.size(); i += 2)
            if (sa.extra[i + 1] != sc.extra[i + 1] || !pair_ok(sa.extra[i], sc.extra[i]))
                return false;
        return true;
    };
    const auto plain_ok = [&](const FloatInfo& x, const FloatInfo& y) {
        return (x.no_nan() && (x.flags & FI_NONZERO) && y.no_nan() && (y.flags & FI_NONZERO)) ||
               (x.is_nonneg_no_negzero_finite() && y.is_nonneg_no_negzero_finite()) ||
               is_same_sign_square(m, ins.args[0], ins.args[1]);
    };
    if (!plain_ok(fa, fb)) {
        const ValueId ex = obs_exec_of(v);
        if (ex || !blk_facts[b].empty()) {
            fa = fi_intersect(fa, eval_under_root(ins.args[0], ex, b));
            fb = fi_intersect(fb, eval_under_root(ins.args[1], ex, b));
        }
    }
    const bool is_plain = plain_ok(fa, fb);
    const bool is_fnz =
        is_plain || fnz_ok(fa, fb) || same_source_fmul_safe(m, ins.args[0], ins.args[1], fact) || arms_fnz();
    const uint32_t old_proof = ins.fp_proof;
    ins.fp_proof &= ~(FP_LegacyCheckArg0 | FP_LegacyCheckArg1);
    if (!is_fnz) {
        // FMA with +0 fixes the sign when either operand is zero. The only
        // remaining exception is zero times Inf/NaN. Checking a's zero is
        // sufficient if a is finite (b's zero cannot hit an exceptional a)
        // or if b cannot be zero after flushing.
        if (fa.is_finite() || (fb.flags & FI_NONZERO))
            ins.fp_proof |= FP_LegacyCheckArg0;
        else if (fb.is_finite() || (fa.flags & FI_NONZERO))
            ins.fp_proof |= FP_LegacyCheckArg1;
    }
    uint32_t n = ins.fp_proof != old_proof ? 1u : 0u;
    if (is_fnz) {
        if (!(ins.flags & IF_FmulFnz)) {
            ins.flags |= IF_FmulFnz;
            n++;
        }
        if (is_plain && !(ins.flags & IF_NonNaNFinite)) {
            ins.flags |= IF_NonNaNFinite;
            n++;
        }
    }
    return n;
}

uint32_t FnzProver::prove_fmin_fmax(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites) {
    IrInst& ins = m.insts[v];
    const bool mx = ins.op == Op::FMax;
    auto direct_mm = [&](const FloatInfo& x, const FloatInfo& y) {
        const FloatInfo r = mx ? fi_fmax(x, y) : fi_fmin(x, y);
        if (r.flags & FI_NONZERO)
            return true;
        return x.no_subnorm() && y.no_subnorm() &&
               (((x.flags & y.flags & FI_NO_NEG_ZERO) != 0) || (x.flags & FI_NONZERO) || (y.flags & FI_NONZERO));
    };
    FloatInfo fa = query_op(ins.args[0], b, v, false);
    FloatInfo fb = query_op(ins.args[1], b, v, false);
    if (!direct_mm(fa, fb)) {
        fa = query_op(ins.args[0], b, v, true);
        fb = query_op(ins.args[1], b, v, true);
    }
    const F32SignAbs sa = peel_f32_sign_abs(m, ins.args[0]), sb = peel_f32_sign_abs(m, ins.args[1]);
    const bool same_arg = (ins.args[0] == ins.args[1]) ||
                          (sa.base && sa.base == sb.base && sa.has_abs == sb.has_abs && sa.has_neg == sb.has_neg);
    if (same_arg && fa.no_nan() && fa.no_subnorm()) {
        rewrites.push_back({v, ins.args[0], false});
        return 1;
    }
    if (fa.no_nan() && fb.no_nan() && fa.no_neg_inf() && fb.no_pos_inf() && fa.lo > fb.hi &&
        (mx ? fa.no_subnorm() : fb.no_subnorm())) {
        rewrites.push_back({v, mx ? ins.args[0] : ins.args[1], false});
        return 1;
    }
    if (fa.no_nan() && fb.no_nan() && fb.no_neg_inf() && fa.no_pos_inf() && fb.lo > fa.hi &&
        (mx ? fb.no_subnorm() : fa.no_subnorm())) {
        rewrites.push_back({v, mx ? ins.args[1] : ins.args[0], false});
        return 1;
    }
    if (direct_mm(fa, fb)) {
        if (!(ins.fp_proof & FP_NoZeroTie)) {
            ins.fp_proof |= FP_NoZeroTie;
            return 1;
        }
    } else if (fa.no_subnorm() && fb.no_subnorm()) {
        if (!(ins.fp_proof & FP_NoSubnorm)) {
            ins.fp_proof |= FP_NoSubnorm;
            return 1;
        }
    }
    return 0;
}

uint32_t FnzProver::prove_fclamp_ord(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites) {
    IrInst& ins = m.insts[v];
    uint32_t lo_k = 0, hi_k = 0;
    const bool zero_hi = m.is_const32(ins.args[1], lo_k) && m.is_const32(ins.args[2], hi_k) && lo_k == 0u &&
                         hi_k < 0x7f800000u && ((hi_k >> 23) & 0xffu) != 0u;
    FloatInfo fa = query_op(ins.args[0], b, v, false);
    if (zero_hi) {
        const float hi_f = std::bit_cast<float>(hi_k);
        auto is_nonneg_clean = [](const FloatInfo& f) {
            return f.no_nan() && f.no_neg_inf() && f.lo >= 0.0 && (f.flags & FI_NO_NEG_ZERO) && f.no_subnorm();
        };
        if (!is_nonneg_clean(fa) || !fa.no_pos_inf() || fa.hi > double(hi_f))
            fa = query_op(ins.args[0], b, v, true);
        if (is_nonneg_clean(fa) && fa.no_pos_inf() && fa.hi <= double(hi_f)) {
            rewrites.push_back({v, ins.args[0], false});
            return 1;
        }
        uint16_t want = 0;
        if (is_nonneg_clean(fa))
            want |= FP_NonNegClean;
        if (fa.no_subnorm())
            want |= FP_NoSubnorm;
        if (fa.no_subnorm() && (fa.flags & FI_NO_NEG_ZERO))
            want |= FP_NoNegZero;
        if ((ins.fp_proof & want) != want) {
            ins.fp_proof |= want;
            return 1;
        }
    } else {
        if (!fa.no_subnorm())
            fa = query_op(ins.args[0], b, v, true);
        if (fa.no_subnorm() && !(ins.fp_proof & FP_NoSubnorm)) {
            ins.fp_proof |= FP_NoSubnorm;
            return 1;
        }
    }
    return 0;
}

uint32_t FnzProver::prove_fcmp(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites) {
    IrInst& ins = m.insts[v];
    const uint8_t p = uint8_t(ins.sub & 15u);
    if (p == 0 || p == 15)
        return 0;
    FloatInfo fa = query_op(ins.args[0], b, v, false);
    FloatInfo fb = query_op(ins.args[1], b, v, false);
    auto try_fold_fcmp = [&](const FloatInfo& a, const FloatInfo& b_fi, bool& out) -> bool {
        const bool unord = (p >= 8u);
        const uint8_t op = unord ? uint8_t(15u - p) : p; // 1..7 ordered predicate
        const bool ord_ok = a.no_nan() && b_fi.no_nan();
        const bool lt_a = a.no_pos_inf() && b_fi.no_neg_inf() && a.hi < b_fi.lo;
        const bool gt_a = a.no_neg_inf() && b_fi.no_pos_inf() && a.lo > b_fi.hi;
        const bool le_a = a.no_pos_inf() && b_fi.no_neg_inf() && a.hi <= b_fi.lo;
        const bool ge_a = a.no_neg_inf() && b_fi.no_pos_inf() && a.lo >= b_fi.hi;
        const bool eq_a = a.is_finite() && b_fi.is_finite() && a.lo == a.hi && b_fi.lo == b_fi.hi && a.lo == b_fi.lo;
        const bool ne_a = lt_a || gt_a || (a.is_finite() && a.lo == 0.0 && a.hi == 0.0 && (b_fi.flags & FI_NONZERO)) ||
                          (b_fi.is_finite() && b_fi.lo == 0.0 && b_fi.hi == 0.0 && (a.flags & FI_NONZERO));
        bool ord_t = false, ord_f = false;
        switch (op) {
        case 1: // LT
            ord_t = ord_ok && lt_a;
            ord_f = ge_a;
            break;
        case 2: // EQ
            ord_t = ord_ok && eq_a;
            ord_f = ne_a;
            break;
        case 3: // LE
            ord_t = ord_ok && le_a;
            ord_f = gt_a;
            break;
        case 4: // GT
            ord_t = ord_ok && gt_a;
            ord_f = le_a;
            break;
        case 5: // LG (!=)
            ord_t = ord_ok && ne_a;
            ord_f = eq_a;
            break;
        case 6: // GE
            ord_t = ord_ok && ge_a;
            ord_f = lt_a;
            break;
        case 7: // O (!isnan)
            ord_t = ord_ok;
            break;
        default:
            return false;
        }
        if (ord_t) {
            out = !unord;
            return true;
        }
        if (ord_f) {
            out = unord;
            return true;
        }
        return false;
    };
    bool res = false;
    if (!try_fold_fcmp(fa, fb, res)) {
        fa = query_op(ins.args[0], b, v, true);
        fb = query_op(ins.args[1], b, v, true);
        if (!try_fold_fcmp(fa, fb, res)) {
            // When both operands are proven non-subnormal, flush(x) == x so spv_float can emit a direct
            // SPIR-V float compare against 0.0 (RZ) without +-2^-126 / FAbs / flush_f wrappers.
            if (fa.no_subnorm() && fb.no_subnorm() && !(ins.fp_proof & FP_NoSubnorm)) {
                ins.fp_proof |= FP_NoSubnorm;
                return 1;
            }
            return 0;
        }
    }
    rewrites.push_back({v, 0, res});
    return 1;
}

uint32_t FnzProver::prove_fclass(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites) {
    IrInst& ins = m.insts[v];
    uint32_t mask = 0;
    if (!m.is_const32(ins.args[1], mask))
        return 0;
    mask &= 0x3ffu;
    auto try_fold_fclass = [&](const FloatInfo& a, bool& out) -> bool {
        uint32_t poss = 0x3ffu;
        if (a.no_nan())
            poss &= ~0x003u;
        if (a.no_neg_inf())
            poss &= ~0x004u;
        if (a.no_pos_inf())
            poss &= ~0x200u;
        if (a.no_neg_inf() && a.lo >= 0.0)
            poss &= ~0x008u;
        if (a.no_pos_inf() && a.hi <= 0.0)
            poss &= ~0x100u;
        if (a.no_neg_subnorm())
            poss &= ~0x010u;
        if (a.flags & (FI_NO_NEG_ZERO | FI_NONZERO))
            poss &= ~0x020u;
        if ((a.flags & FI_NONZERO) || (a.no_pos_inf() && a.hi < 0.0))
            poss &= ~0x040u;
        if (a.no_pos_subnorm())
            poss &= ~0x080u;
        if ((poss & mask) == 0u) {
            out = false;
            return true;
        }
        if (poss != 0u && (poss & ~mask) == 0u) {
            out = true;
            return true;
        }
        return false;
    };
    FloatInfo fa = query_op(ins.args[0], b, v, false);
    bool res = false;
    if (!try_fold_fclass(fa, res)) {
        fa = query_op(ins.args[0], b, v, true);
        if (!try_fold_fclass(fa, res))
            return 0;
    }
    rewrites.push_back({v, 0, res});
    return 1;
}

uint32_t FnzProver::prove_stage5_op(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites) {
    IrInst& ins = m.insts[v];
    uint32_t n = 0;
    switch (ins.op) {
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        FloatInfo fb = query_op(ins.args[1], b, v, false);
        FloatInfo fr = read_final(v);
        if (fa.no_subnorm() && fb.no_subnorm() && !(ins.fp_proof & FP_NoSubnorm)) {
            ins.fp_proof |= FP_NoSubnorm;
            n++;
        }
        if (fa.is_finite() && fb.is_finite() && fr.is_finite() && !(ins.fp_proof & FP_Finite)) {
            ins.fp_proof |= FP_Finite;
            n++;
        }
        break;
    }
    case Op::FMad: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        FloatInfo fb = query_op(ins.args[1], b, v, false);
        const bool same = is_same_sign_square(m, ins.args[0], ins.args[1]);
        FloatInfo fp = fi_mul(fa, fb, same, false);
        if (!fp.is_fnz()) {
            fa = query_op(ins.args[0], b, v, true);
            fb = query_op(ins.args[1], b, v, true);
            fp = fi_mul(fa, fb, same, false);
        }
        if (fp.is_fnz() && !(ins.fp_proof & FP_FmadNoEdge)) {
            ins.fp_proof |= FP_FmadNoEdge;
            n++;
        }
        break;
    }
    case Op::FFloor: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!fa.no_neg_subnorm())
            fa = query_op(ins.args[0], b, v, true);
        if (fa.no_neg_subnorm() && !(ins.fp_proof & FP_NoSubnorm)) {
            ins.fp_proof |= FP_NoSubnorm;
            n++;
        }
        break;
    }
    case Op::FCeil: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!fa.no_pos_subnorm())
            fa = query_op(ins.args[0], b, v, true);
        if (fa.no_pos_subnorm() && !(ins.fp_proof & FP_NoSubnorm)) {
            ins.fp_proof |= FP_NoSubnorm;
            n++;
        }
        break;
    }
    case Op::FFract: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!fa.is_finite() || !fa.no_subnorm())
            fa = query_op(ins.args[0], b, v, true);
        if (fa.is_finite() && !(ins.fp_proof & FP_Finite)) {
            ins.fp_proof |= FP_Finite;
            n++;
        }
        if (fa.no_subnorm() && !(ins.fp_proof & FP_NoSubnorm)) {
            ins.fp_proof |= FP_NoSubnorm;
            n++;
        }
        break;
    }
    case Op::CvtF32F16: {
        FloatInfo fr = query_op(v, b, v, false);
        if (!fr.no_nan())
            fr = query_op(v, b, v, true);
        if (fr.no_nan() && !(ins.fp_proof & FP_NoNan)) {
            ins.fp_proof |= FP_NoNan;
            n++;
        }
        break;
    }
    case Op::CvtUByteF32: {
        if (ins.sub == 0 && ins.args[0] < ni && !kb[ins.args[0]].conflict() &&
            (kb[ins.args[0]].zero & ~0xffu) == ~0xffu && !(ins.fp_proof & FP_ByteInput)) {
            ins.fp_proof |= FP_ByteInput;
            n++;
        }
        break;
    }
    case Op::CvtU32F32: {
        // FP_CvtLoOk = no_nan && no_neg_inf && lo >= 0 && no_neg_zero; FP_CvtHiOk = no_nan && no_pos_inf &&
        // hi <= 4294967040. Both together => direct ConvertFToU.
        auto direct_u32 = [](const FloatInfo& f) {
            return f.is_finite() && f.lo >= 0.0 && (f.flags & FI_NO_NEG_ZERO) && f.hi <= 4294967040.0;
        };
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!direct_u32(fa))
            fa = query_op(ins.args[0], b, v, true);
        uint16_t want = 0;
        if (fa.no_nan() && fa.no_neg_inf() && fa.lo >= 0.0 && (fa.flags & FI_NO_NEG_ZERO))
            want |= FP_CvtLoOk;
        if (fa.no_nan() && fa.no_pos_inf() && fa.hi <= 4294967040.0)
            want |= FP_CvtHiOk;
        if ((ins.fp_proof & want) != want) {
            ins.fp_proof |= want;
            n++;
        }
        break;
    }
    case Op::CvtI32F32: {
        // FP_NoNan = drop IsNan; FP_CvtLoOk = lo >= -2^31 (drop IsNan & lo clamp); FP_CvtHiOk = hi <= 2^31-128.
        // Both FP_CvtLoOk | FP_CvtHiOk => direct ConvertFToS.
        auto direct_i32 = [](const FloatInfo& f) {
            return f.is_finite() && f.lo >= -2147483648.0 && f.hi <= 2147483520.0;
        };
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!direct_i32(fa))
            fa = query_op(ins.args[0], b, v, true);
        uint16_t want = 0;
        if (fa.no_nan())
            want |= FP_NoNan;
        if (fa.no_nan() && fa.no_neg_inf() && fa.lo >= -2147483648.0)
            want |= FP_CvtLoOk;
        if (fa.no_nan() && fa.no_pos_inf() && fa.hi <= 2147483520.0)
            want |= FP_CvtHiOk;
        if ((ins.fp_proof & want) != want) {
            ins.fp_proof |= want;
            n++;
        }
        break;
    }
    case Op::FMin:
    case Op::FMax:
        return prove_fmin_fmax(b, v, rewrites);
    case Op::FMin3:
    case Op::FMax3: {
        const bool mx = ins.op == Op::FMax3;
        auto direct_mm3 = [&](const FloatInfo& x, const FloatInfo& y, const FloatInfo& z) {
            const FloatInfo r = mx ? fi_fmax(fi_fmax(x, y), z) : fi_fmin(fi_fmin(x, y), z);
            if (r.flags & FI_NONZERO)
                return true;
            const int n_nz =
                int((x.flags & FI_NONZERO) != 0) + int((y.flags & FI_NONZERO) != 0) + int((z.flags & FI_NONZERO) != 0);
            return x.no_subnorm() && y.no_subnorm() && z.no_subnorm() &&
                   (((x.flags & y.flags & z.flags & FI_NO_NEG_ZERO) != 0) || n_nz >= 2);
        };
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        FloatInfo fb = query_op(ins.args[1], b, v, false);
        FloatInfo fc = query_op(ins.args[2], b, v, false);
        if (!direct_mm3(fa, fb, fc)) {
            fa = query_op(ins.args[0], b, v, true);
            fb = query_op(ins.args[1], b, v, true);
            fc = query_op(ins.args[2], b, v, true);
        }
        if (direct_mm3(fa, fb, fc) && !(ins.fp_proof & FP_NoZeroTie)) {
            ins.fp_proof |= FP_NoZeroTie;
            n++;
        }
        break;
    }
    case Op::FMed3: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        FloatInfo fb = query_op(ins.args[1], b, v, false);
        FloatInfo fc = query_op(ins.args[2], b, v, false);
        if (!(fa.no_nan() && fb.no_nan() && fc.no_nan())) {
            fa = query_op(ins.args[0], b, v, true);
            fb = query_op(ins.args[1], b, v, true);
            fc = query_op(ins.args[2], b, v, true);
        }
        uint32_t nn_bits = 0;
        if (fa.no_nan())
            nn_bits |= FP_Arg0NoNaN;
        if (fb.no_nan())
            nn_bits |= FP_Arg1NoNaN;
        if (fc.no_nan())
            nn_bits |= FP_Arg2NoNaN;
        if ((ins.fp_proof & nn_bits) != nn_bits) {
            ins.fp_proof |= nn_bits;
            n++;
        }
        if (fa.no_nan() && fb.no_nan() && fc.no_nan()) {
            if (!(ins.fp_proof & FP_NoNan)) {
                ins.fp_proof |= FP_NoNan;
                n++;
            }
            const FloatInfo fr = read_final(v);
            const bool no_tie =
                (fr.flags & FI_NONZERO) != 0 || (fa.no_subnorm() && fb.no_subnorm() && fc.no_subnorm() &&
                                                 ((fa.flags & fb.flags & fc.flags & FI_NO_NEG_ZERO) != 0));
            if (no_tie && !(ins.fp_proof & FP_NoZeroTie)) {
                ins.fp_proof |= FP_NoZeroTie;
                n++;
            }
        }
        break;
    }
    case Op::FClamp01: {
        auto is_nonneg_clean = [](const FloatInfo& f) {
            return f.no_nan() && f.no_neg_inf() && f.lo >= 0.0 && (f.flags & FI_NO_NEG_ZERO) && f.no_subnorm();
        };
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!is_nonneg_clean(fa) || !fa.no_pos_inf() || fa.hi > 1.0)
            fa = query_op(ins.args[0], b, v, true);
        if (is_nonneg_clean(fa) && fa.no_pos_inf() && fa.hi <= 1.0) {
            rewrites.push_back({v, ins.args[0], false});
            n++;
        } else {
            uint16_t want = 0;
            if (is_nonneg_clean(fa))
                want |= FP_NonNegClean;
            if (fa.no_subnorm())
                want |= FP_NoSubnorm;
            if (fa.no_subnorm() && (fa.flags & FI_NO_NEG_ZERO))
                want |= FP_NoNegZero;
            if ((ins.fp_proof & want) != want) {
                ins.fp_proof |= want;
                n++;
            }
        }
        break;
    }
    case Op::FClampOrd:
        return prove_fclamp_ord(b, v, rewrites);
    case Op::FOutMod: {
        auto direct_omod = [&](const FloatInfo& f) {
            if (!f.no_nan())
                return false;
            if (f.min_abs >= 2.0 * kFltMinNorm)
                return true;
            if ((ins.sub == 1 || ins.sub == 2) && (f.flags & FI_NONZERO))
                return true;
            return f.no_neg_inf() && f.lo >= 0.0 && (f.flags & FI_NO_NEG_ZERO) && f.no_subnorm();
        };
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!direct_omod(fa))
            fa = query_op(ins.args[0], b, v, true);
        if (direct_omod(fa) && !(ins.fp_proof & FP_DirectOmod)) {
            ins.fp_proof |= FP_DirectOmod;
            n++;
        }
        break;
    }
    case Op::FLog2: {
        auto pos_fin = [](const FloatInfo& f) { return f.is_finite() && f.lo >= kFltMinNorm; };
        auto pos_norm = [](const FloatInfo& f) { return f.no_nan() && f.no_neg_inf() && f.lo >= kFltMinNorm; };
        auto nonneg_nn = [](const FloatInfo& f) { return f.no_nan() && f.no_neg_inf() && f.lo >= 0.0; };
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!pos_fin(fa))
            fa = query_op(ins.args[0], b, v, true);
        uint16_t want = 0;
        if (nonneg_nn(fa))
            want |= FP_NonNeg;
        if (pos_norm(fa))
            want |= FP_PosNorm;
        if (pos_fin(fa))
            want |= FP_Finite;
        if ((ins.fp_proof & want) != want) {
            ins.fp_proof |= want;
            n++;
        }
        if (fa.no_pos_inf() && !(ins.fp_proof & FP_NoPosInf)) {
            ins.fp_proof |= FP_NoPosInf;
            n++;
        }
        break;
    }
    case Op::FSin:
    case Op::FCos: {
        FloatInfo fa = query_op(ins.args[0], b, v, false);
        if (!fa.no_subnorm() || !(fa.flags & FI_NO_NEG_ZERO))
            fa = query_op(ins.args[0], b, v, true);
        uint16_t want = 0;
        if (fa.no_subnorm())
            want |= FP_NoSubnorm;
        if (fa.no_subnorm() && (fa.flags & FI_NO_NEG_ZERO))
            want |= FP_NoNegZero;
        if ((ins.fp_proof & want) != want) {
            ins.fp_proof |= want;
            n++;
        }
        break;
    }
    case Op::FCmp:
        return prove_fcmp(b, v, rewrites);
    case Op::FClass:
        return prove_fclass(b, v, rewrites);
    default:
        break;
    }
    return n;
}

void FnzProver::apply_deferred_rewrites(const std::vector<DeferredRewrite>& rewrites) {
    for (const DeferredRewrite& rw : rewrites) {
        if (rw.src == 0) {
            const ValueId cb = m.cbool(rw.bool_val);
            IrInst& ins = m.insts[rw.id];
            ins.op = Op::Copy;
            ins.args[0] = cb;
            ins.args[1] = ins.args[2] = ins.args[3] = 0;
            ins.sub = 0;
            ins.imm = 0;
        } else {
            const Ty sty = m.insts[rw.src].ty;
            IrInst& ins = m.insts[rw.id];
            ins.op = (sty == ins.ty) ? Op::Copy : Op::Bitcast;
            ins.args[0] = rw.src;
            ins.args[1] = ins.args[2] = ins.args[3] = 0;
            ins.sub = 0;
            ins.imm = 0;
        }
    }
}

uint32_t FnzProver::apply_fp_proofs() {
    std::vector<DeferredRewrite> rewrites;
    uint32_t proved = 0;
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        for (ValueId v : m.blocks[b].body) {
            const IrInst& ins = m.insts[v];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::CvtF16F32) {
                proved += prove_cvt_f16(b, v);
                continue;
            }
            if (ins.op == Op::FMulLegacy || ins.op == Op::FMadLegacy) {
                proved += prove_fmul_legacy(b, v);
                continue;
            }
            if (!full_fp_proofs)
                continue;
            proved += prove_stage5_op(b, v, rewrites);
        }
    }
    apply_deferred_rewrites(rewrites);
    return proved;
}

// Backward demanded-FP analysis: computes per-value demand for sign-of-zero (+0 vs -0), f32
// subnormal flushing on FTZ devices, and exact NaN payload preservation (vs Rule-1 any-NaN). Strictly
// non-circular: any instruction whose forward flag relied on an operand's no_subnorm / no_neg_zero propagates
// that demand to its operands so no guard can ever be dropped on both sides of a chain.
void FnzProver::propagate_backward_fp_demand() {
    FpDemandPropagator prop(m, kb, ni);
    prop.seed_roots();
    prop.run_fixpoint();

    // Write clean backward FpProof bits onto Stage-5 FP consumer ops.
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        for (ValueId v : m.blocks[b].body) {
            if (!v || v >= prop.ni_cur)
                continue;
            IrInst& ins = m.insts[v];
            if (ins.flags & IF_Dead)
                continue;
            const uint8_t d = prop.demand[v];
            const bool keep_cvt_nonan = (ins.op == Op::CvtF16F32) && ((ins.fp_proof & FP_NoNanPayloadObs) != 0);
            ins.fp_proof &= ~(FP_NoZeroSignObs | FP_FtzConsumed | FP_NoNanPayloadObs);
            if (!(d & DM_ZeroSign))
                ins.fp_proof |= FP_NoZeroSignObs;
            if (!(d & DM_Subnorm))
                ins.fp_proof |= FP_FtzConsumed;
            if (!(d & DM_NanPayload) || keep_cvt_nonan)
                ins.fp_proof |= FP_NoNanPayloadObs;
        }
    }
}

} // namespace xlat::ir::fnz_detail
