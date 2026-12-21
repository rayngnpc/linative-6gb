// Image descriptor word1 class inference, root image class/meta facts, and sampler lowering for spv_image.
#include "../../../range_table.h"
#include "ir_eval.h"
#include "spv_image_internal.h"

namespace xlat::ir::image {

ValueId strip_word_wrappers(const IrModule& ir, ValueId v) {
    for (int depth = 0; v && v < ir.insts.size() && depth < 16; depth++) {
        const IrInst& d = ir.insts[v];
        if (d.op == Op::Copy || d.op == Op::ReadFirstLane) {
            v = d.args[0];
            continue;
        }
        if (d.op == Op::Bitcast && d.args[0] && d.args[0] < ir.insts.size()) {
            const Ty st = ir.insts[d.args[0]].ty;
            if ((d.ty == Ty::U32 && st == Ty::F32) || (d.ty == Ty::F32 && st == Ty::U32)) {
                v = d.args[0];
                continue;
            }
        }
        break;
    }
    return v;
}

// Recognizes a 9-bit GFX10 format extraction `(w1 >> 20) & 0x1ff` from `src_out`.
bool match_fmt_extract(const IrModule& ir, ValueId v, ValueId& src_out) {
    v = strip_word_wrappers(ir, v);
    if (!v || v >= ir.insts.size())
        return false;
    const IrInst& d = ir.insts[v];
    uint32_t c0 = 0, c1 = 0;
    if (d.op == Op::IBfeU && const_u32(ir, d.args[1], c0) && const_u32(ir, d.args[2], c1) && (c0 & 31u) == kFmtShift &&
        c1 == kFmtWidth) {
        src_out = strip_word_wrappers(ir, d.args[0]);
        return src_out != 0;
    }
    if (d.op == Op::IAnd) {
        ValueId x = 0;
        if (const_u32(ir, d.args[1], c0) && c0 == kFmtFieldMask)
            x = strip_word_wrappers(ir, d.args[0]);
        else if (const_u32(ir, d.args[0], c0) && c0 == kFmtFieldMask)
            x = strip_word_wrappers(ir, d.args[1]);
        if (x && x < ir.insts.size() && ir.insts[x].op == Op::ILShr && const_u32(ir, ir.insts[x].args[1], c1) &&
            (c1 & 31u) == kFmtShift) {
            src_out = strip_word_wrappers(ir, ir.insts[x].args[0]);
            return src_out != 0;
        }
    }
    if (d.op == Op::ILShr && const_u32(ir, d.args[1], c1) && (c1 & 31u) == kFmtShift) {
        const ValueId x = strip_word_wrappers(ir, d.args[0]);
        if (x && x < ir.insts.size() && ir.insts[x].op == Op::IAnd) {
            if (const_u32(ir, ir.insts[x].args[1], c0) && c0 == kFmtMask) {
                src_out = strip_word_wrappers(ir, ir.insts[x].args[0]);
                return src_out != 0;
            }
            if (const_u32(ir, ir.insts[x].args[0], c0) && c0 == kFmtMask) {
                src_out = strip_word_wrappers(ir, ir.insts[x].args[1]);
                return src_out != 0;
            }
        }
    }
    return false;
}

// Flips a CmpPred when swapping operand order `(lhs op rhs) <=> (rhs flip(op) lhs)`.
CmpPred flip_cmp_pred(CmpPred p) {
    switch (p) {
    case CmpPred::LT:
        return CmpPred::GT;
    case CmpPred::LE:
        return CmpPred::GE;
    case CmpPred::GT:
        return CmpPred::LT;
    case CmpPred::GE:
        return CmpPred::LE;
    default:
        return p;
    }
}

// Negates a CmpPred (`!(lhs op rhs) <=> (lhs neg(op) rhs)`).
CmpPred negate_cmp_pred(CmpPred p) {
    switch (p) {
    case CmpPred::F:
        return CmpPred::T;
    case CmpPred::T:
        return CmpPred::F;
    case CmpPred::EQ:
        return CmpPred::NE;
    case CmpPred::NE:
        return CmpPred::EQ;
    case CmpPred::LT:
        return CmpPred::GE;
    case CmpPred::GE:
        return CmpPred::LT;
    case CmpPred::LE:
        return CmpPred::GT;
    case CmpPred::GT:
        return CmpPred::LE;
    default:
        return CmpPred::T;
    }
}

// Verifies that `rw` is a direct-root UBO word with a unique, valid root-argument table dword origin matching
// `ir.rs.tables` (when present). Returns false if the origin is dynamic, malformed, or out of range.
bool extract_unique_root_dword(const IrModule& ir, const mem::RootWord& rw, uint16_t& out_dword) {
    out_dword = RootImageClassFact::kAnyRootDword;
    if (rw.kind != mem::RootWord::Ubo || rw.blk >= 3u || rw.val > 0xffffu)
        return false;
    if (!rw.root_arg || rw.root_arg >= ir.insts.size())
        return false;
    const IrInst& ra = ir.insts[rw.root_arg];
    if (ra.op != Op::Entry || entry_kind(ra.imm) != EntryKind::RootArg)
        return false;
    if (ArgKind(entry_arg_kind(ra.imm)) != ArgKind::table)
        return false;
    const uint32_t dw = entry_index(ra.imm);
    if (dw >= 0xffffu)
        return false;
    if (!ir.rs.tables.empty()) {
        if (rw.blk >= ir.rs.tables.size() || ir.rs.tables[rw.blk].dword != dw)
            return false;
    }
    out_dword = uint16_t(dw);
    return true;
}

// Checks whether `(blk, byte_offset)` has any conflicting/non-unique root-dword origin anywhere among live UboLoad
// instructions in `ir` (live body + outlined functions). Ambiguous slots are refused for specialization.
bool slot_has_unique_root_dword_origin(const IrModule& ir, uint8_t blk, uint16_t byte_offset, uint16_t expected_dword) {
    auto check_block = [&](BlockId b) -> bool {
        if (b >= ir.blocks.size())
            return true;
        for (ValueId id : ir.blocks[b].body) {
            if (!id || id >= ir.insts.size())
                continue;
            const IrInst& ins = ir.as_lifted(id);
            if ((ins.flags & IF_Dead) || ins.op != Op::UboLoad)
                continue;
            const uint32_t ub = uint32_t(ins.imm >> 32);
            if (ub != blk)
                continue;
            const uint32_t base_off = uint32_t(ins.imm & 0xffffffffu);
            const uint32_t load_bytes = uint32_t(std::max<uint8_t>(ins.nresults, 1u)) * 4u;
            if (byte_offset < base_off || uint32_t(byte_offset) >= base_off + load_bytes)
                continue;
            mem::RootWord probe;
            probe.kind = mem::RootWord::Ubo;
            probe.blk = ub;
            probe.root_arg = ins.args[0];
            probe.val = byte_offset;
            uint16_t dw = RootImageClassFact::kAnyRootDword;
            if (!extract_unique_root_dword(ir, probe, dw) || dw != expected_dword)
                return false;
        }
        return true;
    };
    for (BlockId b : ir.rpo)
        if (b < ir.blocks.size() && !ir.blocks[b].dead && !check_block(b))
            return false;
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            if (!check_block(b))
                return false;
    return true;
}

struct Word1Eval {
    const IrModule& ir;
    const Cfg& g;
    std::span<const RootImageClassFact> root_facts;
    struct ActivePhi {
        ValueId id = 0;
        Word1Fact state = Word1Fact::bottom();
        bool referenced = false;
    };
    std::vector<ActivePhi> active_phis;
    std::vector<ValueId> active_params;
    std::unordered_map<ValueId, Word1Fact> base_memo; // only populated when active_phis is empty & need is base
    uint32_t budget = 256;

    Word1Eval(const IrModule& ir_, const Cfg& g_, std::span<const RootImageClassFact> root_facts_ = {})
        : ir(ir_), g(g_), root_facts(root_facts_) {}

    bool eval_const_u32(ValueId v, const Need& need, uint32_t& out) {
        const Word1Fact f = eval(v, need, false);
        return !f.empty && f.bits.is_constant(out);
    }

    // Collects feasible incoming (val, edge_need) arms for a Phi under `need`.
    void phi_arms(const IrInst& d, const Need& need, std::vector<std::pair<ValueId, Need>>& out) {
        out.clear();
        for (size_t k = 0; k + 1 < d.extra.size(); k += 2) {
            Need ne = need;
            const BlockId pred = BlockId(d.extra[k + 1]);
            if (!is_retreating_edge(g, pred, d.block)) {
                std::vector<std::pair<ValueId, bool>> arm_guards;
                ValueId ec = 0;
                bool es = false;
                if (fwd_cbranch_edge(ir, g, pred, d.block, ec, es))
                    arm_guards.push_back({ec, es});
                if (ne.indep_mask_any || ne.indep_per_lane) {
                    for (BlockId cur = pred; cur < ir.blocks.size() && cur < g.blocks.size();) {
                        if (cur == d.block || g.dominates(cur, d.block))
                            break;
                        if (ir.blocks[cur].preds.size() == 1) {
                            const BlockId pb = ir.blocks[cur].preds[0];
                            if (fwd_cbranch_edge(ir, g, pb, cur, ec, es))
                                arm_guards.push_back({ec, es});
                        }
                        const BlockId idom = g.blocks[cur].idom;
                        if (idom == cur || idom >= ir.blocks.size())
                            break;
                        cur = idom;
                    }
                }
                bool feasible = true;
                for (auto it = arm_guards.rbegin(); feasible && it != arm_guards.rend(); ++it)
                    feasible = need_add_lit(ir, g, ne, it->first, it->second);
                if (!feasible)
                    continue;
            }
            out.push_back({d.extra[k], std::move(ne)});
        }
    }

    Word1Fact eval_param(ValueId v, const IrInst& d) {
        if (std::find(active_params.begin(), active_params.end(), v) != active_params.end())
            return Word1Fact::top(v);
        int fn_idx = -1;
        for (size_t i = 0; i < ir.outlined.size(); i++) {
            const auto& bs = ir.outlined[i].blocks;
            if (std::find(bs.begin(), bs.end(), d.block) != bs.end()) {
                fn_idx = int(i);
                break;
            }
        }
        if (fn_idx < 0)
            return Word1Fact::top(v);
        const uint32_t pidx = uint32_t(d.imm);
        active_params.push_back(v);
        Need empty;
        Word1Fact acc = Word1Fact::bottom();
        bool any_call = false;
        auto scan_block = [&](BlockId b) {
            if (b >= ir.blocks.size())
                return;
            for (ValueId cid : ir.blocks[b].body) {
                const IrInst& c = ir.insts[cid];
                if ((c.flags & IF_Dead) || c.op != Op::Call || int(c.imm) != fn_idx)
                    continue;
                any_call = true;
                if (pidx >= c.extra.size()) {
                    acc = Word1Fact::top(v);
                    return;
                }
                acc = Word1Fact::join(acc, eval(c.extra[pidx], empty, false));
                if (!acc.empty && acc.cls_mask == kClassAll && acc.bits == KnownBits32::unknown() && !acc.fmt_source)
                    return;
            }
        };
        for (BlockId b : ir.rpo)
            if (!ir.blocks[b].dead)
                scan_block(b);
        for (const OutlinedFn& fn : ir.outlined)
            for (BlockId b : fn.blocks)
                scan_block(b);
        active_params.pop_back();
        return any_call ? acc : Word1Fact::top(v);
    }

    Word1Fact eval_read_lane(ValueId v, const IrInst& d, const Need& need) {
        uint32_t n = 0;
        if (!eval_const_u32(d.args[1], need, n))
            return Word1Fact::top(v);
        n &= uint32_t(ir.wave - 1);
        std::vector<ValueId> writes, work{d.args[0]}, seen;
        while (!work.empty()) {
            const ValueId x = work.back();
            work.pop_back();
            if (!x || x >= ir.insts.size() || std::find(seen.begin(), seen.end(), x) != seen.end())
                continue;
            seen.push_back(x);
            if (seen.size() > 64)
                return Word1Fact::top(v);
            const IrInst& w = ir.insts[x];
            uint32_t wn = 0;
            if (w.op == Op::WriteLane && ir.is_const32(w.args[2], wn) && (wn & uint32_t(ir.wave - 1)) == n)
                writes.push_back(w.args[1]);
            else if (w.op == Op::WriteLane || w.op == Op::Copy)
                work.push_back(w.args[0]);
            else if (w.op == Op::LaneSelect)
                work.push_back(w.args[2]);
            else if (w.op == Op::Phi)
                for (size_t k = 0; k + 1 < w.extra.size(); k += 2)
                    work.push_back(w.extra[k]);
            else
                return Word1Fact::top(v);
        }
        if (writes.empty())
            return Word1Fact::top(v);
        Need empty;
        empty.indep_mask_any = need.indep_mask_any;
        empty.indep_per_lane = need.indep_per_lane;
        Word1Fact acc = Word1Fact::bottom();
        for (ValueId w : writes)
            acc = Word1Fact::join(acc, eval(w, empty, false));
        return acc;
    }

    Word1Fact eval(ValueId v, const Need& need, bool use_memo) {
        if (!v || v >= ir.insts.size())
            return Word1Fact::top(0);
        const IrInst& d = ir.insts[v];
        if (d.op == Op::Const32)
            return Word1Fact::from_const(uint32_t(d.imm));
        if (d.ty == Ty::U32 && d.umin == d.umax)
            return Word1Fact::from_const(d.umin);

        for (auto it = active_phis.rbegin(); it != active_phis.rend(); ++it) {
            if (it->id == v) {
                it->referenced = true;
                return it->state;
            }
        }
        if (use_memo && active_phis.empty()) {
            if (const auto it = base_memo.find(v); it != base_memo.end())
                return it->second;
        }
        if (budget == 0)
            return Word1Fact::top(v);
        budget--;

        auto finish = [&](Word1Fact r) {
            if (use_memo && active_phis.empty())
                base_memo[v] = r;
            return r;
        };

        switch (d.op) {
        case Op::Copy:
        case Op::ReadFirstLane:
            return finish(eval(d.args[0], need, use_memo));
        case Op::Bitcast:
            if (d.args[0] && d.args[0] < ir.insts.size()) {
                const Ty st = ir.insts[d.args[0]].ty;
                if ((d.ty == Ty::U32 && st == Ty::F32) || (d.ty == Ty::F32 && st == Ty::U32))
                    return finish(eval(d.args[0], need, use_memo));
            }
            return finish(Word1Fact::top(v));
        case Op::LaneSelect:
        case Op::Select: {
            if (need_implies(ir, g, need, d.args[0], true))
                return finish(eval(d.args[1], need, use_memo));
            if (need_implies(ir, g, need, d.args[0], false))
                return finish(eval(d.args[2], need, use_memo));
            Word1Fact acc = Word1Fact::bottom();
            Need nt = need;
            if (need_add_lit(ir, g, nt, d.args[0], true))
                acc = Word1Fact::join(acc, eval(d.args[1], nt, false));
            Need nf = need;
            if (need_add_lit(ir, g, nf, d.args[0], false))
                acc = Word1Fact::join(acc, eval(d.args[2], nf, false));
            return finish(acc);
        }
        case Op::Phi: {
            if (d.extra.empty())
                return finish(Word1Fact::top(v));
            Need cur_need = need;
            const bool retreating = phi_has_retreating(g, d);
            if (retreating) {
                bool dropped = false;
                cur_need = restrict_need_to_header(ir, g, cur_need, d.block, dropped);
            }
            std::vector<std::pair<ValueId, Need>> arms;
            phi_arms(d, cur_need, arms);
            if (arms.empty())
                return finish(Word1Fact::bottom());
            if (!retreating) {
                Word1Fact acc = Word1Fact::bottom();
                for (const auto& [av, an] : arms)
                    acc = Word1Fact::join(acc, eval(av, an, false));
                return finish(acc);
            }
            // Sound bounded Kleene fixed-point over cyclic Phi: starting from bottom, iterate until
            // `next == state` (proven post-fixed point) or widen to top after 4 rounds.
            const size_t idx = active_phis.size();
            active_phis.push_back({v, Word1Fact::bottom(), false});
            Word1Fact result = Word1Fact::top(v);
            bool converged = false;
            for (int iter = 0; iter < 4; iter++) {
                active_phis[idx].referenced = false;
                Word1Fact next = Word1Fact::bottom();
                for (const auto& [av, an] : arms)
                    next = Word1Fact::join(next, eval(av, an, false));
                if (!active_phis[idx].referenced || next == active_phis[idx].state) {
                    result = next;
                    converged = true;
                    break;
                }
                active_phis[idx].state = next;
            }
            active_phis.pop_back();
            return finish(converged ? result : Word1Fact::top(v));
        }
        case Op::ReadLane:
            return finish(eval_read_lane(v, d, need));
        case Op::Param:
            return finish(eval_param(v, d));
        case Op::Extract: {
            Word1Fact f = Word1Fact::top(v);
            if (!root_facts.empty()) {
                const mem::RootWord rw = mem::extract_root_word(ir, v);
                uint16_t dw = RootImageClassFact::kAnyRootDword;
                if (extract_unique_root_dword(ir, rw, dw) &&
                    slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw)) {
                    const uint8_t mask = lookup_root_image_class_mask(root_facts, uint8_t(rw.blk), rw.val, dw);
                    if (mask != kClassAll)
                        f.refine_class_mask(mask);
                }
            }
            return finish(f);
        }
        case Op::Undef:
            return finish(Word1Fact::top(v));
        default:
            break;
        }

        if (d.ty != Ty::U32)
            return finish(Word1Fact::top(v));

        auto bin_and = [&](const Word1Fact& a, const Word1Fact& b) -> Word1Fact {
            if (a.empty || b.empty)
                return Word1Fact::bottom();
            Word1Fact out = Word1Fact::from_bits(KnownBits32::bit_and(a.bits, b.bits));
            if (out.empty)
                return out;
            if ((b.bits.one & kFmtMask) == kFmtMask) {
                out.cls_mask &= a.cls_mask;
                out.fmt_source = a.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_and(a.cls_bits[k], b.bits);
            } else if ((a.bits.one & kFmtMask) == kFmtMask) {
                out.cls_mask &= b.cls_mask;
                out.fmt_source = b.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_and(a.bits, b.cls_bits[k]);
            }
            out.empty = out.cls_mask == 0;
            return out;
        };
        auto bin_or = [&](const Word1Fact& a, const Word1Fact& b) -> Word1Fact {
            if (a.empty || b.empty)
                return Word1Fact::bottom();
            Word1Fact out = Word1Fact::from_bits(KnownBits32::bit_or(a.bits, b.bits));
            if (out.empty)
                return out;
            if ((b.bits.zero & kFmtMask) == kFmtMask) {
                out.cls_mask &= a.cls_mask;
                out.fmt_source = a.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_or(a.cls_bits[k], b.bits);
            } else if ((a.bits.zero & kFmtMask) == kFmtMask) {
                out.cls_mask &= b.cls_mask;
                out.fmt_source = b.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_or(a.bits, b.cls_bits[k]);
            }
            out.empty = out.cls_mask == 0;
            return out;
        };
        auto bin_xor = [&](const Word1Fact& a, const Word1Fact& b) -> Word1Fact {
            if (a.empty || b.empty)
                return Word1Fact::bottom();
            Word1Fact out = Word1Fact::from_bits(KnownBits32::bit_xor(a.bits, b.bits));
            if (out.empty)
                return out;
            if ((b.bits.zero & kFmtMask) == kFmtMask) {
                out.cls_mask &= a.cls_mask;
                out.fmt_source = a.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_xor(a.cls_bits[k], b.bits);
            } else if ((a.bits.zero & kFmtMask) == kFmtMask) {
                out.cls_mask &= b.cls_mask;
                out.fmt_source = b.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_xor(a.bits, b.cls_bits[k]);
            }
            out.empty = out.cls_mask == 0;
            return out;
        };
        auto un_not = [&](const Word1Fact& a) -> Word1Fact {
            if (a.empty)
                return Word1Fact::bottom();
            return Word1Fact::from_bits(KnownBits32::bit_not(a.bits));
        };
        auto bin_add = [&](const Word1Fact& a, const Word1Fact& b) -> Word1Fact {
            if (a.empty || b.empty)
                return Word1Fact::bottom();
            Word1Fact out = Word1Fact::from_bits(KnownBits32::add(a.bits, b.bits));
            if (out.empty)
                return out;
            if (add_preserves_fmt_bits(a.bits, b.bits)) {
                out.cls_mask &= a.cls_mask;
                out.fmt_source = a.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::add(a.cls_bits[k], b.bits);
            } else if (add_preserves_fmt_bits(b.bits, a.bits)) {
                out.cls_mask &= b.cls_mask;
                out.fmt_source = b.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::add(a.bits, b.cls_bits[k]);
            }
            out.empty = out.cls_mask == 0;
            return out;
        };
        auto shl_op = [&](const Word1Fact& a, const Word1Fact& sh) -> Word1Fact {
            if (a.empty || sh.empty)
                return Word1Fact::bottom();
            uint32_t s = 0;
            if (!sh.bits.is_constant(s))
                return Word1Fact::top(v);
            if ((s & 31u) == 0)
                return a;
            return Word1Fact::from_bits(KnownBits32::shl_const(a.bits, s));
        };

        switch (d.op) {
        case Op::IAnd:
            return finish(bin_and(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)));
        case Op::IOr:
            return finish(bin_or(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)));
        case Op::IOr3:
            return finish(bin_or(bin_or(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                 eval(d.args[2], need, use_memo)));
        case Op::IAndOr:
            return finish(bin_or(bin_and(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                 eval(d.args[2], need, use_memo)));
        case Op::IAndN2:
            return finish(bin_and(eval(d.args[0], need, use_memo), un_not(eval(d.args[1], need, use_memo))));
        case Op::IOrN2:
            return finish(bin_or(eval(d.args[0], need, use_memo), un_not(eval(d.args[1], need, use_memo))));
        case Op::INot:
            return finish(un_not(eval(d.args[0], need, use_memo)));
        case Op::IXor:
            return finish(bin_xor(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)));
        case Op::IXnor:
            return finish(un_not(bin_xor(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo))));
        case Op::IBfi: {
            const Word1Fact mf = eval(d.args[0], need, use_memo);
            const Word1Fact tf = eval(d.args[1], need, use_memo);
            const Word1Fact ff = eval(d.args[2], need, use_memo);
            if (mf.empty || tf.empty || ff.empty)
                return finish(Word1Fact::bottom());
            Word1Fact out = Word1Fact::from_bits(KnownBits32::bit_bfi(mf.bits, tf.bits, ff.bits));
            if (out.empty)
                return finish(out);
            if ((mf.bits.one & kFmtMask) == kFmtMask) {
                out.cls_mask &= tf.cls_mask;
                out.fmt_source = tf.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_bfi(mf.bits, tf.cls_bits[k], ff.bits);
            } else if ((mf.bits.zero & kFmtMask) == kFmtMask) {
                out.cls_mask &= ff.cls_mask;
                out.fmt_source = ff.fmt_source;
                for (int k = 0; k < 3; k++)
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = KnownBits32::bit_bfi(mf.bits, tf.bits, ff.cls_bits[k]);
            }
            out.empty = out.cls_mask == 0;
            return finish(out);
        }
        case Op::IBitset0:
        case Op::IBitset1: {
            const Word1Fact af = eval(d.args[0], need, use_memo);
            const Word1Fact bf = eval(d.args[1], need, use_memo);
            if (af.empty || bf.empty)
                return finish(Word1Fact::bottom());
            uint32_t bit = 0;
            if (!bf.bits.is_constant(bit)) {
                const KnownBits32 kb =
                    d.op == Op::IBitset0 ? KnownBits32{af.bits.zero, 0u} : KnownBits32{0u, af.bits.one};
                return finish(Word1Fact::from_bits(kb));
            }
            const uint32_t s = bit & 31u;
            const uint32_t mbit = 1u << s;
            const KnownBits32 kb = d.op == Op::IBitset0 ? KnownBits32{af.bits.zero | mbit, af.bits.one & ~mbit}
                                                        : KnownBits32{af.bits.zero & ~mbit, af.bits.one | mbit};
            if (s < kFmtShift || s >= kFmtShift + kFmtWidth) {
                Word1Fact out = af;
                out.bits = kb;
                for (int k = 0; k < 3; k++) {
                    if ((out.cls_mask >> k) & 1u)
                        out.cls_bits[k] = d.op == Op::IBitset0
                                              ? KnownBits32{af.cls_bits[k].zero | mbit, af.cls_bits[k].one & ~mbit}
                                              : KnownBits32{af.cls_bits[k].zero & ~mbit, af.cls_bits[k].one | mbit};
                }
                return finish(out);
            }
            return finish(Word1Fact::from_bits(kb));
        }
        case Op::IShl:
            return finish(shl_op(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)));
        case Op::ILShr:
        case Op::IAShr: {
            const Word1Fact af = eval(d.args[0], need, use_memo);
            const Word1Fact sf = eval(d.args[1], need, use_memo);
            if (af.empty || sf.empty)
                return finish(Word1Fact::bottom());
            uint32_t s = 0;
            if (!sf.bits.is_constant(s))
                return finish(Word1Fact::top(v));
            if ((s & 31u) == 0)
                return finish(af);
            return finish(Word1Fact::from_bits(d.op == Op::ILShr ? KnownBits32::lshr_const(af.bits, s)
                                                                 : KnownBits32::ashr_const(af.bits, s)));
        }
        case Op::ILshlOr:
            return finish(bin_or(shl_op(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                 eval(d.args[2], need, use_memo)));
        case Op::IBfeU:
        case Op::IBfeS: {
            const Word1Fact vf = eval(d.args[0], need, use_memo);
            const Word1Fact of = eval(d.args[1], need, use_memo);
            const Word1Fact wf = eval(d.args[2], need, use_memo);
            if (vf.empty || of.empty || wf.empty)
                return finish(Word1Fact::bottom());
            uint32_t off = 0, w = 0;
            if (!of.bits.is_constant(off) || !wf.bits.is_constant(w))
                return finish(Word1Fact::top(v));
            return finish(Word1Fact::from_bits(KnownBits32::bfe_const(vf.bits, off, w, d.op == Op::IBfeS)));
        }
        case Op::IAlignBit:
        case Op::IAlignByte: {
            const Word1Fact hf = eval(d.args[0], need, use_memo);
            const Word1Fact lf = eval(d.args[1], need, use_memo);
            const Word1Fact sf = eval(d.args[2], need, use_memo);
            if (hf.empty || lf.empty || sf.empty)
                return finish(Word1Fact::bottom());
            uint32_t s = 0;
            if (!sf.bits.is_constant(s))
                return finish(Word1Fact::top(v));
            const uint32_t shift = d.op == Op::IAlignByte ? ((s & 3u) * 8u) : (s & 31u);
            if (shift == 0)
                return finish(lf);
            return finish(Word1Fact::from_bits(KnownBits32::align_bit_const(hf.bits, lf.bits, shift)));
        }
        case Op::IBfRev: {
            const Word1Fact af = eval(d.args[0], need, use_memo);
            if (af.empty)
                return finish(Word1Fact::bottom());
            return finish(Word1Fact::from_bits(KnownBits32::bfrev(af.bits)));
        }
        case Op::IAdd:
            return finish(bin_add(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)));
        case Op::ISub: {
            const Word1Fact af = eval(d.args[0], need, use_memo);
            const Word1Fact bf = eval(d.args[1], need, use_memo);
            if (af.empty || bf.empty)
                return finish(Word1Fact::bottom());
            uint32_t bc = 0;
            if (bf.bits.is_constant(bc) && bc == 0)
                return finish(af);
            return finish(Word1Fact::from_bits(KnownBits32::sub(af.bits, bf.bits)));
        }
        case Op::IAdd3:
            return finish(bin_add(bin_add(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                  eval(d.args[2], need, use_memo)));
        case Op::ILshlAdd:
            return finish(bin_add(shl_op(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                  eval(d.args[2], need, use_memo)));
        case Op::IAddLshl:
            return finish(shl_op(bin_add(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                 eval(d.args[2], need, use_memo)));
        case Op::IXad:
            return finish(bin_add(bin_xor(eval(d.args[0], need, use_memo), eval(d.args[1], need, use_memo)),
                                  eval(d.args[2], need, use_memo)));
        default:
            break;
        }

        if (d.op >= Op::IAdd && d.op <= Op::IXad) {
            uint32_t a[4] = {};
            bool all_c = true;
            for (int k = 0; k < 4 && d.args[k]; k++) {
                const Word1Fact fk = eval(d.args[k], need, use_memo);
                if (fk.empty)
                    return finish(Word1Fact::bottom());
                if (!fk.bits.is_constant(a[k])) {
                    all_c = false;
                    break;
                }
            }
            uint32_t r = 0;
            if (all_c && eval_u32(d.op, a, r))
                return finish(Word1Fact::from_const(r));
        }
        return finish(Word1Fact::top(v));
    }
};

// Refines `fact` for `word1_ir` using dominating CondBranch ICmp guards (exact word, masked bits, or 9-bit format).
void refine_word1_from_dom_guards(const IrModule& ir, const std::vector<std::pair<ValueId, bool>>& dom_guards,
                                  ValueId word1_ir, Word1Fact& fact) {
    if (fact.empty || dom_guards.empty())
        return;
    const ValueId canon_w1 = strip_word_wrappers(ir, word1_ir);
    const ValueId canon_src = fact.fmt_source ? strip_word_wrappers(ir, fact.fmt_source) : 0;
    auto matches_target = [&](ValueId x) { return x && (x == canon_w1 || (canon_src && x == canon_src)); };
    for (const auto& [raw_cond, raw_sign] : dom_guards) {
        ValueId cv = raw_cond;
        bool sign = raw_sign;
        for (int k = 0; k < 8 && cv && cv < ir.insts.size(); k++) {
            const IrInst& ci = ir.insts[cv];
            if (ci.op == Op::Copy || ci.op == Op::MaskLaneBit || ci.op == Op::MaskFromLane)
                cv = ci.args[0];
            else if (ci.op == Op::LNot || ci.op == Op::MaskNot) {
                sign = !sign;
                cv = ci.args[0];
            } else
                break;
        }
        if (!cv || cv >= ir.insts.size() || ir.insts[cv].op != Op::ICmp)
            continue;
        const IrInst& cmp = ir.insts[cv];
        const bool is_signed = (cmp.sub >> 4 & 1u) != 0;
        CmpPred pred = CmpPred(cmp.sub & 0xfu);
        if (!sign)
            pred = negate_cmp_pred(pred);
        ValueId lhs = strip_word_wrappers(ir, cmp.args[0]);
        ValueId rhs = strip_word_wrappers(ir, cmp.args[1]);
        uint32_t cval = 0;
        if (const_u32(ir, rhs, cval)) {
            // lhs pred cval
        } else if (const_u32(ir, lhs, cval)) {
            std::swap(lhs, rhs);
            pred = flip_cmp_pred(pred);
        } else {
            continue;
        }
        // 1. Exact equality on word1 itself (`word1 == C`)
        if (pred == CmpPred::EQ && matches_target(lhs)) {
            fact.refine_bits(KnownBits32::constant(cval));
            continue;
        }
        // 2. Masked equality `(word1 & M) == C` and single-bit non-zero test `(word1 & (1 << b)) != 0`
        if ((pred == CmpPred::EQ || (pred == CmpPred::NE && cval == 0u)) && lhs && lhs < ir.insts.size() &&
            ir.insts[lhs].op == Op::IAnd) {
            const IrInst& ai = ir.insts[lhs];
            uint32_t mval = 0;
            ValueId base = 0;
            if (const_u32(ir, ai.args[1], mval))
                base = strip_word_wrappers(ir, ai.args[0]);
            else if (const_u32(ir, ai.args[0], mval))
                base = strip_word_wrappers(ir, ai.args[1]);
            if (matches_target(base)) {
                if (pred == CmpPred::EQ) {
                    if ((cval & ~mval) != 0)
                        fact = Word1Fact::bottom();
                    else
                        fact.refine_bits({mval & ~cval, mval & cval});
                    continue;
                }
                if (std::popcount(mval) == 1) {
                    fact.refine_bits({0u, mval});
                    continue;
                }
            }
        }
        // 3. Unsigned comparison on extracted 9-bit format field `fmt(word1) op C`
        ValueId fmt_src = 0;
        if (!is_signed && match_fmt_extract(ir, lhs, fmt_src) && matches_target(fmt_src)) {
            switch (pred) {
            case CmpPred::EQ:
                if (cval > kFmtFieldMask)
                    fact = Word1Fact::bottom();
                else
                    fact.refine_bits({((~cval) & kFmtFieldMask) << kFmtShift, (cval & kFmtFieldMask) << kFmtShift});
                break;
            case CmpPred::LT:
                fact.refine_class_mask(cval == 0 ? 0 : class_mask_from_range(0, cval - 1u));
                break;
            case CmpPred::LE:
                fact.refine_class_mask(class_mask_from_range(0, cval));
                break;
            case CmpPred::GT:
                fact.refine_class_mask(cval >= kFmtFieldMask ? 0 : class_mask_from_range(cval + 1u, kFmtFieldMask));
                break;
            case CmpPred::GE:
                fact.refine_class_mask(cval > kFmtFieldMask ? 0 : class_mask_from_range(cval, kFmtFieldMask));
                break;
            default:
                break;
            }
        }
    }
}

namespace {

thread_local std::vector<RootImageClassFact> g_test_root_image_classes;

constexpr const char* kCtxRootImageClassesKey = "image.root_class_facts";
constexpr const char* kCtxRootImageMetaKey = "image.root_image_meta_facts";

uint32_t pack_root_fact(const RootImageClassFact& f) {
    return uint32_t(f.root_table) | (uint32_t(f.class_mask & kClassAll) << 8) | (uint32_t(f.byte_offset) << 16);
}

RootImageClassFact unpack_root_fact(uint32_t w) {
    return {uint8_t(w & 0xffu), uint16_t(w >> 16), uint8_t((w >> 8) & 0xffu)};
}

} // namespace

void set_root_image_classes_for_test(std::span<const RootImageClassFact> facts) {
    g_test_root_image_classes.assign(facts.begin(), facts.end());
}

std::span<const RootImageClassFact> active_root_image_classes_for_test() {
    return g_test_root_image_classes;
}

ScopedRootImageClassFacts::ScopedRootImageClassFacts(std::span<const RootImageClassFact> facts)
    : prev_(g_test_root_image_classes) {
    g_test_root_image_classes.assign(facts.begin(), facts.end());
}

ScopedRootImageClassFacts::~ScopedRootImageClassFacts() {
    g_test_root_image_classes = std::move(prev_);
}

void set_root_image_classes(SpvEmitCtx& ctx, std::span<const RootImageClassFact> facts) {
    std::vector<uint32_t>& dst = ctx.writer_vec_cache[kCtxRootImageClassesKey];
    dst.clear();
    dst.reserve(facts.size() * 2u);
    for (const RootImageClassFact& f : facts) {
        dst.push_back(pack_root_fact(f));
        dst.push_back(uint32_t(f.root_dword));
    }
}

std::span<const RootImageClassFact> active_root_image_classes(const SpvEmitCtx& ctx,
                                                              std::vector<RootImageClassFact>& scratch) {
    if (const auto it = ctx.writer_vec_cache.find(kCtxRootImageClassesKey);
        it != ctx.writer_vec_cache.end() && it->second.size() >= 2u && (it->second.size() & 1u) == 0u) {
        scratch.clear();
        scratch.reserve(it->second.size() / 2u);
        for (size_t i = 0; i + 1 < it->second.size(); i += 2) {
            RootImageClassFact f = unpack_root_fact(it->second[i]);
            f.root_dword = uint16_t(it->second[i + 1] & 0xffffu);
            scratch.push_back(f);
        }
        return scratch;
    }
    return g_test_root_image_classes;
}

void set_root_image_meta(SpvEmitCtx& ctx, std::span<const RootImageMetaFact> facts) {
    std::vector<uint32_t>& dst = ctx.writer_vec_cache[kCtxRootImageMetaKey];
    dst.clear();
    const std::vector<RootImageMetaFact> canon = canonicalize_root_image_meta(facts);
    dst.reserve(canon.size() * 2u);
    for (const RootImageMetaFact& f : canon) {
        dst.push_back(uint32_t(f.root_table) | (uint32_t(f.field_mask) << 8) | (uint32_t(f.byte_offset) << 16));
        dst.push_back(uint32_t(f.root_dword) | (uint32_t(f.is_cube_array ? 1u : 0u) << 16) |
                      (uint32_t(f.desc_type) << 24));
    }
}

bool has_active_root_image_meta(const SpvEmitCtx& ctx) {
    if (ctx.ir.compute_shell)
        return false;
    const auto it = ctx.writer_vec_cache.find(kCtxRootImageMetaKey);
    return it != ctx.writer_vec_cache.end() && it->second.size() >= 2u && (it->second.size() & 1u) == 0u;
}

std::span<const RootImageMetaFact> active_root_image_meta(const SpvEmitCtx& ctx,
                                                          std::vector<RootImageMetaFact>& scratch) {
    scratch.clear();
    if (ctx.ir.compute_shell)
        return {};
    const auto it = ctx.writer_vec_cache.find(kCtxRootImageMetaKey);
    if (it == ctx.writer_vec_cache.end() || it->second.size() < 2u || (it->second.size() & 1u) != 0u)
        return {};
    const auto& src = it->second;
    scratch.reserve(src.size() / 2u);
    for (size_t i = 0; i + 1 < src.size(); i += 2) {
        RootImageMetaFact f;
        f.root_table = uint8_t(src[i] & 0xffu);
        f.field_mask = uint8_t((src[i] >> 8) & 0xffu);
        f.byte_offset = uint16_t(src[i] >> 16);
        f.root_dword = uint16_t(src[i + 1] & 0xffffu);
        f.is_cube_array = ((src[i + 1] >> 16) & 1u) != 0u;
        f.desc_type = uint8_t((src[i + 1] >> 24) & 0xffu);
        scratch.push_back(f);
    }
    return scratch;
}

Word1Fact word1_fact(const WordScope& sc, const IrInst& target, ValueId word1_ir) {
    if (!word1_ir || word1_ir >= sc.ir.insts.size())
        return Word1Fact::top(0);
    if (uint32_t cval = 0; sc.ir.is_const32(word1_ir, cval))
        return Word1Fact::from_const(cval);
    const Cfg& g = active_cfg_for(sc, target.block);
    Need init_need;
    std::vector<std::pair<ValueId, bool>> dom_guards;
    if (!build_init_need(sc, g, target, init_need, dom_guards))
        return Word1Fact::bottom();
    Word1Eval ev(sc.ir, g, sc.root_classes);
    Word1Fact fact = ev.eval(word1_ir, init_need, true);
    refine_word1_from_dom_guards(sc.ir, dom_guards, word1_ir, fact);
    return fact;
}

std::string canonical_word1_key(const IrModule& ir, ValueId word1_ir, const Word1Fact& fact) {
    const ValueId src = strip_word_wrappers(ir, fact.fmt_source ? fact.fmt_source : word1_ir);
    if (!src || src >= ir.insts.size())
        return {};
    if (!ir.compute_shell) {
        const mem::RootWord rw = mem::extract_root_word(ir, src);
        if (rw.kind == mem::RootWord::Ubo || rw.kind == mem::RootWord::RootArg)
            return "rw:" + mem::root_word_key(rw);
    }
    return "ssa:" + std::to_string(src);
}

int infer_cube_array(const WordScope& sc, const IrInst& ins, ValueId word4_ir,
                     std::span<const RootImageMetaFact> meta_facts) {
    const IrModule& ir = sc.ir;
    if (!word4_ir || word4_ir >= ir.insts.size())
        return -1;
    const Cfg& g = active_cfg_for(sc, ins.block);
    Need init_need;
    std::vector<std::pair<ValueId, bool>> dom_guards;
    if (!build_init_need(sc, g, ins, init_need, dom_guards))
        return -1;
    Word1Eval ev(ir, g);
    uint32_t step_budget = 64;
    std::vector<ValueId> seen_phi;
    std::vector<ValueId> seen_param;
    // Returns 2-bit mask: bit 0 = non-arrayed possible, bit 1 = arrayed possible (3 = both/dynamic).
    auto eval_mask = [&](auto&& self, ValueId v, const Need& need) -> uint8_t {
        if (!v || v >= ir.insts.size() || step_budget == 0)
            return 3u;
        step_budget--;
        const IrInst& d = ir.insts[v];
        if (d.op == Op::Copy || d.op == Op::ReadFirstLane ||
            (d.op == Op::Bitcast && d.args[0] &&
             ((d.ty == Ty::U32 && ir.insts[d.args[0]].ty == Ty::F32) ||
              (d.ty == Ty::F32 && ir.insts[d.args[0]].ty == Ty::U32))))
            return self(self, d.args[0], need);
        if (d.op == Op::Select || d.op == Op::LaneSelect) {
            if (need_implies(ir, g, need, d.args[0], true))
                return self(self, d.args[1], need);
            if (need_implies(ir, g, need, d.args[0], false))
                return self(self, d.args[2], need);
            uint8_t m = 0;
            Need nt = need;
            if (need_add_lit(ir, g, nt, d.args[0], true))
                m |= self(self, d.args[1], nt);
            Need nf = need;
            if (m != 3u && need_add_lit(ir, g, nf, d.args[0], false))
                m |= self(self, d.args[2], nf);
            return m;
        }
        if (d.op == Op::Phi && !d.extra.empty() && !phi_has_retreating(g, d) &&
            std::find(seen_phi.begin(), seen_phi.end(), v) == seen_phi.end()) {
            seen_phi.push_back(v);
            std::vector<std::pair<ValueId, Need>> arms;
            ev.phi_arms(d, need, arms);
            uint8_t m = 0;
            for (const auto& [av, an] : arms) {
                m |= self(self, av, an);
                if (m == 3u)
                    break;
            }
            seen_phi.pop_back();
            return m;
        }
        if (!meta_facts.empty() && d.op == Op::Param &&
            std::find(seen_param.begin(), seen_param.end(), v) == seen_param.end()) {
            int fn_idx = -1;
            for (size_t i = 0; i < ir.outlined.size(); ++i) {
                const auto& bs = ir.outlined[i].blocks;
                if (std::find(bs.begin(), bs.end(), d.block) != bs.end()) {
                    fn_idx = int(i);
                    break;
                }
            }
            if (fn_idx >= 0) {
                const uint32_t pidx = uint32_t(d.imm);
                seen_param.push_back(v);
                Need empty;
                uint8_t m = 0;
                bool any_call = false;
                auto scan_calls = [&](BlockId cb) {
                    if (m == 3u || cb >= ir.blocks.size())
                        return;
                    for (ValueId cid : ir.blocks[cb].body) {
                        const IrInst& c = ir.insts[cid];
                        if ((c.flags & IF_Dead) || c.op != Op::Call || int(c.imm) != fn_idx)
                            continue;
                        any_call = true;
                        if (pidx >= c.extra.size()) {
                            m = 3u;
                            return;
                        }
                        m |= self(self, c.extra[pidx], empty);
                        if (m == 3u)
                            return;
                    }
                };
                for (BlockId cb : ir.rpo)
                    if (cb < ir.blocks.size() && !ir.blocks[cb].dead)
                        scan_calls(cb);
                for (const OutlinedFn& fn : ir.outlined)
                    for (BlockId cb : fn.blocks)
                        scan_calls(cb);
                seen_param.pop_back();
                return any_call ? m : 3u;
            }
        }
        if (!meta_facts.empty() && d.op == Op::Extract) {
            const mem::RootWord rw = mem::extract_root_word(ir, v);
            uint16_t dw = RootImageMetaFact::kAnyRootDword;
            if (extract_unique_root_dword(ir, rw, dw) && rw.val >= 16u &&
                slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw)) {
                const uint32_t slot_off = rw.val - 16u;
                const RootImageMetaFact f = lookup_root_image_meta(meta_facts, uint8_t(rw.blk), slot_off, dw);
                if (f.field_mask & kImgMetaCubeArray)
                    return f.is_cube_array ? 2u : 1u;
            }
        }
        const Word1Fact f = ev.eval(v, need, false);
        if (f.empty)
            return 0u;
        const int st = cube_array_from_known_bits(f.bits);
        return st == 0 ? 1u : st == 1 ? 2u : 3u;
    };
    const uint8_t mask = eval_mask(eval_mask, word4_ir, init_need);
    return mask == 1u ? 0 : mask == 2u ? 1 : -1;
}

int infer_resinfo_null_fmt(const WordScope& sc, const IrInst& ins, ValueId word1_ir) {
    const IrModule& ir = sc.ir;
    if (!word1_ir || word1_ir >= ir.insts.size())
        return -1;
    const Cfg& g = active_cfg_for(sc, ins.block);
    Need init_need;
    std::vector<std::pair<ValueId, bool>> dom_guards;
    if (!build_init_need(sc, g, ins, init_need, dom_guards))
        return -1;
    Word1Eval ev(ir, g);
    const Word1Fact f = ev.eval(word1_ir, init_need, true);
    return f.empty ? -1 : resinfo_null_fmt_state(f.bits);
}

uint16_t infer_resinfo_typ_mask(const WordScope& sc, const IrInst& ins, ValueId word3_ir,
                                std::span<const RootImageMetaFact> meta_facts) {
    const IrModule& ir = sc.ir;
    if (!word3_ir || word3_ir >= ir.insts.size())
        return 0xffffu;
    const Cfg& g = active_cfg_for(sc, ins.block);
    Need init_need;
    std::vector<std::pair<ValueId, bool>> dom_guards;
    if (!build_init_need(sc, g, ins, init_need, dom_guards))
        return 0xffffu;
    Word1Eval ev(ir, g);
    uint32_t step_budget = 64;
    std::vector<ValueId> seen_phi;
    std::vector<ValueId> seen_param;
    auto eval_tmask = [&](auto&& self, ValueId v, const Need& need) -> uint16_t {
        if (!v || v >= ir.insts.size() || step_budget == 0)
            return 0xffffu;
        step_budget--;
        const IrInst& d = ir.insts[v];
        if (d.op == Op::Copy || d.op == Op::ReadFirstLane ||
            (d.op == Op::Bitcast && d.args[0] &&
             ((d.ty == Ty::U32 && ir.insts[d.args[0]].ty == Ty::F32) ||
              (d.ty == Ty::F32 && ir.insts[d.args[0]].ty == Ty::U32))))
            return self(self, d.args[0], need);
        if (d.op == Op::Select || d.op == Op::LaneSelect) {
            if (need_implies(ir, g, need, d.args[0], true))
                return self(self, d.args[1], need);
            if (need_implies(ir, g, need, d.args[0], false))
                return self(self, d.args[2], need);
            uint16_t m = 0;
            Need nt = need;
            if (need_add_lit(ir, g, nt, d.args[0], true))
                m |= self(self, d.args[1], nt);
            Need nf = need;
            if (m != 0xffffu && need_add_lit(ir, g, nf, d.args[0], false))
                m |= self(self, d.args[2], nf);
            return m;
        }
        if (d.op == Op::Phi && !d.extra.empty() && !phi_has_retreating(g, d) &&
            std::find(seen_phi.begin(), seen_phi.end(), v) == seen_phi.end()) {
            seen_phi.push_back(v);
            std::vector<std::pair<ValueId, Need>> arms;
            ev.phi_arms(d, need, arms);
            uint16_t m = 0;
            for (const auto& [av, an] : arms) {
                m |= self(self, av, an);
                if (m == 0xffffu)
                    break;
            }
            seen_phi.pop_back();
            return m;
        }
        if (!meta_facts.empty() && d.op == Op::Param &&
            std::find(seen_param.begin(), seen_param.end(), v) == seen_param.end()) {
            int fn_idx = -1;
            for (size_t i = 0; i < ir.outlined.size(); ++i) {
                const auto& bs = ir.outlined[i].blocks;
                if (std::find(bs.begin(), bs.end(), d.block) != bs.end()) {
                    fn_idx = int(i);
                    break;
                }
            }
            if (fn_idx >= 0) {
                const uint32_t pidx = uint32_t(d.imm);
                seen_param.push_back(v);
                Need empty;
                uint16_t m = 0;
                bool any_call = false;
                auto scan_calls = [&](BlockId cb) {
                    if (m == 0xffffu || cb >= ir.blocks.size())
                        return;
                    for (ValueId cid : ir.blocks[cb].body) {
                        const IrInst& c = ir.insts[cid];
                        if ((c.flags & IF_Dead) || c.op != Op::Call || int(c.imm) != fn_idx)
                            continue;
                        any_call = true;
                        if (pidx >= c.extra.size()) {
                            m = 0xffffu;
                            return;
                        }
                        m |= self(self, c.extra[pidx], empty);
                        if (m == 0xffffu)
                            return;
                    }
                };
                for (BlockId cb : ir.rpo)
                    if (cb < ir.blocks.size() && !ir.blocks[cb].dead)
                        scan_calls(cb);
                for (const OutlinedFn& fn : ir.outlined)
                    for (BlockId cb : fn.blocks)
                        scan_calls(cb);
                seen_param.pop_back();
                return any_call ? m : uint16_t(0xffffu);
            }
        }
        if (!meta_facts.empty() && d.op == Op::Extract) {
            const mem::RootWord rw = mem::extract_root_word(ir, v);
            uint16_t dw = RootImageMetaFact::kAnyRootDword;
            if (extract_unique_root_dword(ir, rw, dw) && rw.val >= 12u &&
                slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw)) {
                const uint32_t slot_off = rw.val - 12u;
                const RootImageMetaFact f = lookup_root_image_meta(meta_facts, uint8_t(rw.blk), slot_off, dw);
                if ((f.field_mask & kImgMetaDescType) && f.desc_type < 16u)
                    return uint16_t(1u << f.desc_type);
            }
        }
        const Word1Fact f = ev.eval(v, need, false);
        return f.empty ? 0u : resinfo_typ_mask(f.bits);
    };
    const uint16_t m = eval_tmask(eval_tmask, word3_ir, init_need);
    return m ? m : uint16_t(0xffffu);
}

bool resolve_sampler_plan(const WordScope& sc, const IrInst& ins, const ValueId* samp,
                          IrModule::LowSamplerPlan& out_plan, std::string& err) {
    out_plan = {};
    const IrModule& ir = sc.ir;
    uint32_t w[4];
    bool all_const = true;
    for (int k = 0; k < 4; k++)
        all_const &= const_u32(ir, samp[k], w[k]);
    if (all_const) {
        out_plan.literals.push_back({{w[0], w[1], w[2], w[3]}});
        out_plan.loaded = false;
        return true;
    }
    auto is_trivial_load = [&](ValueId v) {
        for (int depth = 0; v && depth < 64; depth++) {
            const IrInst& d = ir.insts[v];
            if (d.op == Op::Copy || d.op == Op::ReadFirstLane ||
                (d.op == Op::Bitcast && ((d.ty == Ty::U32 && ir.insts[d.args[0]].ty == Ty::F32) ||
                                         (d.ty == Ty::F32 && ir.insts[d.args[0]].ty == Ty::U32)))) {
                v = d.args[0];
                continue;
            }
            return is_loaded_sampler_op(ir, d);
        }
        return false;
    };
    if (is_trivial_load(samp[0]) && is_trivial_load(samp[1]) && is_trivial_load(samp[2]) && is_trivial_load(samp[3])) {
        out_plan.loaded = true;
        return true;
    }
    std::vector<uint32_t> lits[4];
    bool loaded = false;
    Need init_need;
    std::vector<std::pair<ValueId, bool>> dom_guards;
    const Cfg& g = active_cfg_for(sc, ins.block);
    const bool live_sample = build_init_need(sc, g, ins, init_need, dom_guards);
    for (int k = 0; k < 4; k++) {
        std::vector<SamplerFrame> stack;
        uint32_t budget = 256;
        if (live_sample && !sampler_word(ir, g, samp[k], lits[k], loaded, stack, init_need, budget)) {
            err = "sampler words neither a literal nor one load (assembled or mixed: design 5.3)";
            return false;
        }
    }
    bool lit = false, whole = true;
    size_t tuples = 1;
    for (int k = 0; k < 4; k++) {
        lit |= !lits[k].empty();
        whole &= !lits[k].empty();
        tuples *= std::max<size_t>(1, lits[k].size());
    }
    if (!lit) {
        out_plan.loaded = true;
        return true;
    }
    bool idx_free = true;
    for (uint32_t w3 : lits[3])
        idx_free &= (w3 & 0xfff) == 0;
    if (!whole || tuples > 16 || (loaded && !idx_free)) {
        err = "sampler words neither a literal nor one load (assembled or mixed: design 5.3)";
        return false;
    }
    out_plan.loaded = loaded;
    out_plan.literals.reserve(tuples);
    for (size_t t = 0; t < tuples; t++) {
        IrModule::LowSamplerPlan::Words words;
        for (size_t k = 0, r = t; k < 4; r /= lits[k].size(), k++)
            words.w[k] = lits[k][r % lits[k].size()];
        out_plan.literals.push_back(words);
    }
    return true;
}

bool resolve_sample_const_offset(const IrModule& ir, const IrInst& ins, int32_t const_off[3], std::string& err) {
    uint32_t ov = 0;
    ValueId ow = ins.extra[0];
    while (ir.insts[ow].op == Op::Bitcast || ir.insts[ow].op == Op::Copy)
        ow = ir.insts[ow].args[0];
    if (const IrInst& w = ir.insts[ow]; w.op == Op::LaneSelect && lane_bit_implies(ir, ins.args[0], w.args[0]))
        ow = w.args[1];
    if (!const_u32(ir, ow, ov)) {
        err = "image_sample_o: a texel offset that is not a constant (an Offset from a register on a "
              "sample needs VK_KHR_maintenance8)";
        return false;
    }
    for (int k = 0; k < 3; k++) {
        const_off[k] = int32_t((ov >> (8 * k)) & 63u) - (((ov >> (8 * k)) & 32u) ? 64 : 0);
        if (const_off[k] < -8 || const_off[k] > 7) {
            err = "image_sample_o: a constant texel offset past -8..7, the range every device takes";
            return false;
        }
    }
    if (img_meta_dim(ins.imm) == 3) {
        err = "image_sample_o on a cube (SPIR-V has no offset for one)";
        return false;
    }
    return true;
}

// The index of a sampler loaded from memory, as it is. With Input::unwritten_sampler_faults, an invocation whose index
// is 0 (word 3 holds no host index: a sampler descriptor the host never wrote, which the heap's sampler 0 shows as a
// magenta border) records the instruction in the fault ring, and the layer stops naming the program and offset.
// Off by default: a compare and a branch on every sample through a loaded sampler.
uint32_t W::loaded_sampler(uint32_t index) {
    if (!ctx.opts.unwritten_sampler_faults)
        return index;
    const uint32_t zero = eq(index, c(0));
    branch(
        exec_all ? zero : land(zero, exec),
        [&] {
            emit_fault_record(ctx, c(ins.orig_pc), host::gfx::kFaultUnwrittenSampler);
            return std::vector<uint32_t>{};
        },
        [] { return std::vector<uint32_t>{}; });
    return index;
}

} // namespace xlat::ir::image
