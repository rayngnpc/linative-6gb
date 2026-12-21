// IR edit, skip-guard wrapping, seed-splitting, and R6 empty-half skip helpers for pass_regions (owner: ir-lds).
#include "pass_regions_internal.h"

#include "half_form.h"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::regions_detail {

namespace {
thread_local UseIndex* g_use_index = nullptr;

bool inst_uses_val(const IrInst& u, ValueId v) {
    if (u.op == Op::Phi) {
        for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
            if (u.extra[k] == v)
                return true;
        return false;
    }
    for (int k = 0; k < 4; k++)
        if (u.args[k] == v)
            return true;
    for (ValueId a : u.extra)
        if (a == v)
            return true;
    return false;
}
} // namespace

void UseIndex::add_use(ValueId v, ValueId user) {
    if (!v)
        return;
    if (v >= users.size())
        users.resize(size_t(v) + 1);
    auto& vec = users[v];
    if (vec.empty() || vec.back() != user)
        vec.push_back(user);
}

void UseIndex::record_inst(const IrModule& m, ValueId id) {
    if (!id || id >= m.insts.size())
        return;
    const IrInst& u = m.insts[id];
    if (u.flags & IF_Dead)
        return;
    if (u.op == Op::Phi) {
        for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
            add_use(u.extra[k], id);
        return;
    }
    for (int k = 0; k < 4; k++)
        add_use(u.args[k], id);
    for (ValueId a : u.extra)
        add_use(a, id);
}

void UseIndex::build(const IrModule& m) {
    users.assign(m.insts.size(), {});
    for (BlockId b = 0; b < m.blocks.size(); b++) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId pid : m.blocks[b].phis)
            record_inst(m, pid);
        for (ValueId vid : m.blocks[b].body)
            record_inst(m, vid);
        if (m.blocks[b].term)
            record_inst(m, m.blocks[b].term);
    }
}

ScopedUseIndex::ScopedUseIndex(const IrModule& m) : prev(g_use_index) {
    idx.build(m);
    g_use_index = &idx;
}

ScopedUseIndex::~ScopedUseIndex() {
    g_use_index = prev;
}

void use_index_add(ValueId v, ValueId user) {
    if (g_use_index)
        g_use_index->add_use(v, user);
}

void use_index_record(const IrModule& m, ValueId id) {
    if (g_use_index)
        g_use_index->record_inst(m, id);
}

bool is_hoisted_val(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Entry ||
           op == Op::MaskEntry || op == Op::Undef;
}

bool is_pure_gu_slice_op(const IrInst& u) {
    if (u.flags & (IF_Glc | IF_Dlc))
        return false;
    switch (u.op) {
    case Op::GetPc64:
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::UboLoad:
    case Op::Copy:
    case Op::Bitcast:
    case Op::Extract:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::Select:
        return true;
    default:
        return (u.op >= Op::IAdd && u.op <= Op::ICmp16) || (u.op >= Op::FAdd && u.op <= Op::CvtPkU8F32);
    }
}

BlockId new_block(IrModule& m) {
    const BlockId id = BlockId(m.blocks.size());
    m.blocks.emplace_back();
    m.blocks[id].id = id;
    return id;
}

ValueId emit_op(IrModule& m, BlockId b, Op op, Ty ty, std::array<ValueId, 4> a, uint64_t imm, uint32_t pc) {
    IrInst ins{};
    ins.op = op;
    ins.ty = ty;
    ins.block = b;
    for (int k = 0; k < 4; k++)
        ins.args[k] = a[k];
    ins.imm = imm;
    ins.orig_pc = pc;
    const ValueId id = ValueId(m.insts.size());
    m.insts.push_back(ins);
    if (op == Op::Phi)
        m.blocks[b].phis.push_back(id);
    else if (op == Op::Branch || op == Op::CondBranch || op == Op::Return)
        m.blocks[b].term = id;
    else
        m.blocks[b].body.push_back(id);
    use_index_record(m, id);
    return id;
}

ValueId emit_const(IrModule& m, Op op, Ty ty, uint64_t imm) {
    IrInst ins{};
    ins.op = op;
    ins.ty = ty;
    ins.block = 0;
    ins.imm = imm;
    const ValueId id = ValueId(m.insts.size());
    m.insts.push_back(ins);
    m.entry_values.push_back(id);
    return id;
}

ValueId emit_const_bool(IrModule& m, bool v) {
    return emit_const(m, Op::ConstBool, Ty::B1, v ? 1u : 0u);
}

ValueId emit_zero(IrModule& m, Ty ty) {
    switch (ty) {
    case Ty::B1:
        return emit_const(m, Op::ConstBool, Ty::B1, 0);
    case Ty::U64:
    case Ty::F64:
        return emit_const(m, Op::Const64, ty, 0);
    case Ty::Mask:
        return emit_const(m, Op::MaskConst, Ty::Mask, 0);
    default:
        return emit_const(m, Op::Const32, ty, 0);
    }
}

bool is_const_bool_val(const IrModule& m, ValueId v, bool& out) {
    if (!v || v >= m.insts.size())
        return false;
    if (m.insts[v].op == Op::ConstBool) {
        out = m.insts[v].imm != 0;
        return true;
    }
    return false;
}

// S-11: simplify LAnd(true, c) -> c, LAnd(false, c) -> false, LOr(false, c) -> c, LOr(true, c) -> true, etc.
ValueId emit_land(IrModule& m, BlockId b, ValueId a, ValueId c, uint32_t pc) {
    bool ca = false, cc = false;
    if (is_const_bool_val(m, a, ca))
        return ca ? c : a;
    if (is_const_bool_val(m, c, cc))
        return cc ? a : c;
    if (a == c)
        return a;
    return emit_op(m, b, Op::LAnd, Ty::B1, {a, c, 0, 0}, 0, pc);
}

ValueId emit_lor(IrModule& m, BlockId b, ValueId a, ValueId c, uint32_t pc) {
    bool ca = false, cc = false;
    if (is_const_bool_val(m, a, ca))
        return ca ? a : c;
    if (is_const_bool_val(m, c, cc))
        return cc ? c : a;
    if (a == c)
        return a;
    return emit_op(m, b, Op::LOr, Ty::B1, {a, c, 0, 0}, 0, pc);
}

ValueId emit_lnot(IrModule& m, BlockId b, ValueId a, uint32_t pc) {
    bool ca = false;
    if (is_const_bool_val(m, a, ca))
        return emit_const_bool(m, !ca);
    if (m.insts[a].op == Op::LNot)
        return m.insts[a].args[0];
    return emit_op(m, b, Op::LNot, Ty::B1, {a, 0, 0, 0}, 0, pc);
}

// Emit Select/MaskSelect(cond, t_val, f_val), folding trivial identities and redundant skip-guard Phi selects:
// if `t_val` is `Phi([x, exit], [f_val, guard])` where `guard` skips to `t_val.block` when `cond == false`,
// then `t_val` already equals `f_val` whenever `cond == false`, so `Select(cond, t_val, f_val) == t_val`.
ValueId emit_select(IrModule& m, BlockId b, Ty ty, ValueId cond, ValueId t_val, ValueId f_val, uint32_t pc) {
    if (t_val == f_val)
        return t_val;
    bool cc = false;
    if (is_const_bool_val(m, cond, cc))
        return cc ? t_val : f_val;
    if (t_val && m.insts[t_val].op == Op::Phi && m.insts[t_val].extra.size() == 4) {
        const auto& ex = m.insts[t_val].extra;
        const BlockId ab = m.insts[t_val].block;
        for (int k = 0; k < 2; k++) {
            const ValueId skip_v = ex[k * 2];
            const BlockId gb = BlockId(ex[k * 2 + 1]);
            if (skip_v == f_val && gb < m.blocks.size() && m.blocks[gb].term) {
                const IrInst& gt = m.insts[m.blocks[gb].term];
                if (gt.op == Op::CondBranch && gt.args[0] == cond && cbranch_fall(gt.imm) == ab)
                    return t_val;
            }
        }
    }
    const Op sop = (ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
    return emit_op(m, b, sop, ty, {cond, t_val, f_val, 0}, 0, pc);
}

void set_branch(IrModule& m, BlockId b, BlockId target, uint32_t pc) {
    if (m.blocks[b].term) {
        IrInst& t = m.insts[m.blocks[b].term];
        t.op = Op::Branch;
        t.sub = 0;
        t.args[0] = t.args[1] = t.args[2] = t.args[3] = 0;
        t.extra.clear();
        t.imm = target;
        if (!t.orig_pc)
            t.orig_pc = pc;
    } else {
        emit_op(m, b, Op::Branch, Ty::Void, {}, target, pc);
    }
    m.blocks[b].succs = {target};
}

void set_cbranch(IrModule& m, BlockId b, ValueId cond, BlockId taken, BlockId fall, uint32_t pc) {
    if (m.blocks[b].term) {
        IrInst& t = m.insts[m.blocks[b].term];
        t.op = Op::CondBranch;
        t.sub = 0;
        t.args[0] = cond;
        t.args[1] = t.args[2] = t.args[3] = 0;
        t.extra.clear();
        t.imm = mk_cbr(taken, fall);
        if (!t.orig_pc)
            t.orig_pc = pc;
    } else {
        emit_op(m, b, Op::CondBranch, Ty::Void, {cond, 0, 0, 0}, mk_cbr(taken, fall), pc);
    }
    if (taken == fall)
        m.blocks[b].succs = {taken};
    else
        m.blocks[b].succs = {taken, fall};
    if (m.blocks[b].term)
        use_index_add(cond, m.blocks[b].term);
}

namespace {

// Find the pre-piece LaneSelect base of `v` (for skip-guard / latch Phi edges so inactive lanes keep exact pre-P
// value). Returns `kNo` on a Phi cycle (ignored by Phi merging so loop-carried Phis resolve cleanly to their pre-loop
// init). Memoized with exact depth-cap and cycle-ancestor tracking to avoid exponential blowup on Select/Phi DAGs.
struct PreBaseMemoEntry {
    ValueId val = 0;       // cached non-zero result (valid iff has_val && depth + max_sub_depth <= 32)
    int max_sub_depth = 0; // max relative depth in v's subtree when val != 0
    int fail_depth = 99;   // smallest depth at which v returned 0 (any depth >= fail_depth returns 0)
    bool has_val = false;
};

struct PreBaseRes {
    ValueId val = 0;
    int sub_depth = 0;
    int min_cycle_pos = 1 << 30; // smallest active stack index reached via cycle
    bool hit_depth_cap = false;
};

PreBaseRes find_pre_base_rec(const IrModule& m, const std::unordered_set<BlockId>& piece, ValueId v,
                             std::unordered_map<ValueId, int>& active_pos,
                             std::unordered_map<ValueId, PreBaseMemoEntry>& memo, int depth, int stk_pos) {
    if (!v)
        return {0, 0, 1 << 30, false};
    if (depth > 32)
        return {0, 0, 1 << 30, true};
    const IrInst& u = m.insts[v];
    if (is_hoisted_val(u.op) || !piece.count(u.block))
        return {v, 0, 1 << 30, false};
    if (auto it = active_pos.find(v); it != active_pos.end())
        return {kNo, 0, it->second, false};
    if (auto mit = memo.find(v); mit != memo.end()) {
        const PreBaseMemoEntry& e = mit->second;
        if (e.has_val) {
            if (depth + e.max_sub_depth <= 32)
                return {e.val, e.max_sub_depth, 1 << 30, false};
            return {0, 0, 1 << 30, true};
        }
        if (depth >= e.fail_depth)
            return {0, 0, 1 << 30, e.fail_depth > 0};
    }

    active_pos[v] = stk_pos;
    PreBaseRes res{};
    if (u.op == Op::Copy || u.op == Op::Bitcast) {
        PreBaseRes c = find_pre_base_rec(m, piece, u.args[0], active_pos, memo, depth + 1, stk_pos + 1);
        res = {c.val, c.sub_depth + 1, c.min_cycle_pos, c.hit_depth_cap};
    } else if (u.op == Op::LaneSelect) {
        PreBaseRes c = find_pre_base_rec(m, piece, u.args[2], active_pos, memo, depth + 1, stk_pos + 1);
        res = {c.val, c.sub_depth + 1, c.min_cycle_pos, c.hit_depth_cap};
    } else if (u.op == Op::Select) {
        PreBaseRes a = find_pre_base_rec(m, piece, u.args[1], active_pos, memo, depth + 1, stk_pos + 1);
        if (!a.val) {
            res = {0, 0, a.min_cycle_pos, a.hit_depth_cap};
        } else {
            PreBaseRes b = find_pre_base_rec(m, piece, u.args[2], active_pos, memo, depth + 1, stk_pos + 1);
            res.min_cycle_pos = std::min(a.min_cycle_pos, b.min_cycle_pos);
            res.hit_depth_cap = a.hit_depth_cap || b.hit_depth_cap;
            if (a.val == kNo) {
                res.val = b.val;
                res.sub_depth = std::max(a.sub_depth, b.sub_depth) + 1;
            } else if (b.val == kNo) {
                res.val = a.val;
                res.sub_depth = std::max(a.sub_depth, b.sub_depth) + 1;
            } else if (b.val && a.val == b.val) {
                res.val = a.val;
                res.sub_depth = std::max(a.sub_depth, b.sub_depth) + 1;
            }
        }
    } else if (u.op == Op::Phi && !u.extra.empty()) {
        ValueId b0 = 0;
        int max_sd = 0;
        int min_cp = 1 << 30;
        bool hit_cap = false;
        bool ok = true;
        for (size_t k = 0; k + 1 < u.extra.size(); k += 2) {
            PreBaseRes b = find_pre_base_rec(m, piece, u.extra[k], active_pos, memo, depth + 1, stk_pos + 1);
            min_cp = std::min(min_cp, b.min_cycle_pos);
            hit_cap = hit_cap || b.hit_depth_cap;
            if (b.val == kNo) {
                max_sd = std::max(max_sd, b.sub_depth + 1);
                continue;
            }
            if (!b.val) {
                ok = false;
                break;
            }
            max_sd = std::max(max_sd, b.sub_depth + 1);
            if (!b0)
                b0 = b.val;
            else if (b0 != b.val) {
                ok = false;
                break;
            }
        }
        res = {ok ? b0 : 0, ok ? max_sd : 0, min_cp, hit_cap};
    }
    active_pos.erase(v);

    // Cache only when result does not depend on any strictly enclosing active ancestor on the recursion stack.
    if (res.min_cycle_pos >= stk_pos) {
        auto& e = memo[v];
        if (res.val && res.val != kNo) {
            e.val = res.val;
            e.max_sub_depth = res.sub_depth;
            e.has_val = true;
        } else if (!res.val) {
            const int fd = res.hit_depth_cap ? depth : 0;
            if (fd < e.fail_depth)
                e.fail_depth = fd;
        }
    }
    return res;
}

} // namespace

ValueId find_pre_base(const IrModule& m, const std::unordered_set<BlockId>& piece, ValueId v) {
    std::unordered_map<ValueId, int> active_pos;
    std::unordered_map<ValueId, PreBaseMemoEntry> memo;
    const ValueId r = find_pre_base_rec(m, piece, v, active_pos, memo, 0, 0).val;
    return r == kNo ? 0 : r;
}

static int scalar_bit_width(Ty ty) {
    switch (ty) {
    case Ty::U32:
    case Ty::F32:
        return 32;
    case Ty::U64:
    case Ty::F64:
        return 64;
    default:
        return 0;
    }
}

ValueId coerce_pre_base(IrModule& m, BlockId insert_blk, Ty need_ty, ValueId pre_v, uint32_t pc) {
    if (!pre_v)
        return emit_zero(m, need_ty);
    const Ty pre_ty = m.insts[pre_v].ty;
    if (pre_ty == need_ty)
        return pre_v;
    if (scalar_bit_width(pre_ty) > 0 && scalar_bit_width(pre_ty) == scalar_bit_width(need_ty))
        return emit_op(m, insert_blk, Op::Bitcast, need_ty, {pre_v, 0, 0, 0}, 0, pc);
    return emit_zero(m, need_ty);
}

void replace_uses_outside(IrModule& m, const std::unordered_set<BlockId>& exclude_blks, ValueId old_v, ValueId new_v,
                          ValueId skip_inst) {
    if (old_v == new_v)
        return;
    if (g_use_index) {
        if (old_v < g_use_index->users.size()) {
            const std::vector<ValueId> cands = g_use_index->users[old_v];
            for (ValueId uid : cands) {
                if (uid == skip_inst || uid >= m.insts.size())
                    continue;
                IrInst& u = m.insts[uid];
                if ((u.flags & IF_Dead) || m.blocks[u.block].dead || exclude_blks.count(u.block))
                    continue;
                bool ch = false;
                if (u.op == Op::Phi) {
                    for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                        if (u.extra[k] == old_v) {
                            u.extra[k] = new_v;
                            ch = true;
                        }
                } else {
                    for (int k = 0; k < 4; k++)
                        if (u.args[k] == old_v) {
                            u.args[k] = new_v;
                            ch = true;
                        }
                    for (ValueId& a : u.extra)
                        if (a == old_v) {
                            a = new_v;
                            ch = true;
                        }
                }
                if (ch)
                    g_use_index->add_use(new_v, uid);
            }
        }
        for (ShellReturnState& sr : m.shell_returns) {
            if (exclude_blks.count(sr.block))
                continue;
            if (sr.exec == old_v)
                sr.exec = new_v;
            if (sr.scc == old_v)
                sr.scc = new_v;
            for (auto& [r, v] : sr.regs)
                if (v == old_v)
                    v = new_v;
        }
        return;
    }
    auto fix = [&](ValueId& x) {
        if (x == old_v)
            x = new_v;
    };
    for (BlockId b = 0; b < m.blocks.size(); b++) {
        if (m.blocks[b].dead || exclude_blks.count(b))
            continue;
        for (ValueId pid : m.blocks[b].phis) {
            if (pid == skip_inst || (m.insts[pid].flags & IF_Dead))
                continue;
            auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k + 1 < ex.size(); k += 2)
                fix(ex[k]);
        }
        for (ValueId vid : m.blocks[b].body) {
            if (vid == skip_inst || (m.insts[vid].flags & IF_Dead))
                continue;
            for (int k = 0; k < 4; k++)
                fix(m.insts[vid].args[k]);
            for (ValueId& a : m.insts[vid].extra)
                fix(a);
        }
        if (m.blocks[b].term && m.blocks[b].term != skip_inst) {
            for (int k = 0; k < 4; k++)
                fix(m.insts[m.blocks[b].term].args[k]);
            for (ValueId& a : m.insts[m.blocks[b].term].extra)
                fix(a);
        }
    }
    for (ShellReturnState& sr : m.shell_returns) {
        if (exclude_blks.count(sr.block))
            continue;
        fix(sr.exec);
        fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            fix(v);
    }
}

void replace_uses_outside_map(IrModule& m, const std::unordered_set<BlockId>& exclude_blks,
                              const std::unordered_map<ValueId, ValueId>& repl,
                              const std::unordered_set<ValueId>& skip_insts) {
    if (repl.empty())
        return;
    if (g_use_index) {
        std::vector<ValueId> cands;
        for (const auto& [old_v, new_v] : repl) {
            if (old_v == new_v || old_v >= g_use_index->users.size())
                continue;
            const auto& uvec = g_use_index->users[old_v];
            cands.insert(cands.end(), uvec.begin(), uvec.end());
        }
        std::sort(cands.begin(), cands.end());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        for (ValueId uid : cands) {
            if (skip_insts.count(uid) || uid >= m.insts.size())
                continue;
            IrInst& u = m.insts[uid];
            if ((u.flags & IF_Dead) || m.blocks[u.block].dead || exclude_blks.count(u.block))
                continue;
            auto fix_u = [&](ValueId& x) {
                if (auto it = repl.find(x); it != repl.end() && it->second != x) {
                    x = it->second;
                    g_use_index->add_use(x, uid);
                }
            };
            if (u.op == Op::Phi) {
                for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                    fix_u(u.extra[k]);
            } else {
                for (int k = 0; k < 4; k++)
                    fix_u(u.args[k]);
                for (ValueId& a : u.extra)
                    fix_u(a);
            }
        }
        for (ShellReturnState& sr : m.shell_returns) {
            if (exclude_blks.count(sr.block))
                continue;
            auto fix_s = [&](ValueId& x) {
                if (auto it = repl.find(x); it != repl.end())
                    x = it->second;
            };
            fix_s(sr.exec);
            fix_s(sr.scc);
            for (auto& [r, v] : sr.regs)
                fix_s(v);
        }
        return;
    }
    auto fix = [&](ValueId& x) {
        if (auto it = repl.find(x); it != repl.end())
            x = it->second;
    };
    for (BlockId b = 0; b < m.blocks.size(); b++) {
        if (m.blocks[b].dead || exclude_blks.count(b))
            continue;
        for (ValueId pid : m.blocks[b].phis) {
            if (skip_insts.count(pid) || (m.insts[pid].flags & IF_Dead))
                continue;
            auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k + 1 < ex.size(); k += 2)
                fix(ex[k]);
        }
        for (ValueId vid : m.blocks[b].body) {
            if (skip_insts.count(vid) || (m.insts[vid].flags & IF_Dead))
                continue;
            for (int k = 0; k < 4; k++)
                fix(m.insts[vid].args[k]);
            for (ValueId& a : m.insts[vid].extra)
                fix(a);
        }
        if (m.blocks[b].term && !skip_insts.count(m.blocks[b].term)) {
            for (int k = 0; k < 4; k++)
                fix(m.insts[m.blocks[b].term].args[k]);
            for (ValueId& a : m.insts[m.blocks[b].term].extra)
                fix(a);
        }
    }
    for (ShellReturnState& sr : m.shell_returns) {
        if (exclude_blks.count(sr.block))
            continue;
        fix(sr.exec);
        fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            fix(v);
    }
}

void replace_uses_everywhere(IrModule& m, ValueId old_v, ValueId new_v, ValueId skip_inst) {
    const std::unordered_set<BlockId> none;
    replace_uses_outside(m, none, old_v, new_v, skip_inst);
}

void redirect_edges(IrModule& m, const std::unordered_set<BlockId>& from_set, BlockId old_tgt, BlockId new_tgt) {
    for (BlockId b : from_set) {
        IrBlock& B = m.blocks[b];
        if (B.dead || !B.term)
            continue;
        IrInst& t = m.insts[B.term];
        if (t.op == Op::Branch) {
            if (BlockId(t.imm) == old_tgt)
                t.imm = new_tgt;
        } else if (t.op == Op::CondBranch) {
            BlockId tk = cbranch_taken(t.imm), fl = cbranch_fall(t.imm);
            if (tk == old_tgt)
                tk = new_tgt;
            if (fl == old_tgt)
                fl = new_tgt;
            t.imm = mk_cbr(tk, fl);
        }
        for (BlockId& s : B.succs)
            if (s == old_tgt)
                s = new_tgt;
        if (B.succs.size() == 2 && B.succs[0] == B.succs[1])
            B.succs.pop_back();
    }
}

std::vector<ValueId> find_live_outs(const IrModule& m, const std::unordered_set<BlockId>& blks) {
    if (g_use_index) {
        // Compute exact live-outs via UseIndex and preserve identical first-use order across blocks 0..nb-1.
        std::vector<std::pair<BlockId, ValueId>> found;
        auto check_def = [&](ValueId v) {
            if (!v || v >= m.insts.size())
                return;
            const IrInst& d = m.insts[v];
            if ((d.flags & IF_Dead) || d.ty == Ty::Void || d.ty == Ty::Tuple || is_hoisted_val(d.op))
                return;
            BlockId min_b = kNo;
            if (v < g_use_index->users.size()) {
                for (ValueId uid : g_use_index->users[v]) {
                    if (uid >= m.insts.size())
                        continue;
                    const IrInst& u = m.insts[uid];
                    if ((u.flags & IF_Dead) || m.blocks[u.block].dead || blks.count(u.block))
                        continue;
                    if (u.block < min_b && inst_uses_val(u, v))
                        min_b = u.block;
                }
            }
            if (min_b != kNo)
                found.push_back({min_b, v});
        };
        for (BlockId b : blks) {
            if (b >= m.blocks.size() || m.blocks[b].dead)
                continue;
            for (ValueId v : m.blocks[b].phis)
                check_def(v);
            for (ValueId v : m.blocks[b].body)
                check_def(v);
        }
        std::sort(found.begin(), found.end());
        std::vector<ValueId> out;
        out.reserve(found.size());
        std::unordered_set<ValueId> emitted;
        for (size_t i = 0; i < found.size();) {
            size_t j = i + 1;
            while (j < found.size() && found[j].first == found[i].first)
                j++;
            if (j == i + 1) {
                const ValueId v = found[i].second;
                if (emitted.insert(v).second)
                    out.push_back(v);
            } else {
                // Multiple live-outs have their first outside use in the same block B: scan ONLY block B to break ties
                // in exact first-use order (phis, body, term).
                const BlockId B = found[i].first;
                std::unordered_set<ValueId> tied;
                tied.reserve(j - i);
                for (size_t k = i; k < j; k++)
                    tied.insert(found[k].second);
                auto emit_if = [&](ValueId v) {
                    if (tied.count(v) && emitted.insert(v).second)
                        out.push_back(v);
                };
                for (ValueId pid : m.blocks[B].phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    const auto& ex = m.insts[pid].extra;
                    for (size_t k = 0; k + 1 < ex.size(); k += 2)
                        emit_if(ex[k]);
                }
                for (ValueId vid : m.blocks[B].body) {
                    if (m.insts[vid].flags & IF_Dead)
                        continue;
                    for (int k = 0; k < 4; k++)
                        emit_if(m.insts[vid].args[k]);
                    for (ValueId a : m.insts[vid].extra)
                        emit_if(a);
                }
                if (m.blocks[B].term) {
                    for (int k = 0; k < 4; k++)
                        emit_if(m.insts[m.blocks[B].term].args[k]);
                    for (ValueId a : m.insts[m.blocks[B].term].extra)
                        emit_if(a);
                }
            }
            i = j;
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            if (blks.count(sr.block))
                continue;
            auto check_sr = [&](ValueId v) {
                if (!v || v >= m.insts.size() || emitted.count(v))
                    return;
                const IrInst& d = m.insts[v];
                if ((d.flags & IF_Dead) || d.ty == Ty::Void || d.ty == Ty::Tuple || is_hoisted_val(d.op))
                    return;
                if (blks.count(d.block) && emitted.insert(v).second)
                    out.push_back(v);
            };
            check_sr(sr.exec);
            check_sr(sr.scc);
            for (const auto& [r, v] : sr.regs)
                check_sr(v);
        }
        return out;
    }
    std::vector<uint8_t> mark(m.insts.size(), 0);
    std::vector<ValueId> out;
    auto check = [&](ValueId v) {
        if (!v || v >= m.insts.size() || mark[v])
            return;
        const IrInst& d = m.insts[v];
        if ((d.flags & IF_Dead) || d.ty == Ty::Void || d.ty == Ty::Tuple || is_hoisted_val(d.op))
            return;
        if (blks.count(d.block)) {
            mark[v] = 1;
            out.push_back(v);
        }
    };
    for (BlockId b = 0; b < m.blocks.size(); b++) {
        if (m.blocks[b].dead || blks.count(b))
            continue;
        for (ValueId pid : m.blocks[b].phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k + 1 < ex.size(); k += 2)
                check(ex[k]);
        }
        for (ValueId vid : m.blocks[b].body) {
            if (m.insts[vid].flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                check(m.insts[vid].args[k]);
            for (ValueId a : m.insts[vid].extra)
                check(a);
        }
        if (m.blocks[b].term) {
            for (int k = 0; k < 4; k++)
                check(m.insts[m.blocks[b].term].args[k]);
            for (ValueId a : m.insts[m.blocks[b].term].extra)
                check(a);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        if (blks.count(sr.block))
            continue;
        check(sr.exec);
        check(sr.scc);
        for (const auto& [r, v] : sr.regs)
            check(v);
    }
    return out;
}

void wrap_skip_piece_impl(IrModule& m, BlockId guard_blk, ValueId pred, BlockId entry, BlockId exit_blk,
                          BlockId after_blk, const std::unordered_set<BlockId>& piece_blks, uint32_t pc,
                          std::unordered_map<ValueId, ValueId>& remapped, ValueId extra_live_out) {
    bool c = false;
    if (is_const_bool_val(m, pred, c) && c) {
        set_branch(m, guard_blk, entry, pc);
        return;
    }
    std::vector<ValueId> live_outs = find_live_outs(m, piece_blks);
    if (extra_live_out && piece_blks.count(m.insts[extra_live_out].block) &&
        !is_hoisted_val(m.insts[extra_live_out].op) &&
        std::find(live_outs.begin(), live_outs.end(), extra_live_out) == live_outs.end()) {
        live_outs.push_back(extra_live_out);
    }
    set_cbranch(m, guard_blk, pred, entry, after_blk, pc);

    std::unordered_map<uint64_t, ValueId> bitcast_cache;
    auto make_skip_val = [&](Ty need_ty, ValueId pre_v, uint32_t v_pc) -> ValueId {
        if (!pre_v)
            return emit_zero(m, need_ty);
        if (m.insts[pre_v].ty == need_ty)
            return pre_v;
        if (scalar_bit_width(m.insts[pre_v].ty) > 0 &&
            scalar_bit_width(m.insts[pre_v].ty) == scalar_bit_width(need_ty)) {
            const uint64_t key = (uint64_t(pre_v) << 8) | uint64_t(need_ty);
            if (auto it = bitcast_cache.find(key); it != bitcast_cache.end())
                return it->second;
            const ValueId bc = emit_op(m, guard_blk, Op::Bitcast, need_ty, {pre_v, 0, 0, 0}, 0, v_pc);
            bitcast_cache[key] = bc;
            return bc;
        }
        return emit_zero(m, need_ty);
    };

    for (ValueId pid : m.blocks[after_blk].phis) {
        if (m.insts[pid].flags & IF_Dead)
            continue;
        ValueId from_exit = 0;
        for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2)
            if (BlockId(m.insts[pid].extra[k + 1]) == exit_blk) {
                from_exit = m.insts[pid].extra[k];
                break;
            }
        const ValueId pre_v = from_exit ? find_pre_base(m, piece_blks, from_exit) : 0;
        const ValueId skip_v = make_skip_val(m.insts[pid].ty, pre_v, m.insts[pid].orig_pc);
        m.insts[pid].extra.push_back(skip_v);
        m.insts[pid].extra.push_back(guard_blk);
        use_index_add(skip_v, pid);
    }

    std::unordered_map<ValueId, ValueId> repl;
    std::unordered_map<ValueId, ValueId> pid_to_v;
    std::unordered_set<ValueId> skip_insts;
    repl.reserve(live_outs.size());
    pid_to_v.reserve(live_outs.size());
    skip_insts.reserve(live_outs.size());
    for (ValueId v : live_outs) {
        const ValueId pre_v = find_pre_base(m, piece_blks, v);
        const ValueId skip_v = make_skip_val(m.insts[v].ty, pre_v, m.insts[v].orig_pc);
        IrInst ph{};
        ph.op = Op::Phi;
        ph.ty = m.insts[v].ty;
        ph.block = after_blk;
        ph.orig_pc = m.insts[v].orig_pc;
        ph.extra = {v, exit_blk, skip_v, guard_blk};
        const ValueId pid = ValueId(m.insts.size());
        m.insts.push_back(ph);
        m.blocks[after_blk].phis.push_back(pid);
        use_index_record(m, pid);
        repl[v] = pid;
        pid_to_v[pid] = v;
        skip_insts.insert(pid);
        remapped[v] = pid;
    }
    if (!repl.empty()) {
        replace_uses_outside_map(m, piece_blks, repl, skip_insts);
        for (ValueId apid : m.blocks[after_blk].phis) {
            if (skip_insts.count(apid) || (m.insts[apid].flags & IF_Dead))
                continue;
            auto& ex = m.insts[apid].extra;
            for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                if (BlockId(ex[k + 1]) == exit_blk) {
                    if (auto it = pid_to_v.find(ex[k]); it != pid_to_v.end()) {
                        ex[k] = it->second;
                        use_index_add(it->second, apid);
                    }
                }
            }
        }
    }
}

bool is_body_seed(const IrModule& m, ValueId id, const std::unordered_set<ValueId>& seed_vals) {
    const IrInst& u = m.insts[id];
    if (u.flags & IF_Dead)
        return false;
    if (!seed_vals.count(id))
        return false;
    if (u.op == Op::Barrier || (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup)))
        return true;
    return lane::is_cross_lane(u.op) || u.op == Op::ReadFirstLane || u.op == Op::MaskFromLane || u.op == Op::MaskAny ||
           u.op == Op::WorkgroupAny;
}

void predicate_lds_sync_op(IrModule& m, BlockId b, ValueId id, ValueId active) {
    if (!(m.insts[id].flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup)))
        return;
    bool c = false;
    if (is_const_bool_val(m, active, c) && c)
        return;
    int slot_idx = -1;
    if (m.insts[id].op == Op::LdsWrite || m.insts[id].op == Op::LdsAtomic)
        slot_idx = 3;
    else if (m.insts[id].op == Op::LdsRead)
        slot_idx = 1;
    if (slot_idx < 0)
        return;
    const ValueId orig_exec = m.insts[id].args[slot_idx];
    const uint32_t pc = m.insts[id].orig_pc;
    const ValueId new_exec = orig_exec ? emit_land(m, b, active, orig_exec, pc) : active;
    if (new_exec != active && new_exec != orig_exec) {
        auto& body = m.blocks[b].body;
        if (!body.empty() && body.back() == new_exec) {
            body.pop_back();
            auto it = std::find(body.begin(), body.end(), id);
            body.insert(it, new_exec);
        }
    }
    m.insts[id].args[slot_idx] = new_exec;
    use_index_add(new_exec, id);
}

void split_blocks_at_seeds(IrModule& m, std::unordered_set<BlockId>& region_blks,
                           const std::unordered_set<ValueId>& seed_vals, std::unordered_set<BlockId>& seed_blks,
                           std::unordered_map<BlockId, BlockId>& split_tail) {
    std::vector<BlockId> work(region_blks.begin(), region_blks.end());
    for (BlockId b : work) {
        IrBlock& B0 = m.blocks[b];
        if (B0.dead)
            continue;
        bool has_seed = false, has_non_seed = false;
        for (ValueId id : B0.body) {
            if (m.insts[id].flags & IF_Dead)
                continue;
            if (is_body_seed(m, id, seed_vals))
                has_seed = true;
            else
                has_non_seed = true;
        }
        if (!has_seed)
            continue;
        if (!has_non_seed) {
            seed_blks.insert(b);
            continue;
        }

        struct Run {
            bool is_seed;
            std::vector<ValueId> ops;
        };
        std::vector<Run> runs;
        for (ValueId id : B0.body) {
            if (m.insts[id].flags & IF_Dead)
                continue;
            const bool s = is_body_seed(m, id, seed_vals);
            const bool attach = !runs.empty() && runs.back().is_seed && !s && m.insts[id].op == Op::Extract &&
                                seed_vals.count(m.insts[id].args[0]);
            const bool eff_s = s || attach;
            if (runs.empty() || runs.back().is_seed != eff_s)
                runs.push_back({eff_s, {}});
            runs.back().ops.push_back(id);
        }
        if (runs.size() <= 1) {
            if (!runs.empty() && runs[0].is_seed)
                seed_blks.insert(b);
            continue;
        }

        const ValueId orig_term = m.blocks[b].term;
        const std::vector<BlockId> orig_succs = m.blocks[b].succs;
        const uint32_t orig_pc = orig_term ? m.insts[orig_term].orig_pc : 0;

        std::vector<BlockId> chain{b};
        for (size_t k = 1; k < runs.size(); k++) {
            const BlockId nb_id = new_block(m);
            region_blks.insert(nb_id);
            chain.push_back(nb_id);
        }
        const BlockId last_b = chain.back();
        split_tail[b] = last_b;

        for (size_t k = 0; k < runs.size(); k++) {
            const BlockId cur = chain[k];
            m.blocks[cur].body = std::move(runs[k].ops);
            for (ValueId id : m.blocks[cur].body)
                m.insts[id].block = cur;
            if (runs[k].is_seed)
                seed_blks.insert(cur);
            if (k + 1 < runs.size()) {
                m.blocks[cur].term = 0;
                set_branch(m, cur, chain[k + 1], orig_pc);
            } else {
                m.blocks[cur].term = orig_term;
                if (orig_term)
                    m.insts[orig_term].block = cur;
                m.blocks[cur].succs = orig_succs;
            }
        }
        for (BlockId s : orig_succs) {
            if (m.blocks[s].dead)
                continue;
            for (ValueId pid : m.blocks[s].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                auto& ex = m.insts[pid].extra;
                for (size_t k = 0; k + 1 < ex.size(); k += 2)
                    if (BlockId(ex[k + 1]) == b)
                        ex[k + 1] = last_b;
            }
        }
        for (ShellReturnState& sr : m.shell_returns)
            if (sr.block == b)
                sr.block = last_b;
    }
}

bool block_has_work(const IrModule& m, BlockId b) {
    for (ValueId id : m.blocks[b].body)
        if (!(m.insts[id].flags & IF_Dead))
            return true;
    return false;
}

ValueId resolve_val(const std::unordered_map<ValueId, ValueId>& remapped, ValueId v) {
    for (int step = 0; step < 32; step++) {
        auto it = remapped.find(v);
        if (it == remapped.end() || it->second == v)
            break;
        v = it->second;
    }
    return v;
}

namespace {

bool is_mem_or_heavy_op(Op op) {
    switch (op) {
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::ImgLoad:
    case Op::ImgSample:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::ImgGetResinfo:
    case Op::LdsRead:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::BvhIntersect:
        return true;
    default:
        return false;
    }
}

bool is_trivial_op(Op op) {
    return op == Op::Copy || op == Op::Bitcast || op == Op::Extract || op == Op::Undef || op == Op::Const32 ||
           op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Phi || op == Op::Branch;
}

// Extract a dominating narrowed Ty::Mask candidate from a B1 exec expression (`MaskLaneBit(M)` or `LAnd(..., ...)`).
ValueId extract_mask_from_exec(const IrModule& m, ValueId e, int depth = 0) {
    if (!e || depth > 8)
        return 0;
    const IrInst& u = m.insts[e];
    if (u.ty == Ty::Mask)
        return (u.op != Op::MaskEntry && u.op != Op::MaskConst) ? e : 0;
    if (u.op == Op::Copy)
        return extract_mask_from_exec(m, u.args[0], depth + 1);
    if (u.op == Op::MaskLaneBit)
        return extract_mask_from_exec(m, u.args[0], depth + 1);
    if (u.op == Op::LAnd) {
        if (ValueId r = extract_mask_from_exec(m, u.args[1], depth + 1))
            return r;
        return extract_mask_from_exec(m, u.args[0], depth + 1);
    }
    return 0;
}

// Walk LAnd chains to collect MaskAny(M) conjuncts.
void collect_mask_any_conjuncts(const IrModule& m, ValueId c, std::vector<ValueId>& out, int depth = 0) {
    if (!c || depth > 8)
        return;
    const IrInst& u = m.insts[c];
    if (u.op == Op::Copy) {
        collect_mask_any_conjuncts(m, u.args[0], out, depth + 1);
        return;
    }
    if (u.op == Op::MaskAny) {
        const ValueId mk = u.args[0];
        if (mk && m.insts[mk].ty == Ty::Mask && m.insts[mk].op != Op::MaskEntry && m.insts[mk].op != Op::MaskConst)
            out.push_back(mk);
        return;
    }
    if (u.op == Op::LAnd) {
        collect_mask_any_conjuncts(m, u.args[0], out, depth + 1);
        collect_mask_any_conjuncts(m, u.args[1], out, depth + 1);
    }
}

bool is_hl_vote_cond(const IrModule& m, const std::vector<uint8_t>& hl_set, ValueId c, int depth = 0) {
    if (!c || depth > 4)
        return false;
    const IrInst& u = m.insts[c];
    if (u.op == Op::Copy)
        return is_hl_vote_cond(m, hl_set, u.args[0], depth + 1);
    if (u.op == Op::MaskAny)
        return (u.flags & IF_HalfLocal) != 0 || (c < hl_set.size() && hl_set[c] != 0);
    if (u.op == Op::LAnd)
        return is_hl_vote_cond(m, hl_set, u.args[0], depth + 1) || is_hl_vote_cond(m, hl_set, u.args[1], depth + 1);
    return false;
}

// Strip a single direct MaskAny(M') conjunct from `cond` when `L.same(M', M)` (since hl_any(M) => wave_any(M)).
ValueId strip_implied_wave_any(const IrModule& m, LaneForm& L, ValueId cond, ValueId mask) {
    const IrInst& u = m.insts[cond];
    if (u.op == Op::MaskAny && L.same(u.args[0], mask))
        return 0;
    if (u.op == Op::LAnd) {
        if (m.insts[u.args[0]].op == Op::MaskAny && L.same(m.insts[u.args[0]].args[0], mask))
            return u.args[1];
        if (m.insts[u.args[1]].op == Op::MaskAny && L.same(m.insts[u.args[1]].args[0], mask))
            return u.args[0];
    }
    return cond;
}

bool is_r6_arm_blocker(const IrInst& u) {
    if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
        return true;
    if (u.op == Op::Barrier || u.op == Op::SendMsg || u.op == Op::WorkgroupAny || u.op == Op::ReadLane ||
        u.op == Op::WriteLane || u.op == Op::ReadFirstLane || u.op == Op::MaskFromLane || lane::is_cross_lane(u.op) ||
        is_mask_query_op(u.op) || u.op == Op::MovRelWrite || u.op == Op::SetRegMode)
        return true;
    return false;
}

bool is_span_blocker(const IrInst& u) {
    return is_r6_arm_blocker(u) || u.op == Op::MaskAny;
}

} // namespace

bool guard_empty_half_regions(IrModule& m, const Cfg& g, LaneForm& L, const std::vector<ValueId>& already_hl,
                              RegionStats& st) {
    const size_t nb0 = m.blocks.size();
    const size_t ni0 = m.insts.size();
    std::vector<uint8_t> hl_set(ni0, 0);
    for (ValueId v : already_hl)
        if (v < ni0)
            hl_set[v] = 1;

    std::vector<uint8_t> has_fail_blk(nb0, 0);
    std::vector<uint8_t> has_fail_inst(ni0, 0);
    for (const LaneForm::Failure& f : L.failures) {
        if (f.in < nb0)
            has_fail_blk[f.in] = 1;
        if (f.at < ni0)
            has_fail_inst[f.at] = 1;
    }

    // Build user lists over the current IR (read-only during Sub-pass 1).
    std::vector<std::vector<ValueId>> users(ni0);
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        auto add_u = [&](ValueId id) {
            if (m.insts[id].flags & IF_Dead)
                return;
            LaneForm::operands(m.insts[id], [&](ValueId a, size_t) {
                if (a && a < ni0)
                    users[a].push_back(id);
            });
        };
        for (ValueId id : m.blocks[b].phis)
            add_u(id);
        for (ValueId id : m.blocks[b].body)
            add_u(id);
        if (m.blocks[b].term)
            add_u(m.blocks[b].term);
    }
    std::vector<uint8_t> in_shell_ret(ni0, 0);
    for (const ShellReturnState& sr : m.shell_returns) {
        if (sr.exec < ni0)
            in_shell_ret[sr.exec] = 1;
        if (sr.scc < ni0)
            in_shell_ret[sr.scc] = 1;
        for (const auto& [r, v] : sr.regs)
            if (v < ni0)
                in_shell_ret[v] = 1;
    }

    auto dom_before_block = [&](ValueId v, BlockId b) -> bool {
        if (!v || v >= ni0)
            return false;
        const IrInst& u = m.insts[v];
        if (is_hoisted_val(u.op))
            return true;
        return u.block < nb0 && (u.block == b || g.dominates(u.block, b));
    };

    bool changed = false;
    std::vector<uint8_t> skip_blk(nb0, 0);

    // --- Sub-pass 1 (P2): Upgrade existing GU / single-wave skip-to-join branches to dedicated IF_HalfLocal MaskAny(M)
    // ---
    for (BlockId b : m.rpo) {
        if (b >= nb0 || skip_blk[b] || m.blocks[b].dead)
            continue;
        if (half_apart(L, b))
            continue;
        const ValueId term = m.blocks[b].term;
        if (!term || m.insts[term].op != Op::CondBranch || m.blocks[b].succs.size() != 2)
            continue;
        const uint32_t J = b < L.ipdom.size() ? L.ipdom[b] : kNo;
        if (J >= nb0)
            continue;
        const BlockId tk = cbranch_taken(m.insts[term].imm);
        const BlockId fl = cbranch_fall(m.insts[term].imm);
        if (tk == fl)
            continue;
        const bool arm_is_taken = (fl == J);
        const bool arm_is_fall = (tk == J);
        if (!arm_is_taken && !arm_is_fall)
            continue;
        const BlockId arm_entry = arm_is_taken ? tk : fl;
        const ValueId orig_cond = m.insts[term].args[0];

        // Skip if already driven by a half-local MaskAny.
        if (arm_is_taken && is_hl_vote_cond(m, hl_set, orig_cond))
            continue;
        if (arm_is_fall && m.insts[orig_cond].op == Op::LNot && is_hl_vote_cond(m, hl_set, m.insts[orig_cond].args[0]))
            continue;

        const std::vector<BlockId> arm = L.region(arm_entry, J);
        if (arm.empty() || std::find(arm.begin(), arm.end(), b) != arm.end())
            continue;

        // Verify strict SESE: only entry edge is b -> arm_entry, all exits go to J.
        std::vector<uint8_t> in_arm(nb0, 0);
        for (BlockId x : arm)
            if (x < nb0)
                in_arm[x] = 1;
        bool sese_ok = true;
        for (BlockId x : arm) {
            if (m.blocks[x].dead || has_fail_blk[x]) {
                sese_ok = false;
                break;
            }
            for (BlockId p : m.blocks[x].preds) {
                if (p >= nb0 || (!in_arm[p] && !(x == arm_entry && p == b))) {
                    sese_ok = false;
                    break;
                }
            }
            if (!sese_ok)
                break;
            if (m.blocks[x].succs.empty()) {
                sese_ok = false;
                break;
            }
            for (BlockId s : m.blocks[x].succs) {
                if (s >= nb0 || (!in_arm[s] && s != J)) {
                    sese_ok = false;
                    break;
                }
            }
            if (!sese_ok)
                break;
        }
        if (!sese_ok)
            continue;

        // Check profitability (work_ops >= 16 || mem_ops >= 1) and zero rendezvous / cross-half / exchange ops inside
        // arm.
        uint32_t work_ops = 0, mem_ops = 0;
        bool arm_safe = true;
        for (BlockId x : arm) {
            for (ValueId id : m.blocks[x].body) {
                const IrInst& u = m.insts[id];
                if ((u.flags & IF_Dead) || id >= ni0 || !L.live[id])
                    continue;
                if (is_r6_arm_blocker(u)) {
                    arm_safe = false;
                    break;
                }
                if (is_mem_or_heavy_op(u.op))
                    mem_ops++;
                if (!is_trivial_op(u.op))
                    work_ops++;
            }
            if (!arm_safe)
                break;
        }
        if (!arm_safe || (work_ops < 16 && mem_ops < 1))
            continue;

        // Collect candidate controlling masks `M` (Ty::Mask, dominating `b`, neither MaskEntry nor MaskConst).
        std::vector<ValueId> cands;
        auto push_cand = [&](ValueId mk) {
            if (mk && dom_before_block(mk, b) && std::find(cands.begin(), cands.end(), mk) == cands.end())
                cands.push_back(mk);
        };
        if (arm_is_taken) {
            std::vector<ValueId> tmp;
            collect_mask_any_conjuncts(m, orig_cond, tmp);
            for (ValueId mk : tmp)
                push_cand(mk);
        } else if (m.insts[orig_cond].op == Op::LNot) {
            std::vector<ValueId> tmp;
            collect_mask_any_conjuncts(m, m.insts[orig_cond].args[0], tmp);
            for (ValueId mk : tmp)
                push_cand(mk);
        }
        for (BlockId x : arm) {
            for (ValueId id : m.blocks[x].body) {
                const IrInst& u = m.insts[id];
                if ((u.flags & IF_Dead) || id >= ni0 || !L.live[id])
                    continue;
                ValueId ex = 0;
                if (u.op == Op::LaneSelect)
                    ex = u.args[0];
                else if (lane::has_effect(u))
                    ex = lane::effect_exec(u);
                if (ex)
                    push_cand(extract_mask_from_exec(m, ex));
                if (cands.size() >= 6)
                    break;
            }
            if (cands.size() >= 6)
                break;
        }
        if (cands.empty())
            continue;

        // Test each candidate mask M for exact side-effect masking and join Phi masked_to.
        ValueId chosen_mask = 0;
        for (ValueId mk : cands) {
            L.masked_memo.clear();
            L.region_only = &in_arm;
            L.region_from = b;
            bool ok = true;
            for (BlockId x : arm) {
                for (ValueId id : m.blocks[x].body) {
                    const IrInst& u = m.insts[id];
                    if ((u.flags & IF_Dead) || id >= ni0 || !L.live[id])
                        continue;
                    if (lane::has_effect(u)) {
                        const ValueId ex = lane::effect_exec(u);
                        if (!ex || !L.masked_exec(ex, mk)) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok)
                    break;
            }
            for (ValueId pid : m.blocks[J].phis) {
                if (!ok)
                    break;
                if (pid >= ni0 || !L.live[pid] || (m.insts[pid].flags & IF_Dead))
                    continue;
                const IrInst& ph = m.insts[pid];
                ValueId vb = 0;
                for (size_t k = 0; k + 1 < ph.extra.size(); k += 2)
                    if (BlockId(ph.extra[k + 1]) == b)
                        vb = ph.extra[k];
                if (!vb) {
                    ok = false;
                    break;
                }
                for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
                    const BlockId from = BlockId(ph.extra[k + 1]);
                    if (from < nb0 && in_arm[from] && !L.masked_to(ph.extra[k], vb, mk, in_arm)) {
                        ok = false;
                        break;
                    }
                }
            }
            L.region_only = nullptr;
            if (ok) {
                chosen_mask = mk;
                break;
            }
        }
        if (!chosen_mask)
            continue;

        // Rewrite b's branch to use a dedicated IF_HalfLocal MaskAny(chosen_mask) while keeping orig_cond untouched
        // for any other users (else-arms, Selects, SeedBlocks).
        const uint32_t pc = m.insts[term].orig_pc;
        const ValueId hl_vote = emit_op(m, b, Op::MaskAny, Ty::B1, {chosen_mask, 0, 0, 0}, 0, pc);
        m.insts[hl_vote].flags |= IF_HalfLocal;
        ValueId new_cond = hl_vote;
        if (arm_is_taken) {
            const ValueId rem = strip_implied_wave_any(m, L, orig_cond, chosen_mask);
            if (rem)
                new_cond = emit_land(m, b, rem, hl_vote, pc);
        } else if (m.insts[orig_cond].op == Op::LNot) {
            const ValueId rem = strip_implied_wave_any(m, L, m.insts[orig_cond].args[0], chosen_mask);
            if (rem)
                new_cond = emit_land(m, b, rem, hl_vote, pc);
        } else {
            const ValueId ncond = emit_lnot(m, b, orig_cond, pc);
            new_cond = emit_land(m, b, ncond, hl_vote, pc);
        }
        set_cbranch(m, b, new_cond, arm_entry, J, pc);
        for (BlockId x : arm)
            if (x < nb0)
                skip_blk[x] = 1;
        st.half_guards_added++;
        changed = true;
    }

    // --- Sub-pass 2 (P3): Split long straight-line mask-controlled spans inside GU blocks ---
    // Kept strictly outside rendezvous points (barriers, cross-half exchanges, LDS syncs).
    std::unique_ptr<ScopedUseIndex> split_use_idx;
    const std::vector<BlockId> rpo_snap = m.rpo;
    for (BlockId b : rpo_snap) {
        if (b >= nb0 || skip_blk[b] || m.blocks[b].dead)
            continue;
        if (half_apart(L, b))
            continue;
        const size_t nbody = m.blocks[b].body.size();
        if (nbody < 24)
            continue;

        // Map original instructions in b.body to their position, and compute last use position / external escape.
        std::unordered_map<ValueId, size_t> body_pos;
        body_pos.reserve(nbody * 2);
        for (size_t k = 0; k < nbody; k++)
            body_pos[m.blocks[b].body[k]] = k;

        auto used_after = [&](ValueId v, size_t end_idx) -> bool {
            if (v >= ni0)
                return true;
            if (in_shell_ret[v])
                return true;
            for (ValueId u : users[v]) {
                if (u >= ni0 || (m.insts[u].flags & IF_Dead) || !L.live[u])
                    continue;
                if (m.insts[u].block != b)
                    return true;
                auto it = body_pos.find(u);
                if (it == body_pos.end() || it->second > end_idx)
                    return true; // used in terminator or later in b.body
            }
            return false;
        };

        // Partition b.body into maximal blocker-free segments (only original instructions < ni0).
        size_t best_s = 0, best_e = 0;
        ValueId best_mask = 0;
        uint32_t best_score = 0;
        std::vector<std::pair<ValueId, ValueId>> best_outs; // (v_in_span, pre_v_before_span)

        for (size_t seg_lo = 0; seg_lo < nbody;) {
            const ValueId id0 = m.blocks[b].body[seg_lo];
            if (id0 >= ni0 || (m.insts[id0].flags & IF_Dead) || is_span_blocker(m.insts[id0]) || has_fail_inst[id0]) {
                seg_lo++;
                continue;
            }
            size_t seg_hi = seg_lo + 1;
            while (seg_hi < nbody) {
                const ValueId id = m.blocks[b].body[seg_hi];
                if (id >= ni0 || (m.insts[id].flags & IF_Dead) || is_span_blocker(m.insts[id]) || has_fail_inst[id])
                    break;
                seg_hi++;
            }
            if (seg_hi - seg_lo >= 16) {
                // Count narrowed candidate masks dominating seg_lo.
                std::unordered_map<ValueId, uint32_t> mask_cnt;
                for (size_t k = seg_lo; k < seg_hi; k++) {
                    const ValueId id = m.blocks[b].body[k];
                    if (!L.live[id])
                        continue;
                    const IrInst& u = m.insts[id];
                    ValueId ex = 0;
                    if (u.op == Op::LaneSelect)
                        ex = u.args[0];
                    else if (lane::has_effect(u))
                        ex = lane::effect_exec(u);
                    if (!ex)
                        continue;
                    const ValueId mk = extract_mask_from_exec(m, ex);
                    if (!mk || mk >= ni0)
                        continue;
                    const IrInst& mki = m.insts[mk];
                    bool dom_ok =
                        is_hoisted_val(mki.op) || (mki.block < nb0 && mki.block != b && g.dominates(mki.block, b));
                    if (!dom_ok && mki.block == b) {
                        auto it = body_pos.find(mk);
                        dom_ok = (it == body_pos.end() || it->second < k); // phi or earlier in b
                    }
                    if (dom_ok)
                        mask_cnt[mk]++;
                }
                ValueId cand_m = 0;
                uint32_t cand_c = 0;
                for (const auto& [mk, c] : mask_cnt)
                    if (c > cand_c || (c == cand_c && mk < cand_m)) {
                        cand_c = c;
                        cand_m = mk;
                    }
                if (cand_m) {
                    size_t cand_min_s = seg_lo;
                    if (m.insts[cand_m].block == b) {
                        if (auto it = body_pos.find(cand_m); it != body_pos.end() && it->second >= cand_min_s)
                            cand_min_s = it->second + 1;
                    }
                    // Find last index in [cand_min_s, seg_hi) that is masked under cand_m.
                    size_t e_idx = cand_min_s;
                    bool found_e = false;
                    L.masked_memo.clear();
                    L.region_only = nullptr;
                    for (size_t k = seg_hi; k-- > cand_min_s;) {
                        const ValueId id = m.blocks[b].body[k];
                        if (!L.live[id])
                            continue;
                        const IrInst& u = m.insts[id];
                        if ((u.op == Op::LaneSelect && L.masked_exec(u.args[0], cand_m)) ||
                            (lane::has_effect(u) && L.masked_exec(lane::effect_exec(u), cand_m))) {
                            e_idx = k;
                            found_e = true;
                            break;
                        }
                    }
                    if (found_e && e_idx > cand_min_s) {
                        // Include a trailing Bitcast of the final LaneSelect if immediately adjacent.
                        if (e_idx + 1 < seg_hi) {
                            const ValueId nxt = m.blocks[b].body[e_idx + 1];
                            if (m.insts[nxt].op == Op::Bitcast && m.insts[nxt].args[0] == m.blocks[b].body[e_idx])
                                e_idx++;
                        }
                        // Scan backward from e_idx to find maximal valid [s_idx .. e_idx].
                        size_t s_idx = cand_min_s;
                        size_t min_s = cand_min_s;
                        std::vector<std::pair<ValueId, ValueId>> outs;
                        for (size_t k = e_idx + 1; k-- > cand_min_s;) {
                            if (k < min_s) {
                                s_idx = min_s;
                                break;
                            }
                            const ValueId id = m.blocks[b].body[k];
                            if (!L.live[id])
                                continue;
                            const IrInst& u = m.insts[id];
                            if (lane::has_effect(u)) {
                                const ValueId ex = lane::effect_exec(u);
                                if (!ex || !L.masked_exec(ex, cand_m)) {
                                    s_idx = k + 1;
                                    break;
                                }
                            }
                            if (used_after(id, e_idx)) {
                                if (u.ty == Ty::Void || u.ty == Ty::Tuple) {
                                    s_idx = k + 1;
                                    break;
                                }
                                // Find pre_v via LaneSelect old chain strictly before k.
                                ValueId cur = id;
                                bool bitcast_wrap = false;
                                if (m.insts[cur].op == Op::Bitcast) {
                                    cur = m.insts[cur].args[0];
                                    bitcast_wrap = true;
                                }
                                ValueId pre_v = 0;
                                bool chain_ok = false;
                                for (int step = 0; step < 16 && cur < ni0; step++) {
                                    if (m.insts[cur].op == Op::LaneSelect &&
                                        L.masked_exec(m.insts[cur].args[0], cand_m)) {
                                        cur = m.insts[cur].args[2];
                                        auto it = body_pos.find(cur);
                                        if (it == body_pos.end() || it->second < seg_lo) {
                                            pre_v = cur;
                                            chain_ok = true;
                                            break;
                                        }
                                        // Still inside [seg_lo .. k): continue walking old chain.
                                        if (it->second < k) {
                                            pre_v = cur;
                                            chain_ok = true;
                                        }
                                    } else {
                                        break;
                                    }
                                }
                                if (!chain_ok || !pre_v || (!bitcast_wrap && m.insts[pre_v].ty != u.ty) ||
                                    (bitcast_wrap && scalar_bit_width(m.insts[pre_v].ty) != scalar_bit_width(u.ty))) {
                                    s_idx = k + 1;
                                    break;
                                }
                                if (auto it = body_pos.find(pre_v); it != body_pos.end() && it->second >= seg_lo)
                                    min_s = std::max(min_s, it->second + 1);
                                outs.push_back({id, pre_v});
                            }
                        }
                        s_idx = std::max(s_idx, min_s);
                        // Filter outs to only those inside [s_idx .. e_idx] and check profitability.
                        std::vector<std::pair<ValueId, ValueId>> final_outs;
                        for (const auto& [ov, pv] : outs) {
                            auto it = body_pos.find(ov);
                            if (it != body_pos.end() && it->second >= s_idx && it->second <= e_idx)
                                final_outs.push_back({ov, pv});
                        }
                        uint32_t work_ops = 0, mem_ops = 0;
                        bool span_ok = s_idx < e_idx && final_outs.size() <= 24;
                        for (size_t k = s_idx; span_ok && k <= e_idx; k++) {
                            const ValueId id = m.blocks[b].body[k];
                            if (!L.live[id])
                                continue;
                            if (is_mem_or_heavy_op(m.insts[id].op))
                                mem_ops++;
                            if (!is_trivial_op(m.insts[id].op))
                                work_ops++;
                        }
                        const uint32_t score = work_ops + mem_ops * 16;
                        if (span_ok && (work_ops >= 32 || mem_ops >= 2) && score > best_score) {
                            best_score = score;
                            best_s = s_idx;
                            best_e = e_idx;
                            best_mask = cand_m;
                            best_outs = std::move(final_outs);
                        }
                    }
                }
            }
            seg_lo = seg_hi;
        }

        if (!best_mask || best_score == 0)
            continue;

        if (!split_use_idx)
            split_use_idx = std::make_unique<ScopedUseIndex>(m);

        // Split block b into: b (body[0..best_s) + hl_vote + cbr) -> (b_span | b_post), b_span -> b_post.
        const BlockId b_span = new_block(m);
        const BlockId b_post = new_block(m);
        const uint32_t orig_term = m.blocks[b].term;
        const std::vector<BlockId> orig_succs = m.blocks[b].succs;
        const uint32_t pc = m.insts[m.blocks[b].body[best_s]].orig_pc;

        std::vector<ValueId> pre_body(m.blocks[b].body.begin(), m.blocks[b].body.begin() + best_s);
        std::vector<ValueId> span_body(m.blocks[b].body.begin() + best_s, m.blocks[b].body.begin() + best_e + 1);
        std::vector<ValueId> post_body(m.blocks[b].body.begin() + best_e + 1, m.blocks[b].body.end());

        m.blocks[b].body = std::move(pre_body);
        m.blocks[b_span].body = std::move(span_body);
        for (ValueId id : m.blocks[b_span].body)
            m.insts[id].block = b_span;
        m.blocks[b_post].body = std::move(post_body);
        for (ValueId id : m.blocks[b_post].body)
            m.insts[id].block = b_post;
        m.blocks[b_post].term = orig_term;
        if (orig_term)
            m.insts[orig_term].block = b_post;
        m.blocks[b_post].succs = orig_succs;

        // Update successor Phis and shell_returns from b -> b_post.
        for (BlockId s : orig_succs) {
            if (m.blocks[s].dead)
                continue;
            for (ValueId pid : m.blocks[s].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                auto& ex = m.insts[pid].extra;
                for (size_t k = 0; k + 1 < ex.size(); k += 2)
                    if (BlockId(ex[k + 1]) == b)
                        ex[k + 1] = b_post;
            }
        }
        for (ShellReturnState& sr : m.shell_returns)
            if (sr.block == b)
                sr.block = b_post;

        // Emit half-local guard in b, branch b_span -> b_post, and join Phis in b_post.
        m.blocks[b].term = 0;
        const ValueId hl_vote = emit_op(m, b, Op::MaskAny, Ty::B1, {best_mask, 0, 0, 0}, 0, pc);
        m.insts[hl_vote].flags |= IF_HalfLocal;
        set_cbranch(m, b, hl_vote, b_span, b_post, pc);
        set_branch(m, b_span, b_post, pc);

        std::unordered_set<BlockId> span_set{b_span};
        std::unordered_map<ValueId, ValueId> repl;
        std::unordered_set<ValueId> skip_insts;
        repl.reserve(best_outs.size());
        skip_insts.reserve(best_outs.size());
        for (const auto& [ov, pv] : best_outs) {
            const Ty vty = m.insts[ov].ty;
            const uint32_t vpc = m.insts[ov].orig_pc;
            const ValueId skip_v = coerce_pre_base(m, b, vty, pv, vpc);
            IrInst ph{};
            ph.op = Op::Phi;
            ph.ty = vty;
            ph.block = b_post;
            ph.orig_pc = vpc;
            ph.extra = {ov, b_span, skip_v, b};
            const ValueId pid = ValueId(m.insts.size());
            m.insts.push_back(ph);
            m.blocks[b_post].phis.push_back(pid);
            use_index_record(m, pid);
            repl[ov] = pid;
            skip_insts.insert(pid);
        }
        if (!repl.empty())
            replace_uses_outside_map(m, span_set, repl, skip_insts);
        st.half_spans_split++;
        changed = true;
    }

    return changed;
}

} // namespace xlat::ir::regions_detail
