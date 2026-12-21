// pass_waterfall: erases the console compiler's waterfall loop (R6; the second reading's W-1 and P-1).
//
// The loop indexes a value per lane by looping over the lanes' distinct values:
//   H:  loop_exec = Phi(save_exec from pre, next_exec from L)   (the saved copy of exec, a second Phi alike)
//       rfl_k = ReadFirstLane(v_k, loop_exec)
//       iter_exec = loop_exec and every ICmp(EQ, v_k, rfl_k)     (v_cmpx: MaskFromLane(LAnd(MaskLaneBit(exec), ...)))
//       ... the body, for the lanes of iter_exec ...
//   L:  next_exec = MaskAndN2(loop_exec, iter_exec) or MaskXor(loop_exec, iter_exec)
//       CondBranch(MaskAny(next_exec), H, exit)
// On the console each iteration runs the body for the lanes whose v equals the first remaining lane's. Erased, every
// lane runs it once with its own v (rfl_k -> v_k, iter_exec -> save_exec). The two agree when all of these hold, each
// tested where it is written below; tests/ir_waterfall.py holds a counter-example for each:
//  W1 the loop is entered only at H from pre, left only by L's exit edge, and L ends in that CondBranch;
//  W2 iter_exec is exactly loop_exec and the matches of rfl_k against v_k, each rfl_k reads loop_exec, and each v_k is
//     defined outside the loop: an iteration's lanes are exactly those whose v equals its representative's;
//  W3 the loop has no side effect (store, atomic, barrier, export, message) and no cross-lane operation but the rfl_k,
//     their ballot and the latch's vote, nor an implicit-derivative sample at a coordinate made in the loop (its
//     quad's neighbour may be in another iteration): nothing one iteration does is seen by another;
//  W4 every other Phi of H is the same round the loop, or a per-lane merge LaneSelect(MaskLaneBit(iter_exec), new,
//     Phi), or unused: a lane's value changes only in its own iteration, so there it still holds its initial value;
//  W5 no value defined in the loop is used after it, but such a merge (each lane's own result) and the exec masks
//     the erasure replaces. A scalar the loop leaves behind holds the last iteration's value on the console, which
//     the erased loop would give each lane its own of (W-1). That value is the representative's of the group whose
//     first lane is highest, which no one operation computes, so such a loop is kept;
//  W6 no branch inside the loop and no shared-memory operation depends on an rfl_k: erased, it would depend on a
//     per-lane value, which the convergent modes forbid (ir.h 3B).
// Erasing keeps the graph: L's branch is made constant (to the exit), so the Cfg that later passes and the
// structurizer hold stays true (P-1). H's Phis take their entry values.
#include "pass.h"

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

namespace {

constexpr int kMaxDepth = 16;

// W3
bool effect_or_cross_lane(Op op) {
    switch (op) {
    case Op::Barrier:
    case Op::SendMsg:
    case Op::VertexFetch:
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::Export:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::MbcntLo:
    case Op::MbcntHi:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskWqm:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::WorkgroupAny:
    case Op::MovRelWrite:
        return true;
    default:
        return false;
    }
}

// A sample whose level of detail comes from the quad's derivatives (pass_exec_rbw's cross-lane kinds).
bool implicit_lod(const IrInst& i) {
    if (i.op != Op::ImgSample)
        return false;
    const ImgSampleKind k = ImgSampleKind(i.sub);
    return k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
           k == ImgSampleKind::GetLod;
}

bool descriptor_consumer(Op op) {
    switch (op) {
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgGetResinfo:
    case Op::BvhIntersect:
        return true;
    default:
        return false;
    }
}

template <class F> void for_each_operand(const IrInst& ins, F f) {
    if (ins.op == Op::Phi) {
        for (size_t k = 0; k < ins.extra.size(); k += 2)
            f(ins.extra[k]);
        return;
    }
    for (ValueId a : ins.args)
        if (a)
            f(a);
    for (ValueId a : ins.extra)
        if (a)
            f(a);
}

class Waterfall {
  public:
    Waterfall(IrModule& m, const Cfg& g, const PassOptions* opts = nullptr) : m(m), g(g), opts(opts) {}
    void run(PassStats* st);

  private:
    IrModule& m;
    const Cfg& g;
    const PassOptions* opts = nullptr;
    std::vector<std::vector<ValueId>> users;
    std::vector<ValueId> rep;

    // one candidate loop
    BlockId H = 0, pre = 0, L = 0, exit_blk = 0;
    ValueId loop_exec = 0, next_exec = 0, iter_exec = 0, save_exec = 0;
    std::unordered_set<BlockId> blks;
    std::unordered_map<ValueId, ValueId> rfl_to_v;
    std::vector<ValueId> matches; // the ICmp(EQ) of each rfl_k
    bool w5_scalar_mode = false;  // erase pure scalar-escape W5 loop via ReadFirstLane.1 (PartitionNV last group)

    void build_users();
    bool phi_init_back(ValueId p, ValueId& init, ValueId& back) const;
    bool loop_exec_alias(ValueId v) const;
    bool match_tree(ValueId v, bool mask_level, int depth, bool& has_exec);
    bool candidate(BlockId h);
    const char* kept_because(); // the condition that fails, or nullptr
    ValueId merged_from(ValueId v) const;
    void erase();
    void apply_replacements();
};

void Waterfall::build_users() {
    users.assign(m.insts.size(), {});
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        auto add = [&](ValueId id) {
            if (m.insts[id].flags & IF_Dead)
                return;
            for_each_operand(m.insts[id], [&](ValueId a) {
                if (a < users.size())
                    users[a].push_back(id);
            });
        };
        for (ValueId id : B.phis)
            add(id);
        for (ValueId id : B.body)
            add(id);
        if (B.term)
            add(B.term);
    }
}

bool Waterfall::phi_init_back(ValueId p, ValueId& init, ValueId& back) const {
    init = back = 0;
    const auto& ex = m.insts[p].extra;
    for (size_t k = 0; k + 1 < ex.size(); k += 2) {
        if (ex[k + 1] == pre)
            init = ex[k];
        else if (ex[k + 1] == L)
            back = ex[k];
    }
    return init && back;
}

// The loop's exec, or a Phi of H with the same two values (the saved copy s_andn2_wrexec keeps).
bool Waterfall::loop_exec_alias(ValueId v) const {
    if (v == loop_exec)
        return true;
    if (!v || m.insts[v].op != Op::Phi || m.insts[v].block != H || m.insts[v].ty != Ty::Mask)
        return false;
    ValueId i = 0, b = 0;
    return phi_init_back(v, i, b) && i == save_exec && b == next_exec;
}

// W2: v is a conjunction whose leaves are the loop's exec (as a mask, or its lane bit) and matches of an rfl_k
// against its own v_k, reading the loop's exec.
bool Waterfall::match_tree(ValueId v, bool mask_level, int depth, bool& has_exec) {
    if (!v || depth > kMaxDepth)
        return false;
    const IrInst& i = m.insts[v];
    if (mask_level) {
        if (loop_exec_alias(v))
            return has_exec = true;
        if (i.op == Op::MaskAnd)
            return match_tree(i.args[0], true, depth + 1, has_exec) && match_tree(i.args[1], true, depth + 1, has_exec);
        if (i.op == Op::MaskFromLane)
            return match_tree(i.args[0], false, depth + 1, has_exec);
        return false;
    }
    if (i.op == Op::LAnd)
        return match_tree(i.args[0], false, depth + 1, has_exec) && match_tree(i.args[1], false, depth + 1, has_exec);
    if (i.op == Op::MaskLaneBit && loop_exec_alias(i.args[0]))
        return has_exec = true;
    if (i.op == Op::ICmp64 && CmpPred(i.sub & 0xfu) == CmpPred::EQ) {
        const IrInst &p0 = m.insts[i.args[0]], &p1 = m.insts[i.args[1]];
        if (p0.op != Op::Pack64 || p1.op != Op::Pack64)
            return false;
        auto pair_match = [&](ValueId a, ValueId b, ValueId& r, ValueId& x) {
            for (int s = 0; s < 2; s++) {
                const ValueId rc = s ? b : a, xc = s ? a : b;
                const IrInst& ri = m.insts[rc];
                if (ri.op == Op::ReadFirstLane && ri.sub == 0 && ri.args[0] == xc && loop_exec_alias(ri.args[1]) &&
                    blks.count(ri.block) && !blks.count(m.insts[xc].block)) {
                    r = rc;
                    x = xc;
                    return true;
                }
            }
            return false;
        };
        ValueId r0 = 0, x0 = 0, r1 = 0, x1 = 0;
        if (pair_match(p0.args[0], p1.args[0], r0, x0) && pair_match(p0.args[1], p1.args[1], r1, x1)) {
            rfl_to_v[r0] = x0;
            rfl_to_v[r1] = x1;
            matches.push_back(v);
            return true;
        }
        return false;
    }
    if (i.op != Op::ICmp || CmpPred(i.sub & 0xfu) != CmpPred::EQ)
        return false;
    for (int s = 0; s < 2; s++) {
        const ValueId r = i.args[s], x = i.args[1 - s];
        const IrInst& ri = m.insts[r];
        if (ri.op == Op::ReadFirstLane && ri.sub == 0 && ri.args[0] == x && loop_exec_alias(ri.args[1]) &&
            blks.count(ri.block) && !blks.count(m.insts[x].block)) {
            rfl_to_v[r] = x;
            matches.push_back(v);
            return true;
        }
    }
    return false;
}

// W1, and the loop's exec values.
bool Waterfall::candidate(BlockId h) {
    H = h;
    const IrBlock& HB = m.blocks[H];
    if (HB.dead || !g.blocks[H].header || HB.preds.size() != 2)
        return false;
    pre = L = ~0u;
    for (BlockId p : HB.preds)
        (g.is_back(p, H) ? L : pre) = p;
    if (pre == ~0u || L == ~0u || !m.blocks[L].term)
        return false;
    const IrInst& lt = m.insts[m.blocks[L].term];
    if (lt.op != Op::CondBranch)
        return false;
    ValueId cond = lt.args[0];
    bool invert = false;
    if (m.insts[cond].op == Op::LNot)
        invert = true, cond = m.insts[cond].args[0];
    if (m.insts[cond].op != Op::MaskAny)
        return false;
    const BlockId back = invert ? cbranch_fall(lt.imm) : cbranch_taken(lt.imm);
    exit_blk = invert ? cbranch_taken(lt.imm) : cbranch_fall(lt.imm);
    if (back != H || exit_blk == H)
        return false;
    next_exec = m.insts[cond].args[0];

    // the natural loop: H and what reaches L without H; entered only at H, left only by L's exit edge
    blks = {H, L};
    std::vector<BlockId> stk = {L};
    while (!stk.empty()) {
        const BlockId u = stk.back();
        stk.pop_back();
        if (u == H)
            continue;
        for (BlockId p : m.blocks[u].preds)
            if (!m.blocks[p].dead && blks.insert(p).second)
                stk.push_back(p);
    }
    for (BlockId b : blks) {
        if (b != H)
            for (BlockId p : m.blocks[b].preds)
                if (!blks.count(p))
                    return false;
        for (BlockId s : m.blocks[b].succs)
            if (!blks.count(s) && !(b == L && s == exit_blk))
                return false;
    }

    const IrInst& nx = m.insts[next_exec];
    if (nx.op != Op::MaskXor && nx.op != Op::MaskAndN2)
        return false;
    auto is_exec_phi = [&](ValueId v) {
        return v && m.insts[v].op == Op::Phi && m.insts[v].block == H && m.insts[v].ty == Ty::Mask;
    };
    if (is_exec_phi(nx.args[0]))
        loop_exec = nx.args[0], iter_exec = nx.args[1];
    else if (nx.op == Op::MaskXor && is_exec_phi(nx.args[1]))
        loop_exec = nx.args[1], iter_exec = nx.args[0];
    else
        return false;
    ValueId back_v = 0;
    return phi_init_back(loop_exec, save_exec, back_v) && back_v == next_exec;
}

// Strip lossless 32-bit Bitcast/Copy wrappers around a per-lane merge (e.g. f32 Phi bitcast to u32 for ImgSample
// LaneSelect and bitcast back to f32).
static ValueId strip_cast(const IrModule& m, ValueId v) {
    for (int d = 0; d < kMaxDepth && v; d++) {
        const Op o = m.insts[v].op;
        if (o != Op::Bitcast && o != Op::Copy)
            return v;
        v = m.insts[v].args[0];
    }
    return v;
}

// Below a chain of LaneSelect(MaskLaneBit(iter_exec), new, old) (a register written more than once in an
// iteration), the value the iteration's lanes leave alone.
ValueId Waterfall::merged_from(ValueId v) const {
    for (int d = 0; d < kMaxDepth; d++) {
        v = strip_cast(m, v);
        const IrInst& i = m.insts[v];
        if (i.op != Op::LaneSelect || m.insts[i.args[0]].op != Op::MaskLaneBit ||
            m.insts[i.args[0]].args[0] != iter_exec)
            return v;
        v = i.args[2];
    }
    return 0;
}

const char* Waterfall::kept_because() {
    rfl_to_v.clear();
    matches.clear();
    w5_scalar_mode = false;
    bool has_exec = false;
    if (!match_tree(iter_exec, true, 0, has_exec) || !has_exec || rfl_to_v.empty())
        return "W2 not exactly the loop's exec and matches";

    // the values that depend on an rfl_k inside the loop (W6)
    std::unordered_set<ValueId> tainted;
    std::vector<ValueId> work;
    for (const auto& [r, v] : rfl_to_v)
        tainted.insert(r), work.push_back(r);
    for (ValueId c : matches)
        tainted.insert(c); // a match is true in every lane once erased: not per-lane, and not followed
    while (!work.empty()) {
        const ValueId x = work.back();
        work.pop_back();
        for (ValueId u : users[x])
            if (blks.count(m.insts[u].block) && !std::count(matches.begin(), matches.end(), u) &&
                tainted.insert(u).second)
                work.push_back(u);
    }

    for (BlockId b : blks) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            // A value of next_exec alone (the latch's vote, or the mask read as data) is that of no lanes at the exit
            // on the console and once erased; read inside the loop it is another iteration's.
            const bool of_next =
                (ins.op == Op::MaskAny || ins.op == Op::MaskLo || ins.op == Op::MaskHi) && ins.args[0] == next_exec;
            const bool used_inside = std::any_of(users[id].begin(), users[id].end(), [&](ValueId u) {
                return !(m.insts[u].flags & IF_Dead) && blks.count(m.insts[u].block) && u != m.blocks[L].term;
            });
            if (of_next && !used_inside)
                continue;
            const bool live =
                std::any_of(users[id].begin(), users[id].end(),
                            [&](ValueId u) { return !(m.insts[u].flags & IF_Dead); }) ||
                std::any_of(m.shell_returns.begin(), m.shell_returns.end(), [&](const ShellReturnState& sr) {
                    if (sr.exec == id || sr.scc == id)
                        return true;
                    return std::any_of(sr.regs.begin(), sr.regs.end(), [&](const auto& r) { return r.second == id; });
                });
            if ((ins.op == Op::MaskLo || ins.op == Op::MaskHi) && !live)
                continue;
            if (effect_or_cross_lane(ins.op) || (ins.flags & (IF_Glc | IF_Dlc)))
                return "W3 a side effect, coherent access, or cross-lane operation";
            if (implicit_lod(ins)) // its quad's derivative reads a neighbour's coordinate, made in another iteration
                for (uint32_t k = 0; k < img_meta_naddr(ins.imm) && k < ins.extra.size(); k++)
                    if (blks.count(m.insts[ins.extra[k]].block))
                        return "W3 an implicit-derivative sample at a coordinate made in the loop";
            if ((ins.op == Op::ReadFirstLane && !rfl_to_v.count(id) && live) || (ins.op == Op::MaskAny && used_inside))
                return "W3 another first-lane read or vote"; // (a vote used only after the loop is W5's)
            if (ins.op == Op::LdsRead && tainted.count(ins.args[0]))
                return "W6 a shared-memory read at the representative's address";
        }
        const ValueId t = m.blocks[b].term;
        if (b != L && t && m.insts[t].op == Op::CondBranch && tainted.count(m.insts[t].args[0]))
            return "W6 a branch on the representative's value";
    }

    // W4: H's other Phis
    bool has_merge_phi = false;
    for (ValueId p : m.blocks[H].phis) {
        if ((m.insts[p].flags & IF_Dead) || loop_exec_alias(p))
            continue;
        ValueId init = 0, back = 0;
        if (!phi_init_back(p, init, back))
            return "W4 a Phi without both values";
        const bool used_after =
            std::any_of(users[p].begin(), users[p].end(), [&](ValueId u) { return !blks.count(m.insts[u].block); });
        if (back == p || back == init)
            continue;
        if (used_after) // W5: on the console it holds the start of the last iteration
            return "W5 a Phi that changes round the loop is used after it";
        const ValueId bs = strip_cast(m, back);
        const bool merge = m.insts[bs].op == Op::LaneSelect && merged_from(bs) == p;
        // unused: nothing reads the Phi but its next value, and nothing reads that but the Phi (W4-1: a value updated
        // and then read in the iteration is used)
        auto only = [&](ValueId v, ValueId by) {
            return std::all_of(users[v].begin(), users[v].end(),
                               [&](ValueId u) { return u == by || (m.insts[u].flags & IF_Dead); });
        };
        const bool unused = only(p, back) && only(back, p);
        if (!merge && !unused)
            return "W4 a Phi that is no per-lane merge under the iteration's exec";
        if (merge)
            has_merge_phi = true;
    }

    // W5: what the loop defines and is used after it
    auto escapes_ok = [&](ValueId v) {
        const IrInst& i = m.insts[v];
        const bool of_next =
            (i.op == Op::MaskAny || i.op == Op::MaskLo || i.op == Op::MaskHi) && i.args[0] == next_exec;
        if (v == next_exec || of_next) // no lanes at the exit, on the console and once erased (not iter_exec: there
            return true;               // the last group's lanes, once erased every lane's: W5-1)
        const ValueId vs = strip_cast(m, v);
        const ValueId from = m.insts[vs].op == Op::LaneSelect ? merged_from(vs) : 0;
        return from && m.insts[from].op == Op::Phi && m.insts[from].block == H;
    };
    std::vector<ValueId> w5_escapes;
    for (BlockId b : blks)
        for (ValueId id : m.blocks[b].body) {
            if (m.insts[id].flags & IF_Dead)
                continue;
            for (ValueId u : users[id])
                if (!blks.count(m.insts[u].block) && !escapes_ok(id)) {
                    w5_escapes.push_back(id);
                    break;
                }
        }
    for (const ShellReturnState& sr : m.shell_returns) {
        auto out = [&](ValueId v) { return v && blks.count(m.insts[v].block) && !escapes_ok(v); };
        if (out(sr.exec) || out(sr.scc) ||
            std::any_of(sr.regs.begin(), sr.regs.end(), [&](const auto& r) { return out(r.second); }))
            return "W5 a value of the loop other than a per-lane merge is written back";
    }
    if (!w5_escapes.empty()) {
        // W5 scalar-only waterfall erasure (Wave32 compute with SPV_NV_shader_subgroup_partitioned):
        // when the loop has a single 32-bit key `v_k`, no per-lane LaneSelect merge Phis, and every escaping value
        // depends solely on `rfl` (no exec/iter_exec dependency and only scalar loads + pure ALU), replacing
        // `rfl` with `ReadFirstLane.1(v_k, save_exec)` (PartitionNV + FindILsb + UMax + Shuffle) computes the exact
        // last-iteration representative key in O(1) without looping.
        if (opts && opts->subgroup_partitioned && m.wave == 32 && m.stage == Stage::compute && !m.compute_shell &&
            m.shell_returns.empty() && !has_merge_phi && rfl_to_v.size() == 1 && blks.size() == 1) {
            const auto [rfl_id, key_v] = *rfl_to_v.begin();
            if (m.insts[rfl_id].sub == 0 && m.insts[key_v].ty == Ty::U32) {
                auto scalar_op_ok = [&](const IrInst& ins) -> bool {
                    if (ins.op == Op::SLoad)
                        return ins.args[3] == 0;
                    if (ins.op == Op::SBufferLoad || ins.op == Op::UboLoad)
                        return true;
                    if (ins.op == Op::LaneSelect || ins.op == Op::Phi || ins.op == Op::ReadFirstLane ||
                        ins.op == Op::MaskFromLane || ins.op == Op::MaskLaneBit || ins.op == Op::MaskAnd ||
                        ins.op == Op::MaskAndN2 || ins.op == Op::MaskOr || ins.op == Op::MaskXor ||
                        ins.op == Op::MaskNot || ins.op == Op::MaskSelect || ins.op == Op::MaskAny ||
                        ins.op == Op::MaskBfm || ins.op == Op::MaskFromBits)
                        return false;
                    if (ins.op == Op::BufLoad || ins.op == Op::BufLoadFmt || ins.op == Op::GlobalLoad ||
                        ins.op == Op::LdsRead || ins.op == Op::ImgLoad || ins.op == Op::ImgSample ||
                        ins.op == Op::ImgGetResinfo || ins.op == Op::BvhIntersect || ins.op == Op::RayQuery ||
                        ins.op == Op::RayQueryInit || ins.op == Op::RayQueryProceed || ins.op == Op::RayQueryConfirm ||
                        ins.op == Op::RayQueryInfo)
                        return false;
                    return !effect_or_cross_lane(ins.op);
                };
                std::unordered_set<ValueId> visited;
                std::vector<ValueId> stk = w5_escapes;
                bool ok = true;
                while (!stk.empty() && ok) {
                    const ValueId x = stk.back();
                    stk.pop_back();
                    if (!x || !blks.count(m.insts[x].block) || x == rfl_id)
                        continue;
                    if (!visited.insert(x).second)
                        continue;
                    if (x == loop_exec || x == iter_exec || x == next_exec || loop_exec_alias(x) ||
                        std::count(matches.begin(), matches.end(), x)) {
                        ok = false;
                        break;
                    }
                    const IrInst& xi = m.insts[x];
                    if (!scalar_op_ok(xi)) {
                        ok = false;
                        break;
                    }
                    for_each_operand(xi, [&](ValueId a) {
                        if (a && blks.count(m.insts[a].block))
                            stk.push_back(a);
                    });
                }
                if (ok) {
                    w5_scalar_mode = true;
                    return nullptr;
                }
            }
        }
        return "W5 a value of the loop other than a per-lane merge is used after it";
    }
    return nullptr;
}

void Waterfall::erase() {
    if (w5_scalar_mode) {
        const auto [rfl_id, key_v] = *rfl_to_v.begin();
        m.insts[rfl_id].sub = 1;
        m.insts[rfl_id].args[0] = key_v;
        m.insts[rfl_id].args[1] = save_exec;
        for (ValueId c : matches) {
            rep[c] = m.cbool(true);
            m.insts[c].flags |= IF_Dead;
        }
        rep[iter_exec] = save_exec;
        rep[next_exec] = m.cmask(false);
        m.insts[iter_exec].flags |= IF_Dead;
        m.insts[next_exec].flags |= IF_Dead;
        IrBlock& HB = m.blocks[H];
        for (ValueId p : HB.phis) {
            ValueId init = 0, back = 0;
            phi_init_back(p, init, back);
            rep[p] = init;
            m.insts[p].flags |= IF_Dead;
        }
        HB.phis.clear();
        HB.dewaterfalled = true;
        IrInst& lt = m.insts[m.blocks[L].term];
        lt.args[0] = m.cbool(cbranch_taken(lt.imm) == exit_blk);
        return;
    }
    // rfl_k -> v_k, and the descriptor operations they reach carry a per-lane descriptor
    std::unordered_set<ValueId> seen;
    std::vector<ValueId> work;
    std::vector<ValueId> guarded_sloads;
    std::vector<ValueId> guarded_sbufs;
    for (const auto& [r, v] : rfl_to_v) {
        rep[r] = v;
        m.insts[r].flags |= IF_Dead;
        seen.insert(r), work.push_back(r);
    }
    while (!work.empty()) {
        const ValueId x = work.back();
        work.pop_back();
        for (ValueId u : users[x]) {
            if ((m.insts[u].flags & IF_Dead) || std::count(matches.begin(), matches.end(), u))
                continue; // the data a representative reaches, not the iteration's exec (every operation's operand)
            if (descriptor_consumer(m.insts[u].op))
                m.insts[u].flags |= IF_NonUniform; // and on: a table load's words are the image operation's (WE-1)
            if (blks.count(m.insts[u].block) && seen.insert(u).second) {
                if (m.insts[u].op == Op::SLoad)
                    guarded_sloads.push_back(u);
                else if (m.insts[u].op == Op::SBufferLoad)
                    guarded_sbufs.push_back(u);
                work.push_back(u);
            }
        }
    }
    // On the console the waterfall loop only ever loads for active lanes of save_exec; erased, an inactive lane's
    // v_k may hold garbage from another path. Guard every tainted scalar load under MaskLaneBit(save_exec) so
    // inactive lanes route to the safe address (SLoad via args[3] exec_b1; SBufferLoad via NUM_RECORDS = 0).
    if (!guarded_sloads.empty() || !guarded_sbufs.empty()) {
        bool all_on = false;
        ValueId exec_b1 = 0;
        if (m.is_const_mask(save_exec, all_on) && all_on) {
            exec_b1 = m.cbool(true);
        } else {
            IrInst eb{};
            eb.op = Op::MaskLaneBit;
            eb.ty = Ty::B1;
            eb.block = H;
            eb.args[0] = save_exec;
            eb.orig_pc = m.blocks[H].term ? m.insts[m.blocks[H].term].orig_pc : 0;
            exec_b1 = ValueId(m.insts.size());
            m.insts.push_back(eb);
            m.blocks[H].body.insert(m.blocks[H].body.begin(), exec_b1);
        }
        auto insert_before = [&](BlockId b, ValueId target, ValueId ins_id) {
            auto& body = m.blocks[b].body;
            auto it = std::find(body.begin(), body.end(), target);
            body.insert(it, ins_id);
        };
        for (ValueId sid : guarded_sloads) {
            const ValueId prev = m.insts[sid].args[3];
            if (!prev || prev == exec_b1) {
                m.insts[sid].args[3] = exec_b1;
            } else {
                const BlockId sb = m.insts[sid].block;
                const uint32_t pc = m.insts[sid].orig_pc;
                IrInst land{};
                land.op = Op::LAnd;
                land.ty = Ty::B1;
                land.block = sb;
                land.args[0] = prev;
                land.args[1] = exec_b1;
                land.orig_pc = pc;
                const ValueId lid = ValueId(m.insts.size());
                m.insts.push_back(land);
                insert_before(sb, sid, lid);
                m.insts[sid].args[3] = lid;
            }
        }
        for (ValueId bid : guarded_sbufs) {
            const BlockId sb = m.insts[bid].block;
            const uint32_t pc = m.insts[bid].orig_pc;
            const ValueId old_w2 = m.insts[bid].args[2];
            const ValueId zero = m.c32(0);
            IrInst sel{};
            sel.op = Op::Select;
            sel.ty = Ty::U32;
            sel.block = sb;
            sel.args[0] = exec_b1;
            sel.args[1] = old_w2;
            sel.args[2] = zero;
            sel.orig_pc = pc;
            const ValueId sel_id = ValueId(m.insts.size());
            m.insts.push_back(sel);
            insert_before(sb, bid, sel_id);
            m.insts[bid].args[2] = sel_id;
        }
        rep.resize(m.insts.size(), 0);
        users.resize(m.insts.size());
    }
    for (ValueId c : matches) {
        rep[c] = m.cbool(true);
        m.insts[c].flags |= IF_Dead;
    }
    rep[iter_exec] = save_exec;
    rep[next_exec] = m.cmask(false);
    m.insts[iter_exec].flags |= IF_Dead;
    m.insts[next_exec].flags |= IF_Dead;
    IrBlock& HB = m.blocks[H];
    for (ValueId p : HB.phis) {
        ValueId init = 0, back = 0;
        phi_init_back(p, init, back);
        rep[p] = init;
        m.insts[p].flags |= IF_Dead;
    }
    HB.phis.clear();
    HB.dewaterfalled = true;
    // P-1: the back edge stays in the graph, never taken
    IrInst& lt = m.insts[m.blocks[L].term];
    lt.args[0] = m.cbool(cbranch_taken(lt.imm) == exit_blk);
}

void Waterfall::run(PassStats* st) {
    // In rounds, each over the program as the last left it: an erased inner loop leaves its outer one a candidate.
    for (bool any = true; any;) {
        any = false;
        build_users();
        rep.assign(m.insts.size(), 0);
        for (BlockId h : m.rpo) {
            if (!candidate(h) || kept_because())
                continue;
            erase();
            any = true;
            if (st)
                st->waterfalls_erased++;
        }
        if (any)
            apply_replacements();
    }
}

void Waterfall::apply_replacements() {
    rep.resize(m.insts.size(), 0);
    auto fix = [&](ValueId v) {
        for (uint32_t guard = 0; v && v < rep.size() && rep[v] && rep[v] != v && guard < 64; guard++)
            v = rep[v];
        return v;
    };
    auto fix_inst = [&](ValueId id) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k < ins.extra.size(); k += 2)
                ins.extra[k] = fix(ins.extra[k]);
            return;
        }
        for (ValueId& a : ins.args)
            a = fix(a);
        for (ValueId& a : ins.extra)
            a = fix(a);
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            fix_inst(id);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        if (B.term)
            fix_inst(B.term);
    }
    for (ShellReturnState& sr : m.shell_returns) {
        sr.exec = fix(sr.exec);
        sr.scc = fix(sr.scc);
        for (auto& r : sr.regs)
            r.second = fix(r.second);
    }
}

// Compute early-exit flattening before a workgroup barrier (22516, 24659):
// When a compute shader has `if (!MaskAny(e)) return; ... Op::Barrier ...` so the barrier sits in non-group-uniform
// control flow only because an all-masked wave exits early, prove that running the body with `e == 0` executes zero
// side effects, zero unguarded vector loads, only group-uniform scalar loads, no cycles, and the exact same barriers
// as an active wave; then fold the early-exit branch to always fall through so prune_const_branches restores
// group-uniformity before pass_uniformity.
void flatten_early_exit_for_barrier(IrModule& m) {
    if (m.stage != Stage::compute || m.compute_shell)
        return;
    const size_t nb = m.blocks.size();
    std::vector<uint8_t> has_barrier(nb, 0);
    bool any_barrier = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::Barrier) {
                has_barrier[b] = 1;
                any_barrier = true;
            }
        }
    }
    if (!any_barrier)
        return;

    auto is_pure_return = [&](BlockId b) {
        if (b >= nb || m.blocks[b].dead)
            return false;
        const IrBlock& B = m.blocks[b];
        if (!B.term || m.insts[B.term].op != Op::Return)
            return false;
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
                return false;
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                return false;
        return true;
    };

    auto match_mask_any = [&](BlockId b, ValueId& e, BlockId& any_s, BlockId& none_s) {
        const IrBlock& B = m.blocks[b];
        if (B.dead || !B.term || m.insts[B.term].op != Op::CondBranch || B.succs.size() != 2)
            return false;
        const IrInst& br = m.insts[B.term];
        ValueId c = br.args[0];
        bool neg = false;
        if (m.insts[c].op == Op::LNot) {
            neg = true;
            c = m.insts[c].args[0];
        }
        if (m.insts[c].op != Op::MaskAny)
            return false;
        e = m.insts[c].args[0];
        any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
        none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
        return true;
    };

    auto mem_exec_op = [&](const IrInst& ins, bool& is_mem_or_effect) -> ValueId {
        is_mem_or_effect = true;
        switch (ins.op) {
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::BufStore:
        case Op::BufStoreFmt:
        case Op::BufAtomic:
            return ins.extra.size() > 3 ? ins.extra[3] : 0;
        case Op::GlobalLoad:
        case Op::GlobalStore:
        case Op::GlobalAtomic:
            return !ins.extra.empty() ? ins.extra[0] : 0;
        case Op::LdsRead:
            return ins.args[1];
        case Op::LdsWrite:
        case Op::LdsAtomic:
            return ins.args[3];
        case Op::ImgSample:
        case Op::ImgLoad:
        case Op::ImgStore:
        case Op::ImgAtomic:
        case Op::ImgGetResinfo:
        case Op::BvhIntersect:
            return ins.args[0];
        default:
            is_mem_or_effect = false;
            return 0;
        }
    };

    auto gu_entry = [](EntryKind k) {
        switch (k) {
        case EntryKind::RootArg:
        case EntryKind::DriverZero:
        case EntryKind::ResBase:
        case EntryKind::SmpBase:
        case EntryKind::SafeAddr:
        case EntryKind::RootTableAddrLo:
        case EntryKind::RootTableAddrHi:
        case EntryKind::GroupId:
        case EntryKind::MeshGroupId:
            return true;
        default:
            return false;
        }
    };

    for (BlockId b : m.rpo) {
        ValueId e = 0;
        BlockId any_s = 0, none_s = 0;
        if (!match_mask_any(b, e, any_s, none_s) || !is_pure_return(none_s))
            continue;
        bool cval = false;
        if (m.is_const_mask(e, cval))
            continue;

        // Track group-uniform values (no Pass_Uniformity yet) and values guaranteed 0 when e == 0.
        std::vector<uint8_t> z_memo(m.insts.size(), 0); // 0=unknown, 1=zero, 2=not zero, 3=busy
        std::vector<uint8_t> g_memo(m.insts.size(), 0); // 0=unknown, 1=gu, 2=not gu, 3=busy
        std::vector<uint8_t> reached(nb, 0);

        const ValueId e_lane_b1 = m.insts[e].op == Op::MaskFromLane ? m.insts[e].args[0] : 0;

        std::function<bool(ValueId)> is_zero = [&](ValueId v) -> bool {
            if (!v || v >= z_memo.size())
                return false;
            if (v == e || (e_lane_b1 && v == e_lane_b1))
                return true;
            if (z_memo[v])
                return z_memo[v] == 1;
            z_memo[v] = 3;
            const IrInst& ins = m.insts[v];
            bool r = false;
            switch (ins.op) {
            case Op::MaskConst:
            case Op::ConstBool:
                r = ins.imm == 0;
                break;
            case Op::Copy:
            case Op::MaskLaneBit:
            case Op::MaskFromLane:
                r = is_zero(ins.args[0]);
                break;
            case Op::MaskAnd:
            case Op::LAnd:
                r = is_zero(ins.args[0]) || is_zero(ins.args[1]);
                break;
            case Op::MaskAndN2:
                r = is_zero(ins.args[0]);
                break;
            case Op::Phi: {
                // Only reached predecessors can flow into a Phi under e == 0; conservative if any reached pred is
                // non-zero or if no reached pred exists yet.
                bool any_p = false, all_z = true;
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const BlockId pred = BlockId(ins.extra[k + 1]);
                    if (pred < nb && reached[pred]) {
                        any_p = true;
                        if (!is_zero(ins.extra[k])) {
                            all_z = false;
                            break;
                        }
                    }
                }
                r = any_p && all_z;
                break;
            }
            default:
                break;
            }
            z_memo[v] = r ? 1 : 2;
            return r;
        };

        std::function<bool(ValueId)> is_gu = [&](ValueId v) -> bool {
            if (!v || v >= g_memo.size())
                return false;
            if (g_memo[v])
                return g_memo[v] == 1;
            g_memo[v] = 3;
            const IrInst& ins = m.insts[v];
            bool r = false;
            if (ins.op == Op::Const32 || ins.op == Op::Const64 || ins.op == Op::ConstBool || ins.op == Op::MaskConst ||
                ins.op == Op::Undef || ins.op == Op::GetPc64) {
                r = true;
            } else if (ins.op == Op::Entry) {
                r = gu_entry(entry_kind(ins.imm));
            } else if ((ins.op >= Op::IAdd && ins.op <= Op::ICmp16) ||
                       (ins.op >= Op::FAdd && ins.op <= Op::CvtPkU8F32) ||
                       (ins.op >= Op::LNot && ins.op <= Op::Select) || ins.op == Op::Copy || ins.op == Op::Bitcast ||
                       ins.op == Op::Addr48SignExt || ins.op == Op::Pack64 || ins.op == Op::Lo32 ||
                       ins.op == Op::Hi32 || ins.op == Op::Extract || ins.op == Op::UboLoad ||
                       ((ins.op == Op::SLoad || ins.op == Op::SBufferLoad) && !(ins.flags & (IF_Glc | IF_Dlc)))) {
                r = true;
                for_each_operand(ins, [&](ValueId a) {
                    if (r && !is_gu(a))
                        r = false;
                });
            }
            g_memo[v] = r ? 1 : 2;
            return r;
        };

        // Check whether `stop` post-dominates `start` with zero live barriers in region(start, stop),
        // OR (when stop == UINT32_MAX) zero live barriers are reachable from `start`.
        auto arm_barrier_safe = [&](BlockId start, uint32_t stop) -> bool {
            std::vector<uint8_t> seen(nb, 0);
            std::vector<BlockId> stk{start};
            while (!stk.empty()) {
                const BlockId x = stk.back();
                stk.pop_back();
                if (x == stop || x >= nb || seen[x] || m.blocks[x].dead)
                    continue;
                seen[x] = 1;
                if (has_barrier[x])
                    return false;
                const IrBlock& XB = m.blocks[x];
                if (stop != UINT32_MAX && XB.succs.empty())
                    return false; // reached Return/exit without passing through stop
                for (BlockId s : XB.succs)
                    stk.push_back(s);
            }
            return true;
        };

        // Simulate e == 0 forward from any_s, verifying acyclicity, safe control flow, safe ops, and >= 1 barrier.
        std::vector<uint8_t> color(nb, 0); // 0=unvisited, 1=on stack, 2=done
        uint32_t barriers_reached = 0;
        bool ok = true;
        std::function<void(BlockId)> dfs = [&](BlockId x) {
            if (!ok || x >= nb || m.blocks[x].dead) {
                ok = false;
                return;
            }
            if (color[x] == 1) {
                ok = false; // cycle reachable under e == 0
                return;
            }
            if (color[x] == 2)
                return;
            color[x] = 1;
            reached[x] = 1;
            const IrBlock& XB = m.blocks[x];
            for (ValueId id : XB.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::Barrier) {
                    barriers_reached++;
                    continue;
                }
                if (ins.op == Op::SendMsg || ins.op == Op::SetRegMode || ins.op == Op::Export ||
                    ins.op == Op::VertexFetch || ins.op == Op::MovRelWrite || ins.op == Op::ReadFirstLane ||
                    ins.op == Op::ReadLane || ins.op == Op::WriteLane || ins.op == Op::WorkgroupAny ||
                    implicit_lod(ins)) {
                    ok = false;
                    return;
                }
                if (ins.op == Op::SLoad || ins.op == Op::SBufferLoad || ins.op == Op::UboLoad) {
                    if (ins.flags & (IF_Glc | IF_Dlc)) {
                        ok = false;
                        return;
                    }
                    for_each_operand(ins, [&](ValueId a) {
                        if (!is_gu(a))
                            ok = false;
                    });
                    if (!ok)
                        return;
                    continue;
                }
                bool is_mem = false;
                const ValueId ex = mem_exec_op(ins, is_mem);
                if (is_mem && (!ex || !is_zero(ex))) {
                    ok = false;
                    return;
                }
            }
            if (!XB.term) {
                ok = false;
                return;
            }
            const IrInst& tr = m.insts[XB.term];
            if (tr.op == Op::Return) {
                // clean termination
            } else if (tr.op == Op::Branch) {
                dfs(BlockId(tr.imm));
            } else if (tr.op == Op::CondBranch) {
                ValueId xe = 0;
                BlockId xa = 0, xn = 0;
                if (match_mask_any(x, xe, xa, xn) && is_zero(xe)) {
                    const bool case_a = arm_barrier_safe(xa, xn);
                    const bool case_b = !case_a && is_pure_return(xn) && arm_barrier_safe(xa, UINT32_MAX);
                    if (!case_a && !case_b) {
                        ok = false;
                        return;
                    }
                    dfs(xn);
                } else if (is_gu(tr.args[0])) {
                    dfs(cbranch_taken(tr.imm));
                    dfs(cbranch_fall(tr.imm));
                } else {
                    ok = false;
                    return;
                }
            } else {
                ok = false;
                return;
            }
            color[x] = 2;
        };

        dfs(any_s);
        if (ok && barriers_reached > 0) {
            IrInst& br = m.insts[m.blocks[b].term];
            br.args[0] = m.cbool(cbranch_taken(br.imm) == any_s);
        }
    }
}

} // namespace

void pass_waterfall(IrModule& m, const Cfg& g, PassStats* st, const PassOptions* opts) {
    m.passes_run |= Pass_Waterfall;
    Waterfall(m, g, opts).run(st);
    flatten_early_exit_for_barrier(m);
}

} // namespace xlat::ir
