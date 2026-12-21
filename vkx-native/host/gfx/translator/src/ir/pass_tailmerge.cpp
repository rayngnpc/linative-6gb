// ===================================================================================================================
// pass_tailmerge.cpp — Exact Common-Tail Block Merging on Lifted SSA IR
//
// Iteratively merges basic blocks that have identical live instruction sequences, identical terminators, identical
// ordered successors, identical enclosing loop sets, and compatible successor-Phi outputs, bottom-up to a fixed
// point.
//
// Soundness invariants:
//   1. Exact body & terminator equality: compares (op, ty, sub, fp_mode, nresults, flags & 0xffffu, imm, extra.size())
//      and intra-block operand positions. Distinct GetPc64 offsets live in `ins.imm` and never merge.
//   2. Convergence & effect safety: blocks containing workgroup sync/barriers, LDS ops, exports/messages/calls,
//      cross-lane ops (DPP/PermLane/Swizzle/Bpermute/ReadLane/WriteLane/ReadFirstLane/MaskWqm/MaskPopCount/
//      MaskFirstOne/Mbcnt*), implicit-LOD ImgSample, or ShellReturnState are never merged. Multi-wave wave64 blocks
//      containing MaskFromLane are skipped so merging never creates new non-GU v_xchg LockstepRegions.
//   3. Exact SSA dominance: a block is eligible only if every use of every value defined in it (Phi or body) is
//      either inside the same block or a Phi incoming pair `(v, b)` in an immediate successor. Merged external inputs
//      and pass-through successor Phis are threaded cleanly into deduplicated Phis at the representative block;
//      UboLoad bases are matched exactly and Ty::Tuple values are never Phi'd.
//   4. CFG reducibility: loop headers and self-loops are skipped, and the enclosing loop-header set hash `loop_sig`
//      is part of the block equivalence key so blocks in different loops never merge (zero irreducible edges created).
// ===================================================================================================================

#include "pass.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir {

namespace {

constexpr uint32_t kNo = 0xffffffffu;

bool is_implicit_lod_sample(uint8_t sub) {
    const ImgSampleKind k = ImgSampleKind(sub);
    return k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
           k == ImgSampleKind::GetLod;
}

bool is_disallowed_tailmerge_op(const IrModule& m, const IrInst& ins, bool multi_wave64) {
    switch (ins.op) {
    case Op::Barrier:
    case Op::WorkgroupAny:
    case Op::SendMsg:
    case Op::Export:
    case Op::Call:
    case Op::SetRegMode:
    case Op::MovRelRead:
    case Op::MovRelWrite:
    case Op::LdsRead:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::ReadFirstLane:
    case Op::MaskWqm:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MbcntLo:
    case Op::MbcntHi:
        return true;
    case Op::ImgSample:
        return m.stage == Stage::pixel || is_implicit_lod_sample(ins.sub);
    case Op::MaskFromLane:
        return multi_wave64;
    default:
        return false;
    }
}

void hash_mix(uint64_t& h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
}

struct OperandTag {
    uint8_t kind = 0; // 0 = none, 1 = local body idx, 2 = ext (by Ty), 3 = exact ValueId (e.g. UboLoad base)
    uint32_t val = 0;

    bool operator==(const OperandTag& o) const noexcept { return kind == o.kind && val == o.val; }
};

struct InstSig {
    Op op = Op::Invalid;
    Ty ty = Ty::Void;
    uint8_t sub = 0;
    uint8_t fp_mode = 0;
    uint8_t nresults = 1;
    uint32_t flags = 0;
    uint64_t imm = 0;
    OperandTag args[4];
    std::vector<OperandTag> extra;

    bool operator==(const InstSig& o) const noexcept {
        return op == o.op && ty == o.ty && sub == o.sub && fp_mode == o.fp_mode && nresults == o.nresults &&
               flags == o.flags && imm == o.imm && args[0] == o.args[0] && args[1] == o.args[1] &&
               args[2] == o.args[2] && args[3] == o.args[3] && extra == o.extra;
    }
};

struct BlockKey {
    uint64_t loop_sig = 0;
    Op term_op = Op::Invalid;
    uint8_t term_sub = 0;
    uint32_t term_flags = 0;
    OperandTag term_cond;
    std::vector<BlockId> succs;
    std::vector<InstSig> body;
    std::vector<OperandTag> succ_phi_out; // positional outputs into live Phis of deduped succs

    bool operator==(const BlockKey& o) const noexcept {
        return loop_sig == o.loop_sig && term_op == o.term_op && term_sub == o.term_sub && term_flags == o.term_flags &&
               term_cond == o.term_cond && succs == o.succs && body == o.body && succ_phi_out == o.succ_phi_out;
    }
};

uint64_t hash_block_key(const BlockKey& k) {
    uint64_t h = 0xcbf29ce484222325ull;
    hash_mix(h, k.loop_sig);
    hash_mix(h, (uint64_t(k.term_op) << 40) | (uint64_t(k.term_sub) << 32) | k.term_flags);
    hash_mix(h, (uint64_t(k.term_cond.kind) << 32) | k.term_cond.val);
    hash_mix(h, k.succs.size());
    for (BlockId s : k.succs)
        hash_mix(h, s);
    hash_mix(h, k.body.size());
    for (const InstSig& s : k.body) {
        hash_mix(h, (uint64_t(s.op) << 48) | (uint64_t(s.ty) << 40) | (uint64_t(s.sub) << 32) |
                        (uint64_t(s.fp_mode) << 24) | (uint64_t(s.nresults) << 16) | s.flags);
        hash_mix(h, s.imm);
        for (int i = 0; i < 4; i++)
            hash_mix(h, (uint64_t(s.args[i].kind) << 32) | s.args[i].val);
        hash_mix(h, s.extra.size());
        for (const OperandTag& t : s.extra)
            hash_mix(h, (uint64_t(t.kind) << 32) | t.val);
    }
    hash_mix(h, k.succ_phi_out.size());
    for (const OperandTag& t : k.succ_phi_out)
        hash_mix(h, (uint64_t(t.kind) << 32) | t.val);
    return h;
}

struct PhiKey {
    Ty ty = Ty::Void;
    std::vector<std::pair<BlockId, ValueId>> arms; // sorted by BlockId

    bool operator==(const PhiKey& o) const noexcept { return ty == o.ty && arms == o.arms; }
};

struct PhiKeyHash {
    size_t operator()(const PhiKey& k) const noexcept {
        uint64_t h = uint64_t(k.ty);
        for (const auto& [b, v] : k.arms)
            hash_mix(h, (uint64_t(b) << 32) | v);
        return size_t(h);
    }
};

// Operand tag inside an isomorphic natural loop:
//   0 = none
//   1 = loop-local body def: val = (blk_idx << 16) | inst_idx
//   2 = loop-local discovered Phi: val = canonical_phi_idx
//   3 = external value (by Ty)
//   4 = exact ValueId (e.g. UboLoad base)
struct LoopInstSig {
    Op op = Op::Invalid;
    Ty ty = Ty::Void;
    uint8_t sub = 0;
    uint8_t fp_mode = 0;
    uint8_t nresults = 1;
    uint32_t flags = 0;
    uint64_t imm = 0;
    OperandTag args[4];
    std::vector<OperandTag> extra;

    bool operator==(const LoopInstSig& o) const noexcept {
        return op == o.op && ty == o.ty && sub == o.sub && fp_mode == o.fp_mode && nresults == o.nresults &&
               flags == o.flags && imm == o.imm && args[0] == o.args[0] && args[1] == o.args[1] &&
               args[2] == o.args[2] && args[3] == o.args[3] && extra == o.extra;
    }
};

struct LoopBlockSig {
    Op term_op = Op::Invalid;
    uint8_t term_sub = 0;
    uint32_t term_flags = 0;
    OperandTag term_cond;
    // Successor encoding: (is_internal, is_internal ? loop_blk_idx : external_block_id)
    std::vector<std::pair<uint8_t, uint32_t>> succs;
    std::vector<LoopInstSig> body;
    std::vector<OperandTag> exit_phi_out;

    bool operator==(const LoopBlockSig& o) const noexcept {
        return term_op == o.term_op && term_sub == o.term_sub && term_flags == o.term_flags &&
               term_cond == o.term_cond && succs == o.succs && body == o.body && exit_phi_out == o.exit_phi_out;
    }
};

struct LoopPhiSig {
    uint32_t blk_idx = 0;
    Ty ty = Ty::Void;
    std::vector<std::pair<uint32_t, OperandTag>> in_arms; // (src_loop_blk_idx, tag), sorted by src_loop_blk_idx

    bool operator==(const LoopPhiSig& o) const noexcept {
        return blk_idx == o.blk_idx && ty == o.ty && in_arms == o.in_arms;
    }
};

struct LoopKey {
    uint64_t outer_loop_sig = 0;
    std::vector<LoopBlockSig> blocks;
    std::vector<LoopPhiSig> phis;

    bool operator==(const LoopKey& o) const noexcept {
        return outer_loop_sig == o.outer_loop_sig && blocks == o.blocks && phis == o.phis;
    }
};

uint64_t hash_loop_key(const LoopKey& k) {
    uint64_t h = 0x84222325cbf29ce4ull;
    hash_mix(h, k.outer_loop_sig);
    hash_mix(h, k.blocks.size());
    for (const LoopBlockSig& b : k.blocks) {
        hash_mix(h, (uint64_t(b.term_op) << 40) | (uint64_t(b.term_sub) << 32) | b.term_flags);
        hash_mix(h, (uint64_t(b.term_cond.kind) << 32) | b.term_cond.val);
        for (const auto& [is_in, v] : b.succs)
            hash_mix(h, (uint64_t(is_in) << 32) | v);
        hash_mix(h, b.body.size());
        for (const LoopInstSig& s : b.body) {
            hash_mix(h, (uint64_t(s.op) << 48) | (uint64_t(s.ty) << 40) | (uint64_t(s.sub) << 32) |
                            (uint64_t(s.fp_mode) << 24) | (uint64_t(s.nresults) << 16) | s.flags);
            hash_mix(h, s.imm);
            for (int i = 0; i < 4; i++)
                hash_mix(h, (uint64_t(s.args[i].kind) << 32) | s.args[i].val);
            for (const OperandTag& t : s.extra)
                hash_mix(h, (uint64_t(t.kind) << 32) | t.val);
        }
        for (const OperandTag& t : b.exit_phi_out)
            hash_mix(h, (uint64_t(t.kind) << 32) | t.val);
    }
    hash_mix(h, k.phis.size());
    for (const LoopPhiSig& p : k.phis) {
        hash_mix(h, (uint64_t(p.blk_idx) << 8) | uint64_t(p.ty));
        for (const auto& [u, t] : p.in_arms) {
            hash_mix(h, u);
            hash_mix(h, (uint64_t(t.kind) << 32) | t.val);
        }
    }
    return h;
}

struct LoopCand {
    BlockId header = 0;
    std::vector<BlockId> ord;
    std::vector<std::vector<ValueId>> live_body;
    std::vector<ValueId> discovered_phis;
    std::vector<BlockId> pre_preds;
    std::vector<BlockId> back_preds;
    LoopKey key;
};

struct ExtVecHash {
    size_t operator()(const std::vector<ValueId>& v) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        for (ValueId x : v)
            hash_mix(h, x);
        return size_t(h);
    }
};

// Merges disjoint isomorphic innermost natural loops whose external exits are already identical.
// Returns number of removed loop copies.
uint32_t merge_isomorphic_loops(IrModule& m, const Cfg& g, const std::vector<uint64_t>& loop_sig, bool multi_wave64,
                                PassStats* st) {
    const uint32_t nb = uint32_t(m.blocks.size());
    const size_t ni = m.insts.size();

    std::vector<uint8_t> has_sr(nb, 0);
    for (const ShellReturnState& sr : m.shell_returns)
        if (sr.block < nb)
            has_sr[sr.block] = 1;

    std::vector<uint8_t> is_hoisted(ni, 0);
    for (ValueId id : m.entry_values)
        if (id < ni)
            is_hoisted[id] = 1;

    // Collect backedge sources per header.
    std::unordered_map<BlockId, std::vector<BlockId>> back_srcs;
    for (uint64_t e : g.back) {
        const BlockId u = BlockId(e >> 32), h = BlockId(e);
        if (u < nb && h < nb)
            back_srcs[h].push_back(u);
    }
    if (back_srcs.size() < 2)
        return 0;

    // Precompute all uses of every ValueId so we can verify no value escapes a loop except via exit Phis.
    struct UseSite {
        BlockId blk;
        BlockId phi_pred; // kNo if non-Phi use
    };
    std::vector<std::vector<UseSite>> uses(ni);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            const IrInst& ins = m.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId v = ins.extra[k];
                if (v && v < ni && !is_hoisted[v])
                    uses[v].push_back({b, ins.extra[k + 1]});
            }
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                if (a && a < ni && !is_hoisted[a])
                    uses[a].push_back({b, kNo});
            for (ValueId a : ins.extra)
                if (a && a < ni && !is_hoisted[a])
                    uses[a].push_back({b, kNo});
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                if (a && a < ni && !is_hoisted[a])
                    uses[a].push_back({b, kNo});
        }
    }

    std::vector<LoopCand> cands;
    std::unordered_map<uint64_t, std::vector<size_t>> buckets;
    std::vector<uint32_t> blk_lidx(nb, kNo);
    std::vector<uint32_t> body_tag_val(ni, kNo);
    std::vector<uint32_t> phi_canon_idx(ni, kNo);

    for (BlockId h : m.rpo) {
        if (h == 0 || m.blocks[h].dead || !g.blocks[h].header)
            continue;
        auto bit = back_srcs.find(h);
        if (bit == back_srcs.end() || bit->second.empty())
            continue;

        // 1. Collect natural loop body L(h).
        std::vector<BlockId> lset = {h};
        std::unordered_set<BlockId> in_l = {h};
        std::queue<BlockId> q;
        for (BlockId u : bit->second) {
            if (in_l.insert(u).second) {
                lset.push_back(u);
                q.push(u);
            }
        }
        while (!q.empty()) {
            const BlockId x = q.front();
            q.pop();
            for (BlockId p : m.blocks[x].preds) {
                if (in_l.insert(p).second) {
                    lset.push_back(p);
                    q.push(p);
                }
            }
        }

        // 2. Check innermost, single-entry, no shell_returns, no disallowed ops, reasonable size.
        if (lset.size() > 64)
            continue;
        bool ok = true;
        for (BlockId x : lset) {
            const IrBlock& B = m.blocks[x];
            if (B.dead || !B.term || has_sr[x] || (x != h && g.blocks[x].header)) {
                ok = false;
                break;
            }
            if (x != h) {
                for (BlockId p : B.preds)
                    if (!in_l.count(p)) {
                        ok = false;
                        break;
                    }
            }
            if (!ok)
                break;
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && is_disallowed_tailmerge_op(m, ins, multi_wave64)) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;
        }
        if (!ok)
            continue;

        // Separate pre-header preds and backedge preds of h.
        std::vector<BlockId> pre_preds, back_preds;
        for (BlockId p : m.blocks[h].preds) {
            if (in_l.count(p))
                back_preds.push_back(p);
            else
                pre_preds.push_back(p);
        }
        if (pre_preds.empty() || back_preds.empty())
            continue;

        // 3. Deterministic DFS ordering of L(h) from h in terminator successor order.
        std::vector<BlockId> ord;
        ord.reserve(lset.size());
        std::vector<BlockId> dfs = {h};
        std::unordered_set<BlockId> seen = {h};
        while (!dfs.empty()) {
            const BlockId x = dfs.back();
            dfs.pop_back();
            ord.push_back(x);
            const IrInst& tm = m.insts[m.blocks[x].term];
            std::vector<BlockId> ss;
            if (tm.op == Op::Branch)
                ss = {BlockId(tm.imm)};
            else if (tm.op == Op::CondBranch)
                ss = {cbranch_taken(tm.imm), cbranch_fall(tm.imm)};
            for (int i = int(ss.size()) - 1; i >= 0; i--) {
                if (in_l.count(ss[i]) && seen.insert(ss[i]).second)
                    dfs.push_back(ss[i]);
            }
        }
        if (ord.size() != lset.size())
            continue;

        // 4. Verify no value defined inside L(h) escapes except as a Phi arm from an exiting block of L(h).
        for (BlockId x : ord) {
            auto check_def = [&](ValueId id) -> bool {
                for (const UseSite& u : uses[id]) {
                    if (in_l.count(u.blk))
                        continue;
                    if (u.phi_pred == kNo || u.phi_pred != x)
                        return false;
                }
                return true;
            };
            for (ValueId id : m.blocks[x].phis)
                if (!(m.insts[id].flags & IF_Dead) && !check_def(id)) {
                    ok = false;
                    break;
                }
            if (!ok)
                break;
            for (ValueId id : m.blocks[x].body)
                if (!(m.insts[id].flags & IF_Dead) && !check_def(id)) {
                    ok = false;
                    break;
                }
            if (!ok)
                break;
        }
        if (!ok)
            continue;

        // 5. Build LoopKey with canonical demand-driven Phi numbering.
        const uint32_t K = uint32_t(ord.size());
        std::vector<std::vector<ValueId>> live_body(K);
        for (uint32_t j = 0; j < K; j++) {
            blk_lidx[ord[j]] = j;
            for (ValueId id : m.blocks[ord[j]].body) {
                if (!(m.insts[id].flags & IF_Dead)) {
                    const uint32_t idx = uint32_t(live_body[j].size());
                    if (idx >= 0x10000u) {
                        ok = false;
                        break;
                    }
                    live_body[j].push_back(id);
                    body_tag_val[id] = (j << 16) | idx;
                }
            }
            if (!ok)
                break;
        }

        std::vector<ValueId> disc_phis;
        auto tag_val = [&](ValueId a, bool req_exact) -> std::pair<bool, OperandTag> {
            if (!a)
                return {true, {0, 0}};
            if (body_tag_val[a] != kNo)
                return {true, {1, body_tag_val[a]}};
            const IrInst& def = m.insts[a];
            if (!is_hoisted[a] && def.op == Op::Phi && def.block < nb && blk_lidx[def.block] != kNo) {
                if (phi_canon_idx[a] == kNo) {
                    phi_canon_idx[a] = uint32_t(disc_phis.size());
                    disc_phis.push_back(a);
                }
                return {true, {2, phi_canon_idx[a]}};
            }
            if (def.ty == Ty::Void || def.ty == Ty::Tuple)
                return {false, {}};
            if (req_exact)
                return {true, {4, a}};
            return {true, {3, uint32_t(def.ty)}};
        };

        LoopKey lk;
        const uint64_t hmix = (uint64_t(h) + 1ull) * 0x9e3779b97f4a7c15ull;
        lk.outer_loop_sig = loop_sig[h] ^ hmix;
        lk.blocks.resize(K);

        for (uint32_t j = 0; ok && j < K; j++) {
            const BlockId x = ord[j];
            const IrInst& tm = m.insts[m.blocks[x].term];
            LoopBlockSig& bs = lk.blocks[j];
            bs.term_op = tm.op;
            bs.term_sub = tm.sub;
            bs.term_flags = tm.flags & 0xffffu;

            std::vector<BlockId> ord_s;
            if (tm.op == Op::Branch)
                ord_s = {BlockId(tm.imm)};
            else if (tm.op == Op::CondBranch)
                ord_s = {cbranch_taken(tm.imm), cbranch_fall(tm.imm)};
            else if (tm.op != Op::Return) {
                ok = false;
                break;
            }
            for (BlockId s : ord_s) {
                if (blk_lidx[s] != kNo)
                    bs.succs.push_back({1, blk_lidx[s]});
                else
                    bs.succs.push_back({0, s});
            }

            bs.body.reserve(live_body[j].size());
            for (ValueId id : live_body[j]) {
                const IrInst& ins = m.insts[id];
                LoopInstSig isig;
                isig.op = ins.op;
                isig.ty = ins.ty;
                isig.sub = ins.sub;
                isig.fp_mode = ins.fp_mode;
                isig.nresults = ins.nresults;
                isig.flags = ins.flags & 0xffffu;
                isig.imm = ins.imm;
                for (int k = 0; k < 4; k++) {
                    auto [tok, tag] = tag_val(ins.args[k], ins.op == Op::UboLoad && k == 0);
                    if (!tok) {
                        ok = false;
                        break;
                    }
                    isig.args[k] = tag;
                }
                if (!ok)
                    break;
                isig.extra.reserve(ins.extra.size());
                for (ValueId a : ins.extra) {
                    auto [tok, tag] = tag_val(a, false);
                    if (!tok) {
                        ok = false;
                        break;
                    }
                    isig.extra.push_back(tag);
                }
                if (!ok)
                    break;
                bs.body.push_back(std::move(isig));
            }
            if (!ok)
                break;
            auto [ctok, ctag] = tag_val(tm.args[0], false);
            if (!ctok) {
                ok = false;
                break;
            }
            bs.term_cond = ctag;

            // Encode outputs into external exit Phis.
            std::vector<BlockId> ext_s;
            for (BlockId s : ord_s)
                if (blk_lidx[s] == kNo && std::find(ext_s.begin(), ext_s.end(), s) == ext_s.end())
                    ext_s.push_back(s);
            for (BlockId s : ext_s) {
                for (ValueId pid : m.blocks[s].phis) {
                    const IrInst& pins = m.insts[pid];
                    if (pins.flags & IF_Dead)
                        continue;
                    ValueId inc = 0;
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                        if (pins.extra[k + 1] == x) {
                            inc = pins.extra[k];
                            break;
                        }
                    }
                    if (!inc) {
                        ok = false;
                        break;
                    }
                    auto [ptok, ptag] = tag_val(inc, false);
                    if (!ptok) {
                        ok = false;
                        break;
                    }
                    bs.exit_phi_out.push_back(ptag);
                }
                if (!ok)
                    break;
            }
        }

        // Drain discovered in-loop Phis (BFS discovery order guarantees canonical signature!).
        for (size_t pi = 0; ok && pi < disc_phis.size(); pi++) {
            const ValueId pid = disc_phis[pi];
            const IrInst& pins = m.insts[pid];
            LoopPhiSig ps;
            ps.blk_idx = blk_lidx[pins.block];
            ps.ty = pins.ty;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                const ValueId iv = pins.extra[k];
                const BlockId pr = pins.extra[k + 1];
                if (blk_lidx[pr] != kNo) {
                    auto [tok, tag] = tag_val(iv, false);
                    if (!tok) {
                        ok = false;
                        break;
                    }
                    ps.in_arms.push_back({blk_lidx[pr], tag});
                }
            }
            if (!ok)
                break;
            std::sort(ps.in_arms.begin(), ps.in_arms.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            lk.phis.push_back(std::move(ps));
        }

        // Clean temporary index arrays.
        for (uint32_t j = 0; j < K; j++) {
            blk_lidx[ord[j]] = kNo;
            for (ValueId id : live_body[j])
                body_tag_val[id] = kNo;
        }
        for (ValueId pid : disc_phis)
            phi_canon_idx[pid] = kNo;

        if (!ok)
            continue;

        const uint64_t hk = hash_loop_key(lk);
        const size_t cidx = cands.size();
        cands.push_back({h, std::move(ord), std::move(live_body), std::move(disc_phis), std::move(pre_preds),
                         std::move(back_preds), std::move(lk)});
        buckets[hk].push_back(cidx);
    }

    // Group exact-matching LoopCands and merge disjoint subsets.
    std::vector<std::vector<size_t>> groups;
    for (auto& [hk, idxs] : buckets) {
        if (idxs.size() < 2)
            continue;
        std::vector<uint8_t> used(idxs.size(), 0);
        for (size_t i = 0; i < idxs.size(); i++) {
            if (used[i])
                continue;
            std::vector<size_t> grp = {idxs[i]};
            used[i] = 1;
            for (size_t j = i + 1; j < idxs.size(); j++) {
                if (!used[j] && cands[idxs[i]].key == cands[idxs[j]].key) {
                    grp.push_back(idxs[j]);
                    used[j] = 1;
                }
            }
            if (grp.size() >= 2)
                groups.push_back(std::move(grp));
        }
    }
    if (groups.empty())
        return 0;

    std::vector<uint8_t> touched(nb, 0);
    uint32_t total_removed_blocks = 0;

    for (const auto& grp : groups) {
        std::vector<size_t> chosen;
        std::unordered_set<BlockId> used_blks, used_pre;
        for (size_t ci : grp) {
            const LoopCand& lc = cands[ci];
            bool clash = false;
            for (BlockId x : lc.ord)
                if (touched[x] || used_blks.count(x) || used_pre.count(x))
                    clash = true;
            for (BlockId p : lc.pre_preds)
                if (touched[p] || used_blks.count(p) || used_pre.count(p))
                    clash = true;
            if (clash)
                continue;
            chosen.push_back(ci);
            used_blks.insert(lc.ord.begin(), lc.ord.end());
            used_pre.insert(lc.pre_preds.begin(), lc.pre_preds.end());
        }
        if (chosen.size() < 2)
            continue;

        const LoopCand& rep = cands[chosen[0]];
        const BlockId h_rep = rep.header;
        const size_t nch = chosen.size();
        const uint32_t K = uint32_t(rep.ord.size());

        std::unordered_set<BlockId> rep_set(rep.ord.begin(), rep.ord.end());

        // Helper: resolve a tuple of external values across copies `chosen[0..nch-1]` into a single ValueId
        // dominating `h_rep` (creating a loop-invariant header Phi at `h_rep` if copies differ).
        std::unordered_map<std::vector<ValueId>, ValueId, ExtVecHash> inv_cache;
        std::vector<ValueId> new_inv_phis;
        auto resolve_ext = [&](const std::vector<ValueId>& vals) -> ValueId {
            ValueId first = vals[0];
            bool all_same = true;
            for (size_t c = 1; c < nch; c++)
                if (vals[c] != first) {
                    all_same = false;
                    break;
                }
            if (all_same)
                return first;
            if (auto it = inv_cache.find(vals); it != inv_cache.end())
                return it->second;
            IrInst phi;
            phi.op = Op::Phi;
            phi.ty = m.insts[first].ty;
            for (size_t c = 0; c < nch; c++) {
                for (BlockId p : cands[chosen[c]].pre_preds) {
                    phi.extra.push_back(vals[c]);
                    phi.extra.push_back(p);
                }
            }
            const ValueId npid = m.add(h_rep, std::move(phi));
            for (BlockId bp : rep.back_preds) {
                m.insts[npid].extra.push_back(npid);
                m.insts[npid].extra.push_back(bp);
            }
            inv_cache.emplace(vals, npid);
            new_inv_phis.push_back(npid);
            return npid;
        };

        // Snapshot pre-header arms of header Phis and internal arms of all discovered Phis before mutating!
        std::vector<std::unordered_map<BlockId, ValueId>> rep_phi_in(rep.discovered_phis.size());
        std::vector<std::vector<std::pair<BlockId, ValueId>>> merged_hdr_pre(rep.discovered_phis.size());
        for (size_t pi = 0; pi < rep.discovered_phis.size(); pi++) {
            const uint32_t pb = rep.key.phis[pi].blk_idx;
            if (pb == 0) {
                for (size_t c = 0; c < nch; c++) {
                    const LoopCand& lc = cands[chosen[c]];
                    const IrInst& pins = m.insts[lc.discovered_phis[pi]];
                    std::unordered_set<BlockId> pre_s(lc.pre_preds.begin(), lc.pre_preds.end());
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                        if (pre_s.count(pins.extra[k + 1]))
                            merged_hdr_pre[pi].push_back({pins.extra[k + 1], pins.extra[k]});
                    }
                }
            }
        }

        // Rewrite external operands in discovered Phis' internal arms (and merge pre-header arms for header Phis).
        std::vector<ValueId> vals(nch);
        for (size_t pi = 0; pi < rep.discovered_phis.size(); pi++) {
            const LoopPhiSig& psig = rep.key.phis[pi];
            const ValueId rpid = rep.discovered_phis[pi];
            std::vector<ValueId> new_extra;
            if (psig.blk_idx == 0) {
                for (const auto& [p, v] : merged_hdr_pre[pi]) {
                    new_extra.push_back(v);
                    new_extra.push_back(p);
                }
            }
            for (const auto& [src_u, tag] : psig.in_arms) {
                const BlockId rsrc = rep.ord[src_u];
                ValueId mv = 0;
                if (tag.kind == 3 || tag.kind == 4) {
                    for (size_t c = 0; c < nch; c++) {
                        const LoopCand& lc = cands[chosen[c]];
                        const BlockId csrc = lc.ord[src_u];
                        const auto& ex = m.insts[lc.discovered_phis[pi]].extra;
                        for (size_t k = 0; k + 1 < ex.size(); k += 2)
                            if (ex[k + 1] == csrc) {
                                vals[c] = ex[k];
                                break;
                            }
                    }
                    mv = resolve_ext(vals);
                } else {
                    const auto& ex = m.insts[rpid].extra;
                    for (size_t k = 0; k + 1 < ex.size(); k += 2)
                        if (ex[k + 1] == rsrc) {
                            mv = ex[k];
                            break;
                        }
                }
                new_extra.push_back(mv);
                new_extra.push_back(rsrc);
            }
            m.insts[rpid].extra.swap(new_extra);
        }

        // Rewrite external operands in every body instruction & terminator of rep.
        for (uint32_t j = 0; j < K; j++) {
            const LoopBlockSig& bsig = rep.key.blocks[j];
            for (size_t i = 0; i < bsig.body.size(); i++) {
                const ValueId rid = rep.live_body[j][i];
                const LoopInstSig& isig = bsig.body[i];
                for (int k = 0; k < 4; k++) {
                    if (isig.args[k].kind == 3) {
                        for (size_t c = 0; c < nch; c++)
                            vals[c] = m.insts[cands[chosen[c]].live_body[j][i]].args[k];
                        const ValueId mv = resolve_ext(vals);
                        m.insts[rid].args[k] = mv;
                    }
                }
                for (size_t k = 0; k < isig.extra.size(); k++) {
                    if (isig.extra[k].kind == 3) {
                        for (size_t c = 0; c < nch; c++)
                            vals[c] = m.insts[cands[chosen[c]].live_body[j][i]].extra[k];
                        const ValueId mv = resolve_ext(vals);
                        m.insts[rid].extra[k] = mv;
                    }
                }
            }
            if (bsig.term_cond.kind == 3) {
                const ValueId rterm = m.blocks[rep.ord[j]].term;
                for (size_t c = 0; c < nch; c++)
                    vals[c] = m.insts[m.blocks[cands[chosen[c]].ord[j]].term].args[0];
                const ValueId mv = resolve_ext(vals);
                m.insts[rterm].args[0] = mv;
            }

            // Rewrite external exit Phis for exiting edges from rep.ord[j].
            std::vector<BlockId> ext_s;
            for (const auto& [is_in, s] : bsig.succs)
                if (!is_in && std::find(ext_s.begin(), ext_s.end(), s) == ext_s.end())
                    ext_s.push_back(s);
            size_t out_idx = 0;
            for (BlockId s : ext_s) {
                std::unordered_set<BlockId> non_rep_j;
                for (size_t c = 1; c < nch; c++)
                    non_rep_j.insert(cands[chosen[c]].ord[j]);
                for (ValueId pid : m.blocks[s].phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    const OperandTag otag = bsig.exit_phi_out[out_idx++];
                    ValueId mv = 0;
                    if (otag.kind == 3) {
                        for (size_t c = 0; c < nch; c++) {
                            const BlockId cb = cands[chosen[c]].ord[j];
                            const auto& ex = m.insts[pid].extra;
                            for (size_t k = 0; k + 1 < ex.size(); k += 2)
                                if (ex[k + 1] == cb) {
                                    vals[c] = ex[k];
                                    break;
                                }
                        }
                        mv = resolve_ext(vals);
                    } else {
                        const auto& ex = m.insts[pid].extra;
                        for (size_t k = 0; k + 1 < ex.size(); k += 2)
                            if (ex[k + 1] == rep.ord[j]) {
                                mv = ex[k];
                                break;
                            }
                    }
                    std::vector<ValueId> kept;
                    const auto& ex = m.insts[pid].extra;
                    kept.reserve(ex.size());
                    for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                        const BlockId pr = ex[k + 1];
                        if (pr == rep.ord[j]) {
                            kept.push_back(mv);
                            kept.push_back(pr);
                        } else if (!non_rep_j.count(pr)) {
                            kept.push_back(ex[k]);
                            kept.push_back(pr);
                        }
                    }
                    m.insts[pid].extra.swap(kept);
                }
            }
        }

        // Retire any unused Phis in rep blocks (not in discovered_phis or new_inv_phis).
        std::unordered_set<ValueId> keep_phis(rep.discovered_phis.begin(), rep.discovered_phis.end());
        keep_phis.insert(new_inv_phis.begin(), new_inv_phis.end());
        for (BlockId x : rep.ord) {
            std::vector<ValueId> kept;
            for (ValueId pid : m.blocks[x].phis) {
                if (keep_phis.count(pid))
                    kept.push_back(pid);
                else
                    m.insts[pid].flags |= IF_Dead;
            }
            m.blocks[x].phis.swap(kept);
        }

        // Redirect all pre-header predecessors of copies c >= 1 to h_rep and mark copies dead.
        uint32_t body_insts_per_copy = 0;
        for (uint32_t j = 0; j < K; j++)
            body_insts_per_copy += uint32_t(rep.live_body[j].size());

        for (size_t c = 1; c < nch; c++) {
            const LoopCand& lc = cands[chosen[c]];
            for (BlockId p : lc.pre_preds) {
                IrBlock& PB = m.blocks[p];
                if (PB.dead || !PB.term)
                    continue;
                IrInst& ptm = m.insts[PB.term];
                if (ptm.op == Op::Branch) {
                    if (BlockId(ptm.imm) == lc.header)
                        ptm.imm = h_rep;
                    PB.succs = {BlockId(ptm.imm)};
                } else if (ptm.op == Op::CondBranch) {
                    BlockId t = cbranch_taken(ptm.imm);
                    BlockId f = cbranch_fall(ptm.imm);
                    if (t == lc.header)
                        t = h_rep;
                    if (f == lc.header)
                        f = h_rep;
                    if (t == f) {
                        ptm.op = Op::Branch;
                        ptm.sub = 0;
                        ptm.args[0] = 0;
                        ptm.imm = t;
                        PB.succs = {t};
                    } else {
                        ptm.imm = uint64_t(t) | (uint64_t(f) << 32);
                        PB.succs = {t, f};
                    }
                }
            }
            for (BlockId x : lc.ord) {
                IrBlock& DB = m.blocks[x];
                DB.dead = true;
                for (ValueId id : DB.phis)
                    m.insts[id].flags |= IF_Dead;
                for (ValueId id : DB.body)
                    m.insts[id].flags |= IF_Dead;
                if (DB.term)
                    m.insts[DB.term].flags |= IF_Dead;
                DB.phis.clear();
                DB.succs.clear();
                DB.preds.clear();
            }
            total_removed_blocks += K;
            if (st) {
                st->tailmerge_blocks_removed += K;
                st->tailmerge_insts_removed += body_insts_per_copy;
            }
        }

        for (BlockId x : used_blks)
            touched[x] = 1;
        for (BlockId p : used_pre)
            touched[p] = 1;
    }

    return total_removed_blocks;
}

// Reorders leading independent Op::Bitcast instructions at the start of each block's body (inserted in arbitrary
// hash-map order by pass_exec_rbw) into deterministic first-use order (body instruction order, then terminator,
// then successor Phi order). Purely permutes zero-side-effect Bitcasts whose operand is defined outside `B.body`.
void canonicalize_leading_bitcasts(IrModule& m) {
    const size_t ni = m.insts.size();
    std::vector<uint32_t> bc_pos(ni, kNo);

    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead || B.body.size() < 2)
            continue;

        // Find prefix of B.body consisting of live/dead instructions where every live one is Bitcast(non-body-def).
        std::vector<ValueId> lead_bcs;
        size_t prefix_end = 0;
        for (; prefix_end < B.body.size(); prefix_end++) {
            const ValueId id = B.body[prefix_end];
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op != Op::Bitcast || !ins.args[0])
                break;
            const IrInst& src = m.insts[ins.args[0]];
            // Must be defined outside B.body (hoisted, earlier block, or Phi of B).
            if (src.block == b && src.op != Op::Phi && src.op != Op::Const32 && src.op != Op::Const64 &&
                src.op != Op::ConstBool && src.op != Op::MaskConst && src.op != Op::Entry && src.op != Op::MaskEntry &&
                src.op != Op::Undef)
                break;
            bc_pos[id] = uint32_t(lead_bcs.size());
            lead_bcs.push_back(id);
        }
        if (lead_bcs.size() < 2) {
            for (ValueId id : lead_bcs)
                bc_pos[id] = kNo;
            continue;
        }

        // Compute deterministic first-use key for each leading Bitcast.
        // Key = (kind, major, minor):
        //   kind 0: used in B.body[prefix_end..] at (live_body_idx, operand_slot)
        //   kind 1: used in B.term
        //   kind 2: used in a Phi of B (impossible for non-loop, or backedge of self-loop!)
        //   kind 3: used in a Phi of an ordered successor (succ_ord, phi_ord)
        //   kind 4: unused / other
        struct UseKey {
            uint8_t kind = 4;
            uint32_t major = kNo;
            uint32_t minor = kNo;
            uint32_t orig = 0;
            bool operator<(const UseKey& o) const noexcept {
                if (kind != o.kind)
                    return kind < o.kind;
                if (major != o.major)
                    return major < o.major;
                if (minor != o.minor)
                    return minor < o.minor;
                return orig < o.orig;
            }
        };
        std::vector<UseKey> keys(lead_bcs.size());
        for (uint32_t i = 0; i < lead_bcs.size(); i++)
            keys[i].orig = i;

        auto record = [&](ValueId v, uint8_t kind, uint32_t maj, uint32_t min) {
            if (!v || v >= ni)
                return;
            const uint32_t p = bc_pos[v];
            if (p == kNo)
                return;
            UseKey cand{kind, maj, min, keys[p].orig};
            if (cand < keys[p])
                keys[p] = cand;
        };

        uint32_t live_i = 0;
        for (size_t idx = prefix_end; idx < B.body.size(); idx++) {
            const ValueId id = B.body[idx];
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            uint32_t slot = 0;
            for (int k = 0; k < 4; k++, slot++)
                record(ins.args[k], 0, live_i, slot);
            for (ValueId a : ins.extra)
                record(a, 0, live_i, slot++);
            live_i++;
        }
        if (B.term)
            record(m.insts[B.term].args[0], 1, 0, 0);

        // Ordered successors from terminator.
        std::vector<BlockId> ord_s;
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            if (tm.op == Op::Branch)
                ord_s.push_back(BlockId(tm.imm));
            else if (tm.op == Op::CondBranch) {
                ord_s.push_back(cbranch_taken(tm.imm));
                const BlockId f = cbranch_fall(tm.imm);
                if (f != ord_s[0])
                    ord_s.push_back(f);
            }
        }
        for (uint32_t si = 0; si < ord_s.size(); si++) {
            const BlockId s = ord_s[si];
            uint32_t pi = 0;
            for (ValueId pid : m.blocks[s].phis) {
                const IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    if (pins.extra[k + 1] == b) {
                        record(pins.extra[k], s == b ? 2 : 3, si, pi);
                        break;
                    }
                }
                pi++;
            }
        }

        std::vector<uint32_t> perm(lead_bcs.size());
        for (uint32_t i = 0; i < lead_bcs.size(); i++)
            perm[i] = i;
        std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t c) { return keys[a] < keys[c]; });

        // Write sorted live leading Bitcasts back into their exact live slots in B.body[0..prefix_end).
        size_t out_k = 0;
        for (size_t idx = 0; idx < prefix_end; idx++) {
            if (m.insts[B.body[idx]].flags & IF_Dead)
                continue;
            B.body[idx] = lead_bcs[perm[out_k++]];
        }

        for (ValueId id : lead_bcs)
            bc_pos[id] = kNo;
    }
}

} // namespace

bool pass_tailmerge_impl(IrModule& m, Cfg& g, PassStats* st) {
    if (m.blocks.size() < 4 || m.rpo.size() < 4 || g.irreducible_edges > 0)
        return false;

    const uint64_t group_threads = uint64_t(m.group[0]) * uint64_t(m.group[1]) * uint64_t(m.group[2]);
    const bool multi_wave64 = (m.wave == 64 && group_threads > 64u);

    bool any_changed = false;

    for (uint32_t round = 0; round < 512; round++) {
        canonicalize_leading_bitcasts(m);
        const uint32_t nb = uint32_t(m.blocks.size());
        const size_t ni = m.insts.size();

        // 1. Compute enclosing loop-header set hash per block so blocks in different loops never merge.
        std::vector<uint64_t> loop_sig(nb, 0);
        for (uint64_t e : g.back) {
            const uint32_t u = uint32_t(e >> 32), h = uint32_t(e);
            if (u >= nb || h >= nb)
                continue;
            const uint64_t hmix = (uint64_t(h) + 1ull) * 0x9e3779b97f4a7c15ull;
            std::vector<uint8_t> vis(nb, 0);
            std::queue<uint32_t> q;
            vis[h] = 1;
            loop_sig[h] ^= hmix;
            if (!vis[u]) {
                vis[u] = 1;
                loop_sig[u] ^= hmix;
                q.push(u);
            }
            while (!q.empty()) {
                const uint32_t x = q.front();
                q.pop();
                for (BlockId p : m.blocks[x].preds) {
                    if (p < nb && !vis[p]) {
                        vis[p] = 1;
                        loop_sig[p] ^= hmix;
                        q.push(p);
                    }
                }
            }
        }

        // 2. Mark blocks with shell_returns or with any value used outside the block (except immediate-succ Phi arm).
        std::vector<uint8_t> ineligible(nb, 0);
        ineligible[0] = 1;
        for (const ShellReturnState& sr : m.shell_returns) {
            if (sr.block < nb)
                ineligible[sr.block] = 1;
        }
        std::vector<uint8_t> is_hoisted(ni, 0);
        for (ValueId id : m.entry_values) {
            if (id < ni)
                is_hoisted[id] = 1;
        }

        auto mark_ext_use = [&](ValueId v, BlockId use_blk, bool is_phi, BlockId phi_pred) {
            if (!v || v >= ni || is_hoisted[v])
                return;
            const BlockId db = m.insts[v].block;
            if (db >= nb)
                return;
            if (is_phi) {
                if (db != phi_pred)
                    ineligible[db] = 1;
            } else {
                if (db != use_blk)
                    ineligible[db] = 1;
            }
        };

        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                const IrInst& ins = m.insts[pid];
                if (ins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                    mark_ext_use(ins.extra[k], b, true, ins.extra[k + 1]);
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (ValueId a : ins.args)
                    mark_ext_use(a, b, false, 0);
                for (ValueId a : ins.extra)
                    mark_ext_use(a, b, false, 0);
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (ValueId a : tm.args)
                    mark_ext_use(a, b, false, 0);
            }
        }

        // 3. Build BlockKeys for all eligible blocks and bucket by hash.
        std::vector<std::vector<ValueId>> live_body(nb);
        std::vector<BlockKey> keys;
        std::vector<BlockId> key_blocks;
        std::unordered_map<uint64_t, std::vector<size_t>> hash_buckets;

        std::vector<uint32_t> local_idx(ni, kNo);

        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead || ineligible[b] || !B.term || B.preds.empty() || g.blocks[b].header)
                continue;

            const IrInst& tm = m.insts[B.term];
            std::vector<BlockId> ord_succs;
            if (tm.op == Op::Branch) {
                ord_succs.push_back(BlockId(tm.imm));
            } else if (tm.op == Op::CondBranch) {
                ord_succs.push_back(cbranch_taken(tm.imm));
                ord_succs.push_back(cbranch_fall(tm.imm));
            } else if (tm.op != Op::Return) {
                continue;
            }

            bool self_loop = false;
            for (BlockId s : ord_succs)
                if (s == b)
                    self_loop = true;
            if (self_loop)
                continue;

            // Collect live body and check disallowed ops.
            std::vector<ValueId>& lb = live_body[b];
            bool ok = true;
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (is_disallowed_tailmerge_op(m, ins, multi_wave64)) {
                    ok = false;
                    break;
                }
                lb.push_back(id);
            }
            if (!ok)
                continue;

            for (uint32_t i = 0; i < lb.size(); i++)
                local_idx[lb[i]] = i;

            auto tag_operand = [&](ValueId a, bool require_exact) -> std::pair<bool, OperandTag> {
                if (!a)
                    return {true, {0, 0}};
                if (local_idx[a] != kNo)
                    return {true, {1, local_idx[a]}};
                const Ty t = m.insts[a].ty;
                if (t == Ty::Void || t == Ty::Tuple)
                    return {false, {}};
                if (require_exact)
                    return {true, {3, a}};
                return {true, {2, uint32_t(t)}};
            };

            BlockKey bk;
            bk.loop_sig = loop_sig[b];
            bk.term_op = tm.op;
            bk.term_sub = tm.sub;
            bk.term_flags = tm.flags & 0xffffu;
            bk.succs = ord_succs;

            bk.body.reserve(lb.size());
            for (ValueId id : lb) {
                const IrInst& ins = m.insts[id];
                InstSig isig;
                isig.op = ins.op;
                isig.ty = ins.ty;
                isig.sub = ins.sub;
                isig.fp_mode = ins.fp_mode;
                isig.nresults = ins.nresults;
                isig.flags = ins.flags & 0xffffu;
                isig.imm = ins.imm;
                for (int k = 0; k < 4; k++) {
                    const bool req_exact = (ins.op == Op::UboLoad && k == 0);
                    auto [tok, tag] = tag_operand(ins.args[k], req_exact);
                    if (!tok) {
                        ok = false;
                        break;
                    }
                    isig.args[k] = tag;
                }
                if (!ok)
                    break;
                isig.extra.reserve(ins.extra.size());
                for (ValueId a : ins.extra) {
                    auto [tok, tag] = tag_operand(a, false);
                    if (!tok) {
                        ok = false;
                        break;
                    }
                    isig.extra.push_back(tag);
                }
                if (!ok)
                    break;
                bk.body.push_back(std::move(isig));
            }
            if (ok) {
                auto [tok, tag] = tag_operand(tm.args[0], false);
                if (!tok)
                    ok = false;
                else
                    bk.term_cond = tag;
            }
            // Encode positional outputs to every live Phi of every distinct successor!
            if (ok) {
                std::vector<BlockId> uniq_s;
                for (BlockId s : ord_succs)
                    if (std::find(uniq_s.begin(), uniq_s.end(), s) == uniq_s.end())
                        uniq_s.push_back(s);
                for (BlockId s : uniq_s) {
                    for (ValueId pid : m.blocks[s].phis) {
                        const IrInst& pins = m.insts[pid];
                        if (pins.flags & IF_Dead)
                            continue;
                        ValueId inc = 0;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                            if (pins.extra[k + 1] == b) {
                                inc = pins.extra[k];
                                break;
                            }
                        }
                        if (!inc) {
                            ok = false;
                            break;
                        }
                        auto [tok, tag] = tag_operand(inc, false);
                        if (!tok) {
                            ok = false;
                            break;
                        }
                        bk.succ_phi_out.push_back(tag);
                    }
                    if (!ok)
                        break;
                }
            }

            for (ValueId id : lb)
                local_idx[id] = kNo;

            if (!ok)
                continue;

            const uint64_t h = hash_block_key(bk);
            const size_t idx = keys.size();
            keys.push_back(std::move(bk));
            key_blocks.push_back(b);
            hash_buckets[h].push_back(idx);
        }

        // 4. Form exact equivalence groups and merge non-conflicting subsets.
        std::vector<std::vector<BlockId>> groups;
        for (auto& [h, idxs] : hash_buckets) {
            if (idxs.size() < 2)
                continue;
            std::vector<uint8_t> used(idxs.size(), 0);
            for (size_t i = 0; i < idxs.size(); i++) {
                if (used[i])
                    continue;
                std::vector<BlockId> grp = {key_blocks[idxs[i]]};
                used[i] = 1;
                for (size_t j = i + 1; j < idxs.size(); j++) {
                    if (!used[j] && keys[idxs[i]] == keys[idxs[j]]) {
                        grp.push_back(key_blocks[idxs[j]]);
                        used[j] = 1;
                    }
                }
                if (grp.size() >= 2)
                    groups.push_back(std::move(grp));
            }
        }

        if (groups.empty()) {
            const uint32_t loop_removed = merge_isomorphic_loops(m, g, loop_sig, multi_wave64, st);
            if (loop_removed == 0)
                break;
            any_changed = true;
            refresh_ir_cfg(m, g);
            continue;
        }

        // Sort deterministically by smallest block id in group.
        for (auto& grp : groups)
            std::sort(grp.begin(), grp.end());
        std::sort(groups.begin(), groups.end(),
                  [](const std::vector<BlockId>& a, const std::vector<BlockId>& b) { return a[0] < b[0]; });

        std::vector<uint8_t> touched(nb, 0);
        uint32_t merged_this_round = 0;

        for (const auto& grp : groups) {
            // Filter out blocks whose own id, preds, or succs were already touched this round.
            std::vector<BlockId> avail;
            for (BlockId b : grp) {
                if (touched[b])
                    continue;
                bool conflict = false;
                for (BlockId s : m.blocks[b].succs)
                    if (touched[s])
                        conflict = true;
                for (BlockId p : m.blocks[b].preds)
                    if (touched[p])
                        conflict = true;
                if (!conflict)
                    avail.push_back(b);
            }
            if (avail.size() < 2)
                continue;

            // Sort by ascending pred count (so single-pred copies come before shared multi-pred joins) and pick
            // the first seed that yields a mutually predecessor-disjoint subset of size >= 2.
            std::sort(avail.begin(), avail.end(), [&](BlockId a, BlockId c) {
                if (m.blocks[a].preds.size() != m.blocks[c].preds.size())
                    return m.blocks[a].preds.size() < m.blocks[c].preds.size();
                return a < c;
            });
            std::vector<BlockId> chosen;
            std::unordered_set<BlockId> used_preds;
            std::unordered_set<BlockId> chosen_set;
            for (size_t seed = 0; seed < avail.size() && chosen.size() < 2; seed++) {
                chosen.clear();
                used_preds.clear();
                chosen_set.clear();
                chosen.push_back(avail[seed]);
                used_preds.insert(m.blocks[avail[seed]].preds.begin(), m.blocks[avail[seed]].preds.end());
                chosen_set.insert(avail[seed]);
                for (size_t i = seed + 1; i < avail.size(); i++) {
                    const BlockId b = avail[i];
                    if (used_preds.count(b))
                        continue;
                    bool clash = false;
                    for (BlockId p : m.blocks[b].preds) {
                        if (used_preds.count(p) || chosen_set.count(p)) {
                            clash = true;
                            break;
                        }
                    }
                    if (clash)
                        continue;
                    chosen.push_back(b);
                    chosen_set.insert(b);
                    used_preds.insert(m.blocks[b].preds.begin(), m.blocks[b].preds.end());
                }
            }
            if (chosen.size() < 2)
                continue;

            const BlockId rep = chosen[0];
            const size_t nch = chosen.size();

            // Snapshot local body index maps and old Phi arm maps for all blocks in `chosen`.
            std::vector<std::unordered_map<ValueId, uint32_t>> lmaps(nch);
            std::vector<std::unordered_map<ValueId, std::vector<std::pair<BlockId, ValueId>>>> phi_maps(nch);
            std::vector<std::vector<BlockId>> old_preds(nch);
            for (size_t c = 0; c < nch; c++) {
                const BlockId b = chosen[c];
                old_preds[c] = m.blocks[b].preds;
                const auto& lb = live_body[b];
                for (uint32_t i = 0; i < lb.size(); i++)
                    lmaps[c].emplace(lb[i], i);
                for (ValueId pid : m.blocks[b].phis) {
                    const IrInst& pins = m.insts[pid];
                    if (pins.flags & IF_Dead)
                        continue;
                    std::vector<std::pair<BlockId, ValueId>> arms;
                    arms.reserve(pins.extra.size() / 2);
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                        arms.push_back({pins.extra[k + 1], pins.extra[k]});
                    phi_maps[c].emplace(pid, std::move(arms));
                }
            }

            std::unordered_map<PhiKey, ValueId, PhiKeyHash> new_phi_cache;
            std::vector<ValueId> new_phi_ids;

            auto resolve_val = [&](const std::vector<ValueId>& vals) -> ValueId {
                if (vals[0] == 0)
                    return 0;
                // Check if all refer to the same local body def index.
                auto it0 = lmaps[0].find(vals[0]);
                if (it0 != lmaps[0].end())
                    return live_body[rep][it0->second];

                const Ty ty = m.insts[vals[0]].ty;
                PhiKey pk;
                pk.ty = ty;
                for (size_t c = 0; c < nch; c++) {
                    const ValueId v = vals[c];
                    auto pit = phi_maps[c].find(v);
                    if (pit != phi_maps[c].end()) {
                        for (const auto& [pb, pv] : pit->second)
                            pk.arms.push_back({pb, pv});
                    } else {
                        for (BlockId pb : old_preds[c])
                            pk.arms.push_back({pb, v});
                    }
                }
                // Check if all incoming arms carry the exact same ValueId (dominates every pred => dominates rep!).
                ValueId first_v = pk.arms[0].second;
                bool all_same = true;
                for (const auto& [pb, pv] : pk.arms) {
                    if (pv != first_v) {
                        all_same = false;
                        break;
                    }
                }
                if (all_same)
                    return first_v;

                std::sort(pk.arms.begin(), pk.arms.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                if (auto cit = new_phi_cache.find(pk); cit != new_phi_cache.end())
                    return cit->second;

                IrInst phi;
                phi.op = Op::Phi;
                phi.ty = ty;
                phi.extra.reserve(pk.arms.size() * 2);
                for (const auto& [pb, pv] : pk.arms) {
                    phi.extra.push_back(pv);
                    phi.extra.push_back(pb);
                }
                const ValueId npid = m.add(rep, std::move(phi));
                new_phi_cache.emplace(std::move(pk), npid);
                new_phi_ids.push_back(npid);
                return npid;
            };

            // Remember old Phis of rep before m.add(rep, phi) appends new ones!
            const std::vector<ValueId> rep_old_phis = m.blocks[rep].phis;

            // Rewrite operands of rep's live body instructions.
            std::vector<ValueId> vals(nch);
            const size_t body_n = live_body[rep].size();
            for (size_t i = 0; i < body_n; i++) {
                const ValueId rid = live_body[rep][i];
                for (int k = 0; k < 4; k++) {
                    if (!m.insts[rid].args[k])
                        continue;
                    for (size_t c = 0; c < nch; c++)
                        vals[c] = m.insts[live_body[chosen[c]][i]].args[k];
                    const ValueId mv = resolve_val(vals);
                    m.insts[rid].args[k] = mv;
                }
                const size_t ex_n = m.insts[rid].extra.size();
                for (size_t k = 0; k < ex_n; k++) {
                    if (!m.insts[rid].extra[k])
                        continue;
                    for (size_t c = 0; c < nch; c++)
                        vals[c] = m.insts[live_body[chosen[c]][i]].extra[k];
                    const ValueId mv = resolve_val(vals);
                    m.insts[rid].extra[k] = mv;
                }
            }

            // Rewrite terminator condition operand of rep.
            const ValueId rterm = m.blocks[rep].term;
            if (m.insts[rterm].args[0]) {
                for (size_t c = 0; c < nch; c++)
                    vals[c] = m.insts[m.blocks[chosen[c]].term].args[0];
                const ValueId mv = resolve_val(vals);
                m.insts[rterm].args[0] = mv;
            }

            // Rewrite successor Phis: replace all `chosen` arms with one `(mv, rep)` arm.
            std::vector<BlockId> uniq_s;
            for (BlockId s : m.blocks[rep].succs)
                if (std::find(uniq_s.begin(), uniq_s.end(), s) == uniq_s.end())
                    uniq_s.push_back(s);
            for (BlockId s : uniq_s) {
                for (ValueId pid : m.blocks[s].phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    for (size_t c = 0; c < nch; c++) {
                        const BlockId cb = chosen[c];
                        ValueId inc = 0;
                        const auto& ex = m.insts[pid].extra;
                        for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                            if (ex[k + 1] == cb) {
                                inc = ex[k];
                                break;
                            }
                        }
                        vals[c] = inc;
                    }
                    const ValueId mv = resolve_val(vals);
                    std::vector<ValueId> kept;
                    const auto& ex = m.insts[pid].extra;
                    kept.reserve(ex.size());
                    for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                        const BlockId pr = ex[k + 1];
                        if (!chosen_set.count(pr)) {
                            kept.push_back(ex[k]);
                            kept.push_back(pr);
                        }
                    }
                    kept.push_back(mv);
                    kept.push_back(rep);
                    m.insts[pid].extra.swap(kept);
                }
            }

            // Retire old Phis of rep and install only `new_phi_ids`.
            for (ValueId pid : rep_old_phis)
                m.insts[pid].flags |= IF_Dead;
            m.blocks[rep].phis = std::move(new_phi_ids);

            // Redirect all predecessors of chosen[1..] to `rep` and mark chosen[1..] dead.
            std::unordered_set<BlockId> non_rep(chosen.begin() + 1, chosen.end());
            for (size_t c = 1; c < nch; c++) {
                for (BlockId p : old_preds[c]) {
                    IrBlock& PB = m.blocks[p];
                    if (PB.dead || !PB.term)
                        continue;
                    IrInst& ptm = m.insts[PB.term];
                    if (ptm.op == Op::Branch) {
                        if (non_rep.count(BlockId(ptm.imm)))
                            ptm.imm = rep;
                        PB.succs = {BlockId(ptm.imm)};
                    } else if (ptm.op == Op::CondBranch) {
                        BlockId t = cbranch_taken(ptm.imm);
                        BlockId f = cbranch_fall(ptm.imm);
                        if (non_rep.count(t))
                            t = rep;
                        if (non_rep.count(f))
                            f = rep;
                        if (t == f) {
                            ptm.op = Op::Branch;
                            ptm.sub = 0;
                            ptm.args[0] = 0;
                            ptm.imm = t;
                            PB.succs = {t};
                        } else {
                            ptm.imm = uint64_t(t) | (uint64_t(f) << 32);
                            PB.succs = {t, f};
                        }
                    }
                }
                IrBlock& DB = m.blocks[chosen[c]];
                DB.dead = true;
                for (ValueId id : DB.phis)
                    m.insts[id].flags |= IF_Dead;
                for (ValueId id : DB.body)
                    m.insts[id].flags |= IF_Dead;
                if (DB.term)
                    m.insts[DB.term].flags |= IF_Dead;
                DB.phis.clear();
                DB.succs.clear();
                DB.preds.clear();
            }

            // Mark touched blocks so later groups in this round don't collide.
            for (BlockId b : chosen)
                touched[b] = 1;
            for (BlockId p : used_preds)
                touched[p] = 1;
            for (BlockId s : uniq_s)
                touched[s] = 1;

            const uint32_t removed = uint32_t(nch - 1);
            merged_this_round += removed;
            if (st) {
                st->tailmerge_blocks_removed += removed;
                st->tailmerge_insts_removed += removed * uint32_t(body_n);
            }
        }

        if (merged_this_round == 0) {
            const uint32_t loop_removed = merge_isomorphic_loops(m, g, loop_sig, multi_wave64, st);
            if (loop_removed == 0)
                break;
            any_changed = true;
            refresh_ir_cfg(m, g);
            continue;
        }
        any_changed = true;
        refresh_ir_cfg(m, g);
    }

    return any_changed;
}

bool pass_tailmerge(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    if (m.stage != Stage::compute || m.blocks.size() < 4 || m.rpo.size() < 4 || g.irreducible_edges > 0)
        return false;

    // Count initial live body instructions for the measured default gate:
    //   - Default (opts.tailmerge_min_insts == 0): require init_live_insts >= 6,000, removed >= 1,500, and >= 10%
    //     saved. This captures the large duplicated culling/skinning compute shaders while skipping small hot
    //     shaders (e.g. 22970..22982 where merging doubled VGPRs 32->64/40->80) and tiny <1% merges in huge
    //     raytracing shaders that hurt creation time or scratch.
    //   - Test override (opts.tailmerge_min_insts > 0): commit whenever removed >= opts.tailmerge_min_insts.
    constexpr uint32_t kDefaultMinInitInsts = 6000u;
    constexpr uint32_t kDefaultMinRemovedInsts = 1500u;

    uint32_t init_live_insts = 0;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body)
            if (!(m.insts[id].flags & IF_Dead))
                init_live_insts++;
    }
    const bool use_default_gate = (opts.tailmerge_min_insts == 0);
    if (use_default_gate && init_live_insts < kDefaultMinInitInsts)
        return false;

    IrModule work_m = m;
    Cfg work_g = g;
    PassStats local_st;
    const bool changed = pass_tailmerge_impl(work_m, work_g, &local_st);
    if (!changed)
        return false;

    const uint32_t rm_insts = local_st.tailmerge_insts_removed;
    if (use_default_gate) {
        if (rm_insts < kDefaultMinRemovedInsts || uint64_t(rm_insts) * 10ull < uint64_t(init_live_insts))
            return false;
    } else {
        if (rm_insts < opts.tailmerge_min_insts)
            return false;
    }

    m = std::move(work_m);
    g = std::move(work_g);
    if (st) {
        st->tailmerge_blocks_removed += local_st.tailmerge_blocks_removed;
        st->tailmerge_insts_removed += local_st.tailmerge_insts_removed;
    }
    return true;
}

} // namespace xlat::ir
