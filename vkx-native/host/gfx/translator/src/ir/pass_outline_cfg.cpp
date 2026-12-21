// Predicates, intra-block canonicalization, ipdom, SESE discovery, and CFG/IR helpers for pass_outline.
#include "pass_outline_internal.h"

#include <algorithm>
#include <queue>
#include <unordered_set>

namespace xlat::ir {
namespace outline_detail {

bool is_module_const(const IrModule& m, ValueId v) {
    if (!v || v >= m.insts.size())
        return false;
    switch (m.insts[v].op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::MaskConst:
    case Op::Undef:
        return true;
    default:
        return false;
    }
}

bool is_forbidden_op(Op op) {
    switch (op) {
    case Op::Return:
    case Op::Export:
    case Op::SendMsg:
    case Op::VertexFetch:
    case Op::InterpP1:
    case Op::InterpP2:
    case Op::InterpMov:
    case Op::InterpAttr:
    case Op::Call:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
        return true;
    default:
        return false;
    }
}

// True if v is or transitively selects/merges a Const32 (used to protect literal sampler descriptors from becoming
// Op::Param, since spv_image.cpp treats Op::Param sampler words as loaded).
bool reaches_const32(const IrModule& m, ValueId v, int depth) {
    if (!v || v >= m.insts.size() || depth > 8)
        return false;
    const IrInst& ins = m.insts[v];
    switch (ins.op) {
    case Op::Const32:
        return true;
    case Op::Copy:
    case Op::Bitcast:
        return reaches_const32(m, ins.args[0], depth + 1);
    case Op::Select:
    case Op::LaneSelect:
        return reaches_const32(m, ins.args[1], depth + 1) || reaches_const32(m, ins.args[2], depth + 1);
    case Op::Phi:
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
            if (ins.extra[k] != v && reaches_const32(m, ins.extra[k], depth + 1))
                return true;
        return false;
    default:
        return false;
    }
}

// Check if an ImgSampleKind carries a texel offset in extra[0].
bool img_sample_has_offset(ImgSampleKind k) {
    switch (k) {
    case ImgSampleKind::SampleO:
    case ImgSampleKind::Gather4LZO:
    case ImgSampleKind::Gather4LO:
        return true;
    default:
        return false;
    }
}

// True if external operand slot `slot_idx` (0..3 for args[0..3], 4+k for extra[k]) of instruction `ins` MUST NOT
// have a constant turned into an Op::Param (and must match identically when constant/literal).
bool operand_must_lock_const(const IrModule& m, const IrInst& ins, uint32_t slot_idx, ValueId a0, ValueId a1) {
    switch (ins.op) {
    case Op::ImgSample: {
        const uint32_t naddr = img_meta_naddr(ins.imm);
        const uint32_t nrsrc = img_meta_nrsrc(ins.imm);
        if (slot_idx >= 4u) {
            const uint32_t ek = slot_idx - 4u;
            if (ek >= naddr + nrsrc) {
                // Sampler word: never turn a literal sampler constant (or Phi/Select reaching Const32) into Op::Param.
                if (reaches_const32(m, a0) || reaches_const32(m, a1))
                    return true;
            } else if (ek == 0 && img_sample_has_offset(ImgSampleKind(ins.sub))) {
                if (m.insts[a0].op == Op::Const32 || m.insts[a1].op == Op::Const32)
                    return true;
            }
        }
        break;
    }
    case Op::SLoad:
        if (slot_idx == 1) {
            uint32_t c0 = 1, c1 = 1;
            const bool z0 = m.is_const32(a0, c0) && c0 == 0;
            const bool z1 = m.is_const32(a1, c1) && c1 == 0;
            if (z0 || z1)
                return true;
        }
        break;
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
        if (slot_idx == 3) {
            uint32_t c0 = 0, c1 = 0;
            const bool t0 = m.is_const32(a0, c0) && ((c0 >> 23) & 1u);
            const bool t1 = m.is_const32(a1, c1) && ((c1 >> 23) & 1u);
            if (t0 || t1)
                return true;
        }
        break;
    case Op::ReadLane:
        // Only Stage::pixel quad model inspects Const32 lane index in spv_wave.cpp; compute handles dynamic Param.
        if (m.stage == Stage::pixel && slot_idx == 1 &&
            (m.insts[a0].op == Op::Const32 || m.insts[a1].op == Op::Const32))
            return true;
        break;
    case Op::WriteLane:
        if (m.stage == Stage::pixel && slot_idx == 2 &&
            (m.insts[a0].op == Op::Const32 || m.insts[a1].op == Op::Const32))
            return true;
        break;
    default:
        break;
    }
    return false;
}

// Strictly bit-for-bit commutative integer/bool/mask ops (never float, to preserve NaN payloads identically).
bool is_commutative_binop(const IrInst& ins) {
    switch (ins.op) {
    case Op::IAdd:
    case Op::IMul:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::IMinS:
    case Op::IMaxS:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IAddCarry:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskEq:
    case Op::MaskNe:
        return true;
    case Op::ICmp:
    case Op::ICmp64:
    case Op::ICmp16: {
        const CmpPred pr = CmpPred(ins.sub & 0xfu);
        return pr == CmpPred::EQ || pr == CmpPred::NE;
    }
    default:
        return false;
    }
}

EffectKind inst_effect_kind(const IrInst& ins) {
    if (ins.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
        return EffectKind::Sync;
    switch (ins.op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::MovRelWrite:
    case Op::Barrier:
    case Op::WorkgroupAny:
    case Op::SetRegMode:
    case Op::Call:
    case Op::Export:
    case Op::SendMsg:
    case Op::VertexFetch:
        return EffectKind::Sync;
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::UboLoad:
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::ImgLoad:
    case Op::ImgSample:
    case Op::ImgGetResinfo:
    case Op::BvhIntersect:
    case Op::LdsRead:
    case Op::MovRelRead:
        return EffectKind::Read;
    default:
        return EffectKind::Pure;
    }
}

void restore_canonicalize(IrModule& m, const CanonUndo& undo) {
    for (const auto& [id, ab] : undo.swapped_args) {
        m.insts[id].args[0] = ab.first;
        m.insts[id].args[1] = ab.second;
    }
    for (const auto& [b, body] : undo.bodies)
        m.blocks[b].body = body;
}

// Intra-block SSA DAG canonicalization: deterministically orders independent pure instructions and commutative
// operands inside each live block while strictly preserving all SSA def-use edges, Tuple->Extract adjacency, and
// memory/barrier/effect ordering. Eliminates false mismatches caused by RDNA2 instruction scheduling differences
// between inlined copies of the same function. Records an undo log so non-outlined modules are restored bit-for-bit.
void canonicalize_blocks(IrModule& m, CanonUndo& undo) {
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead || B.body.size() < 2)
            continue;
        undo.bodies.push_back({b, B.body});

        // Collect live instructions in B.body.
        std::vector<ValueId> live;
        live.reserve(B.body.size());
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                live.push_back(id);
        const uint32_t n = uint32_t(live.size());
        if (n < 2) {
            B.body = std::move(live);
            continue;
        }

        std::unordered_map<ValueId, uint32_t> pos;
        pos.reserve(n * 2);
        for (uint32_t i = 0; i < n; i++)
            pos[live[i]] = i;

        // 1. Compute bottom-up structural key `fwd_key` and normalize commutative operand order.
        //    Do NOT hash constant immediate values into `fwd_key` so two copies differing only in a constant operand
        //    (e.g. ReadLane spill lane 12 vs 16) sort identically by their downstream use (`bwd_key`)!
        std::vector<uint64_t> fwd_key(n, 0);
        auto opnd_key = [&](ValueId v) -> uint64_t {
            if (!v)
                return 0x101ull;
            if (auto it = pos.find(v); it != pos.end())
                return hash_mix(0x2000ull, fwd_key[it->second]);
            if (is_module_const(m, v))
                return hash_mix(0x3000ull, uint64_t(m.insts[v].op) | (uint64_t(m.insts[v].ty) << 16));
            return hash_mix(0x4000ull, uint64_t(m.insts[v].ty));
        };
        auto opnd_rank = [&](ValueId v) -> std::pair<uint8_t, uint64_t> {
            if (!v)
                return {3, 0};
            if (is_module_const(m, v))
                return {2, uint64_t(m.insts[v].op) | (uint64_t(m.insts[v].ty) << 16)};
            if (auto it = pos.find(v); it != pos.end())
                return {0, fwd_key[it->second]};
            return {1, uint64_t(m.insts[v].ty)};
        };

        for (uint32_t i = 0; i < n; i++) {
            IrInst& ins = m.insts[live[i]];
            if (is_commutative_binop(ins) && ins.args[0] && ins.args[1]) {
                if (opnd_rank(ins.args[1]) < opnd_rank(ins.args[0])) {
                    undo.swapped_args.push_back({live[i], {ins.args[0], ins.args[1]}});
                    std::swap(ins.args[0], ins.args[1]);
                }
            }
            uint64_t h = 0x517cc1b727220a95ull;
            h = hash_mix(h, uint64_t(ins.op) | (uint64_t(ins.ty) << 16) | (uint64_t(ins.sub) << 24) |
                                (uint64_t(ins.fp_mode) << 32) | (uint64_t(ins.nresults) << 40));
            h = hash_mix(h, uint64_t(ins.flags & ~IF_Dead));
            h = hash_mix(h, ins.imm);
            h = hash_mix(h, ins.extra.size());
            if (auto mo = m.mem_origins.find(live[i]); mo != m.mem_origins.end()) {
                const MemOrigin& f = mo->second;
                h = hash_mix(h, (uint64_t(f.kind) << 48) | (uint64_t(f.arg_cls) << 40) | (uint64_t(f.arg_idx) << 24) |
                                    uint64_t(f.const_off));
            }
            if (is_commutative_binop(ins)) {
                const uint64_t k0 = opnd_key(ins.args[0]), k1 = opnd_key(ins.args[1]);
                h = hash_mix(h, k0 + k1);
                h = hash_mix(h, k0 ^ k1);
                h = hash_mix(h, opnd_key(ins.args[2]));
                h = hash_mix(h, opnd_key(ins.args[3]));
            } else {
                for (int s = 0; s < 4; s++)
                    h = hash_mix(h, opnd_key(ins.args[s]));
            }
            for (ValueId a : ins.extra)
                h = hash_mix(h, opnd_key(a));
            fwd_key[i] = h;
        }

        // 2. Build intra-block DAG edges (SSA def-use + memory/sync ordering) and reverse-use `bwd_key`.
        std::vector<std::vector<uint32_t>> adj(n);
        std::vector<uint32_t> indeg(n, 0);
        auto add_edge = [&](uint32_t u, uint32_t v) {
            if (u >= v)
                return;
            for (uint32_t x : adj[u])
                if (x == v)
                    return;
            adj[u].push_back(v);
            indeg[v]++;
        };

        std::vector<std::vector<uint64_t>> use_tags(n);
        uint32_t last_sync = kNo;
        std::vector<uint32_t> reads_since_sync;
        for (uint32_t i = 0; i < n; i++) {
            const IrInst& ins = m.insts[live[i]];
            for (uint32_t s = 0; s < 4; s++) {
                if (auto it = pos.find(ins.args[s]); it != pos.end()) {
                    add_edge(it->second, i);
                    const uint32_t slot_tag = (is_commutative_binop(ins) && s < 2) ? 0u : s;
                    use_tags[it->second].push_back(hash_mix(fwd_key[i], slot_tag));
                }
            }
            for (uint32_t s = 0; s < ins.extra.size(); s++) {
                if (auto it = pos.find(ins.extra[s]); it != pos.end()) {
                    add_edge(it->second, i);
                    use_tags[it->second].push_back(hash_mix(fwd_key[i], 4u + s));
                }
            }
            const EffectKind ek = inst_effect_kind(ins);
            if (ek == EffectKind::Sync) {
                if (last_sync != kNo)
                    add_edge(last_sync, i);
                for (uint32_t r : reads_since_sync)
                    add_edge(r, i);
                reads_since_sync.clear();
                last_sync = i;
            } else if (ek == EffectKind::Read) {
                if (last_sync != kNo)
                    add_edge(last_sync, i);
                reads_since_sync.push_back(i);
            }
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (uint32_t s = 0; s < 4; s++)
                if (auto it = pos.find(tm.args[s]); it != pos.end())
                    use_tags[it->second].push_back(hash_mix(0x7000ull + uint64_t(tm.op), s));
        }

        std::vector<uint64_t> bwd_key(n, 0);
        for (uint32_t i = n; i-- > 0;) {
            auto& tags = use_tags[i];
            std::sort(tags.begin(), tags.end());
            uint64_t h = fwd_key[i];
            for (uint64_t t : tags)
                h = hash_mix(h, t);
            bwd_key[i] = h;
        }

        // 3. Deterministic min-heap Kahn topological sort (keeping Op::Extract tightly paired with its Tuple producer).
        struct HeapItem {
            uint8_t extract_pri; // 0 for Op::Extract, 1 otherwise
            uint64_t k1;
            uint64_t k2;
            uint32_t orig_idx;
            bool operator>(const HeapItem& o) const {
                if (extract_pri != o.extract_pri)
                    return extract_pri > o.extract_pri;
                if (k1 != o.k1)
                    return k1 > o.k1;
                if (k2 != o.k2)
                    return k2 > o.k2;
                return orig_idx > o.orig_idx;
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (uint32_t i = 0; i < n; i++) {
            if (indeg[i] == 0) {
                const uint8_t ep = m.insts[live[i]].op == Op::Extract ? 0u : 1u;
                pq.push({ep, fwd_key[i], bwd_key[i], i});
            }
        }
        std::vector<ValueId> ordered;
        ordered.reserve(n);
        while (!pq.empty()) {
            const uint32_t u = pq.top().orig_idx;
            pq.pop();
            ordered.push_back(live[u]);
            for (uint32_t v : adj[u]) {
                if (--indeg[v] == 0) {
                    const uint8_t ep = m.insts[live[v]].op == Op::Extract ? 0u : 1u;
                    pq.push({ep, fwd_key[v], bwd_key[v], v});
                }
            }
        }
        if (ordered.size() == n)
            B.body = std::move(ordered);
    }
}

bool inst_is_cross_lane(const IrModule& m, const IrInst& ins) {
    switch (ins.op) {
    case Op::ReadFirstLane:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskWqm:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskBfm:
    case Op::WorkgroupAny:
        return true;
    case Op::Barrier:
        return ins.sub == Barrier_Subgroup;
    case Op::MaskAny: {
        bool c = false;
        if (m.is_const_mask(ins.args[0], c))
            return false;
        return !(ins.flags & IF_PerLane);
    }
    case Op::Call:
        return ins.imm < m.outlined.size() && m.outlined[ins.imm].has_cross_lane;
    default:
        return false;
    }
}

uint32_t count_live_insts(const IrModule& m) {
    uint32_t total = 0;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
                total++;
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                total++;
        if (B.term)
            total++;
    }
    return total;
}

// Compute immediate post-dominators over live blocks of `m`; virtual exit is `nb`, `kNo` if unreachable from exit.
std::vector<uint32_t> compute_ipdom(const IrModule& m) {
    const uint32_t nb = uint32_t(m.blocks.size()), X = nb;
    std::vector<uint32_t> po(nb + 1, kNo), order;
    std::vector<std::vector<uint32_t>> rkids(nb + 1);
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        if (m.blocks[b].succs.empty())
            rkids[X].push_back(b);
        for (BlockId p : m.blocks[b].preds)
            if (p < nb && !m.blocks[p].dead)
                rkids[b].push_back(p);
    }
    std::vector<uint8_t> seen(nb + 1, 0);
    std::vector<std::pair<uint32_t, uint32_t>> stack{{X, 0}};
    seen[X] = 1;
    while (!stack.empty()) {
        auto& [u, k] = stack.back();
        if (k < rkids[u].size()) {
            const uint32_t v = rkids[u][k++];
            if (!seen[v]) {
                seen[v] = 1;
                stack.push_back({v, 0});
            }
        } else {
            po[u] = uint32_t(order.size());
            order.push_back(u);
            stack.pop_back();
        }
    }
    std::vector<uint32_t> ipdom(nb + 1, kNo);
    ipdom[X] = X;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = order.size(); k-- > 0;) {
            const uint32_t u = order[k];
            if (u == X)
                continue;
            uint32_t d = kNo;
            const auto& sc = m.blocks[u].succs;
            if (sc.empty()) {
                d = X;
            } else {
                for (BlockId p : sc) {
                    if (ipdom[p] == kNo)
                        continue;
                    if (d == kNo) {
                        d = p;
                        continue;
                    }
                    uint32_t a = p, b = d;
                    while (a != b) {
                        while (po[a] < po[b])
                            a = ipdom[a];
                        while (po[b] < po[a])
                            b = ipdom[b];
                    }
                    d = a;
                }
            }
            if (d != ipdom[u]) {
                ipdom[u] = d;
                changed = true;
            }
        }
    }
    return ipdom;
}

// Rebuilds Cfg `g` (edge lists, RPO, dominators, back edges, loops, merge flags) from `m.blocks` and updates `m.rpo`.
void refresh_cfg_and_rpo(IrModule& m, Cfg& g) {
    const uint32_t nb = uint32_t(m.blocks.size());
    const uint32_t old_nb = uint32_t(g.blocks.size());
    if (old_nb < nb) {
        g.blocks.resize(nb);
        for (uint32_t b = old_nb; b < nb; b++) {
            g.blocks[b].first = ~0u;
            g.blocks[b].last = 0;
            g.blocks[b].orig = b;
        }
    }

    g.succ.clear();
    for (uint32_t b = 0; b < nb; b++) {
        g.blocks[b].succ_at = uint32_t(g.succ.size());
        if (!m.blocks[b].dead) {
            for (BlockId s : m.blocks[b].succs) {
                bool dup = false;
                for (uint32_t q = g.blocks[b].succ_at; q < g.succ.size(); q++)
                    dup |= g.succ[q] == s;
                if (!dup)
                    g.succ.push_back(s);
            }
        }
        g.blocks[b].nsucc = uint32_t(g.succ.size()) - g.blocks[b].succ_at;
    }

    std::vector<uint32_t> state(nb, 0);
    std::vector<uint64_t> retreating;
    std::vector<std::pair<uint32_t, uint32_t>> stack;
    g.order.clear();
    if (nb > 0 && !m.blocks[0].dead) {
        stack.push_back({0, 0});
        state[0] = 1;
    }
    while (!stack.empty()) {
        auto [b, i] = stack.back();
        stack.pop_back();
        const Cfg::Block& B = g.blocks[b];
        if (i < B.nsucc) {
            stack.push_back({b, i + 1});
            const uint32_t t = g.succ[B.succ_at + i];
            if (state[t] == 0) {
                state[t] = 1;
                stack.push_back({t, 0});
            } else if (state[t] == 1) {
                retreating.push_back(uint64_t(b) << 32 | t);
            }
        } else {
            state[b] = 2;
            g.order.push_back(b);
        }
    }
    std::reverse(g.order.begin(), g.order.end());
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].rpo = kNo;
    for (uint32_t i = 0; i < g.order.size(); i++)
        g.blocks[g.order[i]].rpo = i;

    std::vector<uint32_t> cnt(nb + 1, 0);
    for (uint32_t b : g.order)
        for (uint32_t q = 0; q < g.blocks[b].nsucc; q++)
            cnt[g.succ[g.blocks[b].succ_at + q]]++;
    g.pred.assign(g.succ.size(), 0);
    uint32_t at = 0;
    for (uint32_t b = 0; b < nb; b++) {
        g.blocks[b].pred_at = at;
        g.blocks[b].npred = 0;
        at += cnt[b];
    }
    for (uint32_t b : g.order)
        for (uint32_t q = 0; q < g.blocks[b].nsucc; q++) {
            Cfg::Block& T = g.blocks[g.succ[g.blocks[b].succ_at + q]];
            g.pred[T.pred_at + T.npred++] = b;
        }

    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].idom = kNo;
    if (!g.order.empty())
        g.blocks[g.order[0]].idom = g.order[0];
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t i = 1; i < g.order.size(); i++) {
            const uint32_t b = g.order[i];
            uint32_t nw = kNo;
            const Cfg::Block& B = g.blocks[b];
            for (uint32_t q = 0; q < B.npred; q++) {
                const uint32_t p = g.pred[B.pred_at + q];
                if (g.blocks[p].idom == kNo)
                    continue;
                if (nw == kNo) {
                    nw = p;
                    continue;
                }
                uint32_t a = p, c = nw;
                while (a != c) {
                    while (g.blocks[a].rpo > g.blocks[c].rpo)
                        a = g.blocks[a].idom;
                    while (g.blocks[c].rpo > g.blocks[a].rpo)
                        c = g.blocks[c].idom;
                }
                nw = a;
            }
            if (g.blocks[b].idom != nw) {
                g.blocks[b].idom = nw;
                changed = true;
            }
        }
    }

    g.back.clear();
    g.irreducible_edges = 0;
    for (uint64_t e : retreating) {
        const uint32_t u = uint32_t(e >> 32), v = uint32_t(e);
        if (g.dominates(v, u))
            g.back.push_back(e);
        else
            g.irreducible_edges++;
    }
    std::sort(g.back.begin(), g.back.end());
    g.loops = 0;
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].header = g.blocks[b].merge = false;
    for (uint64_t e : g.back)
        if (!g.blocks[uint32_t(e)].header) {
            g.blocks[uint32_t(e)].header = true;
            g.loops++;
        }
    std::fill(cnt.begin(), cnt.end(), 0);
    for (uint32_t b : g.order)
        for (uint32_t q = 0; q < g.blocks[b].nsucc; q++) {
            const uint32_t t = g.succ[g.blocks[b].succ_at + q];
            if (!g.is_back(b, t))
                cnt[t]++;
        }
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].merge = cnt[b] >= 2;

    m.set_rpo(g.order);
}

// Build a local 0-based Cfg over `fn_blocks` (entry = 0) and verify reducibility + structure it, then remap
// both `out_cfg` (indexed by global BlockId) and `out_st` events to global BlockIds.
bool build_and_structure_outlined_cfg_impl(const IrModule& m, const Cfg& orig_g, const std::vector<BlockId>& fn_blocks,
                                           const std::vector<std::vector<BlockId>>& fn_succs, Cfg& out_cfg,
                                           Structure& out_st, bool dry_run) {
    const uint32_t M = uint32_t(fn_blocks.size());
    std::unordered_map<BlockId, uint32_t> loc;
    loc.reserve(M * 2);
    for (uint32_t i = 0; i < M; i++)
        loc[fn_blocks[i]] = i;

    Cfg lg;
    lg.blocks.resize(M);
    for (uint32_t i = 0; i < M; i++) {
        lg.blocks[i].first = ~0u;
        lg.blocks[i].last = 0;
        lg.blocks[i].orig = i;
        lg.blocks[i].succ_at = uint32_t(lg.succ.size());
        for (BlockId s : fn_succs[i]) {
            auto it = loc.find(s);
            if (it == loc.end())
                return false;
            bool dup = false;
            for (uint32_t q = lg.blocks[i].succ_at; q < lg.succ.size(); q++)
                dup |= lg.succ[q] == it->second;
            if (!dup)
                lg.succ.push_back(it->second);
        }
        lg.blocks[i].nsucc = uint32_t(lg.succ.size()) - lg.blocks[i].succ_at;
    }

    // DFS RPO from local 0
    std::vector<uint32_t> state(M, 0);
    std::vector<uint64_t> retreating;
    std::vector<std::pair<uint32_t, uint32_t>> stack{{0, 0}};
    state[0] = 1;
    while (!stack.empty()) {
        auto [b, i] = stack.back();
        stack.pop_back();
        const Cfg::Block& B = lg.blocks[b];
        if (i < B.nsucc) {
            stack.push_back({b, i + 1});
            const uint32_t t = lg.succ[B.succ_at + i];
            if (state[t] == 0) {
                state[t] = 1;
                stack.push_back({t, 0});
            } else if (state[t] == 1) {
                retreating.push_back(uint64_t(b) << 32 | t);
            }
        } else {
            state[b] = 2;
            lg.order.push_back(b);
        }
    }
    std::reverse(lg.order.begin(), lg.order.end());
    if (lg.order.size() != M)
        return false; // unreachable block in outlined subgraph
    for (uint32_t i = 0; i < M; i++)
        lg.blocks[lg.order[i]].rpo = i;

    std::vector<uint32_t> cnt(M + 1, 0);
    for (uint32_t b : lg.order)
        for (uint32_t q = 0; q < lg.blocks[b].nsucc; q++)
            cnt[lg.succ[lg.blocks[b].succ_at + q]]++;
    lg.pred.assign(lg.succ.size(), 0);
    uint32_t at = 0;
    for (uint32_t b = 0; b < M; b++) {
        lg.blocks[b].pred_at = at;
        lg.blocks[b].npred = 0;
        at += cnt[b];
    }
    for (uint32_t b : lg.order)
        for (uint32_t q = 0; q < lg.blocks[b].nsucc; q++) {
            Cfg::Block& T = lg.blocks[lg.succ[lg.blocks[b].succ_at + q]];
            lg.pred[T.pred_at + T.npred++] = b;
        }

    for (uint32_t b = 0; b < M; b++)
        lg.blocks[b].idom = kNo;
    lg.blocks[0].idom = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t i = 1; i < lg.order.size(); i++) {
            const uint32_t b = lg.order[i];
            uint32_t nw = kNo;
            const Cfg::Block& B = lg.blocks[b];
            for (uint32_t q = 0; q < B.npred; q++) {
                const uint32_t p = lg.pred[B.pred_at + q];
                if (lg.blocks[p].idom == kNo)
                    continue;
                if (nw == kNo) {
                    nw = p;
                    continue;
                }
                uint32_t a = p, c = nw;
                while (a != c) {
                    while (lg.blocks[a].rpo > lg.blocks[c].rpo)
                        a = lg.blocks[a].idom;
                    while (lg.blocks[c].rpo > lg.blocks[a].rpo)
                        c = lg.blocks[c].idom;
                }
                nw = a;
            }
            if (lg.blocks[b].idom != nw) {
                lg.blocks[b].idom = nw;
                changed = true;
            }
        }
    }

    lg.back.clear();
    lg.irreducible_edges = 0;
    for (uint64_t e : retreating) {
        const uint32_t u = uint32_t(e >> 32), v = uint32_t(e);
        if (lg.dominates(v, u))
            lg.back.push_back(e);
        else
            lg.irreducible_edges++;
    }
    if (lg.irreducible_edges != 0)
        return false;
    std::sort(lg.back.begin(), lg.back.end());
    lg.loops = 0;
    for (uint64_t e : lg.back)
        if (!lg.blocks[uint32_t(e)].header) {
            lg.blocks[uint32_t(e)].header = true;
            lg.loops++;
        }
    std::fill(cnt.begin(), cnt.end(), 0);
    for (uint32_t b : lg.order)
        for (uint32_t q = 0; q < lg.blocks[b].nsucc; q++) {
            const uint32_t t = lg.succ[lg.blocks[b].succ_at + q];
            if (!lg.is_back(b, t))
                cnt[t]++;
        }
    for (uint32_t b = 0; b < M; b++)
        lg.blocks[b].merge = cnt[b] >= 2;

    if (!structure(lg, out_st))
        return false;
    if (dry_run)
        return true;

    // Remap Structure events from local 0..M-1 to global BlockIds.
    for (Event& e : out_st.events) {
        switch (e.kind) {
        case Event::open_loop:
        case Event::close_loop:
        case Event::open_block:
        case Event::close_block:
        case Event::node:
        case Event::branch_if:
        case Event::branch_else:
        case Event::branch_end:
        case Event::go_return:
            e.a = fn_blocks[e.a];
            break;
        case Event::go_continue:
        case Event::go_break:
            e.a = fn_blocks[e.a];
            e.b = fn_blocks[e.b];
            break;
        }
    }

    // Remap Cfg to global BlockId indexing (preserving orig_g's first/last for loop_bound.cpp).
    out_cfg = Cfg{};
    size_t max_blk = m.blocks.size();
    for (BlockId gb : fn_blocks)
        if (size_t(gb) + 1 > max_blk)
            max_blk = size_t(gb) + 1;
    out_cfg.blocks.resize(max_blk);
    for (auto& cb : out_cfg.blocks) {
        cb.first = ~0u;
        cb.last = 0;
        cb.rpo = kNo;
        cb.idom = kNo;
        cb.header = cb.merge = false;
        cb.succ_at = cb.nsucc = cb.pred_at = cb.npred = 0;
    }
    out_cfg.succ.resize(lg.succ.size());
    for (size_t k = 0; k < lg.succ.size(); k++)
        out_cfg.succ[k] = fn_blocks[lg.succ[k]];
    out_cfg.pred.resize(lg.pred.size());
    for (size_t k = 0; k < lg.pred.size(); k++)
        out_cfg.pred[k] = fn_blocks[lg.pred[k]];
    out_cfg.order.resize(lg.order.size());
    for (size_t k = 0; k < lg.order.size(); k++)
        out_cfg.order[k] = fn_blocks[lg.order[k]];
    out_cfg.back.reserve(lg.back.size());
    for (uint64_t e : lg.back) {
        const uint32_t u = fn_blocks[uint32_t(e >> 32)];
        const uint32_t v = fn_blocks[uint32_t(e)];
        out_cfg.back.push_back(uint64_t(u) << 32 | v);
    }
    std::sort(out_cfg.back.begin(), out_cfg.back.end());
    out_cfg.loops = lg.loops;
    for (uint32_t i = 0; i < M; i++) {
        const BlockId gb = fn_blocks[i];
        Cfg::Block& dst = out_cfg.blocks[gb];
        dst = lg.blocks[i];
        dst.idom = (lg.blocks[i].idom < M) ? fn_blocks[lg.blocks[i].idom] : kNo;
        if (gb < orig_g.blocks.size()) {
            dst.first = orig_g.blocks[gb].first;
            dst.last = orig_g.blocks[gb].last;
            dst.orig = orig_g.blocks[gb].orig;
        } else {
            dst.first = ~0u;
            dst.last = 0;
            dst.orig = gb;
        }
    }
    return true;
}

bool is_internal_val(const IrModule& m, const RegionCand& R, ValueId v) {
    if (!v || v >= m.insts.size())
        return false;
    const IrInst& ins = m.insts[v];
    if (is_module_const(m, v) || ins.op == Op::Entry || ins.op == Op::MaskEntry || ins.op == Op::Param)
        return false;
    auto it = R.loc.find(ins.block);
    if (it == R.loc.end())
        return false;
    // When H has no internal back-edge preds, H.phis merge only outside values (they move to C_j before Op::Call).
    if (it->second == 0 && !R.has_loop_back && ins.op == Op::Phi)
        return false;
    return true;
}

std::vector<BlockMeta> build_block_meta(const IrModule& m, bool allow_calls) {
    const uint32_t nb = uint32_t(m.blocks.size());
    std::vector<BlockMeta> meta(nb);
    const uint64_t wg_thr = uint64_t(m.group[0]) * m.group[1] * m.group[2];
    const bool multi_wave64 = !m.compute_shell && m.wave == 64 && wg_thr > 64u;
    for (uint32_t b = 0; b < nb; b++) {
        BlockMeta& bm = meta[b];
        const IrBlock& B = m.blocks[b];
        if (B.dead || b == 0 || B.region_id >= 0 || B.succs.empty() || !B.term) {
            bm.forbidden = 1;
            continue;
        }
        const IrInst& tm = m.insts[B.term];
        if (is_forbidden_op(tm.op)) {
            bm.forbidden = 1;
            continue;
        }
        uint64_t h = 0x517cc1b727220a95ull;
        uint32_t live_cnt = 0, weighted_cnt = 0, non_wrap = 0;
        bool bad = false;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (is_forbidden_op(ins.op) && !(allow_calls && ins.op == Op::Call)) {
                bad = true;
                break;
            }
            if (multi_wave64 && !B.group_uniform &&
                (inst_is_cross_lane(m, ins) || ins.op == Op::MaskFromLane || ins.op == Op::MaskFromBits ||
                 ins.op == Op::MaskLaneBit || ins.op == Op::MaskAny)) {
                bad = true;
                break;
            }
            live_cnt++;
            if (allow_calls && (ins.op == Op::BufLoadFmt || ins.op == Op::BufStoreFmt))
                weighted_cnt += 16u;
            else
                weighted_cnt++;
            if (ins.op != Op::Call && ins.op != Op::Extract)
                non_wrap++;
            h = hash_mix(h, uint64_t(ins.op) | (uint64_t(ins.ty) << 16) | (uint64_t(ins.sub) << 24) |
                                (uint64_t(ins.fp_mode) << 32) | (uint64_t(ins.nresults) << 40));
            h = hash_mix(h, uint64_t(ins.flags & ~IF_Dead));
            h = hash_mix(h, ins.imm);
            h = hash_mix(h, ins.extra.size());
            if (auto mo = m.mem_origins.find(id); mo != m.mem_origins.end()) {
                const MemOrigin& f = mo->second;
                h = hash_mix(h, (uint64_t(f.kind) << 48) | (uint64_t(f.arg_cls) << 40) | (uint64_t(f.arg_idx) << 24) |
                                    uint64_t(f.const_off));
            }
        }
        if (bad) {
            bm.forbidden = 1;
            continue;
        }
        h = hash_mix(h, live_cnt);
        h = hash_mix(h, uint64_t(tm.op) | (uint64_t(tm.sub) << 16) | (uint64_t(tm.flags & ~IF_Dead) << 24));
        bm.live_cnt = weighted_cnt + 1;
        bm.non_wrapper = non_wrap;
        bm.body_hash = h;
        if (tm.op == Op::Branch) {
            bm.term_kind = 1;
            bm.term_t0 = BlockId(tm.imm & 0xffffffffu);
        } else if (tm.op == Op::CondBranch) {
            bm.term_kind = 2;
            bm.term_t0 = cbranch_taken(tm.imm);
            bm.term_t1 = cbranch_fall(tm.imm);
        }
    }
    return meta;
}

// Lightweight SESE discovery using precomputed BlockMeta and reusable scratch arrays (zero hash-map allocations).
// Sets `fatal_for_h = true` when DFS from H hits a forbidden block or a block not dominated by H; because every
// further post-dominator X' of X is strictly post-dominated by X, any path H -> b avoiding X also avoids X', so the
// caller can immediately stop walking ipdom[X] for this H.
bool discover_region_proto(const IrModule& m, const Cfg& g, const std::vector<BlockMeta>& meta, BlockId H, BlockId X,
                           uint32_t min_region_insts, bool compute_topo, DiscoverScratch& sc, CandProto& out,
                           bool& fatal_for_h, uint32_t min_param_insts) {
    fatal_for_h = false;
    if (H == 0 || H == X || meta[H].forbidden || m.blocks[X].dead) {
        if (H == 0 || meta[H].forbidden)
            fatal_for_h = true;
        return false;
    }

    if (++sc.cur_stamp == 0) {
        std::fill(sc.stamp.begin(), sc.stamp.end(), 0);
        sc.cur_stamp = 1;
    }
    const uint32_t st = sc.cur_stamp;
    sc.post.clear();
    sc.stack.clear();
    sc.stack.push_back({H, 0});
    sc.stamp[H] = st;
    bool hits_x = false;

    while (!sc.stack.empty()) {
        auto [b, idx] = sc.stack.back();
        sc.stack.pop_back();
        if (meta[b].forbidden || !g.dominates(H, b)) {
            fatal_for_h = true;
            return false;
        }
        const IrBlock& B = m.blocks[b];
        if (idx < B.succs.size()) {
            sc.stack.push_back({b, idx + 1});
            const BlockId s = B.succs[idx];
            if (s == X) {
                hits_x = true;
            } else if (sc.stamp[s] != st) {
                sc.stamp[s] = st;
                sc.stack.push_back({s, 0});
            }
        } else {
            sc.post.push_back(b);
        }
    }
    if (!hits_x || sc.post.empty())
        return false;
    std::reverse(sc.post.begin(), sc.post.end());

    // Strict single-entry check: every b != H in R must have ALL live preds in R.
    bool h_has_out = false, h_has_in = false;
    for (BlockId p : m.blocks[H].preds) {
        if (m.blocks[p].dead)
            continue;
        if (sc.stamp[p] == st)
            h_has_in = true;
        else
            h_has_out = true;
    }
    if (!h_has_out)
        return false;
    for (size_t i = 1; i < sc.post.size(); i++) {
        for (BlockId p : m.blocks[sc.post[i]].preds) {
            if (m.blocks[p].dead)
                continue;
            if (sc.stamp[p] != st)
                return false;
        }
    }

    const uint32_t N = uint32_t(sc.post.size());
    uint32_t live_cnt = 0;
    for (uint32_t i = 0; i < N; i++) {
        const BlockId b = sc.post[i];
        sc.loc[b] = i;
        live_cnt += meta[b].live_cnt;
    }
    if (live_cnt < min_region_insts || (N == 1 && meta[sc.post[0]].non_wrapper == 0)) {
        for (BlockId b : sc.post)
            sc.loc[b] = kNo;
        return false;
    }

    uint64_t h = 0xcbf29ce484222325ull;
    h = hash_mix(h, N);
    h = hash_mix(h, h_has_in ? 1u : 0u);
    uint32_t exit_pred_cnt = 0;
    for (uint32_t bi = 0; bi < N; bi++) {
        const BlockId b = sc.post[bi];
        const IrBlock& B = m.blocks[b];
        const BlockMeta& bm = meta[b];
        h = hash_mix(h, B.group_uniform ? 1u : 0u);
        h = hash_mix(h, B.succs.size());
        bool has_x = false;
        for (BlockId s : B.succs) {
            if (s == X) {
                has_x = true;
                h = hash_mix(h, 0xffffffffu);
            } else {
                h = hash_mix(h, sc.loc[s]);
            }
        }
        if (has_x)
            exit_pred_cnt++;
        h = hash_mix(h, bm.body_hash);
        if (bm.term_kind == 1) {
            h = hash_mix(h, bm.term_t0 == X ? 0xffffffffu : sc.loc[bm.term_t0]);
        } else if (bm.term_kind == 2) {
            h = hash_mix(h, bm.term_t0 == X ? 0xffffffffu : sc.loc[bm.term_t0]);
            h = hash_mix(h, bm.term_t1 == X ? 0xffffffffu : sc.loc[bm.term_t1]);
        }
    }
    h = hash_mix(h, exit_pred_cnt);

    uint64_t th = 0;
    if (compute_topo && N >= 4 && live_cnt >= min_param_insts) {
        th = hash_mix(0x123456789abcdef0ull, N);
        th = hash_mix(th, h_has_in ? 1u : 0u);
        th = hash_mix(th, exit_pred_cnt);
        for (uint32_t bi = 0; bi < N; bi++) {
            const IrBlock& B = m.blocks[sc.post[bi]];
            th = hash_mix(th, B.group_uniform ? 1u : 0u);
            th = hash_mix(th, B.succs.size());
            for (BlockId s : B.succs)
                th = hash_mix(th, s == X ? 0xffffffffu : sc.loc[s]);
        }
    }

    for (BlockId b : sc.post)
        sc.loc[b] = kNo;

    out.H = H;
    out.X = X;
    out.nblocks = N;
    out.live_insts = live_cnt;
    out.hash = h;
    out.topo_hash = th;
    out.has_loop_back = h_has_in;
    return true;
}

// Materialize full RegionCand (blocks, loc, exit_preds, body, body_pos) ONLY for candidates in buckets with >= 2
// entries that pass the profitability upper bound, re-running the deterministic DFS from (H, X).
RegionCand materialize_region_cand(const IrModule& m, const CandProto& proto, DiscoverScratch& sc) {
    if (++sc.cur_stamp == 0) {
        std::fill(sc.stamp.begin(), sc.stamp.end(), 0);
        sc.cur_stamp = 1;
    }
    const uint32_t st = sc.cur_stamp;
    sc.post.clear();
    sc.stack.clear();
    sc.stack.push_back({proto.H, 0});
    sc.stamp[proto.H] = st;
    while (!sc.stack.empty()) {
        auto [b, idx] = sc.stack.back();
        sc.stack.pop_back();
        const IrBlock& B = m.blocks[b];
        if (idx < B.succs.size()) {
            sc.stack.push_back({b, idx + 1});
            const BlockId s = B.succs[idx];
            if (s != proto.X && sc.stamp[s] != st) {
                sc.stamp[s] = st;
                sc.stack.push_back({s, 0});
            }
        } else {
            sc.post.push_back(b);
        }
    }
    std::reverse(sc.post.begin(), sc.post.end());

    RegionCand out;
    out.H = proto.H;
    out.X = proto.X;
    out.has_loop_back = proto.has_loop_back;
    out.live_insts = proto.live_insts;
    out.hash = proto.hash;
    out.blocks = sc.post;
    const uint32_t N = uint32_t(out.blocks.size());
    out.loc.reserve(N * 2);
    for (uint32_t i = 0; i < N; i++)
        out.loc[out.blocks[i]] = i;
    out.body.resize(N);
    out.body_pos.reserve(proto.live_insts * 2);
    for (uint32_t bi = 0; bi < N; bi++) {
        const BlockId b = out.blocks[bi];
        const IrBlock& B = m.blocks[b];
        for (BlockId s : B.succs) {
            if (s == proto.X) {
                out.exit_preds.push_back(b);
                break;
            }
        }
        auto& lb = out.body[bi];
        lb.reserve(B.body.size());
        for (ValueId id : B.body) {
            if (m.insts[id].flags & IF_Dead)
                continue;
            out.body_pos[id] = {bi, uint32_t(lb.size())};
            lb.push_back(id);
        }
    }
    return out;
}

bool mem_origin_eq(const IrModule& m, ValueId a, ValueId b) {
    const auto ia = m.mem_origins.find(a), ib = m.mem_origins.find(b);
    if (ia == m.mem_origins.end() && ib == m.mem_origins.end())
        return true;
    if (ia == m.mem_origins.end() || ib == m.mem_origins.end())
        return false;
    const MemOrigin &fa = ia->second, &fb = ib->second;
    return fa.kind == fb.kind && fa.arg_cls == fb.arg_cls && fa.arg_idx == fb.arg_idx && fa.const_off == fb.const_off;
}

void replace_block_in_term(IrModule& m, BlockId pred, BlockId old_t, BlockId new_t) {
    IrBlock& P = m.blocks[pred];
    for (BlockId& s : P.succs)
        if (s == old_t)
            s = new_t;
    if (!P.term)
        return;
    IrInst& tm = m.insts[P.term];
    if (tm.op == Op::Branch) {
        if (BlockId(tm.imm & 0xffffffffu) == old_t)
            tm.imm = uint64_t(new_t);
    } else if (tm.op == Op::CondBranch) {
        BlockId t0 = cbranch_taken(tm.imm), t1 = cbranch_fall(tm.imm);
        if (t0 == old_t)
            t0 = new_t;
        if (t1 == old_t)
            t1 = new_t;
        tm.imm = uint64_t(t0) | (uint64_t(t1) << 32);
    }
}

void apply_replacements_all(IrModule& m, const std::unordered_map<ValueId, ValueId>& rep) {
    if (rep.empty())
        return;
    auto fix = [&](ValueId v) {
        for (uint32_t guard = 0; guard < 32; guard++) {
            auto it = rep.find(v);
            if (it == rep.end() || it->second == v)
                break;
            v = it->second;
        }
        return v;
    };
    auto fix_inst = [&](ValueId id) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                ins.extra[k] = fix(ins.extra[k]);
            return;
        }
        for (ValueId& a : ins.args)
            a = fix(a);
        for (ValueId& a : ins.extra)
            a = fix(a);
    };
    for (BlockId b = 0; b < m.blocks.size(); b++) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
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
        for (auto& [r, v] : sr.regs)
            v = fix(v);
    }
}

// Compute outside-init value for loop-header Phi `phi_id` in block `H_j`, emitting a pre-call Phi in `C_j` if
// `P_out` has > 1 predecessor.
ValueId materialize_header_init(IrModule& m, BlockId C_j, const std::vector<BlockId>& P_out, ValueId phi_id) {
    const IrInst& pins = m.insts[phi_id];
    auto find_in = [&](BlockId pr) -> ValueId {
        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
            if (BlockId(pins.extra[k + 1]) == pr)
                return pins.extra[k];
        return 0;
    };
    if (P_out.size() == 1)
        return find_in(P_out[0]);
    ValueId first = find_in(P_out[0]);
    bool all_same = true;
    for (size_t i = 1; i < P_out.size(); i++)
        if (find_in(P_out[i]) != first)
            all_same = false;
    if (all_same)
        return first;
    IrInst np;
    np.op = Op::Phi;
    np.ty = pins.ty;
    np.scope = pins.scope;
    np.extra.reserve(P_out.size() * 2);
    for (BlockId pr : P_out) {
        np.extra.push_back(find_in(pr));
        np.extra.push_back(pr);
    }
    return m.add(C_j, std::move(np));
}

ValueId make_undef(IrModule& m, Ty ty) {
    IrInst u;
    u.op = Op::Undef;
    u.ty = ty;
    u.scope = Scope::Global;
    return m.add_entry(std::move(u));
}

} // namespace outline_detail

bool build_and_structure_outlined_cfg(const IrModule& m, const Cfg& orig_g, const std::vector<BlockId>& fn_blocks,
                                      const std::vector<std::vector<BlockId>>& fn_succs, Cfg& out_cfg,
                                      Structure& out_st) {
    return outline_detail::build_and_structure_outlined_cfg_impl(m, orig_g, fn_blocks, fn_succs, out_cfg, out_st);
}

} // namespace xlat::ir
