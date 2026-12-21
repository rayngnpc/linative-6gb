// ===================================================================================================================
// pass_reroll_match.cpp — Normalization, SESE discovery, block alignment, pairwise CFG alignment, and glue matching.
// ===================================================================================================================
#include "pass_reroll_internal.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <unordered_set>

namespace xlat::ir::reroll_detail {

namespace {

bool reaches_const32(const IrModule& m, ValueId v, int depth = 0) {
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

enum class EffectKind : uint8_t { Pure = 0, Read = 1, Sync = 2 };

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

// Unified iterative DFS collecting all blocks reachable from H before X in reverse-postorder.
// When `g` and `forbid_blk` are non-null, validates that every block is live, non-forbidden, and dominated by H.
bool collect_sese_rpo(const IrModule& m, const Cfg* g, const std::vector<uint8_t>* forbid_blk, BlockId H, BlockId X,
                      ExtractScratch& sc, std::vector<BlockId>& out_rpo) {
    out_rpo.clear();
    ++sc.cur_stamp;
    std::vector<BlockId> post;
    std::vector<std::pair<BlockId, uint32_t>> st;
    st.push_back({H, 0});
    sc.stamp[H] = sc.cur_stamp;

    while (!st.empty()) {
        auto [u, idx] = st.back();
        st.pop_back();
        const IrBlock& U = m.blocks[u];
        if (idx == 0 && g && forbid_blk) {
            if (U.dead || !U.term || (*forbid_blk)[u])
                return false;
            if (u != H && !g->dominates(H, u))
                return false;
        }
        BlockId s = kNo;
        const IrInst& tm = m.insts[U.term];
        if (tm.op == Op::Branch) {
            if (idx == 0)
                s = BlockId(tm.imm);
        } else if (tm.op == Op::CondBranch) {
            if (idx == 0)
                s = cbranch_taken(tm.imm);
            else if (idx == 1)
                s = cbranch_fall(tm.imm);
        }
        if (s != kNo) {
            st.push_back({u, idx + 1});
            if (s != X && sc.stamp[s] != sc.cur_stamp) {
                sc.stamp[s] = sc.cur_stamp;
                st.push_back({s, 0});
            }
        } else {
            post.push_back(u);
        }
    }
    if (post.empty())
        return false;
    std::reverse(post.begin(), post.end());
    out_rpo = std::move(post);
    return true;
}

} // namespace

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

bool is_pure_speculatable(const IrInst& ins) {
    if (ins.ty == Ty::Void || ins.ty == Ty::Tuple)
        return false;
    switch (ins.op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::Undef:
    case Op::Copy:
    case Op::Bitcast:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::MaskConst:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskAndN2:
    case Op::MaskNot:
    case Op::MaskSelect:
    case Op::MaskLaneBit:
    case Op::LaneSelect:
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::Select:
    case Op::IAdd:
    case Op::ISub:
    case Op::IMul:
    case Op::UMulHi:
    case Op::SMulHi:
    case Op::IMul24U:
    case Op::IMul24S:
    case Op::IMad24U:
    case Op::IMad24S:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::IXnor:
    case Op::INot:
    case Op::IAndN2:
    case Op::IOrN2:
    case Op::IShl:
    case Op::ILShr:
    case Op::IAShr:
    case Op::IShl64:
    case Op::ILShr64:
    case Op::IBitset0:
    case Op::IBitset1:
    case Op::IBfm:
    case Op::IBfeU:
    case Op::IBfeS:
    case Op::IBfi:
    case Op::IBfRev:
    case Op::IBcnt:
    case Op::IFF1:
    case Op::IFlbitU:
    case Op::IFlbitS:
    case Op::IAlignBit:
    case Op::IAlignByte:
    case Op::IPerm:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IMinS:
    case Op::IMaxS:
    case Op::IMin3U:
    case Op::IMax3U:
    case Op::IMed3U:
    case Op::IMed3S:
    case Op::IAbsS:
    case Op::IAdd3:
    case Op::ILshlAdd:
    case Op::IAddLshl:
    case Op::ILshlOr:
    case Op::IAndOr:
    case Op::IOr3:
    case Op::IXad:
    case Op::IAddU16:
    case Op::ILShr16:
    case Op::PkLShl16:
    case Op::PkLShr16:
    case Op::ICmp:
    case Op::ICmp64:
    case Op::ICmp16:
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul:
    case Op::FMulLegacy:
    case Op::FFma:
    case Op::FMad:
    case Op::FMadLegacy:
    case Op::FMin:
    case Op::FMax:
    case Op::FMin3:
    case Op::FMax3:
    case Op::FMed3:
    case Op::FClampOrd:
    case Op::FOutMod:
    case Op::FClamp01:
    case Op::FAbs:
    case Op::FNeg:
    case Op::FCeil:
    case Op::FFloor:
    case Op::FTrunc:
    case Op::FRndNE:
    case Op::FFract:
    case Op::FRcp:
    case Op::FRcpIflag:
    case Op::FRsq:
    case Op::FSqrt:
    case Op::FSin:
    case Op::FCos:
    case Op::FExp2:
    case Op::FLog2:
    case Op::FCubeId:
    case Op::FCubeMa:
    case Op::FCubeSc:
    case Op::FCubeTc:
    case Op::FAdd64:
    case Op::FCmp:
    case Op::FClass:
    case Op::FFmaMixF32:
    case Op::FFmaMixLoF16:
    case Op::FFmaMixHiF16:
    case Op::PackF16:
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
    case Op::F16Cmp:
    case Op::PkF16Add:
    case Op::PkF16Mul:
    case Op::PkF16Fma:
    case Op::PkF16Min:
    case Op::PkF16Max:
    case Op::CvtF32I32:
    case Op::CvtF32U32:
    case Op::CvtU32F32:
    case Op::CvtI32F32:
    case Op::CvtF32F16:
    case Op::CvtF16F32:
    case Op::CvtF32F64:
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
        return true;
    default:
        return false;
    }
}

bool operand_must_lock_const(const IrModule& m, const IrInst& ins, uint32_t slot_idx, ValueId a0, ValueId a1) {
    switch (ins.op) {
    case Op::ImgSample: {
        const uint32_t naddr = img_meta_naddr(ins.imm);
        const uint32_t nrsrc = img_meta_nrsrc(ins.imm);
        if (slot_idx >= 4u) {
            const uint32_t ek = slot_idx - 4u;
            if (ek >= naddr + nrsrc) {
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
            if ((m.is_const32(a0, c0) && c0 == 0) || (m.is_const32(a1, c1) && c1 == 0))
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
            if ((m.is_const32(a0, c0) && ((c0 >> 23) & 1u)) || (m.is_const32(a1, c1) && ((c1 >> 23) & 1u)))
                return true;
        }
        break;
    case Op::ReadLane:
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

bool mem_origin_eq(const IrModule& m, ValueId a, ValueId b) {
    const auto ia = m.mem_origins.find(a), ib = m.mem_origins.find(b);
    const bool ha = ia != m.mem_origins.end(), hb = ib != m.mem_origins.end();
    if (ha != hb)
        return false;
    if (!ha)
        return true;
    const MemOrigin &ma = ia->second, &mb = ib->second;
    return ma.kind == mb.kind && ma.arg_cls == mb.arg_cls && ma.arg_idx == mb.arg_idx && ma.const_off == mb.const_off;
}

ValueId make_undef(IrModule& m, Ty ty) {
    IrInst ins;
    ins.op = Op::Undef;
    ins.ty = ty;
    ins.scope = Scope::Global;
    return m.add_entry(ins);
}

ValueId make_select(IrModule& m, BlockId blk, ValueId cond, ValueId t_val, ValueId f_val) {
    if (t_val == f_val)
        return t_val;
    const Ty ty = m.insts[t_val].ty;
    const Scope sc = std::min({m.insts[cond].scope, m.insts[t_val].scope, m.insts[f_val].scope});
    IrInst ins;
    ins.op = (ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
    ins.ty = ty;
    ins.args[0] = cond;
    ins.args[1] = t_val;
    ins.args[2] = f_val;
    ins.scope = sc;
    return m.add(blk, std::move(ins));
}

// Deterministic intra-block SSA DAG canonicalization preserving def-use, Tuple->Extract adjacency, and memory order.
void canonicalize_blocks(IrModule& m) {
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead || B.body.size() < 2)
            continue;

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
                if (opnd_rank(ins.args[1]) < opnd_rank(ins.args[0]))
                    std::swap(ins.args[0], ins.args[1]);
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

        // Keep Tuple producers immediately followed by their Extracts.
        std::vector<std::vector<uint32_t>> tuple_exts(n);
        std::vector<uint8_t> is_tuple_ext(n, 0);
        for (uint32_t i = 0; i < n; i++) {
            const IrInst& ins = m.insts[live[i]];
            if (ins.op == Op::Extract) {
                if (auto it = pos.find(ins.args[0]); it != pos.end() && m.insts[live[it->second]].ty == Ty::Tuple) {
                    tuple_exts[it->second].push_back(i);
                    is_tuple_ext[i] = 1;
                }
            }
        }
        for (uint32_t i = 0; i < n; i++) {
            if (!tuple_exts[i].empty()) {
                std::sort(tuple_exts[i].begin(), tuple_exts[i].end(),
                          [&](uint32_t a, uint32_t b) { return m.insts[live[a]].sub < m.insts[live[b]].sub; });
            }
        }

        std::vector<uint64_t> bwd_key(n, 0);
        for (uint32_t i = n; i-- > 0;) {
            auto& ut = use_tags[i];
            std::sort(ut.begin(), ut.end());
            uint64_t h = fwd_key[i];
            for (uint64_t t : ut)
                h = hash_mix(h, t);
            bwd_key[i] = h;
        }

        using Key = std::pair<uint64_t, uint32_t>;
        std::priority_queue<Key, std::vector<Key>, std::greater<Key>> pq;
        for (uint32_t i = 0; i < n; i++)
            if (indeg[i] == 0 && !is_tuple_ext[i])
                pq.push({bwd_key[i], i});

        std::vector<ValueId> out;
        out.reserve(n);
        std::vector<uint8_t> emitted(n, 0);
        auto emit_node = [&](uint32_t u) {
            if (emitted[u])
                return;
            emitted[u] = 1;
            out.push_back(live[u]);
            for (uint32_t v : adj[u])
                if (--indeg[v] == 0 && !is_tuple_ext[v])
                    pq.push({bwd_key[v], v});
        };
        while (!pq.empty()) {
            const uint32_t u = pq.top().second;
            pq.pop();
            emit_node(u);
            for (uint32_t e : tuple_exts[u])
                emit_node(e);
        }
        if (out.size() == n)
            B.body = std::move(out);
    }
}

std::vector<uint32_t> compute_ipdom(const IrModule& m) {
    const uint32_t nb = uint32_t(m.blocks.size());
    const uint32_t exit_node = nb;
    const uint32_t N = nb + 1;

    std::vector<std::vector<uint32_t>> rsucc(N), rpred(N);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        if (B.succs.empty()) {
            rsucc[exit_node].push_back(b);
            rpred[b].push_back(exit_node);
        } else {
            for (BlockId s : B.succs) {
                rsucc[s].push_back(b);
                rpred[b].push_back(s);
            }
        }
    }

    std::vector<uint32_t> rpo;
    std::vector<uint8_t> vis(N, 0);
    std::vector<std::pair<uint32_t, uint32_t>> st;
    st.push_back({exit_node, 0});
    vis[exit_node] = 1;
    while (!st.empty()) {
        auto [u, idx] = st.back();
        st.pop_back();
        if (idx < rsucc[u].size()) {
            st.push_back({u, idx + 1});
            const uint32_t v = rsucc[u][idx];
            if (!vis[v]) {
                vis[v] = 1;
                st.push_back({v, 0});
            }
        } else {
            rpo.push_back(u);
        }
    }
    std::reverse(rpo.begin(), rpo.end());
    std::vector<uint32_t> rpo_num(N, kNo);
    for (uint32_t i = 0; i < rpo.size(); i++)
        rpo_num[rpo[i]] = i;

    std::vector<uint32_t> idom(N, kNo);
    idom[exit_node] = exit_node;
    auto intersect = [&](uint32_t a, uint32_t b) {
        while (a != b) {
            while (rpo_num[a] > rpo_num[b])
                a = idom[a];
            while (rpo_num[b] > rpo_num[a])
                b = idom[b];
        }
        return a;
    };
    for (bool chg = true; chg;) {
        chg = false;
        for (size_t i = 1; i < rpo.size(); i++) {
            const uint32_t u = rpo[i];
            uint32_t nid = kNo;
            for (uint32_t p : rpred[u]) {
                if (idom[p] == kNo)
                    continue;
                nid = (nid == kNo) ? p : intersect(p, nid);
            }
            if (nid != kNo && nid != idom[u]) {
                idom[u] = nid;
                chg = true;
            }
        }
    }
    std::vector<uint32_t> out(nb, kNo);
    for (uint32_t b = 0; b < nb; b++)
        if (idom[b] < nb)
            out[b] = idom[b];
    return out;
}

// Collapse trivial empty forwarding blocks (no phis, no live body instructions, Branch -> S) when safe.
bool collapse_empty_trampolines(IrModule& m, Cfg& g) {
    bool any = false;
    std::unordered_set<BlockId> ret_blks;
    for (const auto& sr : m.shell_returns)
        ret_blks.insert(sr.block);

    for (;;) {
        bool round = false;
        for (BlockId b : m.rpo) {
            if (b == 0 || ret_blks.count(b))
                continue;
            IrBlock& B = m.blocks[b];
            if (B.dead || !B.phis.empty() || !B.term || B.preds.empty())
                continue;
            const IrInst& tm = m.insts[B.term];
            if (tm.op != Op::Branch)
                continue;
            const BlockId S = BlockId(tm.imm);
            if (S == b || S >= m.blocks.size() || m.blocks[S].dead)
                continue;
            bool has_live_body = false;
            for (ValueId id : B.body)
                if (!(m.insts[id].flags & IF_Dead)) {
                    has_live_body = true;
                    break;
                }
            if (has_live_body)
                continue;
            if (!m.blocks[S].phis.empty() && B.preds.size() != 1)
                continue;
            bool conflict = false;
            for (BlockId p : B.preds) {
                if (p == b) {
                    conflict = true;
                    break;
                }
                for (BlockId ps : m.blocks[p].succs) {
                    if (ps == S) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict)
                    break;
            }
            if (conflict)
                continue;

            for (BlockId p : B.preds) {
                IrBlock& P = m.blocks[p];
                IrInst& ptm = m.insts[P.term];
                if (ptm.op == Op::Branch) {
                    if (BlockId(ptm.imm) == b)
                        ptm.imm = S;
                } else if (ptm.op == Op::CondBranch) {
                    BlockId t = cbranch_taken(ptm.imm), f = cbranch_fall(ptm.imm);
                    if (t == b)
                        t = S;
                    if (f == b)
                        f = S;
                    ptm.imm = pack_cbr(t, f);
                }
                for (BlockId& ps : P.succs)
                    if (ps == b)
                        ps = S;
            }
            if (!m.blocks[S].phis.empty()) {
                const BlockId new_pr = B.preds[0];
                for (ValueId pid : m.blocks[S].phis) {
                    IrInst& pins = m.insts[pid];
                    if (pins.flags & IF_Dead)
                        continue;
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                        if (pins.extra[k + 1] == b)
                            pins.extra[k + 1] = new_pr;
                }
            }
            B.dead = true;
            m.insts[B.term].flags |= IF_Dead;
            B.succs.clear();
            B.preds.clear();
            round = true;
            any = true;
            break;
        }
        if (!round)
            break;
        refresh_ir_cfg(m, g);
    }
    return any;
}

bool discover_sese_proto(const IrModule& m, const Cfg& g, const std::vector<uint8_t>& forbid_blk, BlockId H, BlockId X,
                         ExtractScratch& sc, SeseProto& out, bool allow_small) {
    if (H == X || H == 0 || m.blocks[H].dead || m.blocks[X].dead || forbid_blk[H])
        return false;
    std::vector<BlockId> rpo;
    if (!collect_sese_rpo(m, &g, &forbid_blk, H, X, sc, rpo))
        return false;
    for (uint32_t i = 0; i < rpo.size(); i++)
        sc.loc[rpo[i]] = i;

    uint32_t live = 0;
    uint64_t th = hash_mix(0x9e3779b97f4a7c15ull, rpo.size());
    for (uint32_t i = 0; i < rpo.size(); i++) {
        const BlockId b = rpo[i];
        const IrBlock& B = m.blocks[b];
        for (BlockId p : B.preds) {
            if (b != H && sc.stamp[p] != sc.cur_stamp)
                return false;
            // Reject regions whose entry block H itself has an internal back-edge.
            if (b == H && sc.stamp[p] == sc.cur_stamp)
                return false;
        }
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                live++;
        live++;
        const IrInst& tm = m.insts[B.term];
        th = hash_mix(th, uint64_t(tm.op));
        if (tm.op == Op::Branch) {
            const BlockId s = BlockId(tm.imm);
            th = hash_mix(th, (s == X) ? 0xfffffffeu : sc.loc[s]);
        } else if (tm.op == Op::CondBranch) {
            const BlockId s0 = cbranch_taken(tm.imm), s1 = cbranch_fall(tm.imm);
            th = hash_mix(th, (s0 == X) ? 0xfffffffeu : sc.loc[s0]);
            th = hash_mix(th, (s1 == X) ? 0xfffffffeu : sc.loc[s1]);
        }
    }
    if (!allow_small && live < kMinRegionInsts)
        return false;
    out.H = H;
    out.X = X;
    out.nblocks = uint32_t(rpo.size());
    out.live_insts = live;
    out.topo_hash = th;
    return true;
}

SeseCand materialize_sese(const IrModule& m, const SeseProto& proto, ExtractScratch& sc) {
    SeseCand c;
    c.H = proto.H;
    c.X = proto.X;
    c.live_insts = proto.live_insts;
    c.topo_hash = proto.topo_hash;

    collect_sese_rpo(m, nullptr, nullptr, proto.H, proto.X, sc, c.blocks);
    const uint32_t N = uint32_t(c.blocks.size());
    c.loc.reserve(N * 2);
    c.body.resize(N);
    for (uint32_t bi = 0; bi < N; bi++) {
        const BlockId b = c.blocks[bi];
        c.loc[b] = bi;
        bool is_ex = false;
        for (BlockId s : m.blocks[b].succs)
            if (s == proto.X)
                is_ex = true;
        if (is_ex)
            c.exit_preds.push_back(b);
        auto& dst = c.body[bi];
        dst.reserve(m.blocks[b].body.size());
        for (ValueId id : m.blocks[b].body) {
            if (!(m.insts[id].flags & IF_Dead)) {
                c.body_pos[id] = {bi, uint32_t(dst.size())};
                dst.push_back(id);
            }
        }
    }
    return c;
}

bool regions_same_topology(const IrModule& m, const SeseCand& A, const SeseCand& B) {
    if (A.blocks.size() != B.blocks.size() || A.exit_preds.size() != B.exit_preds.size())
        return false;
    const uint32_t N = uint32_t(A.blocks.size());
    for (uint32_t bi = 0; bi < N; bi++) {
        const IrInst &ta = m.insts[m.blocks[A.blocks[bi]].term], &tb = m.insts[m.blocks[B.blocks[bi]].term];
        if (ta.op != tb.op || (ta.op != Op::CondBranch && ta.sub != tb.sub) ||
            (ta.flags & ~IF_Dead) != (tb.flags & ~IF_Dead))
            return false;
        if (ta.op == Op::Branch) {
            const BlockId sa = BlockId(ta.imm), sb = BlockId(tb.imm);
            const uint32_t ia = (sa == A.X) ? kNo : A.loc.at(sa);
            const uint32_t ib = (sb == B.X) ? kNo : B.loc.at(sb);
            if (ia != ib)
                return false;
        } else if (ta.op == Op::CondBranch) {
            const BlockId t0a = cbranch_taken(ta.imm), t0b = cbranch_taken(tb.imm);
            const BlockId t1a = cbranch_fall(ta.imm), t1b = cbranch_fall(tb.imm);
            const uint32_t i0a = (t0a == A.X) ? kNo : A.loc.at(t0a);
            const uint32_t i0b = (t0b == B.X) ? kNo : B.loc.at(t0b);
            const uint32_t i1a = (t1a == A.X) ? kNo : A.loc.at(t1a);
            const uint32_t i1b = (t1b == B.X) ? kNo : B.loc.at(t1b);
            if (i0a != i0b || i1a != i1b)
                return false;
        }
    }
    return true;
}

bool inst_header_eq(const IrModule& m, ValueId i0, ValueId i1) {
    const IrInst &x0 = m.insts[i0], &x1 = m.insts[i1];
    return x0.op == x1.op && x0.ty == x1.ty && x0.sub == x1.sub && x0.fp_mode == x1.fp_mode &&
           x0.nresults == x1.nresults && (x0.flags & ~IF_Dead) == (x1.flags & ~IF_Dead) && x0.imm == x1.imm &&
           x0.extra.size() == x1.extra.size() && mem_origin_eq(m, i0, i1);
}

bool inst_segment_compat(const IrModule& m, const SeseCand& A, const SeseCand& B, uint32_t bi_a, uint32_t bi_b,
                         uint32_t k0, uint32_t k1, uint32_t base0, uint32_t base1, bool allow_commute,
                         const std::vector<uint32_t>* match_id_a, const std::vector<uint32_t>* match_id_b) {
    const ValueId i0 = A.body[bi_a][k0], i1 = B.body[bi_b][k1];
    if (!inst_header_eq(m, i0, i1))
        return false;
    const IrInst &x0 = m.insts[i0], &x1 = m.insts[i1];
    auto check_op = [&](uint32_t slot, ValueId a0, ValueId a1) -> bool {
        if ((a0 == 0) != (a1 == 0))
            return false;
        if (!a0)
            return true;
        const Ty ty0 = m.insts[a0].ty;
        if (ty0 != m.insts[a1].ty || ty0 == Ty::Void)
            return false;
        if (ty0 == Ty::Tuple) {
            const auto p0 = A.body_pos.find(a0), p1 = B.body_pos.find(a1);
            if (p0 == A.body_pos.end() || p1 == B.body_pos.end() || p0->second.first != bi_a ||
                p1->second.first != bi_b)
                return false;
            const uint32_t d0 = p0->second.second, d1 = p1->second.second;
            if (d0 >= base0 && d1 >= base1)
                return (d0 - base0) == (d1 - base1);
            if (match_id_a && match_id_b)
                return (*match_id_a)[d0] != 0 && (*match_id_a)[d0] == (*match_id_b)[d1];
            return false;
        }
        if (operand_must_lock_const(m, x0, slot, a0, a1))
            return a0 == a1 && is_module_const(m, a0);
        return true;
    };
    uint32_t start_s = 0;
    if (allow_commute && is_commutative_binop(x0) && x0.args[0] && x0.args[1]) {
        if ((check_op(0, x0.args[0], x1.args[0]) && check_op(1, x0.args[1], x1.args[1])) ||
            (check_op(0, x0.args[0], x1.args[1]) && check_op(1, x0.args[1], x1.args[0])))
            start_s = 2;
        else
            return false;
    }
    for (uint32_t s = start_s; s < 4; s++)
        if (!check_op(s, x0.args[s], x1.args[s]))
            return false;
    for (uint32_t s = 0; s < x0.extra.size(); s++)
        if (!check_op(4u + s, x0.extra[s], x1.extra[s]))
            return false;
    return true;
}

bool block_bodies_exact_match(const IrModule& m, const SeseCand& A, const SeseCand& B, uint32_t bi_a, uint32_t bi_b) {
    const auto &la = A.body[bi_a], &lb = B.body[bi_b];
    if (la.size() != lb.size())
        return false;
    for (uint32_t k = 0; k < la.size(); k++) {
        // Exact block match requires same-block operands to sit at the same intra-block index.
        if (!inst_segment_compat(m, A, B, bi_a, bi_b, k, k, 0, 0, /*allow_commute=*/true))
            return false;
        const IrInst &xa = m.insts[la[k]], &xb = m.insts[lb[k]];
        auto check_local_pos = [&](ValueId a0, ValueId a1) -> bool {
            if (!a0)
                return true;
            const auto pa = A.body_pos.find(a0), pb = B.body_pos.find(a1);
            const bool same_a = (pa != A.body_pos.end() && pa->second.first == bi_a);
            const bool same_b = (pb != B.body_pos.end() && pb->second.first == bi_b);
            if (same_a != same_b)
                return false;
            return !same_a || pa->second.second == pb->second.second;
        };
        uint32_t start_s = 0;
        if (is_commutative_binop(xa) && xa.args[0] && xa.args[1]) {
            if ((check_local_pos(xa.args[0], xb.args[0]) && check_local_pos(xa.args[1], xb.args[1])) ||
                (check_local_pos(xa.args[0], xb.args[1]) && check_local_pos(xa.args[1], xb.args[0])))
                start_s = 2;
            else
                return false;
        }
        for (uint32_t s = start_s; s < 4; s++)
            if (!check_local_pos(xa.args[s], xb.args[s]))
                return false;
        for (size_t s = 0; s < xa.extra.size(); s++)
            if (!check_local_pos(xa.extra[s], xb.extra[s]))
                return false;
    }
    const IrInst &xta = m.insts[m.blocks[A.blocks[bi_a]].term], &xtb = m.insts[m.blocks[B.blocks[bi_b]].term];
    if (xta.op != xtb.op || (xta.op != Op::CondBranch && xta.sub != xtb.sub) ||
        (xta.flags & ~IF_Dead) != (xtb.flags & ~IF_Dead))
        return false;
    if (xta.op == Op::CondBranch) {
        const ValueId a0 = xta.args[0], a1 = xtb.args[0];
        if (!a0 || !a1 || m.insts[a0].ty != Ty::B1 || m.insts[a1].ty != Ty::B1)
            return false;
        const auto pa = A.body_pos.find(a0), pb = B.body_pos.find(a1);
        const bool same_a = (pa != A.body_pos.end() && pa->second.first == bi_a);
        const bool same_b = (pb != B.body_pos.end() && pb->second.first == bi_b);
        if (same_a != same_b)
            return false;
        if (same_a && pa->second.second != pb->second.second)
            return false;
    }
    return true;
}

// Multi-segment block alignment: finds shared runs separated by bounded variant islands while never splitting a
// Tuple producer from its Extract consumers.
std::vector<BlockSeg> align_block_segments(const IrModule& m, const std::vector<SeseCand>& insts,
                                           const std::vector<uint32_t>& bis) {
    const uint32_t K = uint32_t(insts.size());
    std::vector<uint32_t> sz(K);
    for (uint32_t j = 0; j < K; j++)
        sz[j] = uint32_t(insts[j].body[bis[j]].size());

    std::vector<std::vector<uint8_t>> safe_split(K);
    for (uint32_t j = 0; j < K; j++) {
        const auto& b = insts[j].body[bis[j]];
        const uint32_t n = sz[j];
        std::vector<uint32_t> max_use(n, 0);
        for (uint32_t u = 0; u < n; u++) {
            const IrInst& ins = m.insts[b[u]];
            auto rec = [&](ValueId a) {
                if (!a || m.insts[a].ty != Ty::Tuple)
                    return;
                auto it = insts[j].body_pos.find(a);
                if (it != insts[j].body_pos.end() && it->second.first == bis[j])
                    max_use[it->second.second] = std::max(max_use[it->second.second], u);
            };
            for (ValueId a : ins.args)
                rec(a);
            for (ValueId a : ins.extra)
                rec(a);
        }
        safe_split[j].assign(n + 1, 0);
        safe_split[j][0] = 1;
        uint32_t open_until = 0;
        for (uint32_t k = 0; k < n; k++) {
            if (m.insts[b[k]].ty == Ty::Tuple)
                open_until = std::max(open_until, max_use[k]);
            if (k >= open_until)
                safe_split[j][k + 1] = 1;
        }
    }

    std::vector<std::vector<uint32_t>> match_id(K);
    for (uint32_t j = 0; j < K; j++)
        match_id[j].assign(sz[j], 0);
    uint32_t next_mid = 1;

    auto compat = [&](uint32_t j0, uint32_t k0, uint32_t j1, uint32_t k1, uint32_t base0, uint32_t base1) -> bool {
        return inst_segment_compat(m, insts[j0], insts[j1], bis[j0], bis[j1], k0, k1, base0, base1,
                                   /*allow_commute=*/true, &match_id[j0], &match_id[j1]);
    };

    std::vector<BlockSeg> segs;
    std::vector<uint32_t> cur(K, 0);
    uint32_t n_variants = 0;
    constexpr uint32_t kMaxVariants = 6u;
    constexpr uint32_t kWindow = 28u;
    constexpr uint32_t kMinResyncRun = 5u;

    while (true) {
        uint32_t max_len = UINT32_MAX;
        for (uint32_t j = 0; j < K; j++)
            max_len = std::min(max_len, sz[j] - cur[j]);
        uint32_t run = 0;
        while (run < max_len) {
            bool ok = true;
            for (uint32_t j = 1; j < K; j++) {
                if (!compat(0, cur[0] + run, j, cur[j] + run, cur[0], cur[j])) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;
            run++;
        }
        uint32_t safe_run = 0;
        for (uint32_t l = 1; l <= run; l++) {
            bool all_safe = true;
            for (uint32_t j = 0; j < K; j++)
                if (!safe_split[j][cur[j] + l]) {
                    all_safe = false;
                    break;
                }
            if (all_safe)
                safe_run = l;
        }
        if (safe_run > 0) {
            BlockSeg s;
            s.is_shared = true;
            s.start = cur;
            s.end.resize(K);
            for (uint32_t off = 0; off < safe_run; off++) {
                const uint32_t id = next_mid++;
                for (uint32_t j = 0; j < K; j++)
                    match_id[j][cur[j] + off] = id;
            }
            for (uint32_t j = 0; j < K; j++) {
                cur[j] += safe_run;
                s.end[j] = cur[j];
            }
            segs.push_back(std::move(s));
        }

        bool all_done = true;
        for (uint32_t j = 0; j < K; j++)
            if (cur[j] < sz[j])
                all_done = false;
        if (all_done)
            break;

        bool found_sync = false;
        std::vector<uint32_t> best_d(K, 0);
        uint32_t best_cost = UINT32_MAX;

        if (n_variants < kMaxVariants) {
            const uint32_t max_d0 = std::min(kWindow, sz[0] - cur[0]);
            std::vector<uint32_t> cand_d(K, 0);
            for (uint32_t d0 = 0; d0 <= max_d0; d0++) {
                if (d0 >= best_cost)
                    break;
                if (!safe_split[0][cur[0] + d0])
                    continue;
                const uint32_t rem0 = sz[0] - (cur[0] + d0);
                if (rem0 < 2)
                    continue;
                const uint32_t need_run = std::min(kMinResyncRun, rem0);
                cand_d[0] = d0;
                uint32_t cost = d0;
                bool ok_all = true;
                for (uint32_t j = 1; j < K; j++) {
                    const uint32_t max_dj = std::min(kWindow, sz[j] - cur[j]);
                    uint32_t found_dj = kNo;
                    for (uint32_t dj = 0; dj <= max_dj; dj++) {
                        if (d0 == 0 && dj == 0 && j == 1 && K == 2)
                            continue;
                        if (cost + dj >= best_cost)
                            break;
                        if (!safe_split[j][cur[j] + dj] || sz[j] - (cur[j] + dj) < need_run)
                            continue;
                        bool run_ok = true;
                        for (uint32_t r = 0; r < need_run; r++) {
                            if (!compat(0, cur[0] + d0 + r, j, cur[j] + dj + r, cur[0] + d0, cur[j] + dj)) {
                                run_ok = false;
                                break;
                            }
                        }
                        if (run_ok) {
                            found_dj = dj;
                            break;
                        }
                    }
                    if (found_dj == kNo) {
                        ok_all = false;
                        break;
                    }
                    cand_d[j] = found_dj;
                    cost += found_dj;
                }
                if (ok_all && cost > 0 && cost < best_cost) {
                    bool end_ok = true;
                    for (uint32_t j = 0; j < K; j++) {
                        bool any_after = false;
                        for (uint32_t l = 1; l <= need_run; l++)
                            if (safe_split[j][cur[j] + cand_d[j] + l])
                                any_after = true;
                        if (!any_after)
                            end_ok = false;
                    }
                    if (end_ok) {
                        best_cost = cost;
                        best_d = cand_d;
                        found_sync = true;
                    }
                }
            }
        }

        if (found_sync) {
            BlockSeg v;
            v.is_shared = false;
            v.start = cur;
            v.end.resize(K);
            for (uint32_t j = 0; j < K; j++) {
                cur[j] += best_d[j];
                v.end[j] = cur[j];
            }
            segs.push_back(std::move(v));
            n_variants++;
            continue;
        }

        // No window resync: take the longest Tuple-safe matching suffix and emit a final variant + shared pair.
        uint32_t max_suf = UINT32_MAX;
        for (uint32_t j = 0; j < K; j++)
            max_suf = std::min(max_suf, sz[j] - cur[j]);
        uint32_t suf = 0;
        for (uint32_t off = 1; off <= max_suf; off++) {
            bool ok = true;
            for (uint32_t j = 1; j < K; j++) {
                if (!compat(0, sz[0] - off, j, sz[j] - off, sz[0] - max_suf, sz[j] - max_suf)) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;
            suf = off;
        }
        uint32_t safe_suf = 0;
        for (uint32_t off = suf; off >= 1; off--) {
            bool all_safe = true;
            for (uint32_t j = 0; j < K; j++)
                if (!safe_split[j][sz[j] - off]) {
                    all_safe = false;
                    break;
                }
            if (!all_safe)
                continue;
            bool tuple_ok = true;
            for (uint32_t r = 0; r < off && tuple_ok; r++) {
                for (uint32_t j = 1; j < K && tuple_ok; j++) {
                    if (!compat(0, sz[0] - off + r, j, sz[j] - off + r, sz[0] - off, sz[j] - off))
                        tuple_ok = false;
                }
            }
            if (tuple_ok) {
                safe_suf = off;
                break;
            }
        }
        bool any_var = false;
        for (uint32_t j = 0; j < K; j++)
            if (cur[j] < sz[j] - safe_suf)
                any_var = true;
        if (any_var) {
            BlockSeg v;
            v.is_shared = false;
            v.start = cur;
            v.end.resize(K);
            for (uint32_t j = 0; j < K; j++)
                v.end[j] = sz[j] - safe_suf;
            segs.push_back(std::move(v));
        }
        if (safe_suf > 0) {
            BlockSeg s;
            s.is_shared = true;
            s.start.resize(K);
            s.end.resize(K);
            for (uint32_t j = 0; j < K; j++) {
                s.start[j] = sz[j] - safe_suf;
                s.end[j] = sz[j];
            }
            segs.push_back(std::move(s));
        }
        break;
    }
    return segs;
}

// Pairwise CFG alignment between two SESE regions A and B, allowing CondBranch polarity inversion, small 1-exit

} // namespace xlat::ir::reroll_detail
