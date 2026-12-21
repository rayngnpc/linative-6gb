// Sub-CFG lowering for pass_regions: macro-DAG construction, SkipPiece, SeedLoop, and single-block lowering
// (owner: ir-lds).
#include "pass_regions_internal.h"

#include <algorithm>
#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::regions_detail {

namespace {

struct NatLoop {
    BlockId header = 0;
    std::unordered_set<BlockId> blocks;
    std::vector<BlockId> back_preds;
    std::vector<BlockId> exits; // distinct blocks outside `blocks` targeted by edges from `blocks`
    bool has_seed = false;
};

enum class NodeKind : uint8_t { LinBlock, SeedBlock, SkipPiece, SeedLoop };

struct MacroNode {
    NodeKind kind = NodeKind::LinBlock;
    BlockId entry = 0;
    std::unordered_set<BlockId> blocks;
    BlockId skip_exit_target = kNo; // for SkipPiece: the unique successor outside `blocks`
    NatLoop* loop = nullptr;        // for SeedLoop
};

struct OrigTerm {
    Op op = Op::Invalid;
    ValueId cond = 0;
    BlockId t = kNo, f = kNo;
    uint32_t pc = 0;
};

struct MacroDag {
    std::unordered_map<BlockId, NatLoop> loops_by_hdr;
    std::vector<MacroNode> nodes;
    std::vector<size_t> topo;
    std::vector<size_t> equiv_act_node;
    std::unordered_map<BlockId, OrigTerm> orig_terms;
};

// 1. Build the macro-DAG for `scope_blks`: collapse seeded top-level loops and maximal seed-free SESE SkipPieces,
//    topologically sort, compute macro-DAG dom/pdom active-predicate equivalence, and snapshot original terminators.
bool build_macro_dag(const IrModule& m, const Cfg& g, BlockId entry, BlockId exit_target,
                     const std::unordered_set<BlockId>& scope_blks, const std::unordered_set<BlockId>& body_seed_blks,
                     const std::unordered_set<BlockId>& ctrl_seed_blks,
                     const std::unordered_set<BlockId>* enclosing_loop_blks, RegionStats& st, MacroDag& dag) {
    auto is_any_seed_blk = [&](BlockId b) { return body_seed_blks.count(b) || ctrl_seed_blks.count(b); };

    // 1a. Identify immediate natural loops strictly inside `scope_blks`.
    std::vector<BlockId> headers;
    for (uint64_t e : g.back) {
        const BlockId u = BlockId(e >> 32), h = BlockId(e);
        if (!scope_blks.count(u) || !scope_blks.count(h))
            continue;
        if (enclosing_loop_blks && h == entry)
            continue; // back-edge of the enclosing loop itself (handled as edge to exit_target!)
        auto& nl = dag.loops_by_hdr[h];
        if (nl.blocks.empty()) {
            nl.header = h;
            nl.blocks.insert(h);
            headers.push_back(h);
        }
        nl.back_preds.push_back(u);
        std::vector<BlockId> wl{u};
        while (!wl.empty()) {
            const BlockId x = wl.back();
            wl.pop_back();
            if (!nl.blocks.insert(x).second)
                continue;
            for (BlockId p : m.blocks[x].preds)
                if (scope_blks.count(p) && !nl.blocks.count(p))
                    wl.push_back(p);
        }
    }
    std::vector<BlockId> top_hdrs;
    for (BlockId h : headers) {
        bool nested = false;
        for (BlockId oh : headers) {
            if (oh != h && dag.loops_by_hdr[oh].blocks.count(h)) {
                nested = true;
                break;
            }
        }
        if (!nested) {
            NatLoop& nl = dag.loops_by_hdr[h];
            for (BlockId b : nl.blocks) {
                if (is_any_seed_blk(b))
                    nl.has_seed = true;
                for (BlockId s : m.blocks[b].succs) {
                    if (!nl.blocks.count(s) && std::find(nl.exits.begin(), nl.exits.end(), s) == nl.exits.end())
                        nl.exits.push_back(s);
                }
            }
            top_hdrs.push_back(h);
        }
    }

    // 1b. Register all seeded top-level loops first.
    std::unordered_map<BlockId, size_t> blk_to_node;
    for (BlockId h : top_hdrs) {
        NatLoop& nl = dag.loops_by_hdr[h];
        if (!nl.has_seed)
            continue;
        const size_t ni = dag.nodes.size();
        MacroNode mn;
        mn.kind = NodeKind::SeedLoop;
        mn.entry = h;
        mn.blocks = nl.blocks;
        mn.loop = &nl;
        for (BlockId b : nl.blocks)
            blk_to_node[b] = ni;
        dag.nodes.push_back(std::move(mn));
    }

    // 1c. Find maximal seed-free SESE Skip pieces (S-7) via shared `compute_ipdom_subset`.
    const uint32_t nb_now = uint32_t(m.blocks.size());
    auto in_seeded_loop = [&](BlockId b) {
        auto it = blk_to_node.find(b);
        return it != blk_to_node.end() && dag.nodes[it->second].kind == NodeKind::SeedLoop;
    };
    auto is_local_succ = [&](BlockId, BlockId s) -> bool {
        if (!scope_blks.count(s))
            return false;
        if (enclosing_loop_blks && s == entry)
            return false; // back-edge to enclosing loop header = exit to Latch!
        return true;
    };

    std::vector<BlockId> rpo_scope;
    for (BlockId b : m.rpo)
        if (scope_blks.count(b))
            rpo_scope.push_back(b);

    const std::vector<uint32_t> local_ipdom = compute_ipdom_subset(m, rpo_scope, is_local_succ);

    for (BlockId e : rpo_scope) {
        if (blk_to_node.count(e) || is_any_seed_blk(e) || in_seeded_loop(e))
            continue;
        BlockId best_x = kNo;
        std::unordered_set<BlockId> best_blks;
        uint32_t x = local_ipdom[e];
        for (int step = 0; step < 32 && x <= nb_now; step++) {
            const BlockId stop_blk = (x == nb_now) ? exit_target : BlockId(x);
            std::unordered_set<BlockId> P;
            std::vector<BlockId> wl{e};
            bool ok = true;
            BlockId unique_ext_exit = kNo;
            while (!wl.empty() && ok) {
                const BlockId u = wl.back();
                wl.pop_back();
                if (u == stop_blk)
                    continue;
                if (!P.insert(u).second)
                    continue;
                if (!scope_blks.count(u) || is_any_seed_blk(u) || in_seeded_loop(u) || blk_to_node.count(u)) {
                    ok = false;
                    break;
                }
                if (u != e && !g.dominates(e, u)) {
                    ok = false;
                    break;
                }
                for (BlockId s : m.blocks[u].succs) {
                    if (s == stop_blk) {
                        if (unique_ext_exit == kNo)
                            unique_ext_exit = s;
                        else if (unique_ext_exit != s) {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    if (!is_local_succ(u, s)) {
                        if (x == nb_now && (unique_ext_exit == kNo || unique_ext_exit == s)) {
                            unique_ext_exit = s;
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    if (s == e && !dag.loops_by_hdr.count(e)) {
                        ok = false;
                        break;
                    }
                    if (!P.count(s))
                        wl.push_back(s);
                }
            }
            if (ok) {
                for (BlockId u : P) {
                    if (u == e)
                        continue;
                    for (BlockId p : m.blocks[u].preds)
                        if (!P.count(p)) {
                            ok = false;
                            break;
                        }
                    if (!ok)
                        break;
                }
            }
            if (ok && !P.empty() && unique_ext_exit != kNo && !(e == entry && unique_ext_exit == exit_target)) {
                if (P.size() > best_blks.size()) {
                    best_blks = std::move(P);
                    best_x = unique_ext_exit;
                }
            }
            if (x == nb_now || local_ipdom[x] == x)
                break;
            x = local_ipdom[x];
        }

        if (!best_blks.empty() && e != entry) {
            const size_t ni = dag.nodes.size();
            MacroNode mn;
            mn.kind = NodeKind::SkipPiece;
            mn.entry = e;
            mn.blocks = std::move(best_blks);
            mn.skip_exit_target = best_x;
            for (BlockId b : mn.blocks)
                blk_to_node[b] = ni;
            dag.nodes.push_back(std::move(mn));
        }
    }

    // 1d. Any remaining unassigned blocks in `scope_blks` become single-block SeedBlock / LinBlock nodes.
    for (BlockId b : rpo_scope) {
        if (blk_to_node.count(b))
            continue;
        const size_t ni = dag.nodes.size();
        MacroNode mn;
        mn.kind = body_seed_blks.count(b) ? NodeKind::SeedBlock : NodeKind::LinBlock;
        mn.entry = b;
        mn.blocks.insert(b);
        blk_to_node[b] = ni;
        dag.nodes.push_back(std::move(mn));
    }

    // 1e. Topological sort of macro-nodes (deterministic RPO tie-breaking).
    const size_t nn = dag.nodes.size();
    std::vector<std::vector<size_t>> dag_succ(nn);
    std::vector<uint32_t> indeg(nn, 0);
    for (size_t i = 0; i < nn; i++) {
        std::unordered_set<size_t> seen_s;
        for (BlockId b : dag.nodes[i].blocks) {
            for (BlockId s : m.blocks[b].succs) {
                if (!is_local_succ(b, s))
                    continue;
                auto it = blk_to_node.find(s);
                if (it == blk_to_node.end() || it->second == i)
                    continue;
                if (seen_s.insert(it->second).second) {
                    dag_succ[i].push_back(it->second);
                    indeg[it->second]++;
                }
            }
        }
    }
    std::vector<uint32_t> rpo_rank(m.blocks.size(), kNo);
    for (uint32_t k = 0; k < m.rpo.size(); k++)
        rpo_rank[m.rpo[k]] = k;

    dag.topo.reserve(nn);
    std::vector<size_t> ready;
    for (size_t i = 0; i < nn; i++)
        if (indeg[i] == 0)
            ready.push_back(i);
    while (!ready.empty()) {
        auto best_it = std::min_element(ready.begin(), ready.end(), [&](size_t a, size_t b) {
            return rpo_rank[dag.nodes[a].entry] < rpo_rank[dag.nodes[b].entry];
        });
        const size_t u = *best_it;
        ready.erase(best_it);
        dag.topo.push_back(u);
        for (size_t v : dag_succ[u])
            if (--indeg[v] == 0)
                ready.push_back(v);
    }
    if (dag.topo.size() != nn) {
        st.refusal = "region macro-DAG has a cycle (irreducible CFG)";
        return false;
    }

    // 1f. Macro-DAG dominators and post-dominators (virtual SINK = nn) for active-predicate reuse across diamonds.
    const size_t entry_ni = blk_to_node.at(entry);
    std::vector<std::vector<size_t>> dag_pred(nn);
    std::vector<std::vector<size_t>> dag_succ_s = dag_succ;
    for (size_t i = 0; i < nn; i++) {
        for (size_t v : dag_succ[i])
            dag_pred[v].push_back(i);
        bool to_sink = false;
        for (BlockId b : dag.nodes[i].blocks) {
            if (m.blocks[b].succs.empty()) {
                to_sink = true;
                break;
            }
            for (BlockId s : m.blocks[b].succs) {
                if (!is_local_succ(b, s) || !blk_to_node.count(s)) {
                    to_sink = true;
                    break;
                }
            }
            if (to_sink)
                break;
        }
        if (to_sink || dag_succ_s[i].empty())
            dag_succ_s[i].push_back(nn);
    }
    const size_t nwords = (nn + 64u) / 64u;
    std::vector<uint8_t> dag_reach(nn, 0);
    dag_reach[entry_ni] = 1;
    for (size_t u : dag.topo)
        if (dag_reach[u])
            for (size_t v : dag_succ[u])
                dag_reach[v] = 1;
    std::vector<uint64_t> dag_dom(nn * nwords, ~0ull);
    for (size_t u : dag.topo) {
        uint64_t* du = &dag_dom[u * nwords];
        if (!dag_reach[u]) {
            std::fill(du, du + nwords, 0ull);
            continue;
        }
        if (u == entry_ni) {
            std::fill(du, du + nwords, 0ull);
        } else {
            bool first = true;
            for (size_t p : dag_pred[u]) {
                if (!dag_reach[p])
                    continue;
                const uint64_t* dp = &dag_dom[p * nwords];
                if (first) {
                    std::copy(dp, dp + nwords, du);
                    first = false;
                } else {
                    for (size_t w = 0; w < nwords; w++)
                        du[w] &= dp[w];
                }
            }
            if (first)
                std::fill(du, du + nwords, 0ull);
        }
        du[u >> 6] |= (1ull << (u & 63));
    }
    std::vector<uint64_t> dag_pdom((nn + 1) * nwords, 0ull);
    dag_pdom[nn * nwords + (nn >> 6)] = (1ull << (nn & 63));
    for (auto it = dag.topo.rbegin(); it != dag.topo.rend(); ++it) {
        const size_t u = *it;
        uint64_t* pu = &dag_pdom[u * nwords];
        bool first = true;
        for (size_t s : dag_succ_s[u]) {
            const uint64_t* ps = &dag_pdom[s * nwords];
            if (first) {
                std::copy(ps, ps + nwords, pu);
                first = false;
            } else {
                for (size_t w = 0; w < nwords; w++)
                    pu[w] &= ps[w];
            }
        }
        pu[u >> 6] |= (1ull << (u & 63));
    }
    dag.equiv_act_node.assign(nn, SIZE_MAX);
    for (size_t u : dag.topo) {
        if (u == entry_ni || !dag_reach[u])
            continue;
        bool all_preds_reach = !dag_pred[u].empty();
        for (size_t p : dag_pred[u])
            if (!dag_reach[p])
                all_preds_reach = false;
        if (!all_preds_reach)
            continue;
        for (size_t d : dag.topo) {
            if (d == u)
                break;
            const bool d_dom_u = ((dag_dom[u * nwords + (d >> 6)] >> (d & 63)) & 1ull) != 0;
            const bool u_pdom_d = ((dag_pdom[d * nwords + (u >> 6)] >> (u & 63)) & 1ull) != 0;
            if (d_dom_u && u_pdom_d) {
                dag.equiv_act_node[u] = d;
                break;
            }
        }
    }

    // 1g. Snapshot original terminators BEFORE mutating the CFG.
    for (BlockId b : scope_blks) {
        const ValueId tid = m.blocks[b].term;
        if (!tid)
            continue;
        const IrInst& ti = m.insts[tid];
        OrigTerm ot;
        ot.op = ti.op;
        ot.pc = ti.orig_pc;
        if (ti.op == Op::Branch)
            ot.t = BlockId(ti.imm);
        else if (ti.op == Op::CondBranch) {
            ot.cond = ti.args[0];
            ot.t = cbranch_taken(ti.imm);
            ot.f = cbranch_fall(ti.imm);
        }
        dag.orig_terms[b] = ot;
    }
    return true;
}

using EdgeRecorder = std::function<void(BlockId orig_from, BlockId tgt, ValueId e_act)>;

// 2. Lower a SkipPiece macro-node [u_ent -> ... -> skip_exit_target].
void lower_skip_piece(IrModule& m, const MacroNode& mn, ValueId act_u, uint32_t u_pc, BlockId& cur_blk, RegionStats& st,
                      LowerResult& res, std::unordered_map<ValueId, ValueId>& remapped,
                      const EdgeRecorder& record_edge) {
    st.skip_pieces++;
    const BlockId u_ent = mn.entry;
    const BlockId guard_blk = (cur_blk != kNo) ? cur_blk : new_block(m);
    const BlockId p_done = new_block(m);
    const BlockId after_p = new_block(m);
    set_branch(m, p_done, after_p, u_pc);

    std::unordered_set<BlockId> ext_preds_in_p;
    for (BlockId b : mn.blocks)
        for (BlockId s : m.blocks[b].succs)
            if (s == mn.skip_exit_target)
                ext_preds_in_p.insert(b);

    if (ext_preds_in_p.size() > 1 && mn.skip_exit_target < m.blocks.size()) {
        for (ValueId pid : m.blocks[mn.skip_exit_target].phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            std::vector<ValueId> p_in;
            std::vector<ValueId> keep_in;
            for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2) {
                if (ext_preds_in_p.count(BlockId(m.insts[pid].extra[k + 1]))) {
                    p_in.push_back(m.insts[pid].extra[k]);
                    p_in.push_back(m.insts[pid].extra[k + 1]);
                } else {
                    keep_in.push_back(m.insts[pid].extra[k]);
                    keep_in.push_back(m.insts[pid].extra[k + 1]);
                }
            }
            if (p_in.size() >= 4) {
                IrInst pph{};
                pph.op = Op::Phi;
                pph.ty = m.insts[pid].ty;
                pph.block = p_done;
                pph.orig_pc = m.insts[pid].orig_pc;
                pph.extra = std::move(p_in);
                const ValueId ppid = ValueId(m.insts.size());
                m.insts.push_back(pph);
                m.blocks[p_done].phis.push_back(ppid);
                use_index_record(m, ppid);
                keep_in.push_back(ppid);
                keep_in.push_back(p_done);
                m.insts[pid].extra.swap(keep_in);
                use_index_record(m, pid);
            } else if (p_in.size() == 2) {
                keep_in.push_back(p_in[0]);
                keep_in.push_back(p_done);
                m.insts[pid].extra.swap(keep_in);
                use_index_record(m, pid);
            }
        }
    } else if (ext_preds_in_p.size() == 1 && mn.skip_exit_target < m.blocks.size()) {
        const BlockId only_p = *ext_preds_in_p.begin();
        for (ValueId pid : m.blocks[mn.skip_exit_target].phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k + 1 < ex.size(); k += 2)
                if (BlockId(ex[k + 1]) == only_p)
                    ex[k + 1] = p_done;
        }
    }

    redirect_edges(m, mn.blocks, mn.skip_exit_target, p_done);
    std::unordered_set<BlockId> piece_with_done = mn.blocks;
    piece_with_done.insert(p_done);

    wrap_skip_piece_impl(m, guard_blk, act_u, u_ent, p_done, after_p, piece_with_done, u_pc, remapped);
    cur_blk = after_p;
    res.last_blk = after_p;
    record_edge(p_done, mn.skip_exit_target, act_u);
}

// 3. Lower a SeedLoop macro-node (natural loop containing seeds; R-2, S-6, S-10, F-1, G-1, H-2).
bool lower_seed_loop(IrModule& m, const Cfg& g, const LaneForm& L, BlockId scope_entry, const MacroNode& mn,
                     const std::unordered_map<BlockId, OrigTerm>& orig_terms,
                     const std::unordered_map<BlockId, std::vector<std::pair<BlockId, ValueId>>>& incoming_edges,
                     const std::unordered_set<BlockId>& body_seed_blks,
                     const std::unordered_set<BlockId>& ctrl_seed_blks, ValueId act_u, uint32_t u_pc, BlockId& cur_blk,
                     RegionStats& st, LowerResult& res, std::unordered_map<ValueId, ValueId>& remapped,
                     const EdgeRecorder& record_edge) {
    st.loops_lowered++;
    NatLoop& nl = *mn.loop;
    const BlockId H = nl.header;
    const BlockId Pre = (cur_blk != kNo) ? cur_blk : new_block(m);
    const BlockId Latch = new_block(m);
    const BlockId Post = new_block(m);
    const uint32_t h_pc = orig_terms.count(H) ? orig_terms.at(H).pc : u_pc;

    // S-6: Find EVERY live-out value defined in `nl.blocks` and read ANYWHERE outside `nl.blocks`.
    const std::vector<ValueId> live_outs = find_live_outs(m, nl.blocks);

    struct LoopPhiInfo {
        ValueId pid;
        ValueId init_val;
    };
    std::vector<LoopPhiInfo> loop_phis;
    for (ValueId pid : m.blocks[H].phis) {
        if (m.insts[pid].flags & IF_Dead)
            continue;
        const Ty ph_ty = m.insts[pid].ty;
        const uint32_t ph_pc = m.insts[pid].orig_pc;
        const std::vector<ValueId> ph_extra = m.insts[pid].extra;
        LoopPhiInfo lpi{pid, 0};
        std::vector<std::pair<ValueId, ValueId>> entry_terms;
        std::vector<std::pair<ValueId, BlockId>> back_pairs;
        std::unordered_map<BlockId, ValueId> pred_act;
        if (auto it = incoming_edges.find(H); it != incoming_edges.end()) {
            for (const auto& [op, ea] : it->second)
                pred_act[op] = pred_act.count(op) ? emit_lor(m, Pre, pred_act[op], ea, h_pc) : ea;
        }
        for (size_t k = 0; k + 1 < ph_extra.size(); k += 2) {
            const ValueId val = ph_extra[k];
            const BlockId pr = BlockId(ph_extra[k + 1]);
            if (nl.blocks.count(pr)) {
                back_pairs.push_back({val, pr});
            } else if (H == scope_entry) {
                lpi.init_val = val;
            } else if (pred_act.count(pr)) {
                entry_terms.push_back({val, pred_act[pr]});
            }
        }
        if (H != scope_entry) {
            if (entry_terms.empty()) {
                lpi.init_val = emit_zero(m, ph_ty);
            } else {
                lpi.init_val = entry_terms[0].first;
                for (size_t k = 1; k < entry_terms.size(); k++)
                    lpi.init_val =
                        emit_select(m, Pre, ph_ty, entry_terms[k].second, entry_terms[k].first, lpi.init_val, ph_pc);
            }
        }
        std::vector<ValueId> tmp_extra{lpi.init_val, Pre};
        for (const auto& [val, pr] : back_pairs) {
            tmp_extra.push_back(val);
            tmp_extra.push_back(pr);
        }
        m.insts[pid].extra.swap(tmp_extra);
        use_index_record(m, pid);
        loop_phis.push_back(lpi);
    }

    // Create loop-carried `active[H]`, `exited_to[T]`, and `latched[v]` Phis at H.
    IrInst act_ph{};
    act_ph.op = Op::Phi;
    act_ph.ty = Ty::B1;
    act_ph.block = H;
    act_ph.orig_pc = h_pc;
    act_ph.extra = {act_u, Pre, act_u, Latch};
    const ValueId active_H = ValueId(m.insts.size());
    m.insts.push_back(act_ph);
    m.blocks[H].phis.push_back(active_H);
    use_index_record(m, active_H);

    std::unordered_map<BlockId, ValueId> exited_phi;
    for (BlockId T : nl.exits) {
        const ValueId f0 = emit_const_bool(m, false);
        IrInst eph{};
        eph.op = Op::Phi;
        eph.ty = Ty::B1;
        eph.block = H;
        eph.orig_pc = h_pc;
        eph.extra = {f0, Pre, f0, Latch};
        const ValueId epid = ValueId(m.insts.size());
        m.insts.push_back(eph);
        m.blocks[H].phis.push_back(epid);
        use_index_record(m, epid);
        exited_phi[T] = epid;
    }

    std::unordered_map<ValueId, ValueId> latch_phi;
    for (ValueId v : live_outs) {
        ValueId z0 = coerce_pre_base(m, Pre, m.insts[v].ty, find_pre_base(m, nl.blocks, v), m.insts[v].orig_pc);
        IrInst lph{};
        lph.op = Op::Phi;
        lph.ty = m.insts[v].ty;
        lph.block = H;
        lph.orig_pc = m.insts[v].orig_pc;
        lph.extra = {z0, Pre, z0, Latch};
        const ValueId lpid = ValueId(m.insts.size());
        m.insts.push_back(lph);
        m.blocks[H].phis.push_back(lpid);
        use_index_record(m, lpid);
        latch_phi[v] = lpid;
    }

    // Chain Pre -> H and recursively lower loop body `nl.blocks` from `H` to `Latch`.
    set_branch(m, Pre, H, h_pc);
    const BlockId body_blks_begin = BlockId(m.blocks.size());
    LowerResult body_res;
    if (!lower_subcfg(m, g, L, H, Latch, nl.blocks, body_seed_blks, ctrl_seed_blks, active_H, kNo, st, body_res,
                      remapped, &nl.blocks))
        return false;
    const BlockId body_blks_end = BlockId(m.blocks.size());
    set_branch(m, body_res.last_blk, Latch, h_pc);

    // Compute `active_back` at Latch = OR of `body_res.edge_to_X`.
    ValueId active_back = emit_const_bool(m, false);
    for (const auto& [bp, ea] : body_res.edge_to_X)
        active_back = emit_lor(m, Latch, active_back, ea, h_pc);
    m.insts[active_H].extra[2] = active_back;
    use_index_add(active_back, active_H);

    // Update H's original loop-carried Phis on back-edge `Latch`.
    for (const LoopPhiInfo& lpi : loop_phis) {
        const Ty ph_ty = m.insts[lpi.pid].ty;
        const std::vector<ValueId> cur_ex = m.insts[lpi.pid].extra;
        ValueId bv = 0;
        for (size_t k = 2; k + 1 < cur_ex.size(); k += 2) {
            const ValueId raw_val = cur_ex[k];
            const BlockId bp = BlockId(cur_ex[k + 1]);
            auto it = body_res.edge_to_X.find(bp);
            if (it == body_res.edge_to_X.end())
                continue;
            const ValueId val = resolve_val(remapped, raw_val);
            if (!bv)
                bv = val;
            else if (val != bv) {
                const Op sop = (ph_ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
                bv = emit_op(m, Latch, sop, ph_ty, {it->second, val, bv, 0}, 0, h_pc);
            }
        }
        if (!bv)
            bv = lpi.init_val;
        m.insts[lpi.pid].extra = {lpi.init_val, Pre, bv, Latch};
        use_index_record(m, lpi.pid);
    }

    // Compute per-target exit predicates and update `exited_phi[T]`.
    ValueId exiting_any = emit_const_bool(m, false);
    std::unordered_map<BlockId, ValueId> ex_this_iter;
    std::unordered_map<BlockId, ValueId> next_exited;
    for (BlockId T : nl.exits) {
        ValueId ex_t = emit_const_bool(m, false);
        for (const auto& [op, ea] : body_res.loop_exits[T])
            ex_t = emit_lor(m, Latch, ex_t, ea, h_pc);
        ex_this_iter[T] = ex_t;
        exiting_any = emit_lor(m, Latch, exiting_any, ex_t, h_pc);
        const ValueId nx = emit_lor(m, Latch, exited_phi[T], ex_t, h_pc);
        m.insts[exited_phi[T]].extra[2] = nx;
        use_index_add(nx, exited_phi[T]);
        next_exited[T] = nx;
    }

    std::unordered_set<BlockId> loop_excl = nl.blocks;
    loop_excl.insert(Latch);
    for (BlockId nb_i = body_blks_begin; nb_i < body_blks_end; nb_i++)
        loop_excl.insert(nb_i);

    std::unordered_set<ValueId> latched_cur_vals;
    latched_cur_vals.reserve(live_outs.size());
    for (ValueId v : live_outs)
        latched_cur_vals.insert(resolve_val(remapped, v));

    // F-1 / G-1 / H-2: Update Phis at every exit target T BEFORE replacing live-outs outside `loop_excl`.
    for (BlockId T : nl.exits) {
        if (T >= m.blocks.size())
            continue;
        for (ValueId pid : m.blocks[T].phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const Ty ph_ty = m.insts[pid].ty;
            const uint32_t ph_pc = m.insts[pid].orig_pc;
            const std::vector<ValueId> old_ex = m.insts[pid].extra;
            std::vector<ValueId> new_ex;
            std::vector<std::pair<ValueId, BlockId>> loop_terms;
            for (size_t k = 0; k + 1 < old_ex.size(); k += 2) {
                const ValueId val = old_ex[k];
                const BlockId pr = BlockId(old_ex[k + 1]);
                if (loop_excl.count(pr))
                    loop_terms.push_back({val, pr});
                else {
                    new_ex.push_back(val);
                    new_ex.push_back(pr);
                }
            }
            if (loop_terms.empty())
                continue;
            ValueId first_val = resolve_val(remapped, loop_terms[0].first);
            bool all_same = true;
            for (size_t k = 1; k < loop_terms.size(); k++)
                if (resolve_val(remapped, loop_terms[k].first) != first_val) {
                    all_same = false;
                    break;
                }
            const bool in_loop_unlatched = first_val && !is_hoisted_val(m.insts[first_val].op) &&
                                           loop_excl.count(m.insts[first_val].block) &&
                                           !latched_cur_vals.count(first_val);
            ValueId post_val = first_val;
            if (!all_same || in_loop_unlatched) {
                const ValueId z0 = emit_zero(m, ph_ty);
                IrInst eph{};
                eph.op = Op::Phi;
                eph.ty = ph_ty;
                eph.block = H;
                eph.orig_pc = ph_pc;
                eph.extra = {z0, Pre, z0, Latch};
                const ValueId el_phi = ValueId(m.insts.size());
                m.insts.push_back(eph);
                m.blocks[H].phis.push_back(el_phi);
                use_index_record(m, el_phi);

                ValueId merged = first_val;
                for (size_t k = 1; k < loop_terms.size(); k++) {
                    const ValueId v_k = resolve_val(remapped, loop_terms[k].first);
                    if (v_k == merged)
                        continue;
                    ValueId ea = emit_const_bool(m, false);
                    for (const auto& [op, eact] : body_res.loop_exits[T])
                        if (op == loop_terms[k].second)
                            ea = emit_lor(m, Latch, ea, eact, h_pc);
                    const Op sop = (ph_ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
                    merged = emit_op(m, Latch, sop, ph_ty, {ea, v_k, merged, 0}, 0, ph_pc);
                }
                const Op sop = (ph_ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
                post_val = emit_op(m, Latch, sop, ph_ty, {ex_this_iter[T], merged, el_phi, 0}, 0, ph_pc);
                m.insts[el_phi].extra[2] = post_val;
                use_index_add(post_val, el_phi);
            }
            new_ex.push_back(post_val);
            new_ex.push_back(Post);
            m.insts[pid].extra.swap(new_ex);
            use_index_record(m, pid);
        }
    }

    // Latch every live-out `v` at Latch on the iteration the wave exits (S-6).
    std::unordered_map<ValueId, ValueId> latch_repl;
    std::unordered_set<ValueId> latch_skip;
    latch_repl.reserve(live_outs.size() * 2);
    latch_skip.reserve(live_outs.size());
    for (ValueId v : live_outs) {
        const ValueId cur_v = resolve_val(remapped, v);
        const Op sop = (m.insts[v].ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
        const ValueId nx =
            emit_op(m, Latch, sop, m.insts[v].ty, {exiting_any, cur_v, latch_phi[v], 0}, 0, m.insts[v].orig_pc);
        m.insts[latch_phi[v]].extra[2] = nx;
        use_index_add(nx, latch_phi[v]);
        latch_repl.emplace(cur_v, nx);
        if (cur_v != v)
            latch_repl.emplace(v, nx);
        latch_skip.insert(nx);
        remapped[v] = nx;
        remapped[cur_v] = nx;
    }
    if (!latch_repl.empty())
        replace_uses_outside_map(m, loop_excl, latch_repl, latch_skip);

    // S-10: Check if the loop latch condition is group-uniform (single back-edge with GU CondBranch).
    ValueId stay_cond = 0;
    if (nl.back_preds.size() == 1 && nl.exits.size() == 1) {
        bool all_gu_exit = true;
        ValueId gu_stay = 0;
        for (BlockId b : nl.blocks) {
            auto it = orig_terms.find(b);
            if (it == orig_terms.end() || it->second.op != Op::CondBranch)
                continue;
            const OrigTerm& ot = it->second;
            const bool t_in = nl.blocks.count(ot.t) != 0;
            const bool f_in = nl.blocks.count(ot.f) != 0;
            if (t_in == f_in)
                continue;
            const ValueId gcond = resolve_val(remapped, ot.cond);
            if (gcond == ot.cond && ot.cond < L.cls.size() && L.cls[ot.cond] == LaneForm::C_U && !gu_stay) {
                gu_stay = t_in ? gcond : emit_lnot(m, Latch, gcond, h_pc);
            } else {
                all_gu_exit = false;
                break;
            }
        }
        if (all_gu_exit && gu_stay)
            stay_cond = gu_stay;
    }
    if (!stay_cond)
        stay_cond = emit_op(m, Latch, Op::WorkgroupAny, Ty::B1, {active_back, 0, 0, 0}, 0, h_pc);
    set_cbranch(m, Latch, stay_cond, H, Post, h_pc);

    cur_blk = Post;
    res.last_blk = Post;
    for (BlockId T : nl.exits)
        record_edge(Post, T, next_exited[T]);
    return true;
}

// 4. Lower a single-block macro-node (SeedBlock or LinBlock) and emit its outgoing edge predicates.
void lower_single_block(IrModule& m, BlockId scope_entry, const MacroNode& mn, const OrigTerm& ot, ValueId act_u,
                        uint32_t u_pc, BlockId& cur_blk, RegionStats& st, LowerResult& res,
                        std::unordered_map<ValueId, ValueId>& remapped, const EdgeRecorder& record_edge) {
    const BlockId b = mn.entry;
    if (mn.kind == NodeKind::SeedBlock) {
        std::vector<ValueId> body_copy = m.blocks[b].body;
        for (ValueId id : body_copy)
            predicate_lds_sync_op(m, b, id, act_u);
        if (cur_blk != kNo && cur_blk != b)
            set_branch(m, cur_blk, b, u_pc);
        cur_blk = b;
        res.last_blk = b;
    } else {
        bool ca = false;
        const bool always_active = is_const_bool_val(m, act_u, ca) && ca;
        if (!always_active && block_has_work(m, b)) {
            st.skip_pieces++;
            const ValueId extra_lo = (ot.op == Op::CondBranch) ? ot.cond : 0;
            if (b == scope_entry && cur_blk == kNo) {
                const BlockId b_body = new_block(m);
                const BlockId after_b = new_block(m);
                m.blocks[b_body].body.swap(m.blocks[b].body);
                for (ValueId id : m.blocks[b_body].body)
                    m.insts[id].block = b_body;
                m.blocks[b_body].term = 0;
                set_branch(m, b_body, after_b, u_pc);
                std::unordered_set<BlockId> one{b_body};
                wrap_skip_piece_impl(m, b, act_u, b_body, b_body, after_b, one, u_pc, remapped, extra_lo);
                cur_blk = after_b;
                res.last_blk = after_b;
            } else {
                const BlockId guard_blk = (cur_blk != kNo && cur_blk != b) ? cur_blk : new_block(m);
                const BlockId after_b = new_block(m);
                set_branch(m, b, after_b, u_pc);
                std::unordered_set<BlockId> one{b};
                wrap_skip_piece_impl(m, guard_blk, act_u, b, b, after_b, one, u_pc, remapped, extra_lo);
                cur_blk = after_b;
                res.last_blk = after_b;
            }
        } else {
            if (cur_blk != kNo && cur_blk != b)
                set_branch(m, cur_blk, b, u_pc);
            cur_blk = b;
            res.last_blk = b;
        }
    }

    if (ot.op == Op::Branch) {
        record_edge(b, ot.t, act_u);
    } else if (ot.op == Op::CondBranch) {
        ValueId cond_val = resolve_val(remapped, ot.cond);
        if (cur_blk != b && cond_val == ot.cond) {
            for (ValueId pid : m.blocks[cur_blk].phis) {
                const auto& ex = m.insts[pid].extra;
                if (ex.size() >= 2 && ex[0] == cond_val) {
                    cond_val = pid;
                    break;
                }
            }
        }
        const ValueId t_act = emit_land(m, cur_blk, act_u, cond_val, ot.pc);
        const ValueId f_act = emit_land(m, cur_blk, act_u, emit_lnot(m, cur_blk, cond_val, ot.pc), ot.pc);
        record_edge(b, ot.t, t_act);
        record_edge(b, ot.f, f_act);
    }
}

} // namespace

bool lower_subcfg(IrModule& m, const Cfg& g, const LaneForm& L, BlockId entry, BlockId exit_target,
                  const std::unordered_set<BlockId>& scope_blks, const std::unordered_set<BlockId>& body_seed_blks,
                  const std::unordered_set<BlockId>& ctrl_seed_blks, ValueId entry_active, BlockId prev_lin_blk,
                  RegionStats& st, LowerResult& res, std::unordered_map<ValueId, ValueId>& remapped,
                  const std::unordered_set<BlockId>* enclosing_loop_blks) {
    MacroDag dag;
    if (!build_macro_dag(m, g, entry, exit_target, scope_blks, body_seed_blks, ctrl_seed_blks, enclosing_loop_blks, st,
                         dag))
        return false;

    std::unordered_map<BlockId, std::vector<std::pair<BlockId, ValueId>>> incoming_edges;
    EdgeRecorder record_edge = [&](BlockId orig_from, BlockId tgt, ValueId e_act) {
        if (tgt == exit_target || (enclosing_loop_blks && tgt == entry)) {
            if (res.edge_to_X.count(orig_from))
                res.edge_to_X[orig_from] = emit_lor(m, res.last_blk, res.edge_to_X[orig_from], e_act);
            else
                res.edge_to_X[orig_from] = e_act;
        } else if (enclosing_loop_blks && !scope_blks.count(tgt)) {
            res.loop_exits[tgt].push_back({orig_from, e_act});
        } else {
            incoming_edges[tgt].push_back({orig_from, e_act});
        }
    };

    BlockId cur_blk = prev_lin_blk;
    auto chain_to = [&](BlockId next_entry, uint32_t pc) {
        if (cur_blk != kNo)
            set_branch(m, cur_blk, next_entry, pc);
    };

    std::vector<ValueId> node_act(dag.nodes.size(), 0);
    for (size_t idx = 0; idx < dag.topo.size(); idx++) {
        const size_t ni = dag.topo[idx];
        MacroNode& mn = dag.nodes[ni];
        const BlockId u_ent = mn.entry;
        const uint32_t u_pc = dag.orig_terms.count(u_ent) ? dag.orig_terms[u_ent].pc : 0;

        BlockId pre_blk = kNo;
        ValueId act_u = 0;
        if (u_ent == entry) {
            act_u = entry_active;
            pre_blk = cur_blk;
        } else {
            pre_blk = new_block(m);
            chain_to(pre_blk, u_pc);
            const size_t eq_ni = dag.equiv_act_node[ni];
            if (eq_ni != SIZE_MAX && node_act[eq_ni]) {
                act_u = node_act[eq_ni];
            } else {
                const auto& in_list = incoming_edges[u_ent];
                if (in_list.empty()) {
                    act_u = emit_const_bool(m, false);
                } else {
                    act_u = in_list[0].second;
                    for (size_t k = 1; k < in_list.size(); k++)
                        act_u = emit_lor(m, pre_blk, act_u, in_list[k].second, u_pc);
                }
            }
            cur_blk = pre_blk;
        }
        node_act[ni] = act_u;

        // S-1: Rewrite non-loop-header Phis at `u_ent` into Select chains on incoming `edge_active`.
        if (u_ent != entry && mn.kind != NodeKind::SeedLoop && !m.blocks[u_ent].phis.empty()) {
            const auto& in_list = incoming_edges[u_ent];
            std::unordered_map<BlockId, ValueId> pred_act;
            for (const auto& [op, ea] : in_list)
                pred_act[op] = pred_act.count(op) ? emit_lor(m, pre_blk, pred_act[op], ea, u_pc) : ea;
            std::unordered_map<ValueId, ValueId> phi_repl;
            std::unordered_set<ValueId> phi_skip;
            for (ValueId pid : m.blocks[u_ent].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                const Ty ph_ty = m.insts[pid].ty;
                const uint32_t ph_pc = m.insts[pid].orig_pc;
                std::vector<std::pair<ValueId, ValueId>> terms;
                for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2) {
                    const ValueId val = m.insts[pid].extra[k];
                    const BlockId pr = BlockId(m.insts[pid].extra[k + 1]);
                    if (auto it = pred_act.find(pr); it != pred_act.end())
                        terms.push_back({val, it->second});
                }
                ValueId merged = 0;
                if (terms.empty()) {
                    merged = emit_zero(m, ph_ty);
                } else {
                    merged = terms[0].first;
                    for (size_t k = 1; k < terms.size(); k++)
                        merged = emit_select(m, pre_blk, ph_ty, terms[k].second, terms[k].first, merged, ph_pc);
                }
                m.insts[pid].flags |= IF_Dead;
                phi_repl[pid] = merged;
                phi_skip.insert(merged);
                remapped[pid] = merged;
            }
            if (!phi_repl.empty()) {
                const std::unordered_set<BlockId> none;
                replace_uses_outside_map(m, none, phi_repl, phi_skip);
            }
            m.blocks[u_ent].phis.clear();
        }

        if (mn.kind == NodeKind::SkipPiece) {
            lower_skip_piece(m, mn, act_u, u_pc, cur_blk, st, res, remapped, record_edge);
        } else if (mn.kind == NodeKind::SeedLoop) {
            if (!lower_seed_loop(m, g, L, entry, mn, dag.orig_terms, incoming_edges, body_seed_blks, ctrl_seed_blks,
                                 act_u, u_pc, cur_blk, st, res, remapped, record_edge))
                return false;
        } else {
            lower_single_block(m, entry, mn, dag.orig_terms[u_ent], act_u, u_pc, cur_blk, st, res, remapped,
                               record_edge);
        }
    }

    res.total_to_X = emit_const_bool(m, false);
    for (const auto& [op, ea] : res.edge_to_X)
        res.total_to_X = emit_lor(m, res.last_blk, res.total_to_X, ea);
    return true;
}

} // namespace xlat::ir::regions_detail
