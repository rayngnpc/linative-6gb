// Step 8d subpass implementations for shorten_loop_live_ranges:
//   8d-1: run_post_loop_sink()
//   8d-2: run_post_loop_remat()
//   8d-3: run_nonloop_hot_remat()
//   8d-4: run_uniform_loop_remat()
#include "spv_live_range_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt::live_range_detail {

std::vector<std::unordered_map<uint32_t, BlkUses>>
LiveRangeShortener::collect_cross_block_uses(const std::vector<uint8_t>* filter) const {
    std::vector<std::unordered_map<uint32_t, BlkUses>> uses_by_blk(cur_b);
    for (uint32_t b : dom.order) {
        const auto& bi = binsts[b];
        for (uint32_t idx = 0; idx < bi.size(); idx++) {
            const InstWord& iw = bi[idx];
            const uint16_t op = iw.op();
            const uint32_t wc = iw.wc();
            if (op == spv::OpPhi) {
                for (uint32_t k = 3; k + 1 < wc; k += 2) {
                    const uint32_t v = iw.w[k];
                    const uint32_t pl = iw.w[k + 1];
                    if (v >= cur_b || vid_of[v] < 0 || (filter && !(*filter)[v]) || pl >= cur_b || blk_of[pl] < 0)
                        continue;
                    const uint32_t pb = uint32_t(blk_of[pl]);
                    if (dom.rpo_num[pb] < 0 || int32_t(pb) == def_blk[v])
                        continue;
                    uses_by_blk[v][pb].phi_sites.push_back({b, idx, k});
                }
            } else {
                for_each_id_operand(op, wc, [&](uint32_t k) {
                    const uint32_t v = iw.w[k];
                    if (v >= cur_b || vid_of[v] < 0 || (filter && !(*filter)[v]) || int32_t(b) == def_blk[v])
                        return;
                    uses_by_blk[v][b].reg_sites.push_back({idx, k});
                });
            }
        }
    }
    return uses_by_blk;
}

// 8d-1: Pressure-strict post-loop sinking (and non-loop high-pressure sinking of undecorated pure ops +
// immutable loads across hot blocks).
bool LiveRangeShortener::run_post_loop_sink() {
    std::vector<uint32_t> sink_hot_blks;
    std::vector<uint64_t> sink_hot_live(nw, 0);
    for (uint32_t b : dom.order) {
        uint32_t wsum = 0;
        const uint64_t* lb = &live_in[size_t(b) * nw];
        for (size_t w = 0; w < nw; w++) {
            uint64_t bits = lb[w];
            while (bits) {
                const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const uint32_t vi = uint32_t((w << 6) + tz);
                if (vi < n_xblk)
                    wsum += id_words(id_of_vid[vi]);
            }
        }
        if (wsum >= ms.hot_tot_thr) {
            sink_hot_blks.push_back(b);
            for (size_t w = 0; w < nw; w++)
                sink_hot_live[w] |= lb[w];
        }
    }

    std::vector<std::vector<uint32_t>> use_blks(cur_b);
    for (uint32_t b : dom.order) {
        for (const InstWord& iw : binsts[b]) {
            const uint16_t op = iw.op();
            const uint32_t wc = iw.wc();
            if (op == spv::OpPhi) {
                for (uint32_t k = 3; k + 1 < wc; k += 2) {
                    const uint32_t v = iw.w[k];
                    const uint32_t pl = iw.w[k + 1];
                    if (v < cur_b && def_blk[v] >= 0 && pl < cur_b && blk_of[pl] >= 0 &&
                        dom.rpo_num[size_t(blk_of[pl])] >= 0)
                        use_blks[v].push_back(uint32_t(blk_of[pl]));
                }
            } else {
                for_each_id_operand(op, wc, [&](uint32_t k) {
                    const uint32_t v = iw.w[k];
                    if (v < cur_b && def_blk[v] >= 0)
                        use_blks[v].push_back(b);
                });
            }
        }
    }

    std::vector<uint8_t> pinned(cur_b, 0);
    std::vector<uint8_t> moved(cur_b, 0);
    std::vector<int32_t> sink_target(cur_b, -1);
    bool fn_changed = false;

    // Process in reverse topological order (consumers before producers).
    for (size_t di = def_order.size(); di--;) {
        const uint32_t rid = def_order[di];
        const int32_t vi = vid_of[rid];
        const bool crosses_loop = vi >= 0 && !crossed_loops[size_t(vi)].empty();
        const bool crosses_hot = vi >= 0 && !sink_hot_blks.empty() && bit_get(sink_hot_live.data(), uint32_t(vi));
        if (vi < 0 || (!crosses_loop && !crosses_hot) || pinned[rid] || moved[rid] || has_unreach_use[rid])
            continue;
        const uint32_t db = uint32_t(def_blk[rid]);
        const InstWord& iw = binsts[db][def_pos[rid]];
        if (!is_sinkable_inst(iw))
            continue;
        const auto& ubs = use_blks[rid];
        if (ubs.empty())
            continue;

        int32_t lca = -1;
        for (uint32_t ub : ubs)
            lca = dom_lca(lca, int32_t(ub));
        if (lca < 0 || !dom.dominates(int32_t(db), lca))
            continue;
        while (lca != int32_t(db) && loop_depth[size_t(lca)] > loop_depth[db])
            lca = dom.idom[size_t(lca)];
        {
            // Also prevent sinking from loop A into a sibling loop B at the same depth.
            auto enters_new_loop = [&](uint32_t b) {
                for (const NatLoop& nl : loops)
                    if (nl.in_loop[b] && !nl.in_loop[db])
                        return true;
                return false;
            };
            while (lca != int32_t(db) && enters_new_loop(uint32_t(lca)))
                lca = dom.idom[size_t(lca)];
        }
        if (lca == int32_t(db))
            continue;

        // Find which crossed loops are actually exited by moving rid from db to lca.
        std::vector<uint32_t> exited;
        for (uint32_t li : crossed_loops[size_t(vi)]) {
            const NatLoop& nl = loops[li];
            if (nl.in_loop[size_t(lca)])
                continue;
            bool used_in_l = false;
            for (uint32_t ub : ubs) {
                if (nl.in_loop[ub]) {
                    used_in_l = true;
                    break;
                }
            }
            if (!used_in_l && dom.rpo_num[size_t(lca)] > dom.rpo_num[nl.hdr])
                exited.push_back(li);
        }
        // When no loop is exited, check if moving rid to lca kills it across one or more non-loop
        // high-pressure blocks (hb before lca in RPO and not dominated by lca).
        std::vector<uint32_t> killed_hot;
        if (exited.empty()) {
            if (!crosses_hot)
                continue;
            const int32_t lca_rpo = dom.rpo_num[size_t(lca)];
            for (uint32_t hb : sink_hot_blks) {
                if (dom.rpo_num[hb] >= lca_rpo)
                    break;
                if (hb == db || !bit_get(&live_in[size_t(hb) * nw], uint32_t(vi)) || dom.dominates(lca, int32_t(hb)))
                    continue;
                bool used_in_hb = false;
                for (uint32_t ub : ubs) {
                    if (ub == hb) {
                        used_in_hb = true;
                        break;
                    }
                }
                if (!used_in_hb)
                    killed_hot.push_back(hb);
            }
            if (killed_hot.empty())
                continue;
        }
        auto leaf_already_live = [&](uint32_t id) -> bool {
            if (!exited.empty())
                return live_at_loops(id, exited);
            if (id >= cur_b || def_blk[id] < 0)
                return true;
            const int32_t vi_a = vid_of[id];
            if (vi_a < 0)
                return false;
            for (uint32_t hb : killed_hot)
                if (!bit_get(&live_in[size_t(hb) * nw], uint32_t(vi_a)))
                    return false;
            return true;
        };

        // Collect a single-use closed pure mini-tree (<= 12 ops) whose external SSA leaves are all already
        // live across every exited loop / killed hot block (guaranteed net delta <= -1, zero duplication).
        std::vector<uint32_t> tree_ids;
        std::vector<uint32_t> leaf_ids;
        bool ok = true;
        auto collect_sink = [&](auto&& self, uint32_t id, int depth) -> void {
            if (!ok)
                return;
            if (tree_ids.size() >= 12u) {
                ok = false;
                return;
            }
            const InstWord& node = binsts[size_t(def_blk[id])][def_pos[id]];
            for_each_id_operand(node.op(), node.wc(), [&](uint32_t k) {
                if (!ok)
                    return;
                const uint32_t a = node.w[k];
                if (a >= cur_b || def_blk[a] < 0)
                    return;
                if (leaf_already_live(a)) {
                    leaf_ids.push_back(a);
                    return;
                }
                if (depth >= 6 || total_uses[a] != 1u || pinned[a] || moved[a] || has_unreach_use[a]) {
                    ok = false;
                    return;
                }
                const InstWord& aiw = binsts[size_t(def_blk[a])][def_pos[a]];
                if (!is_sinkable_inst(aiw) || !dom.dominates(def_blk[a], lca) ||
                    loop_depth[size_t(lca)] > loop_depth[size_t(def_blk[a])]) {
                    ok = false;
                    return;
                }
                if (std::find(tree_ids.begin(), tree_ids.end(), a) == tree_ids.end())
                    self(self, a, depth + 1);
            });
            if (ok)
                tree_ids.push_back(id);
        };
        collect_sink(collect_sink, rid, 0);
        if (!ok || tree_ids.empty() || !dag_ssbo_safe_at(tree_ids, uint32_t(lca)))
            continue;

        for (uint32_t lf : leaf_ids)
            pinned[lf] = 1;
        for (uint32_t tid : tree_ids) {
            moved[tid] = 1;
            sink_target[tid] = lca;
        }
        fn_changed = true;
    }

    if (!fn_changed)
        return false;

    std::vector<std::vector<uint32_t>> into_blk(nb);
    for (uint32_t rid : def_order) {
        if (moved[rid] && sink_target[rid] >= 0)
            into_blk[size_t(sink_target[rid])].push_back(rid);
    }
    std::unordered_map<uint32_t, InstWord> moved_insts;
    moved_insts.reserve(def_order.size() / 8 + 16);
    for (size_t b = 0; b < nb; b++) {
        auto& bi = binsts[b];
        size_t wpos = 0;
        for (size_t idx = 0; idx < bi.size(); idx++) {
            const uint32_t rid = bi[idx].rid();
            if (rid && rid < cur_b && moved[rid]) {
                moved_insts.emplace(rid, std::move(bi[idx]));
            } else {
                if (wpos != idx)
                    bi[wpos] = std::move(bi[idx]);
                wpos++;
            }
        }
        bi.resize(wpos);
    }
    for (size_t tb = 0; tb < nb; tb++) {
        auto& vec = into_blk[tb];
        if (vec.empty())
            continue;
        std::sort(vec.begin(), vec.end(), [&](uint32_t a, uint32_t b) { return topo_rank[a] < topo_rank[b]; });
        std::unordered_set<uint32_t> sunk_here(vec.begin(), vec.end());
        const size_t fb = first_body_pos(uint32_t(tb));
        const size_t bt = before_term_pos(uint32_t(tb));
        size_t ins_at = bt;
        const auto& bi = binsts[tb];
        for (size_t idx = fb; idx < bi.size(); idx++) {
            bool uses_any = false;
            for_each_id_operand(bi[idx].op(), bi[idx].wc(), [&](uint32_t k) {
                if (sunk_here.count(bi[idx].w[k]))
                    uses_any = true;
            });
            if (uses_any) {
                ins_at = std::min(idx, bt);
                break;
            }
        }
        if (ins_at < fb)
            ins_at = fb;
        std::vector<InstWord> to_ins;
        to_ins.reserve(vec.size());
        for (uint32_t rid : vec)
            to_ins.push_back(std::move(moved_insts[rid]));
        binsts[tb].insert(binsts[tb].begin() + ptrdiff_t(ins_at), std::make_move_iterator(to_ins.begin()),
                          std::make_move_iterator(to_ins.end()));
    }
    return true;
}

// Pick the latest (highest RPO) dominating post-loop LCA strictly after a crossed loop L (including merge blocks
// after `if (cond) { L; }`) where `rid` has zero uses inside L and `lca` cannot reach L's header. For pure
// immutable-root values crossing high-pressure loops, also allow partitioning split post-loop uses into up to 2
// disjoint post-loop dominator clusters (handling `if (cond) { L; use1; } merge: use2;`).
void LiveRangeShortener::find_post_loop_clusters(uint32_t /*rid*/, int32_t vi, uint32_t db,
                                                 const std::vector<uint32_t>& ublks, bool pure_immut_root,
                                                 std::vector<RematCluster>& best_clusters, uint32_t& best_li) {
    int32_t best_rpo = -1;
    best_li = ~0u;
    for (uint32_t li : crossed_loops[size_t(vi)]) {
        if (loop_live_cnt[li] < kHighPressureLoopLive && loop_live_cnt[li] < ms.div_loop_live_thr &&
            loop_peak_dw[li] < ms.hot_peak_thr)
            continue;
        NatLoop& nl = loops[li];
        ensure_loop_reach(nl);
        bool used_in_l = false;
        std::vector<uint32_t> post_ubs;
        for (uint32_t ub : ublks) {
            if (nl.in_loop[ub]) {
                used_in_l = true;
                break;
            }
            if (nl.after_reach[ub])
                post_ubs.push_back(ub);
        }
        if (used_in_l || post_ubs.empty())
            continue;
        int32_t lca = -1;
        for (uint32_t ub : post_ubs)
            lca = dom_lca(lca, int32_t(ub));
        if (lca >= 0 && dom.dominates(int32_t(db), lca)) {
            while (lca != int32_t(db) && loop_depth[size_t(lca)] > loop_depth[db])
                lca = dom.idom[size_t(lca)];
            if (lca != int32_t(db) && !nl.can_reach_hdr[size_t(lca)] && loop_depth[size_t(lca)] <= loop_depth[db]) {
                if (dom.rpo_num[size_t(lca)] > best_rpo) {
                    best_rpo = dom.rpo_num[size_t(lca)];
                    best_clusters.clear();
                    best_clusters.push_back({lca, std::move(post_ubs)});
                    best_li = li;
                }
                continue;
            }
        }
        // 2-cluster fallback for pure immutable-root values crossing high-pressure loops whose
        // post-loop uses split across a branch enclosing L.
        if (pure_immut_root && post_ubs.size() >= 2) {
            std::unordered_map<uint32_t, std::vector<uint32_t>> groups;
            bool ok_grp = true;
            for (uint32_t ub : post_ubs) {
                if (nl.can_reach_hdr[ub]) {
                    ok_grp = false;
                    break;
                }
                uint32_t top = ub;
                while (true) {
                    const int32_t par = dom.idom[top];
                    if (par < 0 || uint32_t(par) == top || !dom.dominates(int32_t(db), par) ||
                        nl.can_reach_hdr[size_t(par)])
                        break;
                    top = uint32_t(par);
                }
                groups[top].push_back(ub);
                if (groups.size() > 2) {
                    ok_grp = false;
                    break;
                }
            }
            if (ok_grp && groups.size() == 2) {
                std::vector<RematCluster> cls;
                int32_t min_rpo = 0x7fffffff;
                for (auto& [_, gubs] : groups) {
                    int32_t glca = -1;
                    for (uint32_t ub : gubs)
                        glca = dom_lca(glca, int32_t(ub));
                    if (glca < 0 || !dom.dominates(int32_t(db), glca)) {
                        ok_grp = false;
                        break;
                    }
                    while (glca != int32_t(db) && loop_depth[size_t(glca)] > loop_depth[db])
                        glca = dom.idom[size_t(glca)];
                    if (glca == int32_t(db) || nl.can_reach_hdr[size_t(glca)] ||
                        loop_depth[size_t(glca)] > loop_depth[db]) {
                        ok_grp = false;
                        break;
                    }
                    min_rpo = std::min(min_rpo, dom.rpo_num[size_t(glca)]);
                    cls.push_back({glca, std::move(gubs)});
                }
                if (ok_grp && min_rpo > best_rpo) {
                    best_rpo = min_rpo;
                    best_clusters = std::move(cls);
                    best_li = li;
                }
            }
        }
    }
}

// 8d-2: Post-loop LCA rematerialization with shared per-target-block DAG deduplication.
bool LiveRangeShortener::run_post_loop_remat() {
    const size_t nloops = loops.size();
    bool any_hp_loop = false;
    for (size_t li = 0; li < nloops; li++) {
        if (loop_live_cnt[li] >= kHighPressureLoopLive || loop_live_cnt[li] >= ms.div_loop_live_thr ||
            loop_peak_dw[li] >= ms.hot_peak_thr) {
            any_hp_loop = true;
            break;
        }
    }
    if (!any_hp_loop)
        return false;

    auto uses_by_blk = collect_cross_block_uses(nullptr);

    // Per-target-block shared clone table (orig_id -> cloned_id) and ordered cloned instructions.
    // Clones stay strictly local to their target block so we never stretch cloned live ranges across
    // intervening blocks.
    std::vector<std::unordered_map<uint32_t, uint32_t>> blk_clone_map(nb);
    std::vector<std::vector<InstWord>> blk_cloned_insts(nb);
    std::vector<std::unordered_set<uint32_t>> blk_cloned_roots(nb);
    std::vector<uint8_t> pinned(cur_b, 0);
    std::vector<uint32_t> dag_stamp(cur_b, 0), leaf_stamp(cur_b, 0);
    uint32_t dag_epoch = 0;
    std::vector<uint32_t> ublks;
    bool fn_changed = false;

    // Process in reverse topological order (consumers before producers).
    for (size_t di = def_order.size(); di--;) {
        const uint32_t rid = def_order[di];
        const int32_t vi = vid_of[rid];
        if (vi < 0 || crossed_loops[size_t(vi)].empty() || pinned[rid] || has_unreach_use[rid] ||
            is_entry_root_table_base_shift(rid))
            continue;
        const uint32_t db = uint32_t(def_blk[rid]);
        const InstWord& root_iw = binsts[db][def_pos[rid]];
        if (!is_rematable_inst(root_iw))
            continue;
        auto& umap = uses_by_blk[rid];
        if (umap.empty())
            continue;
        ublks.clear();
        ublks.reserve(umap.size());
        for (const auto& [ub, _] : umap)
            ublks.push_back(ub);

        std::vector<RematCluster> best_clusters;
        uint32_t best_li = ~0u;
        const bool pure_immut_root = is_immut_expr[rid] != 0;
        find_post_loop_clusters(rid, vi, db, ublks, pure_immut_root, best_clusters, best_li);
        if (best_clusters.empty())
            continue;

        // Determine every crossed loop that `rid` will exit by cloning into `best_clusters`.
        std::vector<uint32_t> best_exited;
        if (best_clusters.size() == 1) {
            const int32_t best_lca = best_clusters[0].lca;
            for (uint32_t li : crossed_loops[size_t(vi)]) {
                NatLoop& nl = loops[li];
                ensure_loop_reach(nl);
                if (nl.can_reach_hdr[size_t(best_lca)])
                    continue;
                bool bad_l = false;
                for (uint32_t ub : ublks) {
                    if (nl.in_loop[ub]) {
                        bad_l = true;
                        break;
                    }
                    if (!dom.dominates(best_lca, int32_t(ub)) && nl.after_reach[ub]) {
                        bad_l = true;
                        break;
                    }
                }
                if (!bad_l)
                    best_exited.push_back(li);
            }
        } else {
            best_exited.push_back(best_li);
        }
        if (best_exited.empty())
            continue;

        // Verify and collect the DAG for every cluster (for 2-cluster, pure_immut_root guarantees
        // zero dynamic leaves).
        const size_t max_new_ops = pure_immut_root ? 32u : (id_words(rid) == 2u ? 8u : 6u);
        std::vector<std::vector<uint32_t>> cl_dags(best_clusters.size());
        std::vector<uint32_t> all_leaves;
        bool all_ok = true;
        for (size_t ci = 0; ci < best_clusters.size() && all_ok; ci++) {
            const uint32_t tgt_lca = uint32_t(best_clusters[ci].lca);
            const auto& cmap = blk_clone_map[tgt_lca];
            std::vector<uint32_t>& dag_ids = cl_dags[ci];
            std::vector<uint32_t> leaf_ids;
            ++dag_epoch;
            bool ok = true;

            auto collect_dag = [&](auto&& self, uint32_t id, int depth) -> void {
                if (!ok || dag_stamp[id] == dag_epoch || cmap.count(id))
                    return;
                if (dag_ids.size() >= max_new_ops) {
                    ok = false;
                    return;
                }
                const InstWord& node = binsts[size_t(def_blk[id])][def_pos[id]];
                if (!is_rematable_inst(node) || (node.op() == spv::OpFunctionCall && best_clusters.size() > 1u)) {
                    ok = false;
                    return;
                }
                for_each_id_operand(node.op(), node.wc(), [&](uint32_t k) {
                    if (!ok)
                        return;
                    const uint32_t a = node.w[k];
                    if (a >= cur_b || def_blk[a] < 0 || cmap.count(a) || dag_stamp[a] == dag_epoch)
                        return;
                    if (a != rid && is_entry_root_table_base_shift(a))
                        return;
                    // Expand pure immutable-root sub-DAGs to globals/constants; stop at already-live
                    // dynamic leaves.
                    if (!is_immut_expr[a] && a != rid && live_at_loops(a, best_exited)) {
                        if (leaf_stamp[a] != dag_epoch) {
                            leaf_stamp[a] = dag_epoch;
                            leaf_ids.push_back(a);
                        }
                        return;
                    }
                    if (depth >= 12 || a == rid) {
                        ok = false;
                        return;
                    }
                    self(self, a, depth + 1);
                });
                if (ok && dag_stamp[id] != dag_epoch) {
                    dag_stamp[id] = dag_epoch;
                    dag_ids.push_back(id);
                }
            };
            collect_dag(collect_dag, rid, 0);
            if (!ok || !dag_ssbo_safe_at(dag_ids, tgt_lca)) {
                all_ok = false;
                break;
            }
            uint32_t ext_leaf_words = 0;
            const uint64_t* lca_live = &live_in[size_t(tgt_lca) * nw];
            for (uint32_t lf : leaf_ids) {
                const int32_t lvi = vid_of[lf];
                if (lvi < 0 || !bit_get(lca_live, uint32_t(lvi)))
                    ext_leaf_words += id_words(lf);
            }
            const uint32_t max_ext_words =
                (best_li < nloops && loop_live_cnt[best_li] < kHighPressureLoopLive) ? 0u : id_words(rid);
            if (ext_leaf_words > max_ext_words) {
                all_ok = false;
                break;
            }
            for (uint32_t lf : leaf_ids)
                all_leaves.push_back(lf);
        }
        if (!all_ok)
            continue;

        for (uint32_t lf : all_leaves)
            pinned[lf] = 1;

        for (size_t ci = 0; ci < best_clusters.size(); ci++) {
            const uint32_t tgt_lca = uint32_t(best_clusters[ci].lca);
            const uint32_t new_root =
                clone_dag_into_block(tgt_lca, cl_dags[ci], rid, blk_clone_map, blk_cloned_insts, blk_cloned_roots);
            rewrite_cluster_uses(best_clusters[ci].ubs, new_root, umap);
        }
        fn_changed = true;
    }

    if (fn_changed)
        finalize_cloned_insts(blk_cloned_insts);
    return fn_changed;
}

// Bit projections can be recomputed from an already-live value, even when its origin is mutable.
bool LiveRangeShortener::is_nonloop_eligible_root(uint32_t id) const {
    if (is_immut_expr[id])
        return true;
    if (def_blk[id] < 0 || ms.deco_any[id])
        return false;
    switch (binsts[size_t(def_blk[id])][def_pos[id]].op()) {
    case spv::OpBitcast:
    case spv::OpCompositeExtract:
    case spv::OpUConvert:
    case spv::OpShiftRightLogical:
    case spv::OpBitwiseAnd:
    case spv::OpBitFieldUExtract:
        return true;
    default:
        return false;
    }
}

void LiveRangeShortener::cluster_nonloop_targets(uint32_t db,
                                                 std::unordered_map<uint32_t, std::vector<uint32_t>>& lifted_groups,
                                                 const std::vector<uint32_t>& crossed_hot,
                                                 const std::vector<int32_t>& crossed_hot_rpo,
                                                 std::vector<TargetCluster>& clusters) const {
    // First try 1-cluster single dominating LCA across all lifted targets (handles 10..40 late uses).
    int32_t all_lca = -1;
    for (const auto& [t, _] : lifted_groups)
        all_lca = dom_lca(all_lca, int32_t(t));
    if (all_lca >= 0 && all_lca != int32_t(db) && dom.dominates(int32_t(db), all_lca)) {
        while (all_lca != int32_t(db) && loop_depth[size_t(all_lca)] > loop_depth[db])
            all_lca = dom.idom[size_t(all_lca)];
        if (all_lca != int32_t(db)) {
            const int32_t lca_rpo = dom.rpo_num[size_t(all_lca)];
            bool kills_hot = false;
            for (size_t hi = 0; hi < crossed_hot.size() && crossed_hot_rpo[hi] < lca_rpo; hi++) {
                if (!dom.dominates(all_lca, int32_t(crossed_hot[hi]))) {
                    kills_hot = true;
                    break;
                }
            }
            if (kills_hot) {
                TargetCluster cl{uint32_t(all_lca), {}};
                for (auto& [_, gubs] : lifted_groups)
                    cl.ubs.insert(cl.ubs.end(), gubs.begin(), gubs.end());
                clusters.push_back(std::move(cl));
                return;
            }
        }
    }

    // Otherwise collapse lifted targets by dominance when no crossed hot block sits between them
    // (binary search on sorted crossed_hot_rpo + early abort as soon as clusters > kMaxNonLoopClusters).
    std::vector<uint32_t> tgts;
    tgts.reserve(lifted_groups.size());
    for (const auto& [t, _] : lifted_groups)
        tgts.push_back(t);
    std::sort(tgts.begin(), tgts.end(), [&](uint32_t a, uint32_t b) { return dom.rpo_num[a] < dom.rpo_num[b]; });
    for (uint32_t t : tgts) {
        const int32_t t_rpo = dom.rpo_num[t];
        int32_t merge_into = -1;
        for (size_t ci = clusters.size(); ci--;) {
            const uint32_t rt = clusters[ci].tgt;
            if (!dom.dominates(int32_t(rt), int32_t(t)))
                continue;
            auto it = std::upper_bound(crossed_hot_rpo.begin(), crossed_hot_rpo.end(), dom.rpo_num[rt]);
            const bool has_hot_between = (it != crossed_hot_rpo.end() && *it <= t_rpo);
            if (!has_hot_between) {
                merge_into = int32_t(ci);
                break;
            }
        }
        auto& gubs = lifted_groups[t];
        if (merge_into >= 0) {
            auto& dst_u = clusters[size_t(merge_into)].ubs;
            dst_u.insert(dst_u.end(), gubs.begin(), gubs.end());
        } else {
            clusters.push_back({t, std::move(gubs)});
            if (clusters.size() > kMaxNonLoopClusters) {
                clusters.clear();
                return;
            }
        }
    }
}

// 8d-3: Rematerialization at high-pressure block boundaries.
// Relieves Uniform Register (UR) and VGPR spilling across straight-line/diamond high-pressure blocks
// by cloning immutable expressions or bit operations on already-live inputs near uses, deduplicated per
// target block and never cloned into deeper loops.
bool LiveRangeShortener::run_nonloop_hot_remat() {
    std::vector<uint32_t> hot_blks;
    std::vector<uint64_t> any_hot_live(nw, 0);
    for (uint32_t b : dom.order) {
        const uint64_t* lb = &live_in[size_t(b) * nw];
        uint32_t tot = 0, iw_sum = 0;
        for (size_t w = 0; w < nw; w++) {
            uint64_t bits = lb[w];
            tot += uint32_t(__builtin_popcountll(bits));
            while (bits) {
                const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const uint32_t vi = uint32_t((w << 6) + tz);
                if (vi < n_xblk && is_immut_expr[id_of_vid[vi]])
                    iw_sum += id_words(id_of_vid[vi]);
            }
        }
        if (tot >= ms.hot_tot_thr || iw_sum >= kHotUrWords) {
            hot_blks.push_back(b);
            for (size_t w = 0; w < nw; w++)
                any_hot_live[w] |= lb[w];
        }
    }
    if (hot_blks.empty())
        return false;

    std::vector<uint8_t> eligible(cur_b, 0);
    for (uint32_t rid : def_order) {
        if (is_nonloop_eligible_root(rid))
            eligible[rid] = 1;
    }
    auto uses_by_blk = collect_cross_block_uses(&eligible);

    std::vector<std::unordered_map<uint32_t, uint32_t>> blk_clone_map(nb);
    std::vector<std::vector<InstWord>> blk_cloned_insts(nb);
    std::vector<std::unordered_set<uint32_t>> blk_cloned_roots(nb);
    std::vector<uint32_t> dag_stamp(cur_b, 0);
    uint32_t dag_epoch = 0;
    bool fn_changed = false;

    for (size_t di = def_order.size(); di--;) {
        const uint32_t rid = def_order[di];
        const int32_t vi = vid_of[rid];
        if (vi < 0 || !eligible[rid] || has_unreach_use[rid] || !bit_get(any_hot_live.data(), uint32_t(vi)) ||
            is_entry_root_table_base_shift(rid))
            continue;
        const uint32_t db = uint32_t(def_blk[rid]);
        const InstWord& root_iw = binsts[db][def_pos[rid]];
        if (!is_rematable_inst(root_iw))
            continue;
        auto& umap = uses_by_blk[rid];
        if (umap.empty())
            continue;

        // Lift every cross-block use up to loop_depth <= loop_depth[db] before scanning hot blocks.
        std::unordered_map<uint32_t, std::vector<uint32_t>> lifted_groups;
        for (const auto& [ub, _] : umap) {
            uint32_t t = ub;
            while (t != db && loop_depth[t] > loop_depth[db])
                t = uint32_t(dom.idom[t]);
            if (t != db && dom.dominates(int32_t(db), int32_t(t)))
                lifted_groups[t].push_back(ub);
        }
        if (lifted_groups.empty())
            continue;

        // Collect hot blocks (already sorted by RPO!) that `rid` is strictly live-through.
        std::vector<uint32_t> crossed_hot;
        std::vector<int32_t> crossed_hot_rpo;
        for (uint32_t hb : hot_blks) {
            if (hb != db && bit_get(&live_in[size_t(hb) * nw], uint32_t(vi)) && !umap.count(hb)) {
                crossed_hot.push_back(hb);
                crossed_hot_rpo.push_back(dom.rpo_num[hb]);
            }
        }
        if (crossed_hot.empty())
            continue;

        std::vector<TargetCluster> clusters;
        cluster_nonloop_targets(db, lifted_groups, crossed_hot, crossed_hot_rpo, clusters);
        if (clusters.empty())
            continue;

        // Collect pure immutable-root DAG (0 dynamic leaves) with bounded size budget.
        const size_t max_new_ops = clusters.size() == 1u ? 32u : (clusters.size() <= 4u ? 16u : 8u);
        std::vector<uint32_t> base_dag;
        ++dag_epoch;
        bool ok = true;
        auto collect_immut_dag = [&](auto&& self, uint32_t id, int depth) -> void {
            if (!ok || dag_stamp[id] == dag_epoch)
                return;
            if (base_dag.size() >= max_new_ops || depth > 12) {
                ok = false;
                return;
            }
            const InstWord& node = binsts[size_t(def_blk[id])][def_pos[id]];
            if (!is_rematable_inst(node) || (node.op() == spv::OpFunctionCall && clusters.size() > 1u)) {
                ok = false;
                return;
            }
            for_each_id_operand(node.op(), node.wc(), [&](uint32_t k) {
                if (!ok)
                    return;
                const uint32_t a = node.w[k];
                if (a >= cur_b || def_blk[a] < 0 || dag_stamp[a] == dag_epoch)
                    return;
                if (a != rid && is_entry_root_table_base_shift(a))
                    return;
                if (!is_immut_expr[a] || a == rid) {
                    ok = false;
                    return;
                }
                self(self, a, depth + 1);
            });
            if (ok && dag_stamp[id] != dag_epoch) {
                dag_stamp[id] = dag_epoch;
                base_dag.push_back(id);
            }
        };
        if (is_immut_expr[rid]) {
            collect_immut_dag(collect_immut_dag, rid, 0);
        } else {
            auto available_at_targets = [&](uint32_t a) {
                if (a >= cur_b)
                    return false; // An earlier rewrite introduced an ID absent from this snapshot.
                if (def_blk[a] < 0)
                    return a < ms.base_id_ty.size() && ms.base_id_ty[a] != 0; // Constant or global variable.
                const int32_t vi_a = vid_of[a];
                return vi_a >= 0 && std::all_of(clusters.begin(), clusters.end(), [&](const TargetCluster& cl) {
                           return bit_get(&live_in[size_t(cl.tgt) * nw], uint32_t(vi_a));
                       });
            };
            auto collect_avail_dag = [&](auto&& self, uint32_t id, int depth) -> void {
                if (!ok || dag_stamp[id] == dag_epoch)
                    return;
                if (base_dag.size() >= 8u || depth > 4) {
                    ok = false;
                    return;
                }
                const InstWord& node = binsts[size_t(def_blk[id])][def_pos[id]];
                if (!is_rematable_inst(node) || (node.op() == spv::OpFunctionCall && clusters.size() > 1u)) {
                    ok = false;
                    return;
                }
                for_each_id_operand(node.op(), node.wc(), [&](uint32_t k) {
                    if (!ok)
                        return;
                    const uint32_t a = node.w[k];
                    if (a >= cur_b) {
                        ok = false;
                        return;
                    }
                    if (available_at_targets(a) || dag_stamp[a] == dag_epoch ||
                        (a != rid && is_entry_root_table_base_shift(a)))
                        return;
                    if (def_blk[a] < 0 || a == rid) {
                        ok = false;
                        return;
                    }
                    self(self, a, depth + 1);
                });
                if (ok && dag_stamp[id] != dag_epoch) {
                    dag_stamp[id] = dag_epoch;
                    base_dag.push_back(id);
                }
            };
            collect_avail_dag(collect_avail_dag, rid, 0);
        }
        if (!ok || base_dag.empty())
            continue;
        if (ms.any_ssbo_var) {
            bool has_psb_load = false;
            for (uint32_t id : base_dag) {
                const InstWord& niw = binsts[size_t(def_blk[id])][def_pos[id]];
                if (niw.op() == spv::OpLoad && niw.wc() >= 4 && niw.w[3] < cur_b && is_psb_ptr[niw.w[3]])
                    has_psb_load = true;
            }
            if (has_psb_load && clusters.size() > 2u)
                continue;
            bool ssbo_ok = true;
            for (const TargetCluster& cl : clusters) {
                if (!dag_ssbo_safe_at(base_dag, cl.tgt)) {
                    ssbo_ok = false;
                    break;
                }
            }
            if (!ssbo_ok)
                continue;
        }

        for (const TargetCluster& cl : clusters) {
            const uint32_t new_root =
                clone_dag_into_block(cl.tgt, base_dag, rid, blk_clone_map, blk_cloned_insts, blk_cloned_roots);
            rewrite_cluster_uses(cl.ubs, new_root, umap);
        }
        fn_changed = true;
    }

    if (fn_changed)
        finalize_cloned_insts(blk_cloned_insts);
    return fn_changed;
}

bool LiveRangeShortener::is_entry_root_table_base_shift(uint32_t id) const {
    if (dom.order.empty() || id >= cur_b || def_blk[id] != int32_t(dom.order[0]))
        return false;
    const InstWord& shr = binsts[size_t(def_blk[id])][def_pos[id]];
    if (shr.op() != spv::OpShiftRightLogical || shr.wc() != 5)
        return false;
    const uint32_t masked = shr.w[3];
    const uint32_t shift_amt = shr.w[4];
    if (masked >= cur_b || def_blk[masked] != def_blk[id] || shift_amt >= cur_b || def_blk[shift_amt] >= 0)
        return false;
    const InstWord& band = binsts[size_t(def_blk[masked])][def_pos[masked]];
    if (band.op() != spv::OpBitwiseAnd || band.wc() != 5)
        return false;
    const uint32_t loaded = band.w[3];
    const uint32_t mask_c = band.w[4];
    if (loaded >= cur_b || def_blk[loaded] != def_blk[id] || mask_c >= cur_b || def_blk[mask_c] >= 0)
        return false;
    const InstWord& ld = binsts[size_t(def_blk[loaded])][def_pos[loaded]];
    if (ld.op() != spv::OpLoad || ld.wc() < 4)
        return false;
    const uint32_t ptr = ld.w[3];
    if (ptr >= cur_b || def_blk[ptr] != def_blk[id])
        return false;
    const InstWord& ac = binsts[size_t(def_blk[ptr])][def_pos[ptr]];
    if ((ac.op() != spv::OpAccessChain && ac.op() != OpInBoundsAccessChain) || ac.wc() < 4)
        return false;
    const uint32_t base_var = ac.w[3];
    const uint32_t pty = base_var < ms.id_ty.size() ? ms.id_ty[base_var] : 0u;
    return pty < ms.ptr_ty_sc.size() && ms.ptr_ty_sc[pty] == spv::PushConstant;
}

bool LiveRangeShortener::is_dyn_immut_load_root(uint32_t id) const {
    if (def_blk[id] < 0 || ms.deco_any[id])
        return false;
    const InstWord& iw = binsts[size_t(def_blk[id])][def_pos[id]];
    if (is_immut_load(iw))
        return true;
    const uint16_t op = iw.op();
    if (op == spv::OpBitcast || op == spv::OpUConvert || op == OpSConvert || op == OpFConvert ||
        op == spv::OpCompositeExtract || op == spv::OpBitFieldUExtract || op == spv::OpShiftRightLogical ||
        op == spv::OpBitwiseAnd) {
        if (iw.wc() >= 4) {
            const uint32_t src = iw.w[3];
            if (src < cur_b && def_blk[src] >= 0 && is_immut_load(binsts[size_t(def_blk[src])][def_pos[src]]))
                return true;
        }
    }
    return false;
}

void LiveRangeShortener::cluster_unif_targets(uint32_t db, std::vector<uint32_t>& tgts,
                                              const std::vector<uint32_t>& crossed_hot,
                                              const std::vector<int32_t>& crossed_hot_rpo, size_t max_clusters,
                                              std::vector<TargetCluster>& clusters) const {
    auto cluster_may_live_at = [&](const TargetCluster& cl, uint32_t hb) -> bool {
        // A cluster whose only use block is cl.tgt itself never escapes cl.tgt, so it kills rid at
        // every hot block (including loop-backedge hot blocks dominated by cl.tgt!).
        if (cl.ubs.size() == 1u && cl.ubs[0] == cl.tgt)
            return false;
        return hb != cl.tgt && dom.dominates(int32_t(cl.tgt), int32_t(hb));
    };

    int32_t all_lca = -1;
    for (uint32_t t : tgts)
        all_lca = dom_lca(all_lca, int32_t(t));
    bool lca_kills_hot = false;
    bool lca_leaves_dom_hot = false;
    if (all_lca >= 0 && all_lca != int32_t(db) && dom.dominates(int32_t(db), all_lca)) {
        const TargetCluster lca_cl{uint32_t(all_lca), tgts};
        for (uint32_t hb : crossed_hot) {
            if (cluster_may_live_at(lca_cl, hb))
                lca_leaves_dom_hot = true;
            else
                lca_kills_hot = true;
        }
    }

    if (lca_kills_hot && !lca_leaves_dom_hot) {
        clusters.push_back({uint32_t(all_lca), tgts});
        return;
    }

    std::sort(tgts.begin(), tgts.end(), [&](uint32_t a, uint32_t b) { return dom.rpo_num[a] < dom.rpo_num[b]; });
    bool too_many = false;
    for (uint32_t t : tgts) {
        const int32_t t_rpo = dom.rpo_num[t];
        int32_t merge_into = -1;
        for (size_t ci = clusters.size(); ci--;) {
            const uint32_t rt = clusters[ci].tgt;
            if (!dom.dominates(int32_t(rt), int32_t(t)))
                continue;
            auto it = std::upper_bound(crossed_hot_rpo.begin(), crossed_hot_rpo.end(), dom.rpo_num[rt]);
            const bool has_hot_between = (it != crossed_hot_rpo.end() && *it <= t_rpo);
            if (!has_hot_between) {
                merge_into = int32_t(ci);
                break;
            }
        }
        if (merge_into >= 0) {
            clusters[size_t(merge_into)].ubs.push_back(t);
        } else {
            clusters.push_back({t, {t}});
            if (clusters.size() > max_clusters) {
                too_many = true;
                break;
            }
        }
    }
    bool any_hot_relieved = false;
    if (!too_many && !clusters.empty()) {
        for (uint32_t hb : crossed_hot) {
            bool still_live = false;
            for (const TargetCluster& cl : clusters) {
                if (cluster_may_live_at(cl, hb)) {
                    still_live = true;
                    break;
                }
            }
            if (!still_live) {
                any_hot_relieved = true;
                break;
            }
        }
    }
    if (too_many || !any_hot_relieved) {
        clusters.clear();
        if (lca_kills_hot)
            clusters.push_back({uint32_t(all_lca), tgts});
    }
}

// 8d-4: Pressure-gated sinking/rematerialization of Uniform, PushConstant, UniformConstant, read-only Private,
// and hazard-free NonWritable StorageBuffer loads (plus zero-extra-live-in cheap divergent ALU ops such as
// undecorated FP arithmetic, UnpackHalf2x16, Select, and integer/bit ops) into high-pressure blocks and loops.
bool LiveRangeShortener::run_uniform_loop_remat() {
    // 0 = ineligible, 1 = uniform / immutable / dynamic-indexed load, 2 = cheap divergent ALU
    std::vector<uint8_t> is_unif_cand(cur_b, 0);
    for (uint32_t rid : def_order) {
        if (vid_of[rid] < 0 || has_unreach_use[rid] || ms.deco_any[rid] || is_entry_root_table_base_shift(rid))
            continue;
        const InstWord& iw = binsts[size_t(def_blk[rid])][def_pos[rid]];
        const bool is_fmt_meta_call =
            iw.op() == spv::OpFunctionCall && ms.fmt_meta_fn_id && iw.wc() == 5 && iw.w[3] == ms.fmt_meta_fn_id;
        if ((iw.op() == spv::OpFunctionCall && !is_fmt_meta_call) || !is_rematable_inst(iw))
            continue;
        if (is_immut_expr[rid] || is_dyn_immut_load_root(rid))
            is_unif_cand[rid] = 1;
        else
            is_unif_cand[rid] = 2;
    }

    std::vector<uint32_t> hot_blks;
    std::vector<uint64_t> any_hot_live(nw, 0);
    for (uint32_t b : dom.order) {
        const uint64_t* lb = &live_in[size_t(b) * nw];
        uint32_t tot_dw = 0, unif_dw = 0;
        for (size_t w = 0; w < nw; w++) {
            uint64_t bits = lb[w];
            while (bits) {
                const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const uint32_t vi = uint32_t((w << 6) + tz);
                if (vi < n_xblk) {
                    const uint32_t rid = id_of_vid[vi];
                    const uint32_t dw = id_words(rid);
                    tot_dw += dw;
                    if (is_unif_cand[rid] == 1)
                        unif_dw += dw;
                }
            }
        }
        if (tot_dw >= ms.hot_loop_tot_thr || unif_dw >= kHotUrLoopWords || blk_peak_dw[b] >= ms.hot_peak_thr) {
            hot_blks.push_back(b);
            for (size_t w = 0; w < nw; w++)
                any_hot_live[w] |= lb[w];
        }
    }
    if (hot_blks.empty())
        return false;

    auto uses_by_blk = collect_cross_block_uses(&is_unif_cand);

    std::vector<std::unordered_map<uint32_t, uint32_t>> blk_clone_map(nb);
    std::vector<std::vector<InstWord>> blk_cloned_insts(nb);
    std::vector<std::unordered_set<uint32_t>> blk_cloned_roots(nb);
    std::vector<uint8_t> pinned(cur_b, 0);
    std::vector<uint32_t> dag_stamp(cur_b, 0), leaf_stamp(cur_b, 0);
    uint32_t dag_epoch = 0;
    bool fn_changed = false;

    for (size_t di = def_order.size(); di--;) {
        const uint32_t rid = def_order[di];
        const int32_t vi = vid_of[rid];
        if (vi < 0 || !is_unif_cand[rid] || pinned[rid] || !bit_get(any_hot_live.data(), uint32_t(vi)))
            continue;
        const uint32_t db = uint32_t(def_blk[rid]);
        auto& umap = uses_by_blk[rid];
        if (umap.empty())
            continue;

        std::vector<uint32_t> tgts;
        tgts.reserve(umap.size());
        for (const auto& [ub, _] : umap) {
            if (ub != db && dom.dominates(int32_t(db), int32_t(ub)))
                tgts.push_back(ub);
        }
        if (tgts.empty())
            continue;

        std::vector<uint32_t> crossed_hot;
        std::vector<int32_t> crossed_hot_rpo;
        for (uint32_t hb : hot_blks) {
            if (hb != db && bit_get(&live_in[size_t(hb) * nw], uint32_t(vi))) {
                crossed_hot.push_back(hb);
                crossed_hot_rpo.push_back(dom.rpo_num[hb]);
            }
        }
        if (crossed_hot.empty())
            continue;

        const bool pure_immut = is_immut_expr[rid] != 0;
        const bool div_alu_cand = is_unif_cand[rid] == 2;
        const uint16_t rop = binsts[db][def_pos[rid]].op();
        const bool zero_cost_alias = (rop == spv::OpBitcast || rop == spv::OpCompositeExtract);
        const bool is_fmt_meta_root = rop == spv::OpFunctionCall;
        const size_t max_clusters =
            is_fmt_meta_root ? 4u : (pure_immut ? 16u : (div_alu_cand ? (zero_cost_alias ? 10u : 6u) : 6u));

        std::vector<TargetCluster> clusters;
        cluster_unif_targets(db, tgts, crossed_hot, crossed_hot_rpo, max_clusters, clusters);
        if (clusters.empty())
            continue;

        std::vector<uint32_t> base_dag;
        std::vector<uint32_t> leaf_ids;
        ++dag_epoch;
        bool ok = true;
        if (pure_immut) {
            const size_t max_new_ops =
                clusters.size() == 1u ? 36u : (clusters.size() <= 4u ? 20u : (clusters.size() <= 8u ? 12u : 4u));
            auto collect_immut_dag = [&](auto&& self, uint32_t id, int depth) -> void {
                if (!ok || dag_stamp[id] == dag_epoch)
                    return;
                if (base_dag.size() >= max_new_ops || depth > 18) {
                    ok = false;
                    return;
                }
                const InstWord& node = binsts[size_t(def_blk[id])][def_pos[id]];
                const bool ok_call = node.op() == spv::OpFunctionCall && ms.fmt_meta_fn_id && node.wc() == 5 &&
                                     node.w[3] == ms.fmt_meta_fn_id && clusters.size() <= 4u;
                if (!is_rematable_inst(node) || (node.op() == spv::OpFunctionCall && !ok_call)) {
                    ok = false;
                    return;
                }
                for_each_id_operand(node.op(), node.wc(), [&](uint32_t k) {
                    if (!ok)
                        return;
                    const uint32_t a = node.w[k];
                    if (a >= cur_b || def_blk[a] < 0 || dag_stamp[a] == dag_epoch)
                        return;
                    if (a != rid && is_entry_root_table_base_shift(a))
                        return;
                    if (!is_immut_expr[a] || a == rid) {
                        ok = false;
                        return;
                    }
                    self(self, a, depth + 1);
                });
                if (ok && dag_stamp[id] != dag_epoch) {
                    dag_stamp[id] = dag_epoch;
                    base_dag.push_back(id);
                }
            };
            collect_immut_dag(collect_immut_dag, rid, 0);
        } else {
            const size_t max_new_ops = div_alu_cand ? (clusters.size() == 1u ? 10u : 6u) : 40u;
            auto leaf_live_everywhere = [&](uint32_t a) -> bool {
                if (a >= cur_b || def_blk[a] < 0)
                    return true;
                const int32_t vi_a = vid_of[a];
                if (vi_a < 0)
                    return false;
                for (const TargetCluster& cl : clusters) {
                    if (def_blk[a] == int32_t(cl.tgt) || !dom.dominates(def_blk[a], int32_t(cl.tgt)))
                        return false;
                    if (!bit_get(&live_in[size_t(cl.tgt) * nw], uint32_t(vi_a)))
                        return false;
                }
                return true;
            };
            auto collect_dyn_dag = [&](auto&& self, uint32_t id, int depth) -> void {
                if (!ok || dag_stamp[id] == dag_epoch)
                    return;
                if (base_dag.size() >= max_new_ops || depth > 18) {
                    ok = false;
                    return;
                }
                const InstWord& node = binsts[size_t(def_blk[id])][def_pos[id]];
                if (!is_rematable_inst(node) || node.op() == spv::OpFunctionCall) {
                    ok = false;
                    return;
                }
                for_each_id_operand(node.op(), node.wc(), [&](uint32_t k) {
                    if (!ok)
                        return;
                    const uint32_t a = node.w[k];
                    if (a >= cur_b || def_blk[a] < 0 || dag_stamp[a] == dag_epoch)
                        return;
                    if (a == rid) {
                        ok = false;
                        return;
                    }
                    if (is_entry_root_table_base_shift(a))
                        return;
                    if (leaf_live_everywhere(a)) {
                        if (leaf_stamp[a] != dag_epoch) {
                            leaf_stamp[a] = dag_epoch;
                            leaf_ids.push_back(a);
                        }
                        return;
                    }
                    self(self, a, depth + 1);
                });
                if (ok && dag_stamp[id] != dag_epoch) {
                    dag_stamp[id] = dag_epoch;
                    base_dag.push_back(id);
                }
            };
            collect_dyn_dag(collect_dyn_dag, rid, 0);
        }
        if (!ok || base_dag.empty())
            continue;

        if (ms.any_ssbo_var) {
            bool has_psb_load = false;
            for (uint32_t id : base_dag) {
                const int32_t idb = def_blk[id];
                if (idb < 0)
                    continue;
                const InstWord& iw = binsts[size_t(idb)][def_pos[id]];
                if (iw.op() == spv::OpLoad && iw.wc() >= 4 && iw.w[3] < cur_b && is_psb_ptr[iw.w[3]])
                    has_psb_load = true;
            }
            if (has_psb_load && clusters.size() > 2u)
                continue;
            bool ssbo_ok = true;
            for (const TargetCluster& cl : clusters) {
                if (!dag_ssbo_safe_at(base_dag, cl.tgt)) {
                    ssbo_ok = false;
                    break;
                }
                // Never clone a NonWritable StorageBuffer (VMEM) load into a deeper loop than its def.
                for (uint32_t id : base_dag) {
                    const int32_t idb = def_blk[id];
                    if (idb < 0)
                        continue;
                    const InstWord& iw = binsts[size_t(idb)][def_pos[id]];
                    if (iw.op() == spv::OpLoad && iw.wc() >= 4 && iw.w[3] < cur_b && is_ssbo_ptr[iw.w[3]] &&
                        loop_depth[cl.tgt] > loop_depth[size_t(idb)]) {
                        ssbo_ok = false;
                        break;
                    }
                }
                if (!ssbo_ok)
                    break;
            }
            if (!ssbo_ok)
                continue;
        }

        for (uint32_t lf : leaf_ids)
            pinned[lf] = 1;

        for (const TargetCluster& cl : clusters) {
            const uint32_t new_root =
                clone_dag_into_block(cl.tgt, base_dag, rid, blk_clone_map, blk_cloned_insts, blk_cloned_roots);
            rewrite_cluster_uses(cl.ubs, new_root, umap);
        }
        fn_changed = true;
    }

    if (fn_changed)
        finalize_cloned_insts(blk_cloned_insts);
    return fn_changed;
}

} // namespace xlat::ir::spv_opt::live_range_detail
