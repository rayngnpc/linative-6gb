// Pairwise SESE alignment, aligned skeleton construction, and guarded glue discovery for pass_reroll.
#include "pass_reroll_internal.h"

#include <algorithm>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::reroll_detail {

bool align_pair_sese(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& ipdom, const SeseCand& A,
                     const SeseCand& B, PairAlign& out) {
    out = {};
    const uint32_t Na = uint32_t(A.blocks.size()), Nb = uint32_t(B.blocks.size());
    if (Na == 0 || Nb == 0)
        return false;
    const uint32_t diff = (Na > Nb) ? (Na - Nb) : (Nb - Na);
    if (diff > std::max<uint32_t>(20u, std::min(Na, Nb) / 4u))
        return false;

    auto loc_of = [](const SeseCand& R, BlockId s) -> uint32_t {
        if (s == R.X)
            return kNo;
        auto it = R.loc.find(s);
        return (it == R.loc.end()) ? 0xfffffffeu : it->second;
    };

    std::vector<uint32_t> map_a2b(Na, kNo), map_b2a(Nb, kNo);
    std::vector<uint8_t> done_a(Na, 0), done_b(Nb, 0);
    std::vector<uint8_t> in_sub_a(Na, 0), in_sub_b(Nb, 0);
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> pq;

    auto try_map = [&](uint32_t a, uint32_t b) -> bool {
        if (a == kNo && b == kNo)
            return true;
        if (a == kNo || b == kNo || a >= Na || b >= Nb)
            return false;
        if (in_sub_a[a] || in_sub_b[b])
            return false;
        if (map_a2b[a] != kNo)
            return map_a2b[a] == b;
        if (map_b2a[b] != kNo)
            return false;
        map_a2b[a] = b;
        map_b2a[b] = a;
        pq.push(a);
        return true;
    };
    auto can_map = [&](uint32_t a, uint32_t b) -> bool {
        if (a == kNo && b == kNo)
            return true;
        if (a == kNo || b == kNo || a >= Na || b >= Nb)
            return false;
        if (in_sub_a[a] || in_sub_b[b])
            return false;
        if (map_a2b[a] != kNo)
            return map_a2b[a] == b;
        return map_b2a[b] == kNo;
    };

    auto sim_score = [&](uint32_t a, uint32_t b) -> int {
        if (a == kNo && b == kNo)
            return 20;
        if (a == kNo || b == kNo || a >= Na || b >= Nb)
            return -100;
        const BlockId ba = A.blocks[a], bb = B.blocks[b];
        const IrInst &ta = m.insts[m.blocks[ba].term], &tb = m.insts[m.blocks[bb].term];
        int sc = (ta.op == tb.op) ? 10 : -5;
        const size_t sza = A.body[a].size(), szb = B.body[b].size();
        const size_t d = (sza > szb) ? (sza - szb) : (szb - sza);
        if (d <= std::max<size_t>(4, std::min(sza, szb) / 3))
            sc += 5;
        if (g.blocks[ba].header != g.blocks[bb].header)
            sc -= 8;
        else if (g.blocks[ba].header)
            sc += 8;
        if ((m.blocks[ba].preds.size() == 1) == (m.blocks[bb].preds.size() == 1))
            sc += 3;
        // Penalize mapping a direct exit-to-X block onto an internal block.
        if (ta.op == Op::Branch && tb.op == Op::Branch) {
            if ((BlockId(ta.imm) == A.X) == (BlockId(tb.imm) == B.X))
                sc += 5;
            else
                sc -= 25;
        } else if (ta.op == Op::CondBranch && tb.op == Op::CondBranch) {
            const int xa = int(cbranch_taken(ta.imm) == A.X) + int(cbranch_fall(ta.imm) == A.X);
            const int xb = int(cbranch_taken(tb.imm) == B.X) + int(cbranch_fall(tb.imm) == B.X);
            if (xa == xb)
                sc += 3;
        }
        return sc;
    };

    struct SmallSub {
        uint32_t exit_bi; // kNo if R.X
        std::vector<uint32_t> bis;
    };

    // Collect a bounded 1-exit SESE inside R starting at `start_bi` and stopping at `target_bi` (or R.X if kNo).
    auto collect_bounded_sese = [&](const SeseCand& R, uint32_t start_bi, uint32_t target_bi, uint32_t max_blks,
                                    const std::vector<uint32_t>& r_map, const std::vector<uint8_t>& r_done,
                                    const std::vector<uint8_t>& r_in_sub, bool allow_multi_pred_entry,
                                    std::vector<uint32_t>& out_bis) -> bool {
        out_bis.clear();
        if (start_bi == kNo || start_bi >= R.blocks.size())
            return false;
        const BlockId h = R.blocks[start_bi];
        const BlockId tgt = (target_bi == kNo) ? R.X : R.blocks[target_bi];
        if (h == tgt)
            return false;
        std::vector<uint32_t> post;
        std::unordered_set<BlockId> vis;
        std::vector<std::pair<BlockId, uint32_t>> st;
        st.push_back({h, 0});
        vis.insert(h);
        while (!st.empty()) {
            auto [u, idx] = st.back();
            st.pop_back();
            if (idx == 0) {
                if (u != h && !g.dominates(h, u))
                    return false;
                if (post.size() + st.size() + 1 > max_blks)
                    return false;
            }
            const IrInst& tm = m.insts[m.blocks[u].term];
            BlockId s = kNo;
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
                if (s != tgt) {
                    const uint32_t sbi = loc_of(R, s);
                    if (sbi == kNo || sbi == 0xfffffffeu)
                        return false;
                    if (vis.insert(s).second)
                        st.push_back({s, 0});
                }
            } else {
                post.push_back(R.loc.at(u));
            }
        }
        if (post.empty() || post.size() > max_blks)
            return false;
        std::reverse(post.begin(), post.end());
        for (uint32_t bi : post) {
            if (r_map[bi] != kNo || r_in_sub[bi])
                return false;
            if (bi != start_bi && r_done[bi])
                return false;
            const BlockId b = R.blocks[bi];
            for (BlockId p : m.blocks[b].preds) {
                if (bi == start_bi && vis.count(p))
                    return false;
                if (bi != start_bi && !vis.count(p))
                    return false;
            }
        }
        if (!allow_multi_pred_entry && m.blocks[h].preds.size() != 1)
            return false;
        out_bis = std::move(post);
        return true;
    };

    // Extract small 1-exit SESE sub-regions along the immediate post-dominator chain of `start_bi`.
    auto collect_small_seses = [&](const SeseCand& R, uint32_t start_bi, const std::vector<uint32_t>& r_map,
                                   const std::vector<uint8_t>& r_in_sub) -> std::vector<SmallSub> {
        std::vector<SmallSub> res;
        const BlockId h = R.blocks[start_bi];
        uint32_t x = (h < ipdom.size()) ? ipdom[h] : kNo;
        const uint32_t max_sub_blks = std::min<uint32_t>(64u, std::max<uint32_t>(24u, uint32_t(R.blocks.size()) / 5u));
        for (int step = 0; step < 48 && x < m.blocks.size(); step++) {
            const uint32_t x_bi = loc_of(R, x);
            if (x_bi == 0xfffffffeu)
                break;
            std::vector<uint32_t> post;
            std::unordered_set<BlockId> vis;
            std::vector<std::pair<BlockId, uint32_t>> st;
            st.push_back({h, 0});
            vis.insert(h);
            bool ok = true;
            bool too_big = false;
            while (!st.empty()) {
                auto [u, idx] = st.back();
                st.pop_back();
                if (idx == 0) {
                    if (u != h && !g.dominates(h, u)) {
                        ok = false;
                        break;
                    }
                    if (post.size() + st.size() + 1 > max_sub_blks) {
                        ok = false;
                        too_big = true;
                        break;
                    }
                }
                const IrInst& tm = m.insts[m.blocks[u].term];
                BlockId s = kNo;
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
                    if (s != x) {
                        const uint32_t sbi = loc_of(R, s);
                        if (sbi == kNo || sbi == 0xfffffffeu) {
                            ok = false;
                            break;
                        }
                        if (vis.insert(s).second)
                            st.push_back({s, 0});
                    }
                } else {
                    post.push_back(R.loc.at(u));
                }
            }
            if (ok && !post.empty() && post.size() <= max_sub_blks) {
                std::reverse(post.begin(), post.end());
                for (uint32_t bi : post) {
                    if (bi != start_bi && (r_map[bi] != kNo || r_in_sub[bi])) {
                        ok = false;
                        break;
                    }
                    const BlockId b = R.blocks[bi];
                    for (BlockId p : m.blocks[b].preds) {
                        if (bi == start_bi && vis.count(p)) {
                            ok = false;
                            break;
                        }
                        if (bi != start_bi && !vis.count(p)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok)
                        break;
                }
                if (ok)
                    res.push_back({x_bi, std::move(post)});
            }
            if (too_big || x == R.X)
                break;
            const uint32_t nx = (x < ipdom.size()) ? ipdom[x] : kNo;
            if (nx == x)
                break;
            x = nx;
        }
        return res;
    };

    // Collect a small (<= 8 blocks) forward closure from `start_bi` stopping at any already-mapped block or R.X.
    auto collect_mapped_leaf = [&](const SeseCand& R, uint32_t start_bi, const std::vector<uint32_t>& r_map,
                                   const std::vector<uint8_t>& r_done, const std::vector<uint8_t>& r_in_sub,
                                   std::vector<uint32_t>& out_bis, std::vector<uint32_t>& out_exits) -> bool {
        out_bis.clear();
        out_exits.clear();
        const BlockId h = R.blocks[start_bi];
        std::vector<uint32_t> post;
        std::unordered_set<BlockId> vis;
        std::vector<std::pair<BlockId, uint32_t>> st;
        st.push_back({h, 0});
        vis.insert(h);
        while (!st.empty()) {
            auto [u, idx] = st.back();
            st.pop_back();
            if (idx == 0) {
                if (u != h && !g.dominates(h, u))
                    return false;
                if (post.size() + st.size() + 1 > 8u)
                    return false;
            }
            const IrInst& tm = m.insts[m.blocks[u].term];
            BlockId s = kNo;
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
                const uint32_t sbi = loc_of(R, s);
                if (sbi == 0xfffffffeu)
                    return false;
                if (sbi == kNo) {
                    if (std::find(out_exits.begin(), out_exits.end(), kNo) == out_exits.end())
                        out_exits.push_back(kNo);
                } else if (r_in_sub[sbi]) {
                    return false;
                } else if ((r_map[sbi] != kNo || r_done[sbi]) && s != h) {
                    if (std::find(out_exits.begin(), out_exits.end(), sbi) == out_exits.end())
                        out_exits.push_back(sbi);
                } else if (s == h) {
                    return false;
                } else if (vis.insert(s).second) {
                    st.push_back({s, 0});
                }
            } else {
                post.push_back(R.loc.at(u));
            }
        }
        if (post.empty())
            return false;
        std::reverse(post.begin(), post.end());
        for (uint32_t bi : post) {
            if (bi != start_bi && (r_map[bi] != kNo || r_done[bi] || r_in_sub[bi]))
                return false;
            const BlockId b = R.blocks[bi];
            for (BlockId p : m.blocks[b].preds) {
                if (bi == start_bi && vis.count(p))
                    return false;
                if (bi != start_bi && !vis.count(p))
                    return false;
            }
        }
        out_bis = std::move(post);
        return true;
    };

    struct RawNode {
        uint32_t sort_key = 0;
        bool is_sub = false;
        bool single_exit = false;
        uint32_t single_exit_a = kNo;
        uint32_t single_exit_b = kNo;
        uint32_t ua = kNo, ub = kNo;
        uint8_t inv = 0;
        std::vector<uint32_t> sub_a, sub_b;
    };
    std::vector<RawNode> raw;

    auto fail_al = [&]() -> bool {
        out.matched_nodes = uint32_t(raw.size());
        return false;
    };

    // Symmetric helper for asymmetric early-exit alignment: one copy branches to a small exit-only arm (<= 4 blocks
    // reaching R.X) and a main body, while the other copy branches through a small rejoin prefix (<= 4 blocks reaching
    // its main body) and the main body directly.
    auto try_asymmetric_early_exit = [&](uint32_t ua, uint32_t ub, bool a_has_exit) -> bool {
        const IrInst &ta = m.insts[m.blocks[A.blocks[ua]].term], &tb = m.insts[m.blocks[B.blocks[ub]].term];
        if (ta.op != Op::CondBranch || tb.op != Op::CondBranch)
            return false;
        const SeseCand &E = a_has_exit ? A : B, &D = a_has_exit ? B : A;
        const uint32_t ue = a_has_exit ? ua : ub, ud = a_has_exit ? ub : ua;
        auto &map_e = a_has_exit ? map_a2b : map_b2a, &map_d = a_has_exit ? map_b2a : map_a2b;
        auto &done_e = a_has_exit ? done_a : done_b, &done_d = a_has_exit ? done_b : done_a;
        auto &in_e = a_has_exit ? in_sub_a : in_sub_b, &in_d = a_has_exit ? in_sub_b : in_sub_a;
        const IrInst &te = a_has_exit ? ta : tb, &td = a_has_exit ? tb : ta;

        const uint32_t e_arr[2] = {loc_of(E, cbranch_taken(te.imm)), loc_of(E, cbranch_fall(te.imm))};
        const uint32_t d_arr[2] = {loc_of(D, cbranch_taken(td.imm)), loc_of(D, cbranch_fall(td.imm))};

        for (int ie = 0; ie < 2; ie++) {
            const uint32_t e_ex = e_arr[ie], e_body = e_arr[1 - ie];
            if (e_ex == kNo || e_ex <= ue || e_body == kNo || e_body <= ue)
                continue;
            std::vector<uint32_t> ex_bis;
            // Allow an exit-only arm of 1..4 blocks; a single exit-merge block may have other internal predecessors.
            if (!collect_bounded_sese(E, e_ex, kNo, 4u, map_e, done_e, in_e, /*allow_multi_pred_entry=*/true, ex_bis))
                continue;
            if (ex_bis.size() > 1 && m.blocks[E.blocks[e_ex]].preds.size() != 1)
                continue;
            for (int id = 0; id < 2; id++) {
                const uint32_t d_side = d_arr[id], d_body = d_arr[1 - id];
                if (d_side == kNo || d_body == kNo || d_body <= ud)
                    continue;
                const uint32_t body_a = a_has_exit ? e_body : d_body;
                const uint32_t body_b = a_has_exit ? d_body : e_body;
                if (!can_map(body_a, body_b))
                    continue;
                std::vector<uint32_t> side_bis;
                if (!collect_bounded_sese(D, d_side, d_body, 4u, map_d, done_d, in_d, /*allow_multi_pred_entry=*/false,
                                          side_bis))
                    continue;

                done_e[ue] = 1;
                done_d[ud] = 1;
                std::vector<uint32_t> d_sub{ud};
                for (uint32_t x : side_bis) {
                    done_d[x] = 1;
                    in_d[x] = 1;
                    d_sub.push_back(x);
                }
                if (!done_e[e_ex]) {
                    for (uint32_t x : ex_bis) {
                        done_e[x] = 1;
                        if (x != e_ex)
                            in_e[x] = 1;
                    }
                    if (a_has_exit) {
                        raw.push_back({e_ex * 2 + 1, true, true, kNo, kNo, e_ex, kNo, 0, ex_bis, {}});
                        out.sub_blks_a += uint32_t(ex_bis.size());
                    } else {
                        raw.push_back({Na * 2 + 2 + e_ex, true, true, kNo, kNo, kNo, e_ex, 0, {}, ex_bis});
                        out.sub_blks_b += uint32_t(ex_bis.size());
                    }
                }
                if (a_has_exit) {
                    raw.push_back({ua * 2 + 1, true, false, kNo, kNo, ua, ub, 0, {ua}, std::move(d_sub)});
                    out.sub_blks_a += 1;
                    out.sub_blks_b += uint32_t(raw.back().sub_b.size());
                } else {
                    raw.push_back({ua * 2 + 1, true, false, kNo, kNo, ua, ub, 0, std::move(d_sub), {ub}});
                    out.sub_blks_a += uint32_t(raw.back().sub_a.size());
                    out.sub_blks_b += 1;
                }
                try_map(body_a, body_b);
                return true;
            }
        }
        return false;
    };

    std::vector<uint32_t> deferred;
    try_map(0, 0);
    while (!pq.empty() || !deferred.empty()) {
        while (!pq.empty()) {
            const uint32_t ua = pq.top();
            pq.pop();
            if (done_a[ua] || in_sub_a[ua])
                continue;
            const uint32_t ub = map_a2b[ua];
            if (ub == kNo || done_b[ub] || in_sub_b[ub])
                return fail_al();

            auto same_dir = [&](uint32_t sa, uint32_t sb) -> bool {
                if (sa == kNo || sb == kNo)
                    return sa == sb;
                return (sa <= ua) == (sb <= ub);
            };
            auto has_succ_bi = [&](const SeseCand& R, uint32_t u_bi, uint32_t v_bi) -> bool {
                if (u_bi == kNo || v_bi == kNo || u_bi >= R.blocks.size() || v_bi >= R.blocks.size())
                    return false;
                const BlockId vb = R.blocks[v_bi];
                for (BlockId s : m.blocks[R.blocks[u_bi]].succs)
                    if (s == vb)
                        return true;
                return false;
            };
            const IrInst &ta = m.insts[m.blocks[A.blocks[ua]].term], &tb = m.insts[m.blocks[B.blocks[ub]].term];
            bool matched_single = false;
            if (ta.op == Op::Branch && tb.op == Op::Branch) {
                const uint32_t sa = loc_of(A, BlockId(ta.imm)), sb = loc_of(B, BlockId(tb.imm));
                if (can_map(sa, sb) && same_dir(sa, sb) && sim_score(sa, sb) >= 0) {
                    if (try_map(sa, sb)) {
                        done_a[ua] = 1;
                        done_b[ub] = 1;
                        raw.push_back({ua * 2 + 1, false, false, kNo, kNo, ua, ub, 0, {}, {}});
                        matched_single = true;
                    }
                }
            } else if (ta.op == Op::CondBranch && tb.op == Op::CondBranch) {
                const uint32_t ta0 = loc_of(A, cbranch_taken(ta.imm)), ta1 = loc_of(A, cbranch_fall(ta.imm));
                const uint32_t tb0 = loc_of(B, cbranch_taken(tb.imm)), tb1 = loc_of(B, cbranch_fall(tb.imm));
                const bool dir_ok = can_map(ta0, tb0) && can_map(ta1, tb1) && same_dir(ta0, tb0) &&
                                    same_dir(ta1, tb1) && ((ta0 == ta1) == (tb0 == tb1));
                const bool swp_ok = can_map(ta0, tb1) && can_map(ta1, tb0) && same_dir(ta0, tb1) &&
                                    same_dir(ta1, tb0) && ((ta0 == ta1) == (tb0 == tb1));
                // Preserve if-then triangle orientation so the short-circuit join maps to the join.
                const int tri_a = int(has_succ_bi(A, ta0, ta1)) - int(has_succ_bi(A, ta1, ta0));
                const int tri_b = int(has_succ_bi(B, tb0, tb1)) - int(has_succ_bi(B, tb1, tb0));
                const int tri_dir = (tri_a != 0 && tri_b != 0) ? (tri_a == tri_b ? 35 : -35) : 0;
                const int dir_sc = dir_ok ? (sim_score(ta0, tb0) + sim_score(ta1, tb1) + tri_dir) : -1000;
                const int swp_sc = swp_ok ? (sim_score(ta0, tb1) + sim_score(ta1, tb0) - tri_dir) : -1000;
                const bool dir_good = dir_ok && sim_score(ta0, tb0) >= 0 && sim_score(ta1, tb1) >= 0 && tri_dir >= 0;
                const bool swp_good = swp_ok && sim_score(ta0, tb1) >= 0 && sim_score(ta1, tb0) >= 0 && tri_dir <= 0;
                if (dir_good && (!swp_good || dir_sc >= swp_sc)) {
                    if (try_map(ta0, tb0) && try_map(ta1, tb1)) {
                        done_a[ua] = 1;
                        done_b[ub] = 1;
                        raw.push_back({ua * 2 + 1, false, false, kNo, kNo, ua, ub, 0, {}, {}});
                        matched_single = true;
                    }
                } else if (swp_good) {
                    if (try_map(ta0, tb1) && try_map(ta1, tb0)) {
                        done_a[ua] = 1;
                        done_b[ub] = 1;
                        raw.push_back({ua * 2 + 1, false, false, kNo, kNo, ua, ub, 1, {}, {}});
                        matched_single = true;
                    }
                }
            }
            if (matched_single)
                continue;
            // Defer diverged pairs until all reachable single nodes have mapped their successors.
            deferred.push_back(ua);
        }

        if (deferred.empty())
            break;

        bool progressed = false;
        std::vector<uint32_t> still_def;
        for (uint32_t ua : deferred) {
            if (done_a[ua] || in_sub_a[ua])
                continue;
            const uint32_t ub = map_a2b[ua];
            if (ub == kNo || done_b[ub] || in_sub_b[ub])
                return fail_al();

            // Strategy 1: small (<= 8-block) leaf whose leaving edges all hit already-mapped blocks or R.X.
            {
                std::vector<uint32_t> la, lb, exa, exb;
                if (collect_mapped_leaf(A, ua, map_a2b, done_a, in_sub_a, la, exa) &&
                    collect_mapped_leaf(B, ub, map_b2a, done_b, in_sub_b, lb, exb)) {
                    const bool both_single = (exa.size() == 1 && exb.size() == 1 &&
                                              ((exa[0] == kNo && exb[0] == kNo) ||
                                               (exa[0] != kNo && exb[0] != kNo && map_a2b[exa[0]] == exb[0])));
                    for (uint32_t x : la) {
                        done_a[x] = 1;
                        if (x != ua)
                            in_sub_a[x] = 1;
                    }
                    for (uint32_t x : lb) {
                        done_b[x] = 1;
                        if (x != ub)
                            in_sub_b[x] = 1;
                    }
                    if (both_single)
                        raw.push_back(
                            {ua * 2 + 1, true, true, exa[0], exb[0], ua, ub, 0, std::move(la), std::move(lb)});
                    else
                        raw.push_back({ua * 2 + 1, true, false, kNo, kNo, ua, ub, 0, std::move(la), std::move(lb)});
                    out.sub_blks_a += uint32_t(raw.back().sub_a.size());
                    out.sub_blks_b += uint32_t(raw.back().sub_b.size());
                    progressed = true;
                    continue;
                }
            }

            // Strategy 2: 1-exit small SESE resync along each side's post-dominator chain.
            const auto subs_a = collect_small_seses(A, ua, map_a2b, in_sub_a);
            const auto subs_b = collect_small_seses(B, ub, map_b2a, in_sub_b);
            int best_ia = -1, best_ib = -1;
            int best_cost = INT32_MAX;
            for (int ia = 0; ia < int(subs_a.size()); ia++) {
                for (int ib = 0; ib < int(subs_b.size()); ib++) {
                    const uint32_t pa = subs_a[ia].exit_bi, pb = subs_b[ib].exit_bi;
                    if (!can_map(pa, pb))
                        continue;
                    const int sc_exit = (pa == kNo) ? 20 : sim_score(pa, pb);
                    if (pa != kNo && sc_exit < 0)
                        continue;
                    const size_t na = subs_a[ia].bis.size(), nb_s = subs_b[ib].bis.size();
                    const size_t sdiff = (na > nb_s) ? (na - nb_s) : (nb_s - na);
                    const int cost = int(sdiff) * 12 + int(na + nb_s) - sc_exit * 2;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_ia = ia;
                        best_ib = ib;
                    }
                }
            }
            if (best_ia >= 0) {
                const auto& sa = subs_a[best_ia];
                const auto& sb = subs_b[best_ib];
                for (uint32_t x : sa.bis) {
                    done_a[x] = 1;
                    if (x != ua)
                        in_sub_a[x] = 1;
                }
                for (uint32_t x : sb.bis) {
                    done_b[x] = 1;
                    if (x != ub)
                        in_sub_b[x] = 1;
                }
                if (sa.exit_bi != kNo && !try_map(sa.exit_bi, sb.exit_bi))
                    return fail_al();
                raw.push_back({ua * 2 + 1, true, true, sa.exit_bi, sb.exit_bi, ua, ub, 0, sa.bis, sb.bis});
                out.sub_blks_a += uint32_t(sa.bis.size());
                out.sub_blks_b += uint32_t(sb.bis.size());
                progressed = true;
                continue;
            }

            // Strategy 3: symmetric asymmetric early-exit vs small rejoin-prefix arm.
            if (try_asymmetric_early_exit(ua, ub, /*a_has_exit=*/true) ||
                try_asymmetric_early_exit(ua, ub, /*a_has_exit=*/false)) {
                progressed = true;
                continue;
            }
            still_def.push_back(ua);
        }
        deferred.swap(still_def);
        if (!progressed && pq.empty() && !deferred.empty())
            return fail_al();
    }

    for (uint32_t i = 0; i < Na; i++)
        if (!done_a[i])
            return fail_al();
    for (uint32_t i = 0; i < Nb; i++)
        if (!done_b[i])
            return fail_al();
    if (out.sub_blks_a > std::max<uint32_t>(24u, Na / 4u) || out.sub_blks_b > std::max<uint32_t>(24u, Nb / 4u))
        return fail_al();

    std::sort(raw.begin(), raw.end(), [](const RawNode& x, const RawNode& y) { return x.sort_key < y.sort_key; });
    std::vector<uint32_t> a_first_si(Na, kNo), a_real_si(Na, kNo);
    for (uint32_t si = 0; si < raw.size(); si++) {
        if (raw[si].ua < Na) {
            if (a_first_si[raw[si].ua] == kNo)
                a_first_si[raw[si].ua] = si;
            if (!raw[si].is_sub || !raw[si].sub_a.empty())
                a_real_si[raw[si].ua] = si;
        }
    }

    out.nodes.resize(raw.size());
    for (uint32_t si = 0; si < raw.size(); si++) {
        const RawNode& r = raw[si];
        AlignedNode& an = out.nodes[si];
        an.is_sub = r.is_sub;
        an.single_exit = r.single_exit;
        if (!r.is_sub) {
            an.blk = {A.blocks[r.ua], B.blocks[r.ub]};
            an.inv_cbr = {0, r.inv};
        } else {
            an.sub.resize(2);
            for (uint32_t bi : r.sub_a)
                an.sub[0].push_back(A.blocks[bi]);
            for (uint32_t bi : r.sub_b)
                an.sub[1].push_back(B.blocks[bi]);
            if (r.single_exit) {
                const bool empty_a = r.sub_a.empty();
                an.single_exit_si = (r.single_exit_a == kNo)
                                        ? kNo
                                        : (empty_a ? a_real_si[r.single_exit_a] : a_first_si[r.single_exit_a]);
                an.sub_exit_blk = {(r.single_exit_a == kNo) ? A.X : A.blocks[r.single_exit_a],
                                   (r.single_exit_b == kNo) ? B.X : B.blocks[r.single_exit_b]};
            }
        }
    }
    return true;
}

// Build a K-copy AlignedNode skeleton from cands[0..K-1], supporting both exact and fuzzy topologies.
bool build_aligned_skeleton(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& ipdom,
                            const std::vector<SeseCand>& cands, std::vector<AlignedNode>& out_skel) {
    out_skel.clear();
    const uint32_t K = uint32_t(cands.size());
    if (K < 2)
        return false;

    bool all_exact = true;
    for (uint32_t j = 1; j < K; j++)
        if (!regions_same_topology(m, cands[0], cands[j])) {
            all_exact = false;
            break;
        }
    if (all_exact) {
        const uint32_t N = uint32_t(cands[0].blocks.size());
        out_skel.resize(N);
        for (uint32_t bi = 0; bi < N; bi++) {
            out_skel[bi].is_sub = false;
            out_skel[bi].blk.resize(K);
            out_skel[bi].inv_cbr.assign(K, 0);
            for (uint32_t j = 0; j < K; j++)
                out_skel[bi].blk[j] = cands[j].blocks[bi];
        }
        return true;
    }
    if (K == 2) {
        PairAlign pa;
        if (!align_pair_sese(m, g, ipdom, cands[0], cands[1], pa))
            return false;
        out_skel = std::move(pa.nodes);
        return true;
    }

    // Anchor on the copy with the most exact-topology peers and combine pairwise alignments against it.
    uint32_t base = 0, best_peers = 0;
    for (uint32_t i = 0; i < K; i++) {
        uint32_t peers = 0;
        for (uint32_t j = 0; j < K; j++)
            if (j != i && regions_same_topology(m, cands[i], cands[j]))
                peers++;
        if (peers > best_peers) {
            best_peers = peers;
            base = i;
        }
    }

    const SeseCand& R0 = cands[base];
    const uint32_t N0 = uint32_t(R0.blocks.size());
    std::vector<PairAlign> aligns(K);
    std::vector<std::vector<uint32_t>> r0_to_pnode(K);
    for (uint32_t j = 0; j < K; j++) {
        if (j == base)
            continue;
        if (!align_pair_sese(m, g, ipdom, R0, cands[j], aligns[j]))
            return false;
        r0_to_pnode[j].assign(N0, kNo);
        for (uint32_t ni = 0; ni < aligns[j].nodes.size(); ni++) {
            const auto& an = aligns[j].nodes[ni];
            if (!an.is_sub) {
                r0_to_pnode[j][R0.loc.at(an.blk[0])] = ni;
            } else {
                for (BlockId b : an.sub[0])
                    r0_to_pnode[j][R0.loc.at(b)] = ni;
            }
        }
    }

    std::vector<uint8_t> used0(N0, 0);
    std::vector<uint32_t> r0_entry_to_si(N0, kNo);
    struct TmpExit {
        uint32_t si;
        BlockId r0_exit_blk;
    };
    std::vector<TmpExit> fix_exits;

    for (uint32_t bi0 = 0; bi0 < N0; bi0++) {
        if (used0[bi0])
            continue;
        bool any_sub = false;
        uint32_t sub_j = kNo;
        for (uint32_t j = 0; j < K; j++) {
            if (j == base)
                continue;
            const auto& pn = aligns[j].nodes[r0_to_pnode[j][bi0]];
            if (pn.is_sub) {
                any_sub = true;
                sub_j = j;
                break;
            }
        }
        const uint32_t si = uint32_t(out_skel.size());
        r0_entry_to_si[bi0] = si;
        if (!any_sub) {
            used0[bi0] = 1;
            AlignedNode an;
            an.is_sub = false;
            an.blk.resize(K);
            an.inv_cbr.assign(K, 0);
            an.blk[base] = R0.blocks[bi0];
            for (uint32_t j = 0; j < K; j++) {
                if (j == base)
                    continue;
                const auto& pn = aligns[j].nodes[r0_to_pnode[j][bi0]];
                an.blk[j] = pn.blk[1];
                an.inv_cbr[j] = pn.inv_cbr[1];
            }
            if (an.inv_cbr[0]) {
                for (uint32_t j = 0; j < K; j++)
                    an.inv_cbr[j] ^= 1;
            }
            out_skel.push_back(std::move(an));
        } else {
            const auto& ref_pn = aligns[sub_j].nodes[r0_to_pnode[sub_j][bi0]];
            const auto& ref_r0_sub = ref_pn.sub[0];
            if (ref_r0_sub.empty() || R0.loc.at(ref_r0_sub[0]) != bi0)
                return false;
            for (BlockId b0 : ref_r0_sub) {
                const uint32_t idx0 = R0.loc.at(b0);
                if (used0[idx0])
                    return false;
                used0[idx0] = 1;
            }
            AlignedNode an;
            an.is_sub = true;
            an.single_exit = ref_pn.single_exit;
            an.sub.resize(K);
            an.sub[base] = ref_r0_sub;
            if (an.single_exit) {
                an.sub_exit_blk.resize(K);
                an.sub_exit_blk[base] = ref_pn.sub_exit_blk[0];
                fix_exits.push_back({si, ref_pn.sub_exit_blk[0]});
            }
            for (uint32_t j = 0; j < K; j++) {
                if (j == base)
                    continue;
                const auto& pn0 = aligns[j].nodes[r0_to_pnode[j][bi0]];
                if (pn0.is_sub) {
                    if (pn0.sub[0] != ref_r0_sub || pn0.single_exit != an.single_exit)
                        return false;
                    an.sub[j] = pn0.sub[1];
                    if (an.single_exit)
                        an.sub_exit_blk[j] = pn0.sub_exit_blk[1];
                } else {
                    for (BlockId b0 : ref_r0_sub) {
                        const auto& pnb = aligns[j].nodes[r0_to_pnode[j][R0.loc.at(b0)]];
                        if (pnb.is_sub)
                            return false;
                        an.sub[j].push_back(pnb.blk[1]);
                    }
                    if (an.single_exit) {
                        const BlockId ex0 = ref_pn.sub_exit_blk[0];
                        if (ex0 == R0.X) {
                            an.sub_exit_blk[j] = cands[j].X;
                        } else {
                            const auto& pex = aligns[j].nodes[r0_to_pnode[j][R0.loc.at(ex0)]];
                            an.sub_exit_blk[j] = pex.is_sub ? pex.sub[1][0] : pex.blk[1];
                        }
                    }
                }
            }
            out_skel.push_back(std::move(an));
        }
    }

    for (const auto& fe : fix_exits) {
        if (fe.r0_exit_blk == R0.X) {
            out_skel[fe.si].single_exit_si = kNo;
        } else {
            const uint32_t idx0 = R0.loc.at(fe.r0_exit_blk);
            if (r0_entry_to_si[idx0] == kNo)
                return false;
            out_skel[fe.si].single_exit_si = r0_entry_to_si[idx0];
        }
    }
    return true;
}

// Discover a small guarded glue region from X_j to H_next, allowing early-break exits at/after min_break_rpo.
bool discover_guarded_glue(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& rpo_idx,
                           const std::vector<uint8_t>& forbid_blk, BlockId X_j, BlockId H_next, uint32_t min_break_rpo,
                           uint32_t max_insts, uint32_t max_blocks, ExtractScratch& sc, GlueCand& out) {
    out = {};
    if (X_j == H_next || X_j == 0 || m.blocks[X_j].dead || forbid_blk[X_j])
        return false;
    if (rpo_idx[H_next] <= rpo_idx[X_j])
        return false;

    ++sc.cur_stamp;
    std::vector<BlockId> post;
    std::vector<std::pair<BlockId, uint32_t>> st;
    st.push_back({X_j, 0});
    sc.stamp[X_j] = sc.cur_stamp;
    bool hit_hnext = false;
    bool ok = true;
    uint32_t live = 0;
    std::vector<BlockId> breaks;

    while (!st.empty()) {
        auto [u, idx] = st.back();
        st.pop_back();
        const IrBlock& U = m.blocks[u];
        if (idx == 0) {
            if (U.dead || !U.term || forbid_blk[u] || post.size() + st.size() + 1 > max_blocks) {
                ok = false;
                break;
            }
            if (u != X_j && !g.dominates(X_j, u)) {
                ok = false;
                break;
            }
            for (ValueId id : U.body)
                if (!(m.insts[id].flags & IF_Dead))
                    live++;
            live++;
            if (live > max_insts) {
                ok = false;
                break;
            }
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
            if (s == H_next) {
                hit_hnext = true;
            } else if (rpo_idx[s] >= min_break_rpo || !g.dominates(X_j, s)) {
                if (rpo_idx[s] < min_break_rpo) {
                    ok = false;
                    break;
                }
                if (std::find(breaks.begin(), breaks.end(), s) == breaks.end())
                    breaks.push_back(s);
            } else if (sc.stamp[s] != sc.cur_stamp) {
                sc.stamp[s] = sc.cur_stamp;
                st.push_back({s, 0});
            }
        } else {
            post.push_back(u);
        }
    }
    if (!ok || !hit_hnext || post.empty() || post.size() > max_blocks || breaks.size() > 3)
        return false;
    std::reverse(post.begin(), post.end());
    for (BlockId b : post) {
        for (BlockId p : m.blocks[b].preds) {
            if (b == X_j && sc.stamp[p] == sc.cur_stamp)
                return false;
            if (b != X_j && sc.stamp[p] != sc.cur_stamp)
                return false;
        }
    }
    out.blocks = std::move(post);
    out.live_insts = live;
    out.break_targets = std::move(breaks);
    return true;
}

} // namespace xlat::ir::reroll_detail
