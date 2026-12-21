// ===================================================================================================================
// pass_reroll.cpp — Region-Scoped Sequential SESE Chain Loop Re-Rolling Driver
// ===================================================================================================================
//
// Recovers structured loops from K >= 2 consecutive (or small-glue-separated) SESE regions R_0, ..., R_{K-1} with
// identical or near-identical CFG topology and high block similarity. Re-rolling each local chain in-place into a
// structured `for (iter = 0; iter < K; iter++)` IR loop keeps pre-chain SSA values dominating the loop directly,
// avoids caller spilling, preserves wave/workgroup uniformity, and composes across nested rounds.
// ===================================================================================================================
#include "pass_reroll_internal.h"
#include "trace.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

namespace xlat::ir {

using namespace reroll_detail;

bool pass_reroll(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    if (m.stage != Stage::compute || (m.passes_run & Pass_Outline))
        return false;

    const TraceLog dbg(opts.debug.reroll_log, opts.debug.trace);
    const uint32_t min_mod_insts = opts.reroll_min_insts ? opts.reroll_min_insts : kMinModInsts;
    const uint32_t min_savings = opts.reroll_min_savings ? opts.reroll_min_savings : kMinNetSavings;
    const bool small_test_mode = (opts.reroll_min_insts > 0 && opts.reroll_min_insts < kMinModInsts) ||
                                 (opts.reroll_min_savings > 0 && opts.reroll_min_savings < kMinNetSavings);

    uint32_t init_insts = 0;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body)
            if (!(m.insts[id].flags & IF_Dead))
                init_insts++;
        if (m.blocks[b].term)
            init_insts++;
    }
    if (init_insts < min_mod_insts)
        return false;

    // Snapshot WaveMode before re-rolling when LDS analysis is not required, so rolling never downgrades a
    // WaveMode::Independent (one-lane) shader into SubgroupConvergent/WorkgroupLockstep (e.g. 24744, 24471).
    EmitOptions wm_eo;
    wm_eo.target_subgroup_size = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    WaveModeDecision pre_wm;
    const bool check_wm = !m.uses_lds && !m.compute_shell && !m.builder && !small_test_mode;
    if (check_wm)
        pre_wm = choose_wave_mode_compute(m, wm_eo);

    // Snapshot before normalization so modules with zero rolled chains are restored verbatim.
    IrModule orig_m = m;
    Cfg orig_g = g;
    bool any_rolled = false;

    for (uint32_t round = 0; round < kMaxRounds; round++) {
        collapse_empty_trampolines(m, g);
        canonicalize_blocks(m);

        const uint32_t nb = uint32_t(m.blocks.size());
        const std::vector<uint32_t> ipdom = compute_ipdom(m);

        std::vector<uint32_t> rpo_idx(nb, kNo);
        for (uint32_t i = 0; i < m.rpo.size(); i++)
            rpo_idx[m.rpo[i]] = i;

        std::unordered_set<BlockId> ret_blks;
        for (const auto& sr : m.shell_returns)
            ret_blks.insert(sr.block);

        std::vector<uint8_t> forbid_blk(nb, 0);
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead || !B.term || ret_blks.count(b)) {
                forbid_blk[b] = 1;
                continue;
            }
            if (is_forbidden_op(m.insts[B.term].op)) {
                forbid_blk[b] = 1;
                continue;
            }
            for (ValueId id : B.body)
                if (!(m.insts[id].flags & IF_Dead) && is_forbidden_op(m.insts[id].op)) {
                    forbid_blk[b] = 1;
                    break;
                }
        }

        // 1. Discover SESE candidates along each block's immediate post-dominator chain and bucket by topo_hash.
        ExtractScratch sc(nb);
        std::vector<SeseProto> protos;
        std::unordered_map<uint64_t, std::vector<uint32_t>> topo_buckets;
        const uint32_t max_pdom_steps = (round == 0) ? kMaxPdomSteps : 32u;
        for (BlockId H : m.rpo) {
            if (H == 0 || forbid_blk[H])
                continue;
            uint32_t X = ipdom[H];
            for (uint32_t step = 0; step < max_pdom_steps && X < nb; step++) {
                SeseProto pr;
                if (discover_sese_proto(m, g, forbid_blk, H, X, sc, pr, /*allow_small=*/small_test_mode)) {
                    const uint32_t idx = uint32_t(protos.size());
                    const uint64_t th = pr.topo_hash;
                    protos.push_back(pr);
                    topo_buckets[th].push_back(idx);
                    if (pr.nblocks * 2u > m.rpo.size())
                        break;
                }
                const uint32_t nx = ipdom[X];
                if (nx == X)
                    break;
                X = nx;
            }
        }

        std::vector<std::pair<uint64_t, std::vector<uint32_t>*>> ranked_buckets;
        for (auto& [th, idxs] : topo_buckets) {
            if (idxs.size() < 2)
                continue;
            uint32_t max_li = 0;
            for (uint32_t idx : idxs)
                max_li = std::max(max_li, protos[idx].live_insts);
            const uint64_t ub = uint64_t(idxs.size() - 1) * max_li;
            if (ub < min_savings)
                continue;
            ranked_buckets.push_back({ub, &idxs});
        }
        std::sort(ranked_buckets.begin(), ranked_buckets.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        RerollChain best_chain;
        bool have_best = false;

        // Shared structural validator and profit model for exact and fuzzy candidate chains.
        auto consider_chain = [&](std::vector<SeseCand> cands, std::vector<std::vector<BlockId>> chain_glues,
                                  uint32_t total_glue_insts) -> bool {
            if (cands.size() < 2)
                return false;
            std::unordered_set<BlockId> seen_b;
            for (size_t j = 0; j < cands.size(); j++)
                for (BlockId b : cands[j].blocks)
                    if (!seen_b.insert(b).second)
                        return false;
            for (size_t j = 0; j < chain_glues.size(); j++)
                for (BlockId b : chain_glues[j])
                    if (!seen_b.insert(b).second)
                        return false;

            const BlockId H0 = cands[0].H;
            const BlockId XK = cands.back().X;
            for (size_t j = 0; j + 1 < cands.size(); j++) {
                if (!chain_glues[j].empty()) {
                    for (BlockId p : m.blocks[cands[j].X].preds)
                        if (!cands[j].loc.count(p))
                            return false;
                }
            }
            for (size_t j = 1; j < cands.size(); j++) {
                const BlockId Hj = cands[j].H;
                const bool g_empty = chain_glues[j - 1].empty();
                std::unordered_set<BlockId> gset(chain_glues[j - 1].begin(), chain_glues[j - 1].end());
                for (BlockId p : m.blocks[Hj].preds) {
                    if (cands[j].loc.count(p))
                        continue;
                    if (g_empty && cands[j - 1].loc.count(p))
                        continue;
                    if (!g_empty && gset.count(p))
                        continue;
                    if (seen_b.count(p) || rpo_idx[p] >= rpo_idx[H0] || g.dominates(H0, p))
                        return false;
                }
            }
            for (size_t j = 0; j < chain_glues.size(); j++) {
                const BlockId Hnext = cands[j + 1].H;
                std::unordered_set<BlockId> gset(chain_glues[j].begin(), chain_glues[j].end());
                for (BlockId gb : chain_glues[j]) {
                    for (BlockId s : m.blocks[gb].succs) {
                        if (s == Hnext || gset.count(s))
                            continue;
                        if (seen_b.count(s) || rpo_idx[s] < rpo_idx[XK])
                            return false;
                    }
                }
            }

            std::vector<AlignedNode> skel;
            if (!build_aligned_skeleton(m, g, ipdom, cands, skel))
                return false;

            const uint32_t K = uint32_t(cands.size());
            const uint32_t M = uint32_t(skel.size());
            RerollChain rc;
            rc.insts = std::move(cands);
            rc.skel = std::move(skel);
            rc.glue_blocks = std::move(chain_glues);
            rc.glue_insts = total_glue_insts;
            rc.shared.assign(M, 0);
            rc.variants.resize(M);

            uint64_t total_r_insts = 0, merged_r_insts = 0, shared_insts = 0;
            uint32_t extra_arms = 0;
            for (uint32_t j = 0; j < K; j++)
                total_r_insts += rc.insts[j].live_insts;

            for (uint32_t si = 0; si < M; si++) {
                const AlignedNode& an = rc.skel[si];
                if (an.is_sub) {
                    extra_arms += (K - 1);
                    for (uint32_t j = 0; j < K; j++)
                        for (BlockId b : an.sub[j])
                            merged_r_insts += rc.insts[j].body[rc.insts[j].loc.at(b)].size() + 2;
                    merged_r_insts += uint64_t(K - 1) * 6u;
                    continue;
                }
                std::vector<uint32_t> bis(K);
                for (uint32_t j = 0; j < K; j++)
                    bis[j] = rc.insts[j].loc.at(an.blk[j]);
                auto& grps = rc.variants[si];
                for (uint32_t j = 0; j < K; j++) {
                    bool placed = false;
                    for (auto& gvec : grps) {
                        if (block_bodies_exact_match(m, rc.insts[gvec[0]], rc.insts[j], bis[gvec[0]], bis[j])) {
                            gvec.push_back(j);
                            placed = true;
                            break;
                        }
                    }
                    if (!placed)
                        grps.push_back({j});
                }
                extra_arms += uint32_t(grps.size() - 1);
                if (grps.size() == 1) {
                    rc.shared[si] = 1;
                    rc.shared_blks++;
                    const uint32_t sz = uint32_t(rc.insts[0].body[bis[0]].size() + 1);
                    shared_insts += sz;
                    merged_r_insts += sz;
                } else {
                    const auto segs = align_block_segments(m, rc.insts, bis);
                    for (const BlockSeg& seg : segs) {
                        if (seg.is_shared) {
                            const uint32_t len = seg.end[0] - seg.start[0];
                            shared_insts += len;
                            merged_r_insts += len;
                        } else {
                            for (uint32_t j = 0; j < K; j++)
                                merged_r_insts += (seg.end[j] - seg.start[j]) + 2;
                            merged_r_insts += uint64_t(K - 1) * 6u;
                        }
                    }
                    merged_r_insts += 1;
                }
            }

            const uint64_t sav = (total_r_insts > merged_r_insts) ? (total_r_insts - merged_r_insts) : 0;
            const uint64_t r0_insts = rc.insts[0].live_insts;
            // Require high structural or instruction-level similarity and >= 25% net code-size reduction.
            const bool high_sim = (rc.shared_blks * 100u >= M * 65u) || (shared_insts * 100u >= r0_insts * 70u);
            if (!high_sim || extra_arms > M * 2u || sav < min_savings ||
                (merged_r_insts + total_glue_insts) * 100u > (total_r_insts + total_glue_insts) * 75u)
                return false;

            rc.net_savings = sav;
            if (!have_best || rc.net_savings > best_chain.net_savings) {
                best_chain = std::move(rc);
                have_best = true;
            }
            return true;
        };

        // 2a. Exact-topology chain search.
        for (auto& [ub, idxs_ptr] : ranked_buckets) {
            if (have_best && ub <= best_chain.net_savings)
                break;
            auto& idxs = *idxs_ptr;
            std::sort(idxs.begin(), idxs.end(),
                      [&](uint32_t a, uint32_t b) { return rpo_idx[protos[a].H] < rpo_idx[protos[b].H]; });

            std::vector<uint8_t> used_idx(idxs.size(), 0);
            for (size_t i = 0; i < idxs.size(); i++) {
                if (used_idx[i])
                    continue;
                std::vector<uint32_t> chain_idxs{idxs[i]};
                std::vector<std::vector<BlockId>> chain_glues;
                uint32_t total_glue_insts = 0;
                const uint32_t max_single_glue = std::max<uint32_t>(500u, protos[idxs[i]].live_insts / 2u);

                size_t cur_i = i;
                while (true) {
                    const BlockId cur_X = protos[idxs[cur_i]].X;
                    size_t next_i = idxs.size();
                    std::vector<BlockId> found_glue;
                    uint32_t found_glue_insts = 0;

                    for (size_t j = cur_i + 1; j < idxs.size(); j++) {
                        if (used_idx[j])
                            continue;
                        const BlockId nxt_H = protos[idxs[j]].H;
                        if (nxt_H == cur_X) {
                            next_i = j;
                            found_glue.clear();
                            found_glue_insts = 0;
                            break;
                        }
                        if (rpo_idx[nxt_H] <= rpo_idx[cur_X])
                            continue;
                        GlueCand gc;
                        if (discover_guarded_glue(m, g, rpo_idx, forbid_blk, cur_X, nxt_H, rpo_idx[protos[idxs[j]].X],
                                                  max_single_glue, 64u, sc, gc)) {
                            next_i = j;
                            found_glue = std::move(gc.blocks);
                            found_glue_insts = gc.live_insts;
                            break;
                        }
                    }
                    if (next_i == idxs.size())
                        break;
                    chain_idxs.push_back(idxs[next_i]);
                    chain_glues.push_back(std::move(found_glue));
                    total_glue_insts += found_glue_insts;
                    cur_i = next_i;
                }
                if (chain_idxs.size() < 2)
                    continue;
                std::vector<SeseCand> cands;
                cands.reserve(chain_idxs.size());
                for (uint32_t pi : chain_idxs)
                    cands.push_back(materialize_sese(m, protos[pi], sc));
                if (consider_chain(std::move(cands), std::move(chain_glues), total_glue_insts)) {
                    for (uint32_t pi : chain_idxs)
                        for (size_t k = 0; k < idxs.size(); k++)
                            if (idxs[k] == pi)
                                used_idx[k] = 1;
                }
            }
        }

        // 2b. Fuzzy-topology chain search over substantial SESE candidates.
        // Bounds quadratic pairwise CFG alignment cost using power-of-2 block-count tiers (at most 300 pairwise
        // checks per tier) and skips tiny regions whose SubRegion dispatch overhead would outweigh savings.
        {
            std::vector<std::vector<uint32_t>> protos_at_H(nb);
            std::vector<uint32_t> large_protos;
            const uint32_t min_fuzzy_blks = small_test_mode ? 3u : 32u;
            const uint32_t min_fuzzy_insts = small_test_mode ? 4u : 800u;
            for (uint32_t pi = 0; pi < protos.size(); pi++) {
                if (protos[pi].nblocks >= min_fuzzy_blks && protos[pi].live_insts >= min_fuzzy_insts) {
                    protos_at_H[protos[pi].H].push_back(pi);
                    large_protos.push_back(pi);
                }
            }
            std::sort(large_protos.begin(), large_protos.end(), [&](uint32_t a, uint32_t b) {
                if (protos[a].live_insts != protos[b].live_insts)
                    return protos[a].live_insts > protos[b].live_insts;
                return rpo_idx[protos[a].H] < rpo_idx[protos[b].H];
            });

            std::unordered_set<uint64_t> tried_pairs;
            std::unordered_set<uint64_t> bad_H_pairs;
            uint32_t tier_checks[5] = {0, 0, 0, 0, 0};
            constexpr uint32_t kMaxTierChecks = 300u;
            auto tier_of = [](uint32_t nb_p) -> int {
                if (nb_p >= 512u)
                    return 0;
                if (nb_p >= 256u)
                    return 1;
                if (nb_p >= 128u)
                    return 2;
                if (nb_p >= 64u)
                    return 3;
                return 4;
            };

            for (uint32_t seed_pi : large_protos) {
                const SeseProto& p0 = protos[seed_pi];
                const int tier = tier_of(p0.nblocks);
                if (tier_checks[tier] >= kMaxTierChecks)
                    continue;
                if (have_best && uint64_t(p0.live_insts) * 4u <= best_chain.net_savings)
                    continue;

                auto find_next_fuzzy = [&](const SeseCand& ref_c, const SeseProto& cur_p, uint32_t max_glue,
                                           uint32_t& out_pi, std::vector<BlockId>& out_glue,
                                           uint32_t& out_glue_ins) -> bool {
                    const BlockId cur_X = cur_p.X;
                    // Bounded forward BFS (<= 16 blocks) to find nearby candidate entries after cur_X.
                    std::vector<BlockId> q{cur_X};
                    std::unordered_set<BlockId> vis{cur_X};
                    for (size_t qi = 0; qi < q.size() && q.size() <= 16u; qi++) {
                        const BlockId u = q[qi];
                        for (BlockId s : m.blocks[u].succs)
                            if (s < nb && !m.blocks[s].dead && rpo_idx[s] > rpo_idx[cur_X] && vis.insert(s).second)
                                q.push_back(s);
                    }
                    const Op h0_top = m.insts[m.blocks[p0.H].term].op;
                    for (BlockId cand_H : q) {
                        if (protos_at_H[cand_H].empty() || m.insts[m.blocks[cand_H].term].op != h0_top)
                            continue;
                        const uint64_t hk = (uint64_t(p0.H) << 32) | cand_H;
                        if (bad_H_pairs.count(hk))
                            continue;

                        std::vector<std::pair<uint32_t, uint32_t>> cand_npis;
                        for (uint32_t npi : protos_at_H[cand_H]) {
                            const SeseProto& np = protos[npi];
                            const uint32_t bd =
                                (np.nblocks > p0.nblocks) ? (np.nblocks - p0.nblocks) : (p0.nblocks - np.nblocks);
                            if (bd > std::max<uint32_t>(20u, std::min(np.nblocks, p0.nblocks) / 6u))
                                continue;
                            const uint32_t idiff = (np.live_insts > p0.live_insts) ? (np.live_insts - p0.live_insts)
                                                                                   : (p0.live_insts - np.live_insts);
                            if (idiff > std::max<uint32_t>(400u, p0.live_insts / 3u))
                                continue;
                            cand_npis.push_back({bd, npi});
                        }
                        if (cand_npis.empty())
                            continue;
                        std::sort(cand_npis.begin(), cand_npis.end());
                        uint32_t tried_at_h = 0;
                        uint32_t max_matched_at_h = 0;
                        for (const auto& [bd_val, npi] : cand_npis) {
                            (void)bd_val;
                            const SeseProto& np = protos[npi];
                            std::vector<BlockId> gblks;
                            uint32_t gins = 0;
                            if (cand_H != cur_X) {
                                GlueCand gc;
                                if (!discover_guarded_glue(m, g, rpo_idx, forbid_blk, cur_X, cand_H, rpo_idx[np.X],
                                                           max_glue, 32u, sc, gc))
                                    continue;
                                gblks = std::move(gc.blocks);
                                gins = gc.live_insts;
                            }
                            if (np.topo_hash == p0.topo_hash) {
                                out_pi = npi;
                                out_glue = std::move(gblks);
                                out_glue_ins = gins;
                                return true;
                            }
                            if (tried_at_h >= 3u || tier_checks[tier] >= kMaxTierChecks)
                                break;
                            const uint64_t pk = (uint64_t(seed_pi) << 32) | npi;
                            if (!tried_pairs.insert(pk).second)
                                continue;
                            tried_at_h++;
                            tier_checks[tier]++;
                            SeseCand nc = materialize_sese(m, np, sc);
                            PairAlign pa;
                            if (align_pair_sese(m, g, ipdom, ref_c, nc, pa)) {
                                out_pi = npi;
                                out_glue = std::move(gblks);
                                out_glue_ins = gins;
                                return true;
                            }
                            max_matched_at_h = std::max(max_matched_at_h, pa.matched_nodes);
                        }
                        // Cache clearly mismatched entry-block pairs (< 25% of seed blocks matched) to avoid retrying
                        // different outer post-dominator exits on the same pair.
                        if (tried_at_h > 0 && max_matched_at_h * 4u < p0.nblocks)
                            bad_H_pairs.insert(hk);
                    }
                    return false;
                };

                SeseCand c0 = materialize_sese(m, p0, sc);
                std::vector<uint32_t> f_pis{seed_pi};
                std::vector<std::vector<BlockId>> f_glues;
                uint32_t f_gins = 0;
                const uint32_t max_glue = std::max<uint32_t>(500u, p0.live_insts / 2u);
                uint32_t cur_pi = seed_pi;
                while (f_pis.size() < 8u) {
                    uint32_t npi = kNo;
                    std::vector<BlockId> fg;
                    uint32_t fi = 0;
                    if (!find_next_fuzzy(c0, protos[cur_pi], max_glue, npi, fg, fi))
                        break;
                    f_pis.push_back(npi);
                    f_glues.push_back(std::move(fg));
                    f_gins += fi;
                    cur_pi = npi;
                }
                if (f_pis.size() < 2)
                    continue;
                bool all_same_th = true;
                for (uint32_t pi : f_pis)
                    if (protos[pi].topo_hash != p0.topo_hash)
                        all_same_th = false;
                if (all_same_th)
                    continue;

                std::vector<SeseCand> fcands;
                fcands.reserve(f_pis.size());
                fcands.push_back(std::move(c0));
                for (size_t k = 1; k < f_pis.size(); k++)
                    fcands.push_back(materialize_sese(m, protos[f_pis[k]], sc));
                consider_chain(std::move(fcands), std::move(f_glues), f_gins);
            }
        }

        if (!have_best)
            break;

        if (dbg) {
            dbg.printf("[reroll] round %u: rolling K=%zu nodes=%zu(shared=%u) glue_insts=%u sav=%llu H0=%u XK=%u\n",
                       round, best_chain.insts.size(), best_chain.skel.size(), best_chain.shared_blks,
                       best_chain.glue_insts, (unsigned long long)best_chain.net_savings, best_chain.insts[0].H,
                       best_chain.insts.back().X);
        }

        IrModule saved_m = m;
        Cfg saved_g = g;
        const PassStats saved_st = st ? *st : PassStats{};
        if (!apply_reroll_chain(m, g, opts, best_chain, st)) {
            if (dbg)
                dbg.printf("[reroll]   apply_reroll_chain rejected, rolling back\n");
            m = std::move(saved_m);
            g = std::move(saved_g);
            if (st)
                *st = saved_st;
            break;
        }
        if (check_wm && pre_wm.ok) {
            pass_uniformity(m, g, opts, nullptr);
            const WaveModeDecision post_wm = choose_wave_mode_compute(m, wm_eo);
            if (!post_wm.ok || uint8_t(post_wm.mode) > uint8_t(pre_wm.mode)) {
                if (dbg)
                    dbg.printf("[reroll]   reject: downgraded WaveMode (%u -> %u, ok=%d), rolling back\n",
                               unsigned(pre_wm.mode), unsigned(post_wm.mode), int(post_wm.ok));
                m = std::move(saved_m);
                g = std::move(saved_g);
                if (st)
                    *st = saved_st;
                break;
            }
        }
        any_rolled = true;
    }

    if (!any_rolled) {
        m = std::move(orig_m);
        g = std::move(orig_g);
        return false;
    }
    return true;
}

} // namespace xlat::ir
