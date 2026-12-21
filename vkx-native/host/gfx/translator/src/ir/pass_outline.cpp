// SESE region outlining and monolithic-function pair-splitting pass for huge Stage::compute shaders.
// Discovers repeated isomorphic / parametric single-entry single-exit (SESE) regions bottom-up (multiple rounds) and
// outlines each equivalence class into an OutlinedFn (Op::Param / Op::Call), and triggers SPIR-V OpSelectionMerge
// pair-splitting for monolithic non-repeating functions exceeding kSplitMinBlocks (e.g. 22813 ActivateRays).
//
// Invariants:
//  - Runs ONLY on Stage::compute and ONLY when live IR instruction count >= size gate (default 92,000, the empirical
//    RTX 5080 120 s flat compile cliff on 4a8dbefd) OR live IR block count >= kSplitMinBlocks (4,000), so zero
//    non-compute modules and zero compute modules that compile flat inside 120 s change by a byte.
//  - Preserves verify_ir() on the main CFG and builds a verified, reducible, globally-remapped Cfg + Structure for
//    every OutlinedFn so spv_outline.cpp reuses emit_structured_cfg() and shares loop_guard / loop_guard_faults.
//  - Never parameterizes literal sampler constants, SLoad hi_zero=0, ADD_TID_ENABLE w3 constants, or constant
//    ReadLane/WriteLane indices; verifies exact op/ty/sub/fp_mode/nresults/flags/imm/mem_origins/group_uniform match.
#include "pass_outline.h"
#include "pass_outline_internal.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir {

using namespace outline_detail;

void pass_outline(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    // Strictly gated to Stage::compute above the size gate so zero non-compute or small compute modules change.
    if (m.stage != Stage::compute)
        return;

    const DebugOptions& dbo = opts.debug;
    const uint32_t min_insts =
        opts.outline_min_insts ? opts.outline_min_insts : dbo.outline_min_insts.value_or(kDefaultMinInsts);
    const uint32_t min_region_insts =
        opts.outline_min_region_insts ? opts.outline_min_region_insts : kDefaultMinRegionInsts;
    const uint32_t min_net_savings = dbo.outline_min_savings.value_or(kMinNetSavings);
    // DebugOptions::kNever is kNo: never split
    const uint32_t split_min_blks = dbo.outline_split_min_blocks ? dbo.outline_split_min_blocks : kSplitMinBlocks;

    auto count_live_blks = [&]() -> uint32_t {
        uint32_t cnt = 0;
        for (BlockId b : m.rpo)
            if (!m.blocks[b].dead)
                cnt++;
        return cnt;
    };

    const uint32_t init_insts = count_live_insts(m);
    const uint32_t init_blks = count_live_blks();
    const bool cold_enabled = dbo.outline_cold != 0;
    // High-block-count repeated CFG trees (e.g. jump-threaded multi-level decision trees with >= split_min_blks
    // blocks) benefit from hierarchical bottom-up outlining (allowing Op::Call inside outer SESE regions) emitted as
    // standalone DontInline OpFunctions, avoiding shared-body OpSwitch/kill-store blowup.
    const bool tree_mode = (init_blks >= split_min_blks) && (init_insts < min_insts) &&
                           !opts.outline_min_region_insts && !dbo.outline_min_savings;
    const uint32_t eff_min_region_insts = tree_mode ? 12u : min_region_insts;
    const uint32_t eff_min_net_savings = tree_mode ? 150u : min_net_savings;
    const uint32_t eff_min_param_insts = tree_mode ? 60u : 400u;
    const uint32_t eff_per_call_base = tree_mode ? 4u : 24u;
    const uint32_t eff_max_rounds = tree_mode ? 48u : kMaxRounds;
    const TraceLog dbg(dbo.outline_log, dbo.trace);
    if (dbg)
        dbg.printf("[outline] enter: init_insts=%u init_blks=%u (gates: insts>=%u blks>=%u cold=%d tree=%d)\n",
                   init_insts, init_blks, min_insts, split_min_blks, cold_enabled ? 1 : 0, tree_mode ? 1 : 0);
    if (init_insts < min_insts && init_blks < split_min_blks && !cold_enabled)
        return;

    // Capture the compute wave-mode / half_local proof on the full pre-outline CFG before replacing SESE regions with
    // Op::Call or pushing a monolithic-split sentinel. Stamping IF_OutlineHalfLocal on proven half_local ops also
    // ensures pass_outline's exact flags equality never merges a half-local op from one copy with a non-half-local op
    // from another.
    const uint32_t pre_sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    WaveModeDecision pre_wm;
    bool have_pre_wm = false;
    std::vector<ValueId> stamped_hl;
    if (!m.compute_shell && !m.builder && m.outlined.empty()) {
        EmitOptions eo;
        eo.target_subgroup_size = pre_sg;
        pre_wm = choose_wave_mode_compute(m, eo);
        if (pre_wm.ok) {
            have_pre_wm = true;
            if (!pre_wm.half_local.empty()) {
                stamped_hl = pre_wm.half_local;
                for (ValueId v : stamped_hl)
                    if (v && v < m.insts.size())
                        m.insts[v].flags |= IF_OutlineHalfLocal;
            }
        }
    }

    auto build_phi_use_blks = [&](std::vector<std::vector<BlockId>>& phi_use_blks) {
        phi_use_blks.assign(m.insts.size(), {});
        auto rec_phi_use = [&](ValueId v, BlockId ub) {
            if (!v || v >= m.insts.size() || m.insts[v].op != Op::Phi)
                return;
            auto& vec = phi_use_blks[v];
            if (vec.empty() || vec.back() != ub)
                vec.push_back(ub);
        };
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                const IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                    rec_phi_use(pins.extra[k], b);
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (ValueId a : ins.args)
                    rec_phi_use(a, b);
                for (ValueId a : ins.extra)
                    rec_phi_use(a, b);
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (ValueId a : tm.args)
                    rec_phi_use(a, b);
                for (ValueId a : tm.extra)
                    rec_phi_use(a, b);
            }
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            rec_phi_use(sr.exec, sr.block);
            rec_phi_use(sr.scc, sr.block);
            for (const auto& [r, v] : sr.regs)
                rec_phi_use(v, sr.block);
        }
    };

    // Canonicalize intra-block SSA DAG schedule and commutative operands so scheduling differences between inlined
    // copies do not hide isomorphic regions (runs ONLY on Stage::compute above the size gate; restored bit-for-bit if
    // no K>=2 region is outlined so non-outlined modules change by zero bytes).
    const size_t outlined_before = m.outlined.size();
    CanonUndo canon_undo;
    const bool run_k2 = init_insts >= min_insts || init_blks >= split_min_blks;
    if (run_k2)
        canonicalize_blocks(m, canon_undo);

    // In tree_mode (high-block-count repeated CFG trees), a heavy straight-line block ending in Op::CondBranch
    // (e.g. a duplicated buffer load + mask update + early-out branch at every tree level) cannot be outlined as a
    // 1-block SESE region because its 2-way terminator forces X = ipdom[H] to encompass an entire varying subtree.
    // Splitting repeated heavy CondBranch blocks (`K >= 4`) into `[body -> br B_term]` + `[B_term: cbr]` turns every
    // copy into a clean 1-block SESE region `(B, B_term)` so round 0 collapses all copies into one DontInline helper.
    if (tree_mode) {
        const std::vector<BlockMeta> pre_meta = build_block_meta(m, /*allow_calls=*/true);
        std::unordered_map<uint64_t, std::vector<BlockId>> cbr_buckets;
        for (BlockId b : m.rpo) {
            if (b == 0 || pre_meta[b].forbidden || g.blocks[b].header)
                continue;
            const IrBlock& B = m.blocks[b];
            if (B.dead || B.succs.size() != 2 || !B.term || m.insts[B.term].op != Op::CondBranch)
                continue;
            if (pre_meta[b].live_cnt < 24u || pre_meta[b].non_wrapper < 8u)
                continue;
            uint64_t hk = pre_meta[b].body_hash;
            hk = hash_mix(hk, B.group_uniform ? 1u : 0u);
            cbr_buckets[hk].push_back(b);
        }
        uint32_t split_cnt = 0;
        for (const auto& [hk, blks] : cbr_buckets) {
            if (blks.size() < 4u)
                continue;
            for (BlockId b : blks) {
                const BlockId b_term = BlockId(m.blocks.size());
                const std::vector<BlockId> old_succs = m.blocks[b].succs;
                const ValueId old_term = m.blocks[b].term;
                const bool gu = m.blocks[b].group_uniform;

                IrBlock tb;
                tb.id = b_term;
                tb.preds = {b};
                tb.succs = old_succs;
                tb.term = old_term;
                tb.group_uniform = gu;
                m.blocks.push_back(std::move(tb));

                m.insts[old_term].block = b_term;
                m.blocks[b].term = 0;
                m.blocks[b].succs = {b_term};
                IrInst br;
                br.op = Op::Branch;
                br.ty = Ty::Void;
                br.imm = uint64_t(b_term);
                br.orig_pc = m.insts[old_term].orig_pc;
                m.add(b, std::move(br));

                std::unordered_set<BlockId> uniq_s(old_succs.begin(), old_succs.end());
                for (BlockId s : uniq_s) {
                    if (s >= m.blocks.size() || m.blocks[s].dead)
                        continue;
                    for (BlockId& p : m.blocks[s].preds)
                        if (p == b)
                            p = b_term;
                    for (ValueId pid : m.blocks[s].phis) {
                        IrInst& pins = m.insts[pid];
                        if (pins.flags & IF_Dead)
                            continue;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                            if (BlockId(pins.extra[k + 1]) == b)
                                pins.extra[k + 1] = b_term;
                    }
                }
                split_cnt++;
            }
        }
        if (split_cnt > 0) {
            refresh_cfg_and_rpo(m, g);
            if (dbg)
                dbg.printf("[outline] split %u repeated heavy CondBranch headers\n", split_cnt);
        }
    }

    for (uint32_t round = 0; run_k2 && round < eff_max_rounds; round++) {
        const std::vector<uint32_t> ipdom = compute_ipdom(m);
        const uint32_t nb = uint32_t(m.blocks.size());

        // Map block -> RPO index for deterministic ordering.
        std::vector<uint32_t> rpo_idx(nb, kNo);
        for (uint32_t i = 0; i < m.rpo.size(); i++)
            rpo_idx[m.rpo[i]] = i;

        // 1. Precompute per-block metadata once per round in O(total insts), then discover all SESE candidates
        //    (H, ipdom^step[H]) into lightweight CandProtos (no body/body_pos/loc allocations until a bucket has >= 2
        //    entries and passes the profitability upper bound).
        const std::vector<BlockMeta> meta = build_block_meta(m, tree_mode);
        DiscoverScratch sc(nb);
        std::vector<CandProto> protos;
        std::unordered_map<uint64_t, std::vector<uint32_t>> buckets;
        std::unordered_map<uint64_t, std::vector<uint32_t>> topo_buckets;
        const bool enforce_prof = (opts.outline_min_region_insts == 0);
        const bool allow_parametric = enforce_prof && !dbo.outline_exact_only;
        for (BlockId H : m.rpo) {
            if (H == 0 || meta[H].forbidden)
                continue;
            uint32_t X = ipdom[H];
            for (uint32_t step = 0; step < kMaxPdomSteps && X < nb; step++) {
                CandProto proto;
                bool fatal_for_h = false;
                if (discover_region_proto(m, g, meta, H, X, eff_min_region_insts, allow_parametric, sc, proto,
                                          fatal_for_h, eff_min_param_insts)) {
                    const uint32_t idx = uint32_t(protos.size());
                    const uint64_t eh = proto.hash;
                    const uint64_t th = proto.topo_hash;
                    protos.push_back(std::move(proto));
                    if (th != 0)
                        topo_buckets[th].push_back(idx);
                    buckets[eh].push_back(idx);
                } else if (fatal_for_h) {
                    break;
                }
                const uint32_t nx = ipdom[X];
                if (nx == X)
                    break;
                X = nx;
            }
        }

        // 2a. Build parametric CFG-identical candidate classes via high-similarity greedy clustering so dissimilar
        //     variants split into clean clusters (>=65% pairwise match, >=60% all-shared, extra arms <= N) instead
        //     of one high-variant soup with thousands of join Phis and OpSelects.
        //     Materialize RegionCands strictly one bucket at a time and retain only the top kMaxKeptClasses classes
        //     so peak memory stays strictly bounded even on 88K-insn shaders like 22811.
        constexpr size_t kMaxKeptClasses = 8u;
        auto param_better = [](const ParamOutlineClass& a, const ParamOutlineClass& b) {
            if (a.net_savings != b.net_savings)
                return a.net_savings > b.net_savings;
            return a.insts.size() > b.insts.size();
        };
        std::vector<std::pair<uint64_t, std::vector<uint32_t>*>> param_buckets;
        for (auto& [th, idxs] : topo_buckets) {
            if (idxs.size() < 2)
                continue;
            uint32_t max_li = 0;
            for (uint32_t idx : idxs)
                max_li = std::max(max_li, protos[idx].live_insts);
            const uint64_t ub = uint64_t(idxs.size() - 1) * uint64_t(max_li);
            if (ub < eff_min_net_savings)
                continue;
            param_buckets.push_back({ub, &idxs});
        }
        std::sort(param_buckets.begin(), param_buckets.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<ParamOutlineClass> param_classes;
        for (auto& [ub, idxs_ptr] : param_buckets) {
            if (param_classes.size() >= kMaxKeptClasses && ub < param_classes.back().net_savings)
                break;
            auto& idxs = *idxs_ptr;
            std::sort(idxs.begin(), idxs.end(), [&](uint32_t a, uint32_t b) {
                if (rpo_idx[protos[a].H] != rpo_idx[protos[b].H])
                    return rpo_idx[protos[a].H] < rpo_idx[protos[b].H];
                return protos[a].nblocks < protos[b].nblocks;
            });
            std::vector<RegionCand> vec;
            vec.reserve(idxs.size());
            for (uint32_t idx : idxs)
                vec.push_back(materialize_region_cand(m, protos[idx], sc));
            std::vector<uint8_t> grouped(vec.size(), 0);
            for (size_t i = 0; i < vec.size(); i++) {
                if (grouped[i])
                    continue;
                std::vector<const RegionCand*> pool;
                pool.push_back(&vec[i]);
                std::unordered_set<BlockId> used(vec[i].blocks.begin(), vec[i].blocks.end());
                grouped[i] = 1;
                for (size_t j = i + 1; j < vec.size(); j++) {
                    if (grouped[j])
                        continue;
                    if (!regions_same_topology(m, *pool[0], vec[j]))
                        continue;
                    bool overlap = false;
                    for (BlockId b : vec[j].blocks)
                        if (used.count(b)) {
                            overlap = true;
                            break;
                        }
                    if (!overlap) {
                        if (used.count(vec[j].X))
                            overlap = true;
                        for (const RegionCand* prev : pool)
                            if (vec[j].loc.count(prev->X))
                                overlap = true;
                    }
                    if (overlap)
                        continue;
                    for (BlockId b : vec[j].blocks)
                        used.insert(b);
                    pool.push_back(&vec[j]);
                    grouped[j] = 1;
                }
                const uint32_t P = uint32_t(pool.size());
                if (P < 2)
                    continue;
                const uint32_t N = uint32_t(pool[0]->blocks.size());

                // Precompute per-block exact-match equivalence class IDs ONCE in O(P * N * blk_sz) so both the
                // pairwise similarity matrix and greedy cluster evaluation do O(1) integer compares instead of
                // repeatedly re-scanning block bodies (which stalls on 80x-repeated shaders like 22811).
                std::vector<std::vector<uint32_t>> blk_grp(P, std::vector<uint32_t>(N, 0));
                for (uint32_t bi = 0; bi < N; bi++) {
                    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> hbuckets;
                    uint32_t next_gid = 0;
                    for (uint32_t a = 0; a < P; a++) {
                        const auto& body = pool[a]->body[bi];
                        uint64_t bh = hash_mix(0x517cc1b727220a95ull, body.size());
                        for (ValueId id : body) {
                            const IrInst& ins = m.insts[id];
                            bh = hash_mix(bh, (uint64_t(ins.op) << 16) | (uint64_t(ins.ty) << 8) | ins.sub);
                            if (ins.op != Op::Const32 && ins.op != Op::Const64)
                                bh = hash_mix(bh, ins.imm);
                        }
                        auto& bvec = hbuckets[bh];
                        uint32_t gid = kNo;
                        for (const auto& [rep_a, rep_g] : bvec) {
                            if (block_bodies_exact_match(m, *pool[rep_a], *pool[a], bi)) {
                                gid = rep_g;
                                break;
                            }
                        }
                        if (gid == kNo) {
                            gid = next_gid++;
                            bvec.push_back({a, gid});
                        }
                        blk_grp[a][bi] = gid;
                    }
                }
                std::vector<std::vector<uint32_t>> sim(P, std::vector<uint32_t>(P, 0));
                for (uint32_t a = 0; a < P; a++) {
                    sim[a][a] = N;
                    for (uint32_t b = a + 1; b < P; b++) {
                        uint32_t eq = 0;
                        for (uint32_t bi = 0; bi < N; bi++)
                            if (blk_grp[a][bi] == blk_grp[b][bi])
                                eq++;
                        sim[a][b] = sim[b][a] = eq;
                    }
                }

                // Helper: evaluate a candidate subset `members` (indices into `pool`).
                auto eval_cluster = [&](const std::vector<uint32_t>& members, ParamOutlineClass& out_pc,
                                        uint32_t& out_extra_arms, bool build_full) {
                    const uint32_t K = uint32_t(members.size());
                    if (build_full) {
                        out_pc = ParamOutlineClass{};
                        out_pc.insts.reserve(K);
                        for (uint32_t idx : members)
                            out_pc.insts.push_back(*pool[idx]);
                        out_pc.shared.assign(N, 0);
                        out_pc.variants.resize(N);
                    }
                    uint64_t total_insts = 0, merged_insts = 0;
                    uint32_t shared_blks = 0, shared_insts = 0;
                    out_extra_arms = 0;
                    for (uint32_t j = 0; j < K; j++)
                        total_insts += pool[members[j]]->live_insts;
                    std::vector<uint32_t> seen_gids;
                    seen_gids.reserve(12);
                    for (uint32_t bi = 0; bi < N; bi++) {
                        seen_gids.clear();
                        if (build_full) {
                            auto& grps = out_pc.variants[bi];
                            for (uint32_t j = 0; j < K; j++) {
                                const uint32_t g_id = blk_grp[members[j]][bi];
                                size_t pos = seen_gids.size();
                                for (size_t gi = 0; gi < seen_gids.size(); gi++) {
                                    if (seen_gids[gi] == g_id) {
                                        pos = gi;
                                        break;
                                    }
                                }
                                if (pos == seen_gids.size()) {
                                    seen_gids.push_back(g_id);
                                    grps.push_back({j});
                                } else {
                                    grps[pos].push_back(j);
                                }
                            }
                            out_extra_arms += uint32_t(grps.size() - 1);
                            if (grps.size() == 1) {
                                out_pc.shared[bi] = 1;
                                shared_blks++;
                                const uint32_t sz = uint32_t(pool[members[0]]->body[bi].size() + 1);
                                shared_insts += sz;
                                merged_insts += sz;
                            } else {
                                const uint32_t pref = compute_common_prefix_len(m, out_pc.insts, bi);
                                const uint32_t suf = compute_common_suffix_len(m, out_pc.insts, bi, pref);
                                shared_insts += pref + suf;
                                merged_insts += pref + suf;
                                for (const auto& gvec : grps) {
                                    const size_t bsz = pool[members[gvec[0]]]->body[bi].size();
                                    const size_t mid = (bsz > pref + suf) ? (bsz - pref - suf) : 0;
                                    merged_insts += mid + 3;
                                }
                                // Account for dispatch tree + join Phis + downstream OpSelect chains per variant arm.
                                merged_insts += uint64_t(grps.size() - 1) * 24u;
                            }
                        } else {
                            for (uint32_t j = 0; j < K; j++) {
                                const uint32_t g_id = blk_grp[members[j]][bi];
                                bool found = false;
                                for (uint32_t sg : seen_gids)
                                    if (sg == g_id) {
                                        found = true;
                                        break;
                                    }
                                if (!found)
                                    seen_gids.push_back(g_id);
                            }
                            out_extra_arms += uint32_t(seen_gids.size() - 1);
                            if (seen_gids.size() == 1)
                                shared_blks++;
                        }
                    }
                    out_pc.shared_blks = shared_blks;
                    out_pc.shared_insts = shared_insts;
                    out_pc.net_savings = (total_insts > merged_insts) ? (total_insts - merged_insts) : 0;
                };

                // Greedy high-similarity clustering over `pool`.
                // Allow merging large K (e.g. all 10 BVH copies into ONE body) as long as >=65% pairwise match,
                // >=60% all-shared blocks, and total extra variant arms <= N (avg <= 2 arms/block). Keep min_net_sav
                // high (4,500 IR insts) so we only split the outer dispatch switch for large traversal bodies (not
                // medium high-boundary regions that double switch cases and slow down guarded pipeline compiles).
                const uint32_t min_pair_pct = 65u;
                const uint32_t min_shared_pct = 60u;
                const uint32_t min_net_sav = eff_min_net_savings;
                std::vector<uint8_t> taken(P, 0);
                while (true) {
                    uint32_t best_a = kNo, best_b = kNo, best_s = 0;
                    for (uint32_t a = 0; a < P; a++) {
                        if (taken[a])
                            continue;
                        for (uint32_t b = a + 1; b < P; b++) {
                            if (taken[b])
                                continue;
                            if (sim[a][b] > best_s) {
                                best_s = sim[a][b];
                                best_a = a;
                                best_b = b;
                            }
                        }
                    }
                    if (best_a == kNo || best_s * 100u < N * min_pair_pct)
                        break;

                    std::vector<uint32_t> members{best_a, best_b};
                    taken[best_a] = taken[best_b] = 1;

                    while (true) {
                        uint32_t cand_c = kNo, cand_min_s = 0;
                        for (uint32_t c = 0; c < P; c++) {
                            if (taken[c])
                                continue;
                            uint32_t ms = N;
                            for (uint32_t x : members)
                                ms = std::min(ms, sim[c][x]);
                            if (ms > cand_min_s) {
                                cand_min_s = ms;
                                cand_c = c;
                            }
                        }
                        if (cand_c == kNo || cand_min_s * 100u < N * min_pair_pct)
                            break;
                        std::vector<uint32_t> trial = members;
                        trial.push_back(cand_c);
                        ParamOutlineClass trial_pc;
                        uint32_t extra_arms = 0;
                        eval_cluster(trial, trial_pc, extra_arms, /*build_full=*/false);
                        if (trial_pc.shared_blks * 100u < N * min_shared_pct || extra_arms > N)
                            break;
                        members.push_back(cand_c);
                        taken[cand_c] = 1;
                    }

                    std::sort(members.begin(), members.end()); // preserve RPO order
                    if (param_classes.size() >= kMaxKeptClasses) {
                        uint64_t m_tot = 0;
                        uint32_t m_min = ~0u;
                        for (uint32_t m_idx : members) {
                            m_tot += pool[m_idx]->live_insts;
                            m_min = std::min(m_min, pool[m_idx]->live_insts);
                        }
                        if (m_tot - m_min < param_classes.back().net_savings)
                            continue;
                    }
                    ParamOutlineClass pc;
                    uint32_t extra_arms = 0;
                    eval_cluster(members, pc, extra_arms, /*build_full=*/true);
                    uint64_t total_insts = 0;
                    for (const RegionCand& rc : pc.insts)
                        total_insts += rc.live_insts;
                    const uint64_t merged_insts = total_insts - pc.net_savings;
                    if (pc.shared_blks >= 4 && pc.shared_blks * 100u >= N * min_shared_pct && extra_arms <= N &&
                        merged_insts * 100u <= total_insts * 65u && pc.net_savings >= min_net_sav) {
                        param_classes.push_back(std::move(pc));
                        std::sort(param_classes.begin(), param_classes.end(), param_better);
                        if (param_classes.size() > kMaxKeptClasses)
                            param_classes.resize(kMaxKeptClasses);
                    }
                }
            }
        }
        std::sort(param_classes.begin(), param_classes.end(), param_better);

        // 2. Partition each bucket with >= 2 candidates (passing the profitability upper bound) into
        //    pairwise-isomorphic, block-disjoint classes. Precompute `phi_use_blks` lazily only if at least one
        //    exact bucket survives the size + profitability pre-filter.
        auto exact_better = [](const OutlineClass& a, const OutlineClass& b) {
            if (a.savings != b.savings)
                return a.savings > b.savings;
            return a.insts.size() > b.insts.size();
        };
        std::vector<std::pair<uint64_t, std::vector<uint32_t>*>> exact_buckets;
        for (auto& [h, idxs] : buckets) {
            if (idxs.size() < 2)
                continue;
            uint32_t max_li = 0;
            for (uint32_t idx : idxs)
                max_li = std::max(max_li, protos[idx].live_insts);
            const uint64_t ub = uint64_t(idxs.size() - 1) * uint64_t(max_li);
            if (enforce_prof && ub <= uint64_t(idxs.size()) * eff_per_call_base + eff_min_net_savings)
                continue;
            exact_buckets.push_back({ub, &idxs});
        }
        std::sort(exact_buckets.begin(), exact_buckets.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<std::vector<BlockId>> phi_use_blks;
        if (!exact_buckets.empty())
            build_phi_use_blks(phi_use_blks);
        std::vector<OutlineClass> classes;
        for (auto& [ub, idxs_ptr] : exact_buckets) {
            if (classes.size() >= kMaxKeptClasses && ub < classes.back().savings)
                break;
            auto& idxs = *idxs_ptr;
            std::sort(idxs.begin(), idxs.end(), [&](uint32_t a, uint32_t b) {
                if (rpo_idx[protos[a].H] != rpo_idx[protos[b].H])
                    return rpo_idx[protos[a].H] < rpo_idx[protos[b].H];
                return protos[a].nblocks < protos[b].nblocks;
            });
            std::vector<RegionCand> vec;
            vec.reserve(idxs.size());
            for (uint32_t idx : idxs)
                vec.push_back(materialize_region_cand(m, protos[idx], sc));
            std::vector<uint8_t> grouped(vec.size(), 0);
            for (size_t i = 0; i < vec.size(); i++) {
                if (grouped[i])
                    continue;
                OutlineClass cls;
                cls.insts.push_back(vec[i]);
                IsoMatch self_m;
                if (!regions_isomorphic(m, vec[i], vec[i], self_m, phi_use_blks, &cls.sites, nullptr))
                    continue;
                cls.matches.push_back(std::move(self_m));
                std::unordered_set<BlockId> used(vec[i].blocks.begin(), vec[i].blocks.end());
                grouped[i] = 1;

                for (size_t j = i + 1; j < vec.size(); j++) {
                    if (grouped[j])
                        continue;
                    bool overlap = false;
                    for (BlockId b : vec[j].blocks)
                        if (used.count(b)) {
                            overlap = true;
                            break;
                        }
                    if (!overlap) {
                        // Also avoid adjacent X_a in R_b or X_b in R_a within the same batch (outlined next round).
                        if (used.count(vec[j].X))
                            overlap = true;
                        for (const RegionCand& prev : cls.insts)
                            if (vec[j].loc.count(prev.X))
                                overlap = true;
                    }
                    if (overlap)
                        continue;
                    IsoMatch im;
                    if (regions_isomorphic(m, cls.insts[0], vec[j], im, phi_use_blks, nullptr, &cls.sites)) {
                        for (BlockId b : vec[j].blocks)
                            used.insert(b);
                        cls.insts.push_back(vec[j]);
                        cls.matches.push_back(std::move(im));
                        grouped[j] = 1;
                    }
                }
                if (cls.insts.size() >= 2) {
                    cls.savings = uint64_t(cls.insts.size() - 1) * uint64_t(cls.insts[0].live_insts);
                    if (!enforce_prof ||
                        cls.savings > uint64_t(cls.insts.size()) * eff_per_call_base + eff_min_net_savings) {
                        classes.push_back(std::move(cls));
                        std::sort(classes.begin(), classes.end(), exact_better);
                        if (classes.size() > kMaxKeptClasses)
                            classes.resize(kMaxKeptClasses);
                    }
                }
            }
        }
        if (classes.empty() && param_classes.empty())
            break;

        // 3. Priority: largest total instruction savings first across both exact and parametric classes!
        std::sort(classes.begin(), classes.end(), exact_better);

        if (dbg && round == 0 && !param_classes.empty()) {
            const auto& pc = param_classes[0];
            const uint32_t K = uint32_t(pc.insts.size()), N = uint32_t(pc.insts[0].blocks.size());
            dbg.printf("[outline] top param class: K=%u N=%u shared=%u\n", K, N, pc.shared_blks);
            for (uint32_t a = 0; a < K; a++) {
                std::string row;
                appendf(row, "  j=%u (insts=%u): ", a, pc.insts[a].live_insts);
                for (uint32_t b = 0; b < K; b++) {
                    uint32_t eq = 0;
                    for (uint32_t bi = 0; bi < N; bi++)
                        if (block_bodies_exact_match(m, pc.insts[a], pc.insts[b], bi))
                            eq++;
                    appendf(row, "%3u ", eq);
                }
                row.push_back('\n');
                dbg.write(row);
            }
            uint32_t v_hist[12] = {};
            uint32_t diff_sz = 0, diff_op = 0;
            for (uint32_t bi = 0; bi < N; bi++) {
                const size_t nv = pc.variants[bi].size();
                v_hist[std::min<size_t>(nv, 11)]++;
                if (nv > 1) {
                    bool same_sz = true;
                    const size_t s0 = pc.insts[0].body[bi].size();
                    for (uint32_t j = 1; j < K; j++)
                        if (pc.insts[j].body[bi].size() != s0)
                            same_sz = false;
                    if (same_sz)
                        diff_op++;
                    else
                        diff_sz++;
                }
            }
            std::string hist = "  variant_count hist (1..10): ";
            for (int k = 1; k <= 10; k++)
                appendf(hist, "v%d=%u ", k, v_hist[k]);
            appendf(hist, "| diff_same_size=%u diff_diff_size=%u\n", diff_op, diff_sz);
            dbg.write(hist);
            int shown = 0;
            for (uint32_t bi = 0; bi < N && shown < 5; bi++) {
                if (pc.variants[bi].size() <= 1)
                    continue;
                shown++;
                const auto& g0 = pc.variants[bi][0];
                const auto& g1 = pc.variants[bi][1];
                const auto& b0 = pc.insts[g0[0]].body[bi];
                const auto& b1 = pc.insts[g1[0]].body[bi];
                dbg.printf("  diff blk bi=%u (V=%zu): g0(j=%u,sz=%zu) vs g1(j=%u,sz=%zu)\n", bi, pc.variants[bi].size(),
                           g0[0], b0.size(), g1[0], b1.size());
                const size_t lim = std::min<size_t>(std::max(b0.size(), b1.size()), 12);
                for (size_t k = 0; k < lim; k++) {
                    const char* s0 = k < b0.size() ? op_name(m.insts[b0[k]].op) : "---";
                    const char* s1 = k < b1.size() ? op_name(m.insts[b1[k]].op) : "---";
                    const uint64_t i0 = k < b0.size() ? m.insts[b0[k]].imm : 0;
                    const uint64_t i1 = k < b1.size() ? m.insts[b1[k]].imm : 0;
                    dbg.printf("    [%2zu] %-14s(imm=%llx)  |  %-14s(imm=%llx)\n", k, s0, (unsigned long long)i0, s1,
                               (unsigned long long)i1);
                }
            }
        }
        const uint64_t best_exact = classes.empty() ? 0 : classes[0].savings;
        const uint64_t best_param = param_classes.empty() ? 0 : param_classes[0].net_savings;
        if (dbg && round < 10) {
            dbg.printf("[outline] round %u: live=%u exact=%zu(best=%llu) param=%zu(best=%llu)\n", round,
                       count_live_insts(m), classes.size(), (unsigned long long)best_exact, param_classes.size(),
                       (unsigned long long)best_param);
        }

        // Apply the top winning class (parametric or exact) in this round, then immediately refresh CFG/RPO.
        bool any_outlined = false;
        if (best_param > best_exact) {
            for (ParamOutlineClass& pc : param_classes) {
                if (apply_parametric_outline_class(m, g, pc, st, dbg)) {
                    if (dbg) {
                        const auto& fn = m.outlined.back();
                        dbg.printf("[outline]   -> PARAM fn%zu: K=%zu blks=%zu(shared=%u) sav=%llu params=%zu "
                                   "rets=%zu xlane=%d\n",
                                   m.outlined.size() - 1, pc.insts.size(), pc.insts[0].blocks.size(), pc.shared_blks,
                                   (unsigned long long)pc.net_savings, fn.params.size(), fn.ret_vals.size(),
                                   fn.has_cross_lane ? 1 : 0);
                    }
                    any_outlined = true;
                    break;
                }
            }
        }
        if (!any_outlined) {
            for (OutlineClass& cls : classes) {
                if (apply_outline_class(m, g, cls, enforce_prof, st, eff_min_net_savings, tree_mode, dbg)) {
                    if (dbg) {
                        const auto& fn = m.outlined.back();
                        dbg.printf("[outline]   -> EXACT fn%zu: K=%zu blks=%zu insts=%u params=%zu rets=%zu xlane=%d\n",
                                   m.outlined.size() - 1, cls.insts.size(), cls.insts[0].blocks.size(),
                                   cls.insts[0].live_insts, fn.params.size(), fn.ret_vals.size(),
                                   fn.has_cross_lane ? 1 : 0);
                    }
                    any_outlined = true;
                    break;
                }
            }
        }
        if (!any_outlined && best_param <= best_exact) {
            for (ParamOutlineClass& pc : param_classes) {
                if (apply_parametric_outline_class(m, g, pc, st, dbg)) {
                    if (dbg) {
                        const auto& fn = m.outlined.back();
                        dbg.printf("[outline]   -> PARAM fn%zu: K=%zu blks=%zu(shared=%u) sav=%llu params=%zu "
                                   "rets=%zu xlane=%d\n",
                                   m.outlined.size() - 1, pc.insts.size(), pc.insts[0].blocks.size(), pc.shared_blks,
                                   (unsigned long long)pc.net_savings, fn.params.size(), fn.ret_vals.size(),
                                   fn.has_cross_lane ? 1 : 0);
                    }
                    any_outlined = true;
                    break;
                }
            }
        }
        if (!any_outlined)
            break;

        refresh_cfg_and_rpo(m, g);
        if (dbg) {
            std::string verr;
            if (!verify_ir(m, g, verr))
                dbg.printf("[outline] VERIFY FAIL after round %u: %s\n", round, verr.c_str());
        }
    }
    if (run_k2 && m.outlined.size() == outlined_before)
        restore_canonicalize(m, canon_undo);

    // Opt-in spill-budgeted K=1 cold-region outlining (DebugOptions::outline_cold, default OFF).
    // Kept opt-in by default because current driver interprocedural ABI-call allocators spill the caller frame even
    // for low-boundary (<=23 live values, zero Private vars) DontInline helpers.
    if (cold_enabled && m.outlined.size() == outlined_before) {
        ColdOutlineConfig ccfg;
        ccfg.audit_only = dbo.outline_cold == 2;
        ccfg.log = TraceLog(dbo.outline_log || ccfg.audit_only, dbo.trace);
        ccfg.min_module_insts = dbo.outline_cold_min_insts.value_or(ccfg.min_module_insts);
        ccfg.min_region_insts = dbo.outline_cold_min_region.value_or(ccfg.min_region_insts);
        if (dbo.outline_cold_max_boundary)
            ccfg.max_boundary = ccfg.max_params = ccfg.max_returns = *dbo.outline_cold_max_boundary;
        ccfg.max_regions = dbo.outline_cold_max_regions.value_or(ccfg.max_regions);
        ccfg.max_loop_depth = dbo.outline_cold_max_loop_depth.value_or(ccfg.max_loop_depth);
        if (dbo.outline_cold_any_arm)
            ccfg.require_branch_arm = false;
        apply_cold_spill_budget_outlining(m, g, ccfg, st);
    }

    // Monolithic-function SPIR-V splitting trigger: when no K>=2 outlining fired and the remaining live CFG still
    // exceeds `split_min_blks` (e.g. 22813 CS_ScreenProbes_ActivateRays: 13,890 IR blocks / 25,654 SPIR-V blocks ->
    // quadratic driver compile >120 s on RTX 5080), push an empty OutlinedFn sentinel so spv_outline.cpp splits the
    // structurized SPIR-V body at disjoint OpSelectionMerge boundaries into DontInline OpFunctions.
    const uint32_t live_blks = count_live_blks();
    if (live_blks >= split_min_blks && m.outlined.empty())
        m.outlined.push_back(OutlinedFn{});

    if (m.outlined.size() == outlined_before) {
        for (ValueId v : stamped_hl)
            if (v && v < m.insts.size())
                m.insts[v].flags &= ~IF_OutlineHalfLocal;
    } else if (have_pre_wm) {
        m.pre_outline_valid = true;
        m.pre_outline_mode = pre_wm.mode;
        m.pre_outline_sg = pre_sg;
        m.pre_outline_eo = pre_wm.subgroup_early_outs;
        m.pre_outline_req_passes = pre_wm.required_passes;
    }
}

} // namespace xlat::ir
