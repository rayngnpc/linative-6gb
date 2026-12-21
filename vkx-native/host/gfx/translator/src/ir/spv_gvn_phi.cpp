// Steps 7a and 7b: Disjoint-region Function-slot coloring and post-mem2reg OpPhi simplification.
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void gvn_color_function_slots(spv::Module& m, GvnModuleInfo& info) {
    uint32_t& cur_bound = info.cur_bound;
    const auto& int_ty_words = info.int_ty_words;
    const auto& id_type = info.id_type;
    auto& deco_bits = info.deco_bits;
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };
    auto rebuild_deco_bits = [&]() { info.rebuild_deco_bits(m); };

    // 7a. Disjoint-region Function-variable slot coloring for any undecorated plain Function variables that survived
    //     Step 7 (e.g. Phi word-budget overflows or OpSwitch state-machine dispatchers). Computes exact forward-reach
    //     intersected with backward liveness per surviving slot and greedily reuses slots of identical pointer type
    //     whose active block sets are strictly disjoint.
    {
        bool any_fvar = false;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpVariable && wc == 4 && m.code[i + 3] == spv::Function) {
                any_fvar = true;
                break;
            }
            i += wc;
        }
        const std::vector<FnSpan> fns7a = any_fvar ? collect_spv_funcs(m.code) : std::vector<FnSpan>{};
        std::vector<uint32_t> slot_alias;
        std::vector<uint8_t> slot_drop;
        std::vector<int32_t> blk_of7a;
        if (any_fvar) {
            slot_alias.assign(cur_bound, 0);
            slot_drop.assign(cur_bound, 0);
            blk_of7a.assign(cur_bound, -1);
        }
        bool colored_any = false;

        for (const FnSpan& fn : fns7a) {
            std::vector<BlockSpan> blks;
            std::vector<uint32_t> lbls;
            struct FVarCand {
                uint32_t id = 0;
                uint32_t pty = 0;
                bool bad = false;
                std::vector<uint32_t> store_blks;
                std::vector<uint32_t> rbw_blks;
                std::vector<uint32_t> access_blks;
            };
            std::unordered_map<uint32_t, size_t> fvar_idx;
            std::vector<FVarCand> cands;
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > fn.end)
                    break;
                if (op == spv::OpLabel && wc >= 2 && m.code[i + 1] < cur_bound) {
                    if (!blks.empty())
                        blks.back().end = i;
                    blk_of7a[m.code[i + 1]] = int32_t(blks.size());
                    lbls.push_back(m.code[i + 1]);
                    blks.push_back({i, fn.end});
                } else if (op == spv::OpFunctionEnd && !blks.empty()) {
                    blks.back().end = i;
                } else if (op == spv::OpVariable && wc == 4 && m.code[i + 3] == spv::Function &&
                           m.code[i + 2] < cur_bound && !deco_bits[m.code[i + 2]]) {
                    fvar_idx[m.code[i + 2]] = cands.size();
                    cands.push_back({m.code[i + 2], m.code[i + 1], false, {}, {}, {}});
                }
                i += wc;
            }
            const size_t nb = blks.size();
            if (cands.size() < 2 || nb == 0) {
                for (uint32_t l : lbls)
                    blk_of7a[l] = -1;
                continue;
            }

            std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
            std::vector<uint8_t> seen_in_blk(cands.size(), 0);
            std::vector<uint32_t> touched_in_blk;
            for (size_t b = 0; b < nb; b++) {
                touched_in_blk.clear();
                size_t last_off = blks[b].start;
                for (size_t i = blks[b].start; i < blks[b].end;) {
                    const uint32_t wc = m.code[i] >> 16;
                    const uint16_t op = uint16_t(m.code[i] & 0xffff);
                    if (!wc || i + wc > blks[b].end)
                        break;
                    last_off = i;
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t id = m.code[i + k];
                        auto it = fvar_idx.find(id);
                        if (it == fvar_idx.end())
                            return;
                        const size_t ci = it->second;
                        FVarCand& c = cands[ci];
                        const bool is_plain_ld =
                            (op == spv::OpLoad && k == 3 && wc <= 6 && (wc < 5 || (m.code[i + 4] & MemVolatile) == 0));
                        const bool is_plain_st =
                            (op == spv::OpStore && k == 1 && wc <= 5 && (wc < 4 || (m.code[i + 3] & MemVolatile) == 0));
                        if (!is_plain_ld && !is_plain_st) {
                            c.bad = true;
                            return;
                        }
                        if (!seen_in_blk[ci]) {
                            seen_in_blk[ci] = 1;
                            touched_in_blk.push_back(uint32_t(ci));
                            c.access_blks.push_back(uint32_t(b));
                            if (is_plain_ld)
                                c.rbw_blks.push_back(uint32_t(b));
                        }
                        if (is_plain_st) {
                            if (c.store_blks.empty() || c.store_blks.back() != uint32_t(b))
                                c.store_blks.push_back(uint32_t(b));
                        }
                    });
                    i += wc;
                }
                for (uint32_t ci : touched_in_blk)
                    seen_in_blk[ci] = 0;

                const uint32_t twc = m.code[last_off] >> 16;
                for_each_term_target(&m.code[last_off], twc, id_type, int_ty_words, [&](uint32_t l) {
                    if (l < cur_bound && blk_of7a[l] >= 0) {
                        const uint32_t t = uint32_t(blk_of7a[l]);
                        if (std::find(succ[b].begin(), succ[b].end(), t) == succ[b].end()) {
                            succ[b].push_back(t);
                            pred[t].push_back(uint32_t(b));
                        }
                    }
                });
            }

            const size_t bnw = (nb + 63u) / 64u;
            std::vector<uint32_t> st_mark(nb, 0), fwd_mark(nb, 0), bwd_mark(nb, 0), wl;
            uint32_t stp = 0;
            struct ActiveSlot {
                size_t ci;
                uint32_t pty;
                uint32_t popcnt;
                std::vector<uint64_t> bits;
            };
            std::vector<ActiveSlot> active;
            active.reserve(cands.size());
            for (size_t ci = 0; ci < cands.size(); ci++) {
                const FVarCand& c = cands[ci];
                if (c.bad || c.access_blks.empty())
                    continue;
                ++stp;
                for (uint32_t sb : c.store_blks)
                    st_mark[sb] = stp;
                // Forward reachability from stores.
                wl.clear();
                for (uint32_t sb : c.store_blks) {
                    if (fwd_mark[sb] != stp) {
                        fwd_mark[sb] = stp;
                        wl.push_back(sb);
                    }
                }
                while (!wl.empty()) {
                    const uint32_t u = wl.back();
                    wl.pop_back();
                    for (uint32_t s : succ[u]) {
                        if (fwd_mark[s] != stp) {
                            fwd_mark[s] = stp;
                            wl.push_back(s);
                        }
                    }
                }
                // Backward liveness from read-before-write blocks, stopping at stores.
                wl.clear();
                for (uint32_t rb : c.rbw_blks) {
                    if (bwd_mark[rb] != stp) {
                        bwd_mark[rb] = stp;
                        wl.push_back(rb);
                    }
                }
                while (!wl.empty()) {
                    const uint32_t u = wl.back();
                    wl.pop_back();
                    for (uint32_t p : pred[u]) {
                        if (st_mark[p] == stp)
                            continue;
                        if (bwd_mark[p] != stp) {
                            bwd_mark[p] = stp;
                            wl.push_back(p);
                        }
                    }
                }
                std::vector<uint64_t> bits(bnw, 0);
                uint32_t pop = 0;
                for (uint32_t ab : c.access_blks) {
                    if (!bit_get(bits.data(), ab)) {
                        bit_set(bits.data(), ab);
                        pop++;
                    }
                }
                for (size_t b = 0; b < nb; b++) {
                    if (fwd_mark[b] != stp)
                        continue;
                    bool lo = bwd_mark[b] == stp;
                    if (!lo) {
                        for (uint32_t s : succ[b]) {
                            if (bwd_mark[s] == stp) {
                                lo = true;
                                break;
                            }
                        }
                    }
                    if (lo && !bit_get(bits.data(), uint32_t(b))) {
                        bit_set(bits.data(), uint32_t(b));
                        pop++;
                    }
                }
                active.push_back({ci, c.pty, pop, std::move(bits)});
            }

            // Greedy graph coloring per pointer type (largest active region first).
            std::sort(active.begin(), active.end(), [](const ActiveSlot& a, const ActiveSlot& b) {
                if (a.pty != b.pty)
                    return a.pty < b.pty;
                if (a.popcnt != b.popcnt)
                    return a.popcnt > b.popcnt;
                return a.ci < b.ci;
            });
            struct ColorBin {
                uint32_t rep_id;
                std::vector<uint64_t> bits;
            };
            std::vector<ColorBin> bins;
            uint32_t cur_pty = ~0u;
            for (ActiveSlot& as : active) {
                if (as.pty != cur_pty) {
                    bins.clear();
                    cur_pty = as.pty;
                }
                const uint32_t vid = cands[as.ci].id;
                bool placed = false;
                for (ColorBin& bin : bins) {
                    bool ov = false;
                    for (size_t w = 0; w < bnw; w++) {
                        if (bin.bits[w] & as.bits[w]) {
                            ov = true;
                            break;
                        }
                    }
                    if (!ov) {
                        for (size_t w = 0; w < bnw; w++)
                            bin.bits[w] |= as.bits[w];
                        slot_alias[vid] = bin.rep_id;
                        slot_drop[vid] = 1;
                        colored_any = true;
                        placed = true;
                        break;
                    }
                }
                if (!placed)
                    bins.push_back({vid, std::move(as.bits)});
            }

            for (uint32_t l : lbls)
                blk_of7a[l] = -1;
        }

        if (colored_any) {
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size());
            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > m.code.size())
                    break;
                const bool drop =
                    (op == spv::OpVariable && wc >= 3 && m.code[i + 2] < cur_bound && slot_drop[m.code[i + 2]]);
                if (!drop) {
                    const size_t dst = new_code.size();
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t id = new_code[dst + k];
                        if (id < cur_bound && slot_alias[id])
                            new_code[dst + k] = slot_alias[id];
                    });
                }
                i += wc;
            }
            m.code = std::move(new_code);
            strip_removed_meta(slot_drop);
            rebuild_deco_bits();
        }
    }
}

void gvn_simplify_phis(spv::Module& m, GvnModuleInfo& info) {
    const uint32_t bound = info.bound;
    uint32_t& cur_bound = info.cur_bound;
    const auto& int_ty_words = info.int_ty_words;
    const auto& id_type = info.id_type;
    auto& deco_bits = info.deco_bits;
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };
    auto rebuild_deco_bits = [&]() { info.rebuild_deco_bits(m); };

    // 7b. Post-mem2reg OpPhi simplification: trivial OpPhi collapse, duplicate OpPhi CSE, and complementary
    //     OpUndef-Phi coalescing. When two undecorated OpPhis of the same type in the same non-self-loop block
    //     have disjoint non-OpUndef predecessor sets (e.g. outlined state-machine merges), merging them
    //     into one OpPhi is an exact refinement of OpUndef that strictly reduces live registers at every point
    //     and cascades duplicate OpPhi collapses downstream.
    {
        std::vector<uint8_t> is_undef_g(cur_bound, 0);
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
            if (!wc || i + wc > m.globals.size())
                break;
            if (op == spv::OpUndef && wc == 3 && m.globals[i + 2] < cur_bound)
                is_undef_g[m.globals[i + 2]] = 1;
            i += wc;
        }
        for (int round = 0; round < 4; round++) {
            struct InstRec7b {
                size_t off;
                uint32_t wc;
                uint16_t op;
                uint32_t blk_lbl;
            };
            std::vector<InstRec7b> insts;
            insts.reserve(m.code.size() / 4);
            std::vector<uint8_t> self_loop_lbl(cur_bound, 0);
            uint32_t cur_lbl = 0;
            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > m.code.size())
                    break;
                if (op == spv::OpFunction || op == spv::OpFunctionEnd)
                    cur_lbl = 0;
                else if (op == spv::OpLabel && wc >= 2)
                    cur_lbl = m.code[i + 1];
                else if (cur_lbl && cur_lbl < cur_bound) {
                    if (op == spv::OpBranch && wc >= 2 && m.code[i + 1] == cur_lbl)
                        self_loop_lbl[cur_lbl] = 1;
                    else if (op == spv::OpBranchConditional && wc >= 4 &&
                             (m.code[i + 2] == cur_lbl || m.code[i + 3] == cur_lbl))
                        self_loop_lbl[cur_lbl] = 1;
                    else if (op == spv::OpSwitch && wc >= 3) {
                        if (m.code[i + 2] == cur_lbl)
                            self_loop_lbl[cur_lbl] = 1;
                        const uint32_t sel = m.code[i + 1];
                        const uint32_t sel_ty = sel < id_type.size() ? id_type[sel] : 0u;
                        const uint32_t lit_w = sel_ty < bound ? int_ty_words[sel_ty] : 1u;
                        const uint32_t step = lit_w + 1u;
                        for (uint32_t k = 3u + lit_w; k < wc; k += step)
                            if (m.code[i + k] == cur_lbl)
                                self_loop_lbl[cur_lbl] = 1;
                    }
                }
                insts.push_back({i, wc, op, cur_lbl});
                i += wc;
            }

            std::vector<uint8_t> drop_ix(insts.size(), 0);
            std::vector<uint8_t> drop_id(cur_bound, 0);
            std::vector<uint32_t> alias(cur_bound, 0);
            auto resolve_a = [&](uint32_t id) -> uint32_t {
                if (id >= cur_bound || !alias[id])
                    return id;
                uint32_t r = id;
                int lim = 256;
                while (r < cur_bound && alias[r] && --lim > 0)
                    r = alias[r];
                while (id < cur_bound && alias[id] && alias[id] != r) {
                    const uint32_t nxt = alias[id];
                    alias[id] = r;
                    id = nxt;
                }
                return r;
            };

            bool round_changed = false;
            for (size_t j = 0; j < insts.size();) {
                if (insts[j].op != spv::OpLabel) {
                    j++;
                    continue;
                }
                const uint32_t blbl = m.code[insts[j].off + 1];
                size_t k = j + 1;
                while (k < insts.size() && insts[k].op == spv::OpPhi)
                    k++;
                const size_t nphi = k - (j + 1);
                if (nphi == 0) {
                    j = k;
                    continue;
                }

                struct PhiRec {
                    size_t ix;
                    uint32_t ty, rid;
                    uint8_t deco;
                    std::vector<std::pair<uint32_t, uint32_t>> pairs; // (pred_lbl, val) sorted by pred_lbl
                    uint64_t def_mask = 0;
                    bool eligible_coal = false;
                };
                std::vector<PhiRec> phis;
                phis.reserve(nphi);
                std::unordered_set<uint32_t> blk_phi_rids;
                blk_phi_rids.reserve(nphi * 2);
                for (size_t pi = j + 1; pi < k; pi++) {
                    const InstRec7b& ir = insts[pi];
                    if (ir.wc < 5 || (ir.wc & 1u) == 0)
                        continue;
                    const uint32_t rid = m.code[ir.off + 2];
                    if (rid < cur_bound)
                        blk_phi_rids.insert(rid);
                }

                // Pass 1 in block: resolve aliases, trivial collapse, and exact duplicate CSE.
                std::unordered_map<std::string, uint32_t> dup_tbl;
                for (size_t pi = j + 1; pi < k; pi++) {
                    const InstRec7b& ir = insts[pi];
                    if (ir.wc < 5 || (ir.wc & 1u) == 0)
                        continue;
                    const uint32_t ty = m.code[ir.off + 1], rid = m.code[ir.off + 2];
                    if (rid >= cur_bound)
                        continue;
                    const uint8_t dc = deco_bits[rid];
                    const size_t np = (ir.wc - 3u) / 2u;
                    PhiRec rec;
                    rec.ix = pi;
                    rec.ty = ty;
                    rec.rid = rid;
                    rec.deco = dc;
                    rec.pairs.reserve(np);
                    uint32_t same = 0;
                    bool trivial = (dc == 0);
                    bool has_self_or_peer = false;
                    for (size_t p = 0; p < np; p++) {
                        const uint32_t v = resolve_a(m.code[ir.off + 3u + 2u * p]);
                        const uint32_t pl = m.code[ir.off + 4u + 2u * p];
                        rec.pairs.push_back({pl, v});
                        if (v == rid || blk_phi_rids.count(v))
                            has_self_or_peer = true;
                        if (v != rid) {
                            if (!same)
                                same = v;
                            else if (same != v)
                                trivial = false;
                        }
                    }
                    if (trivial && same && same != rid) {
                        alias[rid] = same;
                        drop_ix[pi] = 1;
                        drop_id[rid] = 1;
                        round_changed = true;
                        continue;
                    }
                    std::sort(rec.pairs.begin(), rec.pairs.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                    std::string key;
                    key.reserve(8 + np * 8);
                    key.append(reinterpret_cast<const char*>(&ty), 4);
                    key.push_back(char(dc));
                    for (const auto& [pl, v] : rec.pairs) {
                        key.append(reinterpret_cast<const char*>(&pl), 4);
                        key.append(reinterpret_cast<const char*>(&v), 4);
                    }
                    auto [dit, dins] = dup_tbl.emplace(std::move(key), rid);
                    if (!dins) {
                        alias[rid] = dit->second;
                        drop_ix[pi] = 1;
                        drop_id[rid] = 1;
                        round_changed = true;
                        continue;
                    }
                    if (dc == 0 && !has_self_or_peer && np >= 2 && np <= 64 &&
                        (blbl >= cur_bound || !self_loop_lbl[blbl])) {
                        uint64_t dm = 0;
                        for (size_t p = 0; p < np; p++) {
                            const uint32_t v = rec.pairs[p].second;
                            if (v >= cur_bound || !is_undef_g[v])
                                dm |= (uint64_t(1) << p);
                        }
                        const uint64_t full = (np == 64) ? ~uint64_t(0) : ((uint64_t(1) << np) - 1ull);
                        if (dm != 0 && dm != full) {
                            rec.def_mask = dm;
                            rec.eligible_coal = true;
                        }
                    }
                    phis.push_back(std::move(rec));
                }

                // Pass 2 in block: complementary OpUndef-Phi coalescing per (type, sorted pred labels).
                std::unordered_map<std::string, std::vector<size_t>> coal_groups;
                for (size_t i = 0; i < phis.size(); i++) {
                    if (!phis[i].eligible_coal)
                        continue;
                    std::string gkey;
                    gkey.reserve(4 + phis[i].pairs.size() * 4);
                    gkey.append(reinterpret_cast<const char*>(&phis[i].ty), 4);
                    for (const auto& [pl, _] : phis[i].pairs)
                        gkey.append(reinterpret_cast<const char*>(&pl), 4);
                    coal_groups[std::move(gkey)].push_back(i);
                }
                for (auto& [_, grp] : coal_groups) {
                    if (grp.size() < 2)
                        continue;
                    std::sort(grp.begin(), grp.end(), [&](size_t a, size_t b) {
                        const int pa = __builtin_popcountll(phis[a].def_mask);
                        const int pb = __builtin_popcountll(phis[b].def_mask);
                        return pa != pb ? pa > pb : a < b;
                    });
                    std::vector<size_t> bins;
                    for (size_t idx : grp) {
                        PhiRec& cand = phis[idx];
                        bool merged = false;
                        for (size_t bidx : bins) {
                            PhiRec& bin = phis[bidx];
                            if ((bin.def_mask & cand.def_mask) == 0) {
                                for (size_t p = 0; p < cand.pairs.size(); p++) {
                                    if (cand.def_mask & (uint64_t(1) << p))
                                        bin.pairs[p].second = cand.pairs[p].second;
                                }
                                bin.def_mask |= cand.def_mask;
                                // Write merged pairs back into m.code at bin's instruction offset.
                                const size_t boff = insts[bin.ix].off;
                                for (size_t p = 0; p < bin.pairs.size(); p++) {
                                    m.code[boff + 3u + 2u * p] = bin.pairs[p].second;
                                    m.code[boff + 4u + 2u * p] = bin.pairs[p].first;
                                }
                                alias[cand.rid] = bin.rid;
                                drop_ix[cand.ix] = 1;
                                drop_id[cand.rid] = 1;
                                round_changed = true;
                                merged = true;
                                break;
                            }
                        }
                        if (!merged)
                            bins.push_back(idx);
                    }
                }
                j = k;
            }

            if (!round_changed)
                break;
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size());
            for (size_t j = 0; j < insts.size(); j++) {
                if (drop_ix[j])
                    continue;
                const InstRec7b& ir = insts[j];
                const size_t dst = new_code.size();
                new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(ir.off),
                                m.code.begin() + ptrdiff_t(ir.off + ir.wc));
                for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                    const uint32_t id = new_code[dst + k];
                    if (id < cur_bound && alias[id])
                        new_code[dst + k] = resolve_a(id);
                });
            }
            m.code = std::move(new_code);
            strip_removed_meta(drop_id);
            rebuild_deco_bits();
        }
    }
}

} // namespace xlat::ir::spv_opt
